package dev.patrickgold.florisboard.ime.nlp.llm

import android.app.ActivityManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Message
import android.os.Messenger
import android.os.RemoteException
import dev.patrickgold.florisboard.BuildConfig
import dev.patrickgold.florisboard.dictate.provider.LocalModelSpec
import java.io.File
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

/** Puts the installed language models through their paces, one [BenchmarkConfig] after the other. */
object Benchmark {
    data class State(
        val running: BenchmarkConfig? = null,
        val step: Int = 0,
        val steps: Int = 0,
        val progress: Float = 0f,
        val report: BenchmarkReport? = null,
    )

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var job: Job? = null

    private val _state = MutableStateFlow(State())
    val state: StateFlow<State> = _state.asStateFlow()

    private const val TYPING_SECONDS = 90

    /** Runs per model when nothing fails: speed on the CPU, and typing on it; both on the Hexagon where there is one. */
    private const val CPU_STEPS = 2
    private const val NPU_STEPS = 3
    private const val TIMEOUT_MS = 300_000L

    private fun reportFile(context: Context) = File(context.filesDir, "llm-benchmark.json")

    /** Shows the last report again after the app was closed. */
    suspend fun restore(context: Context) {
        if (_state.value.report != null || _state.value.running != null) return
        val report = withContext(Dispatchers.IO) {
            runCatching { Json.decodeFromString<BenchmarkReport>(reportFile(context).readText()) }.getOrNull()
        } ?: return
        _state.update { if (it.report == null) it.copy(report = report) else it }
    }

    fun start(context: Context, chosen: List<LocalModelSpec>) {
        if (job?.isActive == true) return
        val app = context.applicationContext
        val models = chosen.filter { LanguageModels.isInstalled(app, it) }
        if (models.isEmpty()) return
        val hexagon = hasHexagon(app)
        val steps = models.size * (CPU_STEPS + if (hexagon) NPU_STEPS else 0)
        _state.value = State(steps = steps, report = emptyReport(app))
        job = scope.launch {
            try {
                for (model in models) {
                    val path = LanguageModels.file(app, model).path
                    // The Hexagon first, since whether it works at all is what one waits for.
                    val npu = BenchmarkConfig(model.displayName, path, Processor.NPU)
                    if (hexagon && measure(app, npu).error == null) {
                        for (mode in listOf("burst", "balanced")) {
                            measure(app, npu.copy(powerMode = mode, typingSeconds = TYPING_SECONDS))
                        }
                    } else if (hexagon) {
                        _state.update { it.copy(step = it.step + NPU_STEPS - 1) }
                    }
                    // The GPU is left out: on the first phone it was no faster and took half a minute to load.
                    val cpu = BenchmarkConfig(model.displayName, path, Processor.CPU, threads = 4)
                    measure(app, cpu)
                    measure(app, cpu.copy(typingSeconds = TYPING_SECONDS))
                }
            } finally {
                _state.update { it.copy(running = null) }
            }
        }
    }

    /** Whether this build brings the Hexagon's libraries along (-PprojectHexagon), as files, which it needs. */
    fun hasHexagon(context: Context): Boolean = File(context.applicationInfo.nativeLibraryDir, "libggml-hexagon.so").isFile

    fun stop() {
        job?.cancel()
    }

    private suspend fun measure(context: Context, config: BenchmarkConfig): BenchmarkResult {
        _state.update { it.copy(running = config, step = it.step + 1, progress = 0f) }
        val result = run(context, config) { progress -> _state.update { it.copy(progress = progress) } }
        _state.update { state -> state.copy(report = state.report?.let { it.copy(results = it.results + result) }) }
        withContext(Dispatchers.IO) {
            runCatching { reportFile(context).writeText(Json.encodeToString(_state.value.report)) }
        }
        // Let the old process go before the next one wants its memory.
        delay(2_000)
        return result
    }

    /** Runs [config] in [BenchmarkService] and waits for its result, or for its process to die. */
    suspend fun run(context: Context, config: BenchmarkConfig, onProgress: (Float) -> Unit = {}): BenchmarkResult {
        val answer = CompletableDeferred<BenchmarkResult>()
        val replies = Messenger(object : Handler(Looper.getMainLooper()) {
            override fun handleMessage(msg: Message) {
                when (msg.what) {
                    BenchmarkService.PROGRESS -> onProgress(msg.arg1.toFloat() / msg.arg2.coerceAtLeast(1))
                    BenchmarkService.RESULT ->
                        answer.complete(Json.decodeFromString(msg.data.getString(BenchmarkService.KEY_JSON).orEmpty()))
                }
            }
        })
        val connection = object : ServiceConnection {
            override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
                if (answer.isCompleted) return
                val message = Message.obtain(null, BenchmarkService.RUN).apply {
                    data = Bundle().apply { putString(BenchmarkService.KEY_JSON, Json.encodeToString(config)) }
                    replyTo = replies
                }
                try {
                    Messenger(binder).send(message)
                } catch (_: RemoteException) {
                    onServiceDisconnected(name)
                }
            }

            override fun onServiceDisconnected(name: ComponentName?) {
                answer.complete(BenchmarkResult(config, error = "crashed, or ran out of memory"))
            }
        }
        val intent = Intent(context, BenchmarkService::class.java)
        val bound = context.bindService(intent, connection, Context.BIND_AUTO_CREATE or Context.BIND_IMPORTANT)
        return try {
            if (!bound) return BenchmarkResult(config, error = "the benchmark process did not start")
            withTimeoutOrNull(TIMEOUT_MS) { answer.await() }
                ?: BenchmarkResult(config, error = "no answer within ${TIMEOUT_MS / 60_000} minutes")
        } finally {
            runCatching { context.unbindService(connection) }
        }
    }

    private fun emptyReport(context: Context): BenchmarkReport {
        val memory = ActivityManager.MemoryInfo().also {
            context.getSystemService(ActivityManager::class.java).getMemoryInfo(it)
        }
        return BenchmarkReport(
            device = "${Build.MANUFACTURER} ${Build.MODEL}",
            soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else Build.HARDWARE,
            android = Build.VERSION.RELEASE,
            app = BuildConfig.VERSION_NAME,
            ramMb = (memory.totalMem / 1_048_576).toInt(),
            results = emptyList(),
        )
    }
}
