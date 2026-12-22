package dev.patrickgold.florisboard.ime.nlp.llm

import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Message
import android.os.Messenger
import android.os.PowerManager
import android.os.Process
import android.os.RemoteException
import android.os.SystemClock
import android.util.Log
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Runs one [BenchmarkConfig] in a process of its own, `:llm`, which ends with it.
 *
 * That way every run starts cold with the memory given back, and a GPU driver that crashes takes this
 * process down and not the keyboard.
 */
class BenchmarkService : Service() {
    private lateinit var thread: HandlerThread
    private lateinit var messenger: Messenger

    override fun onCreate() {
        super.onCreate()
        thread = HandlerThread("llm-benchmark", Process.THREAD_PRIORITY_DISPLAY).apply { start() }
        messenger = Messenger(object : Handler(thread.looper) {
            override fun handleMessage(msg: Message) {
                val replyTo = msg.replyTo ?: return
                val config = Json.decodeFromString<BenchmarkConfig>(msg.data.getString(KEY_JSON).orEmpty())
                val result = try {
                    run(config) { done, total -> reply(replyTo, PROGRESS, done, total) }
                } catch (e: Throwable) {
                    Log.w(TAG, "${config.model} on ${config.processor} failed", e)
                    BenchmarkResult(config, error = e.message ?: e.toString())
                }
                reply(replyTo, RESULT, json = Json.encodeToString(result))
            }
        })
    }

    override fun onBind(intent: Intent?): IBinder = messenger.binder

    override fun onDestroy() {
        super.onDestroy()
        Process.killProcess(Process.myPid())
    }

    private fun reply(to: Messenger, what: Int, done: Int = 0, total: Int = 0, json: String? = null) {
        try {
            to.send(Message.obtain(null, what, done, total).apply { data = Bundle().apply { putString(KEY_JSON, json) } })
        } catch (_: RemoteException) {
            // Nobody is waiting any more; unbinding ends this process.
        }
    }

    private fun run(config: BenchmarkConfig, onProgress: (done: Int, total: Int) -> Unit): BenchmarkResult {
        LanguageModelNative.loaded.getOrThrow()
        val text = Json.decodeFromString<BenchmarkText>(assets.open(TEXT_ASSET).bufferedReader().use { it.readText() })
        val words = text.sentences.flatten()
        val battery = Battery(this)
        val startTemperature = battery.temperature()

        val idle = if (config.typingSeconds > 0) {
            battery.averageMilliwatts(IDLE_SECONDS) { onProgress(it, IDLE_SECONDS + config.typingSeconds) }
        } else {
            null
        }

        // Not in the cache folder: the app empties that whenever it starts.
        val kernels = File(noBackupFilesDir, "llm-gpu").apply { mkdirs() }
        val engine = LanguageModelNative.start(config.gpu, kernels.path.toByteArray()).toString(Charsets.UTF_8)
        val loadStart = SystemClock.elapsedRealtimeNanos()
        val model = LanguageModelNative.load(
            config.path.toByteArray(), config.gpu, config.threads, LanguageModels.HINT.toByteArray(),
        )
        try {
            // Once for nothing: the first call pays for things that later ones find ready.
            LanguageModelNative.setContext(model, "I".toByteArray())
            LanguageModelNative.score(model, arrayOf("am".toByteArray(), "was".toByteArray()))
            LanguageModelNative.predict(model, 3, PATHS, STEPS)
            val loadMs = millisSince(loadStart).roundToInt()

            val read = ArrayList<Double>()
            val fix = ArrayList<Double>()
            val next = ArrayList<Double>()
            var right = 0
            var predicted = 0
            var logProb = 0.0
            var peakMemory = memoryMb()
            val power = ArrayList<Int>()
            val started = SystemClock.elapsedRealtime()
            val budget = if (config.typingSeconds > 0) config.typingSeconds * 1000L else SPEED_BUDGET_MS
            var typed = 0
            while (SystemClock.elapsedRealtime() - started < budget) {
                if (config.typingSeconds == 0 && typed == words.size) break
                val wordStart = SystemClock.elapsedRealtime()
                val word = words[typed % words.size]
                read += timed { LanguageModelNative.setContext(model, word.before.toByteArray()) }
                var guesses = emptyList<String>()
                next += timed {
                    guesses = LanguageModelNative.predict(model, 3, PATHS, STEPS).map { it.toString(Charsets.UTF_8) }
                }
                val candidates = Array(word.candidates.size) { word.candidates[it].toByteArray() }
                var scores = FloatArray(0)
                fix += timed { scores = LanguageModelNative.score(model, candidates) }
                if (scores.indices.maxByOrNull { scores[it] } == 0) right++
                if (guesses.any { it.equals(word.word, ignoreCase = true) }) predicted++
                logProb += scores[0]
                typed++
                if (config.typingSeconds > 0) {
                    power += battery.milliwatts()
                    onProgress(
                        IDLE_SECONDS + ((SystemClock.elapsedRealtime() - started) / 1000).toInt(),
                        IDLE_SECONDS + config.typingSeconds,
                    )
                    SystemClock.sleep((WORD_PACE_MS - (SystemClock.elapsedRealtime() - wordStart)).coerceAtLeast(0))
                } else {
                    onProgress(typed, words.size)
                }
                if (typed % 20 == 0) peakMemory = maxOf(peakMemory, memoryMb())
            }
            return BenchmarkResult(
                config = config,
                engine = engine,
                loadMs = loadMs,
                words = typed,
                read = Timing.of(read),
                fix = Timing.of(fix),
                next = Timing.of(next),
                right = right,
                predicted = predicted,
                truthLogProb = logProb / typed.coerceAtLeast(1),
                memoryMb = maxOf(peakMemory, memoryMb()),
                batteryStartC = startTemperature,
                batteryEndC = battery.temperature(),
                headroomEnd = battery.thermalHeadroom(),
                thermalStatus = battery.thermalStatus(),
                charging = battery.isCharging(),
                idleMilliwatts = idle,
                typingMilliwatts = power.takeIf { it.isNotEmpty() }?.average()?.roundToInt(),
            )
        } finally {
            LanguageModelNative.free(model)
        }
    }

    private inline fun timed(work: () -> Unit): Double {
        val start = SystemClock.elapsedRealtimeNanos()
        work()
        return millisSince(start)
    }

    private fun millisSince(start: Long) = (SystemClock.elapsedRealtimeNanos() - start) / 1e6

    private fun memoryMb(): Int = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }.totalPss / 1024

    private class Battery(private val context: Context) {
        private val manager = context.getSystemService(BatteryManager::class.java)
        private val powerManager = context.getSystemService(PowerManager::class.java)

        private fun status() = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))

        fun temperature(): Double = (status()?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10.0

        fun isCharging(): Boolean = (status()?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0

        /** What the whole phone draws from its battery right now, screen included. */
        fun milliwatts(): Int {
            val reported = abs(manager.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW))
            // Documented in microamperes, but some phones answer in milliamperes. None draws 20 mA or less
            // with its screen on, and none draws 20 A.
            val milliamperes = if (reported < 20_000) reported.toDouble() else reported / 1000.0
            val volts = (status()?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0) ?: 0) / 1000.0
            return (milliamperes * volts).roundToInt()
        }

        fun averageMilliwatts(seconds: Int, onSecond: (Int) -> Unit): Int {
            val samples = List(seconds) {
                onSecond(it)
                SystemClock.sleep(1000)
                milliwatts()
            }
            // The first seconds still carry whatever happened before.
            return samples.drop(seconds / 3).average().roundToInt()
        }

        fun thermalStatus(): Int = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) powerManager.currentThermalStatus else 0

        /** How close the phone is to slowing itself down: 1.0 is the point where it does. */
        fun thermalHeadroom(): Double? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            powerManager.getThermalHeadroom(0).toDouble().takeUnless { it.isNaN() }
        } else {
            null
        }
    }

    companion object {
        private const val TAG = "LlmBenchmark"
        private const val TEXT_ASSET = "llm/benchmark.json"
        private const val SPEED_BUDGET_MS = 40_000L
        private const val IDLE_SECONDS = 15

        /** One word every 0.75 seconds, 80 words a minute: a fast typist. */
        private const val WORD_PACE_MS = 750L

        /** Half the search of tools/llm-eval's default, which found the same words there. */
        private const val PATHS = 6
        private const val STEPS = 3

        const val RUN = 1
        const val PROGRESS = 2
        const val RESULT = 3
        const val KEY_JSON = "json"
    }
}
