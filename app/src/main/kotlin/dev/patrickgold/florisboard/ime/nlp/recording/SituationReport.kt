package dev.patrickgold.florisboard.ime.nlp.recording

import android.content.Context
import android.os.Build
import android.util.Log
import dev.patrickgold.florisboard.BuildConfig
import dev.patrickgold.florisboard.R
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.nlp.llm.DecisionLog
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelClient
import java.io.File
import java.io.IOException
import java.util.Base64
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonObject
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.florisboard.lib.android.showLongToast
import org.florisboard.lib.android.showShortToast

/**
 * Tells whoever works on the keyboard what has just happened on it, when the user types [CODE_WORD]: the last
 * minutes of the raw recording, the last words of the decision log, and how the keyboard is set.
 *
 * Only in a build one makes for oneself, which knows a mailbox and a key (-PprojectReporting, see
 * app/build.gradle.kts). To every other one it is a word like any other. A report is sealed ([Sealed]) before it
 * is written down, so neither the mailbox nor this phone can read it again, and waits here until it could be sent.
 */
object SituationReport {
    const val CODE_WORD = "popsicle"
    private const val TAG = "SituationReport"
    const val MINUTES = 2
    private const val WORDS = 20

    /** Without a connection for so long, the oldest go. */
    private const val MOST_WAITING = 20
    private val AGAIN_AFTER_SECONDS = listOf(30L, 120L, 600L, 1_800L)
    private val SETTINGS = listOf("suggestion__", "correction__", "keyboard__")

    val isOn: Boolean get() = BuildConfig.REPORT_URL.isNotEmpty()

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val guard = Mutex()
    private val client by lazy { OkHttpClient.Builder().callTimeout(60, TimeUnit.SECONDS).build() }
    private var retrying: Job? = null

    private fun folder(context: Context) = File(context.noBackupFilesDir, "reports")
    private fun waiting(context: Context) = folder(context).listFiles { _, name -> name.endsWith(".bin") }.orEmpty().sortedBy { it.name }

    /** Reports what has just happened, and says so when it has arrived. */
    fun make(context: Context) {
        if (!isOn) return
        val app = context.applicationContext
        scope.launch {
            try {
                val report = Sealed.seal(TypingRecorder.zip(content(app)), Base64.getDecoder().decode(BuildConfig.REPORT_KEY))
                val folder = folder(app).apply { mkdirs() }
                val half = File(folder, "half").apply { writeBytes(report) }
                check(half.renameTo(File(folder, "${System.currentTimeMillis()}.bin"))) { "it could not be kept" }
                waiting(app).dropLast(MOST_WAITING).forEach { it.delete() }
            } catch (e: Exception) {
                Log.e(TAG, "No report could be made", e)
                app.showLongToast(R.string.situation_report__failed, "problem" to (e.message ?: e.toString()))
                return@launch
            }
            val problem = send(app)
            if (problem == null) app.showShortToast(R.string.situation_report__sent) else {
                app.showLongToast(R.string.situation_report__waiting, "problem" to problem)
                sendWaiting(app)
            }
        }
    }

    private suspend fun content(context: Context): List<Pair<String, String>> {
        val prefs by FlorisPreferenceStore
        val recent = TypingRecorder.recent(MINUTES)
        val words = DecisionLog.words.value.take(WORDS)
        val screen = context.resources.displayMetrics
        val info = buildJsonObject {
            put("time", System.currentTimeMillis())
            put("version", BuildConfig.VERSION_NAME)
            put("commit", BuildConfig.BUILD_COMMIT_HASH)
            put("phone", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("android", Build.VERSION.SDK_INT)
            put("screen", "${screen.widthPixels}x${screen.heightPixels} at ${screen.densityDpi}")
            put("model", LanguageModelClient.state.value.toString())
            put("statistics", LanguageModelClient.statistics.value.toString())
            putJsonObject("settings") {
                for (entry in prefs.declaredPreferenceEntries.values) if (SETTINGS.any(entry.key::startsWith)) put(entry.key, entry.get().toString())
            }
        }
        return listOf(
            "README.txt" to "Only the last $MINUTES minutes of this, and what the model had been told by then:\n\n${TypingRecorder.ABOUT}",
            "recent.jsonl" to recent.joinToString("\n", postfix = "\n"),
            "decision-log.txt" to DecisionLog.report(words),
            "info.json" to info.toString(),
        )
    }

    /** Sends what is still waiting, and tries again for a while if that fails. To be called now and then. */
    @Synchronized
    fun sendWaiting(context: Context) {
        if (!isOn || retrying?.isActive == true) return
        val app = context.applicationContext
        retrying = scope.launch {
            if (waiting(app).isEmpty()) return@launch
            for (seconds in listOf(0L) + AGAIN_AFTER_SECONDS) {
                delay(seconds * 1000)
                if (send(app) == null) {
                    app.showShortToast(R.string.situation_report__sent)
                    return@launch
                }
            }
        }
    }

    /** Null when nothing is waiting any more, or else what is in the way. */
    private suspend fun send(context: Context): String? = guard.withLock {
        for (file in waiting(context)) {
            put(client, BuildConfig.REPORT_URL, BuildConfig.REPORT_TOKEN, file)?.let { return it }
            file.delete()
        }
        null
    }

    /** Null if [file] has arrived, or else why it has not. */
    internal fun put(client: OkHttpClient, url: String, token: String, file: File): String? = try {
        val request = Request.Builder().url("$url/${file.name}").header("Authorization", "Bearer $token").put(file.readBytes().toRequestBody()).build()
        client.newCall(request).execute().use { if (it.isSuccessful) null else "the mailbox says ${it.code}" }
    } catch (e: IOException) {
        e.message ?: e.toString()
    }
}
