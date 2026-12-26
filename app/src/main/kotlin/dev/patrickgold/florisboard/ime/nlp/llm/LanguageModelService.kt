package dev.patrickgold.florisboard.ime.nlp.llm

import android.app.Service
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Message
import android.os.Messenger
import android.os.Process
import android.os.RemoteException
import android.os.SystemClock
import android.util.Log
import java.io.File

/**
 * Holds the language model while someone is typing, in a process of its own, `:llm`.
 *
 * Out of the keyboard's process for the reasons the translation engine is: gigabytes that must not count
 * against the one process that may never be killed, and drivers that must not take it down when they crash.
 * The process ends with the last binding.
 *
 * One question at a time, in the order they come, except that a question somebody has already followed up
 * on is not worth an answer any more: it comes back empty.
 */
class LanguageModelService : Service() {
    private lateinit var thread: HandlerThread
    private lateinit var messenger: Messenger
    private var model = 0L

    override fun onCreate() {
        super.onCreate()
        thread = HandlerThread("llm", Process.THREAD_PRIORITY_DISPLAY).apply { start() }
        messenger = Messenger(object : Handler(thread.looper) {
            override fun handleMessage(msg: Message) {
                val replyTo = msg.replyTo ?: return
                val started = SystemClock.elapsedRealtime()
                val reply = Bundle()
                try {
                    when (msg.what) {
                        LanguageModelProtocol.LOAD -> load(msg.data)
                        LanguageModelProtocol.JUDGE -> if (!hasMessages(LanguageModelProtocol.JUDGE)) judge(msg.data, reply)
                        LanguageModelProtocol.VOCABULARY -> vocabulary(msg.data)
                        LanguageModelProtocol.EXPECT -> if (!hasMessages(LanguageModelProtocol.EXPECT)) expect(msg.data, reply)
                        LanguageModelProtocol.SCORE -> if (!hasMessages(LanguageModelProtocol.SCORE)) score(msg.data, reply)
                        // Whoever has pressed another key does not want to know about the text without it. The question
                        // about a stream that has ended is the last one about it, and is always answered.
                        LanguageModelProtocol.READ -> if (!hasMessages(LanguageModelProtocol.READ) && !hasMessages(LanguageModelProtocol.READ_TO_THE_END)) read(msg.data, reply, isOver = false)
                        LanguageModelProtocol.READ_TO_THE_END -> read(msg.data, reply, isOver = true)
                        LanguageModelProtocol.PREDICT ->
                            if (listOf(LanguageModelProtocol.PREDICT, LanguageModelProtocol.JUDGE, LanguageModelProtocol.READ, LanguageModelProtocol.READ_TO_THE_END).none(::hasMessages)) {
                                predict(msg.data, reply)
                            }
                    }
                } catch (e: Throwable) {
                    Log.w(TAG, "Request ${msg.what} failed", e)
                    reply.putString(LanguageModelProtocol.KEY_ERROR, e.message ?: e.toString())
                }
                reply.putLong(LanguageModelProtocol.KEY_MILLIS, SystemClock.elapsedRealtime() - started)
                try {
                    replyTo.send(Message.obtain(null, msg.what, msg.arg1, 0).apply { data = reply })
                } catch (_: RemoteException) {
                    // The keyboard is gone; unbinding ends this process.
                }
                // The time until the next press is there to be used.
                if (msg.what == LanguageModelProtocol.READ && !hasMessages(LanguageModelProtocol.READ) && !hasMessages(LanguageModelProtocol.READ_TO_THE_END)) {
                    try { LanguageModelNative.readAhead(model) } catch (e: Throwable) { Log.w(TAG, "Reading ahead failed", e) }
                }
            }
        })
    }

    override fun onBind(intent: Intent?): IBinder = messenger.binder

    override fun onDestroy() {
        super.onDestroy()
        // Nothing to tidy up that the end of the process does not take care of, gigabytes included.
        Process.killProcess(Process.myPid())
    }

    private fun load(data: Bundle) {
        check(model == 0L) { "a model is loaded already" }
        LanguageModelNative.loaded.getOrThrow()
        val kernels = File(noBackupFilesDir, "llm-gpu").apply { mkdirs() }
        LanguageModelNative.start(
            data.getInt(LanguageModelProtocol.KEY_PROCESSOR), kernels.path.toByteArray(),
            applicationInfo.nativeLibraryDir.toByteArray(), POWER_MODE.toByteArray(),
        )
        model = LanguageModelNative.load(
            data.getString(LanguageModelProtocol.KEY_PATH).orEmpty().toByteArray(), THREADS,
            data.getString(LanguageModelProtocol.KEY_HINT).orEmpty().toByteArray(),
        )
        // Once for nothing, so that the first word typed does not pay for what is set up along the way.
        LanguageModelNative.setContext(model, "I".toByteArray())
        LanguageModelNative.predict(model, 1, PATHS, STEPS)
    }

    private fun judge(data: Bundle, reply: Bundle) {
        val words = data.getStringArray(LanguageModelProtocol.KEY_WORDS) ?: return
        val evidence = data.getFloatArray(LanguageModelProtocol.KEY_EVIDENCE) ?: return
        LanguageModelNative.setContext(model, data.getString(LanguageModelProtocol.KEY_CONTEXT).orEmpty().toByteArray())
        val choice = LanguageModelNative.choose(
            model, Array(words.size) { words[it].toByteArray() }, evidence,
            data.getFloat(LanguageModelProtocol.KEY_WEIGHT), data.getInt(LanguageModelProtocol.KEY_KEEP),
        )
        reply.putInt(LanguageModelProtocol.KEY_BEST, choice[0].toInt())
        reply.putFloat(LanguageModelProtocol.KEY_LEAD, choice[1] - choice[2])
        reply.putFloatArray(LanguageModelProtocol.KEY_SCORES, choice.copyOfRange(4, choice.size))
    }

    /** The first pieces of the words of the vocabulary, each once: what [expect] answers about, in this order. */
    private var pieces = IntArray(0)

    /**
     * Finds out how every word of a vocabulary begins ([VocabularyFiles]). Takes seconds for the dictionaries of
     * three languages, so that is done once for each model and dictionary, and kept.
     */
    private fun vocabulary(data: Bundle) {
        val lists = data.getStringArray(LanguageModelProtocol.KEY_WORDS)!!.map { path ->
            val words = File(path).readBytes()
            VocabularyFiles.cached(File("$path.${data.getString(LanguageModelProtocol.KEY_MODEL)}")) {
                val capitals = words.decodeToString().lineSequence()
                    .joinToString("\n") { word -> word.replaceFirstChar { it.uppercaseChar() } }.toByteArray()
                arrayOf(
                    LanguageModelNative.firstPieces(model, words, false),
                    LanguageModelNative.firstPieces(model, capitals, false),
                    LanguageModelNative.firstPieces(model, capitals, true),
                )
            }
        }
        val places = HashMap<Int, Int>()
        val maps = Array(VocabularyFiles.VARIANTS) { variant ->
            lists.flatMap { it[variant].asIterable() }.map { places.getOrPut(it) { places.size } }.toIntArray()
        }
        pieces = IntArray(places.size).also { for ((piece, place) in places) it[place] = piece }
        VocabularyFiles.write(File(data.getString(LanguageModelProtocol.KEY_PATH)!!), maps)
    }

    private fun expect(data: Bundle, reply: Bundle) {
        LanguageModelNative.setContext(model, data.getString(LanguageModelProtocol.KEY_CONTEXT).orEmpty().toByteArray())
        reply.putBoolean(LanguageModelProtocol.KEY_AT_START, LanguageModelNative.isAtStart(model))
        reply.putByteArray(LanguageModelProtocol.KEY_EXPECTED, LanguageModelNative.expect(model, pieces))
    }

    private fun score(data: Bundle, reply: Bundle) {
        val words = data.getStringArray(LanguageModelProtocol.KEY_WORDS) ?: return
        LanguageModelNative.setContext(model, data.getString(LanguageModelProtocol.KEY_CONTEXT).orEmpty().toByteArray())
        reply.putFloatArray(LanguageModelProtocol.KEY_SCORES, LanguageModelNative.score(model, Array(words.size) { words[it].toByteArray() }))
    }

    private fun setConversation(data: Bundle) = LanguageModelNative.setConversation(
        model, data.getString(LanguageModelProtocol.KEY_BEFORE).orEmpty().toByteArray(), data.getString(LanguageModelProtocol.KEY_CONTEXT).orEmpty().toByteArray(),
    )

    private fun read(data: Bundle, reply: Bundle, isOver: Boolean) {
        val lines = LanguageModelNative.read(
            model, data.getString(LanguageModelProtocol.KEY_BEFORE).orEmpty().toByteArray(), data.getString(LanguageModelProtocol.KEY_CONTEXT).orEmpty().toByteArray(),
            data.getInt(LanguageModelProtocol.KEY_GONE), data.getFloatArray(LanguageModelProtocol.KEY_LETTERS)!!,
            data.getFloatArray(LanguageModelProtocol.KEY_SPACES)!!, data.getBooleanArray(LanguageModelProtocol.KEY_AGAIN)!!, data.getBooleanArray(LanguageModelProtocol.KEY_MEANT)!!, isOver, TEXTS, BEAM,
        ).map { it.toString(Charsets.UTF_8) }
        reply.putInt(LanguageModelProtocol.KEY_RUNS, lines[0].toInt())
        reply.putStringArray(LanguageModelProtocol.KEY_WORDS, lines.drop(1).toTypedArray())
    }

    private fun predict(data: Bundle, reply: Bundle) {
        setConversation(data)
        val words = LanguageModelNative.predict(model, data.getInt(LanguageModelProtocol.KEY_COUNT), PATHS, STEPS)
        reply.putStringArray(LanguageModelProtocol.KEY_WORDS, Array(words.size) { words[it].toString(Charsets.UTF_8) })
    }

    private companion object {
        const val TAG = "LanguageModelService"
        /** They wait for each other without sleeping: with more of them than processors a run takes seconds instead of milliseconds. */
        val THREADS = Runtime.getRuntime().availableProcessors().coerceAtMost(4)

        /** A third less power than running flat out, for a sixth more time (benchmark on a Galaxy Z Fold8 Ultra). */
        const val POWER_MODE = "balanced"
        const val PATHS = 6
        const val STEPS = 3

        /** So many texts come back, and so many are followed to every press on the way to them. */
        const val TEXTS = 6
        const val BEAM = 6
    }
}

/** The messages between the keyboard and [LanguageModelService]. Every one is answered under its own number. */
internal object LanguageModelProtocol {
    const val LOAD = 1
    const val JUDGE = 2
    const val PREDICT = 3
    const val VOCABULARY = 4
    const val EXPECT = 5
    const val SCORE = 6
    const val READ = 7
    const val READ_TO_THE_END = 8

    const val KEY_PATH = "path"
    const val KEY_PROCESSOR = "processor"
    const val KEY_HINT = "hint"

    /** The name of the model, for files that only fit one. */
    const val KEY_MODEL = "model"
    const val KEY_AT_START = "atStart"
    const val KEY_EXPECTED = "expected"

    const val KEY_CONTEXT = "context"

    /** What stands in front of the context and stays there: earlier messages. */
    const val KEY_BEFORE = "before"
    const val KEY_GONE = "gone"
    const val KEY_LETTERS = "letters"
    const val KEY_SPACES = "spaces"
    const val KEY_AGAIN = "again"
    const val KEY_MEANT = "meant"
    const val KEY_RUNS = "runs"
    const val KEY_WORDS = "words"
    const val KEY_EVIDENCE = "evidence"
    const val KEY_WEIGHT = "weight"
    const val KEY_KEEP = "keep"
    const val KEY_COUNT = "count"

    const val KEY_BEST = "best"

    /** How far the best word is ahead of the one that was typed. */
    const val KEY_LEAD = "lead"

    /** The score of every word, NaN for those that never had a chance. */
    const val KEY_SCORES = "scores"
    const val KEY_MILLIS = "millis"
    const val KEY_ERROR = "error"
}
