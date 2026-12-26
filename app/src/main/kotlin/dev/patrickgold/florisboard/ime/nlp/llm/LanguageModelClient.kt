package dev.patrickgold.florisboard.ime.nlp.llm

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Message
import android.os.Messenger
import android.os.RemoteException
import android.os.SystemClock
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

/**
 * The keyboard's side of [LanguageModelService].
 *
 * Nobody ever has to wait for it: until the model is ready, and whenever it has gone, every question is
 * answered with null at once. Answers arrive on a thread of their own, because the main thread may be the
 * one that waits for them (a space that ends a word).
 */
object LanguageModelClient {
    /** Which file to run where. */
    data class Setup(val name: String, val path: String, val processor: Processor, val hint: String)

    sealed interface State {
        data object Off : State
        data class Loading(val setup: Setup) : State
        data class Ready(val setup: Setup, val loadMillis: Long) : State
        data class Failed(val setup: Setup, val error: String) : State
    }

    /** How far the best word of a judgement is ahead of the typed one, and which it is. */
    data class Verdict(val best: Int, val lead: Float, val scores: List<Float> = emptyList())

    private val _state = MutableStateFlow<State>(State.Off)
    val state: StateFlow<State> = _state.asStateFlow()
    val isReady: Boolean get() = _state.value is State.Ready

    /** For the settings screen: what the model did since the app started, to see from afar whether it keeps up. */
    data class Statistics(
        val judged: Int = 0, val predicted: Int = 0, val tooLate: Int = 0, val corrected: Int = 0,
        val judgeMillis: Long = 0, val predictMillis: Long = 0,
    )
    private val _statistics = MutableStateFlow(Statistics())
    val statistics: StateFlow<Statistics> = _statistics.asStateFlow()

    private val handler by lazy { Handler(HandlerThread("llm-client").apply { start() }.looper) }
    private val numbers = AtomicInteger()
    private val pending = ConcurrentHashMap<Int, CompletableDeferred<Bundle?>>()

    /** What [attach] was asked for, and what is left of it to be tried, the current one first: a model that
     *  will not run on the Hexagon may on the CPU. */
    private var wanted = emptyList<Setup>()
    private var plan = emptyList<Setup>()
    private var connection: Connection? = null
    private var crashes = 0
    private var disconnectedAt = 0L

    private val replies by lazy {
        Messenger(object : Handler(handler.looper) {
            override fun handleMessage(msg: Message) {
                val answer = pending.remove(msg.arg1) ?: return
                val error = msg.data.getString(LanguageModelProtocol.KEY_ERROR)
                if (msg.what == LanguageModelProtocol.LOAD) {
                    answer.complete(msg.data)
                    loaded(error, msg.data.getLong(LanguageModelProtocol.KEY_MILLIS))
                    return
                }
                val millis = msg.data.getLong(LanguageModelProtocol.KEY_MILLIS)
                if (msg.data.containsKey(LanguageModelProtocol.KEY_SCORES) || msg.data.containsKey(LanguageModelProtocol.KEY_RUNS)) {
                    _statistics.update { it.copy(judged = it.judged + 1, judgeMillis = it.judgeMillis + millis) }
                } else if (msg.data.containsKey(LanguageModelProtocol.KEY_WORDS) || msg.data.containsKey(LanguageModelProtocol.KEY_EXPECTED)) {
                    _statistics.update { it.copy(predicted = it.predicted + 1, predictMillis = it.predictMillis + millis) }
                }
                answer.complete(msg.data.takeIf { error == null })
            }
        })
    }

    private class Connection(val context: Context) : ServiceConnection {
        @Volatile var service: Messenger? = null

        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            handler.post { if (connection === this) { service = Messenger(binder); load() } }
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            handler.post { if (connection === this) crashed() }
        }
    }

    /** Makes the first of [setups] that works available, if it is not already. Returns at once. */
    fun attach(context: Context, setups: List<Setup>) {
        val app = context.applicationContext
        handler.removeCallbacksAndMessages(RELEASE)
        handler.post {
            if (setups.isEmpty()) return@post release()
            // The same plan again: running, on its way, or given up on until something changes.
            if (setups == wanted && _state.value != State.Off) return@post
            release()
            wanted = setups
            plan = setups
            crashes = 0
            bindSoon(app)
        }
    }

    /** Lets the model go in [delayMillis], unless [attach] is called before. */
    fun detach(delayMillis: Long) {
        handler.removeCallbacksAndMessages(RELEASE)
        handler.postAtTime({ release() }, RELEASE, SystemClock.uptimeMillis() + delayMillis)
    }

    /** Which of [words] continues [context] best; the word at [keep] is the one to beat. */
    fun judge(context: String, words: List<String>, evidence: FloatArray, weight: Float, keep: Int): Deferred<Bundle?> =
        ask(LanguageModelProtocol.JUDGE) {
            putString(LanguageModelProtocol.KEY_CONTEXT, context)
            putStringArray(LanguageModelProtocol.KEY_WORDS, words.toTypedArray())
            putFloatArray(LanguageModelProtocol.KEY_EVIDENCE, evidence)
            putFloat(LanguageModelProtocol.KEY_WEIGHT, weight)
            putInt(LanguageModelProtocol.KEY_KEEP, keep)
        }

    /** The verdict in an answer to [judge], or null if there is none in it. */
    fun verdictOf(answer: Bundle?): Verdict? = answer?.takeIf { it.containsKey(LanguageModelProtocol.KEY_BEST) }?.let {
        Verdict(
            it.getInt(LanguageModelProtocol.KEY_BEST), it.getFloat(LanguageModelProtocol.KEY_LEAD),
            it.getFloatArray(LanguageModelProtocol.KEY_SCORES)?.toList().orEmpty(),
        )
    }

    /**
     * What a stream of presses means behind [context], or, unless it [isOver], what it may become ([LanguageModelNative.read]).
     * [before] is what was written earlier. Null when there is no model, or when somebody has asked about more presses since.
     */
    suspend fun read(before: String, context: String, gone: Int, letters: FloatArray, spaces: FloatArray, again: BooleanArray, meant: BooleanArray, isOver: Boolean): Decoded.Answer? =
        ask(if (isOver) LanguageModelProtocol.READ_TO_THE_END else LanguageModelProtocol.READ) {
            putString(LanguageModelProtocol.KEY_BEFORE, before)
            putString(LanguageModelProtocol.KEY_CONTEXT, context)
            putInt(LanguageModelProtocol.KEY_GONE, gone)
            putFloatArray(LanguageModelProtocol.KEY_LETTERS, letters)
            putFloatArray(LanguageModelProtocol.KEY_SPACES, spaces)
            putBooleanArray(LanguageModelProtocol.KEY_AGAIN, again)
            putBooleanArray(LanguageModelProtocol.KEY_MEANT, meant)
        }.await()?.let { answer ->
            val lines = answer.getStringArray(LanguageModelProtocol.KEY_WORDS) ?: return@let null
            Decoded.Answer(lines.mapNotNull(Decoded::of), answer.getInt(LanguageModelProtocol.KEY_RUNS), answer.getLong(LanguageModelProtocol.KEY_MILLIS))
        }

    suspend fun predict(context: String, count: Int, before: String = ""): List<String> =
        ask(LanguageModelProtocol.PREDICT) {
            putString(LanguageModelProtocol.KEY_BEFORE, before)
            putString(LanguageModelProtocol.KEY_CONTEXT, context)
            putInt(LanguageModelProtocol.KEY_COUNT, count)
        }.await()?.getStringArray(LanguageModelProtocol.KEY_WORDS)?.toList().orEmpty()

    /**
     * Has the service look up how the words in the files [words] begin, and write to [result] what
     * [VocabularyFiles.read] reads. True when that is done.
     */
    suspend fun vocabulary(words: List<String>, model: String, result: String): Boolean =
        ask(LanguageModelProtocol.VOCABULARY) {
            putStringArray(LanguageModelProtocol.KEY_WORDS, words.toTypedArray())
            putString(LanguageModelProtocol.KEY_MODEL, model)
            putString(LanguageModelProtocol.KEY_PATH, result)
        }.await() != null

    /** What comes after [context]: how likely each piece of the vocabulary is, and whether it is the beginning. */
    class Expected(val pieces: ByteArray, val atStart: Boolean)

    suspend fun expect(context: String): Expected? =
        ask(LanguageModelProtocol.EXPECT) { putString(LanguageModelProtocol.KEY_CONTEXT, context) }.await()?.let { answer ->
            answer.getByteArray(LanguageModelProtocol.KEY_EXPECTED)?.let { Expected(it, answer.getBoolean(LanguageModelProtocol.KEY_AT_START)) }
        }

    /** The log-probability of each of [words] after [context]; null if something newer was asked. */
    suspend fun score(context: String, words: List<String>): FloatArray? =
        ask(LanguageModelProtocol.SCORE) {
            putString(LanguageModelProtocol.KEY_CONTEXT, context)
            putStringArray(LanguageModelProtocol.KEY_WORDS, words.toTypedArray())
        }.await()?.getFloatArray(LanguageModelProtocol.KEY_SCORES)

    fun countTooLate() = _statistics.update { it.copy(tooLate = it.tooLate + 1) }

    fun countCorrection() = _statistics.update { it.copy(corrected = it.corrected + 1) }

    private inline fun ask(what: Int, fill: Bundle.() -> Unit): Deferred<Bundle?> {
        val answer = CompletableDeferred<Bundle?>()
        val service = connection?.service
        if (service == null || (what != LanguageModelProtocol.LOAD && !isReady)) {
            answer.complete(null)
            return answer
        }
        val number = numbers.incrementAndGet()
        pending[number] = answer
        try {
            service.send(Message.obtain(null, what, number, 0).apply {
                data = Bundle().apply(fill)
                replyTo = replies
            })
        } catch (_: RemoteException) {
            pending.remove(number)
            answer.complete(null)
        }
        return answer
    }

    // Everything below runs on the handler's thread.

    private fun bind(context: Context) {
        val setup = plan.firstOrNull() ?: return
        _state.value = State.Loading(setup)
        val next = Connection(context)
        connection = next
        if (!context.bindService(Intent(context, LanguageModelService::class.java), next, Context.BIND_AUTO_CREATE)) {
            connection = null
            _state.value = State.Failed(setup, "the service did not start")
        }
    }

    private fun load() {
        val setup = plan.firstOrNull() ?: return
        ask(LanguageModelProtocol.LOAD) {
            putString(LanguageModelProtocol.KEY_PATH, setup.path)
            putInt(LanguageModelProtocol.KEY_PROCESSOR, setup.processor.ordinal)
            putString(LanguageModelProtocol.KEY_HINT, setup.hint)
        }
    }

    private fun loaded(error: String?, millis: Long) {
        val setup = plan.firstOrNull() ?: return
        if (error == null) _state.value = State.Ready(setup, millis) else giveUpOn(setup, error)
    }

    private fun crashed() {
        val setup = plan.firstOrNull() ?: return
        val wasReady = isReady
        // One crash of a model that had been running is forgiven, in case the system wanted its memory back.
        if (wasReady && ++crashes <= 1) reconnect() else giveUpOn(setup, "it crashed, or ran out of memory")
    }

    private fun giveUpOn(setup: Setup, error: String) {
        val rest = plan.drop(1)
        if (rest.isEmpty()) {
            disconnect()
            _state.value = State.Failed(setup, error)
        } else {
            plan = rest
            crashes = 0
            reconnect()
        }
    }

    private fun reconnect() {
        val context = connection?.context ?: return
        disconnect()
        bindSoon(context)
    }

    /**
     * Binds once the previous process has had the time to end. Too early, and one would be connected to that
     * one, see it go, and take it for a crash.
     */
    private fun bindSoon(context: Context) {
        _state.value = State.Loading(plan.first())
        handler.postAtTime({ bind(context) }, RECONNECT, maxOf(SystemClock.uptimeMillis(), disconnectedAt + 1_500))
    }

    private fun release() {
        handler.removeCallbacksAndMessages(RECONNECT)
        disconnect()
        wanted = emptyList()
        plan = emptyList()
        _state.value = State.Off
    }

    private fun disconnect() {
        connection?.let {
            runCatching { it.context.unbindService(it) }
            disconnectedAt = SystemClock.uptimeMillis()
        }
        connection = null
        pending.keys.toList().forEach { pending.remove(it)?.complete(null) }
    }

    // What the two things that may be waiting on the handler are cancelled by.
    private val RELEASE = Any()
    private val RECONNECT = Any()
}
