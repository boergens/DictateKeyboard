package dev.patrickgold.florisboard.ime.nlp.recording

import android.content.Context
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.view.MotionEvent
import dev.patrickgold.florisboard.BuildConfig
import dev.patrickgold.florisboard.ime.editor.FlorisEditorInfo
import dev.patrickgold.florisboard.ime.nlp.llm.Decoded
import dev.patrickgold.florisboard.ime.nlp.reading.LiveReader
import dev.patrickgold.florisboard.ime.text.keyboard.TextKey
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.abs
import kotlin.math.roundToLong
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.JsonPrimitive

/**
 * Keeps everything that happens on the keyboard as it is, for a user who wants to know how they really type: every
 * contact with the glass with its place, size and moment, where the keys were, and what the text became.
 *
 * It holds all that was typed, so it is off unless the user or the maker of a private build says otherwise, stays
 * in the app's own folder, is left out of backups, and leaves the phone only when the user saves or shares a copy, or
 * asks for it with a word in a build that has somewhere to send it to ([SituationReport]). Of password
 * fields, incognito mode and terminals, where nobody can tell a password from a command, only the fact is recorded.
 */
object TypingRecorder {
    private const val TAG = "TypingRecorder"
    private const val PAUSE_MILLIS = 2_000L
    private const val MOST_WAITING = 300_000

    /** What stands before the cursor is recorded this far after every key, and all that the model reads once per field. */
    private const val TAIL = 32
    private const val HEAD = 256

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val lines = Channel<String>(Channel.UNLIMITED)
    private val guard = Mutex()
    private lateinit var files: RecordingFiles

    @Volatile private var isStarted = false

    /** Whether to record at all. */
    @Volatile var isOn = false

    /** Whether what is going on now is none of anybody's business. */
    @Volatile private var isPrivate: () -> Boolean = { true }

    /** Whether what is going on now may be recorded, were it switched on. */
    internal val mayRecord: Boolean get() = isStarted && !isPrivate()

    /** What went wrong last, for the settings to show: a recording that fails must not do so in silence. */
    @Volatile var problem: String? = null
        private set

    @Synchronized
    fun start(context: Context, isPrivate: () -> Boolean) {
        if (isStarted) return
        this.isPrivate = isPrivate
        isStarted = true
        files = RecordingFiles(File(context.applicationContext.noBackupFilesDir, "typing")) { LocalDate.now().toString() }
        scope.launch {
            while (true) {
                val first = lines.receive()
                guard.withLock { waiting += first }
                // A few seconds' worth at once.
                delay(PAUSE_MILLIS)
                write()
            }
        }
    }

    /** What is still to be written. It stays here if that fails, for as long as there is room. */
    private val waiting = ArrayList<String>()

    private suspend fun write() = guard.withLock {
        while (true) waiting += lines.tryReceive().getOrNull() ?: break
        try {
            files.append(waiting)
            waiting.clear()
            problem = null
        } catch (e: Exception) {
            Log.e(TAG, "The recording cannot be written", e)
            problem = e.message ?: e.toString()
            if (waiting.size > MOST_WAITING) waiting.subList(0, waiting.size - MOST_WAITING).clear()
        }
    }

    /** Nobody knows how long the keyboard lives once it is hidden, so nothing waits any longer. */
    fun flush() { if (isStarted) scope.launch { write() } }

    // --- What happens -----------------------------------------------------------------------------------

    private inline fun record(what: String, at: Long = SystemClock.uptimeMillis(), fill: StringBuilder.() -> Unit) {
        if (!isOn || !isStarted) return
        val line = StringBuilder(160).append("{\"t\":").append(at).append(",\"e\":\"").append(what).append('"')
        line.fill()
        lines.trySend(line.append('}').toString())
    }

    private fun StringBuilder.put(name: String, value: String) { append(",\"").append(name).append("\":").append(JsonPrimitive(value).toString()) }
    private fun StringBuilder.put(name: String, value: Long) { append(",\"").append(name).append("\":").append(value) }
    private fun StringBuilder.put(name: String, value: Int) = put(name, value.toLong())
    private fun StringBuilder.put(name: String, value: Float) { append(",\"").append(name).append("\":").number(value) }
    private fun StringBuilder.number(value: Float): StringBuilder =
        if (value.isNaN() || value.isInfinite()) append("null") else thousandths((value * 1000.0).roundToLong())

    /** By hand, because a finger makes thousands of numbers a second and all of them are written on the main thread. */
    internal fun StringBuilder.thousandths(value: Long): StringBuilder {
        if (value < 0) append('-')
        val size = abs(value)
        append(size / 1000)
        val rest = (size % 1000).toInt()
        if (rest != 0) {
            append('.').append(rest / 100)
            if (rest % 100 != 0) append(rest / 10 % 10)
            if (rest % 10 != 0) append(rest % 10)
        }
        return this
    }

    /** The keyboard has opened on a field. [before] is the text in front of the cursor. */
    fun field(info: FlorisEditorInfo, before: String, languages: List<String>) {
        val isHidden = isPrivate()
        lastKeys = 0
        lastEarlier = null
        record("field") {
            put("wall", System.currentTimeMillis())
            put("app", BuildConfig.VERSION_NAME)
            put("phone", "${Build.MODEL} ${Build.VERSION.SDK_INT}")
            if (isHidden) {
                put("hidden", 1)
            } else {
                put("in", info.packageName.orEmpty())
                put("type", info.base.inputType)
                put("options", info.base.imeOptions)
                put("languages", languages.joinToString(","))
                put("before", before.takeLast(HEAD))
            }
        }
    }

    private var lastKeys = 0

    /** A finger on the letters, in the pixels in which [keys] have their places. */
    fun touch(event: MotionEvent, keys: () -> Iterator<TextKey>, keyAt: (Float, Float) -> TextKey?) {
        if (!isOn || event.eventTime == 0L || isPrivate()) return
        val what = when (event.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_DOWN -> "down"
            MotionEvent.ACTION_UP, MotionEvent.ACTION_POINTER_UP -> "up"
            MotionEvent.ACTION_MOVE -> "move"
            MotionEvent.ACTION_CANCEL -> "cancel"
            else -> return
        }
        if (what == "down") keysIfNew(keys)
        if (what != "move") return point(what, event, event.actionIndex, keyAt)
        for (i in 0 until event.pointerCount) {
            // The screen looks more often than it tells.
            for (h in 0 until event.historySize) record("move", event.getHistoricalEventTime(h)) {
                place(
                    event.getPointerId(i), event.getHistoricalX(i, h), event.getHistoricalY(i, h), event.getHistoricalTouchMajor(i, h),
                    event.getHistoricalTouchMinor(i, h), event.getHistoricalOrientation(i, h), event.getHistoricalPressure(i, h), event.getHistoricalSize(i, h),
                )
            }
            point(what, event, i, keyAt)
        }
    }

    private fun point(what: String, event: MotionEvent, i: Int, keyAt: (Float, Float) -> TextKey?) = record(what, event.eventTime) {
        place(
            event.getPointerId(i), event.getX(i), event.getY(i), event.getTouchMajor(i),
            event.getTouchMinor(i), event.getOrientation(i), event.getPressure(i), event.getSize(i),
        )
        if (what == "down") keyAt(event.getX(i), event.getY(i))?.let { put("key", it.computedData.code) }
    }

    private fun StringBuilder.place(id: Int, x: Float, y: Float, major: Float, minor: Float, angle: Float, pressure: Float, size: Float) {
        put("id", id); put("x", x); put("y", y); put("major", major); put("minor", minor); put("angle", angle); put("pressure", pressure); put("size", size)
    }

    private fun keysIfNew(keys: () -> Iterator<TextKey>) {
        val all = keys().asSequence().filter { it.isVisible && it.touchBounds.width > 0f }.toList()
        val print = all.fold(17) { sum, key ->
            ((sum * 31 + key.computedData.code) * 31 + key.touchBounds.left.toBits()) * 31 + key.touchBounds.top.toBits()
        }
        if (print == lastKeys) return
        lastKeys = print
        record("keys") {
            append(",\"keys\":[")
            all.forEachIndexed { i, key ->
                if (i > 0) append(',')
                append('[').append(key.computedData.code)
                // As it is drawn, and then as it catches presses: left, top, width, height.
                for (box in listOf(key.visibleBounds, key.touchBounds)) {
                    for (value in floatArrayOf(box.left, box.top, box.width, box.height)) append(',').number(value)
                }
                append(']')
            }
            append(']')
        }
    }

    /** A key has done what it does, and [before] is the text in front of the cursor since then. */
    fun key(code: Int, before: String) { if (!isPrivate()) record("key") { put("code", code); put("text", before.takeLast(TAIL)) } }

    /** A word that was read out of its presses has ended. */
    internal fun word(end: LiveReader.Ending) {
        if (isPrivate()) return
        record("word") {
            put("typed", end.typed); put("shown", end.shown); put("result", end.text); put("gap", end.usualGap)
            append(",\"presses\":[")
            end.presses.forEachIndexed { i, press ->
                if (i > 0) append(',')
                append('[').number(press.x).append(',').number(press.y).append(',').number(press.haste).append(',').append(press.contact?.time ?: 0).append(']')
            }
            append("],\"choices\":[")
            end.candidates.forEachIndexed { i, word ->
                if (i > 0) append(',')
                append('[').append(JsonPrimitive(word.text).toString())
                for (value in floatArrayOf(word.surprise, word.fingers, word.speed)) append(',').number(value)
                append(']')
            }
            append(']')
        }
    }

    private var lastEarlier: String? = null

    /**
     * The model is asked what the last [presses] mean behind [context], or do mean when it [isOver]. [earlier] is what it
     * reads in front of that, thousands of characters that rarely change, so they get a line of their own when they do.
     */
    internal fun asked(presses: Int, isOver: Boolean, earlier: String, context: String) {
        if (!isOn || isPrivate()) return
        if (earlier != lastEarlier) {
            lastEarlier = earlier
            record("earlier") { put("text", earlier) }
        }
        record("ask") { put("presses", presses); put("over", if (isOver) 1 else 0); put("context", context) }
    }

    /** What came back to that, null if nothing did. */
    internal fun answered(presses: Int, isOver: Boolean, answer: Decoded.Answer?) {
        if (isPrivate()) return
        record("answer") {
            put("presses", presses); put("over", if (isOver) 1 else 0)
            if (answer == null) return@record
            put("runs", answer.runs); put("ms", answer.millis)
            append(",\"words\":[")
            answer.words.forEachIndexed { i, word ->
                if (i > 0) append(',')
                append('[').append(JsonPrimitive(word.text).toString()).append(',').append(JsonPrimitive(word.begun).toString())
                for (value in floatArrayOf(word.score, word.fingers, word.sentence)) append(',').number(value)
                append(",[").append(word.pieces.joinToString(",") { JsonPrimitive(it).toString() }).append("]]")
            }
            append(']')
        }
    }

    /** Something else has happened to a word: `unread`, `improved`, `undone`, `picked`, `glided`. */
    fun change(what: String, from: String, to: String) { if (!isPrivate()) record(what) { put("from", from); put("to", to) } }

    // --- For the settings -------------------------------------------------------------------------------

    internal suspend fun summary(): RecordingFiles.Summary = withContext(Dispatchers.IO) {
        guard.withLock { files.summary { "\"e\":\"down\"" in it } }
    }

    suspend fun export(out: OutputStream) = withContext(Dispatchers.IO) {
        // What has not been written yet belongs to it as well.
        write()
        guard.withLock { files.export(out, ABOUT) }
    }

    /**
     * A file to be shared with what has happened in the last [minutes], null if nothing was typed in them. It is
     * thrown away when the next one is made, or by [tidy].
     */
    suspend fun excerpt(context: Context, minutes: Int): File? = withContext(Dispatchers.IO) {
        val recent = recent(minutes)
        val folder = excerpts(context).apply { deleteRecursively() }
        if (recent.none { "\"e\":\"down\"" in it || "\"e\":\"key\"" in it }) return@withContext null
        check(folder.mkdirs()) { "cannot make $folder" }
        val now = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd-HHmm"))
        File(folder, "typing-$now-last-$minutes-minutes.zip").also { file ->
            file.writeBytes(zip(listOf("README.txt" to "Only the last $minutes minutes of this, and what the model had been told by then:\n\n$ABOUT", "recent.jsonl" to recent.joinToString("\n", postfix = "\n"))))
        }
    }

    /** What has happened in the last [minutes], up to this moment. */
    internal suspend fun recent(minutes: Int): List<String> = withContext(Dispatchers.IO) {
        write()
        guard.withLock { files.recent(System.currentTimeMillis() - minutes * 60_000L) }
    }

    /** Files with these names and texts in one. */
    internal fun zip(files: List<Pair<String, String>>): ByteArray = ByteArrayOutputStream().also { out ->
        ZipOutputStream(out).use { zip ->
            for ((name, text) in files) {
                zip.putNextEntry(ZipEntry(name))
                zip.write(text.toByteArray())
                zip.closeEntry()
            }
        }
    }.toByteArray()

    /** Throws away what was made to be shared a while ago. Not at once: a mail may still be waiting to be sent. */
    suspend fun tidy(context: Context) = withContext(Dispatchers.IO) {
        excerpts(context).listFiles().orEmpty().filter { it.lastModified() < System.currentTimeMillis() - 3_600_000L }.forEach { it.delete() }
    }

    /** The place that res/xml/file_paths.xml opens to the app something is shared with. */
    internal fun excerpts(context: Context) = File(context.cacheDir, "typing-excerpt")

    /** To be told when the user throws everything away: it is meant for what is kept beside the recording, too. */
    @Volatile var onDelete: () -> Unit = {}

    /** Keeps [text] beside the recording under [name], in the place of what was there before. It goes when the recording is deleted. */
    fun keep(name: String, text: String) {
        if (isStarted) scope.launch { guard.withLock { runCatching { files.keep(name, text) }.onFailure { Log.w(TAG, "$name cannot be kept", it) } } }
    }

    suspend fun kept(name: String): String? = withContext(Dispatchers.IO) { if (isStarted) guard.withLock { files.kept(name) } else null }

    suspend fun delete(context: Context) = withContext(Dispatchers.IO) {
        withContext(Dispatchers.Main) { onDelete() }
        guard.withLock {
            excerpts(context).deleteRecursively()
            while (lines.tryReceive().isSuccess) Unit
            waiting.clear()
            files.delete()
        }
    }

    internal const val ABOUT = """Everything that was typed on the keyboard, raw. THIS CONTAINS ALL THE TEXT. Keep it to yourself.

A file for each day (.gz ones are packed), a JSON object on each line, in the order in which things happened.
"t" is a time in milliseconds since the phone was started, its sleep not counted; "e" says what it is:

field   The keyboard opened. "wall" is the time of day of this very moment in milliseconds since 1970; "in" the app,
        "before" the text in front of the cursor. "hidden": a password, incognito mode or a terminal, nothing else is kept.
keys    The keys from now on: [code, then left, top, width, height as drawn, then the same as they catch presses], pixels.
down, move, up, cancel
        A finger ("id"), "x" and "y" in the same pixels, "major" and "minor" the axes of the contact in pixels,
        "angle" in radians clockwise from upright, "pressure" and "size" as the phone says. "key" is the code of the key hit.
key     A key has done what it does; "text" is the end of the text before the cursor since then. -7 deletes.
word    A word has ended. "typed" on the keys, "result" in the text; "presses": [x, y in widths of a key, haste, time];
        "choices": [word, surprise, what of it is due to the fingers, what to the speed]; "gap" the usual time between presses.
earlier What was written before in the same app, in up to a month: the model reads it in front of everything it is asked from now on.
ask     The language model is asked what so many "presses", the last ones that are open to change, may mean behind "context", or do
        mean if it is "over". What the context has in brackets on a line of its own is what the model is told about a deletion.
answer  What came back: "words": [word, as much of it as was pressed, score, what of it is due to the fingers and to the
        sentence, [its pieces]]; "runs": how often the model was run for it, "ms": how long that took.
unread  A word that was not read that way has ended: "from" what was typed "to" what became of it.
improved, undone, picked, glided
        A word was changed after its end, a correction taken back, a word taken from the strip, or drawn.
"""
}
