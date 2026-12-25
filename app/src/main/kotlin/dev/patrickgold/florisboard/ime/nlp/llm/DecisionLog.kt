package dev.patrickgold.florisboard.ime.nlp.llm

import android.content.Context
import dev.patrickgold.florisboard.ime.nlp.latin.DictFold
import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace
import dev.patrickgold.florisboard.ime.nlp.recording.TypingRecorder
import java.io.File
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.sqrt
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
import kotlinx.serialization.Serializable
import kotlinx.serialization.Transient
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

/**
 * One key press: which key it counted as, and how far from the middle of it and of the next nearest key it was.
 * All lengths are in widths of a key.
 */
@Serializable
data class LoggedTap(
    val key: String,
    val distance: Float? = null,
    val neighbour: String? = null,
    val neighbourDistance: Float? = null,
    /** Where on the [LoggedKeyboard] it was. */
    val x: Float? = null,
    val y: Float? = null,
    /** The length and the width of what the finger covered, null if the phone does not say. */
    val major: Float? = null,
    val minor: Float? = null,
    /** How far that is turned clockwise from upright, in radians. */
    val angle: Float = 0f,
    /** Milliseconds since the first press of the word. */
    val at: Int? = null,
) {
    /** Whether the finger was nearly as close to the neighbour, which makes a slip likely. Halfway the two are equal. */
    val isClose: Boolean get() = distance != null && neighbourDistance != null && neighbourDistance - distance < 0.35f

    /** What the key is called where it is read about. */
    val name: String get() = if (key == " ") "space" else key

    companion object {
        private const val NEIGHBOURS = 8

        /** The nearest letter but one: what is next to that may be a comma, or the same key on the other half. */
        private fun nearestLetter(layout: KeyProximityInfo.Layout, x: Float, y: Float, except: Int): Int? =
            IntArray(NEIGHBOURS).let { out -> out.take(layout.nearestKeys(x, y, out)) }
                .firstOrNull { layout.codeAt(it) != except && Character.isLetter(layout.codeAt(it)) }

        /** [points] as [dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace] keeps them, in widths of a key. */
        internal fun of(
            word: String,
            points: FloatArray?,
            layout: KeyProximityInfo.Layout?,
            contacts: List<TouchTrace.Contact?>? = null,
        ): List<LoggedTap> = word.mapIndexed { i, char ->
            val contact = contacts?.getOrNull(i)
            val at = contacts?.firstNotNullOfOrNull { it }?.let { first -> contact?.let { (it.time - first.time).toInt() } }
            val x = points?.getOrNull(i * 2) ?: Float.NaN
            val y = points?.getOrNull(i * 2 + 1) ?: Float.NaN
            val own = layout?.indexOf(char) ?: -1
            // The space bar is so long that only its height says how well it was hit.
            val bar = if (char == ' ') layout?.boxes.orEmpty().filter { it.code == ' '.code }.minByOrNull { abs(it.left + it.width / 2 - x) } else null
            if (bar != null && layout != null && !x.isNaN()) {
                val letter = nearestLetter(layout, x, y, except = -1)
                return@mapIndexed LoggedTap(
                    key = " ", distance = abs(y - bar.top - bar.height / 2),
                    neighbour = letter?.let { layout.codeAt(it).toChar().toString() }, neighbourDistance = letter?.let { sqrt(layout.sqDistance(it, x, y)) },
                    x = x, y = y, major = contact?.major?.takeIf { it > 0f }, minor = contact?.minor?.takeIf { it > 0f }, angle = contact?.angle ?: 0f, at = at,
                )
            }
            // No position: a long press, a hardware key, or a word that was not typed in one go.
            if (layout == null || own < 0 || x.isNaN() || y.isNaN()) return@mapIndexed LoggedTap(char.toString(), at = at)
            val other = nearestLetter(layout, x, y, except = layout.codeAt(own))
            LoggedTap(
                key = char.toString(),
                distance = sqrt(layout.sqDistance(own, x, y)),
                neighbour = other?.let { layout.codeAt(it).toChar().toString() },
                neighbourDistance = other?.let { sqrt(layout.sqDistance(it, x, y)) },
                x = x,
                y = y,
                major = contact?.major?.takeIf { it > 0f },
                minor = contact?.minor?.takeIf { it > 0f },
                angle = contact?.angle ?: 0f,
                at = at,
            )
        }
    }
}

/** The keys as they were drawn, and as autocorrect knew them, when a word was typed. */
@Serializable
data class LoggedKeyboard(val keys: List<Key>) {
    @Serializable
    data class Key(val code: Int, val left: Float, val top: Float, val width: Float, val height: Float) {
        val centerX: Float get() = left + width / 2
        val centerY: Float get() = top + height / 2
    }

    /** The key a press counted as. There may be two space bars. */
    fun find(tap: LoggedTap): Key? = if (tap.key != " ") find(tap.key.first()) else {
        keys.filter { it.code == ' '.code }.minByOrNull { abs(it.centerX - (tap.x ?: it.centerX)) }
    }

    fun find(char: Char): Key? = keys.firstOrNull { it.code == char.lowercaseChar().code || it.code == char.uppercaseChar().code }

    companion object {
        internal fun of(layout: KeyProximityInfo.Layout?): LoggedKeyboard? = layout?.boxes?.takeIf { it.isNotEmpty() }
            ?.let { boxes -> LoggedKeyboard(boxes.map { Key(it.code, it.left, it.top, it.width, it.height) }) }
    }
}

/** A word that was up for choice. [score] is what decided, null if it was out of the race without a closer look. */
@Serializable
data class LoggedChoice(val word: String, val fingers: Float, val score: Float? = null, val isUnknown: Boolean = false, val speed: Float = 0f) {
    val sentence: Float? get() = score?.minus(fingers)?.minus(speed)
}

/** So little, in the units of the scores, lies between two words that may both have been meant. */
private const val CLOSE = 3f

/** More words than that say nothing more about how one came about. */
private const val SHOWN = 10

/** No finger misses a key by more, in widths of a key. */
private const val SLIP = 1.8f

/** What became of a word when it ended, and why. */
@Serializable
data class LoggedWord(
    val time: Long,
    val typed: String,
    val result: String,
    val outcome: Outcome,
    val taps: List<LoggedTap> = emptyList(),
    val before: String = "",
    val choices: List<LoggedChoice> = emptyList(),
    val lead: Float? = null,
    val neededLead: Float? = null,
    val waitedMillis: Int? = null,
    /** What the word engine would have made of it by itself, null if it was not done with it. */
    val engine: String? = null,
    val model: String? = null,
    /** The words the model expected here before the first letter. */
    val expected: List<String> = emptyList(),
    /** Where in the strip it was taken from, counting from one. */
    val position: Int? = null,
    val undone: Boolean = false,
    @Transient val keyboard: LoggedKeyboard? = null,
    /** How long the user usually took from press to press at the time, in milliseconds. */
    val usualGap: Int? = null,
    /** Which of the keyboards in the file is [keyboard]. */
    internal val keyboardAt: Int = -1,
) {
    enum class Outcome {
        /** The model found a better word and was sure enough. */
        CHANGED,
        /** The model was asked and left the word as it was. */
        KEPT,
        /** Nobody was asked, and it stayed: a word like any other. */
        NO_DOUBT,
        /** The model was asked and did not answer in time, so the engine decided. */
        TOO_LATE,
        /** The engine decided, because there was no model or it had not been asked. */
        ENGINE,
        /** The user tapped it in the strip. */
        PICKED,
        /** It was read out of all its presses while it was typed. */
        READ,
    }

    val isInDoubt: Boolean get() = when (outcome) {
        Outcome.NO_DOUBT -> false
        Outcome.ENGINE -> typed != result
        // Every word is read. In doubt are those that came out differently, or nearly did.
        Outcome.READ -> typed != result || undone || choices.sortedByDescending { it.score }.let { it.size > 1 && it[0].score!! - it[1].score!! < CLOSE }
        else -> true
    }

    /** The keys that [result] says were meant, by the place in the word of the press that missed them. */
    fun meantKeys(): Map<Int, LoggedKeyboard.Key> {
        if (keyboard == null || result.length != typed.length) return emptyMap()
        return typed.indices.mapNotNull { i ->
            val wanted = DictFold.foldAccents(result[i].toString()).singleOrNull() ?: return@mapNotNull null
            val tap = taps.getOrNull(i)?.takeIf { it.x != null && it.y != null } ?: return@mapNotNull null
            if (DictFold.foldAccents(typed[i].toString()) == wanted.toString()) return@mapNotNull null
            // Farther off than that no finger slipped: two letters were swapped, or it is another word altogether.
            keyboard.find(wanted)?.takeIf { hypot(it.centerX - tap.x!!, it.centerY - tap.y!!) < SLIP }?.let { i to it }
        }.toMap()
    }

    fun headline(): String = when {
        undone -> "$typed → $result → $typed (you took it back)"
        outcome == Outcome.PICKED -> "${typed.ifEmpty { "…" }} → $result (you picked it)"
        typed == result -> typed
        else -> "$typed → $result"
    }

    /** How long it usually took from one press to the next, long pauses left out; null if that is not known. */
    private fun gap(): Int? = taps.mapNotNull { it.at }.zipWithNext { a, b -> b - a }.filter { it in 1..900 }
        .takeIf { it.isNotEmpty() && usualGap != null }?.sorted()?.let { it[it.size / 2] }

    /** The whole story, for reading and for passing on. */
    fun explain(): String = buildString {
        appendLine(
            when (outcome) {
                Outcome.CHANGED -> "The model changed it."
                Outcome.KEPT -> "The model looked at it and left it."
                Outcome.NO_DOUBT -> "Nothing to decide: its keys mean this word only, or nothing known is similar."
                Outcome.TOO_LATE -> "The model did not answer in time, so the keyboard's own engine decided."
                Outcome.ENGINE -> if (typed == result) "The keyboard's own engine left it." else "The keyboard's own engine changed it."
                Outcome.READ -> if (typed == result) "Read as typed." else if (' ' in typed) "Made one word of two: the space was more likely a slip." else "Read out of all presses together."
                Outcome.PICKED -> if (position != null) "You took it from the bar, number $position." else "You took it from the bar."
            },
        )
        if (taps.isNotEmpty()) {
            appendLine("Pressed: " + taps.joinToString(" · ") { if (it.isClose) "${it.name} (close to ${it.neighbour})" else it.name })
            val measured = taps.filter { it.isClose }
            if (measured.isNotEmpty()) {
                appendLine("  " + measured.joinToString("; ") {
                    "${it.name} missed by ${it.distance.tidy(2)} of a key, ${it.neighbour} was ${it.neighbourDistance.tidy(2)} away"
                })
            }
        }
        gap()?.let { gap ->
            appendLine("Speed: $gap ms from press to press" + (usualGap?.let { usual ->
                ", usually $usual" + if (gap < usual * 0.85) ", so more likely a common word" else if (gap > usual * 1.2) ", so more likely a rare word or as typed" else ""
            } ?: ""))
        }
        if (before.isNotBlank()) appendLine("Before it: “$before”")
        if (expected.isNotEmpty()) {
            val hit = expected.indexOfFirst { it.equals(result, ignoreCase = true) }
            appendLine("Expected here: ${expected.joinToString(", ")}" + if (hit >= 0) " (right, number ${hit + 1})" else "")
        }
        val judged = choices.filter { it.score != null }.sortedByDescending { it.score }
        if (judged.isNotEmpty()) {
            val isSpeed = judged.any { abs(it.speed) >= 0.05f }
            appendLine("Scores, higher is better (fingers + sentence${if (isSpeed) " + speed" else ""}):")
            for (choice in judged.take(SHOWN)) {
                appendLine("  ${choice.word}: ${choice.score.tidy()} = ${choice.fingers.tidy()} + ${choice.sentence.tidy()}${if (isSpeed) " + ${choice.speed.tidy()}" else ""}" + when {
                    choice.word != typed -> ""
                    choice.isUnknown || choice.fingers < 0f && outcome != Outcome.READ -> "  ← as typed, but in no dictionary"
                    else -> "  ← as typed"
                })
            }
            val hopeless = choices.filter { it.score == null }.map { it.word }
            if (hopeless.isNotEmpty()) appendLine("  no chance from their first letters on: ${hopeless.joinToString(", ")}")
        }
        if (lead != null && neededLead != null && judged.isNotEmpty() && judged.first().word != typed) {
            appendLine("“${judged.first().word}” was ahead by ${lead.tidy()}; it takes ${neededLead.tidy()} to change a word unasked.")
        }
        if (engine != null && (outcome == Outcome.CHANGED || outcome == Outcome.KEPT)) {
            appendLine(if (engine == result) "The engine alone would have done the same." else "The engine alone would have written “$engine”.")
        }
        if (model != null) append("$model" + (waitedMillis?.let { ", space waited $it ms" } ?: ""))
    }.trimEnd()

    private fun Float?.tidy(digits: Int = 1): String {
        val text = String.format(Locale.ENGLISH, "%.${digits}f", this ?: return "?")
        // A proper minus, and none in front of a zero.
        return if (text.startsWith("-") && text.any { it in '1'..'9' }) "−" + text.drop(1) else text.removePrefix("-")
    }
}

/**
 * Remembers how the last words came about, for somebody who wonders why the keyboard wrote what it wrote.
 *
 * It holds what was typed, so it is off until it is switched on, stays on the phone, is left out of backups,
 * and never hears of a password or of anything typed in incognito mode (the callers see to that).
 */
object DecisionLog {
    private const val SIZE = 300
    private const val SAVE_AFTER_MILLIS = 3_000L

    /** One thing at a time, or an old list could be written over a newer one. */
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO.limitedParallelism(1))
    private val json = Json { ignoreUnknownKeys = true }
    private val _words = MutableStateFlow<List<LoggedWord>>(emptyList())

    /** Newest first. */
    val words: StateFlow<List<LoggedWord>> = _words.asStateFlow()

    private var loaded = false
    private var saving: Job? = null

    private fun file(context: Context) = File(context.noBackupFilesDir, "decision-log.json")

    /** Every keyboard is kept once, because hundreds of words are typed on the same one. */
    @Serializable
    private class LogFile(val keyboards: List<LoggedKeyboard>, val words: List<LoggedWord>)

    internal fun encode(words: List<LoggedWord>): String {
        val keyboards = words.mapNotNull { it.keyboard }.distinct()
        val places = keyboards.withIndex().associate { (i, keyboard) -> keyboard to i }
        return json.encodeToString(LogFile(keyboards, words.map { it.copy(keyboardAt = places[it.keyboard] ?: -1) }))
    }

    internal fun decode(text: String): List<LoggedWord> {
        // Until version 18 it was the words alone.
        if (text.startsWith("[")) return json.decodeFromString<List<LoggedWord>>(text)
        val file = json.decodeFromString<LogFile>(text)
        return file.words.map { it.copy(keyboard = file.keyboards.getOrNull(it.keyboardAt), keyboardAt = -1) }
    }

    /**
     * [words] for reading, and behind that all there is to know about them, for whoever wants to see them typed
     * again: where and when every press came down, and where the keys were. [decode] reads what follows [DATA].
     */
    internal fun report(words: List<LoggedWord>): String =
        words.joinToString("\n\n") { it.headline() + "\n" + it.explain() } + "\n\n" + DATA + encode(words)

    internal const val DATA = "All of it, presses in widths of a key: "

    /** A file with the [report] on [words], to be shared. */
    suspend fun export(context: Context, words: List<LoggedWord>): File = withContext(Dispatchers.IO) {
        val folder = TypingRecorder.excerpts(context).apply { mkdirs() }
        exports(context).forEach { it.delete() }
        val now = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd-HHmm"))
        File(folder, "$EXPORT$now.txt").apply { writeText(report(words)) }
    }

    private const val EXPORT = "decision-log-"
    private fun exports(context: Context) = TypingRecorder.excerpts(context).listFiles { _, name -> name.startsWith(EXPORT) }.orEmpty()

    /** Brings back what was logged before the app was last closed. Does nothing after the first time. */
    @Synchronized
    fun load(context: Context) {
        if (loaded) return
        loaded = true
        val file = file(context.applicationContext)
        scope.launch {
            val old = runCatching { decode(file.readText()) }.getOrNull() ?: return@launch
            _words.update { words -> (words + old).distinctBy { it.time }.take(SIZE) }
        }
    }

    fun add(context: Context, word: LoggedWord) {
        load(context)
        _words.update { added(it, word) }
        save(context)
    }

    internal fun added(words: List<LoggedWord>, word: LoggedWord): List<LoggedWord> {
        // One keyboard for all the words typed on it, and a time that no other word has: the screen tells them apart by it.
        val keyboard = words.firstOrNull()?.keyboard?.takeIf { it == word.keyboard } ?: word.keyboard
        val time = maxOf(word.time, (words.maxOfOrNull { it.time } ?: 0) + 1)
        return (listOf(word.copy(time = time, keyboard = keyboard)) + words).take(SIZE)
    }

    /** The last correction, of [typed] to [result], has been taken back. */
    fun markUndone(context: Context, typed: String, result: String) {
        val before = _words.value
        _words.update { undone(it, typed, result) }
        // With the log switched off there is nothing to mark, and what was kept earlier has to stay.
        if (_words.value !== before) save(context)
    }

    /** The last word, [typed] on the keys, has become [after] instead of [before] once the model had looked again. */
    fun amend(context: Context, typed: String, before: String, after: String) {
        val old = _words.value
        _words.update { words ->
            val at = words.take(2).indexOfFirst { it.typed == typed && it.result == before && !it.undone }
            if (at < 0) words else words.toMutableList().apply { this[at] = this[at].copy(result = after) }
        }
        if (_words.value !== old) save(context)
    }

    internal fun undone(words: List<LoggedWord>, typed: String, result: String): List<LoggedWord> {
        val at = words.take(3).indexOfFirst { it.typed == typed && it.result == result && !it.undone }
        return if (at < 0) words else words.toMutableList().apply { this[at] = this[at].copy(undone = true) }
    }

    fun clear(context: Context) {
        _words.value = emptyList()
        scope.launch { exports(context).forEach { it.delete() } }
        save(context, 0)
    }

    @Synchronized
    private fun save(context: Context, afterMillis: Long = SAVE_AFTER_MILLIS) {
        val file = file(context.applicationContext)
        saving?.cancel()
        saving = scope.launch {
            delay(afterMillis)
            val words = _words.value
            runCatching { if (words.isEmpty()) file.delete() else file.writeText(encode(words)) }
        }
    }
}
