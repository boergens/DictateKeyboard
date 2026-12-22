package dev.patrickgold.florisboard.ime.nlp.llm

import android.content.Context
import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import java.io.File
import java.util.Locale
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
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

/** One key press: which key it counted as, and how far from the middle of it and of the next nearest key it was. */
@Serializable
data class LoggedTap(val key: String, val distance: Float? = null, val neighbour: String? = null, val neighbourDistance: Float? = null) {
    /** Whether the finger was nearly as close to the neighbour, which makes a slip likely. Halfway the two are equal. */
    val isClose: Boolean get() = distance != null && neighbourDistance != null && neighbourDistance - distance < 0.35f

    companion object {
        private const val NEIGHBOURS = 8

        /** [points] as [dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace] keeps them, in widths of a key. */
        internal fun of(word: String, points: FloatArray?, layout: KeyProximityInfo.Layout?): List<LoggedTap> = word.mapIndexed { i, char ->
            val x = points?.getOrNull(i * 2) ?: Float.NaN
            val y = points?.getOrNull(i * 2 + 1) ?: Float.NaN
            val own = layout?.indexOf(char) ?: -1
            // No position: a long press, a hardware key, or a word that was not typed in one go.
            if (layout == null || own < 0 || x.isNaN() || y.isNaN()) return@mapIndexed LoggedTap(char.toString())
            // The nearest other letter: what is next to it may be a comma, or the same key on the other half.
            val nearest = IntArray(NEIGHBOURS).let { out -> out.take(layout.nearestKeys(x, y, out)) }
            val other = nearest.firstOrNull { layout.codeAt(it) != layout.codeAt(own) && Character.isLetter(layout.codeAt(it)) }
            LoggedTap(
                key = char.toString(),
                distance = sqrt(layout.sqDistance(own, x, y)),
                neighbour = other?.let { layout.codeAt(it).toChar().toString() },
                neighbourDistance = other?.let { sqrt(layout.sqDistance(it, x, y)) },
            )
        }
    }
}

/** A word that was up for choice. [score] is what decided, null if it was out of the race without a closer look. */
@Serializable
data class LoggedChoice(val word: String, val fingers: Float, val score: Float? = null) {
    val sentence: Float? get() = score?.minus(fingers)
}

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
    }

    val isInDoubt: Boolean get() = outcome != Outcome.NO_DOUBT && !(outcome == Outcome.ENGINE && typed == result)

    fun headline(): String = when {
        undone -> "$typed → $result → $typed (you took it back)"
        outcome == Outcome.PICKED -> "${typed.ifEmpty { "…" }} → $result (you picked it)"
        typed == result -> typed
        else -> "$typed → $result"
    }

    /** The whole story, for reading and for passing on. */
    fun explain(): String = buildString {
        appendLine(
            when (outcome) {
                Outcome.CHANGED -> "The model changed it."
                Outcome.KEPT -> "The model looked at it and left it."
                Outcome.NO_DOUBT -> "Nothing to decide: its keys mean this word only, or nothing known is similar."
                Outcome.TOO_LATE -> "The model did not answer in time, so the keyboard's own engine decided."
                Outcome.ENGINE -> if (typed == result) "The keyboard's own engine left it." else "The keyboard's own engine changed it."
                Outcome.PICKED -> if (position != null) "You took it from the bar, number $position." else "You took it from the bar."
            },
        )
        if (taps.isNotEmpty()) {
            appendLine("Pressed: " + taps.joinToString(" · ") { if (it.isClose) "${it.key} (close to ${it.neighbour})" else it.key })
            val measured = taps.filter { it.isClose }
            if (measured.isNotEmpty()) {
                appendLine("  " + measured.joinToString("; ") {
                    "${it.key} missed by ${it.distance.tidy(2)} of a key, ${it.neighbour} was ${it.neighbourDistance.tidy(2)} away"
                })
            }
        }
        if (before.isNotBlank()) appendLine("Before it: “$before”")
        if (expected.isNotEmpty()) {
            val hit = expected.indexOfFirst { it.equals(result, ignoreCase = true) }
            appendLine("Expected here: ${expected.joinToString(", ")}" + if (hit >= 0) " (right, number ${hit + 1})" else "")
        }
        val judged = choices.filter { it.score != null }.sortedByDescending { it.score }
        if (judged.isNotEmpty()) {
            appendLine("Scores, higher is better (fingers + sentence):")
            for (choice in judged) {
                appendLine("  ${choice.word}: ${choice.score.tidy()} = ${choice.fingers.tidy()} + ${choice.sentence.tidy()}" + when {
                    choice.word != typed -> ""
                    choice.fingers < 0f -> "  ← as typed, but in no dictionary"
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

    /** Brings back what was logged before the app was last closed. Does nothing after the first time. */
    @Synchronized
    fun load(context: Context) {
        if (loaded) return
        loaded = true
        val file = file(context.applicationContext)
        scope.launch {
            val old = runCatching { json.decodeFromString<List<LoggedWord>>(file.readText()) }.getOrNull() ?: return@launch
            _words.update { (it + old).take(SIZE) }
        }
    }

    fun add(context: Context, word: LoggedWord) {
        load(context)
        _words.update { (listOf(word) + it).take(SIZE) }
        save(context)
    }

    /** The last correction, of [typed] to [result], has been taken back. */
    fun markUndone(context: Context, typed: String, result: String) {
        val before = _words.value
        _words.update { undone(it, typed, result) }
        // With the log switched off there is nothing to mark, and what was kept earlier has to stay.
        if (_words.value !== before) save(context)
    }

    internal fun undone(words: List<LoggedWord>, typed: String, result: String): List<LoggedWord> {
        val at = words.take(3).indexOfFirst { it.typed == typed && it.result == result && !it.undone }
        return if (at < 0) words else words.toMutableList().apply { this[at] = this[at].copy(undone = true) }
    }

    fun clear(context: Context) {
        _words.value = emptyList()
        save(context, 0)
    }

    @Synchronized
    private fun save(context: Context, afterMillis: Long = SAVE_AFTER_MILLIS) {
        val file = file(context.applicationContext)
        saving?.cancel()
        saving = scope.launch {
            delay(afterMillis)
            val words = _words.value
            runCatching { if (words.isEmpty()) file.delete() else file.writeText(json.encodeToString(words)) }
        }
    }
}
