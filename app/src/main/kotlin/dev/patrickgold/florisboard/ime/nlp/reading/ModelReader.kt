package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace
import dev.patrickgold.florisboard.ime.nlp.llm.Decoded
import kotlin.math.max
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch

/**
 * Has the language model alone read the words out of the presses. There is no dictionary and no language here: every
 * press goes to the model as how likely it was meant for each letter, and the model spells what explains them best.
 *
 * Nobody waits for it. A letter stands there as it was hit until the answer comes, which may change it and those before
 * it. When a word ends, the model has the last say on it, even if the next one has been begun by then.
 *
 * Everything is to be called on the thread of [scope].
 */
internal class ModelReader(
    private val editor: LiveReader.Editor,
    private val model: Model,
    private val scope: CoroutineScope,
    private val costs: Costs = Costs(),
) : WordReader {
    /** The language model. Null when it has nothing to say. */
    interface Model {
        /** What the presses mean behind [context]; while the word is not over, what they may become. */
        suspend fun decode(context: String, presses: Evidence, isOver: Boolean): Decoded.Answer?

        /** The likeliest next words. Asked early, so that the text has been read by the time a word begins. */
        suspend fun predict(context: String, count: Int): List<String>
    }

    /** Presses as the model gets to see them: 26 log-probabilities for each, and whether it hit the same key as the one before. */
    class Evidence(val letters: FloatArray, val again: BooleanArray) { val count: Int get() = again.size }

    override var onChange: () -> Unit = {}
    override var onImproved: (typed: String, before: String, after: String) -> Unit = { _, _, _ -> }
    override var onSettled: (LiveReader.Ending) -> Unit = {}

    /** A word on its way behind [context]; [shown] is what stands in the text for [presses]. */
    private class Word(var context: String, val layout: KeyProximityInfo.Layout, val expected: List<String>) {
        val presses = ArrayList<Press>()
        val typed: String get() = String(CharArray(presses.size) { presses[it].char })
        val isCapital: Boolean get() = presses.firstOrNull()?.char?.isUpperCase() == true
        var shown = ""

        /** The last answer, and how many presses it was about. */
        var answer: Decoded.Answer? = null
        var answered = 0

        /** Goes up when a press is taken back: answers from before that are about other presses. */
        var version = 0
        var takenBack = 0
        var lastAt = 0L
        val gaps = ArrayList<Long>()

        fun written(text: String) = if (isCapital) text.replaceFirstChar { it.uppercaseChar() } else text
    }

    private var word: Word? = null
    private var place: String? = null
    private var predictions: List<String> = emptyList()
    private var isAsking = false
    private var isStale = false
    private val trusted = HashSet<String>()

    override val typed: String? get() = current()?.typed

    private fun current(): Word? = word?.takeIf { it.shown == editor.word }

    override fun arrive(context: String) {
        if (context == place) return
        place = context
        predictions = emptyList()
        scope.launch {
            val words = model.predict(context, PREDICTIONS)
            if (place != context) return@launch
            predictions = words
            if (word == null) onChange()
        }
    }

    // --- While a word is typed --------------------------------------------------------------------------

    override fun press(
        char: Char, x: Float, y: Float, layout: KeyProximityInfo.Layout, context: String?, at: Long, contact: TouchTrace.Contact?,
    ): Boolean {
        var now = current()
        if (now == null) {
            word = null
            if (context == null || editor.word.isNotEmpty()) return false
            now = Word(context, layout, predictions.takeIf { place == context }.orEmpty())
            word = now
        } else if (char.isUpperCase()) {
            // A capital inside a word was put there on purpose, and so was the rest.
            editor.rewrite(now.typed + char)
            word = null
            return true
        }
        if (now.presses.size >= LONGEST) { giveBack(); return false }
        val isCareful = now.takenBack > 0
        if (isCareful) now.takenBack--
        if (at > 0 && now.lastAt > 0) now.gaps += at - now.lastAt
        now.lastAt = at
        now.presses += Press(char, x, y, isSure = isCareful, contact = contact)
        editor.append(char.toString())
        now.shown += char
        onChange()
        ask()
        return true
    }

    override fun takeBack(): Int {
        val now = current() ?: return 0
        now.presses.removeAt(now.presses.size - 1)
        now.version++
        now.takenBack++
        now.shown = if (now.presses.isEmpty()) "" else now.shown.dropLast(1).ifEmpty { now.typed }
        editor.rewrite(now.shown)
        if (now.presses.isEmpty()) word = null
        onChange()
        ask()
        return 1
    }

    /** One question at a time, and always about all the presses there are when it is put. */
    private fun ask() {
        val now = word ?: return
        if (now.presses.isEmpty() || now.typed.lowercase() in trusted) return
        if (isAsking) { isStale = true; return }
        isAsking = true
        // Put together here and not once it is sent off: by then there may be more presses, and the answer would be
        // counted for fewer than it is about.
        val presses = evidence(now.presses, now.layout, costs)
        val context = now.context
        val count = presses.count
        val version = now.version
        scope.launch {
            val answer = try { model.decode(context, presses, isOver = false) } finally { isAsking = false }
            if (answer != null && answer.words.isNotEmpty() && word === now && now.version == version) {
                now.answer = answer
                now.answered = count
                show(now)
                onChange()
            }
            if (isStale) { isStale = false; ask() }
        }
    }

    /** The best answer as far as it goes, and the letters as they were hit for the presses since. */
    private fun show(now: Word) {
        if (now !== current()) return
        val best = now.answer?.words?.firstOrNull() ?: return
        // Something has to be seen of the presses, even if they were most likely stray ones.
        val shown = now.written(best.begun.ifEmpty { now.typed.take(now.answered) } + now.typed.drop(now.answered))
        if (shown == now.shown) return
        editor.rewrite(shown)
        now.shown = shown
    }

    override fun trust(word: String) { trusted += word.lowercase() }

    override fun letGo() { word = null }

    override fun giveBack() {
        current()?.let { if (it.shown != it.typed) editor.rewrite(it.typed) }
        letGo()
    }

    /** What is still open about the last word is about to be answered, and is no less true for another key. */
    override fun settle() = Unit

    // --- When it ends -----------------------------------------------------------------------------------

    override fun finish(space: Press?): LiveReader.Ending? {
        val now = current() ?: return null
        word = null
        val isTrusted = now.typed.lowercase() in trusted
        if (!isTrusted) scope.launch { settle(now) }
        return ending(now, now.shown, now.answer, isOpen = !isTrusted)
    }

    private fun ending(now: Word, text: String, answer: Decoded.Answer?, isOpen: Boolean) = LiveReader.Ending(
        text = text, shown = now.shown, typed = now.typed,
        candidates = answer?.words.orEmpty().map { PressReader.Word(now.written(it.text), -it.score, -it.fingers, if (it.text == now.typed) -1 else 0) },
        expected = now.expected, usualGap = 0, presses = now.presses, isOpen = isOpen, context = now.context,
    )

    /** The model's last word on [ended], now that no more letters come. */
    private suspend fun settle(ended: Word) {
        val answer = model.decode(ended.context, evidence(ended.presses, ended.layout, costs), isOver = true)
        val best = answer?.words?.firstOrNull()?.text?.let(ended::written) ?: ended.shown
        val next = word
        val before = ended.shown
        if (best != before) {
            val isWritten = if (next == null) editor.replaceFinished(before, best) else {
                next === current() && editor.join("$before ${next.shown}", "$best ${next.shown}")
            }
            if (!isWritten) return onSettled(ending(ended, before, answer, isOpen = false))
            // Whoever is being asked about the next word is told the wrong text.
            if (next != null && next.context.endsWith(before)) {
                next.context = next.context.removeSuffix(before) + best
                next.version++
                ask()
            }
            if (next == null) onImproved(ended.typed, before, best)
        }
        onSettled(ending(ended, best, answer, isOpen = false))
    }

    override fun offers(count: Int): List<String> {
        val now = current()
        if (now != null) {
            val words = now.answer?.words.orEmpty().map { now.written(it.text) }
            // What the keys said comes first where it is not what stands there, for whoever meant it.
            return (listOf(now.typed).filter { it != now.shown } + words).distinct().take(count)
        }
        return if (editor.word.isEmpty()) predictions.take(count) else emptyList()
    }

    companion object {
        private const val PREDICTIONS = 6

        /** What has more letters is no word. */
        private const val LONGEST = 40

        /** What every press says about every letter, by where it came down: the same as [PressReader] has it. */
        fun evidence(presses: List<Press>, layout: KeyProximityInfo.Layout, costs: Costs): Evidence {
            val keys = IntArray(26) { layout.indexOf('a' + it) }
            val letters = FloatArray(presses.size * 26)
            presses.forEachIndexed { i, press ->
                val hit = press.char.lowercaseChar()
                val isBlind = press.isSure || press.x.isNaN()
                val nearest = if (isBlind) 0f else layout.nearestSqDistance(press.x, press.y)
                for (k in 0 until 26) letters[i * 26 + k] = when {
                    'a' + k == hit -> 0f
                    isBlind -> costs.letter * 1.5f
                    keys[k] < 0 -> costs.letter
                    else -> max(costs.change - (layout.sqDistance(keys[k], press.x, press.y) - nearest) / (2 * costs.scatter), costs.letter)
                }
            }
            return Evidence(letters, BooleanArray(presses.size) { it > 0 && presses[it].char.equals(presses[it - 1].char, ignoreCase = true) })
        }
    }
}
