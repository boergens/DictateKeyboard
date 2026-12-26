package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace
import dev.patrickgold.florisboard.ime.nlp.llm.Decoded
import kotlin.math.max
import kotlin.math.min
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch

/**
 * Has the language model alone read a text out of a stream of presses. There is no dictionary, no language, and nobody
 * who says where words begin: the space bar is a key like the others, as easily missed and as easily hit by mistake.
 * Every press goes to the model as how likely it was meant for each letter and for the space, and it finds the text that
 * explains them all best.
 *
 * What the last [OPEN] touches have written may still change with every new one. The words before them are fixed. Nobody
 * waits for the model: a letter stands as it was hit until the answer comes.
 *
 * Everything is to be called on the thread of [scope].
 */
internal class StreamReader(
    private val editor: Editor,
    private val model: Model,
    private val scope: CoroutineScope,
    private val costs: Costs = Costs(),
) : WordReader {
    interface Editor {
        /** What stands before the cursor, or the end of it; null if something is selected, or if nobody knows. */
        val text: String?

        fun append(text: String)

        /** Puts [new] in the place of [old], which has to stand right before the cursor. False if it does not. */
        fun replace(old: String, new: String): Boolean
    }

    /** The language model. Null when it has nothing to say. */
    interface Model {
        /** What was written before in the same conversation. Stays the same for a stream, as the model has read it. */
        fun before(context: String): String

        /**
         * What the presses mean behind [context]; while more are to come, what they may become. [gone] is how many presses
         * of the same stream have gone over into the context.
         */
        suspend fun read(before: String, context: String, gone: Int, presses: Evidence, isOver: Boolean): Decoded.Answer?

        /** The likeliest next words. Asked early, so that the text has been read by the time a word begins. */
        suspend fun predict(context: String, count: Int): List<String>
    }

    /**
     * Presses as the model gets to see them: log-probabilities for 26 letters each and for the space, and whether it hit
     * the same key as the one before. What was typed again after it had come out wrong is [meant], small letters included.
     */
    class Evidence(val letters: FloatArray, val spaces: FloatArray, val again: BooleanArray, val meant: BooleanArray) { val count: Int get() = again.size }

    override var onChange: () -> Unit = {}
    override var onImproved: (typed: String, before: String, after: String) -> Unit = { _, _, _ -> }
    override var onSettled: (LiveReader.Ending) -> Unit = {}

    /** What is being written behind [context]; [shown] is what stands in the text for [presses], which are the open ones. */
    private class Stream(var context: String, val before: String, val layout: KeyProximityInfo.Layout, val expected: List<String>, var head: String) {
        val presses = ArrayList<Press>()

        /** For each of them which character of [shown] it stands for, -1 if it was taken for a stray one. */
        val places = ArrayList<Int>()
        var gone = 0
        var shown = ""

        /** The last answer, and how many presses it was about. */
        var answer: Decoded.Answer? = null
        var answered = 0

        /** Goes up when a press is taken back: answers from before that are about other presses. */
        var version = 0
        var takenBack = 0

        /** The last thing that was done was to delete. What is left is not to change by itself then. */
        var isDeleting = false

        /** What the keys had said before somebody deleted it, if it had come out as something else. */
        var tried = ""

        /** What the model is told about that once the same has been typed again, right in front of the text. */
        var note = ""

        /** What the keys said since the space bar was hit. */
        val chunk: String get() = typed(presses.subList(presses.indexOfLast { it.isSpace } + 1, presses.size))
    }

    private var stream: Stream? = null
    private var place: String? = null
    private var predictions: List<String> = emptyList()
    private var isAsking = false
    private var isStale = false
    private val trusted = HashSet<String>()

    override val typed: String? get() = current()?.chunk

    /** Whether something is being read that the next press goes on with. */
    val isReading: Boolean get() = current() != null

    private fun current(): Stream? = stream?.takeIf { editor.text?.endsWith(it.head + it.shown) == true }

    override fun arrive(context: String) {
        // The model is in the middle of it, and foretells the next word by itself.
        if (context == place || current() != null) return
        place = context
        predictions = emptyList()
        scope.launch {
            val words = model.predict(context, PREDICTIONS)
            if (place != context) return@launch
            predictions = words
            if (stream == null) onChange()
        }
    }

    // --- While it is typed ------------------------------------------------------------------------------

    override fun press(
        char: Char, x: Float, y: Float, layout: KeyProximityInfo.Layout, context: String?, at: Long, contact: TouchTrace.Contact?,
    ): Boolean {
        val now = current() ?: run {
            stream = null
            if (context == null) return false
            val before = editor.text ?: return false
            Stream(context, model.before(context), layout, predictions.takeIf { place == context }.orEmpty(), before.takeLast(HEAD)).also { stream = it }
        }
        return add(now, Press(char, x, y, contact = contact))
    }

    /** The space bar has been pressed. False if nothing is being read here, and it is to be written as it is. */
    fun space(press: Press): Boolean = current()?.let { add(it, press) } ?: false

    private fun add(now: Stream, press: Press): Boolean {
        if (now.presses.size >= MOST) { letGo(); return false }
        // What is typed again after it had come out wrong is believed as it stands.
        val isCareful = now.takenBack > 0
        if (isCareful) now.takenBack--
        now.isDeleting = false
        now.presses += if (isCareful) press.copy(isSure = true) else press
        now.places += now.shown.length
        editor.append(press.char.toString())
        now.shown += press.char
        // A field may have written something else, a space in front of it for one.
        if (current() == null) now.head = editor.text?.removeSuffix(now.shown)?.takeLast(HEAD) ?: now.head
        insist(now)
        onChange()
        ask()
        return true
    }

    /**
     * Deletes the last character. With it go all presses behind the ones that stand for something before it: what was taken for
     * a stray press there, and shows nowhere, would otherwise bring back what has been deleted.
     */
    override fun takeBack(): Int {
        val now = current() ?: return 0
        if (now.presses.isEmpty() || now.shown.isEmpty()) return 0
        if (now.chunk.length > now.tried.length && !now.shown.endsWith(now.chunk)) now.tried = now.chunk
        val shown = now.shown.dropLast(1)
        val left = now.places.indexOfLast { it in shown.indices } + 1
        val gone = now.presses.size - left
        now.presses.subList(left, now.presses.size).clear()
        now.places.subList(left, now.places.size).clear()
        now.version++
        now.takenBack++
        now.isDeleting = true
        if (!editor.replace(now.shown, shown)) { letGo(); return 0 }
        now.shown = shown
        now.answered = min(now.answered, left)
        // The words before it are fixed, and what follows is a word half deleted: nothing to read.
        if (left == 0) stream = null
        onChange()
        ask()
        // A character that no press stands for is deleted all the same.
        return max(gone, 1)
    }

    /**
     * Somebody who deletes what the model has made of a word and types the same again knows better. The model is told so in
     * plain words, as it cannot see it from the presses.
     */
    private fun insist(now: Stream) {
        if (now.tried.isEmpty()) return
        val chunk = now.chunk
        if (!now.tried.startsWith(chunk)) { now.tried = ""; return }
        if (chunk.length < now.tried.length) return
        now.note = note(now.tried)
        now.tried = ""
    }

    /** One question at a time, and always about all the presses there are when it is put. */
    private fun ask() {
        val now = stream ?: return
        if (now.presses.isEmpty()) return
        if (isAsking) { isStale = true; return }
        isAsking = true
        // Put together here and not once it is sent off: by then there may be more presses, and the answer would be
        // counted for fewer than it is about.
        val presses = evidence(now.presses, now.layout, costs, trusted)
        val context = now.context
        val version = now.version
        val note = now.note
        scope.launch {
            val answer = try { model.read(now.before, note + context, now.gone, presses, isOver = false) } finally { isAsking = false }
            if (answer != null && answer.words.isNotEmpty() && stream === now && now.version == version) {
                now.answer = answer
                if (!now.isDeleting) {
                    now.answered = presses.count
                    show(now, answer.words.first())
                }
                onChange()
            }
            if (isStale) { isStale = false; ask() }
        }
    }

    /** The best answer as far as it goes, and the letters as they were hit for the presses since. */
    private fun show(now: Stream, best: Decoded) {
        if (now !== current()) return
        val read = written(best, now.presses)
        // Something has to be seen of the presses, even if they were most likely stray ones.
        val shown = read.ifEmpty { typed(now.presses.take(now.answered)) } + typed(now.presses.drop(now.answered))
        if (shown != now.shown) {
            if (!editor.replace(now.shown, shown)) return letGo()
            now.shown = shown
        }
        val known = shown.length - (now.presses.size - now.answered)
        now.places.clear()
        for (i in now.presses.indices) now.places += if (i >= now.answered) known + i - now.answered else if (read.isEmpty()) i else best.places.getOrElse(i) { i }
        if (read.isNotEmpty()) fix(now, best, read)
    }

    /** The words before the last [OPEN] touches stay as they are from now on, and go over into the context. */
    private fun fix(now: Stream, best: Decoded, read: String) {
        var presses = 0
        var end = 0
        for (at in read.indices) {
            if (read[at] != ' ') continue
            // The first press that belongs to what is behind this space.
            val until = best.places.indexOfFirst { it > at }.takeIf { it >= 0 } ?: now.answered
            if (until > now.presses.size - OPEN || until > now.answered) break
            presses = until
            end = at
        }
        if (presses == 0) return
        // The model goes on from what it has said itself, whatever was made a capital here.
        val before = now.context
        now.context = if (before.isEmpty()) best.begun.take(end) else "$before ${best.begun.take(end)}"
        now.gone += presses
        now.answered -= presses
        val fixed = ArrayList(now.presses.subList(0, presses))
        now.presses.subList(0, presses).clear()
        now.places.subList(0, presses).clear()
        now.places.replaceAll { max(it - end - 1, -1) }
        now.head = (now.head + now.shown.take(end + 1)).takeLast(HEAD)
        now.shown = now.shown.drop(end + 1)
        now.answer = null
        onSettled(ending(read.take(end), fixed, emptyList(), now, before))
    }

    override fun trust(word: String) { trusted += word.lowercase() }

    override fun letGo() { stream = null }

    override fun giveBack() {
        val now = current() ?: return
        val chunk = now.chunk
        if (chunk.isNotEmpty()) {
            // Where the first letter since the last space ended up, which may have been made a word of its own.
            val start = now.places.takeLast(chunk.length).filter { it >= 0 }.minOrNull() ?: (now.shown.length - now.shown.substringAfterLast(' ').length)
            val shown = now.shown.take(start) + chunk
            if (shown != now.shown && editor.replace(now.shown, shown)) now.shown = shown
        }
        letGo()
    }

    /** What is still open is about to be answered, and is no less true for another key. */
    override fun settle() = Unit

    // --- When it ends -----------------------------------------------------------------------------------

    /** Something else than a letter or a space comes, a full stop or a line break: the model has the last say on what is open. */
    override fun finish(space: Press?): LiveReader.Ending? {
        val now = current() ?: return null
        stream = null
        scope.launch { close(now) }
        val word = now.shown.substringAfterLast(' ')
        return LiveReader.Ending(word, word, word, emptyList(), now.expected, 0, emptyList(), isOpen = true, context = now.context)
    }

    private suspend fun close(ended: Stream) {
        val presses = ended.presses.dropLastWhile { it.isSpace }
        if (presses.isEmpty()) return
        val answer = model.read(ended.before, ended.note + ended.context, ended.gone, evidence(presses, ended.layout, costs, trusted), isOver = true)
        val shown = ended.shown.trimEnd()
        val best = answer?.words?.firstOrNull()?.let { written(it, presses) } ?: shown
        val isWritten = best == shown || replaceEarlier(ended.head, shown, best)
        onSettled(ending(if (isWritten) best else shown, presses, answer?.words.orEmpty(), ended, ended.context, shown))
    }

    /** [old] stood behind [head] a moment ago, and only a little can have been written since. */
    private fun replaceEarlier(head: String, old: String, new: String): Boolean {
        val text = editor.text ?: return false
        val at = text.lastIndexOf(head.takeLast(HEAD / 2) + old)
        if (old.isEmpty() || at < 0) return false
        val behind = text.substring(at + min(head.length, HEAD / 2) + old.length)
        if (behind.length > BEHIND || behind.firstOrNull()?.isLetterOrDigit() == true) return false
        val next = current()
        if (!editor.replace(old + behind, new + behind)) return false
        // What is being read behind it finds its place by the text in front, which is another one now.
        if (next != null) editor.text?.takeIf { it.endsWith(next.shown) }?.let { next.head = it.removeSuffix(next.shown).takeLast(HEAD) }
        return true
    }

    private fun ending(text: String, presses: List<Press>, words: List<Decoded>, of: Stream, context: String, shown: String = text) = LiveReader.Ending(
        text = text, shown = shown, typed = typed(presses),
        candidates = words.map { PressReader.Word(it.text, -it.score, -it.fingers, if (it.text == typed(presses)) -1 else 0) },
        expected = of.expected, usualGap = 0, presses = presses, isOpen = false, context = context,
    )

    /** Other ideas about the last word, or about the next one behind a space. What the keys said comes first, for whoever meant it. */
    override fun offers(count: Int): List<String> {
        val now = current() ?: return if (stream == null) predictions.take(count) else emptyList()
        val words = now.answer?.words.orEmpty()
        val start = (words.firstOrNull() ?: return emptyList()).begun.lastIndexOf(' ') + 1
        val head = words.first().begun.take(start)
        val shown = now.shown.substringAfterLast(' ')
        val isCapital = shown.firstOrNull()?.isUpperCase() == true
        val ideas = words.filter { it.text.length > start && it.text.startsWith(head) }.map { it.text.substring(start).substringBefore(' ') }
            .map { if (isCapital) it.replaceFirstChar { first -> first.uppercaseChar() } else it }
        val chunk = now.chunk
        return (listOf(chunk).filter { it.isNotEmpty() && it != shown } + ideas).filter { it.isNotEmpty() }.distinct().take(count)
    }

    companion object {
        /** So many of the last touches may still change what stands there (Kevin's number). */
        const val OPEN = 20

        /** So many presses the model can be asked about at once: the open ones, and the word the first of them is in. */
        private const val MOST = 40
        private const val PREDICTIONS = 6

        /** So much of the text before a stream tells whether it is still where it was. */
        private const val HEAD = 24

        /** What can have been typed behind an end before the last word on it is said. */
        private const val BEHIND = 24

        private const val NEVER = -1e9f

        private fun note(word: String) = "(The writer deleted \"$word\" and typed it again letter by letter: it is one word, exactly as they want it.)\n"

        private fun typed(presses: List<Press>) = String(CharArray(presses.size) { presses[it].char })

        /** The answer with the capitals that were typed: a letter hit with shift is one, whatever the model says. */
        private fun written(word: Decoded, presses: List<Press>): String {
            val text = StringBuilder(word.begun)
            word.places.forEachIndexed { i, at ->
                if (at in text.indices && presses.getOrNull(i)?.char?.isUpperCase() == true) text.setCharAt(at, text[at].uppercaseChar())
            }
            return text.toString()
        }

        /**
         * What every press says about every letter and the space, by where it came down. A press counts as what was hit, and
         * something else is the less likely the further it is away. The space bar is so long that mostly the height counts.
         */
        fun evidence(presses: List<Press>, layout: KeyProximityInfo.Layout, costs: Costs, trusted: Set<String> = emptySet()): Evidence {
            val keys = IntArray(26) { layout.indexOf('a' + it) }
            val bars = layout.boxes.filter { it.code == ' '.code }
            val letters = FloatArray(presses.size * 26)
            val spaces = FloatArray(presses.size)
            val isTrusted = BooleanArray(presses.size)
            var start = 0
            for (i in 0..presses.size) if (i == presses.size || presses[i].isSpace) {
                if (typed(presses.subList(start, i)).lowercase() in trusted) isTrusted.fill(true, start, i)
                start = i + 1
            }
            fun scaled(excess: Float) = max(costs.change - excess / (2 * costs.scatter), costs.letter)
            presses.forEachIndexed { i, press ->
                val hit = press.char.lowercaseChar()
                val isBlind = press.isSure || isTrusted[i] || press.x.isNaN()
                // How far away the middle of the bar is, or of what was hit instead.
                val bar = if (isBlind || bars.isEmpty()) Float.NaN else bars.minOf { box ->
                    val dx = max(max(box.left - press.x, press.x - box.left - box.width), 0f)
                    val dy = press.y - box.top - box.height / 2
                    dx * dx + dy * dy
                }
                val nearest = if (isBlind) 0f else if (press.isSpace) bar else layout.nearestSqDistance(press.x, press.y)
                for (k in 0 until 26) letters[i * 26 + k] = when {
                    'a' + k == hit -> 0f
                    isBlind || nearest.isNaN() -> costs.letter * 1.5f
                    keys[k] < 0 -> costs.letter
                    else -> scaled(max(layout.sqDistance(keys[k], press.x, press.y) - nearest, if (press.isSpace) 0f else Float.NEGATIVE_INFINITY))
                }
                spaces[i] = when {
                    press.isSpace -> 0f
                    bar.isNaN() -> NEVER
                    else -> min(scaled(bar - nearest), -0.01f).takeIf { it > costs.letter } ?: NEVER
                }
            }
            return Evidence(
                letters, spaces,
                again = BooleanArray(presses.size) { it > 0 && presses[it].char.equals(presses[it - 1].char, ignoreCase = true) },
                meant = BooleanArray(presses.size) { (presses[it].isSure || isTrusted[it]) && presses[it].char.isLowerCase() },
            )
        }
    }
}
