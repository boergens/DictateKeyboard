package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

/**
 * One press of a finger: where it was, in widths of a key, and which key that counted as. [isSure] if there is
 * nothing to be read into it: picked from a popup, typed on real keys, or typed again after it had come out wrong.
 * [haste] is how much faster than usual it followed the press before it ([Pace]), 0 if that is not known.
 *
 * It may have been the space bar and yet be meant as a letter: then [bar] is the height of the middle of that bar,
 * which is so long that only this says how well it was hit. [contact] is kept for the decision log.
 */
internal data class Press(
    val char: Char, val x: Float = Float.NaN, val y: Float = Float.NaN, val isSure: Boolean = false, val haste: Float = 0f,
    val bar: Float = Float.NaN, val contact: TouchTrace.Contact? = null,
) {
    val isSpace: Boolean get() = char == ' '
}

/**
 * What everything but the words themselves costs, in nats: the logarithm of how rarely it happens. The numbers
 * were fitted with PressReaderEvalTest on simulated typing.
 */
internal data class Costs(
    /** How widely presses scatter around the middle of a key: the variance, in squared widths of a key. */
    val scatter: Float = 0.07f,
    /** Another letter altogether, wherever it is on the keyboard. */
    val letter: Float = -10f,
    val missed: Float = -8f,
    val missedDouble: Float = -6f,
    val extra: Float = -9f,
    val doubled: Float = -6f,
    val swapped: Float = -7f,
    /** Any letter but that of the nearest key, however close: what the eye sees should not change for nothing. */
    val change: Float = -1f,
    /** That a space was none, on top of what the press itself costs: two words are made one only for a good reason. */
    val joined: Float = -3f,
    /** A word that is in no dictionary, before its letters are looked at. */
    val unknown: Float = -6f,
    /** The beginning of one. Cheaper, as it is only to be looked at, and may yet become a word. */
    val unknownYet: Float = -2f,
    /**
     * What haste says about the word: fingers run by themselves only through words they know. So much a word gains
     * or loses, times how rare it is and how fast it was typed. Not fitted, as nobody has typed for it yet.
     */
    val habit: Float = 0.3f,
    /** What haste does to the aim: how much more presses scatter the faster they come. Not fitted either. */
    val hurry: Float = 0.5f,
    /** How much of the model's opinion counts. */
    val trust: Float = 0.8f,
)

/**
 * How likely each word of [lexicon] is to come next. [logP] is a log-probability for every one of them, guessed
 * from how the word begins until [learn] has something better.
 */
internal class Expectation(val lexicon: Lexicon, private val logP: FloatArray) {
    private val p = DoubleArray(logP.size) { exp(logP[it].toDouble()) }
    private val sums = DoubleArray(logP.size + 1)
    private var isSummed = false
    private val known = HashSet<Int>()
    private val strings = HashMap<String, Float>()

    fun of(word: Int): Float = logP[word]

    /** The same for a string that is no word of the lexicon, if the model was asked about it. */
    fun of(string: String): Float? = strings[string]

    fun isKnown(word: Int): Boolean = word in known

    /** What the model says about a whole word. */
    fun learn(word: Int, logP: Float) {
        known += word
        this.logP[word] = logP
        p[word] = exp(logP.toDouble())
        isSummed = false
    }

    fun learn(string: String, logP: Float) { strings[string] = logP }

    /** The log-probability of all the words in `[lo, hi)` together. */
    fun of(lo: Int, hi: Int): Float {
        if (!isSummed) {
            for (i in p.indices) sums[i + 1] = sums[i] + p[i]
            isSummed = true
        }
        val sum = sums[hi] - sums[lo]
        return if (sum > 1e-13) ln(sum).toFloat() else NEVER
    }

    fun likeliest(lo: Int, hi: Int): Int {
        var best = lo
        for (i in lo + 1 until hi) if (of(i) > of(best)) best = i
        return best
    }

    /** The [count] likeliest words in `[lo, hi)`, best first. */
    fun likeliest(lo: Int, hi: Int, count: Int): IntArray {
        val best = IntArray(count)
        var filled = 0
        for (i in lo until hi) {
            if (filled == count && logP[i] <= logP[best[filled - 1]]) continue
            var at = if (filled < count) filled++ else count - 1
            while (at > 0 && logP[best[at - 1]] < logP[i]) { best[at] = best[at - 1]; at-- }
            best[at] = i
        }
        return best.copyOf(filled)
    }

    companion object {
        const val NEVER = -30f
    }
}

/**
 * Reads presses that may all have missed: keeps every one of them as it was and finds the word of least
 * surprise, which is the likeliest one given where the fingers came down and what is expected here. The next
 * press may change what the ones before it are taken for.
 *
 * Works through the presses one by one with a number of [State]s, each a way to read them so far, so another
 * press costs one more step and taking one back none.
 */
internal class PressReader(
    private val lexicon: Lexicon,
    private val costs: Costs = Costs(),
    /** Strings the user is known to mean when they type them, in small letters. */
    private val trusted: Set<String> = emptySet(),
) {
    /**
     * The presses so far read as the first [depth] letters of the words `[lo, hi)`, at the price of [cost]. If
     * [owed] is a letter, it comes with the next press: the two were swapped.
     */
    private class State(val lo: Int, val hi: Int, val depth: Int, val cost: Float, val owed: Char, var total: Float = 0f)

    /**
     * A word that may have been meant. The lower its [surprise], the better; [fingers] is the part of it that
     * the presses are to blame for, [speed] the part that is due to how fast they came, and [index] its place in
     * the lexicon, -1 for what is not in there.
     */
    data class Word(val text: String, val surprise: Float, val fingers: Float, val index: Int, val speed: Float = 0f)

    private val presses = ArrayList<Press>()
    private val beams = ArrayList<List<State>>()
    private var expectation = Expectation(lexicon, FloatArray(lexicon.size) { lexicon.commonness[it] - 8f })
    private var layout: KeyProximityInfo.Layout? = null
    private val keys = IntArray(26) { -1 }

    val length: Int get() = presses.size
    val typed: String get() = String(CharArray(presses.size) { presses[it].char })

    /** Forgets the presses. [expectation] is what is expected in this place, [layout] where the keys are. */
    fun begin(expectation: Expectation, layout: KeyProximityInfo.Layout) {
        presses.clear()
        beams.clear()
        haste = 0f
        this.expectation = expectation
        this.layout = layout
        for (i in keys.indices) keys[i] = layout.indexOf('a' + i)
        beams += listOf(State(0, lexicon.size, 0, 0f, NONE))
    }

    /** Something better is known about what is expected here. */
    fun expect(expectation: Expectation) {
        this.expectation = expectation
        reread()
    }

    /** Reads all presses again, after [Expectation.learn]. */
    fun reread() {
        while (beams.size > 1) beams.removeAt(beams.size - 1)
        for (i in presses.indices) beams += step(beams[i], i)
    }

    fun add(press: Press) {
        presses += press
        feelHaste()
        beams += step(beams.last(), presses.size - 1)
    }

    /** The presses as they were. */
    fun presses(): List<Press> = ArrayList(presses)

    fun removeLast(): Press? {
        if (presses.isEmpty()) return null
        beams.removeAt(beams.size - 1)
        return presses.removeAt(presses.size - 1).also { feelHaste() }
    }

    /** What pressing at [press] costs if [char] was meant. Nothing for the nearest key, however far it is. */
    private fun miss(press: Press, char: Char): Float {
        if (press.char.lowercaseChar() == char) return 0f
        if (press.isSpace) return missedLetter(press, char)
        if (press.isSure || press.x.isNaN()) return costs.letter * 1.5f
        val key = if (char in 'a'..'z') keys[char - 'a'] else -1
        val layout = layout
        if (key < 0 || layout == null) return costs.letter
        val excess = layout.sqDistance(key, press.x, press.y) - layout.nearestSqDistance(press.x, press.y)
        return max(costs.change - excess / (2 * costs.scatter * exp(costs.hurry * press.haste)), costs.letter)
    }

    /** The same for a press of the space bar. */
    private fun missedLetter(press: Press, char: Char): Float {
        val key = if (char in 'a'..'z') keys[char - 'a'] else -1
        val layout = layout
        if (press.bar.isNaN() || key < 0 || layout == null) return costs.letter * 1.5f
        // Nowhere is a letter nearer than the bar that was hit, whatever is said about the place. Without this bound a wrong
        // place could be worth more than all the words around it.
        val excess = max(layout.sqDistance(key, press.x, press.y) - (press.y - press.bar) * (press.y - press.bar), 0f)
        return max(costs.change - excess / (2 * costs.scatter * exp(costs.hurry * press.haste)), costs.letter * 1.5f)
    }

    private fun step(from: List<State>, at: Int): List<State> {
        val press = presses[at]
        val before = presses.getOrNull(at - 1)
        val found = HashMap<Long, State>()
        var best = Float.NEGATIVE_INFINITY

        fun add(lo: Int, hi: Int, depth: Int, cost: Float, owed: Char) {
            // The words in a range tell its depth, except where all of them go on alike.
            val key = ((lo.toLong() shl 36) xor (hi.toLong() shl 12)) xor (depth.toLong() shl 5) xor (if (owed == NONE) 0L else (owed - 'a' + 1L))
            val old = found[key]
            if (old != null && old.cost >= cost) return
            val total = cost + expectation.of(lo, hi)
            if (total < best - WINDOW) return
            if (total > best) best = total
            found[key] = State(lo, hi, depth, cost, owed, total)
        }

        val index = lexicon.index
        for (state in from) {
            if (state.owed != NONE) {
                add(state.lo, state.hi, state.depth, state.cost + miss(press, state.owed), NONE)
                continue
            }
            val isAgain = before != null && before.char == press.char
            add(state.lo, state.hi, state.depth, state.cost + if (isAgain) costs.doubled else costs.extra, NONE)
            index.forEachChild(state.lo, state.hi, state.depth) { char, lo, hi ->
                add(lo, hi, state.depth + 1, state.cost + miss(press, char), NONE)
                val last = if (state.depth > 0) lexicon.plain[state.lo][state.depth - 1] else NONE
                val missed = state.cost + if (char == last) costs.missedDouble else costs.missed
                val swapped = state.cost + costs.swapped
                if (max(missed, swapped) + expectation.of(lo, hi) >= best - WINDOW) {
                    index.forEachChild(lo, hi, state.depth + 1) { next, nextLo, nextHi ->
                        val hit = miss(press, next)
                        if (hit > costs.letter) {
                            add(nextLo, nextHi, state.depth + 2, missed + hit, NONE)
                            if (next != char && char in 'a'..'z') add(nextLo, nextHi, state.depth + 2, swapped + hit, char)
                        }
                    }
                }
            }
        }
        return found.values.filter { it.total >= best - WINDOW }.sortedByDescending { it.total }.take(BEAM)
    }

    /** How much faster than usual the word has been typed so far; carefully, as long as there is little to go by. */
    private var haste = 0f

    private fun feelHaste() {
        var sum = 0f
        for (i in 1 until presses.size) sum += presses[i].haste
        haste = sum / (presses.size + 0.5f)
    }

    /** What the speed says about the word [index], or about a string that is no word at all if that is -1. */
    private fun habit(index: Int): Float =
        -costs.habit * haste * (if (index < 0) Lexicon.RAREST else -lexicon.commonness[index])

    /** How surprising the presses are as they stand, as something no dictionary has. */
    private fun literal(isOver: Boolean): Float {
        if (typed.lowercase() in trusted) return TRUSTED
        return asString(isOver) + habit(-1)
    }

    private fun asString(isOver: Boolean): Float {
        val guess = (if (isOver) costs.unknown else costs.unknownYet) + lexicon.spell(typed.lowercase(), isOver)
        return if (isOver) max(guess, expectation.of(typed) ?: guess) else guess
    }

    /** The best reading of the presses as the beginning of a word, or as a whole one: its letters so far. */
    fun shown(): String {
        // Something has to be seen of a press, even if it was most likely a stray one.
        var best: State? = null
        var word = -1
        var total = literal(isOver = false)
        for (state in beams.last().asSequence().filter { it.owed == NONE && it.depth > 0 }.take(LEADERS)) {
            val likeliest = expectation.likeliest(state.lo, state.hi)
            val hope = state.total + habit(likeliest)
            if (hope >= total) { best = state; word = likeliest; total = hope }
        }
        return if (best == null) typed else capitalize(beginning(word, best.depth))
    }

    /** The first [depth] letters of the word [index] as it is written: `don'` for the `don` of `don't`, as `t` is to come. */
    private fun beginning(index: Int, depth: Int): String {
        val written = lexicon.written[index]
        if (depth >= lexicon.plain[index].length) return written
        var letters = 0
        for ((i, char) in written.withIndex()) {
            if (letters >= depth) return written.substring(0, i)
            letters += if (char == '\'' || char == '’') 0 else if (char == 'ß') 2 else 1
        }
        return written
    }

    private fun capitalize(word: String): String =
        if (presses.firstOrNull()?.char?.isUpperCase() == true) word.replaceFirstChar { it.uppercaseChar() } else word

    /** The words this may be if it ends here, the least surprising first; what was typed is among them in any case. */
    fun finished(count: Int): List<Word> {
        val found = HashMap<Int, Float>()
        fun end(lo: Int, hi: Int, depth: Int, cost: Float) {
            var i = lo
            while (i < hi && lexicon.plain[i].length == depth) {
                if (cost > (found[i] ?: Float.NEGATIVE_INFINITY)) found[i] = cost
                i++
            }
        }
        for (state in beams.last()) {
            if (state.owed != NONE) continue
            end(state.lo, state.hi, state.depth, state.cost)
            lexicon.index.forEachChild(state.lo, state.hi, state.depth) { char, lo, hi ->
                val last = if (state.depth > 0) lexicon.plain[state.lo][state.depth - 1] else NONE
                end(lo, hi, state.depth + 1, state.cost + if (char == last) costs.missedDouble else costs.missed)
            }
        }
        val rest = words(found)
        val asTyped = typed
        if (rest.any { it.text == asTyped }) return rest.take(count)
        return (rest.take(count) + Word(asTyped, -literal(isOver = true), 0f, -1, -habit(-1))).sortedBy { it.surprise }
    }

    /** The best word all the presses make together, though there is a space among them; null if they make none. */
    fun joined(): Word? = finished(1 + CHOICES).firstOrNull { it.index >= 0 }?.let { it.copy(surprise = it.surprise - costs.joined) }

    private fun words(costs: Map<Int, Float>): List<Word> =
        costs.map { (i, cost) -> Word(capitalize(lexicon.written[i]), -cost - expectation.of(i) - habit(i), -cost, i, -habit(i)) }
            .sortedBy { it.surprise }.distinctBy { it.text }

    /** The words this may become, whole ones and those it is only the beginning of, the likeliest first. */
    fun likely(count: Int): List<Word> {
        val found = HashMap<Int, Float>()
        for (state in beams.last().take(LEADERS)) {
            if (state.owed != NONE) continue
            for (i in best(state.lo, state.hi, count)) if (state.cost > (found[i] ?: Float.NEGATIVE_INFINITY)) found[i] = state.cost
        }
        return words(found).take(count)
    }

    private fun best(lo: Int, hi: Int, count: Int): IntArray = expectation.likeliest(lo, hi, count)

    private companion object {
        const val NONE = '\u0000'

        /** Readings this much worse than the best are given up. */
        const val WINDOW = 14f
        const val BEAM = 60

        /** Next to nothing beats a word the user has insisted on, if the keys were hit well enough to say it. */
        const val TRUSTED = -1f

        const val CHOICES = 4

        /** As many of the best readings are looked at for the words they may become. */
        const val LEADERS = 8
    }
}
