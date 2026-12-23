package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.CandidatePool
import dev.patrickgold.florisboard.ime.nlp.latin.TouchBeamDecoder
import kotlin.math.exp
import kotlin.math.ln

/**
 * Every word of all the user's languages in one list, in the order of the keys they are typed with: `schön`
 * stands next to `schon`, `I'm` next to `im`, because the fingers do not tell them apart.
 */
internal class Lexicon private constructor(
    /** The words as they are written. */
    val written: Array<String>,
    /** The same words as plain letter keys, sorted. */
    val index: TouchBeamDecoder.PrefixIndex,
    /** How common each word is by itself, as a natural logarithm; only differences mean something. */
    val commonness: FloatArray,
) {
    val size: Int get() = written.size
    val plain: Array<String> get() = index.words

    /** How likely a letter is behind two others, for strings that are in no dictionary: names, slang, half of them. */
    private val letters = FloatArray(27 * 27 * 27).also { out ->
        val counts = DoubleArray(out.size) { 0.02 }
        for (i in plain.indices) {
            // Every word once and common ones a little more: it is the look of words that counts here.
            val weight = 1.0 + (commonness[i] + SPAN).coerceAtLeast(0f) / 4
            var a = 0
            var b = 0
            for (char in plain[i]) {
                val c = code(char)
                if (c < 0) break
                counts[(a * 27 + b) * 27 + c] += weight
                a = b
                b = c
            }
            counts[(a * 27 + b) * 27] += weight
        }
        for (from in 0 until 27 * 27) {
            var sum = 0.0
            for (c in 0 until 27) sum += counts[from * 27 + c]
            for (c in 0 until 27) out[from * 27 + c] = ln(counts[from * 27 + c] / sum).toFloat()
        }
    }

    /** The log-probability of the letters of [text], and of its end if it [isOver]. */
    fun spell(text: CharSequence, isOver: Boolean): Float {
        var sum = 0f
        var a = 0
        var b = 0
        for (char in text) {
            val c = code(char)
            // A character no word has: as unlikely as an unusual letter.
            sum += if (c < 0) -6f else letters[(a * 27 + b) * 27 + c]
            a = b
            b = c.coerceAtLeast(0)
        }
        return if (isOver) sum + letters[(a * 27 + b) * 27] else sum
    }

    /** The places of the words typed like [word] that [what] is true of. */
    inline fun find(word: String, what: (String) -> Boolean): List<Int> {
        val key = CandidatePool.plain(word)
        val range = index.rangeOf(key)
        if (range < 0) return emptyList()
        val hi = (range and 0xFFFFFFFFL).toInt()
        val out = ArrayList<Int>(1)
        var i = (range ushr 32).toInt()
        while (i < hi && plain[i].length == key.length) {
            if (what(written[i])) out += i
            i++
        }
        return out
    }

    companion object {
        /** How rare a string is that no dictionary has, on the scale of [commonness]. */
        const val RAREST = 12f

        /** The dictionaries' numbers, 128 to 255, are the logarithm of how often a word was counted. This is what they span. */
        private const val SPAN = 12f

        private fun code(char: Char): Int = if (char in 'a'..'z') char - 'a' + 1 else -1

        /**
         * [words] with their numbers from the dictionaries; a word of several languages counts as its commonest.
         * Without those that have more than letters and apostrophes: to a text field `e-mail` is two words, and
         * only the one at the cursor can be rewritten.
         */
        fun of(words: Map<String, Int>): Lexicon {
            val entries = words.entries.mapNotNull { (word, freq) ->
                if (word.any { !it.isLetter() && it != '\'' && it != '’' }) return@mapNotNull null
                CandidatePool.plain(word).takeIf { it.isNotEmpty() }?.let { Triple(it, word, freq) }
            }.sortedWith(compareBy({ it.first }, { it.second }))
            return Lexicon(
                written = Array(entries.size) { entries[it].second },
                index = TouchBeamDecoder.PrefixIndex(Array(entries.size) { entries[it].first }),
                commonness = FloatArray(entries.size) { (entries[it].third - 255) * SPAN / 127 },
            )
        }

        /** Shares [pieceLogP], what is expected to come next, among the words that begin with each piece. */
        fun shares(commonness: FloatArray, pieces: IntArray, pieceCount: Int): FloatArray {
            val sums = DoubleArray(pieceCount)
            for (i in pieces.indices) sums[pieces[i]] += exp(commonness[i].toDouble())
            return FloatArray(pieces.size) { (commonness[it] - ln(sums[pieces[it]])).toFloat() }
        }
    }
}
