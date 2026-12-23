package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.llm.VocabularyFiles
import kotlin.math.max

/**
 * The [Lexicon] together with how each of its words begins for the model, so that one look at what the model
 * expects next weighs all of them. [starts] has a list for each of the ways of [VocabularyFiles] a word can
 * stand in a text, with the piece of every word of [listed]; [own] are the user's own words among them.
 */
internal class Vocabulary(val lexicon: Lexicon, listed: List<String>, starts: Array<IntArray>, own: Set<String>) {
    private val pieceCount = starts.maxOf { it.maxOrNull() ?: -1 } + 1
    private val pieces: Array<IntArray>
    private val shares: Array<FloatArray>
    private val isOwn = BooleanArray(lexicon.size) { lexicon.written[it] in own }

    init {
        val places = HashMap<String, Int>(listed.size * 2)
        listed.forEachIndexed { i, word -> places[word] = i }
        val at = IntArray(lexicon.size) { places.getValue(lexicon.written[it]) }
        pieces = Array(starts.size) { variant -> IntArray(lexicon.size) { starts[variant][at[it]] } }
        shares = Array(starts.size) { Lexicon.shares(lexicon.commonness, pieces[it], pieceCount) }
    }

    /**
     * What is to be expected, from the model's answer about every piece ([logs]: the negative logarithm in
     * eighths, a byte each), for words standing in the text as [variant] says. [trust] is how much of it counts.
     */
    fun expectation(logs: ByteArray, variant: Int, trust: Float): Expectation {
        val piece = pieces[variant]
        val share = shares[variant]
        return Expectation(lexicon, FloatArray(lexicon.size) { i ->
            val guess = share[i] - trust * (logs[piece[i]].toInt() and 0xFF) / 8f
            // A word the user has added is one they use, whatever the model thinks of it.
            if (isOwn[i]) max(guess, OWN) else guess
        })
    }

    /** What is to be expected while the model has not said anything: common words. */
    fun expectation(): Expectation = Expectation(lexicon, FloatArray(lexicon.size) { if (isOwn[it]) OWN else lexicon.commonness[it] - 5f })

    companion object {
        /** The least one of the user's own words is expected. */
        const val OWN = -9f

        fun of(dictionary: Map<String, Int>, own: Set<String>, listed: List<String>, starts: Array<IntArray>): Vocabulary =
            Vocabulary(Lexicon.of(dictionary + own.filter { it !in dictionary }.associateWith { OWN_FREQUENCY }), listed, starts, own)

        /** As common as they count in the strip. */
        private const val OWN_FREQUENCY = 212
    }
}
