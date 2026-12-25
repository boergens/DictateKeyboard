package dev.patrickgold.florisboard.ime.nlp.llm

/**
 * A word as the language model spells it out of presses, in [pieces] of its own. [begun] is as much of [text] as the
 * presses account for, all of it when the word has ended. [score] is the sum of what the [fingers] and the [sentence] say.
 */
data class Decoded(
    val text: String, val begun: String, val score: Float, val fingers: Float, val sentence: Float, val pieces: List<String>,
) {
    /** What came back to a question about presses, best first, and how often the model was run for it. */
    class Answer(val words: List<Decoded>, val runs: Int, val millis: Long)

    companion object {
        /** Reads a line of [LanguageModelNative.decode]; null if it is none. */
        fun of(line: String): Decoded? {
            val parts = line.split('\t')
            if (parts.size < 6) return null
            val score = parts[2].toFloatOrNull() ?: return null
            val fingers = parts[3].toFloatOrNull() ?: return null
            return Decoded(parts[0], parts[1], score, fingers, score - fingers, parts.drop(5))
        }
    }
}
