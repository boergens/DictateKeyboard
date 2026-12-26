package dev.patrickgold.florisboard.ime.nlp.llm

/**
 * A text as the language model spells it out of presses, in [pieces] of its own. [begun] is as much of [text] as the
 * presses account for, all of it when no more are to come. [score] is the sum of what the [fingers] and the [sentence] say.
 * [places] has for each press which character of [begun] it stands for, -1 for none; only the first of several has them.
 */
data class Decoded(
    val text: String, val begun: String, val score: Float, val fingers: Float, val sentence: Float, val pieces: List<String>,
    val places: List<Int> = emptyList(),
) {
    /** What came back to a question about presses, best first, and how often the model was run for it. */
    class Answer(val words: List<Decoded>, val runs: Int, val millis: Long)

    companion object {
        /** Reads a line of [LanguageModelNative.read]; null if it is none. */
        fun of(line: String): Decoded? {
            val parts = line.split('\t')
            if (parts.size < 7) return null
            val score = parts[2].toFloatOrNull() ?: return null
            val fingers = parts[3].toFloatOrNull() ?: return null
            return Decoded(parts[0], parts[1], score, fingers, score - fingers, parts.drop(6), parts[5].split(' ').mapNotNull { it.toIntOrNull() })
        }
    }
}
