package dev.patrickgold.florisboard.ime.nlp.llm

/**
 * When everything happens while a word is typed once more, in milliseconds: in the rhythm it was typed in, but
 * slow enough to watch, and without the pauses in which somebody thought.
 */
internal class ReplayTimes(taps: List<LoggedTap>) {
    /** The moment each press comes down. */
    val presses: List<Int> = buildList {
        var now = LEAD_IN
        for ((i, tap) in taps.withIndex()) {
            if (i > 0) {
                val before = taps[i - 1].at
                now += if (before == null || tap.at == null) USUAL_GAP else ((tap.at - before) * SLOWER).coerceIn(SHORTEST_GAP, LONGEST_GAP)
            }
            add(now)
        }
    }

    /** The word has ended, and what became of it is shown. */
    val outcome: Int = (presses.lastOrNull() ?: 0) + LONGEST_GAP

    val end: Int = outcome + OUTCOME

    /** How many letters are there at [millis]. */
    fun lettersAt(millis: Float): Int = presses.count { it <= millis }

    companion object {
        /** How long a finger takes to come down. */
        const val PRESS = 220
        const val OUTCOME = 500
        private const val LEAD_IN = 250
        private const val SLOWER = 3
        private const val SHORTEST_GAP = 250
        private const val USUAL_GAP = 450
        private const val LONGEST_GAP = 900
    }
}
