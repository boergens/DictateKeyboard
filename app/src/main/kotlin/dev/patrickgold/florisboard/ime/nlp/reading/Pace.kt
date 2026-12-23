package dev.patrickgold.florisboard.ime.nlp.reading

import kotlin.math.exp
import kotlin.math.ln

/**
 * How fast somebody usually goes from one press to the next within a word. "Fast" means nothing by itself: what
 * is a rush for one is a stroll for another.
 */
internal class Pace(usualMillis: Int = 0) {
    private var usual = ln((if (usualMillis > 0) usualMillis else TYPICAL).toFloat())

    val usualMillis: Int get() = exp(usual).toInt()

    /**
     * How much faster than usual a press came that followed the one before it after [millis]: 0.7 for twice as
     * fast, -0.7 for half as fast, and nothing beyond that. 0 for a pause, in which somebody thought.
     */
    fun haste(millis: Long): Float = if (millis !in 1..PAUSE) 0f else (usual - ln(millis.toFloat())).coerceIn(-MOST, MOST)

    fun learn(millis: Long) {
        if (millis in SHORTEST..PAUSE) usual += (ln(millis.toFloat()) - usual) * RATE
    }

    private companion object {
        const val TYPICAL = 190
        const val SHORTEST = 30L
        const val PAUSE = 900L
        const val MOST = 0.7f

        /** Some two hundred presses make somebody known, and a day in gloves is forgotten as fast. */
        const val RATE = 0.01f
    }
}
