package dev.patrickgold.florisboard.ime.nlp.latin

import dev.patrickgold.florisboard.ime.text.keyboard.TextKey
import dev.patrickgold.florisboard.ime.text.keyboard.TextKeyData
import dev.patrickgold.florisboard.lib.FlorisRect
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** Fingers on keys of 100 pixels, as the keyboard hears of them: down, up, and the character that comes of it. */
class TouchTraceTest {
    @BeforeTest
    fun layOut() {
        TouchTrace.reset()
        KeyProximityInfo.update("qwerty".mapIndexed { i, char ->
            TextKey(TextKeyData(code = char.code, label = char.toString())).apply {
                visibleBounds.applyFrom(FlorisRect.new(i * 100f, 0f, i * 100f + 100f, 100f))
            }
        })
    }

    @AfterTest
    fun forget() = TouchTrace.reset()

    private fun down(finger: Int, x: Float, at: Long) = TouchTrace.down(finger, x, 50f, 40f, 30f, 0f, at)
    private fun up(finger: Int, char: String) {
        TouchTrace.lift(finger, 60f, 30f, 0f)
        TouchTrace.commit(char)
    }

    @Test
    fun `a letter pressed before the space is lifted keeps its place, and the space its own`() {
        down(0, 510f, at = 1000)
        down(1, 120f, at = 1100)
        TouchTrace.lift(0, 40f, 30f, 0f)
        assertContentEquals(floatArrayOf(5.1f, 0.5f), TouchTrace.pendingPoint())
        // The space has ended a word.
        TouchTrace.reset()
        assertNull(TouchTrace.pendingPoint())
        up(1, "w")
        down(0, 230f, at = 1300)
        up(0, "e")
        assertContentEquals(floatArrayOf(1.2f, 0.5f, 2.3f, 0.5f), TouchTrace.pointsFor("we"))
        assertEquals(listOf(1100L, 1300L), TouchTrace.contactsFor("we")?.map { it?.time })
        assertEquals(0.6f, TouchTrace.lastContact()?.major)
    }

    @Test
    fun `a finger that slid off leaves nothing behind`() {
        down(0, 110f, at = 1000)
        TouchTrace.cancel(0)
        up(0, "w")
        // Written without a finger: the word is known, its places are not.
        assertNull(TouchTrace.pointsFor("w"))
        assertEquals(true, TouchTrace.wasFullyTyped("w"))
    }
}
