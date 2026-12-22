package dev.patrickgold.florisboard

import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The split keyboard on the two screens of a book-style foldable. The geometry itself is covered by
 * TextKeyboardSplitTest; this covers what only a device shows: that the keys can be hit where they are
 * drawn, and that folding the phone brings back a whole keyboard and unfolding it the split one.
 */
@RunWith(AndroidJUnit4::class)
class FoldableSplitKeyboardTest : TypingTest() {
    @Test
    fun splitsUnfoldedAndTypesOnBothHalves() {
        setSplit(true)
        screenshot("unfolded-split")

        val gap = controller.activeWindowSpec.value.splitGap
        assertTrue("No gap on the unfolded screen: $gap", gap >= 64.dp)
        assertEquals("Each thumb needs a space bar", 2, spaceBars().size)

        type("quit")
        tap(spaceBars().first())
        type("jump")
        tap(spaceBars().last())
        type("we")
        waitFor("the text, which is now \"${text()}\"") { text() == "quit jump we" }
        screenshot("unfolded-typed")
    }

    @Test
    fun foldingBringsBackAWholeKeyboardAndUnfoldingTheSplitOne() {
        setSplit(true)

        showOn(COVER_SCREEN)
        waitFor("a whole keyboard on the cover screen") { spaceBars().size == 1 && keysAreLaidOut() }
        settle()
        assertEquals(0.dp, controller.activeWindowSpec.value.splitGap)
        type("folded")
        waitFor("the text on the cover screen") { text() == "folded" }
        screenshot("folded")

        showOn(INNER_SCREEN)
        waitFor("the split keyboard to come back") { spaceBars().size == 2 && keysAreLaidOut() }
        screenshot("unfolded-again")
    }

    private fun setSplit(split: Boolean) {
        if ((spaceBars().size == 2) != split) {
            instrumentation.runOnMainSync { controller.actions.toggleSplitLayout() }
        }
        waitFor("split = $split") { (spaceBars().size == 2) == split && keysAreLaidOut() }
        settle()
    }
}
