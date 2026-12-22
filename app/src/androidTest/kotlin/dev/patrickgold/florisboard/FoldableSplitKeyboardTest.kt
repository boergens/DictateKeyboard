package dev.patrickgold.florisboard

import android.os.SystemClock
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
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
        val misplaced = linkedMapOf("unfolded and split" to misplacedLetters())

        showOn(COVER_SCREEN)
        waitFor("a whole keyboard on the cover screen") { spaceBars().size == 1 && keysAreLaidOut() }
        settle()
        assertEquals(0.dp, controller.activeWindowSpec.value.splitGap)
        misplaced["folded"] = misplacedLetters()
        type("folded")
        waitFor("the text on the cover screen") { text() == "folded" }
        misplaced["folded, after a word"] = misplacedLetters()
        screenshot("folded")

        showOn(INNER_SCREEN)
        waitFor("the split keyboard to come back") { spaceBars().size == 2 && keysAreLaidOut() }
        // Not settle(): at times the emulator keeps the keyboard out of sight here, though Android and the
        // keyboard both take it for shown. Where the keys are is known all the same.
        SystemClock.sleep(1000)
        misplaced["unfolded again"] = misplacedLetters()
        screenshot("unfolded-again")
        assertTrue("Autocorrect looks for keys where they are not: $misplaced", misplaced.values.all { it.isEmpty() })
    }

    /** The letters that autocorrect would take for another one if they were pressed right in the middle. */
    private fun misplacedLetters(): String = ('a'..'z').filter { letter ->
        val (x, y) = key(letter.code).visibleBounds.center.let { checkNotNull(KeyProximityInfo.normalize(it.x, it.y)) }.toList()
        val layout = checkNotNull(KeyProximityInfo.snapshot())
        val nearest = IntArray(1).also { layout.nearestKeys(x, y, it) }.first()
        layout.codeAt(nearest) != letter.code
    }.joinToString("")

    private fun setSplit(split: Boolean) {
        if ((spaceBars().size == 2) != split) {
            instrumentation.runOnMainSync { controller.actions.toggleSplitLayout() }
        }
        waitFor("split = $split") { (spaceBars().size == 2) == split && keysAreLaidOut() }
        settle()
    }
}
