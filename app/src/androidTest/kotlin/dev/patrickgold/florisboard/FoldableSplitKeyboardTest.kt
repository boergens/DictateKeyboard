package dev.patrickgold.florisboard

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.os.SystemClock
import android.view.InputDevice
import android.view.MotionEvent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import dev.patrickgold.florisboard.ime.text.key.KeyCode
import dev.patrickgold.florisboard.ime.text.keyboard.TextKey
import dev.patrickgold.florisboard.ime.text.keyboard.TextKeyboard
import dev.patrickgold.florisboard.testing.TypingTestActivity
import java.io.File
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The split keyboard on the two screens of a book-style foldable, with real touches on the real
 * keyboard. The geometry itself is covered by TextKeyboardSplitTest; this covers what only a device
 * shows: that the keys can be hit where they are drawn, and that folding the phone brings back a whole
 * keyboard and unfolding it the split one.
 *
 * The screens are set with `wm size`, so any emulator will do. Screenshots of each step are left in the
 * app's external files folder for whoever wants to look.
 */
@RunWith(AndroidJUnit4::class)
class FoldableSplitKeyboardTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private val keyboardManager by context.keyboardManager()
    private lateinit var activity: TypingTestActivity
    private var screen = INNER_SCREEN
    private var origin = Offset.Zero

    private val controller get() = checkNotNull(FlorisImeService.windowControllerOrNull()) { "The keyboard is not running" }
    private val keyboard get() = keyboardManager.activeEvaluator.value.keyboard as TextKeyboard

    @Before
    fun openKeyboard() {
        setScreen(INNER_SCREEN)
        val ime = "${context.packageName}/dev.patrickgold.florisboard.FlorisImeService"
        // An emulator has a physical keyboard, and beside one Android keeps every other out of sight.
        shell("settings put secure show_ime_with_hard_keyboard 1")
        shell("ime enable $ime")
        shell("ime set $ime")
        activity = instrumentation.startActivitySync(
            Intent(context, TypingTestActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
        ) as TypingTestActivity
        waitFor("the keyboard to show") {
            FlorisImeService.windowControllerOrNull() != null && keysAreLaidOut()
        }
        settle()
    }

    @After
    fun resetScreen() {
        activity.finish()
        shell("wm size reset")
        shell("wm density reset")
    }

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

        setScreen(COVER_SCREEN)
        waitFor("a whole keyboard on the cover screen") { spaceBars().size == 1 && keysAreLaidOut() }
        settle()
        assertEquals(0.dp, controller.activeWindowSpec.value.splitGap)
        type("folded")
        waitFor("the text on the cover screen") { text() == "folded" }
        screenshot("folded")

        setScreen(INNER_SCREEN)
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

    /** The keys on the screen. A layout also holds keys that are hidden in this field, and those have no width. */
    private fun keys(): List<TextKey> = keyboard.keys().asSequence().filter { it.visibleBounds.width > 0f }.toList()

    private fun spaceBars() = keys().filter { it.computedData.code == KeyCode.SPACE }

    /**
     * Whether every letter has its place on the screen as it is now. The keyboard without a split is kept from
     * the last time it was shown, so right after folding it still has the places it had on the other screen.
     */
    private fun keysAreLaidOut(): Boolean {
        val window = controller.activeWindowInsets.value?.boundsPx ?: return false
        val letters = ('a'..'z').map { it.code }
        return window.width == screen.width && keys().mapTo(HashSet()) { it.computedData.code }.containsAll(letters) &&
            keys().maxOf { it.visibleBounds.right } in window.width * 0.95f..window.width.toFloat()
    }

    private fun type(word: String) = word.forEach { char -> tap(keys().first { it.computedData.code == char.code }) }

    /** Presses a key in the middle, at the place on the screen where it is drawn. */
    private fun tap(key: TextKey) {
        val x = origin.x + key.visibleBounds.center.x
        val y = origin.y + key.visibleBounds.center.y

        val down = SystemClock.uptimeMillis()
        for ((action, time) in listOf(MotionEvent.ACTION_DOWN to down, MotionEvent.ACTION_UP to down + 40)) {
            val event = MotionEvent.obtain(down, time, action, x, y, 0).apply { source = InputDevice.SOURCE_TOUCHSCREEN }
            assertTrue(instrumentation.uiAutomation.injectInputEvent(event, true))
            event.recycle()
        }
        SystemClock.sleep(80)
    }

    /** Waits until the keyboard stands still, and finds out where on the screen it is. */
    private fun settle() {
        var before: Pair<Offset, Float>? = null
        waitFor("the keyboard to stand still") {
            SystemClock.sleep(400)
            val now = findOrigin()?.let { it to keys().maxOf { key -> key.visibleBounds.bottom } }
            (now != null && now == before).also { before = now }
        }
        origin = checkNotNull(before).first
    }

    /**
     * Where the keys' own coordinates begin, read off the picture: the enter key is the last thing at the
     * bottom of the right half that has the accent colour. So the keys are pressed where they are seen,
     * whatever the layout believes.
     */
    private fun findOrigin(): Offset? {
        val picture = instrumentation.uiAutomation.takeScreenshot().copy(Bitmap.Config.ARGB_8888, false)
        val half = picture.width / 2
        val row = IntArray(half)
        fun accents(y: Int): List<Int> {
            picture.getPixels(row, 0, half, picture.width - half, y, half, 1)
            return row.indices.filter { Color.red(row[it]) < 90 && Color.green(row[it]) > 150 && Color.blue(row[it]) > 200 }
        }
        val bottom = (picture.height - 1 downTo 0).firstOrNull { accents(it).size > 60 } ?: return null
        val right = (bottom - 40..bottom).maxOf { accents(it).maxOrNull() ?: 0 } + picture.width - half
        val enter = keys().firstOrNull { it.computedData.code == KeyCode.ENTER } ?: return null
        return Offset(right + 1 - enter.visibleBounds.right, bottom + 1 - enter.visibleBounds.bottom)
    }

    private fun text(): String {
        var text = ""
        instrumentation.runOnMainSync { text = activity.field.text.toString() }
        return text
    }

    private fun setScreen(screen: Screen) {
        this.screen = screen
        shell("wm density ${screen.dpi}")
        shell("wm size ${screen.width}x${screen.height}")
        SystemClock.sleep(2500)
    }

    private fun screenshot(name: String) {
        SystemClock.sleep(500)
        val folder = File(context.getExternalFilesDir(null), "screenshots").apply { mkdirs() }
        File(folder, "$name.png").outputStream().use {
            instrumentation.uiAutomation.takeScreenshot().compress(Bitmap.CompressFormat.PNG, 100, it)
        }
    }

    private fun shell(command: String) {
        android.os.ParcelFileDescriptor.AutoCloseInputStream(instrumentation.uiAutomation.executeShellCommand(command))
            .use { it.readBytes() }
    }

    private fun waitFor(what: String, condition: () -> Boolean) {
        val deadline = SystemClock.uptimeMillis() + 20_000
        while (!runCatching(condition).getOrDefault(false)) {
            if (SystemClock.uptimeMillis() > deadline) {
                screenshot("failed")
                throw AssertionError("Waited in vain for $what")
            }
            SystemClock.sleep(100)
        }
    }

    private data class Screen(val width: Int, val height: Int, val dpi: Int)

    private companion object {
        // A Galaxy Z Fold: the square-ish inner screen and the tall, narrow one outside.
        val INNER_SCREEN = Screen(1968, 2184, 420)
        val COVER_SCREEN = Screen(1080, 2520, 420)
    }
}
