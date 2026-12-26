package dev.patrickgold.florisboard

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.os.SystemClock
import android.view.InputDevice
import android.view.MotionEvent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.unit.dp
import androidx.test.platform.app.InstrumentationRegistry
import dev.patrickgold.florisboard.ime.text.key.KeyCode
import dev.patrickgold.florisboard.ime.text.keyboard.TextKey
import dev.patrickgold.florisboard.ime.text.keyboard.TextKeyboard
import dev.patrickgold.florisboard.testing.TypingTestActivity
import java.io.File
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Before

/**
 * Opens the keyboard on an empty page and types on it, with real touches where the keys are seen.
 *
 * The screens are set with `wm size`, so any emulator will do. Screenshots are left in the app's external
 * files folder for whoever wants to look.
 */
abstract class TypingTest {
    protected val instrumentation = InstrumentationRegistry.getInstrumentation()
    protected val context = instrumentation.targetContext
    protected val keyboardManager by context.keyboardManager()
    protected lateinit var activity: TypingTestActivity
    protected var screen = INNER_SCREEN
    protected var origin = Offset.Zero
    protected var startsOn = INNER_SCREEN
    protected open val asksForPassword = false

    protected val controller get() = checkNotNull(FlorisImeService.windowControllerOrNull()) { "The keyboard is not running" }
    protected val keyboard get() = keyboardManager.activeEvaluator.value.keyboard as TextKeyboard

    @Before
    fun openKeyboard() {
        showOn(startsOn)
        val ime = "${context.packageName}/dev.patrickgold.florisboard.FlorisImeService"
        // An emulator has a physical keyboard, and beside one Android keeps every other out of sight.
        shell("settings put secure show_ime_with_hard_keyboard 1")
        shell("ime enable $ime")
        shell("ime set $ime")
        activity = instrumentation.startActivitySync(
            Intent(context, TypingTestActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                .putExtra(TypingTestActivity.ASKS_FOR_PASSWORD, asksForPassword),
        ) as TypingTestActivity
        waitFor("the keyboard to show") {
            FlorisImeService.windowControllerOrNull() != null && keysAreLaidOut()
        }
        settle()
    }

    @After
    fun reshowOn() {
        activity.finish()
        shell("wm size reset")
        shell("wm density reset")
    }

    /** The keys on the screen. A layout also holds keys that are hidden in this field, and those have no width. */
    protected fun keys(): List<TextKey> = keyboard.keys().asSequence().filter { it.visibleBounds.width > 0f }.toList()

    protected fun spaceBars() = keys().filter { it.computedData.code == KeyCode.SPACE }

    protected fun key(code: Int) = keys().first { it.computedData.code == code }

    /**
     * Whether every letter has its place on the screen as it is now. The keyboard without a split is kept from
     * the last time it was shown, so right after folding it still has the places it had on the other screen.
     */
    protected fun keysAreLaidOut(): Boolean {
        val window = controller.activeWindowInsets.value?.boundsPx ?: return false
        val letters = ('a'..'z').map { it.code }
        return window.width == screen.width && keys().mapTo(HashSet()) { it.computedData.code }.containsAll(letters) &&
            keys().maxOf { it.visibleBounds.right } in window.width * 0.95f..window.width.toFloat()
    }

    protected fun type(word: String) = word.forEach { char -> tap(keys().first { it.computedData.code == char.code }) }

    /**
     * Presses a key in the middle, at the place on the screen where it is drawn, or so many widths of a key
     * beside it and of its heights [below] it. The finger covers an upright oval, a little turned as a right thumb's
     * would be.
     */
    protected fun tap(key: TextKey, beside: Float = 0f, below: Float = 0f) {
        val width = key.visibleBounds.width
        val finger = MotionEvent.PointerCoords().apply {
            x = origin.x + key.visibleBounds.center.x + beside * width
            y = origin.y + key.visibleBounds.center.y + below * key.visibleBounds.height
            pressure = 1f
            size = 0.1f
            touchMajor = FINGER_LENGTH * width
            touchMinor = 0.6f * width
            orientation = -0.4f
        }
        val pointer = MotionEvent.PointerProperties().apply {
            id = 0
            toolType = MotionEvent.TOOL_TYPE_FINGER
        }

        val down = SystemClock.uptimeMillis()
        for ((action, time) in listOf(MotionEvent.ACTION_DOWN to down, MotionEvent.ACTION_UP to down + 40)) {
            val event = MotionEvent.obtain(
                down, time, action, 1, arrayOf(pointer), arrayOf(finger), 0, 0, 1f, 1f, 0, 0, InputDevice.SOURCE_TOUCHSCREEN, 0,
            )
            assertTrue(instrumentation.uiAutomation.injectInputEvent(event, true))
            event.recycle()
        }
        SystemClock.sleep(80)
    }

    /** Waits until the keyboard stands still, and finds out where on the screen it is. */
    protected fun settle() {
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
    protected fun findOrigin(): Offset? {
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

    protected fun text(): String {
        var text = ""
        instrumentation.runOnMainSync { text = activity.field.text.toString() }
        return text
    }

    protected fun showOn(screen: Screen) {
        this.screen = screen
        shell("wm density ${screen.dpi}")
        shell("wm size ${screen.width}x${screen.height}")
        SystemClock.sleep(2500)
    }

    protected fun screenshot(name: String) {
        SystemClock.sleep(500)
        val folder = File(context.getExternalFilesDir(null), "screenshots").apply { mkdirs() }
        File(folder, "$name.png").outputStream().use {
            instrumentation.uiAutomation.takeScreenshot().compress(Bitmap.CompressFormat.PNG, 100, it)
        }
    }

    /** Runs one command, which goes to no shell: no pipes, no variables. Returns what it prints. */
    protected fun shell(command: String): String =
        android.os.ParcelFileDescriptor.AutoCloseInputStream(instrumentation.uiAutomation.executeShellCommand(command))
            .use { it.readBytes().decodeToString().trim() }

    protected fun waitFor(what: String, condition: () -> Boolean) = waitFor({ what }, condition)

    /** [describe] is asked when it is over, for what only shows then. */
    protected fun waitFor(describe: () -> String, condition: () -> Boolean) {
        val deadline = SystemClock.uptimeMillis() + 20_000
        while (!runCatching(condition).getOrDefault(false)) {
            if (SystemClock.uptimeMillis() > deadline) {
                val what = describe()
                screenshot("failed-" + what.filter { it.isLetterOrDigit() || it == ' ' }.take(40).trim().replace(' ', '-'))
                throw AssertionError("Waited in vain for $what")
            }
            SystemClock.sleep(100)
        }
    }

    protected data class Screen(val width: Int, val height: Int, val dpi: Int)

    protected companion object {
        /** In widths of a key. */
        const val FINGER_LENGTH = 0.8f

        // A Galaxy Z Fold: the square-ish inner screen and the tall, narrow one outside.
        val INNER_SCREEN = Screen(1968, 2184, 420)
        val COVER_SCREEN = Screen(1080, 2520, 420)
    }
}
