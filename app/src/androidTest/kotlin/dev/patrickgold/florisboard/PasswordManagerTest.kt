package dev.patrickgold.florisboard

import android.graphics.Rect
import android.os.SystemClock
import android.view.InputDevice
import android.view.MotionEvent
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.nlp.NlpInlineAutofill
import dev.patrickgold.florisboard.testing.TestAutofillService
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/** What a password manager offers, from the strip of the keyboard into the field. */
@RunWith(AndroidJUnit4::class)
class PasswordManagerTest : TypingTest() {
    override val asksForPassword = true
    private val prefs by FlorisPreferenceStore
    private val service = "${context.packageName}/dev.patrickgold.florisboard.testing.TestAutofillService"

    /** The one that was started before there was a password manager is closed, and the page opened again. */
    @Before
    fun usePasswordManager() {
        shell("settings put secure autofill_service $service")
        reopen()
    }

    @After
    fun removePasswordManager() {
        shell("settings delete secure autofill_service")
        runBlocking { prefs.suggestion.api30InlineSuggestionsEnabled.set(true) }
    }

    private fun reopen() {
        instrumentation.runOnMainSync { activity.finish() }
        SystemClock.sleep(1000)
        openKeyboard()
    }

    private fun chip() = NlpInlineAutofill.suggestions.value.firstNotNullOfOrNull { it.view }

    private fun offersAndFills(name: String) {
        waitFor({ "the password manager's offer; its last request: ${TestAutofillService.lastRequest}" }) { chip() != null }
        SystemClock.sleep(1000)
        screenshot("password-$name")
        val place = Rect()
        var isShown = false
        instrumentation.runOnMainSync {
            val view = chip()!!
            val at = IntArray(2).also { view.getLocationOnScreen(it) }
            isShown = view.isShown && view.isAttachedToWindow
            place.set(at[0], at[1], at[0] + view.width, at[1] + view.height)
        }
        assertTrue("The offer is there, but not to be seen: shown $isShown at $place", isShown && place.width() > 50 && place.height() > 20)
        val down = SystemClock.uptimeMillis()
        for (action in listOf(MotionEvent.ACTION_DOWN, MotionEvent.ACTION_UP)) {
            val event = MotionEvent.obtain(down, SystemClock.uptimeMillis(), action, place.exactCenterX(), place.exactCenterY(), 0)
            event.source = InputDevice.SOURCE_TOUCHSCREEN
            instrumentation.uiAutomation.injectInputEvent(event, true)
            SystemClock.sleep(60)
        }
        waitFor({ "the password in the field, which now has \"${text()}\"" }) { text() == TestAutofillService.PASSWORD }
    }

    @Test
    fun offersThePasswordInTheStripUnfolded() = offersAndFills("unfolded")

    @Test
    fun offersThePasswordInTheStripFolded() {
        startsOn = COVER_SCREEN
        reopen()
        offersAndFills("folded")
    }

    /** Without the strip the offer has to come as a list below the field. */
    @Test
    fun leavesItToTheListWhenSwitchedOff() {
        runBlocking { prefs.suggestion.api30InlineSuggestionsEnabled.set(false) }
        reopen()
        waitFor({ "a request without the keyboard, last was ${TestAutofillService.lastRequest}" }) { "no places" in TestAutofillService.lastRequest }
        SystemClock.sleep(1500)
        screenshot("password-list")
    }
}
