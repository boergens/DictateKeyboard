package dev.patrickgold.florisboard.testing

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.WindowManager
import android.view.View
import android.widget.EditText

/** An empty page with one multi-line text field, so device tests have something to type into. */
class TypingTestActivity : Activity() {
    lateinit var field: EditText
        private set

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (intent.getBooleanExtra(STAYS_ON, false)) {
            setShowWhenLocked(true)
            setTurnScreenOn(true)
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
        field = EditText(this).apply {
            gravity = Gravity.TOP
            // No capital at the start: the tests compare what was typed letter by letter.
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            if (intent.getBooleanExtra(ASKS_FOR_PASSWORD, false)) {
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
                setAutofillHints(View.AUTOFILL_HINT_PASSWORD)
                importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_YES
            } else {
                importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO
            }
            setPadding(48, 200, 48, 48)
            setBackgroundColor(Color.WHITE)
            setTextColor(Color.BLACK)
        }
        setContentView(field)
        field.requestFocus()
    }

    companion object {
        const val ASKS_FOR_PASSWORD = "password"

        /** Lights the screen, also when it is locked, and keeps it on. */
        const val STAYS_ON = "stays_on"
    }
}
