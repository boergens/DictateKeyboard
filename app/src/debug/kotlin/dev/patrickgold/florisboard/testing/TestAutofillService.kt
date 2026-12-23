package dev.patrickgold.florisboard.testing

import android.annotation.SuppressLint
import android.app.PendingIntent
import android.app.assist.AssistStructure
import android.content.Intent
import android.os.Build
import android.os.CancellationSignal
import android.service.autofill.AutofillService
import android.service.autofill.Dataset
import android.service.autofill.FillCallback
import android.service.autofill.FillRequest
import android.service.autofill.FillResponse
import android.service.autofill.InlinePresentation
import android.service.autofill.SaveCallback
import android.service.autofill.SaveRequest
import android.view.View
import android.view.autofill.AutofillValue
import android.widget.RemoteViews
import androidx.annotation.RequiresApi
import androidx.autofill.inline.UiVersions
import androidx.autofill.inline.v1.InlineSuggestionUi

/**
 * A password manager that knows one password and offers it for every field that asks for one, both ways: for
 * the strip of the keyboard, if that wants suggestions, and for a list below the field.
 */
@RequiresApi(Build.VERSION_CODES.R)
class TestAutofillService : AutofillService() {
    @SuppressLint("RestrictedApi")
    override fun onFillRequest(request: FillRequest, cancellationSignal: CancellationSignal, callback: FillCallback) {
        val structure = request.fillContexts.last().structure
        val field = (0 until structure.windowNodeCount).firstNotNullOfOrNull { find(structure.getWindowNodeAt(it).rootViewNode) }
        val specs = request.inlineSuggestionsRequest?.inlinePresentationSpecs
        lastRequest = "field ${field?.autofillId}, ${specs?.size ?: "no"} places in the keyboard"
        if (field == null) return callback.onSuccess(null)

        val list = RemoteViews(packageName, android.R.layout.simple_list_item_1).apply { setTextViewText(android.R.id.text1, TITLE) }
        val spec = specs?.firstOrNull()?.takeIf { UiVersions.INLINE_UI_VERSION_1 in UiVersions.getVersions(it.style) }
        val chip = spec?.let {
            val about = PendingIntent.getActivity(this, 0, Intent(this, TypingTestActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
            InlinePresentation(InlineSuggestionUi.newContentBuilder(about).setTitle(TITLE).setSubtitle("somebody").build().slice, it, false)
        }
        val value = AutofillValue.forText(PASSWORD)
        @Suppress("DEPRECATION")
        val dataset = Dataset.Builder(list).apply {
            if (chip != null) setValue(field.autofillId!!, value, list, chip) else setValue(field.autofillId!!, value, list)
        }.build()
        callback.onSuccess(FillResponse.Builder().addDataset(dataset).build())
    }

    private fun find(node: AssistStructure.ViewNode): AssistStructure.ViewNode? =
        if (node.autofillHints?.contains(View.AUTOFILL_HINT_PASSWORD) == true) node
        else (0 until node.childCount).firstNotNullOfOrNull { find(node.getChildAt(it)) }

    override fun onSaveRequest(request: SaveRequest, callback: SaveCallback) = callback.onSuccess()

    companion object {
        const val TITLE = "Test login"
        const val PASSWORD = "secret"

        @Volatile
        var lastRequest = "none"
    }
}
