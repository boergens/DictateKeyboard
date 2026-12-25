package dev.patrickgold.florisboard.app.settings.typing

import android.content.Context
import android.content.Intent
import android.text.format.Formatter
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.app.ShareCompat
import androidx.core.content.FileProvider
import dev.patrickgold.florisboard.R
import dev.patrickgold.florisboard.app.settings.advanced.Backup
import dev.patrickgold.florisboard.ime.nlp.recording.RecordingFiles
import dev.patrickgold.florisboard.ime.nlp.recording.TypingRecorder
import dev.patrickgold.florisboard.lib.compose.FlorisScreen
import dev.patrickgold.jetpref.datastore.ui.SwitchPreference
import dev.patrickgold.jetpref.material.ui.JetPrefAlertDialog
import java.time.LocalDate
import java.util.Locale
import kotlinx.coroutines.launch
import org.florisboard.lib.android.showLongToast
import org.florisboard.lib.compose.FlorisOutlinedButton
import org.florisboard.lib.compose.stringRes

/** How much is shared to show somebody what has just happened. */
private const val RECENT_MINUTES = 10

/** Lets the user choose who gets the last minutes. */
private suspend fun shareRecent(context: Context) {
    try {
        val file = TypingRecorder.excerpt(context, RECENT_MINUTES)
        if (file == null) {
            context.showLongToast(R.string.typing_recording__nothing_recent, "minutes" to RECENT_MINUTES)
            return
        }
        val chooser = ShareCompat.IntentBuilder(context)
            .setStream(FileProvider.getUriForFile(context, Backup.FILE_PROVIDER_AUTHORITY, file))
            .setType("application/zip")
            .createChooserIntent()
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        context.startActivity(chooser)
    } catch (e: Exception) {
        context.showLongToast(R.string.typing_recording__not_shared, "problem" to (e.message ?: e.toString()))
    }
}

/** The switch for [TypingRecorder], how much there is, and the way out of the phone for it. */
@Composable
fun TypingRecordingScreen() = FlorisScreen {
    title = stringRes(R.string.typing_recording__title)
    previewFieldVisible = true

    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var summary by remember { mutableStateOf<RecordingFiles.Summary?>(null) }
    var changes by remember { mutableIntStateOf(0) }
    var asksToShare by remember { mutableStateOf(false) }
    var asksToSave by remember { mutableStateOf(false) }
    var asksToDelete by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) { TypingRecorder.tidy(context) }
    LaunchedEffect(changes) { summary = runCatching { TypingRecorder.summary() }.getOrNull() }

    val save = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            try {
                checkNotNull(context.contentResolver.openOutputStream(uri, "wt")) { "the place cannot be written to" }.use { TypingRecorder.export(it) }
                val all = TypingRecorder.summary()
                summary = all
                context.showLongToast(R.string.typing_recording__saved, "days" to all.days, "presses" to all.presses)
            } catch (e: Exception) {
                context.showLongToast(R.string.typing_recording__not_saved, "problem" to (e.message ?: e.toString()))
            }
        }
    }

    content {
        SwitchPreference(
            prefs.suggestion.recordTyping,
            title = stringRes(R.string.typing_recording__keep),
            summary = stringRes(R.string.typing_recording__keep_summary),
        )
        val all = summary
        Text(
            modifier = Modifier.padding(16.dp),
            text = when {
                all == null -> stringRes(R.string.typing_recording__counting)
                all.since == null -> stringRes(R.string.typing_recording__empty)
                else -> stringRes(
                    R.string.typing_recording__summary, "days" to all.days, "since" to all.since,
                    "presses" to String.format(Locale.getDefault(), "%,d", all.presses), "size" to Formatter.formatShortFileSize(context, all.bytes),
                )
            },
        )
        TypingRecorder.problem?.let {
            Text(modifier = Modifier.padding(horizontal = 16.dp), text = stringRes(R.string.typing_recording__problem, "problem" to it), color = MaterialTheme.colorScheme.error)
        }
        FlorisOutlinedButton(
            modifier = Modifier.padding(horizontal = 16.dp),
            onClick = { asksToShare = true },
            text = stringRes(R.string.typing_recording__share, "minutes" to RECENT_MINUTES),
            enabled = all?.since != null,
        )
        Row(modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FlorisOutlinedButton(onClick = { asksToSave = true }, text = stringRes(R.string.typing_recording__save), enabled = all?.since != null)
            FlorisOutlinedButton(onClick = { asksToDelete = true }, text = stringRes(R.string.typing_recording__delete), enabled = all?.since != null)
        }

        if (asksToShare) {
            JetPrefAlertDialog(
                title = stringRes(R.string.typing_recording__share, "minutes" to RECENT_MINUTES),
                confirmLabel = stringRes(R.string.typing_recording__share_confirm),
                onConfirm = { asksToShare = false; scope.launch { shareRecent(context) } },
                dismissLabel = stringRes(R.string.action__cancel),
                onDismiss = { asksToShare = false },
            ) { Text(stringRes(R.string.typing_recording__share_message, "minutes" to RECENT_MINUTES)) }
        }
        if (asksToSave) {
            JetPrefAlertDialog(
                title = stringRes(R.string.typing_recording__save),
                confirmLabel = stringRes(R.string.typing_recording__save),
                onConfirm = { asksToSave = false; save.launch("typing-${LocalDate.now()}.zip") },
                dismissLabel = stringRes(R.string.action__cancel),
                onDismiss = { asksToSave = false },
            ) { Text(stringRes(R.string.typing_recording__save_message)) }
        }
        if (asksToDelete) {
            JetPrefAlertDialog(
                title = stringRes(R.string.typing_recording__delete),
                confirmLabel = stringRes(R.string.typing_recording__delete),
                onConfirm = { asksToDelete = false; scope.launch { TypingRecorder.delete(context); changes++ } },
                dismissLabel = stringRes(R.string.action__cancel),
                onDismiss = { asksToDelete = false },
            ) { Text(stringRes(R.string.typing_recording__delete_message)) }
        }
    }
}
