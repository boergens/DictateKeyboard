package dev.patrickgold.florisboard.app.settings.typing

import android.text.format.DateUtils
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.patrickgold.florisboard.R
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.clipboardManager
import dev.patrickgold.florisboard.ime.nlp.llm.DecisionLog
import dev.patrickgold.florisboard.ime.nlp.recording.TypingRecorder
import dev.patrickgold.florisboard.lib.compose.FlorisScreen
import dev.patrickgold.jetpref.datastore.model.collectAsState as collectPreference
import dev.patrickgold.jetpref.material.ui.JetPrefAlertDialog
import kotlinx.coroutines.launch
import org.florisboard.lib.android.showLongToast
import org.florisboard.lib.android.showShortToastSync
import org.florisboard.lib.compose.FlorisOutlinedButton
import org.florisboard.lib.compose.stringRes

/** How the last words came about: what was pressed, what it could have meant, and what tipped the scales. */
@Composable
fun DecisionLogScreen() = FlorisScreen {
    title = stringRes(R.string.decision_log__title)
    previewFieldVisible = true
    scrollable = false

    val prefs by FlorisPreferenceStore
    val context = LocalContext.current
    val clipboardManager by context.clipboardManager()
    val scope = androidx.compose.runtime.rememberCoroutineScope()
    val words by DecisionLog.words.collectAsState()
    val isKept by prefs.suggestion.decisionLog.collectPreference()
    // Kept when the phone is folded or unfolded. An entry is known by its time.
    var onlyDoubts by rememberSaveable { mutableStateOf(true) }
    var open by rememberSaveable { mutableStateOf<Long?>(null) }
    var askShare by remember { mutableStateOf(false) }
    val shown = if (onlyDoubts) words.filter { it.isInDoubt } else words

    LaunchedEffect(Unit) {
        DecisionLog.load(context)
        TypingRecorder.tidy(context)
    }

    content {
        LazyColumn(modifier = Modifier.fillMaxSize()) {
            item {
                Toggle(stringRes(R.string.decision_log__keep), stringRes(R.string.decision_log__keep_summary), isKept) {
                    scope.launch { prefs.suggestion.decisionLog.set(it) }
                }
                Toggle(stringRes(R.string.decision_log__only_doubts), null, onlyDoubts) { onlyDoubts = it }
                Row(
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    FlorisOutlinedButton(onClick = { askShare = true }, text = stringRes(R.string.decision_log__share), enabled = shown.isNotEmpty())
                    FlorisOutlinedButton(onClick = { DecisionLog.clear(context) }, text = stringRes(R.string.decision_log__clear), enabled = words.isNotEmpty())
                }
                HorizontalDivider()
                if (shown.isEmpty()) {
                    Text(modifier = Modifier.padding(16.dp), text = stringRes(R.string.decision_log__empty))
                }
            }
            items(shown, key = { it.time }) { word ->
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { open = if (open == word.time) null else word.time }
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            modifier = Modifier.weight(1f),
                            text = word.headline(),
                            fontWeight = if (word.typed != word.result) FontWeight.Bold else FontWeight.Normal,
                        )
                        Text(
                            text = DateUtils.formatDateTime(context, word.time, DateUtils.FORMAT_SHOW_TIME),
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                    if (open == word.time) {
                        var replays by remember { mutableIntStateOf(0) }
                        val isDrawable = word.keyboard != null && word.taps.any { it.x != null }
                        if (isDrawable) TouchReplay(word, word.keyboard!!, replays)
                        Text(
                            modifier = Modifier.padding(vertical = 8.dp),
                            text = word.explain(),
                            style = MaterialTheme.typography.bodyMedium,
                        )
                        val copied = stringRes(R.string.decision_log__copied)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            if (isDrawable) {
                                FlorisOutlinedButton(onClick = { replays++ }, text = stringRes(R.string.decision_log__replay))
                            }
                            FlorisOutlinedButton(
                                onClick = {
                                    clipboardManager.addNewPlaintext(DecisionLog.report(listOf(word)))
                                    context.showShortToastSync(copied)
                                },
                                text = stringRes(R.string.decision_log__copy),
                            )
                        }
                    }
                }
                HorizontalDivider()
            }
        }

        if (askShare) {
            JetPrefAlertDialog(
                title = stringRes(R.string.decision_log__share_title),
                confirmLabel = stringRes(R.string.decision_log__share),
                onConfirm = {
                    askShare = false
                    scope.launch {
                        try {
                            // A file, because so much is more than one app may hand to another as text.
                            shareFile(context, DecisionLog.export(context, shown), "text/plain")
                        } catch (e: Exception) {
                            context.showLongToast(R.string.typing_recording__not_shared, "problem" to (e.message ?: e.toString()))
                        }
                    }
                },
                dismissLabel = stringRes(R.string.action__cancel),
                onDismiss = { askShare = false },
            ) {
                Text(stringRes(R.string.decision_log__share_message, "count" to shown.size))
            }
        }
    }
}

@Composable
private fun Toggle(title: String, summary: String?, isOn: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth().clickable { onChange(!isOn) }.padding(horizontal = 16.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(title)
            if (summary != null) Text(summary, style = MaterialTheme.typography.bodySmall)
        }
        androidx.compose.material3.Switch(checked = isOn, onCheckedChange = onChange)
    }
}
