package dev.patrickgold.florisboard.app.settings.typing

import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.Uri
import android.text.format.Formatter
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import dev.patrickgold.florisboard.R
import dev.patrickgold.florisboard.dictate.provider.LocalModelDownloads
import dev.patrickgold.florisboard.dictate.provider.LocalModelSpec
import dev.patrickgold.florisboard.ime.nlp.llm.Benchmark
import dev.patrickgold.florisboard.ime.nlp.llm.BenchmarkReport
import dev.patrickgold.florisboard.ime.nlp.llm.BenchmarkResult
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelClient
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModels
import dev.patrickgold.florisboard.lib.compose.FlorisScreen
import dev.patrickgold.jetpref.datastore.ui.Preference
import dev.patrickgold.jetpref.datastore.ui.PreferenceGroup
import dev.patrickgold.jetpref.material.ui.JetPrefAlertDialog
import org.florisboard.lib.compose.FlorisButton
import org.florisboard.lib.compose.FlorisOutlinedButton
import org.florisboard.lib.compose.stringRes

/** Downloads the language models under consideration, times them on this phone and sends the numbers off. */
@Composable
fun LanguageModelBenchmarkScreen() = FlorisScreen {
    title = stringRes(R.string.llm_benchmark__title)

    val context = LocalContext.current
    val view = LocalView.current
    val state by Benchmark.state.collectAsState()
    val downloads by LocalModelDownloads.state.collectAsState()
    val installedTick by LocalModelDownloads.installedTick.collectAsState()
    var deletions by remember { mutableStateOf(0) }
    val installed = remember(installedTick, deletions) {
        LanguageModels.all.filter { LanguageModels.isInstalled(context, it) }
    }
    var askMobileData by remember { mutableStateOf<LocalModelSpec?>(null) }
    var askDelete by remember { mutableStateOf<LocalModelSpec?>(null) }
    var leftOut by remember { mutableStateOf(emptySet<String>()) }
    val chosen = installed.filter { it.id !in leftOut }
    val running = state.running

    LaunchedEffect(Unit) { Benchmark.restore(context) }
    // A phone that dims its screen slows its processor down with it.
    DisposableEffect(running != null) {
        view.keepScreenOn = running != null
        onDispose { view.keepScreenOn = false }
    }

    content {
        Text(
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
            text = stringRes(R.string.llm_benchmark__intro),
            style = MaterialTheme.typography.bodyMedium,
        )

        PreferenceGroup(title = stringRes(R.string.llm_benchmark__models)) {
            for (model in LanguageModels.all) {
                val size = Formatter.formatShortFileSize(context, model.totalBytes)
                val download = downloads[model.id]
                Preference(
                    title = model.displayName,
                    summary = when {
                        model in chosen -> stringRes(R.string.llm_benchmark__model_chosen, "size" to size)
                        model in installed -> stringRes(R.string.llm_benchmark__model_left_out, "size" to size)
                        download?.error != null -> stringRes(R.string.llm_benchmark__model_failed, "error" to download.error)
                        download != null -> stringRes(R.string.llm_benchmark__model_loading, "percent" to download.percent, "size" to size)
                        else -> stringRes(R.string.llm_benchmark__model_download, "size" to size)
                    },
                    onClick = {
                        when {
                            running != null -> Unit
                            model in installed ->
                                leftOut = if (model.id in leftOut) leftOut - model.id else leftOut + model.id
                            download != null && download.error == null -> LocalModelDownloads.cancel(model.id)
                            isMetered(context) -> askMobileData = model
                            else -> LocalModelDownloads.start(context, model)
                        }
                    },
                )
            }
            for (model in installed) {
                Preference(
                    title = stringRes(R.string.llm_benchmark__model_delete, "name" to model.displayName),
                    onClick = { if (running == null) askDelete = model },
                )
            }
        }

        Column(
            modifier = Modifier.fillMaxWidth().padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (running != null) {
                Text(
                    stringRes(
                        if (running.typingSeconds > 0) R.string.llm_benchmark__running_typing else R.string.llm_benchmark__running,
                        "step" to state.step, "steps" to state.steps, "model" to running.model, "processor" to running.label,
                    ),
                )
                LinearProgressIndicator(progress = { state.progress }, modifier = Modifier.fillMaxWidth())
                FlorisOutlinedButton(onClick = { Benchmark.stop() }, text = stringRes(R.string.llm_benchmark__stop))
            } else {
                FlorisButton(
                    onClick = { Benchmark.start(context, chosen) },
                    text = stringRes(R.string.llm_benchmark__start),
                    enabled = chosen.isNotEmpty(),
                )
                Text(stringRes(R.string.llm_benchmark__advice), style = MaterialTheme.typography.bodySmall)
            }
        }

        val use by LanguageModelClient.statistics.collectAsState()
        if (use.judged + use.predicted > 0) {
            Text(
                modifier = Modifier.padding(horizontal = 16.dp),
                text = stringRes(
                    R.string.language_model__statistics,
                    "judged" to use.judged, "judge_ms" to use.judgeMillis / use.judged.coerceAtLeast(1),
                    "late" to use.tooLate, "corrected" to use.corrected,
                    "predicted" to use.predicted, "predict_ms" to use.predictMillis / use.predicted.coerceAtLeast(1),
                ),
                style = MaterialTheme.typography.bodySmall,
            )
        }

        val report = state.report?.takeIf { it.results.isNotEmpty() }
        if (report != null) {
            PreferenceGroup(title = stringRes(R.string.llm_benchmark__results)) {
                for (result in report.results) {
                    Preference(title = title(result), summary = summary(result))
                }
            }
            Row(
                modifier = Modifier.fillMaxWidth().padding(16.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                FlorisButton(
                    onClick = { postToGitHub(context, report) },
                    text = stringRes(R.string.llm_benchmark__post),
                    enabled = running == null,
                )
                FlorisOutlinedButton(
                    onClick = { share(context, report) },
                    text = stringRes(R.string.llm_benchmark__share),
                    enabled = running == null,
                )
            }
        }

        askDelete?.let { model ->
            JetPrefAlertDialog(
                title = stringRes(R.string.llm_benchmark__model_delete, "name" to model.displayName),
                confirmLabel = stringRes(R.string.action__delete),
                onConfirm = {
                    LanguageModels.delete(context, model)
                    deletions++
                    askDelete = null
                },
                dismissLabel = stringRes(R.string.action__cancel),
                onDismiss = { askDelete = null },
            ) {
                Text(stringRes(R.string.llm_benchmark__model_delete_message, "size" to Formatter.formatShortFileSize(context, model.totalBytes)))
            }
        }

        askMobileData?.let { model ->
            JetPrefAlertDialog(
                title = stringRes(R.string.llm_benchmark__mobile_data_title),
                confirmLabel = stringRes(R.string.llm_benchmark__mobile_data_confirm),
                onConfirm = {
                    LocalModelDownloads.start(context, model)
                    askMobileData = null
                },
                dismissLabel = stringRes(R.string.action__cancel),
                onDismiss = { askMobileData = null },
            ) {
                Text(
                    stringRes(
                        R.string.llm_benchmark__mobile_data_message,
                        "size" to Formatter.formatShortFileSize(context, model.totalBytes),
                    ),
                )
            }
        }
    }
}

@Composable
private fun title(result: BenchmarkResult): String {
    val name = "${result.config.model}, ${result.config.label}"
    return if (result.config.typingSeconds > 0) stringRes(R.string.llm_benchmark__result_typing, "name" to name) else name
}

@Composable
private fun summary(result: BenchmarkResult): String {
    result.error?.let { return stringRes(R.string.llm_benchmark__result_failed, "error" to it) }
    val speed = stringRes(
        R.string.llm_benchmark__result_speed,
        "fix" to result.fix?.median.toString(), "next" to result.next?.median.toString(),
        "read" to result.read?.median.toString(), "memory" to result.phoneMemoryUsedMb, "left" to result.phoneMemoryLeftMb,
    )
    if (result.typingMilliwatts == null) return speed
    return speed + "\n" + stringRes(
        if (result.charging) R.string.llm_benchmark__result_power_charging else R.string.llm_benchmark__result_power,
        "idle" to result.idleMilliwatts.toString(), "typing" to result.typingMilliwatts,
        "resting" to result.restingMilliwatts.toString(),
        "from" to result.batteryStartC, "to" to result.batteryEndC,
    )
}

private fun isMetered(context: Context): Boolean =
    context.getSystemService(ConnectivityManager::class.java)?.isActiveNetworkMetered != false

private fun share(context: Context, report: BenchmarkReport) {
    val send = Intent(Intent.ACTION_SEND)
        .setType("text/plain")
        .putExtra(Intent.EXTRA_SUBJECT, "Language model benchmark")
        .putExtra(Intent.EXTRA_TEXT, report.toMarkdown(withDetails = true))
    context.startActivity(Intent.createChooser(send, null))
}

/** Opens a filled-in issue in the browser. Nothing is sent before its button is pressed there. */
private fun postToGitHub(context: Context, report: BenchmarkReport) {
    fun uri(body: String) = Uri.parse(context.getString(R.string.florisboard__issue_tracker_url) + "/new").buildUpon()
        .appendQueryParameter("title", "Language model benchmark: ${report.device}")
        .appendQueryParameter("body", body)
        .build()
    // GitHub refuses addresses much beyond 8,000 characters.
    val full = uri(report.toMarkdown(withDetails = true))
    val target = if (full.toString().length <= 7_500) full else uri(report.toMarkdown(withDetails = false))
    context.startActivity(Intent(Intent.ACTION_VIEW, target))
}
