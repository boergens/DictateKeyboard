package dev.patrickgold.florisboard.ime.nlp.llm

import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlin.math.roundToInt

/** One run: a model on one processor. [typingSeconds] > 0 types at a human pace to measure heat and power. */
@Serializable
data class BenchmarkConfig(
    val model: String,
    val path: String,
    val gpu: Boolean,
    val threads: Int,
    val typingSeconds: Int = 0,
) {
    val processor: String get() = if (gpu) "GPU" else "CPU ×$threads"
}

/** Milliseconds. */
@Serializable
data class Timing(val median: Double, val p90: Double, val max: Double) {
    companion object {
        fun of(samples: List<Double>): Timing {
            if (samples.isEmpty()) return Timing(0.0, 0.0, 0.0)
            val sorted = samples.sorted()
            fun at(share: Double) = (sorted[((sorted.size - 1) * share).roundToInt()] * 10).roundToInt() / 10.0
            return Timing(at(0.5), at(0.9), at(1.0))
        }
    }
}

@Serializable
data class BenchmarkResult(
    val config: BenchmarkConfig,
    val error: String? = null,
    /** Which CPU library and GPU were picked, and what llama.cpp says about them. */
    val engine: String = "",
    val loadMs: Int = 0,
    val words: Int = 0,
    /** Reading one more word of the text, judging the corrections of a word, and guessing the next one. */
    val read: Timing? = null,
    val fix: Timing? = null,
    val next: Timing? = null,
    /** How often the model's favourite was the word that was meant: the same on every processor, or it miscalculates. */
    val right: Int = 0,
    val predicted: Int = 0,
    val truthLogProb: Double = 0.0,
    val memoryMb: Int = 0,
    val batteryStartC: Double = 0.0,
    val batteryEndC: Double = 0.0,
    val headroomEnd: Double? = null,
    val thermalStatus: Int = 0,
    val charging: Boolean = false,
    val idleMilliwatts: Int? = null,
    val typingMilliwatts: Int? = null,
) {
    /** What typing one word costs all together. */
    val perWord: Double get() = (read?.median ?: 0.0) + (fix?.median ?: 0.0) + (next?.median ?: 0.0)
}

@Serializable
data class BenchmarkReport(
    val device: String,
    val soc: String,
    val android: String,
    val app: String,
    val ramMb: Int,
    val results: List<BenchmarkResult>,
) {
    /** A table for people and the numbers behind it for whoever evaluates them. */
    fun toMarkdown(withDetails: Boolean): String = buildString {
        appendLine("**$device** ($soc, $ramMb MB RAM), Android $android, app $app")
        appendLine()
        appendLine("| model | on | fix ms | next ms | read ms | right | predicted | load s | MB | °C | mW idle → typing |")
        appendLine("|---|---|---|---|---|---|---|---|---|---|---|")
        for (r in results) {
            val name = r.config.model + if (r.config.typingSeconds > 0) ", typing" else ""
            if (r.error != null) {
                appendLine("| $name | ${r.config.processor} | ${r.error.replace('|', '/').replace('\n', ' ')} | | | | | | | | |")
                continue
            }
            val power = if (r.typingMilliwatts != null) "${r.idleMilliwatts} → ${r.typingMilliwatts}" + (if (r.charging) " (charging)" else "") else ""
            appendLine(
                "| $name | ${r.config.processor} | ${r.fix?.median} (${r.fix?.p90}) | ${r.next?.median} (${r.next?.p90}) " +
                    "| ${r.read?.median} (${r.read?.p90}) | ${r.right}/${r.words} | ${r.predicted}/${r.words} | ${r.loadMs / 1000.0} " +
                    "| ${r.memoryMb} | ${r.batteryStartC} → ${r.batteryEndC} | $power |",
            )
        }
        appendLine()
        appendLine("Median, and in brackets what nine out of ten stay under.")
        if (withDetails) {
            appendLine()
            appendLine("```json")
            // The path says nothing and names folders.
            appendLine(Json.encodeToString(copy(results = results.map { it.copy(config = it.config.copy(path = "")) })))
            appendLine("```")
        }
    }
}

/** The sentences to type, with the candidates the correction engine had for every word (tools/llm-eval). */
@Serializable
data class BenchmarkText(val sentences: List<List<Word>>) {
    /** [candidates] begin with [word], the one that was meant. */
    @Serializable
    data class Word(val before: String, val word: String, val candidates: List<String>)
}
