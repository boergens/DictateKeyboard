package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.llm.ContextWindow
import dev.patrickgold.florisboard.ime.nlp.llm.Decoded
import java.io.File
import kotlin.test.Test
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.currentTime
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.float
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * Types again what somebody typed, touch by touch, deletions and pauses included, with the app's own reader and a real model on
 * the desk (tools/llm-eval/decode.cpp), which takes as long as it does on a phone. Says what stands there after every key.
 *
 * Runs only when STREAM_REPLAY names a file: first a line {"earlier": what was written before, "text": what stands there already},
 * then a line for every key {"t": milliseconds, "code": what it does, "x", "y": where, in pixels, "keys": [[code, left, top, width,
 * height], ...] if they are other ones than before}. STREAM_MODEL is the command that starts the model, its words apart by tabs, and
 * STREAM_OUT the file for the result.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class StreamReplayTest {
    private class Page(override var text: String) : StreamReader.Editor {
        override fun append(text: String) { this.text += text }
        override fun replace(old: String, new: String) = text.endsWith(old).also { if (it) text = text.removeSuffix(old) + new }
    }

    private class Desk(command: List<String>, private val earlier: String) {
        val process: Process = ProcessBuilder(command).redirectError(File("/dev/null")).start()
        private val out = process.outputStream.bufferedWriter()
        private val answers = process.inputStream.bufferedReader()

        init { say(buildJsonObject { putJsonObject("keys") { for (c in 'a'..'z') putJsonArray("$c") { add(0); add(0) } } }) }

        private fun say(what: JsonObject) { out.write(what.toString()); out.newLine(); out.flush() }

        fun read(before: String, context: String, gone: Int, presses: StreamReader.Evidence, isOver: Boolean): Pair<Decoded.Answer, Boolean> {
            say(buildJsonObject {
                put("before", before); put("text", context); put("gone", gone); put("stream", true); put("open", !isOver); put("keys", ""); putJsonArray("points") {}
                putJsonObject("evidence") {
                    putJsonArray("letters") { presses.letters.forEach { add(it) } }
                    putJsonArray("spaces") { presses.spaces.forEach { add(it) } }
                    putJsonArray("again") { presses.again.forEach { add(it) } }
                    putJsonArray("meant") { presses.meant.forEach { add(it) } }
                }
            })
            val answer = Json.parseToJsonElement(checkNotNull(answers.readLine()) { "the model has ended" }).jsonObject
            val words = answer.getValue("words").jsonArray.map { it as JsonArray }.map { w ->
                Decoded(
                    w[0].jsonPrimitive.content, w[5].jsonPrimitive.content, w[1].jsonPrimitive.float, w[2].jsonPrimitive.float, w[3].jsonPrimitive.float,
                    w[4].jsonArray.map { it.jsonPrimitive.content }, w[6].jsonArray.map { it.jsonPrimitive.int },
                )
            }
            return Decoded.Answer(words, answer.getValue("runs").jsonPrimitive.int, 0) to (answer.getValue("ahead").jsonPrimitive.float > 0)
        }
    }

    @Test
    fun `types it again`() = runTest(timeout = kotlin.time.Duration.parse("10m")) {
        val file = System.getenv("STREAM_REPLAY")
        assumeTrue(file != null)
        val lines = File(file).readLines().map { Json.parseToJsonElement(it).jsonObject }
        val earlier = lines.first()["earlier"]?.jsonPrimitive?.content.orEmpty()
        val desk = Desk(System.getenv("STREAM_MODEL").split('\t'), earlier)
        val page = Page(lines.first()["text"]?.jsonPrimitive?.content.orEmpty())
        val window = ContextWindow()
        var freeAt = 0L
        var slowest = 0L
        val said = ArrayList<String>()
        val model = object : StreamReader.Model {
            override fun before(context: String) = earlier
            override suspend fun read(before: String, context: String, gone: Int, presses: StreamReader.Evidence, isOver: Boolean): Decoded.Answer {
                val asked = currentTime
                val (answer, isAhead) = desk.read(before, context, gone, presses, isOver)
                // As measured on a Galaxy Z Fold8 Ultra: a run takes about 90 ms, and so does reading ahead, which the next question waits for.
                val done = maxOf(asked, freeAt) + 5 + answer.runs * 90L
                freeAt = done + if (isAhead) 90 else 0
                slowest = maxOf(slowest, done - asked)
                delay(done - asked)
                said += "   ${done}  ${presses.count} touches, ${answer.runs} runs, ${done - asked} ms, behind [${before.takeLast(90).replace('\n', '/')}|$context]: " +
                    answer.words.take(3).joinToString(" | ") { "${it.begun}~${it.text.drop(it.begun.length)} ${"%.1f".format(it.score)}" }
                return answer
            }
            override suspend fun predict(context: String, count: Int) = emptyList<String>()
        }
        val reader = StreamReader(page, model, backgroundScope)
        lateinit var layout: KeyProximityInfo.Layout
        var unit = 1f
        val begin = lines[1].getValue("t").jsonPrimitive.long
        for (line in lines.drop(1)) {
            line["keys"]?.jsonArray?.map { key -> key.jsonArray.map { it.jsonPrimitive.float } }?.let { keys ->
                unit = keys[0][3]
                val letters = keys.filter { it[0] >= 32 }
                layout = KeyProximityInfo.Layout(
                    IntArray(letters.size) { letters[it][0].toInt() }, FloatArray(letters.size) { (letters[it][1] + letters[it][3] / 2) / unit },
                    FloatArray(letters.size) { (letters[it][2] + letters[it][4] / 2) / unit },
                    keys.map { KeyProximityInfo.KeyBox(it[0].toInt(), it[1] / unit, it[2] / unit, it[3] / unit, it[4] / unit) },
                )
            }
            advanceTimeBy(line.getValue("t").jsonPrimitive.long - begin - currentTime + 1)
            val code = line.getValue("code").jsonPrimitive.int
            val x = line["x"]?.jsonPrimitive?.float?.div(unit) ?: Float.NaN
            val y = line["y"]?.jsonPrimitive?.float?.div(unit) ?: Float.NaN
            when {
                code == -7 -> if (reader.takeBack() == 0) page.text = page.text.dropLast(1)
                code == 10 -> page.text += "\n"
                code == ' '.code -> if (!reader.space(Press(' ', x, y))) page.text += " "
                code.toChar().lowercaseChar() in 'a'..'z' -> {
                    val text = page.text
                    val place = if (text.isEmpty() || text.last().isWhitespace() || text.last() in ",;!?…([{\"") window.of(text) else null
                    if (!reader.press(code.toChar(), x, y, layout, place)) page.text += code.toChar()
                }
                code > 0 -> { reader.finish(); page.text += code.toChar() }
            }
            said += "${line.getValue("t").jsonPrimitive.long}  ${if (code == -7) "⌫" else if (code == 10) "⏎" else code.toChar().toString()}  [${page.text.takeLast(60)}]"
        }
        advanceTimeBy(10_000)
        said += "end  [${page.text}]   slowest answer $slowest ms"
        System.getenv("STREAM_OUT")?.let { File(it).writeText(said.joinToString("\n", postfix = "\n")) }
        desk.process.destroy()
    }
}
