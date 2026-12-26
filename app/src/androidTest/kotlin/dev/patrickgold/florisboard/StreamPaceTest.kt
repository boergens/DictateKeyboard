package dev.patrickgold.florisboard

import android.content.Intent
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.llm.Decoded
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelChoice
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelClient
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModels
import dev.patrickgold.florisboard.ime.nlp.reading.Press
import dev.patrickgold.florisboard.ime.nlp.reading.StreamReader
import dev.patrickgold.florisboard.testing.TypingTestActivity
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Whether the model keeps up with somebody who types: the sentences of llm/eval-decode/pace.py, with a press every so many
 * milliseconds (`-e pace 190`), read with the model the app would use. It needs neither the keyboard nor the screen. Says how
 * long every answer took, how many presses it was behind by then, and what stood there in the end. A phone is what this is for;
 * the sentences are expected at /data/local/tmp/pace.jsonl, and the model where the app has its own.
 */
@RunWith(AndroidJUnit4::class)
class StreamPaceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val arguments = InstrumentationRegistry.getArguments()
    private val pace = arguments.getString("pace")?.toLong() ?: 190L
    private val most = arguments.getString("sentences")?.toInt() ?: 25

    /** So many characters of earlier messages stand in front of every sentence, if it says so (`-e earlier 16000`): the other sentences. */
    private val earlier = arguments.getString("earlier")?.toInt() ?: 0

    private class Page : StreamReader.Editor {
        override var text = ""
        override fun append(text: String) { this.text += text }
        override fun replace(old: String, new: String) = text.endsWith(old).also { if (it) text = text.removeSuffix(old) + new }
    }

    private class Asked(val waited: Long, val millis: Long, val runs: Int, val behind: Int, val isOver: Boolean)

    @Test
    fun keepsUp() = runBlocking {
        val file = File(context.filesDir, "pace.jsonl")
        assumeTrue("$file is not there", file.isFile)
        val lines = file.readLines()
        val head = JSONObject(lines.first())
        val setups = LanguageModels.setups(context, LanguageModelChoice.AUTOMATIC, LanguageModels.hint(""))
        assumeTrue("There is no model", setups.isNotEmpty())
        // As with somebody who types: a phone that dozes lets its processor sleep, and single answers take seconds.
        val screen = InstrumentationRegistry.getInstrumentation().startActivitySync(
            Intent(context, TypingTestActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK).putExtra(TypingTestActivity.STAYS_ON, true),
        )
        val started = SystemClock.elapsedRealtime()
        LanguageModelClient.attach(context, setups)
        while (!LanguageModelClient.isReady && SystemClock.elapsedRealtime() - started < 120_000) delay(200)
        val state = LanguageModelClient.state.value
        assertTrue("$state", LanguageModelClient.isReady)
        Log.i(TAG, "ready after ${SystemClock.elapsedRealtime() - started} ms: $state")

        val keys = head.getJSONObject("keys")
        val bar = head.getJSONArray("bar")
        val letters = ('a'..'z').toList()
        fun at(letter: Char, i: Int) = keys.getJSONArray(letter.toString()).getDouble(i).toFloat()
        val layout = KeyProximityInfo.Layout(
            IntArray(26) { letters[it].code }, FloatArray(26) { at(letters[it], 0) }, FloatArray(26) { at(letters[it], 1) },
            listOf(bar.getDouble(0).toFloat() to bar.getDouble(1).toFloat()).map { (left, right) -> KeyProximityInfo.KeyBox(' '.code, left, bar.getDouble(2).toFloat() - 0.45f, right - left, 0.9f) },
        )
        val messages = lines.drop(1).map { JSONObject(it).getString("truth") + "\n" }
        val given = if (earlier == 0) null else generateSequence(0) { it + 1 }.runningFold("") { text, i -> messages[i % messages.size] + text }.first { it.length > earlier - 100 }
        val all = ArrayList<Asked>()
        val out = File(context.getExternalFilesDir(null), "pace-$pace.jsonl").apply { writeText("") }
        for (line in lines.drop(1).take(most)) {
            val sentence = JSONObject(line)
            val typed = sentence.getString("keys")
            val before = given ?: sentence.getString("before")
            val points = sentence.getJSONArray("points")
            var pressed = 0
            val asked = ArrayList<Asked>()
            val page = Page()
            val model = object : StreamReader.Model {
                override fun before(context: String) = before
                override suspend fun read(before: String, context: String, gone: Int, presses: StreamReader.Evidence, isOver: Boolean): Decoded.Answer? {
                    val from = SystemClock.elapsedRealtime()
                    val answer = LanguageModelClient.read(before, context, gone, presses.letters, presses.spaces, presses.again, presses.meant, isOver)
                    if (answer != null) asked += Asked(SystemClock.elapsedRealtime() - from, answer.millis, answer.runs, pressed - gone - presses.count, isOver)
                    return answer
                }
                override suspend fun predict(context: String, count: Int) = LanguageModelClient.predict(context, count, before)
            }
            withContext(Dispatchers.Main) {
                val reader = StreamReader(page, model, this)
                // The model has read what was written before by the time somebody begins.
                reader.arrive("")
                delay(700)
                val begin = SystemClock.elapsedRealtime()
                typed.forEachIndexed { i, char ->
                    delay(maxOf(0L, begin + i * pace - SystemClock.elapsedRealtime()))
                    val x = points.getDouble(2 * i).toFloat()
                    val y = points.getDouble(2 * i + 1).toFloat()
                    pressed = i + 1
                    if (char == ' ') { if (!reader.space(Press(' ', x, y))) page.append(" ") } else {
                        if (!reader.press(char, x, y, layout, page.text.trimEnd().takeIf { page.text.isEmpty() || page.text.last() == ' ' })) page.append(char.toString())
                    }
                }
                delay(400)
                reader.finish()
                delay(900)
                coroutineContext.cancelChildren()
            }
            all += asked
            out.appendText(
                JSONObject().put("typed", typed).put("meant", sentence.getString("truth")).put("got", page.text).put("ms", org.json.JSONArray(asked.map { it.millis }))
                    .put("waited", org.json.JSONArray(asked.map { it.waited })).put("runs", org.json.JSONArray(asked.map { it.runs }))
                    .put("behind", org.json.JSONArray(asked.map { it.behind })).put("over", org.json.JSONArray(asked.map { if (it.isOver) 1 else 0 })).toString() + "\n",
            )
            Log.i(TAG, "${page.text}   (${asked.size} answers for ${typed.length} presses)")
        }
        LanguageModelClient.attach(context, emptyList())
        screen.finish()
        fun List<Long>.at(share: Double) = sorted()[(share * (size - 1)).toInt()]
        val typing = all.filter { !it.isOver }
        Log.i(TAG, "a press every $pace ms, ${given?.length ?: "few"} characters in front: waited ${typing.map { it.waited }.at(0.5)} ms (median), ${typing.map { it.waited }.at(0.9)} (90 %), ${typing.maxOf { it.waited }} (most); " +
            "in the model ${typing.map { it.millis }.at(0.5)}, ${typing.map { it.millis }.at(0.9)}; behind by ${typing.map { it.behind }.average()} presses on average, ${typing.maxOf { it.behind }} at the most")
        assertTrue(all.isNotEmpty())
    }

    private companion object {
        const val TAG = "StreamPace"
    }
}
