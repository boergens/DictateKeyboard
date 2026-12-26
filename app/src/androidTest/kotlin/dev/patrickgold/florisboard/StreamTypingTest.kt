package dev.patrickgold.florisboard

import android.view.inputmethod.InputMethodManager
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelClient
import dev.patrickgold.florisboard.ime.nlp.recording.TypingRecorder
import dev.patrickgold.florisboard.ime.text.key.KeyCode
import dev.patrickgold.florisboard.ime.text.keyboard.TextKey
import java.io.File
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/** Texts read out of a stream of presses by a language model alone, in a real text field. */
abstract class StreamTyping(model: String) : ModelTypingTest(readsLive = true, model) {
    protected val editorInstance by context.editorInstance()

    @Before
    fun readAlone() {
        startsOn = COVER_SCREEN
        instrumentation.runOnMainSync { activity.finish() }
        // What other tests have written in this app is no conversation, and the small model is easily led astray.
        runBlocking { TypingRecorder.delete(context) }
        openKeyboard()
        runBlocking { prefs.suggestion.readByModelAlone.set(true) }
        waitFor("the model to be ready") { LanguageModelClient.isReady && nlpManager.reading.isOn }
    }

    @After
    fun readWithADictionaryAgain() {
        runBlocking { prefs.suggestion.readByModelAlone.set(false) }
    }

    /** Capitals are the model's affair: it likes one at the beginning. */
    protected fun waitForText(text: String) = waitFor({ "\"$text\", but it is \"${text()}\"" }) { text().equals(text, ignoreCase = true) }

    /** A letter right above the space bar, hit at its lower edge by a thumb that wanted the bar. */
    protected fun missTheSpaceBar() {
        val bar = spaceBars().first().visibleBounds
        val row = keys().filter { it.computedData.code in 'a'.code..'z'.code }.let { all -> all.filter { it.visibleBounds.bottom == all.maxOf { key -> key.visibleBounds.bottom } } }
        val letter: TextKey = row.first { it.computedData.code == 'n'.code && it.visibleBounds.center.x in bar.left..bar.right }
        tap(letter, below = 0.54f)
    }

    /** Types [text]; an underscore is a space that misses the bar. */
    protected fun write(text: String) = text.forEach { char ->
        when (char) {
            ' ' -> tap(spaceBars().first())
            '_' -> missTheSpaceBar()
            else -> type(char.toString())
        }
    }
}

@RunWith(AndroidJUnit4::class)
class StreamTypingTest : StreamTyping(STORIES) {
    @Test
    fun aMissedSpaceBarIsASpaceAllTheSame() {
        write("once upon_a time")
        waitForText("once upon a time")
        screenshot("stream-missed-space")
        write(" there was")
        waitForText("once upon a time there was")
        // The keyboard and the field agree on what stands there.
        waitFor({ "the keyboard to know, which takes it for \"${editorInstance.activeContent.textBeforeSelection}\"" }) {
            editorInstance.activeContent.textBeforeSelection == text()
        }
    }

    @Test
    fun takesTouchesBackOneByOneAcrossWords() {
        write("once upon a")
        waitForText("once upon a")
        repeat(6) { tap(key(KeyCode.DELETE)) }
        waitForText("once ")
        write("upon a time")
        waitForText("once upon a time")
        repeat(20) { tap(key(KeyCode.DELETE)) }
        waitForText("")
        write("once")
        waitForText("once")
    }

    @Test
    fun writesMoreThanStaysOpen() {
        val text = "the little girl went to the park and she was very happy"
        write(text)
        waitForText(text)
        tap(key('.'.code))
        waitForText("$text.")
        write(" she was")
        waitForText("$text. she was")
        screenshot("stream-sentence")
    }

    @Test
    fun readsWhatComesRightBehindAComma() {
        write("once")
        tap(key(','.code))
        write("upon")
        waitFor("what is behind the comma to be read") { nlpManager.reading.isStreaming }
        write("_a time")
        waitForText("once,upon a time")
    }

    @Test
    fun goesOnWhenTheModelDies() {
        write("once up")
        shell("am crash ${shell("pidof ${context.packageName}:llm")}")
        waitFor("the keyboard to notice") { !nlpManager.reading.isOn }
        write("on a")
        waitForText("once upon a")
    }

    /** Whoever looks at a recording wants to know what the model was given, and not only what it made of it. */
    @Test
    fun recordsWhatTheModelReads() {
        runBlocking { prefs.suggestion.recordTyping.set(true) }
        try {
            waitFor("the recording to begin") { TypingRecorder.isOn }
            // The recording tells the time by the fields that were opened, and this one was open before it began.
            instrumentation.runOnMainSync { context.getSystemService(InputMethodManager::class.java).restartInput(activity.field) }
            waitFor("the field to be recorded") {
                tap(key('x'.code)); tap(key(KeyCode.DELETE))
                runBlocking { TypingRecorder.recent(1) }.isNotEmpty()
            }
            write("once upon a time")
            waitForText("once upon a time")
            // Sent off: the field is empty at once.
            instrumentation.runOnMainSync { activity.field.setText("") }
            waitFor("the keyboard to see that") { editorInstance.activeContent.textBeforeSelection.isEmpty() }
            write("there was a little girl named lily")
            waitForText("there was a little girl named lily")
            fun JsonObject.says(name: String) = (get(name) as? JsonPrimitive)?.content
            fun recorded() = runBlocking { TypingRecorder.recent(5) }.map { Json.parseToJsonElement(it).jsonObject }
            fun List<JsonObject>.asked() = count { it.says("e") == "ask" }
            fun List<JsonObject>.answered() = count { it.says("e") == "answer" }
            // What was typed stands there whether it has been read or not, and a slow machine may still be busy with the first message.
            waitFor({
                "the second message to be read, but there is only\n" + recorded().filter { it.says("e") in setOf("field", "earlier", "ask", "answer") }.joinToString("\n") { it.toString().take(150) }
            }) { recorded().let { all -> all.count { it.says("e") == "earlier" } > 1 && all.asked() == all.answered() } }
            val told = recorded()
            // Beside the pictures, for whoever wants to know what went wrong on another machine.
            File(context.getExternalFilesDir(null), "screenshots").apply { mkdirs() }.resolve("recording.jsonl").writeText(told.joinToString("\n", postfix = "\n"))
            assertEquals(listOf("", "once upon a time\n"), told.filter { it.says("e") == "earlier" }.map { it.says("text")?.lowercase() })
            val asks = told.drop(told.indexOfLast { it.says("e") == "earlier" }).filter { it.says("e") == "ask" }
            assertEquals("", asks.first().says("context"))
            // How much of it is fixed by the last question depends on how often there was time for one.
            for (ask in asks) assertTrue("$ask", "there was a little girl named lily".startsWith(ask.says("context")!!.lowercase()))
        } finally {
            runBlocking { prefs.suggestion.recordTyping.set(false); TypingRecorder.delete(context) }
        }
    }
}

/** The same with a model that knows a language, if somebody has put one there. */
@RunWith(AndroidJUnit4::class)
class StreamWithARealModelTest : StreamTyping("/data/local/tmp/language.gguf") {
    @Test
    fun readsWhatWasMeant() {
        write("yes please you_can go_ahead with that")
        waitForText("yes please you can go ahead with that")
        screenshot("stream-real")
        write(" i will nkt buy it tomorroe morning")
        waitForText("yes please you can go ahead with that i will not buy it tomorrow morning")
        tap(key('.'.code))
        waitForText("yes please you can go ahead with that i will not buy it tomorrow morning.")
        screenshot("stream-real-sentence")
    }
}
