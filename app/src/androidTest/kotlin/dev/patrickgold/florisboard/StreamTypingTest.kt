package dev.patrickgold.florisboard

import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelClient
import dev.patrickgold.florisboard.ime.text.key.KeyCode
import dev.patrickgold.florisboard.ime.text.keyboard.TextKey
import kotlinx.coroutines.runBlocking
import org.junit.After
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
