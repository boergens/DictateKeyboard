package dev.patrickgold.florisboard

import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.patrickgold.florisboard.ime.nlp.llm.DecisionLog
import dev.patrickgold.florisboard.ime.nlp.llm.LoggedWord
import dev.patrickgold.florisboard.ime.text.key.KeyCode
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Words read out of all their presses while they are typed, in a real text field. */
@RunWith(AndroidJUnit4::class)
class LiveReadingTest : ModelTypingTest(readsLive = true) {
    private val editorInstance by context.editorInstance()

    private fun waitForText(text: String) = waitFor({ "\"$text\", but it is \"${text()}\"" }) { text() == text }

    /** What the keyboard believes to stand before the cursor. */
    private fun known() = editorInstance.activeContent.textBeforeSelection

    private fun onceUponA() {
        for (word in listOf("once", "upon", "a")) {
            type(word)
            tap(spaceBars().first())
        }
        waitForText("once upon a ")
        waitFor({ "the model to expect \"time\", among ${offers()}" }) { "time" in offers().take(3) }
    }

    @Test
    fun showsTheWordTheModelExpectsAndGivesTheKeysTheirSayBack() {
        DecisionLog.clear(context)
        runBlocking { prefs.suggestion.decisionLog.set(true) }
        onceUponA()
        type("ti")
        // An "n", but on its edge towards the "m".
        tap(key('n'.code), beside = 0.4f)
        waitForText("once upon a tim")
        // And an "r" towards the "e".
        tap(key('r'.code), beside = -0.4f)
        waitForText("once upon a time")
        screenshot("reading-word")
        tap(spaceBars().first())
        waitForText("once upon a time ")
        val entry = DecisionLog.words.value.first()
        assertEquals("$entry", listOf("tinr", "time", LoggedWord.Outcome.READ), listOf(entry.typed, entry.result, entry.outcome))
        assertEquals("$entry", 4, entry.taps.count { it.x != null })

        tap(key(KeyCode.DELETE))
        waitForText("once upon a tinr ")
        // Both words are as long, so the cursor has not moved, and nobody tells the keyboard that the text is another.
        waitFor({ "the keyboard to know, which takes it for \"${known()}\"" }) { known() == "once upon a tinr " }
        assertTrue(DecisionLog.words.value.first().undone)
        // Taken back once, it is meant.
        repeat(5) { tap(key(KeyCode.DELETE)) }
        waitForText("once upon a ")
        type("ti")
        tap(key('n'.code), beside = 0.4f)
        tap(key('r'.code), beside = -0.4f)
        tap(spaceBars().first())
        waitForText("once upon a tinr ")
    }

    @Test
    fun takesPressesBackOneByOne() {
        onceUponA()
        type("ti")
        tap(key('n'.code), beside = 0.4f)
        waitForText("once upon a tim")
        tap(key(KeyCode.DELETE))
        waitForText("once upon a ti")
        // Typed again it is meant.
        tap(key('n'.code), beside = 0.4f)
        waitForText("once upon a tin")
        repeat(3) { tap(key(KeyCode.DELETE)) }
        waitForText("once upon a ")
        tap(key(KeyCode.DELETE))
        waitForText("once upon a")
    }

    @Test
    fun writesWholeSentences() {
        val words = "the little girl went to the park and she was very happy".split(' ')
        for (word in words) {
            type(word)
            tap(spaceBars().last())
        }
        waitForText(words.joinToString(" ") + " ")
        tap(key(KeyCode.DELETE))
        tap(key('.'.code))
        waitForText(words.joinToString(" ") + ".")
        screenshot("reading-sentence")
    }

    @Test
    fun readsOnTheCoverScreenToo() {
        startsOn = COVER_SCREEN
        instrumentation.runOnMainSync { activity.finish() }
        openKeyboard()
        // The model is started again along with the keyboard.
        waitForReading()
        onceUponA()
        type("ti")
        tap(key('n'.code), beside = 0.4f)
        tap(key('r'.code), beside = -0.4f)
        waitForText("once upon a time")
        screenshot("reading-folded")
    }

    @Test
    fun goesOnWhenTheModelDies() {
        type("onc")
        shell("am crash ${shell("pidof ${context.packageName}:llm")}")
        // It takes a moment until the keyboard hears of it. The rest of the word is written as it is typed, and
        // the word is one that nothing would correct.
        waitFor("the keyboard to notice") { !nlpManager.reading.isOn }
        type("e")
        tap(spaceBars().first())
        type("upon")
        tap(spaceBars().first())
        waitForText("once upon ")
    }
}
