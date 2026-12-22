package dev.patrickgold.florisboard

import android.os.ParcelFileDescriptor
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelChoice
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelClient
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModels
import dev.patrickgold.florisboard.ime.text.key.KeyCode
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Typing with a language model at work, from the finger to the strip and back into the text. The model is one
 * of a megabyte that has only read children's stories, put where the app expects a real one, so what it is
 * asked about is how those begin.
 */
@RunWith(AndroidJUnit4::class)
class LanguageModelTypingTest : TypingTest() {
    private val nlpManager by context.nlpManager()
    private val file = LanguageModels.file(context, LanguageModels.QWEN)

    @Before
    fun loadModel() {
        file.parentFile?.mkdirs()
        ParcelFileDescriptor.AutoCloseInputStream(instrumentation.uiAutomation.executeShellCommand("cat $MODEL"))
            .use { input -> file.outputStream().use { input.copyTo(it) } }
        assumeTrue("$MODEL is not there", file.length() > 1_000_000)
        // The keyboard opened before there was a model.
        LanguageModelClient.attach(context, LanguageModels.setups(context, LanguageModelChoice.AUTOMATIC, listOf("English")))
        waitFor("the model to be ready, which is now ${LanguageModelClient.state.value}") { LanguageModelClient.isReady }
    }

    @After
    fun removeModel() {
        LanguageModelClient.attach(context, emptyList())
        file.delete()
    }

    private fun offers() = nlpManager.activeCandidates.map { it.text.toString() }

    @Test
    fun guessesTheNextWordAndCompletesIt() {
        for (word in listOf("once", "upon", "a")) {
            type(word)
            tap(spaceBars().first())
        }
        waitFor("the model's guess, among ${offers()}") { "time" in offers().take(3) }
        screenshot("model-next-word")
        type("ti")
        waitFor("the guess to become the completion, among ${offers()}") { "time" in offers().take(3) }
        type("me")
        tap(spaceBars().first())
        waitFor("the text, which is now \"${text()}\"") { text() == "once upon a time " }
    }

    @Test
    fun correctsAWordAndGivesItBack() {
        for (word in listOf("once", "upon", "a")) {
            type(word)
            tap(spaceBars().first())
        }
        type("timr")
        // An emulator takes many times as long as a phone to look words up, and a space does not wait for ever.
        waitFor("the correction in the strip, which is ${offers()}") {
            LanguageModelClient.statistics.value.judged > 0 &&
                nlpManager.activeCandidates.any { it.text.toString() == "time" && it.isEligibleForAutoCommit }
        }
        tap(spaceBars().first())
        waitFor("the correction in \"${text()}\"") { text() == "once upon a time " }
        assertTrue("The model was not asked", LanguageModelClient.statistics.value.judged > 0)
        screenshot("model-corrected")
        tap(key(KeyCode.DELETE))
        waitFor("what was typed, in \"${text()}\"") { text() == "once upon a timr " }
    }

    @Test
    fun typingGoesOnWhenTheModelDies() {
        type("once")
        val process = shell("pidof ${context.packageName}:llm")
        assertTrue("There is no process to end", process.isNotEmpty())
        shell("am crash $process")
        tap(spaceBars().first())
        type("upon")
        tap(spaceBars().first())
        waitFor("the text, which is now \"${text()}\"") { text() == "once upon " }
    }

    private companion object {
        const val MODEL = "/data/local/tmp/stories260K.gguf"
    }
}
