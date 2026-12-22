package dev.patrickgold.florisboard

import android.content.Intent
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.view.accessibility.AccessibilityNodeInfo
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.nlp.llm.DecisionLog
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelChoice
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelClient
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModels
import dev.patrickgold.florisboard.ime.nlp.llm.LoggedWord
import dev.patrickgold.florisboard.ime.text.key.KeyCode
import kotlin.math.abs
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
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
    private val prefs by FlorisPreferenceStore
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
        shell("settings put global animator_duration_scale 0")
        runBlocking { prefs.suggestion.decisionLog.set(false) }
        DecisionLog.clear(context)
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
        DecisionLog.clear(context)
        runBlocking { prefs.suggestion.decisionLog.set(true) }
        for (word in listOf("once", "upon", "a")) {
            type(word)
            tap(spaceBars().first())
        }
        type("tim")
        // Still an "r", but on its edge towards the "e".
        tap(key('r'.code), beside = -0.4f)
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

        val entry = DecisionLog.words.value.first()
        assertEquals("$entry", listOf("timr", "time"), listOf(entry.typed, entry.result))
        assertEquals("$entry", LoggedWord.Outcome.CHANGED, entry.outcome)
        assertTrue("$entry", entry.undone)
        assertEquals("once upon a", entry.before)
        assertEquals("$entry", listOf(false, false, false, true), entry.taps.map { it.isClose })
        assertTrue("$entry", entry.taps.take(3).all { it.distance!! < 0.1f && it.neighbourDistance!! > 0.8f })
        assertEquals("$entry", "e", entry.taps[3].neighbour)
        assertEquals("$entry", 0.4f, entry.taps[3].distance!!, 0.05f)
        assertTrue("$entry", entry.taps.all { abs(it.major!! - FINGER_LENGTH) < 0.05f && it.at != null })
        assertEquals("$entry", mapOf(3 to 'e'), entry.meantKeys().mapValues { it.value.code.toChar() })
        // The picture has the keys where they are on the screen.
        val drawn = entry.keyboard!!
        assertEquals("$entry", 2, drawn.keys.count { it.code == KeyCode.SPACE })
        val width = key('q'.code).visibleBounds.width
        for (letter in 'a'..'z') {
            val seen = key(letter.code).visibleBounds.center
            assertEquals("$letter", seen.x / width, drawn.find(letter)!!.centerX, 0.02f)
            assertEquals("$letter", seen.y / width, drawn.find(letter)!!.centerY, 0.02f)
        }
        assertTrue("$entry", entry.choices.filter { it.score != null }.map { it.word }.containsAll(listOf("timr", "time")))
        assertEquals(listOf("a", "upon", "once"), DecisionLog.words.value.drop(1).map { it.typed })

        // The emulator is set up to skip animations, and this one is to be seen.
        shell("settings put global animator_duration_scale 1")
        context.startActivity(
            Intent(Intent.ACTION_VIEW, Uri.parse("ui://florisboard/settings/typing/decision-log"))
                .addCategory(Intent.CATEGORY_BROWSABLE).setPackage(context.packageName)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK),
        )
        waitFor("the entry in the log") { shown("you took it back") != null }
        generateSequence(shown("you took it back")) { it.parent }.first { it.isClickable }.performAction(AccessibilityNodeInfo.ACTION_CLICK)
        for (i in 1..4) screenshot("decision-log-playing-$i")
        waitFor("its story") { shown("as typed, but in no dictionary") != null }
        waitFor("the end of the replay") { shown("timr → time", exactly = true) != null }
        screenshot("decision-log")
        showOn(COVER_SCREEN)
        waitFor("the entry to be open on the cover screen as well") { shown("as typed, but in no dictionary") != null }
        screenshot("decision-log-folded")
    }

    @Test
    fun logsNothingUnlessItIsToldTo() {
        DecisionLog.clear(context)
        type("once")
        tap(spaceBars().first())
        waitFor("the text, which is now \"${text()}\"") { text() == "once " }
        assertEquals(emptyList<LoggedWord>(), DecisionLog.words.value)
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

    /** The part of the window in front that says [text]. Looked for by hand, because Compose does not answer when asked for a text. */
    private fun shown(text: String, exactly: Boolean = false): AccessibilityNodeInfo? {
        fun find(node: AccessibilityNodeInfo): AccessibilityNodeInfo? =
            if (node.text?.let { if (exactly) it.toString() == text else it.contains(text) } == true) node else (0 until node.childCount).firstNotNullOfOrNull { i -> node.getChild(i)?.let(::find) }
        return instrumentation.uiAutomation.rootInActiveWindow?.let(::find)
    }

    private companion object {
        const val MODEL = "/data/local/tmp/stories260K.gguf"
    }
}
