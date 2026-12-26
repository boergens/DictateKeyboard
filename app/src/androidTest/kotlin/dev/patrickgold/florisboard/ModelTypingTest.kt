package dev.patrickgold.florisboard

import android.os.ParcelFileDescriptor
import android.view.accessibility.AccessibilityNodeInfo
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.nlp.llm.DecisionLog
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelChoice
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelClient
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModels
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assume.assumeTrue
import org.junit.Before

/**
 * Typing with a language model at work. The model is one of a megabyte that has only read children's stories,
 * put where the app expects a real one, so what it is asked about is how those begin.
 */
abstract class ModelTypingTest(private val readsLive: Boolean, private val model: String = STORIES) : TypingTest() {
    protected val nlpManager by context.nlpManager()
    protected val prefs by FlorisPreferenceStore
    private val file = LanguageModels.file(context, LanguageModels.QWEN)

    @Before
    fun loadModel() {
        file.parentFile?.mkdirs()
        ParcelFileDescriptor.AutoCloseInputStream(instrumentation.uiAutomation.executeShellCommand("cat $model"))
            .use { input -> file.outputStream().use { input.copyTo(it) } }
        assumeTrue("$model is not there", file.length() > 1_000_000)
        // The keyboard opened before there was a model.
        runBlocking {
            prefs.suggestion.liveReading.set(readsLive)
            // A run that was cut off may have left it on.
            prefs.suggestion.readByModelAlone.set(false)
        }
        LanguageModelClient.attach(context, LanguageModels.setups(context, LanguageModelChoice.AUTOMATIC, listOf("English")))
        waitFor("the model to be ready, which is now ${LanguageModelClient.state.value}") { LanguageModelClient.isReady }
        if (readsLive) waitForReading()
    }

    /** The model being ready is not enough: it has to look at all the words first, and until then none is read. */
    protected fun waitForReading() = waitFor("the words to be ready") { nlpManager.reading.isOn }

    @After
    fun removeModel() {
        shell("settings put global animator_duration_scale 0")
        runBlocking { prefs.suggestion.decisionLog.set(false) }
        DecisionLog.clear(context)
        LanguageModelClient.attach(context, emptyList())
        file.delete()
    }

    protected fun offers() = nlpManager.activeCandidates.map { it.text.toString() }

    /** The part of the window in front that says [text]. Looked for by hand, because Compose does not answer when asked for a text. */
    protected fun shown(text: String, exactly: Boolean = false): AccessibilityNodeInfo? {
        fun find(node: AccessibilityNodeInfo): AccessibilityNodeInfo? =
            if (node.text?.let { if (exactly) it.toString() == text else it.contains(text) } == true) node else (0 until node.childCount).firstNotNullOfOrNull { i -> node.getChild(i)?.let(::find) }
        return instrumentation.uiAutomation.rootInActiveWindow?.let(::find)
    }

    protected companion object {
        const val STORIES = "/data/local/tmp/stories260K.gguf"
    }
}
