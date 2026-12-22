package dev.patrickgold.florisboard

import android.os.ParcelFileDescriptor
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import dev.patrickgold.florisboard.ime.nlp.llm.Benchmark
import dev.patrickgold.florisboard.ime.nlp.llm.BenchmarkConfig
import dev.patrickgold.florisboard.ime.nlp.llm.Processor
import java.io.File
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The language model benchmark from end to end: the native libraries, the process of its own and the way
 * back, with a model of one megabyte that only knows children's stories.
 *
 * Expects ggml-org/models' tinyllamas/stories260K.gguf at [MODEL], where the CI puts it.
 */
@RunWith(AndroidJUnit4::class)
class LanguageModelBenchmarkTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext

    @Test
    fun timesAModelInItsOwnProcess() = runBlocking {
        val model = File(context.filesDir, "llm-test.gguf")
        ParcelFileDescriptor.AutoCloseInputStream(instrumentation.uiAutomation.executeShellCommand("cat $MODEL"))
            .use { input -> model.outputStream().use { input.copyTo(it) } }
        assumeTrue("$MODEL is not there", model.length() > 1_000_000)

        var progress = 0f
        val result = Benchmark.run(context, BenchmarkConfig("Tiny", model.path, Processor.CPU, threads = 1)) { progress = it }
        assertNull(result.error)
        // How many depends on the emulator, which has two processors for everything: it stops after 40 seconds.
        assertTrue("Only ${result.words} words were typed", result.words >= 10)
        assertNotNull(result.fix)
        assertTrue(result.perWord > 0)
        assertTrue("No progress was reported", progress > 0f)
        assertTrue(result.engine, result.engine.contains("libggml-cpu"))
    }

    @Test
    fun aModelThatCannotBeLoadedIsAnErrorAndNotACrash() = runBlocking {
        val broken = File(context.filesDir, "llm-broken.gguf").apply { writeText("not a model") }
        val result = Benchmark.run(context, BenchmarkConfig("Broken", broken.path, Processor.CPU, threads = 2))
        assertTrue(result.error, result.error.orEmpty().startsWith("the model file cannot be loaded"))
    }

    private companion object {
        const val MODEL = "/data/local/tmp/stories260K.gguf"
    }
}
