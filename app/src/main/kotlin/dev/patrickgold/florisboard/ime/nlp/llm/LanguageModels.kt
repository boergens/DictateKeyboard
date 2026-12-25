package dev.patrickgold.florisboard.ime.nlp.llm

import android.content.Context
import dev.patrickgold.florisboard.dictate.provider.LocalModelFile
import dev.patrickgold.florisboard.dictate.provider.LocalModelManager
import dev.patrickgold.florisboard.dictate.provider.LocalModelSpec
import dev.patrickgold.florisboard.dictate.provider.LocalTranscriptionProvider
import java.io.File

/**
 * The language models that may judge corrections and predict words, chosen by tools/llm-eval. They are
 * downloaded and stored the way the transcription models are, but are kept out of their catalog, which is
 * what the dictation settings offer.
 */
object LanguageModels {
    /** What the model is told the text is. Naming the languages helps with the next word above all. */
    fun hint(languages: List<String>): String = when (languages.size) {
        0 -> "Chat between friends:\n"
        1 -> "Chat between friends, in ${languages.single()}:\n"
        else -> "Chat between friends who mix ${languages.dropLast(1).joinToString(", ")} and ${languages.last()}:\n"
    }

    /** The same for a model that reads by itself: it finds out about the languages, and is told what the user wrote about themselves in [note]. */
    fun hint(note: String): String =
        (if (note.isBlank()) "" else "About the writer: ${note.trim().replace('\n', ' ').take(MOST_ABOUT_WRITER)}\n") + hint(emptyList())

    const val MOST_ABOUT_WRITER = 500

    /** The one everything was measured with. */
    val HINT = hint(listOf("English", "German", "Spanish"))

    private const val FILE_NAME = "model.gguf"

    val QWEN = model(
        id = "llm-qwen3.5-0.8b-q4_0",
        name = "Qwen3.5 0.8B",
        url = "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_0.gguf",
        bytes = 507_154_688L,
        sha256 = "444406ddd926550c724ec18d5120a9d40ded44908a063b0e66e9a7e5464c652c",
    )

    val GEMMA = model(
        id = "llm-gemma-4-e2b-qat-q4_0",
        name = "Gemma 4 E2B",
        url = "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/resolve/675cff42a74c774d6cb76f76d8eacb49b48c9b93/gemma-4-E2B_q4_0-it.gguf",
        bytes = 3_349_516_256L,
        sha256 = "fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634",
    )

    val all: List<LocalModelSpec> = listOf(QWEN, GEMMA)

    /** Whether this build brings the Hexagon's libraries along (-PprojectHexagon), as files, which it needs. */
    fun hasHexagon(context: Context): Boolean = File(context.applicationInfo.nativeLibraryDir, "libggml-hexagon.so").isFile

    /**
     * What to try, in this order, for [choice]. Gemma guesses the next word much better but wants the Hexagon
     * to be quick enough, so without one it only comes into question when there is nothing else.
     */
    fun setups(context: Context, choice: LanguageModelChoice, languages: List<String>): List<LanguageModelClient.Setup> = setups(context, choice, hint(languages))

    fun setups(context: Context, choice: LanguageModelChoice, hint: String): List<LanguageModelClient.Setup> {
        val hexagon = hasHexagon(context)
        fun setup(spec: LocalModelSpec, processor: Processor) =
            LanguageModelClient.Setup(spec.displayName, file(context, spec).path, processor, hint)
                .takeIf { isInstalled(context, spec) && (processor != Processor.NPU || hexagon) }
        return when (choice) {
            LanguageModelChoice.AUTOMATIC ->
                listOf(GEMMA to Processor.NPU, QWEN to Processor.NPU, QWEN to Processor.CPU, GEMMA to Processor.CPU)
            LanguageModelChoice.QWEN -> listOf(QWEN to Processor.NPU, QWEN to Processor.CPU)
            LanguageModelChoice.GEMMA -> listOf(GEMMA to Processor.NPU, GEMMA to Processor.CPU)
        }.mapNotNull { (spec, processor) -> setup(spec, processor) }
    }

    fun file(context: Context, spec: LocalModelSpec): File =
        File(LocalTranscriptionProvider.modelDir(context, spec.id), FILE_NAME)

    fun isInstalled(context: Context, spec: LocalModelSpec): Boolean = file(context, spec).isFile

    fun delete(context: Context, spec: LocalModelSpec): Boolean = LocalModelManager.delete(context, spec.id)

    private fun model(id: String, name: String, url: String, bytes: Long, sha256: String) = LocalModelSpec(
        id = id,
        displayName = name,
        files = listOf(LocalModelFile(url, FILE_NAME, bytes, sha256)),
    )
}

/** Which model helps with typing. */
enum class LanguageModelChoice { AUTOMATIC, QWEN, GEMMA }
