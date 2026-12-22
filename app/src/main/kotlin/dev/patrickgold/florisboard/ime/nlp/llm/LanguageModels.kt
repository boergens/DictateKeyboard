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
    const val HINT = "Chat between friends who mix English, German and Spanish:\n"

    private const val FILE_NAME = "model.gguf"

    val all: List<LocalModelSpec> = listOf(
        model(
            id = "llm-qwen3.5-0.8b-q4_0",
            name = "Qwen3.5 0.8B",
            url = "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_0.gguf",
            bytes = 507_154_688L,
            sha256 = "444406ddd926550c724ec18d5120a9d40ded44908a063b0e66e9a7e5464c652c",
        ),
        model(
            id = "llm-gemma-4-e2b-qat-q4_0",
            name = "Gemma 4 E2B",
            url = "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/resolve/675cff42a74c774d6cb76f76d8eacb49b48c9b93/gemma-4-E2B_q4_0-it.gguf",
            bytes = 3_349_516_256L,
            sha256 = "fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634",
        ),
    )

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
