package dev.patrickgold.florisboard.ime.nlp.llm

/**
 * JNI surface of `libfold_llm.so`: a language model in llama.cpp behind our own word scoring (tools/llm).
 *
 * A handle is a raw native pointer and not thread-safe: one caller at a time. Text crosses as UTF-8 bytes.
 * Every call can throw a [RuntimeException].
 */
internal object LanguageModelNative {
    /** Loads the library once; a phone it does not support is reported instead of retried. */
    val loaded: Result<Unit> by lazy { runCatching { System.loadLibrary("fold_llm") } }

    /** Must come first, once per process. Says which processor code was picked. */
    @JvmStatic external fun start(gpu: Boolean, cacheFolder: ByteArray): ByteArray

    @JvmStatic external fun load(path: ByteArray, gpu: Boolean, threads: Int, hint: ByteArray): Long

    @JvmStatic external fun free(model: Long)

    /** The text before the cursor. Cheap when it only grew since the last call. */
    @JvmStatic external fun setContext(model: Long, text: ByteArray)

    /** The log-probability of each word to come next, and to end there. */
    @JvmStatic external fun score(model: Long, words: Array<ByteArray>): FloatArray

    /** The most likely next words, best first, following [paths] beginnings for [steps] pieces each. */
    @JvmStatic external fun predict(model: Long, count: Int, paths: Int, steps: Int): Array<ByteArray>
}
