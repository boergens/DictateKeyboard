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

    /**
     * Must come first, once per process, with a [Processor]'s ordinal. Says which processor code was picked.
     * [libraryFolder] is where the app's libraries lie as files, and [powerMode] one of llama.cpp's names for
     * how eagerly the Hexagon runs; both matter to that processor only.
     */
    @JvmStatic external fun start(
        processor: Int, cacheFolder: ByteArray, libraryFolder: ByteArray, powerMode: ByteArray,
    ): ByteArray

    @JvmStatic external fun load(path: ByteArray, threads: Int, hint: ByteArray): Long

    /** Which parts of the last loaded model went where, in llama.cpp's words. */
    @JvmStatic external fun placement(): ByteArray

    @JvmStatic external fun free(model: Long)

    /** The text before the cursor. Cheap when it only grew since the last call. */
    @JvmStatic external fun setContext(model: Long, text: ByteArray)

    /**
     * The word with the highest [weight] * log-probability + its [evidence]: its index, its score, the score
     * of the word at index [keep] (-1 for none), and how many words had to be looked at in full; then the
     * score of every word, NaN for those that were out of the race before that.
     */
    @JvmStatic external fun choose(
        model: Long, words: Array<ByteArray>, evidence: FloatArray, weight: Float, keep: Int,
    ): FloatArray

    /** The most likely next words, best first, following [paths] beginnings for [steps] pieces each. */
    @JvmStatic external fun predict(model: Long, count: Int, paths: Int, steps: Int): Array<ByteArray>
}
