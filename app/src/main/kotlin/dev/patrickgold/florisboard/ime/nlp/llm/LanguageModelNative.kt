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

    /** The first piece of every word in [words], one per line, as it follows the text or, [atStart], nothing. */
    @JvmStatic external fun firstPieces(model: Long, words: ByteArray, atStart: Boolean): IntArray

    /**
     * How likely each of [pieces] is to come next: its negative logarithm in eighths as an unsigned byte. Costs
     * next to nothing, because it is known as soon as the text has been read.
     */
    @JvmStatic external fun expect(model: Long, pieces: IntArray): ByteArray

    /** Whether nothing stands in front of the next word, or a line break. */
    @JvmStatic external fun isAtStart(model: Long): Boolean

    /** The log-probability of each word to come next and to end there. */
    @JvmStatic external fun score(model: Long, words: Array<ByteArray>): FloatArray

    /** The text before the cursor, with [before] in front of it, which stays while the text changes. */
    @JvmStatic external fun setConversation(model: Long, before: ByteArray, text: ByteArray)

    /**
     * The texts that explain a stream of presses best behind [context], spelled by the model alone, with what was written
     * earlier [before] it. [letters] holds 26 numbers for every press, how likely it was meant for each letter, [spaces] the
     * same for the space bar, and [again] whether it hit the same key as the one before, [meant] whether it was typed again after it had come out wrong. To be asked again with every press:
     * the model goes on from the last time. [gone] is how many presses have gone over into the context since the stream
     * began. While more presses are to come ([isOver] false) it is what they may become. First how often the model was run,
     * then a line for each text: [Decoded.of] reads it.
     */
    @JvmStatic external fun read(
        model: Long, before: ByteArray, context: ByteArray, gone: Int, letters: FloatArray, spaces: FloatArray, again: BooleanArray,
        meant: BooleanArray, isOver: Boolean, count: Int, beam: Int,
    ): Array<ByteArray>

    /** Finds out what the next press will need, before it comes. */
    @JvmStatic external fun readAhead(model: Long): Boolean

    /** The most likely next words, best first, following [paths] beginnings for [steps] pieces each. */
    @JvmStatic external fun predict(model: Long, count: Int, paths: Int, steps: Int): Array<ByteArray>
}
