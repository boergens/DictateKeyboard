package dev.patrickgold.florisboard.ime.nlp.llm

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer

/**
 * Lists of numbers in files, one list for each way a word can stand in a text ([AFTER_SPACE], ...). That is how
 * the keyboard and [LanguageModelService] tell each other about a whole dictionary, which is too much for a message.
 */
internal object VocabularyFiles {
    const val AFTER_SPACE = 0

    /** With its first letter as a capital. */
    const val CAPITAL_AFTER_SPACE = 1
    const val CAPITAL_AT_START = 2
    const val VARIANTS = 3

    fun write(file: File, lists: Array<IntArray>) {
        // Under another name first: whoever finds the file finds all of it.
        val half = File(file.path + ".half")
        DataOutputStream(half.outputStream().buffered()).use { out ->
            out.writeInt(lists.size)
            for (list in lists) {
                out.writeInt(list.size)
                out.write(ByteBuffer.allocate(list.size * 4).also { it.asIntBuffer().put(list) }.array())
            }
        }
        check(half.renameTo(file)) { "cannot write $file" }
    }

    fun read(file: File): Array<IntArray> = DataInputStream(file.inputStream().buffered()).use { input ->
        Array(input.readInt()) {
            val bytes = ByteArray(input.readInt() * 4).also(input::readFully)
            IntArray(bytes.size / 4).also { ByteBuffer.wrap(bytes).asIntBuffer().get(it) }
        }
    }

    /** What [file] holds, or what [make] makes, which it holds from then on. */
    inline fun cached(file: File, make: () -> Array<IntArray>): Array<IntArray> =
        runCatching { read(file) }.getOrNull() ?: make().also { write(file, it) }
}
