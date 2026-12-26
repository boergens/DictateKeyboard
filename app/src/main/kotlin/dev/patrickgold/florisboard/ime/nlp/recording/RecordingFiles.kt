package dev.patrickgold.florisboard.ime.nlp.recording

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.io.RandomAccessFile
import java.util.zip.CRC32
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject

/**
 * The files of a recording that goes on for weeks: lines of text, a file for each day, the days that are over
 * packed. What has been written stays, whatever happens: a file is only ever added to, and a day is only thrown
 * away once its packed copy has been read back and found to be the same.
 *
 * To be used by one thread at a time. [today] is the date in the order of the calendar, 2026-12-24.
 */
internal class RecordingFiles(private val folder: File, private val today: () -> String) {
    class Summary(val days: Int, val since: String?, val bytes: Long, val presses: Long)

    /** Adds [lines], none of which may have a line break in it, and returns when they are on the disk. */
    fun append(lines: List<String>) {
        if (lines.isEmpty()) return
        folder.mkdirs()
        val file = File(folder, today() + OPEN)
        val isNew = !file.exists()
        val text = ByteArrayOutputStream()
        // The process may have been ended in the middle of a line. That line is lost, the next one must not be.
        if (!isNew && !endsWithLineBreak(file)) text.write('\n'.code)
        for (line in lines) {
            text.write(line.toByteArray())
            text.write('\n'.code)
        }
        FileOutputStream(file, true).use { out ->
            text.writeTo(out)
            out.fd.sync()
        }
        if (isNew) pack()
    }

    private fun endsWithLineBreak(file: File): Boolean = RandomAccessFile(file, "r").use {
        if (it.length() == 0L) return true
        it.seek(it.length() - 1)
        it.read() == '\n'.code
    }

    /** Packs the days that are over. */
    fun pack() {
        val current = today() + OPEN
        for (file in folder.listFiles { _, name -> name.endsWith(OPEN) && name != current }.orEmpty().sorted()) {
            val packed = File(folder, file.name + PACKED)
            if (packed.exists() && checksum(packed.inputStream().buffered().let(::GZIPInputStream)) == checksum(file.inputStream())) {
                file.delete()
                continue
            }
            // A day may be packed already, if the clock was set back. Then it goes on behind that.
            val half = File(folder, file.name + ".half")
            GZIPOutputStream(FileOutputStream(half).buffered()).use { out ->
                if (packed.exists()) GZIPInputStream(packed.inputStream().buffered()).use { it.copyTo(out) }
                file.inputStream().use { it.copyTo(out) }
            }
            val whole = CRC32()
            if (packed.exists()) GZIPInputStream(packed.inputStream().buffered()).use { update(whole, it) }
            file.inputStream().use { update(whole, it) }
            check(GZIPInputStream(half.inputStream().buffered()).use(::checksum) == whole.value) { "${file.name} could not be packed" }
            check(half.renameTo(packed)) { "${packed.name} could not be written" }
            check(file.delete()) { "${file.name} could not be deleted" }
        }
    }

    private fun update(sum: CRC32, input: InputStream) {
        val buffer = ByteArray(1 shl 16)
        while (true) {
            val n = input.read(buffer)
            if (n < 0) return
            sum.update(buffer, 0, n)
        }
    }

    private fun checksum(input: InputStream): Long = input.use { CRC32().also { sum -> update(sum, it) }.value }

    private fun files(): List<File> =
        folder.listFiles { _, name -> name.endsWith(OPEN) || name.endsWith(OPEN + PACKED) }.orEmpty().sortedBy { it.name }

    private fun lines(file: File): Sequence<String> = sequence {
        val input = file.inputStream().buffered().let { if (file.name.endsWith(PACKED)) GZIPInputStream(it) else it }
        input.bufferedReader().useLines { yieldAll(it) }
    }

    /** Every line there is, the oldest first. */
    fun lines(): Sequence<String> = files().asSequence().flatMap(::lines)

    /** [isPress] says which lines count as one. Reads everything, which takes a moment after a month. */
    fun summary(isPress: (String) -> Boolean): Summary {
        val files = files()
        return Summary(
            days = files.map { it.name.substringBefore('.') }.distinct().size,
            since = files.firstOrNull()?.name?.substringBefore('.'),
            bytes = files.sumOf { it.length() },
            presses = files.sumOf { file -> lines(file).count(isPress).toLong() },
        )
    }

    /** Writes all of it, with [about] to explain it, as one zip file to [out]. The recording stays. */
    fun export(out: OutputStream, about: String) {
        ZipOutputStream(out.buffered()).use { zip ->
            zip.putNextEntry(ZipEntry("README.txt"))
            zip.write(about.toByteArray())
            zip.closeEntry()
            for (file in files()) {
                zip.putNextEntry(ZipEntry(file.name))
                file.inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
            }
        }
    }

    /**
     * What has happened from [since] on, a time of day in milliseconds. The lines have another clock, which stands
     * still while the phone sleeps, so it is told by the last `field` before them. In front comes what is needed to
     * make sense of the first ones, if that is older: the field they are in, without the text that was in it, where
     * the keys were, and the earlier messages the model still had in front of it.
     */
    fun recent(since: Long): List<String> {
        val out = ArrayList<String>()
        var clock: Long? = null
        var field: String? = null
        var keys: String? = null
        var earlier: String? = null
        // Two days, as it may be just after midnight.
        for (line in files().takeLast(2).asSequence().flatMap(::lines)) {
            val (at, what, wall) = BEGINNING.find(line)?.destructured ?: continue
            if (what == "field") clock = wall.toLongOrNull()?.minus(at.toLong())
            if (clock != null && at.toLong() + clock >= since) {
                if (out.isEmpty() && what != "field") {
                    field?.let { out += JsonObject(Json.parseToJsonElement(it).jsonObject - "before").toString() }
                    keys?.let { out += it }
                    earlier?.let { out += it }
                }
                out += line
            } else if (what == "field") {
                field = line
                keys = null
                earlier = null
            } else if (what == "keys") {
                keys = line
            } else if (what == "earlier") {
                earlier = line
            }
        }
        return out
    }

    /** A file of its own beside the days, not a part of what is exported. */
    fun keep(name: String, text: String) {
        folder.mkdirs()
        val half = File(folder, "$name.half").apply { writeText(text) }
        check(half.renameTo(File(folder, name))) { "$name could not be written" }
    }

    fun kept(name: String): String? = File(folder, name).takeIf { it.isFile }?.readText()

    fun delete() { folder.listFiles().orEmpty().forEach { it.delete() } }

    private companion object {
        const val OPEN = ".jsonl"
        const val PACKED = ".gz"

        /** As [TypingRecorder] writes them. */
        val BEGINNING = Regex("""^\{"t":(\d+),"e":"(\w+)"(?:,"wall":(\d+))?""")
    }
}
