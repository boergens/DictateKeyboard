package dev.patrickgold.florisboard.ime.nlp.recording

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.util.Random
import java.util.zip.GZIPInputStream
import java.util.zip.ZipInputStream
import kotlin.math.roundToLong
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** A month of typing is not to be had twice, so nothing of it may get lost. */
class RecordingFilesTest {
    private val folder: File = Files.createTempDirectory("recording").toFile()
    private var day = "2026-12-24"
    private val files = RecordingFiles(File(folder, "typing")) { day }
    private fun named(name: String) = File(File(folder, "typing"), name)

    @AfterTest
    fun cleanUp() { folder.deleteRecursively() }

    /** What somebody gets who unpacks the exported file. */
    private fun exported(): List<String> {
        val out = ByteArrayOutputStream().also { files.export(it, "about") }
        val lines = ArrayList<String>()
        ZipInputStream(ByteArrayInputStream(out.toByteArray())).use { zip ->
            for (entry in generateSequence { zip.nextEntry }) {
                val bytes = zip.readBytes()
                if (entry.name == "README.txt") continue
                val text = if (entry.name.endsWith(".gz")) GZIPInputStream(ByteArrayInputStream(bytes)).readBytes() else bytes
                lines += text.decodeToString().removeSuffix("\n").split('\n')
            }
        }
        return lines
    }

    @Test
    fun `a month comes out as it went in`() {
        val random = Random(1)
        val all = ArrayList<String>()
        for (d in 1..31) {
            day = "2027-01-%02d".format(d)
            repeat(40) {
                val batch = List(1 + random.nextInt(200)) { "{\"t\":${all.size + it},\"x\":\"schön ${random.nextLong()} 🙂\"}" }
                files.append(batch)
                all += batch
            }
        }
        assertEquals(all, files.lines().toList())
        assertEquals(all, exported())
        val packed = File(folder, "typing").list()!!.sorted()
        assertEquals(31, packed.size)
        assertEquals(1, packed.count { it.endsWith(".jsonl") }, "Only the last day is still open: $packed")
        val summary = files.summary { "\"t\"" in it }
        assertEquals(listOf(31, "2027-01-01", all.size.toLong()), listOf(summary.days, summary.since, summary.presses))
        // The recording is still there, and goes on.
        files.append(listOf("more"))
        assertEquals(all + "more", exported())
    }

    @Test
    fun `half a line is all that is lost when the process ends`() {
        files.append(listOf("one", "two"))
        named("2026-12-24.jsonl").appendText("thr")
        files.append(listOf("four", "five"))
        assertEquals(listOf("one", "two", "thr", "four", "five"), files.lines().toList())
    }

    @Test
    fun `packing can be interrupted anywhere`() {
        files.append(listOf("one", "two"))
        // Before the packed file had its name.
        named("2026-12-24.jsonl.half").writeText("rubbish")
        day = "2026-12-25"
        files.append(listOf("three"))
        assertEquals(listOf("one", "two", "three"), files.lines().toList())
        // After it had, but before the other one was deleted.
        val packed = named("2026-12-24.jsonl.gz")
        named("2026-12-24.jsonl").writeBytes(GZIPInputStream(packed.inputStream()).readBytes())
        files.pack()
        assertEquals(listOf("one", "two", "three"), files.lines().toList())
        assertEquals(setOf("2026-12-24.jsonl.gz", "2026-12-25.jsonl"), File(folder, "typing").list()!!.toSet())
    }

    @Test
    fun `a clock that is set back loses nothing`() {
        files.append(listOf("one"))
        day = "2026-12-25"; files.append(listOf("two"))
        day = "2026-12-24"; files.append(listOf("three"))
        day = "2026-12-26"; files.append(listOf("four"))
        assertEquals(listOf("one", "three", "two", "four"), files.lines().toList())
    }

    @Test
    fun `what cannot be written is reported and not taken for written`() {
        File(folder, "typing").writeText("a file where the folder should be")
        assertFailsWith<Exception> { files.append(listOf("one")) }
        File(folder, "typing").delete()
        files.append(listOf("one"))
        assertEquals(listOf("one"), files.lines().toList())
    }

    private fun field(t: Long, wall: Long, before: String = "") = """{"t":$t,"e":"field","wall":$wall,"in":"a.b","before":"$before"}"""
    private fun keys(t: Long) = """{"t":$t,"e":"keys","keys":[[97,0,0,1,1,0,0,1,1]]}"""
    private fun earlier(t: Long, text: String) = """{"t":$t,"e":"earlier","text":"$text"}"""
    private fun down(t: Long) = """{"t":$t,"e":"down","id":0,"x":1,"y":2}"""

    /** The phone sleeps between the two fields: by the lines' own clock all of this took a second. */
    @Test
    fun `the last minutes are told by the time of day, though the lines have another clock`() {
        val old = listOf(field(100, 1_000_000), keys(150), down(200))
        val new = listOf(field(1_000, 9_000_000), keys(1_050), down(1_100))
        files.append(old + new)
        assertEquals(new, files.recent(since = 8_000_000))
        assertEquals(old + new, files.recent(since = 1_000_000))
        assertEquals(emptyList(), files.recent(since = 9_500_000))
    }

    @Test
    fun `what begins in the middle of a field gets the field and the keys, but not the older text`() {
        files.append(listOf(field(10, 500_010), keys(20), field(1_000, 501_000, "a \\\"secret\\\" {x}"), keys(1_010), down(1_020), keys(2_000), down(2_010), down(5_000), down(5_010)))
        assertEquals(
            listOf("""{"t":1000,"e":"field","wall":501000,"in":"a.b"}""", keys(2_000), down(5_000), down(5_010)),
            files.recent(since = 505_000),
        )
    }

    @Test
    fun `what the model had in front of it comes along, as it was last in the same field`() {
        files.append(listOf(field(10, 500_010), earlier(20, "elsewhere"), field(1_000, 501_000), keys(1_010), earlier(1_020, "old"), down(1_030), earlier(1_040, "new"), down(1_050), down(5_000)))
        assertEquals(
            listOf("""{"t":1000,"e":"field","wall":501000,"in":"a.b"}""", keys(1_010), earlier(1_040, "new"), down(5_000)),
            files.recent(since = 505_000),
        )
        files.append(listOf(field(6_000, 506_000), down(7_000), down(9_000)))
        assertEquals(listOf("""{"t":6000,"e":"field","wall":506000,"in":"a.b"}""", down(9_000)), files.recent(since = 508_000))
    }

    @Test
    fun `the last minutes may begin on the day before, and the phone may have been started anew`() {
        files.append(listOf(field(900_000, 1_000_000), keys(900_010), down(900_020)))
        day = "2026-12-25"
        val after = listOf(down(900_030), field(50, 1_100_000), keys(60), "{\"t\":70,\"e\":\"do", down(80))
        files.append(after)
        assertEquals(listOf(field(900_000, 1_000_000), keys(900_010), down(900_020)) + after - "{\"t\":70,\"e\":\"do", files.recent(since = 1_000_000))
        // Nobody knows when something was that no field came before.
        files.delete()
        files.append(listOf(down(5)))
        assertEquals(emptyList(), files.recent(since = 0))
    }

    @Test
    fun `what is kept beside the days is no part of them, and is deleted with them`() {
        files.append(listOf(field(10, 500_010)))
        assertEquals(null, files.kept("talks.json"))
        files.keep("talks.json", "one")
        files.keep("talks.json", "two")
        assertEquals("two", files.kept("talks.json"))
        assertEquals(listOf(field(10, 500_010)), files.lines().toList())
        files.delete()
        assertEquals(null, files.kept("talks.json"))
    }

    @Test
    fun `deleted is deleted`() {
        files.append(listOf("one")); day = "2026-12-25"; files.append(listOf("two"))
        files.delete()
        assertEquals(0, File(folder, "typing").list()!!.size)
        assertEquals(null, files.summary { true }.since)
    }

    @Test
    fun `numbers are written as they are, to a thousandth`() {
        fun written(value: Float) = with(TypingRecorder) { StringBuilder().thousandths((value * 1000.0).roundToLong()).toString() }
        for ((value, text) in listOf(0f to "0", 1f to "1", 703.5996f to "703.6", -0.4f to "-0.4", 0.05f to "0.05", 12.034f to "12.034", -0.007f to "-0.007", 100.5f to "100.5")) {
            assertEquals(text, written(value))
        }
        val random = Random(2)
        repeat(20_000) {
            val value = (random.nextFloat() - 0.5f) * 4000
            assertTrue(kotlin.math.abs(written(value).toFloat() - value) <= 0.00075f, "$value was written as ${written(value)}")
        }
    }
}
