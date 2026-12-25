package dev.patrickgold.florisboard.ime.nlp.llm

import dev.patrickgold.florisboard.ime.nlp.latin.EvalKeyboard
import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace
import dev.patrickgold.florisboard.ime.nlp.llm.LoggedWord.Outcome
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class DecisionLogTest {
    /** Presses the middle of every key of [word], except that [towards] moves some of them to another key by a part of the way. */
    private fun press(word: String, vararg towards: Triple<Int, Char, Float>): FloatArray {
        val points = FloatArray(word.length * 2)
        word.forEachIndexed { i, char ->
            val (x, y) = EvalKeyboard.centres.getValue(char)
            val (_, other, part) = towards.firstOrNull { it.first == i } ?: Triple(i, char, 0f)
            val (toX, toY) = EvalKeyboard.centres.getValue(other)
            points[i * 2] = x + (toX - x) * part
            points[i * 2 + 1] = y + (toY - y) * part
        }
        return points
    }

    private val timr = LoggedWord(
        time = 0, typed = "timr", result = "time", outcome = Outcome.CHANGED,
        taps = LoggedTap.of("timr", press("timr", Triple(3, 'e', 0.45f)), EvalKeyboard.layout),
        before = "once upon a",
        choices = listOf(
            LoggedChoice("timr", -6f, -14.2f), LoggedChoice("time", -0.9f, -1.4f), LoggedChoice("tim", -5f, -9.5f), LoggedChoice("tier", -7f),
        ),
        lead = 12.8f, neededLead = 6f, waitedMillis = 12, engine = "timer", model = "Gemma on the Hexagon", expected = listOf("time", "day"),
    )

    @Test
    fun `a press between two keys names the other one, a clean one does not`() {
        val (t, i, m, r) = timr.taps
        for (tap in listOf(t, i, m)) assertFalse(tap.isClose, "$tap")
        assertTrue(r.isClose)
        assertEquals("r", r.key)
        assertEquals("e", r.neighbour)
        assertEquals(0.45f, r.distance!!, 0.001f)
        assertEquals(0.55f, r.neighbourDistance!!, 0.001f)
    }

    @Test
    fun `a letter without a position is only named`() {
        val points = press("schon").also { it[4] = Float.NaN; it[5] = Float.NaN }
        val taps = LoggedTap.of("schon", points, EvalKeyboard.layout)
        assertNull(taps[2].distance)
        assertFalse(taps[2].isClose)
        assertEquals(listOf("s", "c", "h", "o", "n"), taps.map { it.key })
        assertEquals(listOf("a", "b"), LoggedTap.of("ab", null, EvalKeyboard.layout).map { it.key })
        assertEquals(listOf(null, null), LoggedTap.of("ab", press("ab"), null).map { it.distance })
    }

    /** A split keyboard has some keys twice, and next to the last letters there are marks. */
    @Test
    fun `neither the same letter again nor a mark counts as a neighbour`() {
        val layout = KeyProximityInfo.Layout(
            intArrayOf('g'.code, 'g'.code, ','.code, 'h'.code), floatArrayOf(0f, 0.6f, 0.8f, 1f), floatArrayOf(0f, 0f, 0f, 0f),
        )
        assertEquals("h", LoggedTap.of("g", floatArrayOf(0.4f, 0f), layout).single().neighbour)
    }

    @Test
    fun `the story of a correction tells what was pressed and what tipped the scales`() {
        assertEquals("timr → time", timr.headline())
        assertEquals(
            """
            The model changed it.
            Pressed: t · i · m · r (close to e)
              r missed by 0.45 of a key, e was 0.55 away
            Before it: “once upon a”
            Expected here: time, day (right, number 1)
            Scores, higher is better (fingers + sentence):
              time: −1.4 = −0.9 + −0.5
              tim: −9.5 = −5.0 + −4.5
              timr: −14.2 = −6.0 + −8.2  ← as typed, but in no dictionary
              no chance from their first letters on: tier
            “time” was ahead by 12.8; it takes 6.0 to change a word unasked.
            The engine alone would have written “timer”.
            Gemma on the Hexagon, space waited 12 ms
            """.trimIndent(),
            timr.explain(),
        )
    }

    @Test
    fun `nothing is claimed about an engine that was not done`() {
        assertFalse("engine" in timr.copy(engine = null).explain())
        assertContains(timr.copy(engine = "time").explain(), "The engine alone would have done the same.")
    }

    @Test
    fun `in doubt is what was asked about, changed or picked`() {
        assertTrue(timr.isInDoubt)
        assertTrue(timr.copy(outcome = Outcome.KEPT, result = "timr").isInDoubt)
        assertTrue(timr.copy(outcome = Outcome.TOO_LATE, result = "timr").isInDoubt)
        assertTrue(timr.copy(outcome = Outcome.ENGINE).isInDoubt)
        assertTrue(timr.copy(outcome = Outcome.PICKED).isInDoubt)
        assertFalse(timr.copy(outcome = Outcome.ENGINE, result = "timr").isInDoubt)
        assertFalse(timr.copy(outcome = Outcome.NO_DOUBT, result = "timr").isInDoubt)
    }

    @Test
    fun `a word that was read tells what it might have been, and is in doubt only if that was close`() {
        val read = timr.copy(
            outcome = Outcome.READ, lead = null, neededLead = null, engine = null, waitedMillis = null,
            choices = listOf(LoggedChoice("time", -1.4f, -2.1f), LoggedChoice("timr", 0f, -14f, isUnknown = true), LoggedChoice("tim", -9f, -13f)),
        )
        assertEquals(
            """
            Read out of all presses together.
            Pressed: t · i · m · r (close to e)
              r missed by 0.45 of a key, e was 0.55 away
            Before it: “once upon a”
            Expected here: time, day (right, number 1)
            Scores, higher is better (fingers + sentence):
              time: −2.1 = −1.4 + −0.7
              tim: −13.0 = −9.0 + −4.0
              timr: −14.0 = 0.0 + −14.0  ← as typed, but in no dictionary
            Gemma on the Hexagon
            """.trimIndent(),
            read.explain(),
        )
        assertTrue(read.isInDoubt)
        val clear = read.copy(typed = "time")
        assertFalse(clear.isInDoubt)
        assertTrue(clear.copy(choices = listOf(LoggedChoice("time", 0f, -2f), LoggedChoice("tine", 0f, -4f))).isInDoubt)
        assertContains(clear.explain(), "Read as typed.")

        val fast = read.copy(
            taps = read.taps.mapIndexed { i, tap -> tap.copy(at = i * 110) }, usualGap = 180,
            choices = listOf(LoggedChoice("time", -1.4f, -2.4f, speed = -0.3f), LoggedChoice("timr", 0f, -15.8f, isUnknown = true, speed = -1.8f)),
        )
        assertContains(fast.explain(), "Speed: 110 ms from press to press, usually 180, so more likely a common word")
        assertContains(fast.explain(), "(fingers + sentence + speed)")
        assertContains(fast.explain(), "  timr: −15.8 = 0.0 + −14.0 + −1.8  ← as typed, but in no dictionary")
        assertContains(fast.copy(usualGap = 80).explain(), "so more likely a rare word or as typed")
        assertFalse("Speed" in fast.copy(usualGap = null).explain())
    }

    @Test
    fun `a space that was taken for a letter shows how close it was to one`() {
        val centres = EvalKeyboard.centres
        val bar = centres.getValue('n').second + EvalKeyboard.ROW_HEIGHT
        val letters = centres.entries.toList()
        val layout = KeyProximityInfo.Layout(
            IntArray(27) { if (it < 26) letters[it].key.code else ' '.code },
            FloatArray(27) { if (it < 26) letters[it].value.first else 5f }, FloatArray(27) { if (it < 26) letters[it].value.second else bar },
            letters.map { (char, at) -> KeyProximityInfo.KeyBox(char.code, at.first - 0.45f, at.second - 0.5f, 0.9f, 1f) } +
                KeyProximityInfo.KeyBox(' '.code, 2.5f, bar - 0.5f, 5f, 1f),
        )
        val points = "sig al".flatMap { if (it == ' ') listOf(centres.getValue('n').first, bar - 0.5f) else centres.getValue(it).toList() }.toFloatArray()
        val word = LoggedWord(
            0, "sig al", "signal", Outcome.READ, LoggedTap.of("sig al", points, layout), keyboard = LoggedKeyboard.of(layout),
            choices = listOf(LoggedChoice("signal", -3f, -12f), LoggedChoice("sig al", 0f, -21f)),
        )
        assertEquals("sig al → signal", word.headline())
        assertContains(word.explain(), "Made one word of two: the space was more likely a slip.")
        assertContains(word.explain(), "Pressed: s · i · g · space (close to n) · a · l\n  space missed by 0.50 of a key, n was 0.65 away")
        assertEquals(mapOf(3 to 'n'), word.meantKeys().mapValues { it.value.code.toChar() })
        assertEquals(' '.code, word.keyboard!!.find(word.taps[3])!!.code)
        assertTrue(word.isInDoubt)
    }

    @Test
    fun `taking a correction back marks the last one of its kind, once`() {
        val other = timr.copy(typed = "teh", result = "the")
        val once = DecisionLog.undone(listOf(other, timr, timr), "timr", "time")
        assertEquals(listOf(false, true, false), once.map { it.undone })
        assertEquals("timr → time → timr (you took it back)", once[1].headline())
        assertEquals(listOf(false, true, true), DecisionLog.undone(once, "timr", "time").map { it.undone })
        val unrelated = listOf(other)
        assertTrue(DecisionLog.undone(unrelated, "timr", "time") === unrelated)
    }

    private val keyboard = LoggedKeyboard(
        EvalKeyboard.centres.map { (char, at) -> LoggedKeyboard.Key(char.code, at.first - 0.45f, at.second - 0.5f, 0.9f, 1f) },
    )
    private val drawn = timr.copy(keyboard = keyboard)

    @Test
    fun `an entry comes back from the file as it was, its keyboard included`() {
        val words = listOf(drawn, timr.copy(time = 1), drawn.copy(time = 2))
        val text = DecisionLog.encode(words)
        assertEquals(words, DecisionLog.decode(text))
        assertEquals(1, Regex("\"keyboards\"").findAll(text).count())
        assertEquals(keyboard.keys.size, Regex("\"width\"").findAll(text).count(), "The keyboard is in the file more than once")
    }

    @Test
    fun `what is shared can be read by people, and be typed again by whoever gets it`() {
        val words = listOf(drawn, timr.copy(time = 1))
        val report = DecisionLog.report(words)
        for (word in words) assertTrue(word.headline() + "\n" + word.explain() in report, report)
        val again = DecisionLog.decode(report.substringAfter(DecisionLog.DATA))
        assertEquals(words, again)
        assertEquals(drawn.taps.map { listOf(it.x, it.y, it.at?.toFloat()) }, again[0].taps.map { listOf(it.x, it.y, it.at?.toFloat()) })
        assertTrue(again[0].taps.all { it.x != null } && again[0].keyboard != null)
    }

    @Test
    fun `a file from before there were pictures is still read`() {
        val old = """[{"time":5,"typed":"timr","result":"time","outcome":"CHANGED","taps":[{"key":"t","distance":0.1,"neighbour":"r","neighbourDistance":0.9}]}]"""
        val word = DecisionLog.decode(old).single()
        assertEquals("timr → time", word.headline())
        assertNull(word.keyboard)
        assertNull(word.taps.single().x)
        assertEquals(emptyMap(), word.meantKeys())
    }

    @Test
    fun `every entry has a time of its own`() {
        val words = listOf(5L, 5L, 3L).fold(emptyList<LoggedWord>()) { words, time -> DecisionLog.added(words, drawn.copy(time = time)) }
        assertEquals(listOf(7L, 6L, 5L), words.map { it.time })
    }

    @Test
    fun `a press keeps its place, its size and its moment`() {
        val contacts = listOf(TouchTrace.Contact(0.8f, 0.6f, 0.3f, 1000), null, TouchTrace.Contact(0f, 0f, 0f, 1210))
        val (t, i, m) = LoggedTap.of("tim", press("tim"), EvalKeyboard.layout, contacts)
        assertEquals(EvalKeyboard.centres.getValue('t'), t.x to t.y)
        assertEquals(listOf(0.8f, 0.6f, 0.3f, 0), listOf(t.major, t.minor, t.angle, t.at))
        assertEquals(listOf(null, null), listOf(i.major, i.at))
        // A phone that does not say how large the contact was reports zero.
        assertEquals(listOf(null, null, 210), listOf(m.major, m.minor, m.at))
    }

    @Test
    fun `the key that was meant is the one the result has in that place`() {
        assertEquals(mapOf(3 to 'e'), drawn.meantKeys().mapValues { it.value.code.toChar() })
        assertEquals(emptyMap(), drawn.copy(result = "timer").meantKeys(), "The letters do not line up")
        assertEquals(emptyMap(), timr.meantKeys(), "There is no keyboard")
        // Swapped letters are no slip of the finger, and an accent is no other key.
        val swapped = LoggedWord(0, "tiem", "time", Outcome.CHANGED, LoggedTap.of("tiem", press("tiem"), EvalKeyboard.layout), keyboard = keyboard)
        assertEquals(emptyMap(), swapped.meantKeys())
        val accent = LoggedWord(0, "schon", "schön", Outcome.CHANGED, LoggedTap.of("schon", press("schon"), EvalKeyboard.layout), keyboard = keyboard)
        assertEquals(emptyMap(), accent.meantKeys())
        val capital = LoggedWord(0, "Rnd", "End", Outcome.CHANGED, LoggedTap.of("Rnd", press("rnd"), EvalKeyboard.layout), keyboard = keyboard)
        assertEquals(mapOf(0 to 'e'), capital.meantKeys().mapValues { it.value.code.toChar() })
    }

    @Test
    fun `the replay keeps the rhythm, but slows it down and shortens the pauses`() {
        val times = ReplayTimes(listOf(0, 100, 120, 5000, null).map { LoggedTap("a", at = it) })
        assertEquals(listOf(300, 250, 900, 450), times.presses.zipWithNext { a, b -> b - a })
        assertEquals(0, times.lettersAt(0f))
        assertEquals(2, times.lettersAt(times.presses[1].toFloat()))
        assertEquals(5, times.lettersAt(times.outcome.toFloat()))
        assertTrue(times.end > times.outcome)
    }
}
