package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.EvalKeyboard
import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.llm.Decoded
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runTest

/** Typing with a model that takes its time, and that knows what is meant: "mixroscopes" are microscopes, and "youncan" is "you can". */
@OptIn(ExperimentalCoroutinesApi::class)
class StreamReaderTest {
    private class Page(override var text: String = "") : StreamReader.Editor {
        override fun append(text: String) { this.text += text }
        override fun replace(old: String, new: String) = text.endsWith(old).also { if (it) text = text.removeSuffix(old) + new }
    }

    private class Oracle(val millis: Long, val means: (keys: String, isOver: Boolean) -> String) : StreamReader.Model {
        val asked = ArrayList<String>()
        override fun before(context: String) = "earlier\n"
        override suspend fun read(before: String, context: String, gone: Int, presses: StreamReader.Evidence, isOver: Boolean): Decoded.Answer {
            val keys = String(CharArray(presses.count) { i -> if (presses.spaces[i] == 0f) ' ' else 'a' + (0 until 26).maxBy { presses.letters[i * 26 + it] } })
            asked += "$context|$gone|$keys" + if (isOver) "." else ""
            delay(millis)
            val text = means(keys, isOver)
            // Every press stands for the character in the same place, if there is one.
            return Decoded.Answer(listOf(Decoded(text, text.take(keys.length), -1f, 0f, -1f, listOf(text), List(keys.length) { if (it < text.length) it else -1 })), 1, millis)
        }
        override suspend fun predict(context: String, count: Int) = listOf("next").also { delay(millis) }
    }

    private class Desk(scope: TestScope, val oracle: Oracle, text: String) {
        val page = Page(text)
        val settled = ArrayList<LiveReader.Ending>()
        val reader = StreamReader(page, oracle, scope.backgroundScope).apply { onSettled = { settled += it } }
        fun press(char: Char): Boolean {
            if (char == ' ') return reader.space(Press(' ')) || true.also { page.text += " " }
            val (x, y) = EvalKeyboard.centres.getValue(char.lowercaseChar())
            return reader.press(char, x, y, EvalKeyboard.layout, page.text.trimEnd().takeIf { page.text.isEmpty() || page.text.last() == ' ' })
        }
        fun type(text: String) = text.forEach { assertTrue(press(it), "$it") }
    }

    private fun meant(keys: String, isOver: Boolean) = keys.replace("youncan", "you can").replace("mixr", "micr")
        .let { if (isOver) it.replace(Regex("\\bthw$"), "the") else it }

    private fun desk(millis: Long = 60, text: String = "", test: suspend TestScope.(Desk) -> Unit) = runTest { test(Desk(this, Oracle(millis, ::meant), text)) }

    private fun TestScope.wait(millis: Long) = advanceTimeBy(millis + 1)

    @Test
    fun `a letter stands as it was hit until the model has spoken, which may change those before it`() = desk { desk ->
        desk.type("mix"); wait(200)
        assertEquals("mix", desk.page.text)
        desk.type("r")
        assertEquals("mixr", desk.page.text)
        wait(100)
        assertEquals("micr", desk.page.text)
    }

    @Test
    fun `a space that came out as a letter becomes one again`() = desk { desk ->
        desk.type("yes youncan"); wait(200)
        assertEquals("yes you can", desk.page.text)
        desk.type(" go"); wait(200)
        assertEquals("yes you can go", desk.page.text)
    }

    @Test
    fun `whoever types faster than the model thinks loses nothing`() = desk(millis = 400) { desk ->
        desk.type("the mixroscopes are"); wait(2000)
        assertEquals("the microscopes are", desk.page.text)
        assertEquals(listOf("|0|t", "|0|the mixroscopes are"), desk.oracle.asked)
    }

    @Test
    fun `what lies more than twenty touches back is fixed, and becomes the context`() = desk { desk ->
        desk.type("we can use the mixr"); wait(200)
        assertTrue(desk.settled.isEmpty(), "19 touches are all open")
        desk.type("oscopes now"); wait(200)
        assertEquals("we can use the microscopes now", desk.page.text)
        // The last twenty begin in the middle of "use": as long as one of them is in it, the word is open.
        assertEquals("we can", desk.settled.single().text)
        desk.type("a"); wait(200)
        assertEquals("we can|7|use the mixroscopes nowa", desk.oracle.asked.last())
        desk.type("days"); wait(200)
        assertEquals("we can use the microscopes nowadays", desk.page.text)
        assertEquals(listOf("we can", "use", "the"), desk.settled.map { it.text })
    }

    @Test
    fun `there is a text before it that stays as it is`() = desk(text = "Hello there ") { desk ->
        desk.type("youncan"); wait(200)
        assertEquals("Hello there you can", desk.page.text)
        assertTrue(desk.oracle.asked.all { it.startsWith("Hello there|0|") })
    }

    @Test
    fun `backspace takes a press back, and what follows is meant`() = desk { desk ->
        desk.type("go mixr"); wait(200)
        assertEquals("go micr", desk.page.text)
        assertEquals(1, desk.reader.takeBack()); wait(200)
        assertEquals("go mic", desk.page.text, "What is left stands as it stood")
        desk.type("r")
        wait(200)
        assertEquals("go micr", desk.page.text)
        val (x, y) = EvalKeyboard.centres.getValue('r')
        val sure = StreamReader.evidence(listOf(Press('r', x, y, isSure = true)), EvalKeyboard.layout, Costs())
        assertEquals(-15f, sure.letters['t' - 'a'], "Nothing near by is what it was meant for")
        val again = StreamReader.evidence(listOf(Press('r', x, y), Press('r', x, y, isSure = true), Press('R', x, y, isSure = true)), EvalKeyboard.layout, Costs())
        assertEquals(listOf(false, true, false), again.meant.toList(), "A small letter typed again is no capital")
        repeat(4) { assertEquals(1, desk.reader.takeBack()) }
        assertEquals("go ", desk.page.text)
        repeat(3) { desk.reader.takeBack() }
        assertEquals("", desk.page.text)
        assertEquals(0, desk.reader.takeBack(), "Nothing is left that was read")
    }

    /** Reads "exe" and any number of spaces as "exe", and "twinsca" as two words unless it is told better. */
    private class Opinionated : StreamReader.Model {
        val told = ArrayList<String>()
        override fun before(context: String) = "earlier\n"
        override suspend fun read(before: String, context: String, gone: Int, presses: StreamReader.Evidence, isOver: Boolean): Decoded.Answer {
            val keys = String(CharArray(presses.count) { i -> if (presses.spaces[i] == 0f) ' ' else 'a' + (0 until 26).maxBy { presses.letters[i * 26 + it] } })
            told += context.substringBeforeLast('\n', "")
            delay(60)
            val isSplit = keys.startsWith("twinsc") && "twinsc" !in context
            val text = if (isSplit) "twins " + keys.drop(5) else keys.trimEnd()
            val places = List(keys.length) { if (isSplit && it >= 5) it + 1 else if (it < text.length) it else -1 }
            return Decoded.Answer(listOf(Decoded(text, text, -1f, 0f, -1f, listOf(text), places)), 1, 60)
        }
        override suspend fun predict(context: String, count: Int) = emptyList<String>()
    }

    private fun opinionated(test: suspend TestScope.(Page, StreamReader, Opinionated, (String) -> Unit) -> Unit) = runTest {
        val page = Page()
        val model = Opinionated()
        val reader = StreamReader(page, model, backgroundScope)
        test(page, reader, model) { text ->
            for (char in text) {
                if (char == ' ') { assertTrue(reader.space(Press(' '))); continue }
                val (x, y) = EvalKeyboard.centres.getValue(char)
                assertTrue(reader.press(char, x, y, EvalKeyboard.layout, page.text.trimEnd()))
            }
        }
    }

    @Test
    fun `what was swallowed goes with the letter before it, and does not come back`() = opinionated { page, reader, model, type ->
        type("exe    "); wait(300)
        assertEquals("exe", page.text)
        assertEquals(5, reader.takeBack(), "The letter and four spaces that nobody sees"); wait(300)
        assertEquals("ex", page.text)
        type("a"); wait(300)
        assertEquals("exa", page.text)
        assertTrue(model.told.all { it.isEmpty() }, "Nothing was typed again")
    }

    @Test
    fun `deleting takes one character at a time, whatever the model makes of the rest`() = opinionated { page, reader, _, type ->
        type("twinsca"); wait(300)
        val seen = ArrayList<String>()
        while (page.text.isNotEmpty()) { seen += page.text; assertTrue(reader.takeBack() > 0); wait(300) }
        assertEquals(listOf("twins ca", "twins c", "twins ", "twins", "twin", "twi", "tw", "t"), seen)
    }

    @Test
    fun `the model is told when somebody types the same again, and only then`() = opinionated { page, reader, model, type ->
        type("twinsca"); wait(300)
        assertEquals("twins ca", page.text)
        repeat(3) { reader.takeBack() }
        type("c"); wait(300)
        assertEquals("", model.told.last(), "It may still become something else")
        type("a"); wait(300)
        assertEquals("twinsca", page.text)
        assertTrue("\"twinsca\"" in model.told.last(), model.told.last())
        type("n"); wait(300)
        assertEquals("twinscan", page.text)
        // A slip of one's own that is put right says nothing about the model.
        repeat(8) { reader.takeBack() }
        type("exr"); wait(300)
        reader.takeBack()
        type("r"); wait(300)
        assertEquals("", model.told.last())
    }

    @Test
    fun `a text that has changed under the answer is left alone`() = desk { desk ->
        desk.type("mixr")
        desk.page.text = "something else"
        wait(200)
        assertEquals("something else", desk.page.text)
        assertNull(desk.reader.typed)
    }

    @Test
    fun `a capital that was typed stays one`() = desk { desk ->
        desk.type("Mixroscopes for YOU"); wait(200)
        assertEquals("Microscopes for YOU", desk.page.text)
    }

    @Test
    fun `what comes behind a full stop does not keep the last word on it from being said`() = desk { desk ->
        desk.type("use thw"); wait(200)
        assertEquals("use thw", desk.page.text)
        assertEquals("thw", desk.reader.finish()!!.text)
        desk.page.text += ". "
        assertNull(desk.reader.typed)
        desk.type("mix")
        wait(300)
        assertEquals("use the. mix", desk.page.text)
        assertEquals("use the", desk.settled.single().text)
    }

    @Test
    fun `the last word on what stands before a comma does not end what is being read behind it`() = desk { desk ->
        desk.type("use thw"); wait(200)
        desk.reader.finish()
        desk.page.text += ", "
        // The answer comes while the next word is typed already, and changes the text in front of it.
        desk.type("yo")
        wait(65)
        assertEquals("use the, yo", desk.page.text)
        desk.type("uncan"); wait(300)
        assertEquals("use the, you can", desk.page.text)
    }

    @Test
    fun `a number gets the letters in front of it back`() = desk { desk ->
        desk.type("my mixr"); wait(200)
        desk.reader.giveBack()
        assertEquals("my mixr", desk.page.text)
    }

    @Test
    fun `a word that is meant is never read as another`() = desk { desk ->
        desk.reader.trust("Thw")
        val (x, y) = EvalKeyboard.centres.getValue('e')
        val presses = "a thw e".map { if (it == ' ') Press(' ') else Press(it, x, y) }
        val evidence = StreamReader.evidence(presses, EvalKeyboard.layout, Costs(), setOf("thw"))
        assertEquals(listOf(false, true, true, true, false), listOf(0, 2, 3, 4, 6).map { evidence.letters[it * 26 + ('q' - 'a')] == -15f })
    }

    @Test
    fun `a press right above the space bar may have been meant for it, and one in the middle of a letter not`() {
        val plain = EvalKeyboard.layout
        val codes = ('a'..'z').toList()
        val layout = KeyProximityInfo.Layout(
            IntArray(26) { codes[it].code }, FloatArray(26) { EvalKeyboard.centres.getValue(codes[it]).first }, FloatArray(26) { EvalKeyboard.centres.getValue(codes[it]).second },
            listOf(KeyProximityInfo.KeyBox(' '.code, 3f, 3f, 4f, 0.9f)),
        )
        val (x, y) = EvalKeyboard.centres.getValue('n')
        fun space(dy: Float) = StreamReader.evidence(listOf(Press('n', x, y + dy)), layout, Costs()).spaces.single()
        assertTrue(space(0.5f) > -3f, "${space(0.5f)}")
        assertTrue(space(0f) < -8f, "${space(0f)}")
        assertTrue(StreamReader.evidence(listOf(Press('n', x, y + 0.5f)), plain, Costs()).spaces.single() < -1000f, "Nobody knows where the bar is")
        // And the other way round: a space at the upper edge of the bar was perhaps an n.
        val space = StreamReader.evidence(listOf(Press(' ', x, y + 0.7f), Press(' ', x, y + 1.15f)), layout, Costs())
        assertEquals(listOf(0f, 0f), space.spaces.toList())
        assertTrue(space.letters['n' - 'a'] > -4f && space.letters[26 + ('n' - 'a')] < space.letters['n' - 'a'])
    }
}
