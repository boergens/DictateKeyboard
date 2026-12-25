package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.EvalKeyboard
import dev.patrickgold.florisboard.ime.nlp.llm.Decoded
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runTest

/** Typing with a model that takes its time, and that knows what is meant: "mixroscopes" are microscopes. */
@OptIn(ExperimentalCoroutinesApi::class)
class ModelReaderTest {
    private class Page : LiveReader.Editor {
        var text = ""
        override val word get() = text.takeLastWhile { !it.isWhitespace() }
        override fun append(letter: String) { text += letter }
        override fun rewrite(text: String) { this.text = this.text.removeSuffix(word) + text }
        override fun join(words: String, text: String) = this.text.endsWith(words).also { if (it) this.text = this.text.removeSuffix(words) + text }
        override fun replaceFinished(word: String, better: String) =
            text.endsWith("$word ").also { if (it) text = text.removeSuffix("$word ") + better + " " }
    }

    /** Answers after [millis] with what [means] makes of the letters that were hit. */
    private class Oracle(val millis: Long, val means: (keys: String, isOver: Boolean) -> String) : ModelReader.Model {
        val asked = ArrayList<String>()
        override suspend fun decode(context: String, presses: ModelReader.Evidence, isOver: Boolean): Decoded.Answer {
            val keys = String(CharArray(presses.count) { i -> 'a' + (0 until 26).maxBy { presses.letters[i * 26 + it] } })
            asked += "$context|$keys" + if (isOver) "." else ""
            delay(millis)
            val word = means(keys, isOver)
            return Decoded.Answer(listOf(Decoded(word, if (isOver) word else word.take(keys.length), -1f, 0f, -1f, listOf(word))), 1, millis)
        }
        override suspend fun predict(context: String, count: Int) = listOf("next").also { delay(millis) }
    }

    private class Desk(scope: TestScope, val oracle: Oracle) {
        val page = Page()
        val settled = ArrayList<LiveReader.Ending>()
        val improved = ArrayList<String>()
        val reader = ModelReader(page, oracle, scope.backgroundScope).apply {
            onSettled = { settled += it }
            onImproved = { typed, before, after -> improved += "$typed: $before → $after" }
        }
        fun press(char: Char): Boolean {
            val (x, y) = EvalKeyboard.centres.getValue(char.lowercaseChar())
            return reader.press(char, x, y, EvalKeyboard.layout, page.text.trimEnd().takeIf { page.text.isEmpty() || page.text.last() == ' ' })
        }
        fun type(word: String) = word.forEach { assertTrue(press(it)) }
        fun space(): LiveReader.Ending? = reader.finish(Press(' ')).also { page.text += " " }
    }

    private fun meant(keys: String, isOver: Boolean) = when {
        !isOver && keys.startsWith("mix") && keys.length > 3 -> "microscopes"
        keys == "mixroscopes" -> "microscopes"
        // Only when nothing more comes: it might become "thwart".
        isOver && keys.equals("thw", ignoreCase = true) -> if (keys[0] == 'T') "The" else "the"
        else -> keys
    }

    private fun desk(millis: Long = 60, test: suspend TestScope.(Desk) -> Unit) = runTest {
        val scope = this
        test(Desk(scope, Oracle(millis, ::meant)))
    }

    private fun TestScope.wait(millis: Long) = advanceTimeBy(millis + 1)

    @Test
    fun `a letter stands as it was hit until the model has spoken, which may change those before it`() = desk { desk ->
        desk.type("mix"); wait(200)
        assertEquals("mix", desk.page.text)
        desk.press('r')
        assertEquals("mixr", desk.page.text)
        wait(70)
        assertEquals("micr", desk.page.text)
        // The next ones come before the answer about them.
        desk.type("os")
        assertEquals("micros", desk.page.text)
        assertEquals(listOf("mixros", "micros", "microscopes"), desk.reader.offers(3).let { listOf(it[0], desk.page.text, it[1]) })
    }

    @Test
    fun `whoever types faster than the model thinks loses nothing`() = desk(millis = 400) { desk ->
        for (char in "mixroscopes") { desk.press(char); wait(50) }
        assertEquals("mixroscopes".length, desk.page.text.length)
        val end = desk.space()!!
        assertTrue(end.isOpen)
        // The next word is well under way when the answer about this one comes.
        for (char in "thw") { desk.press(char); wait(100) }
        wait(1500)
        assertEquals("microscopes thw", desk.page.text)
        assertEquals("microscopes|thw", desk.oracle.asked.last(), "The next word is judged by the text as it became")
        desk.space(); wait(500)
        assertEquals("microscopes the ", desk.page.text)
        assertEquals(listOf("microscopes", "the"), desk.settled.map { it.text })
        assertEquals(listOf("mixroscopes", "thw"), desk.settled.map { it.typed })
        assertEquals("microscopes", desk.settled[1].context)
        // Only the last word can be taken back by a backspace right behind it.
        assertEquals(listOf("thw: thw → the"), desk.improved)
    }

    @Test
    fun `no question is put twice at once, and none about presses that are history`() = desk(millis = 300) { desk ->
        for (char in "house") { desk.press(char); wait(20) }
        wait(1000)
        assertEquals(listOf("|h", "|house"), desk.oracle.asked)
    }

    @Test
    fun `backspace takes a press back, and what follows is meant`() = desk { desk ->
        desk.type("mixr"); wait(200)
        assertEquals("micr", desk.page.text)
        assertEquals(1, desk.reader.takeBack())
        assertEquals("mic", desk.page.text)
        wait(200)
        assertEquals("mix", desk.page.text, "Without the last press there is nothing against what was hit")
        repeat(3) { desk.reader.takeBack() }
        assertEquals("", desk.page.text)
        assertEquals(0, desk.reader.takeBack())
    }

    @Test
    fun `what has been taken back once is meant`() = desk { desk ->
        desk.reader.trust("thw")
        desk.type("thw"); wait(200)
        assertEquals(false, desk.space()!!.isOpen)
        wait(200)
        assertEquals("thw ", desk.page.text)
        assertTrue(desk.oracle.asked.none { it.endsWith("thw") || it.endsWith("thw.") })
    }

    @Test
    fun `a text that has changed under the answer is left alone`() = desk { desk ->
        desk.type("thw"); desk.space()
        desk.page.text = "something else "
        wait(300)
        assertEquals("something else ", desk.page.text)
        desk.page.text = "abc"
        assertNull(desk.reader.finish())
        assertEquals(false, desk.press('d'), "In the middle of a word that is not read here")
    }

    @Test
    fun `a capital that was typed stays one`() = desk { desk ->
        desk.type("Thw"); desk.space(); wait(200)
        assertEquals("The ", desk.page.text)
        // And one inside a word was put there on purpose, like everything before it.
        desk.type("mixr"); wait(100); desk.press('O')
        assertEquals("The mixrO", desk.page.text)
    }

    @Test
    fun `a press says how likely it was meant for every letter`() {
        val (x, y) = EvalKeyboard.centres.getValue('x')
        val (cx, _) = EvalKeyboard.centres.getValue('c')
        val evidence = ModelReader.evidence(listOf(Press('x', x + (cx - x) * 0.45f, y), Press('x', isSure = true), Press('x', x, y)), EvalKeyboard.layout, Costs())
        fun of(i: Int, char: Char) = evidence.letters[i * 26 + (char - 'a')]
        assertEquals(listOf(0f, 0f, 0f), listOf(of(0, 'x'), of(1, 'x'), of(2, 'x')))
        assertTrue(of(0, 'c') > -2f && of(0, 'z') < -8f && of(0, 'p') == -10f, "${of(0, 'c')} ${of(0, 'z')}")
        assertEquals(-15f, of(1, 'c'), "Typed again after it had come out wrong")
        assertTrue(of(2, 'c') < of(0, 'c'))
        assertEquals(listOf(false, true, true), evidence.again.toList())
    }
}
