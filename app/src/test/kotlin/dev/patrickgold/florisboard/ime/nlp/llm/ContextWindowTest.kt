package dev.patrickgold.florisboard.ime.nlp.llm

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ContextWindowTest {
    private val words = "wir haben gestern mit the landlord gesprochen und er hat gesagt que mañana the heizung will be fixed but ich glaube ihm kein wort".split(' ')

    @Test
    fun `a short text is read as it is, without the space at its end`() {
        assertEquals("I am on my", ContextWindow().of("I am on my "))
        assertEquals("", ContextWindow().of(""))
    }

    @Test
    fun `only the last paragraph counts`() {
        assertEquals("see you", ContextWindow().of("Hello,\n\nsee you "))
        assertEquals("", ContextWindow().of("Hello,\n"))
    }

    /** What the keyboard sees is the last 256 characters, so their beginning moves with every word. */
    @Test
    fun `the beginning stays put while a long text grows`() {
        val window = ContextWindow()
        var text = ""
        var last = ""
        var newBeginnings = 0
        for (i in 0 until 400) {
            text += words[i % words.size] + " "
            val context = window.of(text.takeLast(256))
            assertTrue(context.length <= ContextWindow.MAX, "${context.length} characters")
            assertTrue(text.trimEnd().endsWith(context))
            if (!context.startsWith(last)) newBeginnings++
            last = context
        }
        // Every one of them costs reading the whole text again; without holding on it would be nearly all 400.
        assertTrue(newBeginnings in 1..40, "$newBeginnings new beginnings")
    }

    @Test
    fun `a long text is cut at the end of a sentence where there is one`() {
        val first = "x".repeat(20) + " " + "word ".repeat(30).trim() + "."
        val second = "This is what the model should read, " + "and more ".repeat(9).trim()
        val context = ContextWindow().of("$first $second")
        assertEquals(second, context)
    }

    @Test
    fun `another text is read from its own beginning`() {
        val window = ContextWindow()
        window.of("the first message is about the weather and the garden")
        assertEquals("something else", window.of("something else "))
    }
}
