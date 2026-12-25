package dev.patrickgold.florisboard.ime.nlp.reading

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ConversationsTest {
    private var time = 0L
    private val all = Conversations { time }

    /** Types [text] into [app], letter by letter, and sends it off. */
    private fun send(app: String, text: String) {
        for (n in 1..text.length) all.see(app, text.take(n))
        all.see(app, "")
    }

    @Test
    fun `what was sent stands in front of the next message, in the same app only`() {
        send("chat", "are you coming today")
        send("chat", "ich bring Kuchen mit ")
        assertEquals("are you coming today\nich bring Kuchen mit\n", all.before("chat", ""))
        assertEquals("", all.before("mail", ""))
        send("mail", "Dear Sir or Madam")
        assertEquals("Dear Sir or Madam\n", all.before("mail", "I am"))
        assertEquals("are you coming today\nich bring Kuchen mit\n", all.before("chat", "to"))
    }

    @Test
    fun `what was deleted, or is but a word, is no message`() {
        val text = "this was wrong"
        for (n in 1..text.length) all.see("chat", text.take(n))
        for (n in text.length downTo 0) all.see("chat", text.take(n))
        send("chat", "ok")
        assertEquals("", all.before("chat", ""))
    }

    @Test
    fun `a draft that is taken up again does not stand there twice`() {
        all.see("chat", "I was thinking")
        all.leave()
        assertEquals("", all.before("chat", "I was thinking"))
        assertEquals("", all.before("chat", "I was thinking about it"))
        all.see("chat", "I was thinking")
        all.see("chat", "I was thinking about it")
        all.see("chat", "")
        assertEquals("I was thinking about it\n", all.before("chat", ""))
    }

    @Test
    fun `it is forgotten after an hour, and never grows long`() {
        send("chat", "are you coming today")
        time += Conversations.KEEP_MILLIS + 1
        assertEquals("", all.before("chat", ""))
        repeat(100) { send("chat", "message number $it of many") }
        val before = all.before("chat", "")
        assertTrue(before.length <= Conversations.MOST && before.endsWith("message number 99 of many\n"), "${before.length}")
        all.forget()
        assertEquals("", all.before("chat", ""))
    }
}
