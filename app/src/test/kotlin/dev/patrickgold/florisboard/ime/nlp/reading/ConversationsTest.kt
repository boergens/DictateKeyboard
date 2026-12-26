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
        repeat(1000) { send("chat", "message number $it of many") }
        val before = all.before("chat", "")
        assertTrue(before.length in Conversations.LEFT - 40..Conversations.MOST && before.endsWith("message number 999 of many\n"), "${before.length}")
        all.forget()
        assertEquals("", all.before("chat", ""))
    }

    @Test
    fun `what is long goes in one piece, so that the rest stays the same for a while`() {
        var beginnings = 0
        var last = ""
        repeat(2000) {
            send("chat", "message number $it of many")
            val first = all.before("chat", "").substringBefore('\n')
            if (first != last) beginnings++
            last = first
        }
        assertTrue(beginnings < 15, "$beginnings")
    }

    @Test
    fun `where there is less room only the last messages stand there, and whole ones`() {
        repeat(100) { send("chat", "message number $it of many") }
        val before = all.before("chat", "", most = 60)
        assertEquals("message number 98 of many\nmessage number 99 of many\n", before)
    }

    private class Shelf(override var isOpen: Boolean = true) : Conversations.Store {
        var text = ""
        override fun write(text: String) { this.text = text }
    }

    @Test
    fun `what was kept is there again when the keyboard starts, for a month`() {
        val shelf = Shelf()
        all.store = shelf
        send("chat", "are you coming today")
        send("mail", "Dear \"Sir\" or Madam")
        val later = Conversations { time }.apply { store = shelf }
        for (n in 1..5) later.see("chat", "hello".take(n))
        later.recall(shelf.text)
        assertEquals("are you coming today\n", later.before("chat", "hello"))
        assertEquals("Dear \"Sir\" or Madam\n", later.before("mail", ""))
        time += Conversations.KEEP_MILLIS + 1
        assertEquals("are you coming today\n", later.before("chat", ""))
        time += Conversations.STORE_MILLIS
        assertEquals("", later.before("chat", ""))
        Conversations { time }.recall("{\"chat\":")
    }

    @Test
    fun `nothing is written down where nothing may be`() {
        val shelf = Shelf(isOpen = false)
        all.store = shelf
        send("chat", "are you coming today")
        assertEquals("", shelf.text)
        assertEquals("are you coming today\n", all.before("chat", ""))
    }
}
