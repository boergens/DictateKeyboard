package dev.patrickgold.florisboard.ime.nlp.llm

/**
 * Cuts the text before the cursor down to what the language model gets to read.
 *
 * Reading is cheap only while the text grows at its end: a different beginning means reading everything
 * again. But the keyboard itself sees no more than the last few hundred characters, a window that moves on
 * with every letter. So the beginning is held on to for as long as it is still in sight and the rest is not
 * too long, and then moved ahead by a good piece at once.
 */
internal class ContextWindow {
    private var last = ""

    /** [text] is everything before the word in question, as far as the keyboard can see. */
    @Synchronized
    fun of(text: String): String {
        val paragraph = text.substring(text.lastIndexOf('\n') + 1).trimEnd()
        val anchor = last.take(ANCHOR)
        val held = if (anchor.length == ANCHOR) paragraph.indexOf(anchor) else -1
        val start = when {
            paragraph.length <= MAX -> 0.takeIf { held <= 0 } ?: held
            held >= 0 && paragraph.length - held <= MAX -> held
            else -> fresh(paragraph)
        }
        return paragraph.substring(start).also { last = it }
    }

    /** Where to begin anew: after the end of a sentence if there is one in the right place, else after a word. */
    private fun fresh(text: String): Int {
        val from = text.length - KEEP
        val sentence = text.indexOfAny(charArrayOf('.', '!', '?', '…'), from).takeIf { it in from..text.length - ANCHOR }
        val end = sentence ?: text.indexOf(' ', from).takeIf { it >= 0 } ?: return from
        var start = end + 1
        while (start < text.length && text[start] == ' ') start++
        return start
    }

    companion object {
        /** The longest text the model reads, in characters. */
        const val MAX = 220

        /** What is left of it when it has to be shortened. */
        private const val KEEP = 130

        /** This much of the beginning has to be found again to be held on to. */
        private const val ANCHOR = 24
    }
}
