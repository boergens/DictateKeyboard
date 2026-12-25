package dev.patrickgold.florisboard.ime.nlp.reading

import android.os.SystemClock

/**
 * What the user has written lately, for each app by itself, so that the model knows what it is about when a new message
 * is begun: the first word is the hardest, as nothing stands before it. It also tells in which languages somebody writes.
 *
 * It is kept in memory and nowhere else, only in fields where anything may be recorded at all, and for [KEEP_MILLIS] after
 * the last word in that app.
 */
internal class Conversations(private val now: () -> Long = SystemClock::elapsedRealtime) {
    private class Talk { val messages = ArrayDeque<String>(); var at = 0L }

    private val talks = HashMap<String, Talk>()
    private var app: String? = null

    /** What stands in the field, as long as it does. */
    private var standing = ""

    /** [text] stands before the cursor in a field of [app]. */
    fun see(app: String, text: String) {
        if (app != this.app) leave()
        this.app = app
        // A field that is emptied at once has been sent off. Letter by letter it would have been deleted.
        if (text.isBlank() && standing.isNotBlank()) remember()
        standing = text
        talks[app]?.at = now()
    }

    /** The field is left, or something begins that is not to be remembered. */
    fun leave() {
        remember()
        app = null
    }

    private fun remember() {
        val message = standing.trim()
        standing = ""
        val app = app ?: return
        if (message.none { it.isWhitespace() }) return
        val talk = talks.getOrPut(app) { Talk() }
        talk.at = now()
        // The same field once more, with more in it.
        if (talk.messages.lastOrNull()?.let { message.startsWith(it) || it.startsWith(message) } == true) talk.messages.removeLast()
        talk.messages.addLast(message)
        while (talk.messages.size > 1 && talk.messages.sumOf { it.length + 1 } > MOST) talk.messages.removeFirst()
    }

    /** What goes in front of [text], which is being written in [app]: earlier messages, a line each. */
    fun before(app: String?, text: String): String {
        talks.values.removeAll { now() - it.at > KEEP_MILLIS }
        val messages = talks[app ?: return ""]?.messages ?: return ""
        // A draft that is taken up again stands in the field already.
        val isDraft = messages.lastOrNull()?.let { it.isNotEmpty() && text.trim().isNotEmpty() && (text.startsWith(it) || it.startsWith(text.trim())) } == true
        return (if (isDraft) messages.dropLast(1) else messages).joinToString("") { it.takeLast(MOST) + "\n" }
    }

    fun forget() { talks.clear(); standing = "" }

    companion object {
        const val KEEP_MILLIS = 60 * 60_000L

        /** Characters for an app. The model has to read them all when the keyboard opens. */
        const val MOST = 700
    }
}
