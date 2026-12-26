package dev.patrickgold.florisboard.ime.nlp.reading

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * What the user has written lately, for each app by itself, so that the model knows what it is about when a new message
 * is begun: the first word is the hardest, as nothing stands before it. It also tells in which languages somebody writes.
 *
 * It is kept only from fields where anything may be recorded at all. In memory and nowhere else, and for [KEEP_MILLIS] after the
 * last word in that app, unless there is a [Store]: then for [STORE_MILLIS], and also when the keyboard is started anew.
 */
internal class Conversations(private val now: () -> Long = System::currentTimeMillis) {
    private class Talk(val messages: ArrayDeque<String> = ArrayDeque(), var at: Long = 0L)

    @Serializable
    private class Kept(val messages: List<String>, val at: Long)

    /** Somewhere to keep them. Both are called on the thread of whoever calls here, and must not take long. */
    interface Store {
        /** Whether anything may be kept there at the moment. */
        val isOpen: Boolean
        fun write(text: String)
    }

    var store: Store? = null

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
        val message = standing.trim().takeLast(LEFT)
        standing = ""
        val app = app ?: return
        if (message.none { it.isWhitespace() }) return
        val talk = talks.getOrPut(app) { Talk() }
        talk.at = now()
        // The same field once more, with more in it.
        if (talk.messages.lastOrNull()?.let { message.startsWith(it) || it.startsWith(message) } == true) talk.messages.removeLast()
        talk.messages.addLast(message)
        // A good piece at once: with every one that goes the model has to read all the others again.
        if (talk.messages.sumOf { it.length + 1 } > MOST) {
            while (talk.messages.size > 1 && talk.messages.sumOf { it.length + 1 } > LEFT) talk.messages.removeFirst()
        }
        store?.takeIf { it.isOpen }?.let {
            tidy()
            it.write(Json.encodeToString(talks.entries.sortedByDescending { (_, talk) -> talk.at }.take(APPS).associate { (app, talk) -> app to Kept(talk.messages.toList(), talk.at) }))
        }
    }

    /** Takes up what was kept in a [Store]. What has been written since is not lost. */
    fun recall(text: String) {
        val kept = runCatching { Json.decodeFromString<Map<String, Kept>>(text) }.getOrNull() ?: return
        for ((app, old) in kept) {
            val talk = Talk(ArrayDeque(old.messages), old.at)
            val here = talks[app]
            if (here != null) { talk.messages += here.messages; talk.at = here.at }
            talks[app] = talk
        }
    }

    private fun tidy() {
        val keep = if (store?.isOpen == true) STORE_MILLIS else KEEP_MILLIS
        talks.values.removeAll { now() - it.at > keep }
    }

    /** What goes in front of [text], which is being written in [app]: earlier messages, a line each, the last ones if [most] characters do not hold all. */
    fun before(app: String?, text: String, most: Int = MOST): String {
        tidy()
        val messages = talks[app ?: return ""]?.messages ?: return ""
        // A draft that is taken up again stands in the field already.
        val isDraft = messages.lastOrNull()?.let { it.isNotEmpty() && text.trim().isNotEmpty() && (text.startsWith(it) || it.startsWith(text.trim())) } == true
        var room = most
        val last = (if (isDraft) messages.dropLast(1) else messages).takeLastWhile { room -= it.length + 1; room >= 0 }
        return last.joinToString("") { it + "\n" }
    }

    fun forget() { talks.clear(); standing = "" }

    companion object {
        const val KEEP_MILLIS = 60 * 60_000L

        /** With a [Store]. */
        const val STORE_MILLIS = 30 * 24 * 60 * 60_000L

        /**
         * Characters for an app. The model has to read them all when the keyboard opens, which takes Gemma 0.6 s on a Galaxy Z Fold8
         * Ultra. So many cost nothing for each press; with twice as many it begins to fall behind.
         */
        const val MOST = 16_000

        /** For a model that runs on the CPU, which reads twenty times as slowly. */
        const val MOST_ON_CPU = 700

        /** What is left of them when there are more. */
        const val LEFT = 12_000

        /** So many apps are kept, the last ones. */
        private const val APPS = 30
    }
}
