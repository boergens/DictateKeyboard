/*
 * Copyright (C) 2026 DevEmperor (Dictate)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */

package dev.patrickgold.florisboard.ime.nlp.latin

/**
 * Where the finger actually landed for each character of the word currently being composed (issue #242).
 *
 * The keyboard resolves every tap to its nearest key and then throws the coordinate away, which is exactly
 * the information the autocorrect needs: "n" tapped dead-centre and "n" tapped halfway towards "m" are the
 * same character but very different evidence. This object keeps that evidence for the composing word so
 * [TouchBeamDecoder] can decode from the taps instead of from the already-resolved string.
 *
 * **The trace is self-validating.** [pointsFor] hands out coordinates only if the recorded characters still
 * spell the word the caller is asking about. Anything that desyncs the two — pasting, moving the cursor, a
 * hardware keyboard, a glide commit, text arriving from dictation — simply yields null and the caller falls
 * back to the classic edit-distance path. That is far more robust than trying to hook every such site.
 *
 * Written from the UI thread (touch handling), read from a background coroutine (suggestion generation),
 * hence the synchronization.
 */
object TouchTrace {

    /** Longest word we keep evidence for; beyond this the trace is dropped and autocorrect falls back. */
    private const val MAX_LENGTH = 48

    /** Marks a character the user chose deliberately (long-press accent picker), where position is moot. */
    private const val EXACT = Float.NaN

    private val chars = StringBuilder(MAX_LENGTH)
    private val xs = FloatArray(MAX_LENGTH)
    private val ys = FloatArray(MAX_LENGTH)
    private val contacts = arrayOfNulls<Contact>(MAX_LENGTH)

    // Position of the touch-down that is about to produce a character, in key-width units. Set when the finger
    // is lifted and consumed when the resulting character is committed, so the coordinate travels with the
    // keystroke without threading it through the whole input-event plumbing.
    private var pendingX = EXACT
    private var pendingY = EXACT
    private var hasPending = false
    private var pendingContact: Contact? = null

    /**
     * How the finger lay on the glass: the length and width of the area it covered, in key widths, 0 where the
     * phone does not say; how far that area is turned clockwise from upright, in radians; and when it came down.
     * Nothing is decided by it. It is there for the decision log to show.
     */
    data class Contact(val major: Float, val minor: Float, val angle: Float, val time: Long)

    /**
     * Whether [xs]/[ys] still line up with [chars].
     *
     * Split from the character record for word learning (issue #318). A hardware keystroke produces a
     * character with no coordinates, which invalidates the *spatial* evidence but is still perfectly good
     * evidence that the word was **typed** — and "was this typed?" is the question that decides whether a
     * word may enter the user's vocabulary. Before this the two were one thing, so a character without a
     * tap threw the record away entirely.
     */
    private var coordsValid = true

    /** A finger that is still down on a character key, [point] in key-width units, null if there are none yet. */
    private class Finger(val point: FloatArray?, val contact: Contact)

    /**
     * The fingers that are down, by their number. Who types fast has the next one down before the last is lifted, and
     * the space bar, unlike a letter, only counts when it is: with one place for both, the space came to where the
     * letter behind it was, and that letter, with the whole word after it, to nowhere.
     */
    private val fingers = HashMap<Int, Finger>()

    /** [finger] came down on a character key at the given raw touch position; positions and sizes in pixels. */
    @Synchronized
    fun down(finger: Int, xPx: Float, yPx: Float, majorPx: Float, minorPx: Float, angle: Float, time: Long) {
        val size = KeyProximityInfo.normalize(majorPx, minorPx)
        fingers[finger] = Finger(KeyProximityInfo.normalize(xPx, yPx), Contact(size?.get(0) ?: 0f, size?.get(1) ?: 0f, angle, time))
    }

    /**
     * [finger] is being lifted, and the character its key is about to make gets its place. It is flattest somewhere
     * in between, so the larger of the two areas counts; the one now is 0 if it is not known.
     */
    @Synchronized
    fun lift(finger: Int, majorPx: Float, minorPx: Float, angle: Float) {
        val lifted = fingers.remove(finger) ?: return
        val size = KeyProximityInfo.normalize(majorPx, minorPx)
        pendingX = lifted.point?.get(0) ?: EXACT
        pendingY = lifted.point?.get(1) ?: EXACT
        hasPending = true
        pendingContact = lifted.contact.let { if (size != null && size[0] > it.major) Contact(size[0], size[1], angle, it.time) else it }
    }

    /** [finger] makes no character after all: it slid off its key, or turned into a gesture. */
    @Synchronized
    fun cancel(finger: Int) { fingers.remove(finger) }

    /**
     * The next character comes from a deliberate choice rather than a plain tap (long-press accent picker,
     * a popup selection). Recorded as certain: the decoder will not consider neighbouring keys for it.
     */
    @Synchronized
    fun markPendingExact() {
        pendingX = EXACT
        pendingY = EXACT
        hasPending = true
    }

    /**
     * A character reached the editor. Appends it together with the pending tap position; a character with
     * no pending tap (hardware keyboard, injected text) invalidates the trace, because from that point on
     * the coordinates no longer line up with the word.
     */
    @Synchronized
    fun commit(text: String) {
        if (text.length != 1 || chars.length >= MAX_LENGTH) {
            reset()
            return
        }
        val i = chars.length
        chars.append(text[0])
        if (hasPending) {
            xs[i] = pendingX
            ys[i] = pendingY
        } else {
            // A keystroke with no touch behind it — a hardware keyboard. The character is still recorded,
            // because it is what proves the word was typed; only the coordinates are gone from here on.
            coordsValid = false
        }
        contacts[i] = pendingContact
        hasPending = false
        pendingContact = null
    }

    /** A backspace removed the last character; drop its evidence so the trace stays aligned. */
    @Synchronized
    fun pop() {
        hasPending = false
        pendingContact = null
        if (chars.isNotEmpty()) chars.setLength(chars.length - 1)
    }

    /**
     * Forget everything — the composing word ended or the editor state changed underneath us. Not the [fingers] that
     * are still down, though: they belong to what comes next.
     */
    @Synchronized
    fun reset() {
        chars.setLength(0)
        hasPending = false
        pendingContact = null
        coordsValid = true
    }

    /**
     * Whether every character of [word] arrived through a key press, in that order (issue #318).
     *
     * This is the guarantee that nothing is learned from dictation, a paste, a glide or an accepted
     * suggestion — and it is deliberately the same self-validating shape as [pointsFor] rather than a
     * counter or a flag someone has to remember to clear. A counter would have said yes to a four-letter
     * dictation arriving after four typed characters; comparing the actual characters cannot.
     *
     * Case is ignored for the same reason [pointsFor] ignores it: shift is a key, not a different word.
     */
    @Synchronized
    fun wasFullyTyped(word: String): Boolean {
        if (word.isEmpty() || word.length != chars.length) return false
        for (i in word.indices) {
            if (!word[i].equals(chars[i], ignoreCase = true)) return false
        }
        return true
    }

    /** Where the finger was for the last character, NaN if that says nothing; null if there is no last character. */
    @Synchronized
    fun lastPoint(): FloatArray? {
        val i = chars.length - 1
        if (i < 0) return null
        return if (coordsValid) floatArrayOf(xs[i], ys[i]) else floatArrayOf(EXACT, EXACT)
    }

    @Synchronized
    fun lastContact(): Contact? = if (chars.isEmpty()) null else contacts[chars.length - 1]

    /** Where the finger is that has not made a character yet, a space for instance; null if that is not known. */
    @Synchronized
    fun pendingPoint(): FloatArray? =
        if (hasPending && !pendingX.isNaN() && !pendingY.isNaN()) floatArrayOf(pendingX, pendingY) else null

    @Synchronized
    fun pendingContact(): Contact? = pendingContact

    /** When the finger came down for the last character, 0 if that is not known. */
    @Synchronized
    fun lastTime(): Long = if (chars.isEmpty()) 0L else contacts[chars.length - 1]?.time ?: 0L

    /** The [Contact] behind every character of [word], or null when the trace does not describe that word. */
    @Synchronized
    fun contactsFor(word: String): List<Contact?>? =
        if (wasFullyTyped(word)) contacts.take(word.length) else null

    /**
     * Tap positions for [word], or null when the trace does not describe exactly that word (and the caller
     * must fall back). Returns a flat `[x0, y0, x1, y1, …]` copy so the decoder is unaffected by further
     * typing while it runs; NaN marks a character the user picked deliberately.
     */
    @Synchronized
    fun pointsFor(word: String): FloatArray? {
        if (!coordsValid) return null
        if (word.isEmpty() || word.length != chars.length) return null
        for (i in word.indices) {
            if (!word[i].equals(chars[i], ignoreCase = true)) return null
        }
        val out = FloatArray(word.length * 2)
        for (i in word.indices) {
            out[i * 2] = xs[i]
            out[i * 2 + 1] = ys[i]
        }
        return out
    }
}
