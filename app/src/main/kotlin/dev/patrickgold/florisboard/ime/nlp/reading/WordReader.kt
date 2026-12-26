package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace

/** Reads words out of presses while they are typed: with a dictionary ([LiveReader]), or with a language model alone ([StreamReader]). */
internal interface WordReader {
    /** Tells whoever shows suggestions that there are other ones. */
    var onChange: () -> Unit

    /** The last word has come out differently after its end, and no other has been begun: what the keys said, what it was and what it is. */
    var onImproved: (typed: String, before: String, after: String) -> Unit

    /** An [LiveReader.Ending] that was still open when it was given out is settled now. */
    var onSettled: (LiveReader.Ending) -> Unit

    /** What the keys said, letter by letter, of the word that is standing at the cursor; null if it is not read here. */
    val typed: String?

    /** The cursor stands behind [context], and a word may begin there. */
    fun arrive(context: String)

    /** A letter key has been pressed. False if this is not a word to be read, and the letter is to be written as it is. */
    fun press(
        char: Char, x: Float, y: Float, layout: KeyProximityInfo.Layout, context: String?, at: Long = 0L, contact: TouchTrace.Contact? = null,
    ): Boolean

    /** Takes the last press back, or more; returns how many. 0 if there is none here, and the text is to be deleted as it is. */
    fun takeBack(): Int

    /** The user has taken a correction of [word] back: it is what they mean when the keys say so. */
    fun trust(word: String)

    /** The word is not to be read any further: it has been replaced, or goes on with something that is no letter. */
    fun letGo()

    /** This is no word but a name or an address, so it gets its own letters back. */
    fun giveBack()

    /** The word at the cursor ends here, by the press [space] if it was the space bar; null if it is not read here. */
    fun finish(space: Press? = null): LiveReader.Ending?

    /** The next key is pressed. */
    fun settle()

    /** Words to choose from, the likeliest first: for the word being typed, or for the next one. */
    fun offers(count: Int): List<String>
}
