package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace
import dev.patrickgold.florisboard.ime.nlp.llm.VocabularyFiles
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Keeps all the presses of the word that is being typed and has the text always show the word of least surprise
 * ([PressReader]). Every press can change what the ones before it are taken for, and so can the model, which
 * looks at the leading candidates again and again while the word is being typed. When the word ends it stays
 * open to a better answer until the next key is pressed; from then on it is settled.
 *
 * Everything is to be called on the thread of [scope], and all of that happens at once: nothing here ever waits
 * for the model.
 */
internal class LiveReader(
    private val editor: Editor,
    private val model: Model,
    private val scope: CoroutineScope,
    private val background: CoroutineDispatcher,
    private val costs: Costs = Costs(),
) : WordReader {
    /** The text field, as far as the word at the cursor goes. */
    interface Editor {
        /** The word that is being typed, up to the cursor; empty between words. */
        val word: String

        /** Writes the first letter of a word, or another one behind those that are there. */
        fun append(letter: String)

        /** Puts [text] in the place of [word], which goes on being typed. */
        fun rewrite(text: String)

        /** Puts [better] in the place of [word], which stands before the cursor with whatever ended it. False if it does not. */
        fun replaceFinished(word: String, better: String): Boolean

        /** Puts [text] in the place of [words], which stand right before the cursor, the last one being [word]. False if they do not. */
        fun join(words: String, text: String): Boolean
    }

    /** What the language model has to say. Null when it has nothing to say. */
    interface Model {
        class Expected(val pieces: ByteArray, val atStart: Boolean)

        suspend fun expect(context: String): Expected?
        suspend fun score(context: String, words: List<String>): FloatArray?
    }

    /** How fast this user types. */
    var pace = Pace()

    /** Tells whoever shows suggestions that there are other ones. */
    override var onChange: () -> Unit = {}

    /** The words there are. None can be read without. */
    var vocabulary: Vocabulary? = null
        set(value) {
            field = value
            place = null
            session = null
            finished = null
            last = null
            unprepared = null
        }

    /** A place in the text where a word stands or will stand, and what the model has said about it. */
    private inner class Place(val context: String) {
        val beginsSentence = context.trimEnd().let { it.isEmpty() || it.last() in SENTENCE_ENDS }
        var expected: Model.Expected? = null
        var isAsked = false
        private val expectations = arrayOfNulls<Expectation>(2)

        /** What the model gave whole words, as they were written in the question. */
        val scores = HashMap<String, Float>()

        fun isCapital(typedCapital: Boolean) = typedCapital || beginsSentence

        fun variant(isCapital: Boolean) = when {
            !isCapital -> VocabularyFiles.AFTER_SPACE
            expected?.atStart == true -> VocabularyFiles.CAPITAL_AT_START
            else -> VocabularyFiles.CAPITAL_AFTER_SPACE
        }

        /** How [word] is put to the model: at the beginning of a sentence as if it had its capital, which not everybody types. */
        fun asked(word: String, isCapital: Boolean) = if (isCapital) word.replaceFirstChar { it.uppercaseChar() } else word

        fun expectation(isCapital: Boolean): Expectation? = expectations[if (isCapital) 1 else 0] ?: expected?.let { answer ->
            vocabulary?.expectation(answer.pieces, variant(isCapital), costs.trust)?.also { expectation ->
                expectations[if (isCapital) 1 else 0] = expectation
                for ((word, score) in scores) learn(expectation, word, score, isCapital)
            }
        }

        fun learn(words: List<String>, values: FloatArray) {
            words.forEachIndexed { i, word ->
                scores[word] = values[i]
                for (k in 0..1) expectations[k]?.let { learn(it, word, values[i], isCapital = k == 1) }
            }
        }

        private fun learn(expectation: Expectation, asked: String, score: Float, isCapital: Boolean) {
            val lexicon = expectation.lexicon
            val value = (costs.trust * score)
            val words = lexicon.find(asked) { word -> asked(word, isCapital) == asked }
            for (i in words) expectation.learn(i, value)
            if (words.isEmpty()) expectation.learn(asked, value)
        }
    }

    /** A word on its way: [shown] is what stands in the text for the presses in [reader]. */
    private class Session(val place: Place, val reader: PressReader, val isCapital: Boolean, val after: Finished?) {
        var shown = ""

        /** When the last press came, in milliseconds, and how long each took after the one before it. */
        var lastAt = 0L
        val gaps = ArrayList<Long>()

        /** So many presses have been taken back, and the next ones are made with more care. */
        var takenBack = 0
    }

    /** A word that has ended as [text], which is so surprising, by the press [space], null if that was not a space. */
    private class Finished(val session: Session, var text: String, var surprise: Float, val space: Press?, val keys: KeyProximityInfo.Layout)

    private var place: Place? = null
    private var session: Session? = null
    private var finished: Finished? = null

    /** The word before the one that is being typed, in case the space between them turns out to be none. */
    private var last: Finished? = null
    private var keys: KeyProximityInfo.Layout? = null
    private var unprepared: Expectation? = null
    private var isAsking = false

    /** What the keys said, letter by letter, of the word that is standing at the cursor; null if it is not read here. */
    override val typed: String? get() = current()?.reader?.typed

    private fun current(): Session? = session?.takeIf { it.shown == editor.word }

    // --- Between words ---------------------------------------------------------------------------------

    /** The cursor stands behind [context], and a word may begin there. */
    override fun arrive(context: String) {
        // Nothing new, unless the model was not there yet when it was asked.
        if (vocabulary == null || place?.let { it.context == context && (it.isAsked || it.expected != null) } == true) return
        val here = Place(context)
        place = here
        here.isAsked = true
        scope.launch {
            val answer = try { model.expect(context) } finally { here.isAsked = false } ?: return@launch
            here.expected = answer
            // Worked out while nobody waits; what is not needed after all costs nobody anything.
            val isCapital = session?.takeIf { it.place === here }?.isCapital ?: here.beginsSentence
            withContext(background) { here.expectation(isCapital) }
            if (place !== here && session?.place !== here) return@launch
            session?.takeIf { it.place === here }?.let { word ->
                here.expectation(word.isCapital)?.let(word.reader::expect)
                show(word)
            }
            onChange()
            askNext()
        }
    }

    // --- While a word is typed --------------------------------------------------------------------------

    /**
     * The key of [char] has been pressed at ([x], [y]), NaN if that says nothing, and at the moment [at] in
     * milliseconds, 0 if that is not known. [context] is the text in front of the word if a new one may begin here,
     * null if not. False if this is not a word to be read, and the letter is to be written as it is.
     */
    override fun press(
        char: Char, x: Float, y: Float, layout: KeyProximityInfo.Layout, context: String?, at: Long, contact: TouchTrace.Contact?,
    ): Boolean {
        settle()
        keys = layout
        val words = vocabulary ?: return false
        val before = current()
        if (before == null) {
            session = null
            if (context == null || editor.word.isNotEmpty()) return false
            arrive(context)
            val here = place ?: return false
            val isCapital = here.isCapital(char.isUpperCase())
            val expectation = here.expectation(isCapital) ?: unprepared ?: words.expectation().also { unprepared = it }
            // Only what follows right behind it can belong to the last word.
            val before = last?.takeIf { it.space != null && context.endsWith(it.text) && !char.isUpperCase() }
            last = null
            val next = Session(here, PressReader(words.lexicon, costs, trusted).apply { begin(expectation, layout) }, isCapital, before)
            session = next
            next.lastAt = at
            next.reader.add(Press(char, x, y, contact = contact))
            editor.append(char.toString())
            next.shown = char.toString()
            show(next)
        } else {
            if (char.isUpperCase()) {
                // A capital inside a word was put there on purpose, and so was the rest.
                editor.rewrite(before.reader.typed + char)
                session = null
                return true
            }
            val isCareful = before.takenBack > 0
            if (isCareful) before.takenBack--
            val gap = if (at > 0 && before.lastAt > 0) at - before.lastAt else 0L
            before.lastAt = at
            before.gaps += gap
            before.reader.add(Press(char, x, y, isSure = isCareful, haste = pace.haste(gap), contact = contact))
            val shown = before.reader.shown()
            if (shown == before.shown + char) editor.append(char.toString()) else editor.rewrite(shown)
            before.shown = shown
        }
        onChange()
        askNext()
        return true
    }

    /** Takes the last press back, or more; returns how many. 0 if there is none here, and the text is to be deleted as it is. */
    override fun takeBack(): Int {
        settle()
        val word = current() ?: return 0
        val length = word.reader.length
        val before = word.shown
        // A press may not have been taken for a letter at all. Something has to go, or it would look as if nothing happened.
        do {
            word.reader.removeLast()
            word.takenBack++
            word.shown = if (word.reader.length == 0) "" else word.reader.shown()
        } while (word.shown == before && word.reader.length > 0)
        editor.rewrite(word.shown)
        if (word.reader.length == 0) session = null
        onChange()
        askNext()
        return length - word.reader.length
    }

    private fun show(word: Session) {
        if (word !== current()) return
        val shown = word.reader.shown()
        if (shown == word.shown) return
        editor.rewrite(shown)
        word.shown = shown
    }

    /** The user has taken a correction of [word] back: it is what they mean when the keys say so. */
    override fun trust(word: String) { trusted += word.lowercase() }

    private val trusted = HashSet<String>()

    /** The word is not to be read any further: it has been replaced, or goes on with something that is no letter. */
    override fun letGo() {
        session = null
        last = null
        settle()
    }

    /** For a digit or another character that belongs to the word: this is no word but a name or an address, so it gets its own letters back. */
    override fun giveBack() {
        current()?.let { if (it.shown != it.reader.typed) editor.rewrite(it.reader.typed) }
        letGo()
    }

    // --- When it ends -----------------------------------------------------------------------------------

    /** How a word came out: [text] has to stand there now, [shown] stands there, and [typed] is what the keys said. */
    class Ending(
        val text: String, val shown: String, val typed: String, val candidates: List<PressReader.Word>,
        /** The words that were expected here before the first press. */
        val expected: List<String>,
        /** How long this user usually takes from press to press, in milliseconds. */
        val usualGap: Int,
        val presses: List<Press>,
        /** Whether the last word on it is still to come, in [WordReader.onSettled]. */
        val isOpen: Boolean = false,
        /** The text in front of the word, for when it is no longer the last one; null if it is. */
        val context: String? = null,
    )

    /** The word at the cursor ends here, by the press [space] if it was the space bar; null if it is not read here. */
    override fun finish(space: Press?): Ending? {
        settle()
        last = null
        val word = current() ?: return null
        val candidates = word.reader.finished(CHOICES)
        val expected = word.place.expectation(word.isCapital)?.let { all ->
            all.likeliest(0, all.lexicon.size, EXPECTED).map { word.place.asked(all.lexicon.written[it], word.isCapital) }
        }
        join(word, candidates.first())?.let { return it }
        val end = Ending(candidates.first().text, word.shown, word.reader.typed, candidates, expected.orEmpty(), pace.usualMillis, word.reader.presses())
        word.gaps.forEach(pace::learn)
        session = null
        finished = Finished(word, end.text, candidates.first().surprise, space, keys!!)
        last = finished
        // Now, before the next word is asked about: going back in the text would cost the model a lot.
        if (!isAsking) ask(word.place, unknown(word.place, inReach(candidates.take(SURE)), word.isCapital))
        return end
    }

    /**
     * Makes one word of the last one and [word], if the space between them was more likely a slip of the finger: the
     * letters above the bar are easily missed. [alone] is what [word] is by itself. The two are weighed as they
     * would be if they were typed for the first time, each in its place.
     */
    private fun join(word: Session, alone: PressReader.Word): Ending? {
        val first = word.after ?: return null
        val space = first.space ?: return null
        val words = vocabulary ?: return null
        val presses = first.session.reader.presses() + space + word.reader.presses()
        val typed = String(CharArray(presses.size) { presses[it].char })
        if (presses.size > LONGEST || presses.any { it.isSure } || typed.lowercase() in trusted) return null
        val expectation = first.session.place.expectation(first.session.isCapital) ?: return null
        val together = PressReader(words.lexicon, costs).apply { begin(expectation, first.keys); presses.forEach(::add) }.joined() ?: return null
        if (together.surprise >= first.surprise + alone.surprise) return null
        if (!editor.join("${first.text} ${word.shown}", together.text)) return null
        session = null
        val apart = PressReader.Word("${first.text} ${alone.text}", first.surprise + alone.surprise, 0f, NOT_ONE)
        return Ending(together.text, together.text, typed, listOf(together, apart), emptyList(), pace.usualMillis, presses)
    }

    /** Called when the last word has been improved after its end, with what it was and what it is. */
    override var onImproved: (typed: String, before: String, after: String) -> Unit = { _, _, _ -> }

    private fun improve(word: Finished) {
        val first = word.session.reader.finished(1).first()
        val better = first.text
        word.surprise = first.surprise
        if (better == word.text) return
        if (editor.replaceFinished(word.text, better)) {
            onImproved(word.session.reader.typed, word.text, better)
            word.text = better
        } else {
            finished = null
        }
    }

    /** The next key is pressed: the last word stays as it is. */
    override fun settle() { finished = null }

    override var onSettled: (Ending) -> Unit = {}

    // --- What the model is asked -----------------------------------------------------------------------

    /**
     * The leading words the model has not looked at yet. It is kept busy with them for as long as there are any
     * that may still win: whatever it thinks little of makes room for the next one, and that way it would go
     * through the whole dictionary.
     */
    private fun askNext() {
        if (isAsking) return
        val word = current()
        if (word != null) {
            ask(word.place, unknown(word.place, inReach(word.reader.finished(CHOICES)) + inReach(word.reader.likely(CHOICES)), word.isCapital))
        } else {
            val here = place ?: return
            val expectation = here.expectation(here.beginsSentence) ?: return
            val best = expectation.likeliest(0, expectation.lexicon.size, CHOICES)
            val leading = best.filter { expectation.of(it) > expectation.of(best[0]) - REACH }.map { expectation.lexicon.written[it] }
            ask(here, unknown(here, leading, here.beginsSentence))
        }
    }

    private fun inReach(words: List<PressReader.Word>): List<String> =
        words.takeWhile { it.surprise < words[0].surprise + REACH }.map { it.text }

    private fun unknown(place: Place, words: List<String>, isCapital: Boolean): List<String> =
        words.map { place.asked(it, isCapital) }.distinct().filter { it !in place.scores }
            .take(minOf(AT_ONCE, MOST - place.scores.size).coerceAtLeast(0))

    private fun ask(place: Place, words: List<String>) {
        if (words.isEmpty()) return
        isAsking = true
        scope.launch {
            val scores = try { model.score(place.context, words) } finally { isAsking = false }
            if (scores == null || scores.size != words.size) return@launch
            place.learn(words, scores)
            finished?.takeIf { it.session.place === place }?.let { it.session.reader.reread(); improve(it) }
            session?.takeIf { it.place === place }?.let { it.reader.reread(); show(it) }
            onChange()
            askNext()
        }
    }

    // --- What to offer ---------------------------------------------------------------------------------

    /** Words to choose from, the likeliest first: for the word being typed, or for the next one. */
    override fun offers(count: Int): List<String> {
        val word = current()
        if (word != null) {
            val words = (word.reader.finished(count) + word.reader.likely(count)).sortedBy { it.surprise }.map { it.text }.distinct()
            // What the keys said comes first where it is not what stands there, for whoever meant it.
            return (listOf(word.reader.typed).filter { it != word.shown } + words).distinct().take(count)
        }
        if (editor.word.isNotEmpty()) return emptyList()
        val here = place ?: return emptyList()
        val expectation = here.expectation(here.beginsSentence) ?: return emptyList()
        return expectation.likeliest(0, expectation.lexicon.size, count)
            .map { here.asked(expectation.lexicon.written[it], here.beginsSentence) }.distinct()
    }

    private companion object {
        const val SENTENCE_ENDS = ".!?…"

        /** So many words of each kind are kept in view. */
        const val CHOICES = 8

        /** As the place in the lexicon of something that is more than one word. */
        const val NOT_ONE = -2

        /** Two words with more presses than that are no word that was torn apart. */
        const val LONGEST = 24

        /** So many are remembered as what was expected. */
        const val EXPECTED = 6

        /** The model may be off by so much when it goes by how a word begins. A word further behind stays there. */
        const val REACH = 6f

        /** The model looks at so many at once. */
        const val AT_ONCE = 8

        /** And at so many in one place altogether. */
        const val MOST = 72

        /** The word at the end is one of the first few, or nothing the model says will make it one. */
        const val SURE = 4
    }
}
