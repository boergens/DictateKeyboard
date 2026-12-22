package dev.patrickgold.florisboard.ime.nlp.latin

/**
 * Everything a typed word may have been meant to be, in any of the user's languages at once, with what the
 * fingers say about each — for a language model to choose from, which knows more about the sentence than
 * any of these lists.
 *
 * Kept free of Android and of the provider's caches, because tools/llm-eval measures exactly this code
 * (LlmCandidateExportTest): the numbers behind [EVIDENCE_UNKNOWN] and its neighbours are only worth
 * something for the pool they were measured on.
 */
internal object CandidatePool {
    /** What the pool needs of a language: its words by their lowercase key, and those keys sorted. */
    class Language(
        val freq: Map<String, Int>,
        val canonical: Map<String, String>,
        val index: TouchBeamDecoder.PrefixIndex,
    ) {
        /**
         * The words that plain letter keys cannot type — `schön`, `I'm`, `mañana` — by what comes out when
         * one tries. Only those: for all others the key is the word.
         */
        val byPlainKeys: Map<String, List<String>> = HashMap<String, MutableList<String>>().also { out ->
            for (key in freq.keys) {
                val plain = plain(key)
                if (plain != key && plain.isNotEmpty()) out.getOrPut(plain) { ArrayList(1) }.add(key)
            }
        }

        fun typedAs(keys: String): List<String> = listOfNotNull(keys.takeIf { it in freq }) + byPlainKeys[keys].orEmpty()
    }

    /**
     * [words] to choose from, with the [evidence] for each in nats; [typed] is where among them the word is
     * that stands in the text now. [isKnown] says whether that is a word at all.
     */
    class Pool(val words: List<String>, val evidence: FloatArray, val typed: Int, val isKnown: Boolean)

    /** As many as are worth asking about; the rest have neither the fingers nor the dictionary for them. */
    private const val SIZE = 24

    /** The typed word is in no dictionary and not the user's own. */
    private const val EVIDENCE_UNKNOWN = -6f

    /** The same keys mean another word: `schon` and `schön`, `im` and `I'm`, `brot` and `Brot`. */
    private const val EVIDENCE_SAME_KEYS = -0.7f

    // Where the taps say nothing: one letter dropped or doubled, two swapped, or one wrong altogether.
    private const val EVIDENCE_LENGTH = -5f
    private const val EVIDENCE_SWAPPED = -4.5f
    private const val EVIDENCE_LETTER = -7f

    private val LETTERS = (('a'..'z') + "äöüßñáéíóúàèçê'".toList()).toSet()

    /** What [word] looks like typed on plain letter keys: small, without accents, ß or apostrophe. */
    fun plain(word: String): String =
        DictFold.foldAccents(word.lowercase().replace("ß", "ss")).filter { it != '\'' && it != '’' }

    /**
     * The pool for [typed], or null when there is nothing to choose: a word that is known and whose keys mean
     * nothing else is left alone without asking anybody. So is anything with a capital inside it, which was
     * put there on purpose.
     *
     * [points] are the taps, null when they are not known; [own] are the user's own words by lowercase key.
     */
    fun of(
        typed: String,
        points: FloatArray?,
        layout: KeyProximityInfo.Layout?,
        languages: List<Language>,
        own: Map<String, String> = emptyMap(),
    ): Pool? {
        if (typed.isEmpty() || typed.drop(1).any { it.isUpperCase() } || typed.none { it.isLetter() }) return null
        val key = typed.lowercase()
        val capitalized = typed.first().isUpperCase()
        fun written(word: String) = if (capitalized) word.replaceFirstChar { it.uppercaseChar() } else word

        val isKnown = key in own || languages.any { key in it.freq }
        // word → evidence, and what its frequency adds when the pool has to be cut
        val found = LinkedHashMap<String, Pair<Float, Float>>()
        fun add(word: String, freq: Int, evidence: Float) {
            val shown = written(word)
            if (shown == typed) return
            val prior = TouchScoring.lmPrior(freq).toFloat()
            val old = found[shown]
            if (old == null || old.first + old.second < evidence + prior) found[shown] = evidence to prior
        }

        for (language in languages) {
            for (word in language.typedAs(key)) {
                add(language.canonical[word] ?: word, language.freq.getValue(word), EVIDENCE_SAME_KEYS)
            }
        }
        // A word like any other raises only the question which of the words on its keys it is. So does something
        // too short to look for slips in, where nearly everything is one letter away from everything.
        if (!isKnown && typed.length >= 3) {
            for (language in languages) {
                if (points != null && layout != null) {
                    for (reading in TouchBeamDecoder.decode(points, key, language.index, layout, BEAM_WIDTH)) {
                        if (reading.word == key) continue
                        val freq = language.freq[reading.word] ?: continue
                        val evidence = -reading.cost / (2 * TouchScoring.TOUCH_SIGMA2).toFloat()
                        add(language.canonical[reading.word] ?: reading.word, freq, evidence)
                    }
                }
            }
            val letters = key.toSet()
            for (edit in EditDistance.edits1(key, LETTERS)) {
                val evidence = when {
                    edit.length != key.length -> EVIDENCE_LENGTH
                    edit.toSet() == letters -> EVIDENCE_SWAPPED
                    else -> EVIDENCE_LETTER
                }
                own[edit]?.let { add(it, OWN_FREQUENCY, evidence) }
                for (language in languages) {
                    for (word in language.typedAs(edit)) {
                        add(language.canonical[word] ?: word, language.freq.getValue(word), evidence)
                    }
                }
            }
        }
        if (found.isEmpty()) return null
        val best = found.entries.sortedByDescending { it.value.first + it.value.second }.take(SIZE - 1)
        return Pool(
            words = listOf(typed) + best.map { it.key },
            evidence = FloatArray(best.size + 1) { if (it == 0) (if (isKnown) 0f else EVIDENCE_UNKNOWN) else best[it - 1].value.first },
            typed = 0,
            isKnown = isKnown,
        )
    }

    private const val BEAM_WIDTH = 12

    /** The user's own words count as common ones, as they do in the strip. */
    private const val OWN_FREQUENCY = 212
}
