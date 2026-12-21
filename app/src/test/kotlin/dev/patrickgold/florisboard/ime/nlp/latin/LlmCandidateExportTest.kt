package dev.patrickgold.florisboard.ime.nlp.latin

import java.io.File
import kotlin.math.ln
import kotlin.random.Random
import kotlin.test.Test
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * Types whole sentences with simulated slips and writes down what the shipping engine makes of every word,
 * so that a language model can be measured against it on the same candidates (tools/llm-eval).
 *
 * Runs only when LLM_EVAL_DIR names a folder holding `sentences.tsv` (language, tab, sentence) and
 * `dicts/` with the word lists and bigram tables that are not bundled. The decisions come from
 * [CorrectionReaders] and [AutoCommitGate] themselves; the rules around them, which live in
 * [LatinLanguageProvider.suggest] behind Android classes, are repeated here in [engineDecision].
 */
class LlmCandidateExportTest {
    /** [cost]: the excess tap distance, or null where the taps say nothing. [kind]: how it was found. */
    @Serializable
    data class Candidate(val word: String, val freq: Int, val cost: Float?, val kind: String)

    @Serializable
    data class Reading(val known: Boolean, val strip: List<String>, val auto: String?, val candidates: List<Candidate>)

    @Serializable
    data class Item(
        val sentence: Int, val group: String, val seed: Int, val context: String, val truth: String,
        val clean: String, val typed: String, val slip: String, val readings: Map<String, Reading>,
    )

    private class Language(val code: String, stored: Map<String, Int>, bigramText: String) {
        val freq = HashMap<String, Int>()
        val canonical = HashMap<String, String>()
        init {
            for ((word, f) in stored) {
                val key = word.lowercase()
                if ((freq[key] ?: -1) < f) { freq[key] = f; canonical[key] = word }
            }
        }
        val words = freq.keys.sorted().toTypedArray()
        val index = TouchBeamDecoder.PrefixIndex(words, IntArray(words.size) { freq.getValue(words[it]) })
        val alphabet = words.flatMapTo(HashSet()) { it.asIterable() }
        val bigrams = NgramIndex.parse(bigramText)
        /** What a word looks like typed on plain letter keys: no accents, no ß, no apostrophe. */
        val byPlainKeys = words.groupBy { plain(it) }
        fun form(key: String) = canonical[key] ?: key
    }

    @Test
    fun exportCandidates() {
        val folder = System.getenv("LLM_EVAL_DIR")?.let(::File)
        assumeTrue(folder != null, "LLM_EVAL_DIR is not set")
        val dicts = File(folder, "dicts")
        val languages = listOf(
            Language("en", EvalKeyboard.parseDict(EvalKeyboard.dictFile("en.json").readText()), EvalKeyboard.dictFile("en_bigrams.txt").readText()),
            Language("de", EvalKeyboard.parseDict(EvalKeyboard.dictFile("de.json").readText()), File(dicts, "de_bigrams.txt").readText()),
            Language("es", EvalKeyboard.parseDict(File(dicts, "es.json").readText()), File(dicts, "es_bigrams.txt").readText()),
        )
        File(folder, "items.jsonl").bufferedWriter().use { out ->
            File(folder, "sentences.tsv").readLines().forEachIndexed { number, line ->
                val (group, sentence) = line.split('\t')
                val words = sentence.split(' ')
                for (seed in 0 until SEEDS) {
                    val rng = Random(number * 1000 + seed)
                    words.forEachIndexed { at, truth ->
                        val clean = plain(truth)
                        if (clean.isNotEmpty() && clean.all { it in EvalKeyboard.centres }) {
                            val (typed, taps, slip) = mistype(clean, rng)
                            val previous = words.getOrNull(at - 1)?.lowercase()
                            out.appendLine(Json.encodeToString(Item(
                                number, group, seed, words.take(at).joinToString(" "), truth, clean, typed, slip,
                                languages.associate { it.code to read(it, typed, taps, previous) },
                            )))
                        }
                    }
                }
            }
        }
    }

    private fun mistype(word: String, rng: Random): Triple<String, FloatArray, String> {
        val correct = Triple(word, EvalKeyboard.tapsFor(word), "")
        if (word.length < 3 || rng.nextDouble() >= SLIP_SHARE) return correct
        val kind = listOf("off-centre", "off-centre", "neighbour", "swapped", "dropped", "doubled").random(rng)
        val at = rng.nextInt(word.length)
        val typed = when (kind) {
            "off-centre" -> (1..20).firstNotNullOfOrNull { EvalKeyboard.noisySlip(word, rng, 0.62f) }
            "neighbour" -> EvalKeyboard.cleanNeighbourSlip(word, rng, 1)
            "swapped" -> EvalKeyboard.transposition(word, rng)
            "dropped" -> word.removeRange(at, at + 1).let { it to EvalKeyboard.tapsFor(it) }
            else -> (word.substring(0, at) + word[at] + word.substring(at)).let { it to EvalKeyboard.tapsFor(it) }
        } ?: return correct
        return if (typed.first == word) correct else Triple(typed.first, typed.second, kind)
    }

    private fun read(lang: Language, typed: String, taps: FloatArray, previous: String?): Reading {
        val context = { cand: String ->
            if (previous == null) 0.0 else CONTEXT_WEIGHT * ln(lang.bigrams.countOf("$previous $cand") + 1.0)
        }
        val known = typed in lang.freq
        val (strip, auto) = if (known || typed.length < 3) emptyList<String>() to null else engineDecision(lang, typed, taps, context)

        // Everything the word could have been, for a judge who knows more about the sentence than a bigram.
        val candidates = LinkedHashMap<String, Candidate>()
        fun add(key: String, cost: Float?, kind: String) {
            candidates.putIfAbsent(key, Candidate(lang.form(key), lang.freq[key] ?: return, cost, kind))
        }
        lang.byPlainKeys[typed].orEmpty().forEach { add(it, 0f, "same-keys") }
        TouchBeamDecoder.decode(taps, typed, lang.index, EvalKeyboard.layout, 12).forEach { add(it.word, it.cost, "touch") }
        for (edit in EditDistance.edits1(typed, PLAIN_LETTERS)) {
            lang.byPlainKeys[edit].orEmpty().forEach {
                add(it, null, if (edit.length != typed.length) "length" else if (edit.toSet() == typed.toSet()) "swapped" else "letter")
            }
        }
        return Reading(known, strip, auto, candidates.values.sortedByDescending { it.freq }.take(40))
    }

    /** What the strip offers and what Space would silently take, as [LatinLanguageProvider.suggest] has it. */
    private fun engineDecision(lang: Language, typed: String, taps: FloatArray, context: (String) -> Double): Pair<List<String>, String?> {
        // German: fur → für, before anything else, and silently when what was typed is no word.
        if (lang.code == "de") {
            val restored = lang.byPlainKeys[typed].orEmpty().filter { it.none { c -> c == '\'' } }
                .maxByOrNull { ln(lang.freq.getValue(it) + 1.0) + context(it) }
            if (restored != null) {
                return listOf(lang.form(restored)) to lang.form(restored).takeIf { lang.freq.getValue(restored) >= AutoCommitGate.MIN_FREQ }
            }
        }
        val offeredAnyway = lang.index.rangeOf(typed) != -1L
        val touch = CorrectionReaders.byTouch(
            taps, typed, typed, lang.freq, lang.alphabet, lang.index, EvalKeyboard.layout, CorrectionReaders.MAX_CORRECTIONS, context,
        )
        val text = CorrectionReaders.byString(
            typed, lang.freq, lang.alphabet, lang.index, ::keyDistance, context, allowDistance2 = touch == null,
        )
        // Contractions (dont → don't) are offered first but never taken silently.
        val contractions = lang.byPlainKeys[typed].orEmpty().filter { '\'' in it }
        val fixes = CorrectionReaders.merge(touch?.words.orEmpty(), text.words, CorrectionReaders.MAX_CORRECTIONS)
        val cost = touch?.topCost
        val allowed = when {
            cost != null -> AutoCommitGate.allows(cost, typed.length, AutoCorrectStrength.BALANCED)
            touch != null -> !offeredAnyway && contractions.isEmpty()
            else -> !offeredAnyway && contractions.isEmpty() && !text.distance1Empty
        }
        val lead = fixes.firstOrNull()?.takeIf { allowed && (lang.freq[it] ?: 0) >= AutoCommitGate.MIN_FREQ }
        return (contractions + fixes).distinct().take(3).map(lang::form) to lead?.let(lang::form)
    }

    private fun keyDistance(a: Char, b: Char): Float? {
        val (ax, ay) = EvalKeyboard.centres[a] ?: return null
        val (bx, by) = EvalKeyboard.centres[b] ?: return null
        return (ax - bx) * (ax - bx) + (ay - by) * (ay - by)
    }

    private companion object {
        const val SEEDS = 3
        const val SLIP_SHARE = 0.25
        const val CONTEXT_WEIGHT = 0.3 // LatinLanguageProvider.CONTEXT_WEIGHT, which is private
        val PLAIN_LETTERS = ('a'..'z').toSet()

        fun plain(word: String): String =
            DictFold.foldAccents(word.lowercase().replace("ß", "ss")).filter { it != '\'' && it != '’' }
    }
}
