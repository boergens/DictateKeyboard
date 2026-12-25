package dev.patrickgold.florisboard.ime.nlp.llm

import android.content.Context
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import dev.patrickgold.florisboard.BuildConfig
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.ime.editor.EditorContent
import dev.patrickgold.florisboard.ime.nlp.SuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.SuggestionProvider
import dev.patrickgold.florisboard.ime.nlp.WordSuggestionCandidate
import dev.patrickgold.florisboard.ime.nlp.latin.AutoCorrectStrength
import dev.patrickgold.florisboard.ime.nlp.latin.CandidatePool
import java.util.Locale
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Lets a language model improve on what the word engine suggests.
 *
 * The engine always comes first and never waits: its suggestions are in the strip before the model is even
 * asked, and they stay there when no answer comes. What the model adds:
 *
 *  - the next word, guessed from everything written so far and in any of the user's languages, and with it
 *    the completions of a word that has been begun ([predict], [withForecast]);
 *  - which of the words that a typed one may have been meant to be fits the sentence ([consider], [decide]).
 *
 * One word is under consideration at a time, the [Case]. Its [Question] is put together as soon as the last
 * letter arrives, but asked only once the typing pauses or the word ends, for the half-typed words in
 * between are none.
 */
class LanguageModelAssistant(private val context: Context) {
    /** What the model says about the word that just ended. No [replacement] means that it stays as it is. */
    class Decision(val replacement: SuggestionCandidate?)

    internal class Question(
        val word: String,
        val context: String,
        val pool: CandidatePool.Pool,
        val provider: SuggestionProvider,
    ) {
        private var answer: Deferred<Bundle?>? = null

        /** Asked once, however many are waiting for the answer. */
        @Synchronized
        fun ask(): Deferred<Bundle?> = answer
            ?: LanguageModelClient.judge(context, pool.words, pool.evidence, WEIGHT, pool.typed).also { answer = it }
    }

    /**
     * The word being typed, from the very keystroke on: a space may follow so quickly that its question is
     * still being put together, and has to know that there will be one. None at all means it needs no judge.
     */
    class Case internal constructor(internal val word: String) {
        private val question = CompletableDeferred<Question?>()

        internal fun open(question: Question?) { this.question.complete(question) }

        /** Nothing more will come of it. To be called in any case, or a space would wait in vain. */
        fun close() { question.complete(null) }

        internal suspend fun question(): Question? = question.await()
    }

    private class Forecast(val context: String, val words: List<String>)

    private val prefs by FlorisPreferenceStore
    private val window = ContextWindow()

    @Volatile private var case: Case? = null
    @Volatile private var forecast: Forecast? = null

    val isReady: Boolean get() = LanguageModelClient.isReady

    /** How the last call of [decide] went, for the [DecisionLog]. */
    private class Trace(val word: String, val asked: Question?, val verdict: LanguageModelClient.Verdict?, val outcome: LoggedWord.Outcome, val millis: Int)
    private var trace: Trace? = null

    /** The keyboard has opened on a field the model may help with, or on one it must not see ([allowed]). */
    fun onKeyboardShown(allowed: Boolean, languages: List<Locale>) {
        if (allowed && prefs.suggestion.enabled.get() && prefs.suggestion.languageModel.get()) {
            val hint = if (prefs.suggestion.readByModelAlone.get()) LanguageModels.hint(prefs.suggestion.writerNote.get()) else {
                LanguageModels.hint(languages.map { it.getDisplayLanguage(Locale.ENGLISH) }.distinct())
            }
            LanguageModelClient.attach(context, LanguageModels.setups(context, prefs.suggestion.languageModelChoice.get(), hint))
        } else {
            onKeyboardHidden()
        }
    }

    /** Kept for a while, because one keyboard is often followed by another, and then given back. */
    fun onKeyboardHidden() {
        case = null
        forecast = null
        LanguageModelClient.detach(KEEP_MILLIS)
    }

    // --- The next word ---------------------------------------------------------------------------------

    /** The engine's guesses [baseline] behind those of the model, or null if it has none. */
    suspend fun predict(content: EditorContent, baseline: List<SuggestionCandidate>, provider: SuggestionProvider): List<SuggestionCandidate>? {
        val text = window.of(content.textBeforeSelection)
        val words = LanguageModelClient.predict(text, FORECAST_SIZE)
        if (words.isEmpty()) return null
        forecast = Forecast(text, words)
        return merge(words.take(OFFERS).map { offer(it, provider) }, baseline)
    }

    /**
     * [baseline] with the words that were expected here and begin like the one being typed in front. That
     * costs nothing: they were guessed when the last word ended.
     */
    fun withForecast(content: EditorContent, baseline: List<SuggestionCandidate>, provider: SuggestionProvider): List<SuggestionCandidate> {
        val typed = content.composingText
        val expected = forecast ?: return baseline
        if (typed.isEmpty() || expected.context != window.of(content.textBeforeSelection.removeSuffix(typed))) return baseline
        val capitalized = typed.first().isUpperCase()
        val words = expected.words
            .filter { it.length > typed.length && it.startsWith(typed, ignoreCase = true) }
            .map { if (capitalized) it.replaceFirstChar { c -> c.uppercaseChar() } else it }
            .take(COMPLETIONS)
        if (words.isEmpty()) return baseline
        // What Space is about to take stays in front, with the typed word beside it.
        val settled = baseline.indexOfLast { it.isEligibleForAutoCommit } + 1
        return baseline.take(settled) + merge(words.map { offer(it, provider) }, baseline.drop(settled))
    }

    // --- The word being typed --------------------------------------------------------------------------

    /** [word] stands in the text as of this keystroke; null if there is none, or [mayHelp] is not given. */
    fun expect(word: String, mayHelp: Boolean): Case? =
        (if (mayHelp && word.isNotEmpty()) Case(word) else null).also { case = it }

    /** Completes [case] with what the word may have been meant to be, [pool], if that is a question at all. */
    internal fun prepare(case: Case, content: EditorContent, pool: CandidatePool.Pool?, provider: SuggestionProvider) =
        case.open(pool?.let { Question(case.word, window.of(content.textBeforeSelection.removeSuffix(case.word)), it, provider) })

    /** Waits until the typing pauses and returns [baseline] rearranged by the verdict; null if it is to stay as it is. */
    suspend fun consider(case: Case, baseline: List<SuggestionCandidate>, provider: SuggestionProvider): List<SuggestionCandidate>? {
        val word = case.word
        val next = case.question() ?: return null
        delay(PAUSE_MILLIS)
        val verdict = LanguageModelClient.verdictOf(next.ask().await()) ?: return null
        val rest = baseline.map { if (it is WordSuggestionCandidate) it.copy(isEligibleForAutoCommit = false) else it }
        if (verdict.best == next.pool.typed) return rest
        val typed = WordSuggestionCandidate(text = word, confidence = 1.0, sourceProvider = provider)
        return merge(listOf(typed, replacement(next, verdict)), rest)
    }

    /**
     * What to do with [word], which ends right now: null when the engine has to decide, because the model has
     * no opinion or would take too long. Waits for the answer, but no longer than a finger notices; on a word
     * nobody doubts there is nothing to wait for.
     */
    fun decide(word: String): Decision? {
        trace = null
        val current = case?.takeIf { it.word == word } ?: return null
        case = null
        if (!isReady || !prefs.suggestion.autoCorrect.get()) return null
        val started = SystemClock.uptimeMillis()
        var asked: Question? = null
        val verdict = runBlocking {
            withTimeoutOrNull(WAIT_MILLIS) {
                asked = current.question()
                asked?.let { LanguageModelClient.verdictOf(it.ask().await()) ?: NONE } ?: NOT_ASKED
            }
        }
        if (BuildConfig.DEBUG) {
            Log.d(TAG, "$word: ${verdict?.let { v -> asked?.pool?.words?.getOrNull(v.best) + " " + v.lead } ?: "too late"} after ${SystemClock.uptimeMillis() - started} ms")
        }
        val millis = (SystemClock.uptimeMillis() - started).toInt()
        if (verdict == NOT_ASKED) {
            trace = Trace(word, null, null, LoggedWord.Outcome.NO_DOUBT, millis)
            return null
        }
        if (verdict == null || verdict == NONE) {
            trace = Trace(word, asked, null, LoggedWord.Outcome.TOO_LATE, millis)
            LanguageModelClient.countTooLate()
            return null
        }
        val replacement = replacement(asked!!, verdict).takeIf { it.isEligibleForAutoCommit }
        trace = Trace(word, asked, verdict, if (replacement == null) LoggedWord.Outcome.KEPT else LoggedWord.Outcome.CHANGED, millis)
        if (replacement != null) LanguageModelClient.countCorrection()
        return Decision(replacement)
    }

    /**
     * The entry for the log about [word], which has just been decided on and became [result]. [before] is the
     * text in front of it, [taps] how it was typed, [engine] what the engine would have written.
     */
    internal fun entry(word: String, result: String, before: String, taps: List<LoggedTap>, engine: String?, position: Int?): LoggedWord {
        val told = trace?.takeIf { it.word == word && position == null }
        val read = window.of(before)
        val pool = told?.asked?.pool
        return LoggedWord(
            time = System.currentTimeMillis(),
            typed = word,
            result = result,
            outcome = when {
                position != null -> LoggedWord.Outcome.PICKED
                // What the model is not asked about the engine may still change.
                told == null || (told.outcome == LoggedWord.Outcome.NO_DOUBT && word != result) -> LoggedWord.Outcome.ENGINE
                else -> told.outcome
            },
            taps = taps,
            before = read.takeLast(LOGGED_CONTEXT).let { if (it.length < read.length) "…$it" else it },
            choices = pool?.words.orEmpty().mapIndexed { i, choice ->
                LoggedChoice(choice, pool!!.evidence[i], told!!.verdict?.scores?.getOrNull(i)?.takeUnless { it.isNaN() })
            },
            lead = told?.verdict?.lead,
            neededLead = pool?.let { leadFor(prefs.correction.autoCorrectStrength.get(), it.isKnown) },
            waitedMillis = told?.millis,
            engine = engine,
            model = (LanguageModelClient.state.value as? LanguageModelClient.State.Ready)?.setup?.let { "${it.name} on the ${it.processor.label}" },
            expected = forecast?.takeIf { it.context == read }?.words.orEmpty(),
            position = position?.takeIf { it > 0 },
        )
    }

    /** The model's favourite, marked to be taken by Space if it is far enough ahead of what was typed. */
    private fun replacement(question: Question, verdict: LanguageModelClient.Verdict): SuggestionCandidate {
        val sure = verdict.best != question.pool.typed &&
            verdict.lead >= leadFor(prefs.correction.autoCorrectStrength.get(), question.pool.isKnown)
        return WordSuggestionCandidate(
            text = question.pool.words[verdict.best],
            confidence = 0.9,
            isEligibleForAutoCommit = sure && prefs.suggestion.autoCorrect.get(),
            sourceProvider = question.provider,
        )
    }

    private fun offer(word: String, provider: SuggestionProvider) =
        WordSuggestionCandidate(text = word, confidence = 0.5, sourceProvider = provider)

    /** [first] in front of [second], which gives up what is in both. */
    private fun merge(first: List<SuggestionCandidate>, second: List<SuggestionCandidate>): List<SuggestionCandidate> {
        val taken = first.mapTo(HashSet()) { it.text.toString() }
        return first + second.filter { it.text.toString() !in taken }
    }

    companion object {
        private const val TAG = "LanguageModelAssistant"

        /** The word needed no judge, and there was no answer. */
        private val NOT_ASKED = LanguageModelClient.Verdict(-1, 0f)
        private val NONE = LanguageModelClient.Verdict(-2, 0f)

        /** What the model's opinion counts against that of the fingers (tools/llm-eval). */
        const val WEIGHT = 0.6f

        /**
         * How far ahead, in the same units, a word has to be to replace the typed one without being asked.
         * [isKnown]: the typed one is a word as well, and the question is only which of the words on its keys
         * was meant. That is decided by the sentence alone, so less of a lead will do.
         *
         * Measured with Gemma 4 E2B on 3,213 typed words (tools/llm-eval/tune.py), capitals included:
         *
         * ```
         *                 wrong words put right   right words changed
         * engine alone                   33.1 %                0.09 %
         * 8 / 5                          51.0 %                0.09 %
         * 6 / 4                          57.3 %                0.09 %
         * 4 / 2                          63.6 %                0.75 %
         * ```
         */
        fun leadFor(strength: AutoCorrectStrength, isKnown: Boolean): Float = when (strength) {
            AutoCorrectStrength.CAUTIOUS -> if (isKnown) 5f else 8f
            AutoCorrectStrength.BALANCED -> if (isKnown) 4f else 6f
            AutoCorrectStrength.AGGRESSIVE -> if (isKnown) 2f else 4f
        }

        /** The typing has paused: longer than from key to key, shorter than one looks up. */
        private const val PAUSE_MILLIS = 150L

        /** The longest a space may take. */
        private const val WAIT_MILLIS = 100L

        /** How long the model is kept after the keyboard has closed. */
        private const val KEEP_MILLIS = 60_000L

        private const val FORECAST_SIZE = 6
        private const val LOGGED_CONTEXT = 80
        private const val OFFERS = 5
        private const val COMPLETIONS = 2
    }
}
