package dev.patrickgold.florisboard.ime.nlp.reading

import android.content.Context
import android.util.Log
import dev.patrickgold.florisboard.app.FlorisPreferenceStore
import dev.patrickgold.florisboard.editorInstance
import dev.patrickgold.florisboard.ime.editor.EditorContent
import dev.patrickgold.florisboard.ime.nlp.latin.KeyProximityInfo
import dev.patrickgold.florisboard.ime.nlp.latin.LatinLanguageProvider
import dev.patrickgold.florisboard.ime.nlp.latin.TouchTrace
import dev.patrickgold.florisboard.ime.nlp.llm.ContextWindow
import dev.patrickgold.florisboard.ime.nlp.llm.Decoded
import dev.patrickgold.florisboard.ime.nlp.llm.LanguageModelClient
import dev.patrickgold.florisboard.ime.nlp.llm.Processor
import dev.patrickgold.florisboard.ime.nlp.llm.VocabularyFiles
import dev.patrickgold.florisboard.ime.nlp.recording.TypingRecorder
import dev.patrickgold.florisboard.ime.text.composing.Appender
import dev.patrickgold.florisboard.subtypeManager
import java.io.File
import kotlin.math.abs
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Connects the [LiveReader] with the text field, the dictionaries and the language model. Everything is to be
 * called on the main thread.
 */
class ReadingAssistant(private val context: Context) {
    private val prefs by FlorisPreferenceStore
    private val editorInstance by context.editorInstance()
    private val subtypeManager by context.subtypeManager()
    private val scope = MainScope()
    private val window = ContextWindow()

    /** Whether the model knows the vocabulary the reader has. Not after its process has ended. */
    private var isPrepared = false
    private var preparing: Job? = null

    private val editor = object : LiveReader.Editor {
        override val word: String get() = editorInstance.activeContent.composingText
        override fun append(letter: String) { editorInstance.commitChar(letter) }
        override fun rewrite(text: String) { editorInstance.rewriteWord(text) }
        override fun join(words: String, text: String) = editorInstance.rewriteWords(words, text)
        override fun replaceFinished(word: String, better: String) = editorInstance.rewriteFinishedWord(word, better)
    }

    /** What was written before in the same app. */
    private val conversations = Conversations().apply {
        // On the disk only where all that is typed is recorded anyway.
        store = object : Conversations.Store {
            override val isOpen: Boolean get() = TypingRecorder.isOn
            override fun write(text: String) = TypingRecorder.keep(CONVERSATIONS, text)
        }
    }
    private fun before(text: String): String =
        if (prefs.suggestion.rememberConversation.get()) conversations.before(editorInstance.activeInfo.packageName, text, most) else ""
    private val most: Int get() =
        if ((LanguageModelClient.state.value as? LanguageModelClient.State.Ready)?.setup?.processor == Processor.NPU) Conversations.MOST else Conversations.MOST_ON_CPU

    private val byModel = StreamReader(
        editor = object : StreamReader.Editor {
            override val text: String? get() = editorInstance.activeContent.takeIf { it.selection.isCursorMode }?.textBeforeSelection
            override fun append(text: String) { if (text == " ") editorInstance.commitText(text) else editorInstance.commitChar(text) }
            override fun replace(old: String, new: String): Boolean {
                // Only what is different, back to where that word begins: the less is touched, the less there is to see.
                val same = (old.commonPrefixWith(new).lastIndexOf(' ') + 1).takeIf { it < old.length } ?: (old.trimEnd().lastIndexOf(' ') + 1)
                return old == new || editorInstance.rewriteWords(old.substring(same), new.substring(same))
            }
        },
        model = object : StreamReader.Model {
            override fun before(context: String) = this@ReadingAssistant.before(context)
            override suspend fun read(before: String, context: String, gone: Int, presses: StreamReader.Evidence, isOver: Boolean): Decoded.Answer? {
                TypingRecorder.asked(presses.count, isOver, before, context)
                val answer = LanguageModelClient.read(before, context, gone, presses.letters, presses.spaces, presses.again, presses.meant, isOver)
                TypingRecorder.answered(presses.count, isOver, answer)
                return answer
            }
            override suspend fun predict(context: String, count: Int) = LanguageModelClient.predict(context, count, before(context))
        },
        scope = scope,
    )

    private val byDictionary = LiveReader(
        editor = editor,
        model = object : LiveReader.Model {
            override suspend fun expect(context: String): LiveReader.Model.Expected? {
                if (!isPrepared) return null
                return LanguageModelClient.expect(context)?.let { LiveReader.Model.Expected(it.pieces, it.atStart) }
            }
            override suspend fun score(context: String, words: List<String>): FloatArray? =
                if (isPrepared) LanguageModelClient.score(context, words) else null
        },
        scope = scope,
        background = Dispatchers.Default,
    )

    /** Whether the model reads by itself, without a dictionary. */
    private val isAlone: Boolean get() = prefs.suggestion.readByModelAlone.get()

    internal val reader: WordReader get() = if (isAlone) byModel else byDictionary

    /** Sets something up for whichever reader is at work. */
    internal fun onEach(what: WordReader.() -> Unit) { byModel.what(); byDictionary.what() }

    init {
        scope.launch {
            LanguageModelClient.state.collect { state -> if (state !is LanguageModelClient.State.Ready) isPrepared = false }
        }
        TypingRecorder.onDelete = conversations::forget
        scope.launch {
            editorInstance.activeContentFlow.collect { content ->
                val app = editorInstance.activeInfo.packageName
                if (app != null && TypingRecorder.mayRecord && prefs.suggestion.rememberConversation.get()) {
                    conversations.see(app, content.textBeforeSelection)
                } else {
                    conversations.leave()
                }
            }
        }
    }

    private var isRecalled = false

    /** Takes up what was written in the last weeks. To be called once it is known that it may be kept: else it counts as too old. */
    fun recall() {
        if (isRecalled) return
        isRecalled = true
        scope.launch { TypingRecorder.kept(CONVERSATIONS)?.let(conversations::recall) }
    }

    /** The speed is remembered from one day to the next. To be called now and then. */
    fun keepPace() {
        if (isAlone) return
        val usual = byDictionary.pace.usualMillis
        val known = prefs.suggestion.typingPace.get()
        if (abs(usual - known) > known / 50) scope.launch { prefs.suggestion.typingPace.set(usual) }
    }

    val isOn: Boolean get() = prefs.suggestion.liveReading.get() && prefs.suggestion.autoCorrect.get() && if (isAlone) LanguageModelClient.isReady else isPrepared

    /** Has the model look at the words of [provider], if it has not yet or if there are new ones. Takes its time. */
    fun prepare(provider: LatinLanguageProvider) {
        val setup = (LanguageModelClient.state.value as? LanguageModelClient.State.Ready)?.setup ?: return
        if (!prefs.suggestion.liveReading.get() || preparing?.isActive == true) return
        // The model knows its words, and only has to read what stands there.
        if (isAlone) return arrive(editorInstance.activeContent)
        preparing = scope.launch {
            try {
                val words = withContext(Dispatchers.Default) { provider.allWords(subtypeManager.activeSubtype) }
                if (words.dictionary.isEmpty()) return@launch
                val name = withContext(Dispatchers.Default) { "${words.dictionary.size}-${words.dictionary.hashCode()}-${words.own.hashCode()}-${setup.name.hashCode()}" }
                if (isPrepared && name == prepared) return@launch
                val vocabulary = build(words, setup.name) ?: return@launch
                if (prepared != name || byDictionary.vocabulary == null) byDictionary.vocabulary = vocabulary
                prepared = name
                if (!isPaceKnown) {
                    isPaceKnown = true
                    byDictionary.pace = Pace(prefs.suggestion.typingPace.get())
                }
                isPrepared = true
                arrive(editorInstance.activeContent)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "The words could not be prepared", e)
            }
        }
    }

    private var prepared = ""
    private var isPaceKnown = false

    private suspend fun build(words: LatinLanguageProvider.AllWords, model: String): Vocabulary? = withContext(Dispatchers.IO) {
        val folder = File(context.noBackupFilesDir, "llm-words").apply { mkdirs() }
        val own = words.own.filter { it !in words.dictionary }.sorted()
        val dictionary = words.dictionary.keys.sorted()
        fun save(kind: String, list: List<String>): File {
            val file = File(folder, "$kind-${list.size}-${list.hashCode()}")
            // The ones before it, with what the model made of them.
            folder.listFiles { _, name -> name.startsWith("$kind-") && !name.startsWith(file.name) }?.forEach { it.delete() }
            if (!file.exists()) {
                val half = File(folder, "half")
                half.writeText(list.joinToString("\n"))
                check(half.renameTo(file)) { "cannot write $file" }
            }
            return file
        }
        val files = listOf(save("dictionary", dictionary), save("own", own))
        val result = File(folder, "pieces")
        if (!LanguageModelClient.vocabulary(files.map { it.path }, model.hashCode().toString(), result.path)) return@withContext null
        val starts = VocabularyFiles.read(result)
        val listed = dictionary + own
        check(starts.all { it.size == listed.size }) { "${listed.size} words, but pieces for ${starts.map { it.size }}" }
        Vocabulary.of(words.dictionary, own.toSet(), listed, starts)
    }

    /** The text in front of a word that may begin at the cursor of [content], null if none may. */
    private fun placeIn(content: EditorContent): String? {
        if (content.composingText.isNotEmpty() || !content.selection.isCursorMode) return null
        val before = content.textBeforeSelection
        // Behind anything else a letter goes on with what is there: an address, a number, half a word. Not behind a comma and
        // the like, where only the space is missing.
        val isFree = before.isEmpty() || before.last().isWhitespace() || before.last() in OPENING || before.last() in PAUSES || content.phantomSpacePending
        if (!isFree || content.textAfterSelection.firstOrNull()?.isLetterOrDigit() == true) return null
        return window.of(before)
    }

    /** The cursor of [content] stands between two words: the model may think about the next one already. */
    fun arrive(content: EditorContent) {
        if (isOn) placeIn(content)?.let(reader::arrive)
    }

    /**
     * The key of [text] has been pressed and is the last one [TouchTrace] knows of. False if the letter is to be
     * written as it is. [mayBegin]: this field is one to read words in.
     */
    fun press(text: String, mayBegin: Boolean): Boolean {
        if (!isOn || text.length != 1) return false
        val char = text[0]
        if (char.lowercaseChar() !in 'a'..'z') {
            // Somebody who picks an accent spells the word themselves.
            reader.giveBack()
            return false
        }
        val layout = KeyProximityInfo.snapshot() ?: return false
        val point = TouchTrace.lastPoint() ?: return false
        val isPlain = editorInstance.determineComposer(subtypeManager.activeSubtype.composer) == Appender
        val place = if (mayBegin && isPlain) placeIn(editorInstance.activeContent) else null
        return reader.press(char, point[0], point[1], layout, place, TouchTrace.lastTime(), TouchTrace.lastContact())
    }

    /** Whether a stream of presses is being read, in which the space bar is a key like the others. */
    val isStreaming: Boolean get() = isAlone && isOn && byModel.isReading

    /** The space bar has been pressed and is a press like the others. False if it is to end a word instead. */
    fun pressSpace(): Boolean = isStreaming && byModel.space(spacePress() ?: Press(' '))

    /** The word at the cursor ends, [bySpace] or by another key that is still the last one pressed; null if it is not read here. */
    internal fun finish(bySpace: Boolean): LiveReader.Ending? = reader.finish(if (bySpace) spacePress() else null)

    /** Where the space bar was hit, null if that is not known. */
    private fun spacePress(): Press? {
        val (x, y) = TouchTrace.pendingPoint() ?: return null
        val bar = KeyProximityInfo.snapshot()?.boxes.orEmpty().filter { it.code == ' '.code }
            // A split keyboard has two.
            .minByOrNull { abs(it.left + it.width / 2 - x) } ?: return null
        return Press(' ', x, y, bar = bar.top + bar.height / 2, contact = TouchTrace.pendingContact())
    }

    private companion object {
        const val TAG = "ReadingAssistant"
        const val CONVERSATIONS = "conversations.json"
        const val PAUSES = ",;!?…"
        const val OPENING = "([{\"„“«‹¿¡-–—"
    }
}
