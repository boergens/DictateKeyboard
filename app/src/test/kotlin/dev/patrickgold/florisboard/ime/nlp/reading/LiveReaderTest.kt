package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.EvalKeyboard
import java.util.Random
import kotlin.math.ln
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest

@OptIn(ExperimentalCoroutinesApi::class)
class LiveReaderTest {
    /** A page of text with the cursor at its end, and a record of what was done to it. */
    private class Page : LiveReader.Editor {
        var text = ""
        override val word get() = text.takeLastWhile { it.isLetter() || it == '\'' }
        override fun append(letter: String) { text += letter }
        override fun rewrite(text: String) { this.text = this.text.removeSuffix(word) + text }
        override fun join(words: String, text: String): Boolean {
            if (!this.text.endsWith(words)) return false
            this.text = this.text.removeSuffix(words) + text
            return true
        }
        override fun replaceFinished(word: String, better: String): Boolean {
            val end = text.takeLastWhile { !it.isLetter() }
            if (end.length != 1 || !text.removeSuffix(end).endsWith(word)) return false
            text = text.removeSuffix(end).removeSuffix(word) + better + end
            return true
        }
    }

    /** Knows a few words for a few places. Answers after a while, unless [isSilent]. */
    private class Oracle(val says: Map<String, Map<String, Double>>, var patience: () -> Long = { 50 }) : LiveReader.Model {
        var isSilent = false
        val scored = ArrayList<Pair<String, List<String>>>()
        private fun p(context: String, word: String): Double = says[context]?.get(word) ?: 1e-5

        override suspend fun expect(context: String): LiveReader.Model.Expected? {
            delay(patience())
            if (isSilent) return null
            // Every word is a piece of its own here.
            return LiveReader.Model.Expected(ByteArray(WORDS.size) { (-8 * ln(p(context, WORDS[it]))).coerceIn(0.0, 255.0).toInt().toByte() }, context.isEmpty())
        }

        override suspend fun score(context: String, words: List<String>): FloatArray? {
            scored += context to words
            delay(patience())
            return if (isSilent) null else FloatArray(words.size) { ln(p(context, words[it])).toFloat() }
        }
    }

    private class Desk(scope: TestScope, val oracle: Oracle) {
        val page = Page()
        val reader = LiveReader(page, oracle, scope.backgroundScope, StandardTestDispatcher(scope.testScheduler)).apply {
            vocabulary = Vocabulary.of(WORDS.associateWith { 200 }, emptySet(), WORDS, Array(3) { IntArray(WORDS.size) { i -> i } })
        }
        val context get() = page.text.trimEnd()

        /** Presses the key of [char], [towards] another one by a part of the way. */
        fun press(char: Char, towards: Char = char.lowercaseChar(), part: Float = 0f): Boolean {
            val (x, y) = EvalKeyboard.centres.getValue(char.lowercaseChar())
            val (toX, toY) = EvalKeyboard.centres.getValue(towards)
            val mayBegin = page.text.isEmpty() || page.text.last() == ' '
            return reader.press(char, x + (toX - x) * part, y + (toY - y) * part, EvalKeyboard.layout, context.takeIf { mayBegin })
        }
        fun type(word: String) = word.forEach { press(it) }
        /** Presses the space bar, whose middle is one row below the letters, so much [higher]. */
        fun space(x: Float = 5f, higher: Float = 0f): LiveReader.Ending? {
            val end = reader.finish(Press(' ', x, BAR - higher, bar = BAR))
            if (end != null && end.text != end.shown) page.rewrite(end.text)
            page.text += " "
            reader.arrive(context)
            return end
        }
    }

    private companion object {
        val BAR = EvalKeyboard.centres.getValue('n').second + EvalKeyboard.ROW_HEIGHT
        val WORDS = listOf("signal", "sig", "al", "into", "to", "time", "tim", "tin", "tine", "the", "then", "in", "on", "upon", "a", "Haus", "haus", "raus", "don't", "schon", "schön", "form", "from", "house")
        val STORY = mapOf(
            "once upon a" to mapOf("time" to 0.9, "tin" to 0.01, "house" to 0.02),
            "a letter" to mapOf("from" to 0.8, "form" to 0.001),
            "ein" to mapOf("Haus" to 0.5),
            "an important" to mapOf("signal" to 0.02, "sig" to 1e-5, "al" to 1e-6),
            "an important sig" to mapOf("al" to 1e-4),
            "he went" to mapOf("into" to 0.05, "in" to 0.1),
            "he went in" to mapOf("to" to 0.05),
            "das ist" to mapOf("schön" to 0.4, "schon" to 0.05),
        )
    }

    private fun desk(says: Map<String, Map<String, Double>> = STORY, test: suspend TestScope.(Desk) -> Unit) =
        runTest { test(Desk(this, Oracle(says))) }

    @Test
    fun `the letters so far are those of the word of least surprise`() = desk { desk ->
        desk.page.text = "once upon a "
        desk.reader.arrive("once upon a"); advanceTimeBy(500)
        desk.type("ti")
        // An "n", but close to the "m" of what is expected here.
        desk.press('n', towards = 'm', part = 0.4f)
        assertEquals("once upon a tim", desk.page.text)
        desk.press('r', towards = 'e', part = 0.4f)
        assertEquals("once upon a time", desk.page.text)
        assertEquals("tinr", desk.reader.typed)
        val end = desk.space()!!
        assertEquals(listOf("time", "time", "tinr"), listOf(end.text, end.shown, end.typed))
        assertEquals("once upon a time ", desk.page.text)
    }

    @Test
    fun `a later press changes what an earlier one was taken for`() = desk(mapOf("x" to mapOf("raus" to 0.3, "Haus" to 0.2))) { desk ->
        desk.page.text = "x "
        desk.reader.arrive("x"); advanceTimeBy(500)
        desk.type("in")
        assertEquals("x in", desk.page.text)
        desk.reader.takeBack(); desk.reader.takeBack()
        assertEquals("x ", desk.page.text)
        advanceTimeBy(500)
        // Halfway between "t" and "r", and only the rest of the word tells.
        desk.press('t', towards = 'r', part = 0.45f)
        desk.type("aus")
        assertEquals("x raus", desk.page.text)
    }

    @Test
    fun `an answer that comes late changes the word that is still being typed`() = desk { desk ->
        desk.page.text = "a letter "
        desk.oracle.patience = { 200 }
        desk.press('f'); desk.press('r', towards = 'e', part = 0.1f); desk.press('p', towards = 'o', part = 0.45f)
        val before = desk.page.text
        advanceTimeBy(1000)
        assertEquals("a letter fro", desk.page.text, "before the model spoke it was $before")
    }

    /** "tge" is an abbreviation somewhere, but nobody rattles it off. */
    @Test
    fun `what is typed fast is taken for a word one knows, and what is typed slowly as it is`() {
        val lexicon = Lexicon.of(mapOf("the" to 255, "then" to 240, "tee" to 180))
        fun read(haste: Float, says: Float): PressReader {
            val expectation = Expectation(lexicon, FloatArray(lexicon.size) { if (lexicon.written[it] == "the") says else -20f })
            return PressReader(lexicon).apply {
                begin(expectation, EvalKeyboard.layout)
                "tge".forEachIndexed { i, char -> EvalKeyboard.centres.getValue(char).let { (x, y) -> add(Press(char, x, y, haste = if (i == 0) 0f else haste)) } }
            }
        }
        // Just as surprising one way as the other, as far as the fingers and the sentence go.
        val usual = read(0f, says = 0f).finished(9)
        val tie = usual.first { it.text == "the" }.surprise - usual.first { it.text == "tge" }.surprise
        assertEquals("the", read(0.6f, says = tie).finished(3).first().text)
        assertEquals("tge", read(-0.6f, says = tie).finished(3).first().text)
        // It tips the scales, no more: a slow word is still corrected where there is no doubt.
        assertEquals("the", read(-0.6f, says = 0f).finished(3).first().text)
        assertEquals("the", read(0.6f, says = 0f).shown())
    }

    @Test
    fun `fast is what is fast for this user`() {
        val pace = Pace()
        repeat(600) { pace.learn(100) }
        assertEquals(100, pace.usualMillis.let { (it + 5) / 10 * 10 })
        assertEquals(0f, pace.haste(100), 0.05f)
        assertEquals(0.7f, pace.haste(40))
        assertTrue(pace.haste(190) < -0.6f)
        // Somebody was thinking, or it is not known.
        assertEquals(0f, pace.haste(3000))
        assertEquals(0f, pace.haste(0))
        repeat(50) { pace.learn(5000) }
        assertEquals(0f, pace.haste(100), 0.05f)
        assertEquals(pace.usualMillis, Pace(pace.usualMillis).usualMillis, "It is the same the next day")
    }

    @Test
    fun `the reader learns the pace from the presses of finished words`() = desk { desk ->
        var now = 1000L
        repeat(200) {
            desk.page.text = "x "
            for (char in "house") {
                val (x, y) = EvalKeyboard.centres.getValue(char)
                now += 100
                assertTrue(desk.reader.press(char, x, y, EvalKeyboard.layout, "x", now))
            }
            now += 5000
            desk.reader.finish()
        }
        assertTrue(desk.reader.pace.usualMillis in 98..105, "${desk.reader.pace.usualMillis}")
    }

    @Test
    fun `the last word may still change until the next key, and not after`() = runTest {
        for (isNextWordBegun in listOf(false, true)) {
            // The model expects one thing from the beginnings of words, and changes its mind when it looks closely.
            val oracle = object : LiveReader.Model {
                override suspend fun expect(context: String) = LiveReader.Model.Expected(
                    ByteArray(WORDS.size) { if (WORDS[it] == "form") 8 else if (WORDS[it] == "from") 40 else 90 }, false)
                override suspend fun score(context: String, words: List<String>): FloatArray {
                    delay(300)
                    return FloatArray(words.size) { if (words[it] == "from") -0.1f else -12f }
                }
            }
            val page = Page().apply { text = "a letter " }
            val reader = LiveReader(page, oracle, backgroundScope, StandardTestDispatcher(testScheduler)).apply {
                vocabulary = Vocabulary.of(WORDS.associateWith { 200 }, emptySet(), WORDS, Array(3) { IntArray(WORDS.size) { i -> i } })
            }
            var improved = ""
            reader.onImproved = { typed, before, after -> improved = "$typed $before $after" }
            reader.arrive("a letter"); runCurrent()
            for (char in "form") EvalKeyboard.centres.getValue(char).let { (x, y) -> reader.press(char, x, y, EvalKeyboard.layout, "a letter") }
            val end = reader.finish()!!
            assertEquals("form", end.text)
            page.text += " "
            if (isNextWordBegun) EvalKeyboard.centres.getValue('t').let { (x, y) -> reader.press('t', x, y, EvalKeyboard.layout, "a letter form") }
            advanceTimeBy(2000)
            assertEquals(if (isNextWordBegun) "a letter form t" else "a letter from ", page.text)
            assertEquals(if (isNextWordBegun) "" else "form form from", improved)
        }
    }

    @Test
    fun `a letter that was taken back and typed again is meant`() = desk { desk ->
        desk.page.text = "once upon a "
        desk.reader.arrive("once upon a"); advanceTimeBy(500)
        desk.type("ti")
        desk.press('n', towards = 'm', part = 0.4f)
        assertEquals("once upon a tim", desk.page.text)
        assertEquals(1, desk.reader.takeBack())
        assertEquals("once upon a ti", desk.page.text)
        desk.press('n', towards = 'm', part = 0.4f)
        assertEquals("once upon a tin", desk.page.text)
        assertEquals("tin", desk.space()!!.text)
    }

    @Test
    fun `a correction that was taken back is not made again`() = desk { desk ->
        desk.page.text = "once upon a "
        desk.reader.arrive("once upon a"); advanceTimeBy(500)
        desk.type("timw")
        assertEquals("time", desk.space()!!.text)
        desk.reader.trust("timw")
        desk.page.text = "once upon a "
        desk.type("timw")
        assertEquals("timw", desk.space()!!.text)
        assertEquals("once upon a timw ", desk.page.text)
    }

    @Test
    fun `taking presses back ends where the word began`() = desk { desk ->
        desk.page.text = "once upon a "
        desk.type("time")
        repeat(4) { assertEquals(1, desk.reader.takeBack()) }
        assertEquals("once upon a ", desk.page.text)
        assertEquals(0, desk.reader.takeBack(), "What stands before the word is not this one's to delete")
        assertEquals("once upon a ", desk.page.text)
    }

    @Test
    fun `accents, apostrophes and capitals come by themselves`() = desk { desk ->
        for ((context, keys, word) in listOf(Triple("das ist", "schon", "schön"), Triple("ein", "haus", "Haus"), Triple("we", "dont", "don't"))) {
            desk.page.text = "$context "
            desk.reader.arrive(context); advanceTimeBy(500)
            desk.type(keys)
            assertEquals(word, desk.space()!!.text)
        }
        desk.page.text = ""
        desk.type("The")
        assertEquals("The", desk.space()!!.text)
    }

    @Test
    fun `a word a text field takes for two is never made of one`() = desk { desk ->
        desk.reader.vocabulary = Vocabulary.of((WORDS + "ti-me").associateWith { 200 }, emptySet(), WORDS + "ti-me", Array(3) { IntArray(WORDS.size + 1) { i -> i } })
        desk.page.text = "x "
        desk.type("time")
        assertEquals("x time", desk.page.text)
        assertTrue(desk.reader.finish()!!.candidates.none { '-' in it.text })
    }

    private fun Desk.write(context: String) {
        page.text = "$context "
        reader.arrive(context)
    }

    @Test
    fun `a space that was a missed letter is taken for that letter`() = desk { desk ->
        desk.write("an important"); advanceTimeBy(500)
        desk.type("sig")
        // At the upper edge of the bar, right below the "n".
        assertEquals("sig", desk.space(x = EvalKeyboard.centres.getValue('n').first, higher = 0.5f)!!.text)
        assertEquals("an important sig ", desk.page.text)
        advanceTimeBy(300)
        desk.type("al")
        assertEquals("an important sig al", desk.page.text)
        val end = desk.space()!!
        assertEquals(listOf("signal", "signal", "sig al"), listOf(end.text, end.shown, end.typed))
        assertEquals("an important signal ", desk.page.text)
        assertEquals(6, end.presses.size)
        // Taken back once, it is not done again.
        desk.reader.trust("sig al")
        desk.write("an important"); advanceTimeBy(500)
        desk.type("sig"); desk.space(x = EvalKeyboard.centres.getValue('n').first, higher = 0.5f); desk.type("al")
        assertEquals("sig al", desk.space()!!.let { "sig " + it.text })
        assertEquals("an important sig al ", desk.page.text)
    }

    @Test
    fun `two good words stay two`() = desk { desk ->
        desk.write("he went"); advanceTimeBy(500)
        desk.type("in"); desk.space(); advanceTimeBy(300); desk.type("to"); desk.space()
        assertEquals("he went in to ", desk.page.text)
    }

    /** The next finger was down already, and the space was thought to be where that one is: a place no space can have. */
    @Test
    fun `a space in the wrong place does not outweigh all the words`() = desk { desk ->
        desk.write("he went"); advanceTimeBy(500)
        desk.type("in")
        val (x, y) = EvalKeyboard.centres.getValue('t')
        desk.reader.finish(Press(' ', x, y, bar = BAR)); desk.page.text += " "; desk.reader.arrive(desk.context)
        advanceTimeBy(300)
        desk.type("to")
        val end = desk.space()!!
        assertEquals("he went in to ", desk.page.text)
        assertTrue(end.candidates.all { it.surprise > 0 }, "${end.candidates}")
    }

    @Test
    fun `only what stands right behind a space is ever joined`() = desk { desk ->
        val x = EvalKeyboard.centres.getValue('n').first
        // Ended by a full stop.
        desk.write("an important"); advanceTimeBy(500)
        desk.type("sig"); desk.reader.finish(); desk.page.text += ". "
        desk.type("al"); desk.space()
        assertEquals("an important sig. al ", desk.page.text)
        // Something else has been written in between.
        desk.write("an important"); advanceTimeBy(500)
        desk.type("sig"); desk.space(x, 0.5f); desk.page.text = "an important sig x "
        desk.type("al"); desk.space()
        assertEquals("an important sig x al ", desk.page.text)
        // A capital begins something new.
        desk.write("an important"); advanceTimeBy(500)
        desk.type("sig"); desk.space(x, 0.5f); desk.type("Al"); desk.space()
        assertEquals("an important sig Al ", desk.page.text)
    }

    @Test
    fun `what no dictionary has stays as it was typed`() = desk { desk ->
        desk.page.text = "once upon a "
        desk.reader.arrive("once upon a"); advanceTimeBy(500)
        desk.type("xochitl")
        assertEquals("once upon a xochitl", desk.page.text)
        assertEquals("xochitl", desk.space()!!.text)
    }

    @Test
    fun `a capital inside a word or a digit gives the keys their say back`() = desk { desk ->
        desk.page.text = "once upon a "
        desk.reader.arrive("once upon a"); advanceTimeBy(500)
        desk.type("ti"); desk.press('n', towards = 'm', part = 0.4f); desk.press('E')
        assertEquals("once upon a tinE", desk.page.text)
        assertNull(desk.reader.typed)
        desk.page.text = "once upon a "
        desk.type("ti"); desk.press('n', towards = 'm', part = 0.4f)
        desk.reader.giveBack()
        assertEquals("once upon a tin", desk.page.text)
    }

    @Test
    fun `a word that somebody else has changed is left alone`() = desk { desk ->
        desk.page.text = "once upon a "
        desk.type("ti")
        desk.page.text = "once upon a tiger"
        advanceTimeBy(2000)
        assertEquals("once upon a tiger", desk.page.text)
        assertFalse(desk.press('s'), "The app has to write it")
        assertEquals(0, desk.reader.takeBack())
        assertNull(desk.space())
    }

    @Test
    fun `without a model it goes by the fingers and common words`() = desk { desk ->
        desk.oracle.isSilent = true
        desk.page.text = "once upon a "
        desk.type("hous"); desk.press('r', towards = 'e', part = 0.45f)
        assertEquals("house", desk.space()!!.text)
        advanceTimeBy(1000)
    }

    @Test
    fun `offers the next word, then what this one may become, and what the keys said`() = desk { desk ->
        desk.page.text = "once upon a "
        desk.reader.arrive("once upon a"); advanceTimeBy(1000)
        assertEquals("time", desk.reader.offers(3).first())
        desk.press('t')
        assertEquals("time", desk.reader.offers(3).first())
        desk.press('i'); desk.press('n', towards = 'm', part = 0.4f)
        assertEquals(listOf("tin", "time"), desk.reader.offers(3).take(2))
    }

    @Test
    fun `the model is never asked about the same word twice, nor goes back in the text`() = desk { desk ->
        desk.page.text = "once upon a "
        for (word in listOf("time", "in", "the", "house")) {
            desk.reader.arrive(desk.context); advanceTimeBy(70)
            for (char in word) { desk.press(char); advanceTimeBy(40) }
            desk.space(); advanceTimeBy(30)
        }
        advanceTimeBy(3000)
        val asked = desk.oracle.scored
        assertEquals(asked.sumOf { it.second.size }, asked.flatMap { (context, words) -> words.map { context to it } }.toSet().size)
        assertTrue(asked.all { it.second.size in 1..8 })
        val contexts = asked.map { it.first }
        assertEquals(contexts.distinct(), contexts.zipWithNext().filter { (a, b) -> a != b }.map { it.first } + contexts.last(), "$contexts")
    }

    /** Whatever is typed however fast, and whenever the model answers: only the word at the cursor ever changes. */
    @Test
    fun `nothing but the last word is ever touched`() {
        for (seed in 0 until 300) runTest {
            val random = Random(seed.toLong())
            val oracle = Oracle(emptyMap()) { random.nextInt(400).toLong() }
            // An opinion about everything, a different one everywhere.
            val moody = object : LiveReader.Model {
                override suspend fun expect(context: String): LiveReader.Model.Expected? {
                    delay(random.nextInt(400).toLong())
                    return if (random.nextInt(10) == 0) null else LiveReader.Model.Expected(ByteArray(WORDS.size) { random.nextInt(120).toByte() }, context.isEmpty())
                }
                override suspend fun score(context: String, words: List<String>): FloatArray? {
                    delay(random.nextInt(400).toLong())
                    return if (random.nextInt(10) == 0) null else FloatArray(words.size) { -random.nextFloat() * 15 }
                }
            }
            val desk = Desk(this, oracle)
            val reader = LiveReader(desk.page, moody, backgroundScope, StandardTestDispatcher(testScheduler)).apply { vocabulary = desk.reader.vocabulary }
            val page = desk.page
            var settled = ""
            fun check(what: String) {
                assertTrue(page.text.startsWith(settled), "seed $seed, after $what: \"$settled\" has become \"${page.text}\"")
                reader.typed?.let { assertTrue(page.word.isNotEmpty() && it.isNotEmpty(), "seed $seed, after $what: \"$it\" was typed, and \"${page.text}\" stands there") }
            }
            repeat(120) {
                when (val dice = random.nextInt(20)) {
                    in 0..13 -> {
                        // From here on the last word is settled.
                        if (page.text.endsWith(" ")) settled = page.text
                        val char = 'a' + random.nextInt(26)
                        val x = random.nextFloat() * 10
                        val y = random.nextFloat() * 2.3f
                        val mayBegin = page.text.isEmpty() || page.text.last() == ' '
                        val length = page.text.length
                        if (!reader.press(char, x, y, EvalKeyboard.layout, page.text.trimEnd().takeIf { mayBegin })) page.text += char
                        assertTrue(page.text.length > settled.length || length == page.text.length, "seed $seed: the press of $char did nothing")
                    }
                    in 14..16 -> {
                        val start = page.text.removeSuffix(page.word)
                        val end = reader.finish(Press(' ', random.nextFloat() * 10, BAR - random.nextFloat() * 0.6f, bar = BAR))
                        if (end != null) {
                            // Together with the last word, but never with more than that.
                            if (' ' in end.typed) settled = start.trimEnd().dropLastWhile { it != ' ' }
                            assertTrue(page.text.startsWith(settled), "seed $seed: \"$start\" has become \"${page.text}\"")
                            assertEquals(end.shown, page.word)
                            if (end.text != end.shown) page.rewrite(end.text)
                        }
                        if (page.text.isNotEmpty() && !page.text.endsWith(" ")) { settled = page.text.removeSuffix(page.word); page.text += " " }
                        reader.arrive(page.text.trimEnd())
                    }
                    17, 18 -> if (reader.takeBack() == 0 && page.text.isNotEmpty()) {
                        page.text = page.text.dropLast(1)
                        settled = settled.take(page.text.length)
                    }
                    else -> if (dice == 19 && page.word.isNotEmpty()) reader.giveBack()
                }
                check("a key")
                advanceTimeBy(random.nextInt(300).toLong()); runCurrent()
                check("a pause")
            }
        }
    }
}
