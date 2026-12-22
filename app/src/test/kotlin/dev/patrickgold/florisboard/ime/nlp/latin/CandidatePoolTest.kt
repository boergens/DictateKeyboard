package dev.patrickgold.florisboard.ime.nlp.latin

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class CandidatePoolTest {
    private fun language(vararg words: Pair<String, Int>): CandidatePool.Language {
        val freq = words.associate { it.first.lowercase() to it.second }
        val keys = freq.keys.sorted().toTypedArray()
        return CandidatePool.Language(
            freq, words.associate { it.first.lowercase() to it.first },
            TouchBeamDecoder.PrefixIndex(keys, IntArray(keys.size) { freq.getValue(keys[it]) }),
        )
    }

    private val english = language("the" to 255, "bread" to 210, "can't" to 230, "party" to 200, "I'm" to 240, "hello" to 220, "them" to 220)
    private val german = language("Brot" to 210, "schön" to 220, "schon" to 235, "Party" to 190, "für" to 240, "Hallo" to 220)
    private val spanish = language("mañana" to 220, "hola" to 230, "qué" to 230, "que" to 250)
    private val all = listOf(english, german, spanish)

    private fun pool(typed: String, own: Map<String, String> = emptyMap()) =
        CandidatePool.of(typed, typed.lowercase().takeIf { w -> w.all { it in EvalKeyboard.centres } }?.let(EvalKeyboard::tapsFor), EvalKeyboard.layout, all, own)

    private fun CandidatePool.Pool.evidenceFor(word: String) = evidence[words.indexOf(word)]

    @Test
    fun `a word nobody doubts needs no judge`() {
        assertNull(pool("bread"))
        assertNull(pool("hola"))
        assertNull(pool("the"))
    }

    @Test
    fun `words on the same keys are told apart in every language`() {
        assertTrue("schön" in assertNotNull(pool("schon")).words)
        assertTrue("qué" in assertNotNull(pool("que")).words)
        assertTrue("Party" in assertNotNull(pool("party")).words)
        // …also when what was typed is no word at all, as is the rule without accents and apostrophes.
        for ((typed, meant) in listOf("brot" to "Brot", "manana" to "mañana", "fur" to "für", "cant" to "can't", "im" to "I'm")) {
            assertTrue(meant in assertNotNull(pool(typed), typed).words, "$typed: ${pool(typed)?.words}")
        }
    }

    @Test
    fun `slips find their word whatever language it is in`() {
        for ((typed, meant) in listOf("hrllo" to "hello", "halllo" to "Hallo", "hloa" to "hola", "brrad" to "bread", "schln" to "schön")) {
            val pool = assertNotNull(pool(typed), typed)
            assertEquals(typed, pool.words[pool.typed])
            assertTrue(!pool.isKnown && meant in pool.words, "$typed: ${pool.words}")
        }
    }

    @Test
    fun `the fingers speak for what is near them`() {
        val pool = assertNotNull(pool("hrllo"))
        assertTrue(pool.evidenceFor("hello") > pool.evidenceFor("hrllo"), "a neighbouring key against no word at all")
    }

    @Test
    fun `the user's own words are words and are found`() {
        assertNull(pool("xochitl", mapOf("xochitl" to "Xochitl")).takeIf { it != null && "Xochitl" !in it.words })
        assertTrue("Priya" in assertNotNull(pool("priyq", mapOf("priya" to "Priya"))).words)
    }

    @Test
    fun `a capital is kept, and capitals inside a word are none of our business`() {
        assertTrue("Hello" in assertNotNull(pool("Hrllo")).words)
        assertTrue(assertNotNull(pool("Hrllo")).words.all { it.first().isUpperCase() })
        assertNull(pool("iPhnoe"))
        assertNull(pool("USA"))
    }

    @Test
    fun `there is a limit, and the typed word is always within it`() {
        val many = language(*Array(500) { i -> "ab${'a' + i % 26}${'a' + i / 26}" to 200 })
        val pool = assertNotNull(CandidatePool.of("abzz", EvalKeyboard.tapsFor("abzz"), EvalKeyboard.layout, listOf(many)))
        assertTrue(pool.words.size <= 24)
        assertEquals(pool.words.size, pool.evidence.size)
        assertEquals("abzz", pool.words[pool.typed])
    }
}
