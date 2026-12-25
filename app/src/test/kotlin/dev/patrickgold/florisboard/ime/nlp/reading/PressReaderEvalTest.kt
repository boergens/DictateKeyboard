package dev.patrickgold.florisboard.ime.nlp.reading

import dev.patrickgold.florisboard.ime.nlp.latin.CandidatePool
import dev.patrickgold.florisboard.ime.nlp.latin.EvalKeyboard
import dev.patrickgold.florisboard.ime.nlp.latin.TouchBeamDecoder
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.concurrent.ConcurrentHashMap
import java.util.stream.IntStream
import kotlin.test.Test
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.Assumptions.assumeTrue

/**
 * Types whole sentences with fingers that scatter and slip, and looks at what [PressReader] shows after every
 * press and leaves behind at every space. The model's part comes from files made by tools/llm-eval (expect.cpp
 * and score.cpp), so that this runs the very code of the app.
 *
 * Runs only when READER_EVAL_DIR names a folder with sentences.tsv, words.txt, freqs.txt, contexts.txt, the
 * model's `gemma.map` and `gemma.lp`, and, once there is one, `scores.jsonl` for the words in `wanted.jsonl`,
 * which this writes.
 */
class PressReaderEvalTest {
    @Serializable
    private data class Wanted(val context: String, val words: List<String>)

    @Serializable
    private data class Scored(val context: String, val lp: Map<String, Float>, val next: List<String> = emptyList())

    /** One word as somebody typed it, [points] being x and y of every press in widths of a key, and [reader] what the keyboard read. */
    @Serializable
    private data class Exported(
        val typist: String, val group: String, val sentence: Int, val word: Int, val seed: Int, val context: String, val truth: String,
        val keys: String, val points: List<Float>, val reader: String,
    )

    /** How somebody types. The shares are per letter. */
    data class Typist(val name: String, val scatter: Float, val missed: Double = 0.004, val doubled: Double = 0.003, val swapped: Double = 0.004,
        /** Whether the time between presses is known, and how much more of it a rare word takes, as a logarithm. */
        val isTimed: Boolean = false, val hesitation: Double = 0.0)

    private class Typed(val truth: String, val keys: String, val presses: List<Press>, val points: FloatArray, val prefixes: IntArray)

    private fun type(word: String, typist: Typist, rng: java.util.Random, rarity: Float = 0f): Typed {
        val order = ArrayList<Int>()
        var i = 0
        while (i < word.length) {
            val dice = rng.nextDouble()
            if (word.length > 2 && dice < typist.missed) { i++; continue }
            if (i + 1 < word.length && word[i] != word[i + 1] && dice < typist.missed + typist.swapped) { order += i + 1; order += i; i += 2; continue }
            order += i
            if (dice > 1 - typist.doubled) order += i
            i++
        }
        if (order.isEmpty()) order += 0
        val points = FloatArray(order.size * 2)
        val presses = order.mapIndexed { n, at ->
            val (x, y) = EvalKeyboard.centres.getValue(word[at])
            points[n * 2] = x + (rng.nextGaussian() * typist.scatter).toFloat()
            points[n * 2 + 1] = y + (rng.nextGaussian() * typist.scatter).toFloat()
            val nearest = IntArray(1).also { EvalKeyboard.layout.nearestKeys(points[n * 2], points[n * 2 + 1], it) }[0]
            // People differ from press to press by about a third, whatever they type.
            val haste = if (typist.isTimed && n > 0) (0.3 * rng.nextGaussian() - typist.hesitation * (rarity / 12 - 0.35)).toFloat().coerceIn(-0.7f, 0.7f) else 0f
            Press(EvalKeyboard.layout.codeAt(nearest).toChar(), points[n * 2], points[n * 2 + 1], haste = haste)
        }
        // How much of the word is meant to be there after each press.
        val prefixes = IntArray(order.size) { n -> order.take(n + 1).max() + 1 }
        return Typed(word, String(CharArray(presses.size) { presses[it].char }), presses, points, prefixes)
    }

    private class Tally {
        var words = 0; var wrongTyped = 0; var fixed = 0; var broken = 0; var right = 0
        var presses = 0; var typedRight = 0; var shownRight = 0; var shownWorse = 0; var changes = 0
        var capital = 0; var poolRight = 0; var poolFixed = 0; var poolBroken = 0
        operator fun plusAssign(o: Tally) {
            words += o.words; wrongTyped += o.wrongTyped; fixed += o.fixed; broken += o.broken; right += o.right
            presses += o.presses; typedRight += o.typedRight; shownRight += o.shownRight; shownWorse += o.shownWorse; changes += o.changes
            capital += o.capital; poolRight += o.poolRight; poolFixed += o.poolFixed; poolBroken += o.poolBroken
        }
        fun short(): String = "%5.1f%% right, fixed %4.1f%%, broken %4.2f%% (%4.2f%% but for capitals) | shown %5.1f%%, worse %4.2f%%, changes %4.2f".format(
            100.0 * right / words, 100.0 * fixed / wrongTyped, 100.0 * broken / (words - wrongTyped), 100.0 * (broken - capital) / (words - wrongTyped),
            100.0 * shownRight / presses, 100.0 * shownWorse / presses, 1.0 * changes / words)

        fun line(): String = "words right: typed %5.1f%%  now %5.1f%% (fixed %4.1f%%, broken %4.2f%%)  reader %5.1f%% (fixed %4.1f%%, broken %4.2f%%) | while typing: typed %5.1f%%  shown %5.1f%%  worse %4.2f%%  changed back and forth %4.2f/word".format(
            100.0 * (words - wrongTyped) / words, 100.0 * poolRight / words, 100.0 * poolFixed / wrongTyped.coerceAtLeast(1), 100.0 * poolBroken / (words - wrongTyped),
            100.0 * right / words, 100.0 * fixed / wrongTyped.coerceAtLeast(1), 100.0 * broken / (words - wrongTyped),
            100.0 * typedRight / presses, 100.0 * shownRight / presses, 100.0 * shownWorse / presses, 1.0 * changes / words)
    }

    @Test
    fun measure() {
        val folder = System.getenv("READER_EVAL_DIR")?.let(::File)
        assumeTrue(folder != null, "READER_EVAL_DIR is not set")
        val words = File(folder, "words.txt").readLines()
        val freqs = File(folder, "freqs.txt").readLines().map { it.toInt() }
        val lexicon = Lexicon.of(words.indices.associate { words[it] to freqs[it] })
        val place = HashMap<String, Int>().apply { words.forEachIndexed { i, w -> put(w, i) } }
        val at = IntArray(lexicon.size) { place.getValue(lexicon.written[it]) }

        fun map(file: String) = RandomAccessFile(File(folder, file), "r").channel.let { it.map(FileChannel.MapMode.READ_ONLY, 0, it.size()).order(ByteOrder.LITTLE_ENDIAN) }
        val pieceMap = map("gemma.map").asIntBuffer()
        val pieceCount = pieceMap[1]
        // After a space, at the start, and both again for the word with a capital.
        val pieces = Array(4) { v -> IntArray(lexicon.size) { pieceMap[2 + v * words.size + at[it]] } }
        val shares = Array(4) { Lexicon.shares(lexicon.commonness, pieces[it], pieceCount) }
        val lp = map("gemma.lp").asFloatBuffer()
        val contexts = File(folder, "contexts.txt").readLines().withIndex().associate { (i, c) -> c to i }
        val json = Json { ignoreUnknownKeys = true }
        val exact = HashMap<String, Map<String, Float>>()
        File(folder, "scores.jsonl").takeIf { it.exists() }?.forEachLine { l -> json.decodeFromString<Scored>(l).let { exact[it.context] = it.lp } }

        fun expectation(context: String, trust: Float, useExact: Boolean): Expectation {
            val row = contexts.getValue(context) * (pieceCount + 1)
            val v = if (lp[row] > 0) 1 else 0
            fun of(variant: Int, i: Int) = trust * lp[row + 1 + pieces[variant][i]] + shares[variant][i]
            // At the start of a sentence every word is judged as if it had its capital, which not everybody types.
            val logP = FloatArray(lexicon.size) { of(if (context.isEmpty()) v + 2 else v, it) }
            return Expectation(lexicon, logP).also { e ->
                if (useExact) {
                    val known = exact[context].orEmpty()
                    for (word in known.keys) {
                        val value = trust * (known[if (context.isEmpty()) capital(word) else word] ?: continue)
                        indexOf(lexicon, word)?.let { i -> e.learn(i, value) } ?: e.learn(word, value)
                    }
                }
            }
        }

        val languages = listOf(lexicon).map { l ->
            val freq = HashMap<String, Int>(); val canonical = HashMap<String, String>()
            for (i in 0 until l.size) { val key = l.written[i].lowercase(); val f = freqs[at[i]]; if ((freq[key] ?: -1) < f) { freq[key] = f; canonical[key] = l.written[i] } }
            val sorted = freq.keys.sorted().toTypedArray()
            CandidatePool.Language(freq, canonical, TouchBeamDecoder.PrefixIndex(sorted, IntArray(sorted.size) { freq.getValue(sorted[it]) }))
        }

        val sentences = File(folder, "sentences.tsv").readLines().map { it.split('\t') }
        val wanted = ConcurrentHashMap<String, MutableSet<String>>()
        val report = StringBuilder()
        var short = false
        fun run(title: String, costs: Costs, typist: Typist, useExact: Boolean, seeds: Int = 3, examples: Int = 0, collect: Boolean = false, byGroup: Boolean = false) {
            val tallies = ConcurrentHashMap<String, Tally>()
            val seen = ConcurrentHashMap<String, Int>()
            IntStream.range(0, sentences.size).parallel().forEach { number ->
                val (group, sentence) = sentences[number]
                val truths = sentence.split(' ')
                val tally = Tally()
                val reader = PressReader(lexicon, costs)
                truths.forEachIndexed words@{ n, truth ->
                    val clean = CandidatePool.plain(truth)
                    if (clean.isEmpty() || clean.any { it !in EvalKeyboard.centres }) return@words
                    val context = truths.take(n).joinToString(" ")
                    val expected = expectation(context, costs.trust, useExact)
                    for (seed in 0 until seeds) {
                        val rarity = -(lexicon.find(truth) { it.equals(truth, ignoreCase = true) }.maxOfOrNull { lexicon.commonness[it] } ?: -Lexicon.RAREST)
                        val typed = type(clean, typist, java.util.Random(number * 100_000L + n * 100 + seed), rarity)
                        fun right(word: String) = word == truth || (n == 0 && word.lowercase() == truth.lowercase())
                        reader.begin(expected, EvalKeyboard.layout)
                        var before = ""
                        for ((p, press) in typed.presses.withIndex()) {
                            reader.add(press)
                            val shown = reader.shown()
                            val meant = clean.take(typed.prefixes[p])
                            val typedOk = typed.keys.take(p + 1) == meant
                            val shownOk = CandidatePool.plain(shown) == meant
                            tally.presses++
                            if (typedOk) tally.typedRight++
                            if (shownOk) tally.shownRight++
                            if (typedOk && !shownOk) tally.shownWorse++
                            if (!shown.startsWith(before)) tally.changes++
                            before = shown
                        }
                        val finished = reader.finished(10)
                        val result = finished.first().text
                        val pool = CandidatePool.of(typed.keys, typed.points, EvalKeyboard.layout, languages)
                        if (collect) wanted.computeIfAbsent(context) { ConcurrentHashMap.newKeySet() }.let { set -> set += truth; set += finished.map { it.text }; if (pool != null) set += pool.words
                            if (context.isEmpty()) set += set.map(::capital) }
                        val now = if (pool == null || !useExact) typed.keys else {
                            val scores = pool.words.mapIndexed { k, w -> 0.6f * (exact.getValue(context)[w] ?: -30f) + pool.evidence[k] }
                            val best = scores.indices.maxBy { scores[it] }
                            if (best != pool.typed && scores[best] - scores[pool.typed] >= if (pool.isKnown) 4f else 6f) pool.words[best] else typed.keys
                        }
                        tally.words++
                        val wasRight = right(typed.keys)
                        if (!wasRight) tally.wrongTyped++
                        if (right(result)) { tally.right++; if (!wasRight) tally.fixed++ } else if (wasRight) { tally.broken++; if (result.equals(truth, ignoreCase = true)) tally.capital++ }
                        if (right(now)) { tally.poolRight++; if (!wasRight) tally.poolFixed++ } else if (wasRight) tally.poolBroken++
                        if (!right(result)) seen.merge("…${context.takeLast(25)} [${typed.keys}] → $result, not $truth" + if (wasRight) "  BROKEN" else "", 1, Int::plus)
                    }
                }
                synchronized(tallies) { tallies.getOrPut("all") { Tally() } += tally; tallies.getOrPut(group) { Tally() } += tally }
            }
            if (short) { report.appendLine(title + tallies.getValue("all").short()); return }
            report.appendLine("$title\n    " + tallies.getValue("all").line())
            if (byGroup) for (g in listOf("en", "de", "mix", "names")) report.appendLine("    %-6s".format(g) + tallies.getValue(g).line())
            for (line in seen.keys.sorted().sortedByDescending { "BROKEN" in it }.take(examples)) report.appendLine("      $line")
        }
        val typists = listOf(Typist("careful", 0.18f, 0.002, 0.002, 0.002), Typist("usual", 0.25f), Typist("sloppy", 0.32f, 0.008, 0.005, 0.008))
        val useExact = exact.isNotEmpty() && System.getenv("READER_EVAL_EXACT") != "0"
        val started = System.nanoTime()
        when (System.getenv("READER_EVAL_MODE") ?: "") {
            "tune" -> {
                val base = Costs()
                // Lines of "name=value name=value", every one a trial.
                for (trial in File(folder, "trials.txt").readLines()) {
                    var c = base
                    for (part in trial.split(' ').filter { '=' in it }) {
                        val (name, value) = part.split('='); val v = value.toFloat()
                        c = when (name) {
                            "scatter" -> c.copy(scatter = v); "letter" -> c.copy(letter = v); "missed" -> c.copy(missed = v); "missedDouble" -> c.copy(missedDouble = v)
                            "extra" -> c.copy(extra = v); "doubled" -> c.copy(doubled = v); "swapped" -> c.copy(swapped = v); "change" -> c.copy(change = v)
                            "unknown" -> c.copy(unknown = v); "trust" -> c.copy(trust = v); "unknownYet" -> c.copy(unknownYet = v); "habit" -> c.copy(habit = v); "hurry" -> c.copy(hurry = v)
                            else -> error(name)
                        }
                    }
                    report.appendLine(trial)
                    for (typist in typists) { short = true; run("  %-8s".format(typist.name), c, typist, useExact, seeds = 2) }
                }
            }
            "spaces" -> spaces(folder!!, words, lexicon, report)
            "export" -> {
                // The same typing for something that is not written in Kotlin, tools/llm-eval/decode.cpp for one, with what the reader made of it.
                val out = StringBuilder("{\"keys\":{${EvalKeyboard.centres.entries.joinToString(",") { "\"${it.key}\":[${it.value.first},${it.value.second}]" }}}}\n")
                for (typist in typists) for ((number, line) in sentences.withIndex()) {
                    val truths = line[1].split(' ')
                    truths.forEachIndexed words@{ n, truth ->
                        val clean = CandidatePool.plain(truth)
                        if (clean.isEmpty() || clean.any { it !in EvalKeyboard.centres }) return@words
                        val context = truths.take(n).joinToString(" ")
                        for (seed in 0 until 3) {
                            val typed = type(clean, typist, java.util.Random(number * 100_000L + n * 100 + seed))
                            val reader = PressReader(lexicon).apply { begin(expectation(context, Costs().trust, useExact), EvalKeyboard.layout) }
                            typed.presses.forEach(reader::add)
                            out.append(Json.encodeToString(Exported(typist.name, line[0], number, n, seed, context, truth, typed.keys, typed.points.toList(), reader.finished(1).first().text))).append('\n')
                        }
                    }
                }
                File(folder, "typed.jsonl").writeText(out.toString())
            }
            "speed-says" -> for ((what, isTimed, hesitation) in listOf(
                Triple("nobody knows the speed", false, 0.0), Triple("it says nothing", true, 0.0), Triple("rare words take a little longer", true, 0.3), Triple("much longer", true, 0.6),
            )) {
                short = true
                for (typist in typists) run("%-32s %-8s".format(what, typist.name), Costs(), typist.copy(isTimed = isTimed, hesitation = hesitation), useExact)
            }
            "cases" -> {
                // cases.tsv: the text before, what was pressed, and how far off each press was ("0:0.4 4:-0.2,0.1", down or right,down).
                for (line in File(folder, "cases.tsv").readLines()) {
                    val (context, keys, off) = line.split('\t')
                    val offsets = off.split(' ').filter { ':' in it }.associate { part ->
                        val (at, by) = part.split(':'); val d = by.split(',').map { it.toFloat() }
                        at.toInt() to (if (d.size == 2) d[0] to d[1] else 0f to d[0])
                    }
                    val reader = PressReader(lexicon).apply { begin(expectation(context, Costs().trust, useExact), EvalKeyboard.layout) }
                    val shown = keys.mapIndexed { i, char ->
                        val (x, y) = EvalKeyboard.centres.getValue(char)
                        val (dx, dy) = offsets[i] ?: (0f to 0f)
                        reader.add(Press(char, x + dx, y + dy)); reader.shown()
                    }
                    val finished = reader.finished(8)
                    wanted.computeIfAbsent(context) { ConcurrentHashMap.newKeySet() } += finished.map { it.text }
                    report.appendLine("…${context.takeLast(40)} [$keys] while typing: ${shown.joinToString(" ")}  →  ${finished.first().text}")
                    for (word in finished.take(6)) report.appendLine("      %-10s surprise %5.1f = fingers %4.1f + sentence %4.1f".format(word.text, word.surprise, word.fingers, word.surprise - word.fingers))
                }
            }
            "live" -> {
                // The whole of LiveReader against the clock: letters keep coming while the model is still thinking.
                val listed = words
                val starts = arrayOf(0, 2, 3).map { v -> IntArray(words.size) { pieceMap[2 + v * words.size + it] } }.toTypedArray()
                val vocabulary = Vocabulary(lexicon, listed, starts, emptySet())
                for ((name, expectMillis, scoreMillis, letterMillis) in listOf(
                    listOf("no wait for the model", 0, 0, 180), listOf("as on the phone", 80, 170, 180), listOf("fast fingers", 80, 170, 110), listOf("a slow model", 250, 500, 180),
                )) for (typist in typists) {
                    val total = Tally()
                    val missing = java.util.concurrent.atomic.AtomicInteger()
                    val asked = java.util.concurrent.atomic.AtomicInteger()
                    IntStream.range(0, sentences.size).parallel().forEach { number ->
                        val truths = sentences[number][1].split(' ')
                        val tally = Tally()
                        kotlinx.coroutines.test.runTest(timeout = kotlin.time.Duration.parse("9m")) {
                            var text = ""
                            val editor = object : LiveReader.Editor {
                                override val word get() = text.takeLastWhile { !it.isWhitespace() }
                                override fun append(letter: String) { text += letter }
                                override fun rewrite(text1: String) { text = text.removeSuffix(word) + text1 }
                                override fun join(words: String, text: String) = false
                                override fun replaceFinished(word: String, better: String): Boolean {
                                    if (!text.endsWith("$word ")) return false
                                    text = text.removeSuffix("$word ") + better + " "
                                    return true
                                }
                            }
                            // What has been written may be wrong, but the model was only asked about what is right.
                            var context = ""
                            val model = object : LiveReader.Model {
                                override suspend fun expect(context: String): LiveReader.Model.Expected? {
                                    val row = (contexts[context] ?: return null) * (pieceCount + 1)
                                    kotlinx.coroutines.delay((expectMillis as Int).toLong())
                                    return LiveReader.Model.Expected(ByteArray(pieceCount) { (-8 * lp[row + 1 + it] + 0.5f).coerceIn(0f, 255f).toInt().toByte() }, lp[row] > 0)
                                }
                                override suspend fun score(context: String, words: List<String>): FloatArray? {
                                    kotlinx.coroutines.delay((scoreMillis as Int).toLong())
                                    val known = exact[context].orEmpty()
                                    asked.addAndGet(words.size); missing.addAndGet(words.count { it !in known })
                                    // For the others what is guessed from their beginning has to do.
                                    val row = contexts.getValue(context) * (pieceCount + 1)
                                    val v = (if (lp[row] > 0) 1 else 0) + if (context.isEmpty()) 2 else 0
                                    return FloatArray(words.size) { k ->
                                        known[words[k]] ?: lexicon.find(words[k]) { it.equals(words[k], ignoreCase = true) }.firstOrNull()?.let { lp[row + 1 + pieces[v][it]] + shares[v][it] } ?: -20f
                                    }
                                }
                            }
                            val reader = LiveReader(editor, model, backgroundScope, kotlinx.coroutines.test.StandardTestDispatcher(testScheduler), costs = Costs()).apply { this.vocabulary = vocabulary }
                            reader.arrive("")
                            kotlinx.coroutines.delay(1000)
                            truths.forEachIndexed { n, truth ->
                                val clean = CandidatePool.plain(truth)
                                context = truths.take(n).joinToString(" ")
                                val before = text
                                if (clean.isNotEmpty() && clean.all { it in EvalKeyboard.centres }) {
                                    val typed = type(clean, typist, java.util.Random(number * 100_000L + n * 100))
                                    for ((p, press) in typed.presses.withIndex()) {
                                        check(reader.press(press.char, press.x, press.y, EvalKeyboard.layout, context.takeIf { p == 0 }))
                                        kotlinx.coroutines.delay((letterMillis as Int).toLong())
                                        val meant = clean.take(typed.prefixes[p]); val shownOk = CandidatePool.plain(editor.word) == meant; val typedOk = typed.keys.take(p + 1) == meant
                                        tally.presses++; if (typedOk) tally.typedRight++; if (shownOk) tally.shownRight++; if (typedOk && !shownOk) tally.shownWorse++
                                    }
                                    val end = checkNotNull(reader.finish()) { "\"$text\" is not read" }
                                    if (end.text != end.shown) editor.rewrite(end.text)
                                    text += " "
                                    reader.arrive((truths.take(n + 1)).joinToString(" "))
                                    // The space bar and the way to the next letter.
                                    kotlinx.coroutines.delay((letterMillis as Int).toLong() * 3 / 2)
                                    val result = text.removePrefix(before).trim()
                                    fun right(word: String) = word == truth || (n == 0 && word.lowercase() == truth.lowercase())
                                    tally.words++; val wasRight = right(typed.keys); if (!wasRight) tally.wrongTyped++
                                    if (right(result)) { tally.right++; if (!wasRight) tally.fixed++ } else if (wasRight) { tally.broken++; if (result.equals(truth, ignoreCase = true)) tally.capital++ }
                                    if (result != end.text) tally.changes++
                                }
                                text = "$before$truth "
                                reader.settle()
                                if (n + 1 < truths.size) reader.arrive(truths.take(n + 1).joinToString(" "))
                            }
                        }
                        synchronized(total) { total += tally }
                    }
                    report.appendLine("%-22s %-8s".format(name, typist.name) + total.short() + "  (changes: improved after the space; ${missing.get() * 100 / asked.get().coerceAtLeast(1)}% of what was asked not known here)")
                }
            }
            "speed" -> {
                val times = HashMap<String, MutableList<Double>>()
                fun <T> time(what: String, work: () -> T): T { val t = System.nanoTime(); return work().also { times.getOrPut(what) { ArrayList() } += (System.nanoTime() - t) / 1e6 } }
                val reader = PressReader(lexicon)
                for (round in 0 until 3) { times.clear(); for (number in sentences.indices step 2) {
                    val truths = sentences[number][1].split(' ')
                    truths.forEachIndexed words@{ n, truth ->
                        val clean = CandidatePool.plain(truth)
                        if (clean.isEmpty() || clean.any { it !in EvalKeyboard.centres }) return@words
                        val expected = time("expectation") { expectation(truths.take(n).joinToString(" "), 0.8f, false).also { it.of(0, 1) } }
                        reader.begin(expected, EvalKeyboard.layout)
                        type(clean, typists[2], java.util.Random(number * 100L + n)).presses.forEachIndexed { p, press ->
                            time("press ${minOf(p + 1, 4)}") { reader.add(press); reader.shown() }
                            time("candidates") { reader.finished(8); reader.likely(8) }
                            time("read again") { expected.learn(5, -3f); reader.reread(); reader.shown() }
                        }
                    }
                } }
                for ((what, all) in times.toSortedMap()) { all.sort(); report.appendLine("%-12s median %6.3f ms, 95%% %6.3f ms, worst %6.3f ms (%d)".format(what, all[all.size / 2], all[all.size * 95 / 100], all.last(), all.size)) }
            }
            else -> for (typist in typists) run(typist.toString(), Costs(), typist, useExact, examples = if (typist.name == "usual") 45 else 0, collect = !useExact, byGroup = true)
        }
        report.appendLine("${(System.nanoTime() - started) / 1_000_000_000} s, exact scores: $useExact")
        if (wanted.isNotEmpty()) File(folder, "wanted.jsonl").writeText(wanted.entries.joinToString("\n") { Json.encodeToString(Wanted(it.key, it.value.sorted())) } + "\n")
        File(folder, "report.txt").writeText(report.toString())
    }

    /** The model itself, asked one question after the other: tools/llm-eval/oracle.cpp, started by READER_EVAL_ORACLE. */
    private class Oracle(command: String, words: Int) : AutoCloseable {
        private val process = ProcessBuilder("sh", "-c", command).redirectError(File("/dev/null")).start()
        private val input = java.io.DataInputStream(process.inputStream.buffered(1 shl 20))
        private val output = process.outputStream.bufferedWriter()
        private fun ints(count: Int) = IntArray(count).also {
            java.nio.ByteBuffer.wrap(input.readNBytes(count * 4)).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(it)
        }
        val pieces: Int
        val starts: Array<IntArray>

        init {
            val (count, pieceCount) = ints(2)
            check(count == words)
            pieces = pieceCount
            starts = Array(3) { ints(count) }
        }

        @Synchronized
        fun expect(context: String): LiveReader.Model.Expected {
            output.write("E\t$context\n"); output.flush()
            val atStart = input.readByte().toInt() != 0
            return LiveReader.Model.Expected(input.readNBytes(pieces), atStart)
        }

        @Synchronized
        fun score(context: String, words: List<String>): FloatArray {
            output.write("S\t$context\t${words.joinToString("\t")}\n"); output.flush()
            val bytes = java.nio.ByteBuffer.wrap(input.readNBytes(words.size * 4)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            return FloatArray(words.size) { bytes[it] }
        }

        override fun close() { process.destroy() }
    }

    /**
     * Whole sentences as they come out, with letters above the space bar that hit it now and then: how many of the
     * words that are torn by that come back together, and how many that are two are made one.
     */
    private fun spaces(folder: File, words: List<String>, lexicon: Lexicon, report: StringBuilder) {
        val command = System.getenv("READER_EVAL_ORACLE")
        val oracles = List(4) { Oracle(command, words.size) }
        val vocabulary = Vocabulary(lexicon, words, oracles[0].starts, emptySet())
        val sentences = (File(folder, "sentences.tsv").readLines() + File(folder, "pairs.tsv").readLines()).map { it.split('\t')[1] }
        val bar = EvalKeyboard.centres.getValue('n').second + EvalKeyboard.ROW_HEIGHT
        val edge = bar - EvalKeyboard.ROW_HEIGHT / 2
        val typist = Typist("usual", 0.25f)
        for (joined in System.getenv("READER_EVAL_JOINED").split(' ').map { it.toFloat() }) {
            var torn = 0; var mended = 0; var pairs = 0; var wrongly = 0; var total = 0; var right = 0
            val lines = java.util.concurrent.ConcurrentSkipListSet<String>()
            oracles.mapIndexed { part, oracle -> kotlin.concurrent.thread {
                for (number in sentences.indices.filter { it % oracles.size == part }) kotlinx.coroutines.test.runTest(timeout = kotlin.time.Duration.parse("9m")) {
                    var text = ""
                    val editor = object : LiveReader.Editor {
                        override val word get() = text.takeLastWhile { !it.isWhitespace() }
                        override fun append(letter: String) { text += letter }
                        override fun rewrite(text1: String) { text = text.removeSuffix(word) + text1 }
                        override fun join(words: String, text1: String): Boolean = text.endsWith(words).also { if (it) text = text.removeSuffix(words) + text1 }
                        override fun replaceFinished(word: String, better: String): Boolean =
                            text.endsWith("$word ").also { if (it) text = text.removeSuffix("$word ") + better + " " }
                    }
                    val model = object : LiveReader.Model {
                        override suspend fun expect(context: String) = oracle.expect(context).also { kotlinx.coroutines.delay(80) }
                        override suspend fun score(context: String, words: List<String>) = oracle.score(context, words).also { kotlinx.coroutines.delay(170) }
                    }
                    val reader = LiveReader(editor, model, backgroundScope, kotlinx.coroutines.test.StandardTestDispatcher(testScheduler), Costs(joined = joined))
                    reader.vocabulary = vocabulary
                    reader.arrive("")
                    kotlinx.coroutines.delay(500)
                    val truths = sentences[number].split(' ')
                    val rng = java.util.Random(number.toLong())
                    var tornHere = false
                    suspend fun space(x: Float, y: Float): LiveReader.Ending? {
                        val before = text
                        val end = reader.finish(Press(' ', x, y, bar = bar))
                        if (end != null && end.text != end.shown) editor.rewrite(end.text)
                        text += " "
                        reader.arrive(text.trimEnd())
                        kotlinx.coroutines.delay(250)
                        if (end != null && ' ' in end.typed) {
                            synchronized(this@PressReaderEvalTest) { if (tornHere) mended++ else { wrongly++; lines += "    joined: \"${before.takeLast(35)}\" → ${end.text}" } }
                        }
                        return end
                    }
                    for ((n, truth) in truths.withIndex()) {
                        val clean = CandidatePool.plain(truth)
                        if (clean.isEmpty() || clean.any { it !in EvalKeyboard.centres }) { text += "$truth "; reader.letGo(); reader.arrive(text.trimEnd()); kotlinx.coroutines.delay(250); continue }
                        val typed = type(clean, typist, rng)
                        tornHere = false
                        for ((p, press) in typed.presses.withIndex()) {
                            // One in fourteen of them comes down too low.
                            val isTorn = !tornHere && p in 1 until typed.presses.size - 1 && press.char in "xcvbnm" && rng.nextInt(14) == 0
                            if (isTorn) {
                                tornHere = true
                                synchronized(this@PressReaderEvalTest) { torn++ }
                                val low = edge + kotlin.math.abs(rng.nextGaussian() * 0.15).toFloat()
                                tornHere = false; space(press.x, low); tornHere = true
                            } else {
                                val mayBegin = text.isEmpty() || text.endsWith(" ")
                                reader.press(press.char, press.x, press.y, EvalKeyboard.layout, text.trimEnd().takeIf { mayBegin })
                                kotlinx.coroutines.delay(180)
                            }
                        }
                        space((5 + rng.nextGaussian()).toFloat(), maxOf(edge, (bar + rng.nextGaussian() * 0.25).toFloat()))
                        if (n > 0) synchronized(this@PressReaderEvalTest) { pairs++ }
                    }
                    val out = text.trim().split(' ')
                    // Words in the right order, as many as there are.
                    val best = Array(truths.size + 1) { IntArray(out.size + 1) }
                    for (i in truths.indices) for (j in out.indices) best[i + 1][j + 1] =
                        if (truths[i].equals(out[j], ignoreCase = i == 0)) best[i][j] + 1 else maxOf(best[i][j + 1], best[i + 1][j])
                    synchronized(this@PressReaderEvalTest) { total += truths.size; right += best[truths.size][out.size] }
                }
            } }.forEach { it.join() }
            report.appendLine("joined=$joined: %.1f%% of %d words right; %d of %d torn words mended; %d of %d pairs joined that are two words".format(100.0 * right / total, total, mended, torn, wrongly, pairs))
            lines.take(25).forEach(report::appendLine)
        }
        oracles.forEach { it.close() }
    }

    private fun capital(word: String) = word.replaceFirstChar { it.uppercaseChar() }

    private fun indexOf(lexicon: Lexicon, word: String): Int? {
        val range = lexicon.index.rangeOf(CandidatePool.plain(word))
        if (range < 0) return null
        var i = (range ushr 32).toInt()
        val hi = (range and 0xFFFFFFFFL).toInt()
        val length = CandidatePool.plain(word).length
        while (i < hi && lexicon.plain[i].length == length) { if (lexicon.written[i] == word) return i; i++ }
        return null
    }
}
