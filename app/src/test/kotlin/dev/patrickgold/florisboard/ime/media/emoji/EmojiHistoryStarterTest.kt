/*
 * Copyright (C) 2026 DevEmperor (Dictate)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */

package dev.patrickgold.florisboard.ime.media.emoji

import dev.patrickgold.florisboard.app.FlorisPreferenceModel
import dev.patrickgold.jetpref.datastore.jetprefDataStoreOf
import dev.patrickgold.jetpref.datastore.runtime.DataStoreReader
import dev.patrickgold.jetpref.datastore.runtime.DataStoreWriter
import dev.patrickgold.jetpref.datastore.runtime.LoadStrategy
import dev.patrickgold.jetpref.datastore.runtime.PersistStrategy
import kotlinx.coroutines.runBlocking
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The recents of a new install come filled with the most used emojis, and give way to the user's own.
 *
 * What was saved is read back through JetPref's own persist and load: a cleared history that came back
 * as the starter set after a restart would look like the clearing had not worked.
 */
class EmojiHistoryStarterTest {

    private class Memory(var content: String = "") : DataStoreReader, DataStoreWriter {
        override suspend fun read() = content
        override suspend fun write(content: String) {
            this.content = content
        }
    }

    private fun load(storage: Memory): FlorisPreferenceModel = runBlocking {
        val store = jetprefDataStoreOf(FlorisPreferenceModel::class)
        store.init(
            loadStrategy = LoadStrategy.UseReader(storage),
            persistStrategy = PersistStrategy.UseWriter(storage),
        ).getOrThrow()
        val prefs by store
        prefs
    }

    private fun FlorisPreferenceModel.recent() = emoji.historyData.get().recent.map { it.value }

    private val starter = EmojiHistory.Starter.recent.map { it.value }

    @Test
    fun `a new install has the most used emojis in its recents and nothing pinned`() {
        val prefs = load(Memory())
        assertEquals(listOf("😂", "❤️", "🤣", "👍", "😭"), prefs.recent().take(5))
        assertTrue(prefs.emoji.historyData.get().pinned.isEmpty())
    }

    @Test
    fun `the starter set fills the recents exactly and has no emoji twice`() {
        assertEquals(load(Memory()).emoji.historyRecentMaxSize.get(), starter.size)
        assertEquals(starter.size, starter.toSet().size)
    }

    /** Spelled differently (a missing U+FE0F, say), an emoji would be listed again once it is used. */
    @Test
    fun `every starter emoji is spelled as the palette spells it`() {
        assertEquals(emptyList(), starter - EmojiAssets.inventoryValues.toSet())
    }

    @Test
    fun `a used emoji goes to the front and pushes out the last one`() = runBlocking {
        val storage = Memory()
        val prefs = load(storage)
        EmojiHistoryHelper.markEmojiUsed(prefs, isPrivate = false, Emoji("🦖", "", emptyList()))
        assertEquals(listOf("🦖") + starter.dropLast(1), prefs.recent())
        EmojiHistoryHelper.markEmojiUsed(prefs, isPrivate = false, Emoji("👍", "", emptyList()))
        assertEquals(listOf("👍", "🦖") + (starter.dropLast(1) - "👍"), prefs.recent())
    }

    @Test
    fun `a cleared history stays empty after a restart`() = runBlocking {
        val storage = Memory()
        EmojiHistoryHelper.deleteHistory(load(storage))
        assertEquals(emptyList(), load(storage).recent())
    }

    @Test
    fun `a history from before keeps what it had`() {
        val storage = Memory()
        runBlocking {
            load(storage).emoji.historyData.set(
                EmojiHistory(emptyList(), listOf(Emoji("🦖", "", emptyList()))),
            )
        }
        assertEquals(listOf("🦖"), load(storage).recent())
    }
}
