package com.pokedex.animal.data.catches

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.UUID

/**
 * Unit tests for Phase 1 Data Layer:
 * - Insert / Update / Delete
 * - Move pending -> caught (atomic move/promote)
 * - Startup cleanup of stale pending files
 * - PENDING_SAVE recovery on app startup
 */
class CatchDataLayerTest {

    private lateinit var tempDir: File
    private lateinit var cacheDir: File
    private lateinit var filesDir: File
    private lateinit var photoStore: PhotoStore
    private lateinit var fakeDao: FakeCatchDao
    private lateinit var repository: CatchRepository

    @Before
    fun setup() {
        tempDir = Files.createTempDirectory("catch_test").toFile()
        cacheDir = File(tempDir, "cache").also { it.mkdirs() }
        filesDir = File(tempDir, "files").also { it.mkdirs() }
        photoStore = PhotoStore(cacheDir, filesDir)
        fakeDao = FakeCatchDao()
        repository = CatchRepository(fakeDao, photoStore)
    }

    @After
    fun tearDown() {
        tempDir.deleteRecursively()
    }

    @Test
    fun testInsertUpdateDelete() = runBlocking {
        val id = UUID.randomUUID().toString()
        val entity = CatchEntity(
            id = id,
            photoPath = "catches/$id.jpg",
            caughtAt = System.currentTimeMillis(),
            source = "CATCH",
            idRank = "species",
            idScientific = "Panthera leo",
            idCommon = "Lion",
            idBreed = null,
            idSpeciesIndex = 354000,
            idConfidence = 0.92f,
            kindLabel = "Lion",
            kindSpeciesIndex = 354000,
            nickname = null,
            tier = "LEGENDARY",
            catchRate = 0.10,
            roll = 0.05,
            state = CatchState.PENDING_SAVE.name
        )

        // 1. Insert
        fakeDao.insert(entity)
        var retrieved = fakeDao.getById(id)
        assertNotNull("Entity should be inserted", retrieved)
        assertEquals("Lion", retrieved?.kindLabel)
        assertEquals(CatchState.PENDING_SAVE.name, retrieved?.state)

        // 2. Update
        val updated = retrieved!!.copy(
            nickname = "Simba",
            state = CatchState.SAVED.name
        )
        fakeDao.update(updated)
        retrieved = fakeDao.getById(id)
        assertEquals("Simba", retrieved?.nickname)
        assertEquals(CatchState.SAVED.name, retrieved?.state)

        // 3. Delete
        fakeDao.delete(retrieved!!)
        retrieved = fakeDao.getById(id)
        assertNull("Entity should be deleted", retrieved)
    }

    @Test
    fun testMovePendingToCaught() {
        // Create dummy pending JPEG bytes
        val dummyBytes = "JPEG_DUMMY_PHOTO_DATA_12345".toByteArray()
        val (id, pendingFile) = photoStore.savePendingBytes(dummyBytes)
        assertTrue("Pending file should exist", pendingFile.exists())
        assertEquals("pending_catch", pendingFile.parentFile?.name)

        // Promote pending to caught
        val relativePath = photoStore.promotePending(id)
        assertEquals("catches/$id.jpg", relativePath)

        val caughtFile = photoStore.getCaughtFile(relativePath)
        assertTrue("Caught file should exist after move", caughtFile.exists())
        assertFalse("Pending file should no longer exist", pendingFile.exists())
        assertEquals("catches", caughtFile.parentFile?.name)
        assertArrayEquals("File content should be identical (no re-encode)", dummyBytes, caughtFile.readBytes())
    }

    @Test
    fun testStartupCleanupOfStalePendingFiles() {
        // Create 3 stale pending files
        val dummyBytes = "DUMMY".toByteArray()
        val (_, f1) = photoStore.savePendingBytes(dummyBytes)
        val (_, f2) = photoStore.savePendingBytes(dummyBytes)
        val (_, f3) = photoStore.savePendingBytes(dummyBytes)

        assertTrue(f1.exists())
        assertTrue(f2.exists())
        assertTrue(f3.exists())
        assertEquals(3, photoStore.pendingDir.listFiles()?.size)

        // Run cleanup
        photoStore.cleanupPending()

        val remaining = photoStore.pendingDir.listFiles() ?: emptyArray()
        assertEquals("All pending files should be cleaned up", 0, remaining.size)
        assertFalse(f1.exists())
        assertFalse(f2.exists())
        assertFalse(f3.exists())
    }

    @Test
    fun testPendingSaveRecoveryOnStartup() = runBlocking {
        // Insert two PENDING_SAVE records (as if app was killed mid-sheet)
        val id1 = UUID.randomUUID().toString()
        val id2 = UUID.randomUUID().toString()

        val catch1 = CatchEntity(
            id = id1,
            photoPath = "catches/$id1.jpg",
            caughtAt = 1000L,
            source = "CATCH",
            idRank = "species",
            idScientific = "Canis lupus",
            idCommon = "Domestic Dog",
            idBreed = "Golden Retriever",
            idConfidence = 0.95f,
            kindLabel = "Golden Retriever",
            tier = "COMMON",
            catchRate = 0.90,
            roll = 0.40,
            state = CatchState.PENDING_SAVE.name
        )
        val catch2 = CatchEntity(
            id = id2,
            photoPath = "catches/$id2.jpg",
            caughtAt = 2000L,
            source = "SCAN",
            idRank = "species",
            idScientific = "Aptenodytes forsteri",
            idCommon = "Emperor Penguin",
            idConfidence = 0.88f,
            kindLabel = "Emperor Penguin",
            tier = "RARE",
            catchRate = 0.45,
            roll = 0.20,
            state = CatchState.PENDING_SAVE.name
        )

        fakeDao.insert(catch1)
        fakeDao.insert(catch2)

        assertEquals(2, fakeDao.getAllPendingSave().size)
        assertEquals(0, fakeDao.getAllSaved().size)

        // Simulate app restart recovery
        repository.onAppStart()

        // Verify both are now SAVED
        assertEquals(0, fakeDao.getAllPendingSave().size)
        val saved = fakeDao.getAllSaved()
        assertEquals(2, saved.size)
        assertTrue(saved.all { it.state == CatchState.SAVED.name })
    }

    /**
     * In-memory implementation of CatchDao adhering to exact Room DAO contract.
     */
    private class FakeCatchDao : CatchDao {
        private val table = mutableMapOf<String, CatchEntity>()

        override suspend fun insert(entity: CatchEntity) {
            table[entity.id] = entity
        }

        override suspend fun update(entity: CatchEntity) {
            table[entity.id] = entity
        }

        override suspend fun delete(entity: CatchEntity) {
            table.remove(entity.id)
        }

        override suspend fun deleteById(id: String) {
            table.remove(id)
        }

        override suspend fun getById(id: String): CatchEntity? {
            return table[id]
        }

        override fun getAllSavedFlow(): Flow<List<CatchEntity>> {
            return flowOf(table.values.filter { it.state == CatchState.SAVED.name }.sortedByDescending { it.caughtAt })
        }

        override suspend fun getAllSaved(): List<CatchEntity> {
            return table.values.filter { it.state == CatchState.SAVED.name }.sortedByDescending { it.caughtAt }
        }

        override suspend fun getAllPendingSave(): List<CatchEntity> {
            return table.values.filter { it.state == CatchState.PENDING_SAVE.name }
        }

        override suspend fun recoverPendingSaves(): Int {
            var count = 0
            for ((id, entity) in table.entries.toList()) {
                if (entity.state == CatchState.PENDING_SAVE.name) {
                    table[id] = entity.copy(state = CatchState.SAVED.name)
                    count++
                }
            }
            return count
        }

        override fun getSavedCountFlow(): Flow<Int> {
            return flowOf(table.values.count { it.state == CatchState.SAVED.name })
        }

        override fun getUniqueKindsCountFlow(): Flow<Int> {
            return flowOf(table.values.filter { it.state == CatchState.SAVED.name }.map { it.kindLabel }.distinct().size)
        }

        override suspend fun countExistingCatches(speciesIndex: Int?, scientificName: String): Int {
            return table.values.count {
                it.state == CatchState.SAVED.name && (it.kindSpeciesIndex == speciesIndex || it.idScientific == scientificName)
            }
        }
    }
}
