package com.pokedex.animal.data.catches

import android.content.Context
import android.util.Log
import kotlinx.coroutines.flow.Flow
import java.io.File

private const val TAG = "PokedexCatch"

class CatchRepository(
    val dao: CatchDao,
    val photoStore: PhotoStore
) {
    companion object {
        @Volatile
        private var INSTANCE: CatchRepository? = null

        fun getInstance(context: Context): CatchRepository {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: run {
                    val db = CatchDatabase.getInstance(context)
                    val store = PhotoStore(context)
                    CatchRepository(db.catchDao(), store).also { INSTANCE = it }
                }
            }
        }
    }

    /**
     * On app startup:
     * 1. Recovers any PENDING_SAVE rows to SAVED (so a catch won is never lost).
     * 2. Cleans up any stale pending photos from cacheDir/pending_catch.
     */
    suspend fun onAppStart() {
        val recoveredCount = dao.recoverPendingSaves()
        if (recoveredCount > 0) {
            Log.i(TAG, "Recovered $recoveredCount PENDING_SAVE catches to SAVED on startup")
        }
        photoStore.cleanupPending()
    }

    /**
     * Inserts an immediate PENDING_SAVE record and promotes the photo from pending to caught.
     */
    suspend fun recordSuccessfulCatch(
        id: String,
        source: String, // "CATCH" or "SCAN"
        idRank: String,
        idScientific: String,
        idCommon: String?,
        idBreed: String?,
        idSpeciesIndex: Int?,
        idConfidence: Float,
        kindLabel: String,
        kindSpeciesIndex: Int?,
        nickname: String? = null,
        tier: String,
        catchRate: Double,
        roll: Double,
        modelVersion: String = "bioclip2_b1_fp32"
    ): CatchEntity {
        val relativePhotoPath = photoStore.promotePending(id)
        val entity = CatchEntity(
            id = id,
            photoPath = relativePhotoPath,
            caughtAt = System.currentTimeMillis(),
            source = source,
            idRank = idRank,
            idScientific = idScientific,
            idCommon = idCommon,
            idBreed = idBreed,
            idSpeciesIndex = idSpeciesIndex,
            idConfidence = idConfidence,
            kindLabel = kindLabel,
            kindSpeciesIndex = kindSpeciesIndex,
            nickname = nickname?.trim()?.take(24)?.ifEmpty { null },
            tier = tier,
            catchRate = catchRate,
            roll = roll,
            state = CatchState.PENDING_SAVE.name,
            modelVersion = modelVersion
        )
        dao.insert(entity)
        Log.i(TAG, "Recorded successful catch: $id (${entity.kindLabel}, state=PENDING_SAVE)")
        return entity
    }

    /**
     * Confirms the save sheet, moving state from PENDING_SAVE to SAVED with user edits.
     */
    suspend fun saveCatch(
        id: String,
        kindLabel: String,
        kindSpeciesIndex: Int?,
        nickname: String?
    ) {
        val existing = dao.getById(id) ?: return
        val updated = existing.copy(
            kindLabel = kindLabel.trim().ifEmpty { existing.kindLabel },
            kindSpeciesIndex = kindSpeciesIndex,
            nickname = nickname?.trim()?.take(24)?.ifEmpty { null },
            state = CatchState.SAVED.name
        )
        dao.update(updated)
        Log.i(TAG, "Saved catch confirmed: $id (${updated.kindLabel}, nickname=${updated.nickname})")
    }

    /**
     * Release catch: deletes the entity from DB and deletes the photo file.
     */
    suspend fun releaseCatch(id: String) {
        val existing = dao.getById(id)
        if (existing != null) {
            dao.delete(existing)
            photoStore.deleteCaught(existing.photoPath)
            Log.i(TAG, "Released catch: $id (deleted row and photo)")
        } else {
            // Safety: also check if a pending photo exists with this id
            photoStore.deletePending(id)
            photoStore.deleteCaught(id)
        }
    }

    suspend fun getById(id: String): CatchEntity? = dao.getById(id)

    fun getAllSavedFlow(): Flow<List<CatchEntity>> = dao.getAllSavedFlow()

    suspend fun getAllSaved(): List<CatchEntity> = dao.getAllSaved()

    fun getSavedCountFlow(): Flow<Int> = dao.getSavedCountFlow()

    fun getUniqueKindsCountFlow(): Flow<Int> = dao.getUniqueKindsCountFlow()

    suspend fun isNewSpecies(kindSpeciesIndex: Int?, scientificName: String): Boolean {
        val count = dao.countExistingCatches(kindSpeciesIndex, scientificName)
        return count == 0
    }
}
