package com.pokedex.animal.data.catches

import androidx.room.*
import kotlinx.coroutines.flow.Flow

@Dao
interface CatchDao {
    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(entity: CatchEntity)

    @Update
    suspend fun update(entity: CatchEntity)

    @Delete
    suspend fun delete(entity: CatchEntity)

    @Query("DELETE FROM catches WHERE id = :id")
    suspend fun deleteById(id: String)

    @Query("SELECT * FROM catches WHERE id = :id LIMIT 1")
    suspend fun getById(id: String): CatchEntity?

    @Query("SELECT * FROM catches WHERE state = 'SAVED' ORDER BY caught_at DESC")
    fun getAllSavedFlow(): Flow<List<CatchEntity>>

    @Query("SELECT * FROM catches WHERE state = 'SAVED' ORDER BY caught_at DESC")
    suspend fun getAllSaved(): List<CatchEntity>

    @Query("SELECT * FROM catches WHERE state = 'PENDING_SAVE'")
    suspend fun getAllPendingSave(): List<CatchEntity>

    @Query("UPDATE catches SET state = 'SAVED' WHERE state = 'PENDING_SAVE'")
    suspend fun recoverPendingSaves(): Int

    @Query("SELECT COUNT(*) FROM catches WHERE state = 'SAVED'")
    fun getSavedCountFlow(): Flow<Int>

    @Query("SELECT COUNT(DISTINCT kind_label) FROM catches WHERE state = 'SAVED'")
    fun getUniqueKindsCountFlow(): Flow<Int>

    @Query("SELECT COUNT(*) FROM catches WHERE state = 'SAVED' AND (kind_species_index = :speciesIndex OR id_scientific = :scientificName)")
    suspend fun countExistingCatches(speciesIndex: Int?, scientificName: String): Int
}
