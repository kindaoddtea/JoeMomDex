package com.pokedex.animal.data.catches

import androidx.room.ColumnInfo
import androidx.room.Entity
import androidx.room.PrimaryKey

enum class CatchState {
    PENDING_SAVE,
    SAVED
}

@Entity(tableName = "catches")
data class CatchEntity(
    @PrimaryKey
    val id: String, // UUID
    @ColumnInfo(name = "photo_path")
    val photoPath: String, // relative to filesDir, e.g. "catches/<uuid>.jpg"
    @ColumnInfo(name = "caught_at")
    val caughtAt: Long, // epoch ms
    val source: String, // "CATCH" or "SCAN"
    @ColumnInfo(name = "id_rank")
    val idRank: String, // "species", "genus", "family"
    @ColumnInfo(name = "id_scientific")
    val idScientific: String,
    @ColumnInfo(name = "id_common")
    val idCommon: String? = null,
    @ColumnInfo(name = "id_breed")
    val idBreed: String? = null,
    @ColumnInfo(name = "id_species_index")
    val idSpeciesIndex: Int? = null,
    @ColumnInfo(name = "id_confidence")
    val idConfidence: Float,
    @ColumnInfo(name = "kind_label")
    val kindLabel: String,
    @ColumnInfo(name = "kind_species_index")
    val kindSpeciesIndex: Int? = null,
    val nickname: String? = null,
    val tier: String,
    @ColumnInfo(name = "catch_rate")
    val catchRate: Double,
    val roll: Double,
    val state: String = CatchState.PENDING_SAVE.name,
    @ColumnInfo(name = "model_version")
    val modelVersion: String = "bioclip2_b1_fp32"
)
