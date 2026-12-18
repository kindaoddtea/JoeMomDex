package com.pokedex.animal.data.catches

import com.pokedex.animal.data.SpeciesRecord
import java.io.File

data class ScanCatchData(
    val pendingId: String,
    val pendingFile: File,
    val record: SpeciesRecord?,
    val resolvedCommon: String,
    val resolvedScientific: String,
    val rank: String,
    val confidence: Float,
    val isDomesticOverride: Boolean
)

sealed interface CatchFlowResult {
    data class Success(
        val entity: CatchEntity,
        val photoFile: File,
        val speciesRecord: SpeciesRecord?,
        val tier: Tier,
        val rollValue: Double,
        val threshold: Double
    ) : CatchFlowResult

    data class BrokeFree(
        val speciesRecord: SpeciesRecord?,
        val resolvedCommon: String,
        val tier: Tier,
        val rollValue: Double,
        val threshold: Double
    ) : CatchFlowResult

    data object NoLock : CatchFlowResult
}
