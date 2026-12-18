package com.pokedex.animal.data.catches

import kotlinx.serialization.Serializable

enum class Tier {
    COMMON,
    UNCOMMON,
    RARE,
    EPIC,
    LEGENDARY
}

@Serializable
data class CatchRule(
    val taxon: String,
    val rank: String,
    val tier: String? = null,
    val comment: String? = null
)

@Serializable
data class CatchRatesConfig(
    val tiers: Map<String, Double>,
    val rules: List<CatchRule>,
    val rank_factor: Map<String, Double>
)

data class CatchOdds(
    val tier: Tier,
    val probability: Double,
    val matchedRule: String
)

data class CatchOutcome(
    val success: Boolean,
    val rollValue: Double,
    val threshold: Double,
    val tier: Tier
)
