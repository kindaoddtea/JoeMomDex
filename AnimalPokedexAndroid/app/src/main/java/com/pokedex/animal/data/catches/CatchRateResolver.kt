package com.pokedex.animal.data.catches

import android.content.Context
import com.pokedex.animal.data.SpeciesRecord
import kotlinx.serialization.json.Json

class CatchRateResolver(val config: CatchRatesConfig) {

    companion object {
        private val json = Json { ignoreUnknownKeys = true }

        fun fromJson(jsonString: String): CatchRateResolver {
            val config = json.decodeFromString<CatchRatesConfig>(jsonString)
            return CatchRateResolver(config)
        }

        fun fromAsset(context: Context): CatchRateResolver {
            val jsonString = context.assets.open("catch_rates.json").bufferedReader().use { it.readText() }
            return fromJson(jsonString)
        }
    }

    /**
     * Resolves catch odds given a species record, the taxonomic rank locked by the classifier,
     * and whether a domestic breed override occurred.
     *
     * Returns null if the taxon is uncatchable (e.g. Homo sapiens).
     */
    fun resolve(
        record: SpeciesRecord?,
        idRank: String = "species",
        isDomesticOverride: Boolean = false
    ): CatchOdds? {
        val tier: Tier
        val matchedRule: String

        if (isDomesticOverride) {
            tier = Tier.COMMON
            matchedRule = "domestic_override"
        } else if (record != null && record.scientificName.equals("Homo sapiens", ignoreCase = true)) {
            return null
        } else {
            var selectedTier: Tier? = null
            var matched: String? = null
            var isUncatchable = false

            if (record != null) {
                for (rule in config.rules) {
                    val recordValue = getTaxonForRank(record, rule.rank)
                    if (recordValue.isNotBlank() && recordValue.equals(rule.taxon, ignoreCase = true)) {
                        if (rule.tier == null) {
                            isUncatchable = true
                        } else {
                            selectedTier = Tier.valueOf(rule.tier.uppercase())
                            matched = rule.taxon
                        }
                        break
                    }
                }
            }

            if (isUncatchable) {
                return null
            }

            tier = selectedTier ?: Tier.COMMON
            matchedRule = matched ?: "fallback"
        }

        val baseProb = config.tiers[tier.name] ?: 0.85
        val factor = config.rank_factor[idRank.lowercase()] ?: 0.5
        val finalProb = (baseProb * factor).coerceIn(0.01, 0.95)

        return CatchOdds(
            tier = tier,
            probability = finalProb,
            matchedRule = matchedRule
        )
    }

    private fun getTaxonForRank(record: SpeciesRecord, rank: String): String {
        return when (rank.lowercase()) {
            "species" -> record.scientificName
            "genus" -> record.genus
            "family" -> record.family
            "order" -> record.orderName
            "class" -> record.className
            "phylum" -> record.phylum
            "kingdom" -> "Animalia"
            else -> ""
        }
    }
}
