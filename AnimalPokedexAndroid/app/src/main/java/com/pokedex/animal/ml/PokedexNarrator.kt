package com.pokedex.animal.ml

import android.content.Context
import android.util.Log
import com.pokedex.animal.data.SpeciesDb
import com.pokedex.animal.data.SpeciesRecord
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

private const val TAG = "PokedexNarrator"

@Serializable
data class FactJson(
    val d: String = "",
    val t: String = "",
    val f: String = ""
)

/**
 * Pokédex narration powered by SpeciesDb (SQLite 447K Animalia records)
 * and species_facts.json with natural wildlife encyclopedic fallback.
 */
class PokedexNarrator(
    private val context: Context,
    private val speciesDb: SpeciesDb? = null,
    private val modelPath: String = "",
) {
    private val jsonParser = Json { ignoreUnknownKeys = true }
    private val factsMap: Map<String, FactJson> by lazy {
        try {
            val jsonStr = context.assets.open("species_facts.json").bufferedReader().use { it.readText() }
            jsonParser.decodeFromString<Map<String, FactJson>>(jsonStr)
        } catch (e: Exception) {
            Log.w(TAG, "Failed to load species_facts.json asset: ${e.message}")
            emptyMap()
        }
    }

    /**
     * Emits a two-sentence Pokédex entry sentence-by-sentence so TTS can
     * pipeline sentence 1 while sentence 2 is queued.
     */
    fun generateStreaming(species: String, index: Int = -1, scientificName: String = ""): Flow<String> = flow {
        collectSentences(species, index, scientificName).forEach { emit(it) }
    }

    /**
     * Eagerly collects narration sentences into a List<String>.
     */
    fun collectSentences(species: String, index: Int = -1, scientificName: String = ""): List<String> {
        val displayName = species.split(" ").joinToString(" ") { it.replaceFirstChar(Char::uppercaseChar) }

        // 1. Check in-memory factsMap (covers dog & cat breeds and iconic animals)
        val factFromMap = factsMap[species]
            ?: factsMap[displayName]
            ?: (if (scientificName.isNotEmpty()) factsMap[scientificName] else null)
            ?: factsMap.entries.firstOrNull { it.key.equals(species, ignoreCase = true) }?.value

        if (factFromMap != null && factFromMap.f.isNotEmpty()) {
            val desc = factFromMap.d.ifEmpty { "Notable Animal" }
            return listOf(
                "$displayName. The $desc.",
                factFromMap.f
            )
        }

        // 2. Check SQLite SpeciesDb
        val record: SpeciesRecord? = if (index >= 0 && speciesDb != null) {
            speciesDb.getById(index)
        } else if (speciesDb != null) {
            val bySci = if (scientificName.isNotEmpty()) speciesDb.getByScientificName(scientificName) else null
            bySci ?: speciesDb.getByScientificName(species) ?: speciesDb.getByCommonName(species)
        } else {
            null
        }

        if (record != null && record.fact.isNotEmpty()) {
            val desc = record.descriptor.ifEmpty { record.commonName.ifEmpty { "Wild Animal" } }
            return listOf(
                "$displayName. The $desc.",
                record.fact
            )
        }

        // 3. Fallback: natural encyclopedic prose
        val genus = if (scientificName.isNotEmpty()) scientificName.substringBefore(" ") else species.substringBefore(" ")
        val (fallbackD, fallbackF) = naturalProseFallback(genus, displayName)
        return listOf("$displayName. The $fallbackD.", fallbackF)
    }

    private fun naturalProseFallback(genus: String, species: String): Pair<String, String> {
        val g = genus.lowercase()
        return when {
            g in setOf("canis", "vulpes", "lycaon", "cuon") ->
                "Canid Carnivore" to "A member of the Canidae family, renowned for stamina, social communication, and keen sensory hunting skills."
            g in setOf("felis", "panthera", "acinonyx", "puma", "lynx", "leopardus") ->
                "Felid Predator" to "A member of the Felidae family, among the most specialised carnivorous mammals with agile reflexes and sharp night vision."
            g in setOf("ursus", "ailuropoda", "helarctos", "melursus") ->
                "Ursid Mammal" to "A heavy-bodied mammal with dense insulating fur, powerful paws, and a keen sense of smell."
            g in setOf("aptenodytes", "pygoscelis", "eudyptes", "spheniscus") ->
                "Aquatic Seabird" to "A flightless marine bird with dense waterproof plumage and hydrodynamic flippers engineered for ocean navigation."
            g in setOf("aquila", "haliaeetus", "falco", "buteo", "accipiter") ->
                "Raptor" to "A powerful predatory bird possessing keen stereoscopic vision, curved talons, and high-speed aerial agility."
            g in setOf("bubo", "tyto", "strix", "athene") ->
                "Nocturnal Owl" to "A silent predatory bird equipped with specialized fringe feathers that muffle flight sounds and a facial disc for acute hearing."
            g in setOf("balaenoptera", "megaptera", "orcinus", "tursiops", "physeter") ->
                "Marine Cetacean" to "An intelligent air-breathing mammal that navigates global ocean currents and communicates across long underwater distances."
            g in setOf("crocodylus", "alligator", "gavialis") ->
                "Ancient Crocodilian" to "A large semi-aquatic predatory reptile that has thrived since the Mesozoic, armed with powerful crushing jaws and armored osteoderm scales."
            g in setOf("chelonia", "dermochelys", "geochelone", "testudo") ->
                "Shelled Chelonian" to "An ancient reptile armored with a protective bony shell, remarkably resilient across terrestrial and marine habitats."
            g in setOf("danaus", "papilio", "attacus", "actias", "morpho") ->
                "Lepidopteran" to "A winged insect celebrated for complete metamorphosis, featuring microscopic powder-like scales across its broad wings."
            g in setOf("apis", "bombus", "paraponera", "formica") ->
                "Social Invertebrate" to "An ecologically vital insect known for intricate colony teamwork, navigation, and vital pollination roles."
            else ->
                "Wild Animal" to "A distinctive animal of the natural world, exhibiting specialized evolutionary traits honed for its native habitat."
        }
    }

    fun close() {
        speciesDb?.close()
    }
}

