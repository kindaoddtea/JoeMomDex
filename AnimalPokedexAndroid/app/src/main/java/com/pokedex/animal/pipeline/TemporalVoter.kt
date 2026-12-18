package com.pokedex.animal.pipeline

data class ConfirmedSpecies(
    val rank: String = "SPECIES",  // "SPECIES", "GENUS", "FAMILY"
    val species: String,
    val scientificName: String = species,
    val confidence: Float,
    val source: String,
    val speciesIndex: Int = -1,
    val timestamp: Long = System.currentTimeMillis(),
)

/**
 * Multi-frame accumulator & voting gate.
 * Eliminates artificial frame-spacing delays (reduced from 500ms to 80ms)
 * to support fast 200ms frame scanning on Snapdragon.
 */
class TemporalVoter(
    private val bufferSize: Int = 2,
    private val minConfidence: Float = 0.15f,
    private val cooldownMs: Long = 10_000L,
    private val minFrameSpacingMs: Long = 80L,
) {
    private val buffer = ArrayDeque<String>(bufferSize)
    private val bufferGenera = ArrayDeque<String>(bufferSize)
    private val bufferIndices = ArrayDeque<Int>(bufferSize)
    private val bufferTimes = ArrayDeque<Long>(bufferSize)
    private var lastConfirmed: ConfirmedSpecies? = null
    private var cooldownUntil: Long = 0L

    @Synchronized
    fun submit(
        species: String,
        confidence: Float,
        source: String,
        speciesIndex: Int = -1,
        genus: String = species.substringBefore(" ").lowercase(),
        genusConfidence: Float = confidence
    ): ConfirmedSpecies? {
        val now = System.currentTimeMillis()

        // Gate 1: confidence too low -> clear streak
        if (confidence < minConfidence && genusConfidence < 0.40f) {
            buffer.clear()
            bufferGenera.clear()
            bufferIndices.clear()
            bufferTimes.clear()
            return null
        }

        // Gate 2: cooldown
        if (now < cooldownUntil && (lastConfirmed?.species == species || lastConfirmed?.scientificName.equals(genus, ignoreCase = true))) {
            return null
        }

        // Gate 3: minimum frame spacing
        val lastTime = bufferTimes.lastOrNull()
        if (lastTime != null && (now - lastTime) < minFrameSpacingMs) {
            return null
        }

        // Append to rolling buffer
        if (buffer.size >= bufferSize) {
            buffer.removeFirst()
            bufferGenera.removeFirst()
            bufferIndices.removeFirst()
            bufferTimes.removeFirst()
        }
        buffer.addLast(species)
        bufferGenera.addLast(genus)
        bufferIndices.addLast(speciesIndex)
        bufferTimes.addLast(now)

        if (buffer.size < bufferSize) return null

        // Rank 1: Full species consensus
        if (buffer.toSet().size == 1) {
            val confirmed = ConfirmedSpecies(
                rank           = "SPECIES",
                species        = species,
                scientificName = species,
                confidence     = confidence,
                source         = source,
                speciesIndex   = speciesIndex,
                timestamp      = now
            )
            lastConfirmed = confirmed
            cooldownUntil = now + cooldownMs
            buffer.clear()
            bufferGenera.clear()
            bufferIndices.clear()
            bufferTimes.clear()
            return confirmed
        }

        // Rank 2: Genus consensus fallback (crucial for insects with sibling split)
        if (bufferGenera.toSet().size == 1 && genusConfidence >= 0.55f && genus.isNotEmpty()) {
            val cleanG = genus.replaceFirstChar(Char::uppercaseChar)
            val confirmed = ConfirmedSpecies(
                rank           = "GENUS",
                species        = "Genus $cleanG",
                scientificName = cleanG,
                confidence     = genusConfidence,
                source         = source,
                speciesIndex   = -1,
                timestamp      = now
            )
            lastConfirmed = confirmed
            cooldownUntil = now + cooldownMs
            buffer.clear()
            bufferGenera.clear()
            bufferIndices.clear()
            bufferTimes.clear()
            return confirmed
        }

        return null
    }

    @Synchronized
    fun reset() {
        buffer.clear()
        bufferGenera.clear()
        bufferIndices.clear()
        bufferTimes.clear()
        cooldownUntil = 0L
        lastConfirmed = null
    }

    val currentStreak: Int get() = buffer.size
    val isInCooldown: Boolean get() = System.currentTimeMillis() < cooldownUntil
    val lastSpecies: String? get() = lastConfirmed?.species
}
