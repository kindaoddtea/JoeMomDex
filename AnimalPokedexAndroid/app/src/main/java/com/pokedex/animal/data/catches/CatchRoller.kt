package com.pokedex.animal.data.catches

import java.nio.ByteBuffer
import java.security.MessageDigest

object CatchRoller {

    /**
     * Deterministic roll calculated from photo bytes, species scientific name, and salt.
     * Guaranteed repeatable for identical inputs.
     */
    fun roll(photoJpegBytes: ByteArray, odds: CatchOdds, idScientific: String): CatchOutcome {
        val digest = MessageDigest.getInstance("SHA-256")
        digest.update(photoJpegBytes)
        digest.update(idScientific.toByteArray(Charsets.UTF_8))
        digest.update("joemomdex-catch-v1".toByteArray(Charsets.UTF_8))
        val hash = digest.digest()

        val buffer = ByteBuffer.wrap(hash)
        val rawLong = buffer.long
        // Standard uniform [0.0, 1.0) mapping from 53 high-order bits
        val u = (rawLong ushr 11).toDouble() / (1L shl 53).toDouble()
        val success = u < odds.probability

        return CatchOutcome(
            success = success,
            rollValue = u,
            threshold = odds.probability,
            tier = odds.tier
        )
    }
}
