package com.pokedex.animal.data.catches

import com.pokedex.animal.data.SpeciesRecord
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.util.Random

class CatchOddsTest {

    private lateinit var resolver: CatchRateResolver

    @Before
    fun setUp() {
        val file = listOf(
            File("src/main/assets/catch_rates.json"),
            File("app/src/main/assets/catch_rates.json")
        ).firstOrNull { it.exists() } ?: error("catch_rates.json not found in test search paths")
        val jsonString = file.readText()
        resolver = CatchRateResolver.fromJson(jsonString)
    }

    @Test
    fun testRulePrecedenceDomesticDog() {
        val dogRecord = SpeciesRecord(
            id = 1,
            scientificName = "Canis lupus familiaris",
            commonName = "Domestic Dog",
            genus = "Canis",
            family = "Canidae",
            orderName = "Carnivora",
            className = "Mammalia",
            phylum = "Chordata",
            descriptor = "A faithful canine companion.",
            fact = "Canines have exceptional hearing and olfaction."
        )

        val odds = resolver.resolve(dogRecord, idRank = "species", isDomesticOverride = false)
        assertNotNull("Domestic dog should be catchable", odds)
        assertEquals("Domestic dog must resolve to COMMON, not Carnivora RARE", Tier.COMMON, odds!!.tier)
        assertEquals("Canis lupus familiaris", odds.matchedRule)
        assertEquals(0.85, odds.probability, 0.0001)
    }

    @Test
    fun testPantheraTigrisLegendary() {
        val tigerRecord = SpeciesRecord(
            id = 2,
            scientificName = "Panthera tigris",
            commonName = "Tiger",
            genus = "Panthera",
            family = "Felidae",
            orderName = "Carnivora",
            className = "Mammalia",
            phylum = "Chordata",
            descriptor = "The largest living cat species.",
            fact = "Tigers have distinctive reddish-orange coats with dark vertical stripes."
        )

        val odds = resolver.resolve(tigerRecord, idRank = "species")
        assertNotNull("Tiger should be catchable", odds)
        assertEquals("Tiger must resolve to LEGENDARY", Tier.LEGENDARY, odds!!.tier)
        assertEquals("Panthera tigris", odds.matchedRule)
        assertEquals(0.05, odds.probability, 0.0001)
    }

    @Test
    fun testUnknownBeetleInsectaCommon() {
        val beetleRecord = SpeciesRecord(
            id = 3,
            scientificName = "Unknownus beetlus",
            commonName = "Cryptic Beetle",
            genus = "Unknownus",
            family = "Unknownidae",
            orderName = "Coleoptera",
            className = "Insecta",
            phylum = "Arthropoda",
            descriptor = "A secretive woodland beetle.",
            fact = "Beetles make up roughly a quarter of all known animal species."
        )

        val odds = resolver.resolve(beetleRecord, idRank = "species")
        assertNotNull("Beetle should be catchable", odds)
        assertEquals("Unknown beetle must resolve to COMMON via Insecta class", Tier.COMMON, odds!!.tier)
        assertEquals("Insecta", odds.matchedRule)
        assertEquals(0.85, odds.probability, 0.0001)
    }

    @Test
    fun testGenusRankFactorReduction() {
        val beetleRecord = SpeciesRecord(
            id = 4,
            scientificName = "Unknownus beetlus",
            commonName = "Cryptic Beetle",
            genus = "Unknownus",
            family = "Unknownidae",
            orderName = "Coleoptera",
            className = "Insecta",
            phylum = "Arthropoda",
            descriptor = "",
            fact = ""
        )

        val oddsSpecies = resolver.resolve(beetleRecord, idRank = "species")!!
        val oddsGenus = resolver.resolve(beetleRecord, idRank = "genus")!!

        assertEquals(0.85, oddsSpecies.probability, 0.0001)
        // Base 0.85 * 0.85 rank factor = 0.7225
        assertEquals(0.7225, oddsGenus.probability, 0.0001)
    }

    @Test
    fun testHomoSapiensUncatchable() {
        val humanRecord = SpeciesRecord(
            id = 5,
            scientificName = "Homo sapiens",
            commonName = "Human",
            genus = "Homo",
            family = "Hominidae",
            orderName = "Primates",
            className = "Mammalia",
            phylum = "Chordata",
            descriptor = "Bipedal hominid.",
            fact = "Humans are highly social primates."
        )

        val odds = resolver.resolve(humanRecord, idRank = "species")
        assertNull("Homo sapiens must return null (uncatchable)", odds)
    }

    @Test
    fun testRollDeterminism() {
        val photoBytes = ByteArray(1024) { (it % 256).toByte() }
        val odds = CatchOdds(tier = Tier.LEGENDARY, probability = 0.05, matchedRule = "Panthera tigris")
        val idScientific = "Panthera tigris"

        val firstOutcome = CatchRoller.roll(photoBytes, odds, idScientific)

        for (i in 1..1000) {
            val repeatOutcome = CatchRoller.roll(photoBytes, odds, idScientific)
            assertEquals("Roll success outcome must be identical 1000x", firstOutcome.success, repeatOutcome.success)
            assertEquals("Roll value must be identical 1000x", firstOutcome.rollValue, repeatOutcome.rollValue, 0.0)
        }
    }

    @Test
    fun testUniformityAcrossTiers() {
        val random = Random(42) // Fixed seed for reproducible test suite
        val trials = 10_000

        for (tier in Tier.entries) {
            val prob = resolver.config.tiers[tier.name] ?: error("Missing tier ${tier.name}")
            val odds = CatchOdds(tier = tier, probability = prob, matchedRule = "test")

            var successCount = 0
            for (i in 0 until trials) {
                val photoBytes = ByteArray(16)
                random.nextBytes(photoBytes)
                val idScientific = "Species_Test_$i"
                val outcome = CatchRoller.roll(photoBytes, odds, idScientific)
                if (outcome.success) {
                    successCount++
                }
            }

            val empiricalRate = successCount.toDouble() / trials.toDouble()
            val diff = Math.abs(empiricalRate - prob)
            assertTrue(
                "Empirical catch rate $empiricalRate for tier $tier must be within +-1.5% of $prob (diff: $diff)",
                diff <= 0.015
            )
        }
    }
}
