package com.pokedex.animal.ml

import org.junit.Assert.*
import org.junit.Test
import java.io.File
import kotlin.math.abs

class SupervisedHeadsTest {

    @Test
    fun parseAndForwardSingleAndTwoLayerHeads() {
        val singleJson = """
            {"input_dim":2,"labels":["A","B"],"layers":[{"weight":[[2.0,0.0],[0.0,2.0]],"bias":[0.0,0.0]}]}
        """.trimIndent()
        val mlpJson = """
            {"input_dim":2,"labels":["Dog","Cat","Wild"],"layers":[
              {"weight":[[1.0,0.0],[0.0,1.0]],"bias":[0.0,0.0]},
              {"weight":[[2.0,-1.0],[-1.0,2.0],[0.0,0.0]],"bias":[0.1,0.0,-0.5]}
            ]}
        """.trimIndent()

        val heads = SupervisedHeads.fromJsonStrings(mlpJson, singleJson, singleJson)
        assertTrue(heads.isAvailable())

        val pSingle = heads.predictDogProbs(floatArrayOf(1.0f, 0.0f))!!
        assertEquals(2, pSingle.size)
        assertTrue("Expected class A > class B, got ${pSingle.toList()}", pSingle[0] > pSingle[1])
        assertEquals(1.0f, pSingle.sum(), 1e-4f)

        val gate = heads.predictGate(floatArrayOf(1.0f, 0.0f))!!
        assertTrue("Expected DOMESTIC_DOG highest for (1,0), got $gate", gate.domesticDogProb > gate.domesticCatProb)
        assertTrue("Expected DOMESTIC_DOG > WILD_ANIMAL", gate.domesticDogProb > gate.wildAnimalProb)
    }

    @Test
    fun realExportedV25AssetsLoadAndRunCleanly() {
        val assetsDir = listOf(
            File("src/main/assets"),
            File("app/src/main/assets"),
            File("AnimalPokedexAndroid/app/src/main/assets"),
        ).firstOrNull { it.exists() } ?: File("src/main/assets")
        val gateFile = File(assetsDir, "domestic_gate_v25.json")
        val dogFile = File(assetsDir, "dog_breed_head_v25.json")
        val catFile = File(assetsDir, "cat_breed_head_v25.json")
        assertTrue("Missing domestic_gate_v25.json", gateFile.exists())
        assertTrue("Missing dog_breed_head_v25.json", dogFile.exists())
        assertTrue("Missing cat_breed_head_v25.json", catFile.exists())

        val heads = SupervisedHeads.fromJsonStrings(
            gateFile.readText(),
            dogFile.readText(),
            catFile.readText(),
        )
        assertTrue(heads.isAvailable())
        assertEquals(listOf("DOMESTIC_DOG", "DOMESTIC_CAT", "WILD_ANIMAL"), heads.gateHead!!.labels)
        assertEquals(117, heads.dogHead!!.labels.size)
        assertEquals(12, heads.catHead!!.labels.size)

        val emb = FloatArray(1024) { i -> if (i % 2 == 0) 0.03125f else -0.03125f }
        val gate = heads.predictGate(emb)!!
        val dog = heads.predictDogProbs(emb)!!
        val cat = heads.predictCatProbs(emb)!!
        assertEquals(1.0f, gate.domesticDogProb + gate.domesticCatProb + gate.wildAnimalProb, 1e-3f)
        assertTrue(abs(dog.sum() - 1.0f) < 1e-3f)
        assertTrue(abs(cat.sum() - 1.0f) < 1e-3f)
        assertTrue(dog.none { it.isNaN() } && cat.none { it.isNaN() })
    }
}
