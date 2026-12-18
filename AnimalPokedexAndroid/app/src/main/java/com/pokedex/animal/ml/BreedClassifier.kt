package com.pokedex.animal.ml

import ai.onnxruntime.*
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp

/**
 * Dog / cat breed classifier using a HuggingFace ViT exported to ONNX INT8.
 *
 * Identical preprocessing pipeline to BioCLIPClassifier (ImageNet normalization,
 * 224×224, CHW float32) — both models came from the same open_clip/ViT family.
 */
class BreedClassifier(
    modelPath: String,   // dog_breed_classifier_fp16.onnx or cat_breed_classifier_fp16.onnx
    labelsPath: String,  // dog_breed_labels.json or cat_breed_labels.json
    val animalType: String = "dog"
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    val labels: List<String>

    // HuggingFace / Google ViT normalization: mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5]
    private val mean = floatArrayOf(0.5f, 0.5f, 0.5f)
    private val std  = floatArrayOf(0.5f, 0.5f, 0.5f)

    init {
        val opts = OrtSession.SessionOptions().apply {
            // Avoid NNAPI USE_FP16 which degrades ViT LayerNorm/Softmax on Android 17 / SM8845
            try {
                val xnnpackMap = mapOf("intra_op_num_threads" to "4")
                addXnnpack(xnnpackMap)
            } catch (_: Exception) {}
            setIntraOpNumThreads(4)
            setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelPath, opts)
        labels  = Json.decodeFromString(File(labelsPath).readText())
    }

    suspend fun classify(bitmap: Bitmap): ClassificationResult = withContext(Dispatchers.Default) {
        val input  = preprocessImage(bitmap)
        val tensor = OnnxTensor.createTensor(env, input, longArrayOf(1, 3, 224, 224))
        val output = session.run(mapOf("pixel_values" to tensor))
        val logits = (output[0].value as Array<FloatArray>)[0]
        tensor.close(); output.close()

        val isDog = animalType.contains("dog", ignoreCase = true)
        val defaultName = if (isDog) "Domestic Dog" else "Domestic Cat"
        val genus = if (isDog) "Canis" else "Felis"

        // Guard against FP16 NaN/Inf logits
        if (logits.isEmpty() || logits.any { it.isNaN() || it.isInfinite() }) {
            android.util.Log.e("pokedex_ml", "BreedClassifier($animalType): NaN/Inf logits detected, failing route")
            return@withContext ClassificationResult(
                species    = defaultName,
                confidence = 0f,
                source     = if (isDog) "dog_breed" else "cat_breed",
                genus      = genus,
                isFailed   = true,
            )
        }

        // Temperature-scaled softmax (T = 0.60)
        val temperature = 0.60f
        val maxL  = logits.max()
        val exps  = logits.map { exp(((it - maxL) / temperature).toDouble()).toFloat() }
        val sumE  = exps.sum()
        val probs = exps.map { it / sumE }

        val bestIdx = probs.indices.maxByOrNull { probs[it] }!!
        val bestProb = probs[bestIdx]

        val rawLabel = labels.getOrElse(bestIdx) { "Unknown" }
        val formattedBreed = formatLabel(rawLabel, isDog)

        // Wild canid classes inside Stanford Dogs must not be treated as domestic dogs
        val wildSciOverride = if (isDog) WILD_DOG_SCIENTIFIC[rawLabel.lowercase()] else null
        val isWild = wildSciOverride != null

        // Never invent 0.85f when below threshold; mark as generic fallback so LivePipeline uses gate confidence
        val isGeneric = bestProb < 0.15f && !isWild
        val resolvedName = if (isGeneric) defaultName else formattedBreed

        val topKList = probs.indices
            .sortedByDescending { probs[it] }
            .take(5)
            .map { idx ->
                val l = labels.getOrElse(idx) { "Unknown" }
                formatLabel(l, isDog) to probs[idx]
            }

        android.util.Log.i("pokedex_ml", "BreedClassifier($animalType): raw=$rawLabel resolved=$resolvedName prob=${"%.1f".format(bestProb * 100)}% generic=$isGeneric wild=$isWild")

        ClassificationResult(
            species                = resolvedName,
            confidence             = bestProb,
            source                 = if (isDog) "dog_breed" else "cat_breed",
            genus                  = if (isWild) wildSciOverride!!.substringBefore(" ") else genus,
            speciesIndex           = -1,
            topK                   = topKList,
            genusConfidence        = bestProb,
            topGenus               = if (isWild) wildSciOverride!!.substringBefore(" ").lowercase() else genus,
            isGenericFallback      = isGeneric,
            scientificNameOverride = wildSciOverride,
            isWildOverride         = isWild,
        )
    }

    /**
     * Preprocesses a Bitmap to a [1, 3, 224, 224] CHW float tensor buffer.
     * Matches HuggingFace ViTImageProcessor (direct resize 224x224, no center crop)
     * with progressive halving on large stills to prevent aliasing.
     */
    private fun preprocessImage(bitmap: Bitmap): FloatBuffer {
        val targetSize = 224
        var current = bitmap
        val created = mutableListOf<Bitmap>()
        while (kotlin.math.min(current.width, current.height) > 512) {
            val next = Bitmap.createScaledBitmap(current, current.width / 2, current.height / 2, true)
            if (current !== bitmap) created.add(current)
            current = next
        }

        val scaled = Bitmap.createScaledBitmap(current, targetSize, targetSize, true)
        val pixels = IntArray(targetSize * targetSize)
        scaled.getPixels(pixels, 0, targetSize, 0, 0, targetSize, targetSize)

        if (scaled !== current && scaled !== bitmap) scaled.recycle()
        if (current !== bitmap) current.recycle()
        for (b in created) b.recycle()

        // Normalize channels and layout as CHW
        val buf = FloatBuffer.allocate(3 * targetSize * targetSize)
        for (c in 0..2) {
            for (p in pixels) {
                val channel = when (c) {
                    0 -> ((p shr 16) and 0xFF) / 255f
                    1 -> ((p shr 8) and 0xFF) / 255f
                    else -> (p and 0xFF) / 255f
                }
                buf.put((channel - mean[c]) / std[c])
            }
        }
        buf.rewind()
        return buf
    }

    private fun formatLabel(raw: String, isDog: Boolean): String {
        val key = raw.lowercase()
        if (isDog) {
            DOG_LABEL_FIXES[key]?.let { return it }
        } else {
            CAT_PATTERN_FIXES[key]?.let { return it }
        }
        return raw.replace('_', ' ')
            .split(" ")
            .filter { it.isNotEmpty() }
            .joinToString(" ") { it.replaceFirstChar(Char::uppercaseChar) }
    }

    companion object {
        private val WILD_DOG_SCIENTIFIC = mapOf(
            "dingo" to "Canis lupus",
            "dhole" to "Cuon alpinus",
            "african_hunting_dog" to "Lycaon pictus",
        )

        private val DOG_LABEL_FIXES = mapOf(
            "flat" to "Flat-Coated Retriever",
            "curly" to "Curly-Coated Retriever",
            "wire" to "Wire Fox Terrier",
            "soft" to "Soft-Coated Wheaten Terrier",
            "black" to "Black-and-Tan Coonhound",
            "shih" to "Shih Tzu",
            "german_short" to "German Shorthaired Pointer",
            "cardigan" to "Cardigan Welsh Corgi",
            "pembroke" to "Pembroke Welsh Corgi",
            "lhasa" to "Lhasa Apso",
            "chow" to "Chow Chow",
            "eskimo_dog" to "American Eskimo Dog",
            "pekinese" to "Pekingese",
            "boston_bull" to "Boston Terrier",
            "blenheim_spaniel" to "Cavalier King Charles Spaniel",
            "japanese_spaniel" to "Japanese Chin",
            "scotch_terrier" to "Scottish Terrier",
            "leonberg" to "Leonberger",
            "malinois" to "Belgian Malinois",
            "groenendael" to "Belgian Sheepdog",
            "entlebucher" to "Entlebucher Mountain Dog",
            "appenzeller" to "Appenzeller Sennenhund",
            "brabancon_griffon" to "Brussels Griffon",
            "mexican_hairless" to "Xoloitzcuintli",
            "walker_hound" to "Treeing Walker Coonhound",
            "redbone" to "Redbone Coonhound",
            "bluetick" to "Bluetick Coonhound",
            "african_hunting_dog" to "African Wild Dog",
        )

        private val CAT_PATTERN_FIXES = mapOf(
            "tiger" to "Domestic Cat (Tabby)",
            "tabby" to "Domestic Cat (Tabby)",
            "calico" to "Domestic Cat (Calico)",
            "dilute calico" to "Domestic Cat (Dilute Calico)",
            "tortoiseshell" to "Domestic Cat (Tortoiseshell)",
            "dilute tortoiseshell" to "Domestic Cat (Dilute Tortoiseshell)",
            "torbie" to "Domestic Cat (Torbie)",
            "tuxedo" to "Domestic Cat (Tuxedo)",
            "silver" to "Domestic Cat (Silver)",
            "chinchilla" to "Domestic Cat (Chinchilla)",
            "domestic short hair" to "Domestic Shorthair",
            "domestic medium hair" to "Domestic Medium Hair",
            "domestic long hair" to "Domestic Longhair",
        )
    }

    fun close() {
        try { session.close() } catch (_: Exception) {}
    }
}
