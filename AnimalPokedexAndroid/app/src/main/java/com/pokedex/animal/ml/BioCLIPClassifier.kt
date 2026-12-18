package com.pokedex.animal.ml

import ai.onnxruntime.*
import android.graphics.Bitmap
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.sqrt

private const val TAG = "pokedex_ml"

data class ClassificationResult(
    val species: String,
    val confidence: Float,
    val source: String,   // "bioclip", "dog_breed", "cat_breed"
    val genus: String,
    val speciesIndex: Int = -1,
    val topK: List<Pair<String, Float>> = emptyList(),
    val genusConfidence: Float = confidence,
    val topGenus: String = genus,
    val isGenericFallback: Boolean = false,
    val isFailed: Boolean = false,
    val scientificNameOverride: String? = null,
    val isWildOverride: Boolean = false,
    val canisLupusMass: Float = 0f,
    val felisCatusMass: Float = 0f,
    val wildCanidMass: Float = 0f,
    val wildFelidMass: Float = 0f,
    val canisFamiliarisMass: Float = 0f,
    val anchorScores: Map<String, Float> = emptyMap(),
    val embedding: FloatArray = FloatArray(0),
)

/**
 * On-device BioCLIP 2 image encoder (ViT-L/14, 768-dim) + ARM NEON SimilarityEngine
 * across 447,233 Animalia species.
 */
class BioCLIPClassifier(
    modelPath: String,
    embeddingsPath: String,
    labelsPath: String,
    val logitScale: Float = 100.0f,
    backend: InferenceBackend? = null,
    private val anchorsMap: Map<String, FloatArray> = emptyMap(),
) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    // Memory-mapped FP32 embedding data buffer (for legacy FP32 npy)
    private val embBuffer: FloatBuffer?
    // Memory-mapped direct ByteBuffer over FP16 matrix (687 MB, zero allocation)
    private val embHalfBuffer: ByteBuffer?
    private val embRows: Int
    private val embCols: Int
    private val speciesLabels: List<String>

    // Precomputed exact index sets for domestic-vs-wild routing (replaces substring matching)
    private var canisLupusIdx: Int = -1
    private var felisCatusIdx: Int = -1
    private val canisFamiliarisIndices = HashSet<Int>(8)
    private val wildCanidIndices = HashSet<Int>(64)
    private val wildFelidIndices = HashSet<Int>(128)
    private val extinctIndices = HashSet<Int>(64)

    val embeddingDim: Int get() = embCols
    private val effectiveLogitScale: Float

    // CLIP ImageNet preprocessing constants
    private val mean = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
    private val std  = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)

    init {
        Log.i(TAG, "Initializing BioCLIP 2 Classifier (447K species)...")
        val t0 = System.nanoTime()

        session = if (backend != null) {
            backend.createSession(modelPath, numThreads = 6, cacheKey = "bioclip2_npu_ctx.bin")
        } else {
            val opts = OrtSession.SessionOptions().apply {
                try {
                    val xnnpackOpts = mutableMapOf<String, String>()
                    xnnpackOpts["intra_op_num_threads"] = "4"
                    addXnnpack(xnnpackOpts)
                    Log.i(TAG, "XNNPACK execution provider attached")
                } catch (e: Exception) {
                    Log.e(TAG, "Failed to load XNNPACK delegate, falling back to CPU", e)
                }
                setIntraOpNumThreads(4)
                setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            env.createSession(modelPath, opts)
        }
        val t1 = System.nanoTime()
        Log.i(TAG, "ONNX encoder session loaded in ${(t1 - t0) / 1_000_000}ms")

        val loaded = loadEmbeddings(embeddingsPath)
        embBuffer = loaded.floats
        embHalfBuffer = loaded.halves
        embRows = loaded.rows
        embCols = loaded.cols
        effectiveLogitScale = if (embCols == 1024 && logitScale == 100.0f) 98.8645f else logitScale
        Log.i(TAG, "Embeddings buffer ready: ${embRows} species × ${embCols} dims (logitScale=$effectiveLogitScale)")

        speciesLabels = loadLabels(labelsPath)
        require(embRows == speciesLabels.size) {
            "Mismatch: $embRows embeddings vs ${speciesLabels.size} labels"
        }
        buildRoutingIndexSets()
        val t2 = System.nanoTime()
        Log.i(TAG, "Init complete in ${(t2 - t0) / 1_000_000}ms (canisLupus=$canisLupusIdx, canisFamiliaris=${canisFamiliarisIndices.size}, felisCatus=$felisCatusIdx, wildCanids=${wildCanidIndices.size}, wildFelids=${wildFelidIndices.size})")
    }

    private fun buildRoutingIndexSets() {
        val wildCanidPrefixes = listOf("Canis ", "Vulpes ", "Lycaon ", "Cuon ", "Chrysocyon ", "Urocyon ", "Nyctereutes ", "Otocyon ", "Speothos ")
        val wildFelidPrefixes = listOf("Panthera ", "Acinonyx ", "Puma ", "Lynx ", "Leopardus ", "Caracal ", "Leptailurus ", "Neofelis ", "Felis ", "Prionailurus ", "Pardofelis ", "Catopuma ", "Herpailurus ")
        val knownExtinct = setOf(
            "Panthera spelaea", "Panthera gombaszoegensis", "Panthera zdanskyi",
            "Canis dirus", "Canis armbrusteri", "Canis edwardii",
            "Felis atrox", "Felis attica",
            "Thylacinus cynocephalus", "Smilodon fatalis", "Smilodon populator"
        )
        for (i in speciesLabels.indices) {
            val lbl = speciesLabels[i]
            when {
                lbl.equals("Canis lupus familiaris", ignoreCase = true) -> canisFamiliarisIndices.add(i)
                lbl.equals("Canis lupus", ignoreCase = true) -> canisLupusIdx = i
                lbl.equals("Felis catus", ignoreCase = true) -> felisCatusIdx = i
                wildCanidPrefixes.any { lbl.startsWith(it, ignoreCase = true) } -> wildCanidIndices.add(i)
                wildFelidPrefixes.any { lbl.startsWith(it, ignoreCase = true) } -> wildFelidIndices.add(i)
            }
            if (lbl in knownExtinct) {
                extinctIndices.add(i)
            }
        }
    }

    suspend fun classify(bitmap: Bitmap, topK: Int = 20): ClassificationResult =
        withContext(Dispatchers.Default) {
            val tTotal = System.nanoTime()

            // 1. Preprocess bitmap -> [1, 3, 224, 224] FloatBuffer
            val t0 = System.nanoTime()
            val input = preprocessImage(bitmap)
            val inputTensor = OnnxTensor.createTensor(env, input, longArrayOf(1, 3, 224, 224))
            val t1 = System.nanoTime()

            // 2. ONNX inference
            val output = session.run(mapOf("pixel_values" to inputTensor))
            val rawEmb = (output["image_embedding"].get().value as Array<FloatArray>)[0]
            val t2 = System.nanoTime()
            Log.d(TAG, "ONNX inference: ${(t2 - t1) / 1_000_000}ms, dim=${rawEmb.size}")

            // 3. L2-normalize image embedding
            var sumSq = 0.0
            for (v in rawEmb) {
                sumSq += (v * v).toDouble()
            }
            val norm = sqrt(sumSq).toFloat()
            val invNorm = 1.0f / max(norm, 1e-8f)
            val queryEmb = FloatArray(embCols) { i -> rawEmb[i] * invNorm }

            inputTensor.close()
            output.close()

            // 4. Fast ARM NEON dot products & full softmax across all 447K species
            val t3 = System.nanoTime()
            val matches = if (embHalfBuffer != null) {
                SimilarityEngine.searchTopKFp16(
                    queryEmb   = queryEmb,
                    dbBuffer   = embHalfBuffer,
                    numSpecies = embRows,
                    embedDim   = embCols,
                    topK       = topK,
                    logitScale = effectiveLogitScale
                )
            } else {
                SimilarityEngine.searchTopK(
                    queryEmb   = queryEmb,
                    dbBuffer   = embBuffer!!,
                    numSpecies = embRows,
                    embedDim   = embCols,
                    topK       = topK,
                    logitScale = effectiveLogitScale
                )
            }
            val t4 = System.nanoTime()
            Log.d(TAG, "SimilarityEngine (${embRows} species): ${(t4 - t3) / 1_000_000}ms")

            val filteredMatches = matches.filterNot { it.index in extinctIndices }.ifEmpty { matches }
            val topMatch = filteredMatches.firstOrNull() ?: NativeMatch(0, 0f, 0f)
            val secondMatch = filteredMatches.getOrNull(1)
            val bestLabel = speciesLabels.getOrElse(topMatch.index) { "Unknown" }
            val rawProb   = topMatch.probability
            val secondProb = secondMatch?.probability ?: 0f
            val genus     = bestLabel.substringBefore(" ").lowercase()

            // Calibrated confidence:
            // Avoid inflating flat/ambiguous tails via top-20 relative probability.
            // Use raw full-softmax probability boosted modestly only when top-1 has a decisive margin over top-2.
            val margin = (rawProb - secondProb).coerceAtLeast(0f)
            val topKSum = filteredMatches.sumOf { it.probability.toDouble() }.toFloat()
            val relativeProb = if (topKSum > 1e-6f) rawProb / topKSum else rawProb
            val calibratedConf = if (rawProb >= 0.35f) {
                rawProb.coerceIn(0f, 0.99f)
            } else {
                (rawProb + margin * 0.5f + relativeProb * 0.15f).coerceIn(0f, 0.99f)
            }

            // Group probability masses from top-20 matches using exact index sets
            var canisLupusMass = 0f
            var canisFamiliarisMass = 0f
            var felisCatusMass = 0f
            var wildCanidMass = 0f
            var wildFelidMass = 0f
            for (m in filteredMatches) {
                when (m.index) {
                    in canisFamiliarisIndices -> canisFamiliarisMass += m.probability
                    canisLupusIdx -> canisLupusMass += m.probability
                    felisCatusIdx -> felisCatusMass += m.probability
                    in wildCanidIndices -> wildCanidMass += m.probability
                    in wildFelidIndices -> wildFelidMass += m.probability
                }
            }

            // Compute domestic-vs-wild / OOD anchor dot products (if loaded)
            val anchorScores = if (anchorsMap.isNotEmpty()) {
                anchorsMap.mapValues { (_, anchorVec) ->
                    var dot = 0f
                    val len = minOf(queryEmb.size, anchorVec.size)
                    for (i in 0 until len) dot += queryEmb[i] * anchorVec[i]
                    dot
                }
            } else emptyMap()

            // Sum probabilities by genus across top candidates
            val genusRollup = mutableMapOf<String, Float>()
            for (m in filteredMatches) {
                val l = speciesLabels.getOrElse(m.index) { "" }
                val g = l.substringBefore(" ").lowercase()
                if (g.isNotEmpty()) {
                    genusRollup[g] = (genusRollup[g] ?: 0f) + m.probability
                }
            }
            val bestGenusEntry = genusRollup.maxByOrNull { it.value }
            val topGenus = bestGenusEntry?.key ?: genus
            val rawGenusConf = bestGenusEntry?.value ?: rawProb
            val genusRelative = if (topKSum > 1e-6f) rawGenusConf / topKSum else rawGenusConf
            val topGenusConf = maxOf(rawGenusConf, genusRelative * 0.65f).coerceIn(0f, 0.99f)

            val topKList = filteredMatches.map { m ->
                speciesLabels.getOrElse(m.index) { "" } to m.probability
            }

            val tEnd = System.nanoTime()
            Log.i(TAG, "classify() TOTAL: ${(tEnd - tTotal) / 1_000_000}ms -> $bestLabel (raw=${"%.1f".format(rawProb * 100)}%, cal=${"%.1f".format(calibratedConf * 100)}%), dogMass=${"%.2f".format(canisLupusMass)}, catMass=${"%.2f".format(felisCatusMass)}, wildCanid=${"%.2f".format(wildCanidMass)}, wildFelid=${"%.2f".format(wildFelidMass)}, anchors=$anchorScores")

            ClassificationResult(
                species         = bestLabel,
                confidence      = calibratedConf,
                source          = "bioclip",
                genus           = genus,
                speciesIndex    = topMatch.index,
                topK            = topKList,
                genusConfidence = topGenusConf,
                topGenus        = topGenus,
                canisLupusMass      = canisLupusMass,
                felisCatusMass      = felisCatusMass,
                wildCanidMass       = wildCanidMass,
                wildFelidMass       = wildFelidMass,
                canisFamiliarisMass = canisFamiliarisMass,
                anchorScores        = anchorScores,
                embedding           = queryEmb,
            )
        }

    /**
     * Preprocesses bitmap: PIL-exact native Catmull-Rom BICUBIC shortest-edge resize + center crop 224x224
     * + CLIP normalization (preserving crisp stripe/fur detail lost under Android bilinear downscaling).
     */
    private fun preprocessImage(bitmap: Bitmap): FloatBuffer {
        val sz = 224
        if (SimilarityEngine.isNativeAvailable) {
            val w = bitmap.width
            val h = bitmap.height
            val pixels = IntArray(w * h)
            bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
            val chw = SimilarityEngine.preprocessBicubic(pixels, w, h, sz, mean, std)
            if (chw != null) {
                return FloatBuffer.wrap(chw)
            }
        }

        // Kotlin fallback when native library is unavailable
        var current = bitmap
        val created = mutableListOf<Bitmap>()
        while (kotlin.math.min(current.width, current.height) > 900) {
            val next = Bitmap.createScaledBitmap(current, current.width / 2, current.height / 2, true)
            if (current !== bitmap) created.add(current)
            current = next
        }

        val scale = sz.toFloat() / kotlin.math.min(current.width, current.height)
        val sw = Math.round(current.width * scale).coerceAtLeast(sz)
        val sh = Math.round(current.height * scale).coerceAtLeast(sz)

        val scaled = Bitmap.createScaledBitmap(current, sw, sh, true)
        val x0 = (sw - sz) / 2
        val y0 = (sh - sz) / 2
        val pixels = IntArray(sz * sz)
        scaled.getPixels(pixels, 0, sz, x0, y0, sz, sz)

        if (scaled !== current && scaled !== bitmap) scaled.recycle()
        if (current !== bitmap) current.recycle()
        for (b in created) b.recycle()

        val buf = FloatBuffer.allocate(3 * sz * sz)
        for (c in 0..2) {
            for (p in pixels) {
                val v = when (c) {
                    0 -> ((p shr 16) and 0xFF) / 255f
                    1 -> ((p shr 8) and 0xFF) / 255f
                    else -> (p and 0xFF) / 255f
                }
                buf.put((v - mean[c]) / std[c])
            }
        }
        buf.rewind()
        return buf
    }

    private data class BufferResult(
        val floats: FloatBuffer?,
        val halves: ByteBuffer?,
        val rows: Int,
        val cols: Int
    )

    /**
     * Loads .npy embeddings into a direct buffer for native C++ NEON access.
     * Mmaps FP16 .npy arrays in place with zero memory overhead.
     */
    private fun loadEmbeddings(path: String): BufferResult {
        val raf = RandomAccessFile(path, "r")
        val ch = raf.channel

        val headerBuf = ByteArray(256)
        raf.readFully(headerBuf, 0, 256.coerceAtMost(raf.length().toInt()))

        val majorVersion = headerBuf[6].toInt() and 0xFF
        val headerLenOffset = if (majorVersion >= 2) 12 else 10
        val hdrLen = if (majorVersion >= 2) {
            (headerBuf[8].toInt() and 0xFF) or
            ((headerBuf[9].toInt() and 0xFF) shl 8) or
            ((headerBuf[10].toInt() and 0xFF) shl 16) or
            ((headerBuf[11].toInt() and 0xFF) shl 24)
        } else {
            (headerBuf[8].toInt() and 0xFF) or
            ((headerBuf[9].toInt() and 0xFF) shl 8)
        }

        val hdrStr = String(headerBuf, headerLenOffset, hdrLen.coerceAtMost(256 - headerLenOffset))
        val shapeMatch = Regex("""'shape':\s*\((\d+),\s*(\d+)\)""").find(hdrStr)
            ?: error("Cannot parse .npy shape: $hdrStr")
        val rows = shapeMatch.groupValues[1].toInt()
        val cols = shapeMatch.groupValues[2].toInt()
        val isFp16 = hdrStr.contains("'descr': '<f2'") || hdrStr.contains("'descr': '|f2'")

        val dataOffset = (headerLenOffset + hdrLen).toLong()

        if (!isFp16) {
            // Direct FP32 memory-map
            val dataLen = rows.toLong() * cols * 4
            val mmap = ch.map(FileChannel.MapMode.READ_ONLY, dataOffset, dataLen)
            mmap.order(ByteOrder.LITTLE_ENDIAN)
            raf.close()
            return BufferResult(mmap.asFloatBuffer(), null, rows, cols)
        } else {
            // Direct FP16 memory-map: mmap in place, zero JVM memory allocation!
            Log.i(TAG, "Memory-mapping FP16 embeddings ($rows x $cols) for native NEON search...")
            val mmapFp16 = ch.map(FileChannel.MapMode.READ_ONLY, dataOffset, rows.toLong() * cols * 2)
            mmapFp16.order(ByteOrder.LITTLE_ENDIAN)
            try { mmapFp16.load() } catch (_: Throwable) {}
            raf.close()
            Log.i(TAG, "FP16 embeddings mapped in place successfully.")
            return BufferResult(null, mmapFp16, rows, cols)
        }
    }

    private fun loadLabels(path: String): List<String> =
        Json.decodeFromString<List<String>>(File(path).readText())

    fun close() {
        session.close()
        // Do NOT close env: OrtEnvironment is a shared singleton used by breed classifiers as well
    }
}
