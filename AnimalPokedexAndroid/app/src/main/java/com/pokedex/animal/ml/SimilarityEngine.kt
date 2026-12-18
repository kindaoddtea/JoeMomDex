package com.pokedex.animal.ml

import android.util.Half
import android.util.Log
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import kotlin.math.exp

private const val TAG = "SimilarityEngine"

data class NativeMatch(
    val index: Int,
    val similarity: Float,
    val probability: Float
)

/**
 * High-performance similarity engine for 447K species.
 * Uses ARM NEON C++ when pokedex_native is available.
 */
object SimilarityEngine {

    private var hasNative = false

    init {
        try {
            System.loadLibrary("pokedex_native")
            hasNative = true
            Log.i(TAG, "pokedex_native loaded successfully (ARM NEON enabled)")
        } catch (t: Throwable) {
            hasNative = false
            Log.e(TAG, "Failed to load pokedex_native library, falling back to JVM", t)
        }
    }

    private external fun nativeSearchTopK(
        queryArray: FloatArray,
        dbBuffer: FloatBuffer,
        numSpecies: Int,
        embedDim: Int,
        topK: Int,
        logitScale: Float
    ): FloatArray?

    private external fun nativeSearchTopKFp16(
        queryArray: FloatArray,
        dbBuffer: ByteBuffer,
        numSpecies: Int,
        embedDim: Int,
        topK: Int,
        logitScale: Float
    ): FloatArray?

    private external fun nativePreprocessBicubic(
        argbPixels: IntArray,
        srcW: Int,
        srcH: Int,
        targetSize: Int,
        mean: FloatArray,
        std: FloatArray,
        outChw: FloatArray
    ): Boolean

    val isNativeAvailable: Boolean get() = hasNative

    fun preprocessBicubic(
        pixels: IntArray,
        width: Int,
        height: Int,
        targetSize: Int,
        mean: FloatArray,
        std: FloatArray
    ): FloatArray? {
        if (!hasNative) return null
        val out = FloatArray(3 * targetSize * targetSize)
        return try {
            val ok = nativePreprocessBicubic(pixels, width, height, targetSize, mean, std, out)
            if (ok) out else null
        } catch (t: Throwable) {
            Log.e(TAG, "nativePreprocessBicubic failed", t)
            null
        }
    }

    fun searchTopKFp16(
        queryEmb: FloatArray,
        dbBuffer: ByteBuffer,
        numSpecies: Int,
        embedDim: Int = 768,
        topK: Int = 5,
        logitScale: Float = 100.0f
    ): List<NativeMatch> {
        if (hasNative) {
            val raw = nativeSearchTopKFp16(
                queryArray   = queryEmb,
                dbBuffer     = dbBuffer,
                numSpecies   = numSpecies,
                embedDim     = embedDim,
                topK         = topK,
                logitScale   = logitScale
            )
            if (raw != null && raw.isNotEmpty()) {
                val results = ArrayList<NativeMatch>(topK)
                val count = raw.size / 3
                for (i in 0 until count) {
                    val idx = raw[i * 3 + 0].toInt()
                    val sim = raw[i * 3 + 1]
                    val prob = raw[i * 3 + 2]
                    results.add(NativeMatch(index = idx, similarity = sim, probability = prob))
                }
                return results
            } else {
                Log.w(TAG, "nativeSearchTopKFp16 returned null; falling back to JVM FP16 search")
            }
        } else {
            Log.w(TAG, "pokedex_native not loaded; running on JVM FP16 search")
        }

        return jvmSearchTopKFp16(queryEmb, dbBuffer, numSpecies, embedDim, topK, logitScale)
    }

    fun searchTopK(
        queryEmb: FloatArray,
        dbBuffer: FloatBuffer,
        numSpecies: Int,
        embedDim: Int = 768,
        topK: Int = 5,
        logitScale: Float = 100.0f
    ): List<NativeMatch> {
        if (hasNative) {
            val raw = nativeSearchTopK(
                queryArray   = queryEmb,
                dbBuffer     = dbBuffer,
                numSpecies   = numSpecies,
                embedDim     = embedDim,
                topK         = topK,
                logitScale   = logitScale
            )
            if (raw != null && raw.isNotEmpty()) {
                val results = ArrayList<NativeMatch>(topK)
                val count = raw.size / 3
                for (i in 0 until count) {
                    val idx = raw[i * 3 + 0].toInt()
                    val sim = raw[i * 3 + 1]
                    val prob = raw[i * 3 + 2]
                    results.add(NativeMatch(index = idx, similarity = sim, probability = prob))
                }
                return results
            }
        }

        return jvmSearchTopK(queryEmb, dbBuffer, numSpecies, embedDim, topK, logitScale)
    }

    private fun jvmSearchTopKFp16(
        query: FloatArray,
        dbBuffer: ByteBuffer,
        numSpecies: Int,
        embedDim: Int,
        topK: Int,
        logitScale: Float
    ): List<NativeMatch> {
        dbBuffer.position(0)
        val shortBuf = dbBuffer.asShortBuffer()
        val chunkSize = 1024
        val chunk = ShortArray(chunkSize * embedDim)
        val similarities = FloatArray(numSpecies)

        var rowStart = 0
        var maxSim = -1e9f
        while (rowStart < numSpecies) {
            val count = minOf(chunkSize, numSpecies - rowStart)
            shortBuf.get(chunk, 0, count * embedDim)

            for (r in 0 until count) {
                var s = 0f
                val base = r * embedDim
                for (c in 0 until embedDim) {
                    val halfVal = Half.toFloat(chunk[base + c])
                    s += query[c] * halfVal
                }
                val idx = rowStart + r
                similarities[idx] = s
                if (s > maxSim) maxSim = s
            }
            rowStart += count
        }

        val topIndices = similarities.indices.sortedByDescending { similarities[it] }.take(topK)

        var sumExp = 0.0
        val topSims = topIndices.map { similarities[it] }
        val expSims = topSims.map { exp((logitScale * (it - maxSim)).toDouble()).toFloat() }
        for (i in 0 until numSpecies) {
            sumExp += exp((logitScale * (similarities[i] - maxSim)).toDouble())
        }

        return topIndices.mapIndexed { i, idx ->
            NativeMatch(
                index = idx,
                similarity = topSims[i],
                probability = (expSims[i] / sumExp).toFloat()
            )
        }
    }

    private fun jvmSearchTopK(
        query: FloatArray,
        dbBuffer: FloatBuffer,
        numSpecies: Int,
        embedDim: Int,
        topK: Int,
        logitScale: Float
    ): List<NativeMatch> {
        dbBuffer.position(0)
        val chunkSize = 1024
        val chunk = FloatArray(chunkSize * embedDim)
        val similarities = FloatArray(numSpecies)

        var rowStart = 0
        var maxSim = -1e9f
        while (rowStart < numSpecies) {
            val count = minOf(chunkSize, numSpecies - rowStart)
            dbBuffer.get(chunk, 0, count * embedDim)

            for (r in 0 until count) {
                var s = 0f
                val base = r * embedDim
                for (c in 0 until embedDim) {
                    s += query[c] * chunk[base + c]
                }
                val idx = rowStart + r
                similarities[idx] = s
                if (s > maxSim) maxSim = s
            }
            rowStart += count
        }

        val topIndices = similarities.indices.sortedByDescending { similarities[it] }.take(topK)

        var sumExp = 0.0
        val topSims = topIndices.map { similarities[it] }
        val expSims = topSims.map { exp((logitScale * (it - maxSim)).toDouble()).toFloat() }
        for (i in 0 until numSpecies) {
            sumExp += exp((logitScale * (similarities[i] - maxSim)).toDouble())
        }

        return topIndices.mapIndexed { i, idx ->
            NativeMatch(
                index = idx,
                similarity = topSims[i],
                probability = (expSims[i] / sumExp).toFloat()
            )
        }
    }
}

