package com.pokedex.animal.ml

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.File

private const val TAG = "InferenceBackend"

enum class BackendType {
    QNN_HTP,
    XNNPACK_CPU,
    DEFAULT_CPU
}

/**
 * Intelligent hardware-accelerated inference backend for Snapdragon 8 Gen 5.
 *
 * Prioritizes:
 *  1. Qualcomm QNN HTP (Hexagon NPU) with FP16 precision, burst mode, and context caching.
 *  2. ARM NEON multi-threaded XNNPACK CPU execution.
 *  3. Default CPU fallback.
 */
class InferenceBackend(
    private val context: Context,
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
) {
    var activeBackend: BackendType = BackendType.DEFAULT_CPU
        private set

    /**
     * Creates an optimized OrtSession targeting Snapdragon NPU (QNN HTP)
     * with transparent fallback to multi-threaded XNNPACK ARM NEON.
     */
    fun createSession(
        modelPath: String,
        numThreads: Int = 4,
        cacheKey: String = "bioclip2_npu_ctx.bin"
    ): OrtSession {
        val cacheDir = File(context.cacheDir, "ort_qnn_cache").also { it.mkdirs() }
        val cacheFile = File(cacheDir, cacheKey)

        val availableProviders = try {
            OrtEnvironment.getAvailableProviders().map { it.name }
        } catch (_: Exception) { emptyList() }
        Log.i(TAG, "Available ORT providers: $availableProviders (model=${File(modelPath).name})")

        val isDynamicInt8 = modelPath.contains("_int8", ignoreCase = true)

        // Dynamic INT8 ViT executes fastest & most accurately via ORT MLAS ARMv8.2 dotprod (sdot),
        // avoiding QNN HTP FP16 quantization distortion and graph-partition CPU fallbacks.
        if (!isDynamicInt8 && availableProviders.any { it.contains("QNN", ignoreCase = true) }) {
            try {
                val qnnOpts = OrtSession.SessionOptions().apply {
                    val qnnMap = mapOf(
                        "backend_path" to "libQnnHtp.so",
                        "htp_performance_mode" to "burst",
                        "enable_htp_fp16_precision" to "1",
                        "htp_graph_finalization_optimization_mode" to "3",
                    )
                    addQnn(qnnMap)
                    addConfigEntry("ep.context_enable", "1")
                    addConfigEntry("ep.context_file_path", cacheFile.absolutePath)
                    setIntraOpNumThreads(numThreads)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                }
                val session = env.createSession(modelPath, qnnOpts)
                activeBackend = BackendType.QNN_HTP
                Log.i(TAG, "Successfully initialized Qualcomm Snapdragon QNN HTP (NPU) session")
                return session
            } catch (e: Exception) {
                Log.w(TAG, "QNN HTP NPU initialization failed: ${e.message}")
            }
        }

        // Standard multi-threaded ORT MLAS CPU (uses ARMv8.2 sdot for dynamic INT8)
        try {
            val cpuThreads = numThreads.coerceIn(1, 6)
            val defaultOpts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(cpuThreads)
                setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val session = env.createSession(modelPath, defaultOpts)
            activeBackend = BackendType.DEFAULT_CPU
            Log.i(TAG, "Initialized ORT MLAS CPU session ($cpuThreads threads)")
            return session
        } catch (e: Exception) {
            Log.w(TAG, "MLAS CPU failed, trying XNNPACK: ${e.message}")
        }

        // Attempt 3: XNNPACK fallback
        val xnnpackOpts = OrtSession.SessionOptions().apply {
            val xnnpackMap = mapOf("intra_op_num_threads" to numThreads.coerceAtMost(4).toString())
            addXnnpack(xnnpackMap)
            setIntraOpNumThreads(numThreads.coerceAtMost(4))
            setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        activeBackend = BackendType.XNNPACK_CPU
        return env.createSession(modelPath, xnnpackOpts)
    }
}
