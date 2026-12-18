package com.pokedex.animal.pipeline

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy

/**
 * CameraX ImageAnalysis.Analyzer.
 * Throttles to one frame every [intervalMs] ms to match Dimensity 810's
 * BioCLIP inference time (~2-4s), then dispatches to LivePipeline via
 * a non-blocking coroutine call (no frame drop stalls).
 */
class FrameAnalyzer(
    private val pipeline: LivePipeline,
    private val intervalMs: Long = 150L,   // 150ms cadence for fast Snapdragon scanning
) : ImageAnalysis.Analyzer {

    private var lastAnalysisMs = 0L

    override fun analyze(image: ImageProxy) {
        val now = System.currentTimeMillis()
        if (now - lastAnalysisMs < intervalMs) {
            image.close()
            return
        }
        lastAnalysisMs = now

        // Use CameraX's built-in toBitmap() which correctly handles all
        // device-specific YUV_420_888 plane strides (fixes color scrambling
        // that was causing wrong species predictions on Dimensity 810).
        val bitmap = image.toBitmap().rotateIfNeeded(image.imageInfo.rotationDegrees)
        image.close()

        // Non-blocking dispatch to pipeline coroutine
        pipeline.classifyFrame(bitmap)
    }

    /**
     * Rotates the bitmap if the camera rotation is not 0.
     * CameraX rear cameras often produce 90° or 270° rotated frames.
     */
    private fun Bitmap.rotateIfNeeded(degrees: Int): Bitmap {
        if (degrees == 0) return this
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(this, 0, 0, width, height, matrix, true)
    }
}
