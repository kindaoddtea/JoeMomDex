package com.pokedex.animal.data.catches

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.util.UUID

private const val TAG = "PokedexCatch"

class PhotoStore(
    val cacheDir: File,
    val filesDir: File
) {
    constructor(context: Context) : this(context.cacheDir, context.filesDir)

    val pendingDir: File get() = File(cacheDir, "pending_catch").also { it.mkdirs() }
    val catchesDir: File get() = File(filesDir, "catches").also { it.mkdirs() }

    /**
     * Cleans up all pending files. Called on app startup, HOME, new scan, etc.
     */
    fun cleanupPending() {
        try {
            val files = pendingDir.listFiles() ?: emptyArray()
            for (f in files) {
                val name = f.name
                if (f.delete()) {
                    Log.i(TAG, "Deleted stale pending photo: $name")
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error cleaning up pending photos: ${e.message}")
        }
    }

    /**
     * Directly saves pending bytes (used for testing and direct byte pipeline).
     */
    fun savePendingBytes(bytes: ByteArray, customId: String? = null): Pair<String, File> {
        val id = customId ?: UUID.randomUUID().toString()
        val destFile = File(pendingDir, "$id.jpg")
        destFile.writeBytes(bytes)
        Log.i(TAG, "Created pending photo from bytes: ${destFile.name} (${bytes.size} bytes)")
        return id to destFile
    }

    /**
     * Saves a 360p (short-side) upright JPEG photo to pendingDir.
     * @param bitmap Raw source bitmap
     * @param rotationDegrees Rotation to apply to make upright
     * @param customId Optional pre-allocated UUID
     * @return Pair of photoId to pending File
     */
    fun savePending(bitmap: Bitmap, rotationDegrees: Int = 0, customId: String? = null): Pair<String, File> {
        val id = customId ?: UUID.randomUUID().toString()
        val destFile = File(pendingDir, "$id.jpg")

        // 1. Rotate if needed
        val rotated = if (rotationDegrees != 0) {
            val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        } else {
            bitmap
        }

        // 2. Scale so short side is 360px preserving aspect ratio
        val minDim = kotlin.math.min(rotated.width, rotated.height)
        val scale = 360f / minDim.coerceAtLeast(1)
        val targetW = Math.round(rotated.width * scale).coerceAtLeast(1)
        val targetH = Math.round(rotated.height * scale).coerceAtLeast(1)
        val scaled = Bitmap.createScaledBitmap(rotated, targetW, targetH, true)

        // 3. Encode JPEG quality 90
        FileOutputStream(destFile).use { out ->
            scaled.compress(Bitmap.CompressFormat.JPEG, 90, out)
            out.flush()
        }

        if (rotated !== bitmap) rotated.recycle()
        if (scaled !== rotated && scaled !== bitmap) scaled.recycle()

        Log.i(TAG, "Created pending photo: ${destFile.name} (${targetW}x${targetH}, ${destFile.length()} bytes)")
        return id to destFile
    }

    /**
     * Moves a pending photo to the permanent catches directory.
     * Returns the relative path to filesDir: "catches/<id>.jpg"
     */
    fun promotePending(id: String): String {
        val pendingFile = File(pendingDir, "$id.jpg")
        val caughtFile = File(catchesDir, "$id.jpg")

        if (!pendingFile.exists()) {
            throw IllegalStateException("Pending photo does not exist: ${pendingFile.absolutePath}")
        }

        // Atomic rename first, copy + delete fallback
        val success = pendingFile.renameTo(caughtFile) || run {
            pendingFile.copyTo(caughtFile, overwrite = true)
            pendingFile.delete()
        }

        if (!success || !caughtFile.exists()) {
            throw IllegalStateException("Failed to move pending photo to catches: ${caughtFile.absolutePath}")
        }

        Log.i(TAG, "Promoted photo from pending to caught: ${caughtFile.name} (${caughtFile.length()} bytes)")
        return "catches/$id.jpg"
    }

    /**
     * Deletes a pending photo by ID.
     */
    fun deletePending(id: String): Boolean {
        val file = File(pendingDir, "$id.jpg")
        if (file.exists()) {
            val deleted = file.delete()
            Log.i(TAG, "Deleted pending photo $id: $deleted")
            return deleted
        }
        return false
    }

    /**
     * Deletes a caught photo by relative path or ID.
     */
    fun deleteCaught(pathOrId: String): Boolean {
        val file = if (pathOrId.startsWith("catches/")) {
            File(filesDir, pathOrId)
        } else {
            File(catchesDir, "$pathOrId.jpg")
        }
        if (file.exists()) {
            val deleted = file.delete()
            Log.i(TAG, "Deleted caught photo ${file.name}: $deleted")
            return deleted
        }
        return false
    }

    fun getCaughtFile(relativePhotoPath: String): File {
        return File(filesDir, relativePhotoPath)
    }

    fun getPendingFile(id: String): File {
        return File(pendingDir, "$id.jpg")
    }
}
