package com.pokedex.animal.data

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit

data class ModelFile(
    val filename: String,
    val url: String,
    val sizeMB: Int,
)

/**
 * Manages first-launch model downloads to app's private files directory.
 *
 * Models are hosted on HuggingFace. Update the URLs below once you've
 * uploaded the exported_models/ folder to a HuggingFace repo:
 *   https://huggingface.co/new  →  create "animal-pokedex-models" (public, no license)
 *   Upload each file via the web UI or with huggingface-cli.
 */
class ModelManager(private val context: Context) {

    companion object {
        private const val HF_BASE =
            "https://huggingface.co/kindaoddtea/animal-pokedex-models/resolve/main"
        private const val PIPER_BASE =
            "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium"
    }

    private val models = listOf(
        ModelFile("bioclip25_image_encoder_b1_int8.onnx",      "$HF_BASE/bioclip25_image_encoder_b1_int8.onnx",       640),
        // 447,085 Animalia species 1024D BioCLIP 2.5 text embeddings (FP16)
        ModelFile("animal_embeddings_v25_fp16.npy",            "$HF_BASE/animal_embeddings_v25_fp16.npy",            916),
        ModelFile("animal_labels_v25.json",                    "$HF_BASE/animal_labels_v25.json",                    10),
        // Offline SQLite database for O(1) indexed facts across 447,085 species
        ModelFile("species_v25.db",                            "$HF_BASE/species_v25.db",                            137),
        ModelFile("dog_breed_classifier_fp16.onnx",            "$HF_BASE/dog_breed_classifier_fp16.onnx",            173),
        ModelFile("dog_breed_labels.json",                     "$HF_BASE/dog_breed_labels.json",                     1),
    )

    val modelsDir: File get() = File(context.filesDir, "models").also { it.mkdirs() }

    private val _progress    = MutableStateFlow(0f)
    val progress: StateFlow<Float> = _progress

    private val _currentFile = MutableStateFlow("")
    val currentFile: StateFlow<String> = _currentFile

    private val _totalSizeMB = MutableStateFlow(models.sumOf { it.sizeMB })
    val totalSizeMB: StateFlow<Int> = _totalSizeMB

    fun isUsingBioClip25(): Boolean {
        val hasV25Encoder = File(modelsDir, "bioclip25_image_encoder_b1_int8.onnx").exists() ||
            (File(modelsDir, "bioclip25_image_encoder_b1_fp16.onnx").exists() &&
                File(modelsDir, "bioclip25_image_encoder_b1_fp16.onnx.data").exists()) ||
            File(modelsDir, "bioclip25_image_encoder_b1_fp32.onnx").exists()
        return hasV25Encoder &&
            File(modelsDir, "animal_embeddings_v25_fp16.npy").exists() &&
            File(modelsDir, "animal_labels_v25.json").exists()
    }

    fun areModelsReady(): Boolean {
        if (isUsingBioClip25()) return true
        // Fallback if legacy BioCLIP 2 447K models exist on disk
        val hasEncoder = File(modelsDir, "bioclip2_image_encoder_b1_fp32.onnx").exists() ||
                         File(modelsDir, "bioclip2_image_encoder_fp32.onnx").exists()
        val hasEmbeddings = File(modelsDir, "animal_embeddings_fp16.npy").exists() ||
                            File(modelsDir, "bioclip2_animal_embeddings_fp32.npy").exists()
        val hasLabels = File(modelsDir, "animal_labels.json").exists() ||
                        File(modelsDir, "bioclip2_animal_labels.json").exists()
        return hasEncoder && hasEmbeddings && hasLabels
    }

    fun getPath(filename: String): String = File(modelsDir, filename).absolutePath

    fun getEncoderPath(): String {
        val v25Int8 = File(modelsDir, "bioclip25_image_encoder_b1_int8.onnx")
        if (v25Int8.exists()) return v25Int8.absolutePath
        val v25Fp16 = File(modelsDir, "bioclip25_image_encoder_b1_fp16.onnx")
        if (v25Fp16.exists() && File(modelsDir, "bioclip25_image_encoder_b1_fp16.onnx.data").exists()) {
            return v25Fp16.absolutePath
        }
        val v25Fp32 = File(modelsDir, "bioclip25_image_encoder_b1_fp32.onnx")
        if (v25Fp32.exists()) return v25Fp32.absolutePath
        val b1 = File(modelsDir, "bioclip2_image_encoder_b1_fp32.onnx")
        if (b1.exists()) return b1.absolutePath
        return File(modelsDir, "bioclip2_image_encoder_fp32.onnx").absolutePath
    }

    fun getEmbeddingsPath(): String {
        val v25 = File(modelsDir, "animal_embeddings_v25_fp16.npy")
        if (v25.exists()) return v25.absolutePath
        val all = File(modelsDir, "animal_embeddings_fp16.npy")
        if (all.exists()) return all.absolutePath
        return File(modelsDir, "bioclip2_animal_embeddings_fp32.npy").absolutePath
    }

    fun getLabelsPath(): String {
        val v25 = File(modelsDir, "animal_labels_v25.json")
        if (v25.exists()) return v25.absolutePath
        val all = File(modelsDir, "animal_labels.json")
        if (all.exists()) return all.absolutePath
        return File(modelsDir, "bioclip2_animal_labels.json").absolutePath
    }

    fun getSpeciesDbPath(): String {
        val v25 = File(modelsDir, "species_v25.db")
        if (v25.exists()) return v25.absolutePath
        return File(modelsDir, "species.db").absolutePath
    }

    suspend fun downloadAll() = withContext(Dispatchers.IO) {
        val client = OkHttpClient.Builder()
            .connectTimeout(30, TimeUnit.SECONDS)
            .readTimeout(120, TimeUnit.SECONDS)
            .followRedirects(true)
            .build()

        val total = models.sumOf { it.sizeMB }.toFloat()
        var done   = 0

        for (m in models) {
            val dest = File(modelsDir, m.filename)
            if (dest.exists()) {
                done += m.sizeMB
                _progress.value = done / total
                continue
            }

            _currentFile.value = "${m.filename} (${m.sizeMB} MB)"
            val temp = File(modelsDir, "${m.filename}.tmp")

            val resp = client.newCall(Request.Builder().url(m.url).build()).execute()
            check(resp.isSuccessful) { "Download failed: ${m.filename} (HTTP ${resp.code})" }

            val body = checkNotNull(resp.body) { "Empty body for ${m.filename}" }
            val bodyLen = body.contentLength()

            FileOutputStream(temp).use { out ->
                val buf = ByteArray(65_536)
                var read: Int
                var written = 0L
                body.byteStream().use { src ->
                    while (src.read(buf).also { read = it } != -1) {
                        out.write(buf, 0, read)
                        written += read
                        val fileProgress = if (bodyLen > 0) written.toFloat() / bodyLen else 0f
                        _progress.value = (done + m.sizeMB * fileProgress) / total
                    }
                }
            }
            temp.renameTo(dest)              // atomic rename → no partial files
            done += m.sizeMB
            _progress.value = done / total
        }

        _currentFile.value = ""
        _progress.value = 1f
    }
}
