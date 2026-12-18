package com.pokedex.animal

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.animation.*
import androidx.compose.animation.core.tween
import androidx.compose.runtime.*
import androidx.lifecycle.lifecycleScope
import com.pokedex.animal.data.ModelManager
import com.pokedex.animal.ml.*
import com.pokedex.animal.pipeline.LivePipeline
import com.pokedex.animal.ui.screens.ScannerScreen
import com.pokedex.animal.ui.screens.DownloadScreen
import com.pokedex.animal.ui.screens.SplashScreen
import com.pokedex.animal.ui.theme.PokedexTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class AppScreen { DOWNLOAD, LOADING, CAMERA }

class MainActivity : ComponentActivity() {

    private var pipeline: LivePipeline? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val manager = ModelManager(applicationContext)

        setContent {
            PokedexTheme {   // wraps everything in the blue/white theme

                var screen by remember {
                    mutableStateOf(
                        if (manager.areModelsReady()) AppScreen.LOADING else AppScreen.DOWNLOAD
                    )
                }
                var pipelineRef by remember { mutableStateOf<LivePipeline?>(null) }
                var catchRepoRef by remember { mutableStateOf<com.pokedex.animal.data.catches.CatchRepository?>(null) }
                var speciesDbRef by remember { mutableStateOf<com.pokedex.animal.data.SpeciesDb?>(null) }
                var speakerRef by remember { mutableStateOf<PokedexSpeaker?>(null) }
                var narratorRef by remember { mutableStateOf<PokedexNarrator?>(null) }

                Crossfade(
                    targetState = screen,
                    animationSpec = tween(500),
                    label = "screenTransition",
                ) { currentScreen ->

                    when (currentScreen) {

                        // ── First launch: download models ─────────────────
                        AppScreen.DOWNLOAD -> {
                            DownloadScreen(manager) {
                                screen = AppScreen.LOADING
                            }
                            LaunchedEffect(Unit) {
                                lifecycleScope.launch(Dispatchers.IO) {
                                    manager.downloadAll()
                                }
                            }
                        }

                        // ── Models ready: splash + load into memory ────────
                        AppScreen.LOADING -> {
                            SplashScreen(manager) { screen = AppScreen.CAMERA }
                            LaunchedEffect(Unit) {
                                withContext(Dispatchers.IO) {
                                    val isV25 = manager.isUsingBioClip25()
                                    val anchors = loadAnchors(
                                        applicationContext,
                                        if (isV25) "bioclip25_anchors.json" else "bioclip2_anchors.json"
                                    )
                                    val supervisedHeads = if (isV25) {
                                        SupervisedHeads.loadFromAssets(applicationContext)
                                    } else null
                                    val backend = InferenceBackend(applicationContext)
                                    val bp = BioCLIPClassifier(
                                        modelPath      = manager.getEncoderPath(),
                                        embeddingsPath = manager.getEmbeddingsPath(),
                                        labelsPath     = manager.getLabelsPath(),
                                        backend        = backend,
                                        anchorsMap     = anchors,
                                    )
                                    val dog = if (java.io.File(manager.getPath("dog_breed_classifier_fp16.onnx")).exists() &&
                                        java.io.File(manager.getPath("dog_breed_labels.json")).exists()
                                    ) {
                                        BreedClassifier(
                                            modelPath  = manager.getPath("dog_breed_classifier_fp16.onnx"),
                                            labelsPath = manager.getPath("dog_breed_labels.json"),
                                            animalType = "dog",
                                        )
                                    } else null
                                    val cat = if (!isV25 &&
                                        java.io.File(manager.getPath("cat_breed_classifier_fp16.onnx")).exists() &&
                                        java.io.File(manager.getPath("cat_breed_labels.json")).exists()
                                    ) {
                                        BreedClassifier(
                                            modelPath  = manager.getPath("cat_breed_classifier_fp16.onnx"),
                                            labelsPath = manager.getPath("cat_breed_labels.json"),
                                            animalType = "cat",
                                        )
                                    } else null
                                    val speciesDb = com.pokedex.animal.data.SpeciesDb(manager.getSpeciesDbPath())
                                    val narrator = PokedexNarrator(
                                        context   = applicationContext,
                                        speciesDb = speciesDb,
                                    )
                                    val speaker = PokedexSpeaker(
                                        modelDir = manager.modelsDir.absolutePath,
                                    )
                                    speaker.init(applicationContext)

                                    // Catch repository and odds resolver initialization
                                    val catchDb = com.pokedex.animal.data.catches.CatchDatabase.getDatabase(applicationContext)
                                    val photoStore = com.pokedex.animal.data.catches.PhotoStore(applicationContext)
                                    val catchRepo = com.pokedex.animal.data.catches.CatchRepository(catchDb.catchDao(), photoStore)
                                    catchRepo.onAppStart()
                                    val catchResolver = com.pokedex.animal.data.catches.CatchRateResolver.fromAsset(applicationContext)

                                    val lp = LivePipeline(
                                        bioclip = bp,
                                        dogBreed = dog,
                                        catBreed = cat,
                                        supervisedHeads = supervisedHeads,
                                        narrator = narrator,
                                        speaker = speaker,
                                        speciesDb = speciesDb,
                                        catchRepository = catchRepo,
                                        resolver = catchResolver,
                                    )
                                    pipeline     = lp
                                    pipelineRef  = lp
                                    catchRepoRef = catchRepo
                                    speciesDbRef = speciesDb
                                    speakerRef   = speaker
                                    narratorRef  = narrator

                                    val isDebuggable = (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0
                                    val evalDirPath = intent?.getStringExtra("eval_dir")
                                    if (isDebuggable && !evalDirPath.isNullOrBlank()) {
                                        lifecycleScope.launch(Dispatchers.IO) {
                                            runDebugEvalDir(lp, evalDirPath)
                                        }
                                    }
                                }
                                // Splash auto-hides via its own progress callback;
                                // push to CAMERA here as a safety net
                                if (screen == AppScreen.LOADING) screen = AppScreen.CAMERA
                            }
                        }

                        // ── Main camera screen ────────────────────────────
                        AppScreen.CAMERA -> {
                            pipelineRef?.let {
                                ScannerScreen(
                                    pipeline        = it,
                                    catchRepository = catchRepoRef,
                                    speciesDb       = speciesDbRef,
                                    speaker         = speakerRef,
                                    narrator        = narratorRef,
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        pipeline?.close()
    }

    private suspend fun runDebugEvalDir(lp: LivePipeline, dirPath: String) {
        val dir = java.io.File(dirPath)
        val outFile = java.io.File(getExternalFilesDir(null), "debug_eval_results.jsonl")
        if (!dir.exists() || !dir.isDirectory) {
            android.util.Log.e("PokedexDebugEval", "Missing eval dir: $dirPath")
            return
        }
        val files = dir.listFiles()?.filter {
            it.isFile && (it.name.endsWith(".jpg", true) || it.name.endsWith(".jpeg", true) || it.name.endsWith(".png", true))
        }?.sortedBy { it.name } ?: emptyList()

        val lines = mutableListOf<String>()
        for (f in files) {
            val bmp = android.graphics.BitmapFactory.decodeFile(f.absolutePath)
            if (bmp == null) {
                android.util.Log.w("PokedexDebugEval", "Failed to decode ${f.name}")
                continue
            }
            val res = lp.evaluateForDebug(bmp)
            bmp.recycle()
            val top5Str = res.bioclipTop5.joinToString("; ") { "${it.first}:${"%.3f".format(it.second)}" }
            val anchStr = res.anchors.entries.joinToString(", ") { "${it.key}=${"%.4f".format(it.value)}" }
            val summary = "FILE=${f.name} -> ${res.resolvedCommon} (${res.resolvedScientific}) conf=${"%.3f".format(res.confidence)} src=${res.source} dom=${res.isDomesticOverride} ms=${res.latencyMs} | top5=[$top5Str] | anchors={$anchStr}"
            android.util.Log.i("PokedexDebugEval", summary)
            lines.add(summary)
        }
        outFile.writeText(lines.joinToString("\n"))
        android.util.Log.i("PokedexDebugEval", "EVAL_DONE count=${lines.size} out=${outFile.absolutePath}")
    }

    private fun loadAnchors(context: android.content.Context, assetName: String): Map<String, FloatArray> {
        return try {
            val jsonStr = context.assets.open(assetName).bufferedReader().use { it.readText() }
            val root = kotlinx.serialization.json.Json.parseToJsonElement(jsonStr) as? kotlinx.serialization.json.JsonObject
                ?: return emptyMap()
            val anchorsObj = root["anchors"] as? kotlinx.serialization.json.JsonObject ?: return emptyMap()
            anchorsObj.mapValues { (_, elem) ->
                val arr = elem as kotlinx.serialization.json.JsonArray
                FloatArray(arr.size) { idx -> arr[idx].toString().toFloat() }
            }
        } catch (_: Exception) {
            emptyMap()
        }
    }
}
