package com.pokedex.animal.ui.screens

import android.Manifest
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.util.Log
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.*
import androidx.compose.animation.core.*
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.google.accompanist.permissions.ExperimentalPermissionsApi
import com.google.accompanist.permissions.isGranted
import com.google.accompanist.permissions.rememberPermissionState
import com.pokedex.animal.data.SpeciesDb
import com.pokedex.animal.data.catches.*
import com.pokedex.animal.ml.PokedexNarrator
import com.pokedex.animal.ml.PokedexSpeaker
import com.pokedex.animal.pipeline.FrameAnalyzer
import com.pokedex.animal.pipeline.LivePipeline
import com.pokedex.animal.ui.components.*
import com.pokedex.animal.ui.theme.*
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.util.concurrent.Executors

private const val TAG = "PokedexCatch"

/**
 * ScannerScreen — main viewfinder screen for Joemomdex.
 * Supports:
 *   - Continuous scanning (SCAN) with 3-frame streak confirmation
 *   - One-shot capture and roll (CATCH)
 *   - Post-scan capture roll (CATCH IT)
 *   - Collection ("MY DEX") and Detail screens
 *   - Pinch-to-zoom and zoom presets
 */
@OptIn(ExperimentalPermissionsApi::class)
@Composable
fun ScannerScreen(
    pipeline: LivePipeline,
    catchRepository: CatchRepository? = null,
    speciesDb: SpeciesDb? = null,
    speaker: PokedexSpeaker? = null,
    narrator: PokedexNarrator? = null,
) {
    val context        = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val coroutineScope = rememberCoroutineScope()

    val camPermission  = rememberPermissionState(Manifest.permission.CAMERA)
    LaunchedEffect(Unit) { camPermission.launchPermissionRequest() }

    // ── Navigation between views ──────────────────────────────────────────────
    var currentView by remember { mutableStateOf("SCANNER") } // SCANNER, COLLECTION, DETAIL
    var selectedCatch by remember { mutableStateOf<CatchEntity?>(null) }

    // ── Catch Flow State ──────────────────────────────────────────────────────
    var isCatching by remember { mutableStateOf(false) }
    var frozenBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var catchResult by remember { mutableStateOf<CatchFlowResult?>(null) }
    var saveSheetResult by remember { mutableStateOf<CatchFlowResult.Success?>(null) }

    // ── Pipeline state ────────────────────────────────────────────────────────
    val scanState   by pipeline.scanState.collectAsState()
    val statusLine  by pipeline.statusLine.collectAsState()
    val speciesName    by pipeline.speciesName.collectAsState()
    val scientificName by pipeline.scientificName.collectAsState()
    val narration      by pipeline.narration.collectAsState()
    val isNarrating by pipeline.isNarrating.collectAsState()
    val isScanning  by pipeline.isScanning.collectAsState()

    // ── Local UI state ────────────────────────────────────────────────────────
    var isConfirmed   by remember { mutableStateOf(false) }
    var justConfirmed by remember { mutableStateOf(false) }

    val cameraExecutor = remember { Executors.newSingleThreadExecutor() }
    val imageCapture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .setTargetResolution(android.util.Size(1600, 1200))
            .build()
    }

    var previewView    by remember { mutableStateOf<PreviewView?>(null) }
    var camera         by remember { mutableStateOf<Camera?>(null) }
    var zoomRatio      by remember { mutableStateOf(1f) }
    var minZoom        by remember { mutableStateOf(1f) }
    var maxZoom        by remember { mutableStateOf(8f) }

    // ── Typed scan telemetry ──────────────────────────────────────────────────
    val (candidateName, liveConfidence, votesFilled) = when (val state = scanState) {
        is com.pokedex.animal.pipeline.ScanState.Scanning -> Triple(state.candidate, state.confidence, state.votesFilled)
        is com.pokedex.animal.pipeline.ScanState.Confirmed -> Triple(state.species, state.confidence, 2)
        else -> Triple("", 0f, 0)
    }

    // ── Confirmation trigger with haptic feedback ─────────────────────────────
    LaunchedEffect(scanState) {
        when (scanState) {
            is com.pokedex.animal.pipeline.ScanState.Confirmed -> {
                vibrateConfirm(context)
                justConfirmed = true
                delay(90) // snappy 90ms camera flash
                justConfirmed = false
                isConfirmed = true
            }
            is com.pokedex.animal.pipeline.ScanState.Idle -> {
                isConfirmed = false
            }
            else -> {}
        }
    }

    // ── Flow A: One-Shot CATCH ────────────────────────────────────────────────
    fun triggerOneShotCatch() {
        if (isCatching || isScanning) return
        vibrateClick(context)
        val t0 = System.currentTimeMillis()
        isCatching = true
        catchResult = null

        imageCapture.takePicture(
            cameraExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val photoMs = System.currentTimeMillis() - t0
                    val rawBitmap = image.toBitmap()
                    val rot = image.imageInfo.rotationDegrees
                    val rotated = if (rot != 0) {
                        val m = Matrix().apply { postRotate(rot.toFloat()) }
                        Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, m, true)
                    } else rawBitmap
                    image.close()

                    frozenBitmap = rotated

                    coroutineScope.launch {
                        val res = pipeline.classifyOneShot(rotated, photoMs)
                        catchResult = res
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    Log.e(TAG, "ImageCapture error: ${exception.message}")
                    isCatching = false
                    frozenBitmap = null
                }
            }
        )
    }

    // ── Flow B: CATCH IT from Scan ────────────────────────────────────────────
    fun triggerCatchFromScan() {
        if (isCatching) return
        vibrateClick(context)
        coroutineScope.launch {
            val res = pipeline.rollFromScan()
            if (res != null) {
                catchResult = res
                isCatching = true
            }
        }
    }

    // ── Spring animations ─────────────────────────────────────────────────────
    val imageFraction by animateFloatAsState(
        targetValue   = if (isConfirmed) 0.45f else if (camPermission.status.isGranted) 1f else 0.65f,
        animationSpec = PokedexMotion.settle,
        label         = "imgFraction",
    )
    val imageScale by animateFloatAsState(
        targetValue   = if (isConfirmed) 1.03f else 1f,
        animationSpec = PokedexMotion.settle,
        label         = "imgScale",
    )
    val imageCorner by animateFloatAsState(
        targetValue   = if (isConfirmed) 20f else 0f,
        animationSpec = PokedexMotion.settle,
        label         = "imgCorner",
    )

    // White flash overlay alpha
    val flashAlpha by animateFloatAsState(
        targetValue   = if (justConfirmed) 0.45f else 0f,
        animationSpec = tween(100),
        label         = "flash",
    )

    when (currentView) {
        "COLLECTION" -> {
            if (catchRepository != null) {
                CollectionScreen(
                    catchDao = catchRepository.dao,
                    onBack = { currentView = "SCANNER" },
                    onSelectCatch = {
                        selectedCatch = it
                        currentView = "DETAIL"
                    }
                )
            }
        }

        "DETAIL" -> {
            if (selectedCatch != null && catchRepository != null) {
                CatchDetailScreen(
                    catchEntity = selectedCatch!!,
                    catchRepository = catchRepository,
                    speciesDb = speciesDb,
                    speaker = speaker,
                    narrator = narrator,
                    onBack = { currentView = "COLLECTION" }
                )
            }
        }

        else -> {
            // Main SCANNER view
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Silver05),
            ) {
                if (!camPermission.status.isGranted) {
                    PermissionPrompt(onRequest = { camPermission.launchPermissionRequest() })
                } else {
                    // ── Camera viewfinder ─────────────────────────────────────────────
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .fillMaxHeight(imageFraction)
                            .align(Alignment.TopCenter)
                            .graphicsLayer {
                                scaleX = imageScale
                                scaleY = imageScale
                            }
                            .clip(RoundedCornerShape(imageCorner.coerceAtLeast(0f).dp))
                            .drawWithContent {
                                drawContent()
                                drawRect(
                                    brush = Brush.radialGradient(
                                        colors = listOf(Color.Transparent, Color.Black.copy(alpha = 0.35f)),
                                        radius = size.width * 0.85f,
                                    ),
                                )
                            }
                            .pointerInput(camera, isConfirmed) {
                                if (!isConfirmed) {
                                    detectTransformGestures { _, _, zoomChange, _ ->
                                        camera?.let { cam ->
                                            val newZoom = (zoomRatio * zoomChange).coerceIn(minZoom, maxZoom.coerceAtMost(8f))
                                            cam.cameraControl.setZoomRatio(newZoom)
                                        }
                                    }
                                }
                            },
                    ) {
                        androidx.compose.ui.viewinterop.AndroidView(
                            factory = { ctx ->
                                PreviewView(ctx).also { pv ->
                                    previewView = pv
                                    val future = ProcessCameraProvider.getInstance(ctx)
                                    future.addListener({
                                        val provider = future.get()
                                        val preview  = Preview.Builder().build()
                                            .also { it.setSurfaceProvider(pv.surfaceProvider) }
                                        val ia = ImageAnalysis.Builder()
                                            .setTargetResolution(android.util.Size(640, 480))
                                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                            .build()
                                            .also { it.setAnalyzer(cameraExecutor, FrameAnalyzer(pipeline)) }

                                        provider.unbindAll()
                                        val cam = provider.bindToLifecycle(
                                            lifecycleOwner,
                                            CameraSelector.DEFAULT_BACK_CAMERA,
                                            preview,
                                            ia,
                                            imageCapture
                                        )
                                        camera = cam
                                        cam.cameraInfo.zoomState.observe(lifecycleOwner) { z ->
                                            if (z != null) {
                                                zoomRatio = z.zoomRatio
                                                minZoom = z.minZoomRatio
                                                maxZoom = z.maxZoomRatio
                                            }
                                        }
                                    }, ContextCompat.getMainExecutor(ctx))
                                }
                            },
                            modifier = Modifier.fillMaxSize(),
                        )

                        // Reticle on viewfinder
                        if (!isConfirmed) {
                            CornerReticle(
                                isScanning = isScanning,
                                confidence = liveConfidence,
                                modifier   = Modifier.fillMaxSize(),
                            )
                            if (isScanning) {
                                ScanLineSweep(modifier = Modifier.fillMaxSize())
                            }
                        }

                        // Dim overlay when confirmed
                        if (isConfirmed) {
                            Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.3f)))
                        }
                    }

                    // ── Top header strip: Branding & Collection shortcut ───────────────
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 20.dp, vertical = 14.dp)
                            .align(Alignment.TopCenter),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(
                                text          = "JOEMOMDEX",
                                color         = Pearl,
                                fontSize      = 15.sp,
                                fontWeight    = FontWeight.Bold,
                                letterSpacing = 2.sp,
                                fontFamily    = FontFamily.SansSerif,
                            )

                            if (catchRepository != null) {
                                Spacer(Modifier.width(10.dp))
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(Silver15)
                                        .border(0.5.dp, GlassBorder, RoundedCornerShape(8.dp))
                                        .clickable { currentView = "COLLECTION" }
                                        .padding(horizontal = 8.dp, vertical = 3.dp),
                                ) {
                                    Text(
                                        text       = "MY DEX",
                                        color      = CrimsonBright,
                                        fontSize   = 10.sp,
                                        fontFamily = FontFamily.Monospace,
                                        fontWeight = FontWeight.Bold,
                                    )
                                }
                            }
                        }

                        Row(verticalAlignment = Alignment.CenterVertically) {
                            LiveDot(active = isScanning, size = 7.dp)
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = when {
                                    isConfirmed -> "IDENTIFIED"
                                    isScanning  -> "SCANNING"
                                    else        -> "READY"
                                },
                                color         = if (isScanning || isConfirmed) RedCore else Silver50,
                                fontSize      = 11.sp,
                                fontFamily    = FontFamily.Monospace,
                                fontWeight    = FontWeight.Medium,
                                letterSpacing = 1.sp,
                            )
                        }
                    }

                    // ── Bottom panel ──────────────────────────────────────────────────
                    if (isConfirmed) {
                        // Confirmed Species Card
                        AnimatedVisibility(
                            visible = isConfirmed,
                            enter   = slideInVertically(
                                initialOffsetY = { it },
                                animationSpec  = PokedexMotion.settleOffset,
                            ) + fadeIn(tween(300)),
                            modifier = Modifier
                                .fillMaxWidth()
                                .align(Alignment.BottomCenter),
                        ) {
                            SpeciesCard(
                                species        = speciesName,
                                scientificName = scientificName.ifEmpty { inferScientificName(speciesName) },
                                confidence     = pipeline.lastConfidence,
                                narration      = narration,
                                isNarrating    = isNarrating,
                                onCatchIt      = {
                                    triggerCatchFromScan()
                                },
                                onScanAgain    = {
                                    // Home action: return cleanly to idle camera view with SCAN/CATCH buttons
                                    vibrateClick(context)
                                    isConfirmed = false
                                    pipeline.reset()
                                },
                                modifier = Modifier.fillMaxWidth(),
                            )
                        }
                    } else {
                        // IDLE / SCANNING bottom controls
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .align(Alignment.BottomCenter)
                                .background(
                                    Brush.verticalGradient(listOf(Color.Transparent, Silver05.copy(alpha = 0.97f)))
                                )
                                .padding(horizontal = 24.dp, vertical = 20.dp),
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                if (isScanning) {
                                    // Live telemetry during scan
                                    LiveTelemetryPanel(
                                        statusLine     = statusLine,
                                        candidateName  = candidateName,
                                        liveConfidence = liveConfidence,
                                        votesFilled    = votesFilled,
                                    )
                                    Spacer(Modifier.height(16.dp))
                                } else {
                                    // Zoom quick presets (1x, 2x, 3x)
                                    val presets = listOf(1f, 2f, 3f).filter { it in minZoom..maxZoom }
                                    if (presets.size > 1) {
                                        Row(
                                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                                            verticalAlignment     = Alignment.CenterVertically,
                                            modifier              = Modifier
                                                .clip(RoundedCornerShape(20.dp))
                                                .background(Color.Black.copy(alpha = 0.5f))
                                                .border(1.dp, Color.White.copy(alpha = 0.15f), RoundedCornerShape(20.dp))
                                                .padding(horizontal = 10.dp, vertical = 6.dp),
                                        ) {
                                            presets.forEach { preset ->
                                                val isSelected = kotlin.math.abs(zoomRatio - preset) < 0.25f
                                                Box(
                                                    modifier = Modifier
                                                        .clip(RoundedCornerShape(14.dp))
                                                        .background(if (isSelected) Crimson else Color.Transparent)
                                                        .clickable {
                                                            camera?.cameraControl?.setZoomRatio(preset)
                                                        }
                                                        .padding(horizontal = 12.dp, vertical = 5.dp),
                                                    contentAlignment = Alignment.Center,
                                                ) {
                                                    Text(
                                                        text       = "${preset.toInt()}x",
                                                        color      = if (isSelected) Pearl else Pearl70,
                                                        fontSize   = 12.sp,
                                                        fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium,
                                                        fontFamily = FontFamily.SansSerif,
                                                    )
                                                }
                                            }
                                        }
                                        Spacer(Modifier.height(14.dp))
                                    } else {
                                        Spacer(Modifier.height(8.dp))
                                    }

                                    // Dual Action Buttons: SCAN & CATCH
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        ScanButton(
                                            onClick = {
                                                vibrateClick(context)
                                                pipeline.setScanning(true)
                                            },
                                            modifier = Modifier.weight(1f),
                                        )

                                        CatchButton(
                                            onClick = {
                                                triggerOneShotCatch()
                                            },
                                            modifier = Modifier.weight(1f),
                                        )
                                    }
                                    Spacer(Modifier.height(8.dp))
                                }
                            }
                        }
                    }
                }

                // ── White flash overlay ───────────────────────────────────────────────
                if (flashAlpha > 0.01f) {
                    Box(
                        Modifier
                            .fillMaxSize()
                            .background(Color.White.copy(alpha = flashAlpha))
                    )
                }

                // ── Capture Animation Overlay (Bloom shine, sparkles, arcs) ───────────
                if (isCatching) {
                    CatchAnimationOverlay(
                        frozenBitmap = frozenBitmap,
                        result = catchResult,
                        onAnimationDone = {
                            val res = catchResult
                            isCatching = false
                            frozenBitmap = null
                            if (res is CatchFlowResult.Success) {
                                saveSheetResult = res
                            }
                        },
                        modifier = Modifier.fillMaxSize(),
                    )
                }

                // ── Modal Bottom Sheet on Catch Success ───────────────────────────────
                if (saveSheetResult != null && catchRepository != null) {
                    SaveCatchSheet(
                        result = saveSheetResult!!,
                        catchRepository = catchRepository,
                        speciesDb = speciesDb,
                        onDismiss = {
                            saveSheetResult = null
                        },
                        onSaved = {
                            saveSheetResult = null
                        }
                    )
                }
            }
        }
    }
}

// ── Live telemetry panel shown during scanning ────────────────────────────────
@Composable
private fun LiveTelemetryPanel(
    statusLine: String,
    candidateName: String,
    liveConfidence: Float,
    votesFilled: Int,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .background(Silver20)
            .border(0.5.dp, GlassBorder, RoundedCornerShape(16.dp))
            .padding(horizontal = 16.dp, vertical = 12.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            LiveDot(active = true, size = 7.dp)
            Spacer(Modifier.width(8.dp))
            Text(
                text          = "IDENTIFYING",
                fontSize      = 10.sp,
                fontWeight    = FontWeight.Medium,
                fontFamily    = FontFamily.Monospace,
                letterSpacing = 2.sp,
                color         = RedCore,
            )
        }

        if (candidateName.isNotEmpty()) {
            Spacer(Modifier.height(8.dp))
            Text(
                text       = candidateName,
                color      = Silver80,
                fontSize   = 14.sp,
                fontFamily = FontFamily.SansSerif,
                fontWeight = FontWeight.Medium,
            )
        }

        if (liveConfidence > 0f) {
            Spacer(Modifier.height(6.dp))
            LinearProgressIndicator(
                progress      = { liveConfidence },
                modifier      = Modifier.fillMaxWidth().height(3.dp).clip(RoundedCornerShape(2.dp)),
                color         = RedCore,
                trackColor    = Silver30,
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text       = "${(liveConfidence * 100).toInt()}%",
                color      = Silver60,
                fontSize   = 10.sp,
                fontFamily = FontFamily.Monospace,
            )
        }

        Spacer(Modifier.height(8.dp))
        VoteCounter(filled = votesFilled, total = 2)
    }
}

// ── Permission prompt ─────────────────────────────────────────────────────────
@Composable
private fun PermissionPrompt(onRequest: () -> Unit) {
    Box(
        Modifier.fillMaxSize().background(Silver05),
        contentAlignment = Alignment.Center,
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text("📷", fontSize = 40.sp)
            Spacer(Modifier.height(12.dp))
            Text("Camera access required", color = Silver70, fontSize = 15.sp)
            Spacer(Modifier.height(16.dp))
            ScanButton(onClick = onRequest)
        }
    }
}

// ── Infer scientific name from display name ───────────────────────────────────
private fun inferScientificName(name: String): String {
    val parts = name.trim().split(" ")
    return if (parts.size == 2 && parts[0].first().isUpperCase() && parts[1].first().isLowerCase())
        name else ""
}

// ── Tactile haptic feedback helpers ──────────────────────────────────────────
private fun vibrateClick(context: android.content.Context) {
    try {
        val vibrator = context.getSystemService(android.content.Context.VIBRATOR_SERVICE) as? Vibrator
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            vibrator?.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_CLICK))
        } else {
            @Suppress("DEPRECATION")
            vibrator?.vibrate(20L)
        }
    } catch (_: Exception) {}
}

private fun vibrateConfirm(context: android.content.Context) {
    try {
        val vibrator = context.getSystemService(android.content.Context.VIBRATOR_SERVICE) as? Vibrator
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            vibrator?.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_HEAVY_CLICK))
        } else {
            @Suppress("DEPRECATION")
            vibrator?.vibrate(40L)
        }
    } catch (_: Exception) {}
}
