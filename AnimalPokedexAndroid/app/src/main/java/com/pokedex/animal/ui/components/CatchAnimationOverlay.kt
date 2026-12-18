package com.pokedex.animal.ui.components

import android.content.Context
import android.graphics.Bitmap
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import androidx.compose.animation.core.*
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pokedex.animal.data.catches.CatchFlowResult
import com.pokedex.animal.data.catches.Tier
import com.pokedex.animal.ui.theme.*
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

enum class AnimationState {
    SHINING,
    SUCCESS,
    FAILED,
    NO_LOCK
}

private data class GlintParticle(
    val x: Float,
    val y: Float,
    val size: Float,
    val phase: Double,
)

@Composable
fun CatchAnimationOverlay(
    frozenBitmap: Bitmap?,
    result: CatchFlowResult?,
    onAnimationDone: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    var animState by remember { mutableStateOf(AnimationState.SHINING) }

    // Minimum 2-second shine duration requested by user
    val startTime = remember { System.currentTimeMillis() }

    // Rotating shining sunburst transition
    val infiniteTransition = rememberInfiniteTransition(label = "shine")
    val rotationDeg by infiniteTransition.animateFloat(
        initialValue = 0f,
        targetValue = 360f,
        animationSpec = infiniteRepeatable(
            animation = tween(3600, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "rotation"
    )
    val pulseBrightness by infiniteTransition.animateFloat(
        initialValue = 0.7f,
        targetValue = 1.0f,
        animationSpec = infiniteRepeatable(
            animation = tween(450, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse
        ),
        label = "pulse"
    )

    // Build-up progress over 2.0 seconds
    val shineProgress = remember { Animatable(0f) }
    // Sparkle expansion on success
    val sparkleProgress = remember { Animatable(0f) }
    // Arc break progress on failure
    val breakProgress = remember { Animatable(0f) }

    // Twinkling glint sparkles during shine
    val shineGlints = remember {
        val r = Random(42)
        List(14) {
            val angle = r.nextDouble(0.0, Math.PI * 2)
            val dist = r.nextDouble(30.0, 190.0)
            val gx = (dist * cos(angle)).toFloat()
            val gy = (dist * sin(angle)).toFloat()
            val sz = r.nextDouble(2.5, 6.0).toFloat()
            val phase = r.nextDouble(0.0, Math.PI * 2)
            GlintParticle(gx, gy, sz, phase)
        }
    }

    // Sparkle particle burst on success
    val particles = remember {
        val r = Random(1337)
        List(16) {
            val angle = r.nextDouble(0.0, Math.PI * 2)
            val distance = r.nextDouble(80.0, 240.0)
            val size = r.nextDouble(3.0, 7.0).toFloat()
            Triple(angle, distance, size)
        }
    }

    LaunchedEffect(Unit) {
        launch {
            // Rhythmic tactile feedback building up to the catch moment
            repeat(4) {
                vibrateTick(context)
                delay(480)
            }
        }
        shineProgress.animateTo(
            targetValue = 1f,
            animationSpec = tween(2000, easing = FastOutSlowInEasing)
        )
    }

    LaunchedEffect(result) {
        if (result != null) {
            val elapsed = System.currentTimeMillis() - startTime
            val remaining = (2000L - elapsed).coerceAtLeast(0L)
            if (remaining > 0L) {
                delay(remaining)
            }
            when (result) {
                is CatchFlowResult.Success -> {
                    animState = AnimationState.SUCCESS
                    vibrateSuccess(context)
                    sparkleProgress.animateTo(1f, animationSpec = tween(600, easing = LinearOutSlowInEasing))
                    delay(500)
                    onAnimationDone()
                }
                is CatchFlowResult.BrokeFree -> {
                    animState = AnimationState.FAILED
                    vibrateFailure(context)
                    breakProgress.animateTo(1f, animationSpec = tween(500, easing = FastOutLinearInEasing))
                    delay(700)
                    onAnimationDone()
                }
                is CatchFlowResult.NoLock -> {
                    animState = AnimationState.NO_LOCK
                    vibrateFailure(context)
                    delay(800)
                    onAnimationDone()
                }
            }
        }
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black.copy(alpha = 0.5f)),
        contentAlignment = Alignment.Center,
    ) {
        // Frozen bitmap backdrop with subtle blur
        if (frozenBitmap != null) {
            Image(
                bitmap = frozenBitmap.asImageBitmap(),
                contentDescription = null,
                contentScale = ContentScale.Crop,
                modifier = Modifier
                    .fillMaxSize()
                    .blur(if (animState == AnimationState.SHINING) 2.dp else 0.dp),
            )
        }

        // Dark dim layer
        Box(
            Modifier
                .fillMaxSize()
                .background(Color.Black.copy(alpha = 0.35f))
        )

        // Canvas animations: Bright shining aura, rays, lens flares, and outcome particles
        Canvas(modifier = Modifier.fillMaxSize()) {
            val center = Offset(size.width / 2f, size.height / 2f)
            val maxR = size.minDimension * 0.44f

            when (animState) {
                AnimationState.SHINING -> {
                    val p = shineProgress.value
                    val coreIntensity = (0.5f + 0.5f * p) * pulseBrightness
                    val currentR = maxR * (0.35f + 0.65f * p)

                    // 1. Broad radiant illumination bloom
                    drawCircle(
                        brush = Brush.radialGradient(
                            colors = listOf(
                                Color.White.copy(alpha = (0.95f * coreIntensity).coerceIn(0f, 1f)),
                                Color(0xFFFFF7DC).copy(alpha = (0.70f * coreIntensity).coerceIn(0f, 1f)),
                                Pearl.copy(alpha = (0.40f * coreIntensity).coerceIn(0f, 1f)),
                                Crimson.copy(alpha = (0.20f * coreIntensity).coerceIn(0f, 1f)),
                                Color.Transparent
                            ),
                            center = center,
                            radius = currentR.coerceAtLeast(1f)
                        ),
                        radius = currentR,
                        center = center
                    )

                    // 2. 12 Rotating starburst shining rays
                    for (i in 0 until 12) {
                        val angleRad = Math.toRadians((rotationDeg + i * 30.0))
                        val isMajor = (i % 2 == 0)
                        val rayLength = maxR * (if (isMajor) 1.05f else 0.72f) * (0.85f + 0.25f * pulseBrightness)
                        val endX = center.x + (rayLength * cos(angleRad)).toFloat()
                        val endY = center.y + (rayLength * sin(angleRad)).toFloat()

                        drawLine(
                            brush = Brush.linearGradient(
                                colors = listOf(
                                    Color.White.copy(alpha = (0.95f * coreIntensity).coerceIn(0f, 1f)),
                                    Color(0xFFFFF0A6).copy(alpha = (0.55f * coreIntensity).coerceIn(0f, 1f)),
                                    Color.Transparent
                                ),
                                start = center,
                                end = Offset(endX, endY)
                            ),
                            start = center,
                            end = Offset(endX, endY),
                            strokeWidth = (if (isMajor) 3.5.dp else 1.8.dp).toPx()
                        )
                    }

                    // 3. Horizontal luminous anamorphic lens flare
                    val flareW = size.width * (0.45f + 0.45f * p)
                    val flareH = (7.dp.toPx() * (0.8f + 0.4f * pulseBrightness)).coerceAtLeast(2f)
                    drawOval(
                        brush = Brush.radialGradient(
                            colors = listOf(
                                Color.White.copy(alpha = (0.95f * coreIntensity).coerceIn(0f, 1f)),
                                Pearl.copy(alpha = (0.50f * coreIntensity).coerceIn(0f, 1f)),
                                Color.Transparent
                            ),
                            center = center,
                            radius = (flareW / 2f).coerceAtLeast(1f)
                        ),
                        topLeft = Offset(center.x - flareW / 2f, center.y - flareH / 2f),
                        size = androidx.compose.ui.geometry.Size(flareW, flareH)
                    )

                    // 4. Shimmering twinkle sparkles / glints
                    for (glint in shineGlints) {
                        val gAlpha = (sin((p * Math.PI * 4 + glint.phase)).toFloat()).coerceIn(0f, 1f) * coreIntensity
                        if (gAlpha > 0.05f) {
                            val gx = center.x + glint.x
                            val gy = center.y + glint.y
                            drawCircle(
                                color = Color.White.copy(alpha = gAlpha),
                                radius = glint.size,
                                center = Offset(gx, gy)
                            )
                            val arm = glint.size * 2.2f
                            drawLine(
                                color = Color.White.copy(alpha = gAlpha * 0.85f),
                                start = Offset(gx - arm, gy),
                                end = Offset(gx + arm, gy),
                                strokeWidth = 1.5.dp.toPx()
                            )
                            drawLine(
                                color = Color.White.copy(alpha = gAlpha * 0.85f),
                                start = Offset(gx, gy - arm),
                                end = Offset(gx, gy + arm),
                                strokeWidth = 1.5.dp.toPx()
                            )
                        }
                    }

                    // 5. Pulsing brilliant white center core
                    drawCircle(
                        color = Color.White.copy(alpha = (0.98f * pulseBrightness).coerceIn(0f, 1f)),
                        radius = (16.dp.toPx() * (0.85f + 0.35f * pulseBrightness)),
                        center = center
                    )
                }

                AnimationState.SUCCESS -> {
                    val p = sparkleProgress.value
                    val tierColor = (result as? CatchFlowResult.Success)?.tier?.color() ?: TierLegendary

                    // Inner contracting snap ring
                    val snapR = (maxR * (1f - p * 0.5f)).coerceAtLeast(10f)
                    drawCircle(
                        color = tierColor.copy(alpha = (1f - p).coerceIn(0f, 1f)),
                        radius = snapR,
                        center = center,
                        style = Stroke(width = 4.dp.toPx())
                    )

                    // 16 outward radiating sparkle particles
                    for ((angle, distance, pSize) in particles) {
                        val dist = (distance * p).toFloat()
                        val px = center.x + (dist * cos(angle)).toFloat()
                        val py = center.y + (dist * sin(angle)).toFloat()
                        val alpha = (1f - p).coerceIn(0f, 1f)

                        drawCircle(
                            color = if (pSize > 5f) tierColor.copy(alpha = alpha) else Pearl.copy(alpha = alpha),
                            radius = pSize * (1f - p * 0.3f),
                            center = Offset(px, py)
                        )
                    }
                }

                AnimationState.FAILED -> {
                    val p = breakProgress.value
                    val ringR = maxR * 0.7f + p * 40f
                    val alpha = (1f - p).coerceIn(0f, 1f)
                    val stroke = Stroke(width = 3.dp.toPx())

                    // 3 broken arcs drifting apart
                    drawArc(
                        color = Crimson.copy(alpha = alpha),
                        startAngle = 10f + p * 30f,
                        sweepAngle = 90f - p * 20f,
                        useCenter = false,
                        style = stroke
                    )
                    drawArc(
                        color = Crimson.copy(alpha = alpha),
                        startAngle = 130f + p * 30f,
                        sweepAngle = 90f - p * 20f,
                        useCenter = false,
                        style = stroke
                    )
                    drawArc(
                        color = Crimson.copy(alpha = alpha),
                        startAngle = 250f + p * 30f,
                        sweepAngle = 90f - p * 20f,
                        useCenter = false,
                        style = stroke
                    )
                }

                AnimationState.NO_LOCK -> {}
            }
        }

        // Status banners overlay
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = Modifier.align(Alignment.Center)
        ) {
            when (animState) {
                AnimationState.SHINING -> {
                    // Clean and dramatic shining animation without clutter or "LOCKING ON" text
                }

                AnimationState.SUCCESS -> {
                    val success = result as? CatchFlowResult.Success
                    if (success != null) {
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .background(success.tier.color())
                                .padding(horizontal = 10.dp, vertical = 4.dp)
                        ) {
                            Text(
                                text = success.tier.name,
                                color = Ink,
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.Bold,
                                letterSpacing = 1.sp,
                            )
                        }
                        Spacer(Modifier.height(8.dp))
                        Text(
                            text = "${success.entity.kindLabel.uppercase()} CAPTURED",
                            color = Pearl,
                            fontSize = 18.sp,
                            fontFamily = FontFamily.SansSerif,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 1.5.sp,
                        )
                    }
                }

                AnimationState.FAILED -> {
                    Text(
                        text = "BROKE FREE",
                        color = Silver50,
                        fontSize = 16.sp,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 2.sp,
                    )
                }

                AnimationState.NO_LOCK -> {
                    Text(
                        text = "COULDN'T CATCH",
                        color = Silver50,
                        fontSize = 15.sp,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Medium,
                        letterSpacing = 2.sp,
                    )
                }
            }
        }
    }
}

// ── Tactile haptic feedback helpers ──────────────────────────────────────────
private fun vibrateTick(context: Context) {
    try {
        val vibrator = context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            vibrator?.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_TICK))
        } else {
            @Suppress("DEPRECATION")
            vibrator?.vibrate(10L)
        }
    } catch (_: Exception) {}
}

private fun vibrateSuccess(context: Context) {
    try {
        val vibrator = context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            vibrator?.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_HEAVY_CLICK))
        } else {
            @Suppress("DEPRECATION")
            vibrator?.vibrate(40L)
        }
    } catch (_: Exception) {}
}

private fun vibrateFailure(context: Context) {
    try {
        val vibrator = context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            vibrator?.vibrate(VibrationEffect.createPredefined(VibrationEffect.EFFECT_DOUBLE_CLICK))
        } else {
            @Suppress("DEPRECATION")
            vibrator?.vibrate(30L)
        }
    } catch (_: Exception) {}
}

fun Tier.color(): Color = when (this) {
    Tier.COMMON -> TierCommon
    Tier.UNCOMMON -> TierUncommon
    Tier.RARE -> TierRare
    Tier.EPIC -> TierEpic
    Tier.LEGENDARY -> TierLegendary
}
