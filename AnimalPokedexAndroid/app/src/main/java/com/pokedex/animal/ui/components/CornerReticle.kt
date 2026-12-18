package com.pokedex.animal.ui.components

import androidx.compose.animation.core.*
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import com.pokedex.animal.ui.theme.RedCore
import com.pokedex.animal.ui.theme.RedGlow
import com.pokedex.animal.ui.theme.Silver40

/**
 * Canvas-drawn targeting reticle with three visual states:
 *   IDLE     — dim silver brackets, very slow breathing scale
 *   SCANNING — red brackets, pulse + confidence-driven "close in"
 *   LOCKED   — snapped tight, flash to SilverChrome then still
 *
 * @param isScanning     true while the pipeline is analyzing frames
 * @param confidence     live softmax confidence 0f–1f (drives bracket closure)
 */
@Composable
fun CornerReticle(
    isScanning: Boolean,
    confidence: Float = 0f,
    modifier: Modifier = Modifier,
) {
    // Idle breathing scale (0.98 → 1.02)
    val idleBreath by rememberInfiniteTransition(label = "breath").animateFloat(
        initialValue = 0.98f,
        targetValue  = 1.02f,
        animationSpec = infiniteRepeatable(
            animation  = tween(3000, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "breathScale",
    )

    // Scanning pulse (1.0 → 1.06 → 1.0)
    val scanPulse by rememberInfiniteTransition(label = "scanPulse").animateFloat(
        initialValue = 1.0f,
        targetValue  = 1.06f,
        animationSpec = infiniteRepeatable(
            animation  = tween(800, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "scanPulse",
    )

    // Reticle color — animates between silver (idle) and red (scanning)
    val bracketAlpha by animateFloatAsState(
        targetValue   = if (isScanning) 1f else 0.45f,
        animationSpec = tween(300),
        label         = "bracketAlpha",
    )
    val bracketColor = if (isScanning) RedCore.copy(alpha = bracketAlpha) else Silver40.copy(alpha = bracketAlpha)

    // Confidence-driven closure: at 0% brackets are wide, at 100% they close in ~20%
    val closureFactor = (confidence.coerceIn(0f, 1f) * 0.20f)

    Canvas(modifier = modifier.fillMaxSize()) {
        val w = size.width
        val h = size.height
        val cx = w / 2f
        val cy = h / 2f

        val baseScale = if (isScanning) scanPulse else idleBreath
        val reticleW = (w * 0.70f) * baseScale * (1f - closureFactor)
        val reticleH = (h * 0.42f) * baseScale * (1f - closureFactor)
        val armLen   = 40f * baseScale
        val thick    = if (isScanning) 3f else 2f

        drawReticle(
            centerX   = cx,
            centerY   = cy,
            boxW      = reticleW,
            boxH      = reticleH,
            armLength = armLen,
            strokeW   = thick,
            color     = bracketColor,
        )

        // Red corner glow dots when scanning
        if (isScanning) {
            val left   = cx - reticleW / 2f
            val right  = cx + reticleW / 2f
            val top    = cy - reticleH / 2f
            val bottom = cy + reticleH / 2f
            val glowR  = 5f
            val glowColor = RedGlow.copy(alpha = 0.6f * bracketAlpha)
            drawCircle(glowColor, glowR, Offset(left, top))
            drawCircle(glowColor, glowR, Offset(right, top))
            drawCircle(glowColor, glowR, Offset(left, bottom))
            drawCircle(glowColor, glowR, Offset(right, bottom))
        }
    }
}

private fun DrawScope.drawReticle(
    centerX: Float, centerY: Float,
    boxW: Float, boxH: Float,
    armLength: Float, strokeW: Float,
    color: Color,
) {
    val left   = centerX - boxW / 2f
    val right  = centerX + boxW / 2f
    val top    = centerY - boxH / 2f
    val bottom = centerY + boxH / 2f

    // Use path-style individual line draws with round caps
    fun line(x1: Float, y1: Float, x2: Float, y2: Float) {
        drawLine(color, Offset(x1, y1), Offset(x2, y2), strokeW, StrokeCap.Round)
    }

    // Top-left
    line(left, top + armLength, left, top); line(left, top, left + armLength, top)
    // Top-right
    line(right - armLength, top, right, top); line(right, top, right, top + armLength)
    // Bottom-left
    line(left, bottom - armLength, left, bottom); line(left, bottom, left + armLength, bottom)
    // Bottom-right
    line(right - armLength, bottom, right, bottom); line(right, bottom, right, bottom - armLength)
}
