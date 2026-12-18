package com.pokedex.animal.ui.components

import androidx.compose.animation.core.*
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import com.pokedex.animal.ui.theme.PokedexBlue
import com.pokedex.animal.ui.theme.ScanGreen
import com.pokedex.animal.ui.theme.ScanLineBlue

/**
 * Canvas-drawn scanner overlay composable.
 * Draws on top of the CameraX viewfinder:
 *   1. Animated corner brackets (targeting reticle)   — always visible
 *   2. Horizontal sweep scan line                     — only while [isScanning]
 *   3. Top-left pulsing green dot                     — only while [isScanning]
 *
 * All animations are pure Compose — no View animation system.
 */
@Composable
fun ScanOverlay(
    isScanning: Boolean,
    modifier: Modifier = Modifier,
) {
    // Green dot pulse: 0.3 → 1.0 opacity
    val dotAlpha by rememberInfiniteTransition(label = "dot").animateFloat(
        initialValue = 0.3f,
        targetValue  = 1.0f,
        animationSpec = infiniteRepeatable(
            animation  = tween(700, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "dotAlpha",
    )

    // Corner bracket scale pulse: 0.97 → 1.03
    val bracketScale by rememberInfiniteTransition(label = "bracket").animateFloat(
        initialValue = 0.97f,
        targetValue  = 1.03f,
        animationSpec = infiniteRepeatable(
            animation  = tween(1200, easing = LinearEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "bracketScale",
    )

    // Scan line sweep: 0f → 1f (fraction of canvas height)
    val sweepFraction by rememberInfiniteTransition(label = "sweep").animateFloat(
        initialValue = 0f,
        targetValue  = 1f,
        animationSpec = infiniteRepeatable(
            animation  = tween(2200, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "sweepFraction",
    )

    Canvas(modifier = modifier.fillMaxSize()) {
        val w = size.width
        val h = size.height

        // ── Corner targeting reticle ─────────────────────────────────────────
        val cx = w / 2f
        val cy = h / 2f
        val reticleW = (w * 0.65f) * bracketScale
        val reticleH = (h * 0.40f) * bracketScale
        val armLen   = 36f
        val thick    = 3.5f

        drawReticle(
            centerX = cx, centerY = cy,
            boxW = reticleW, boxH = reticleH,
            armLength = armLen,
            strokeW = thick,
            color = if (isScanning) PokedexBlue else PokedexBlue.copy(alpha = 0.5f),
        )

        if (isScanning) {
            // ── Sweeping scan line ───────────────────────────────────────────
            val topEdge    = cy - reticleH / 2f
            val bottomEdge = cy + reticleH / 2f
            val lineY      = topEdge + (bottomEdge - topEdge) * sweepFraction

            drawRect(
                brush = Brush.verticalGradient(
                    colors = listOf(Color.Transparent, ScanLineBlue, Color.Transparent),
                    startY = lineY - 18f,
                    endY   = lineY + 18f,
                ),
                topLeft = Offset(cx - reticleW / 2f, lineY - 18f),
                size    = Size(reticleW, 36f),
            )

            // ── Pulsing green dot (top-left of viewfinder) ──────────────────
            drawCircle(
                color  = ScanGreen.copy(alpha = dotAlpha),
                radius = 6f,
                center = Offset(28f, 28f),
            )
            // Outer ring glow
            drawCircle(
                color  = ScanGreen.copy(alpha = dotAlpha * 0.3f),
                radius = 11f,
                center = Offset(28f, 28f),
            )
        }
    }
}

/** Draws 4 L-shaped corner bracket strokes forming a targeting reticle. */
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
    val style  = Stroke(width = strokeW, cap = StrokeCap.Round)

    // Top-left corner
    drawLine(color, Offset(left, top + armLength), Offset(left, top), style.width)
    drawLine(color, Offset(left, top), Offset(left + armLength, top), style.width)

    // Top-right corner
    drawLine(color, Offset(right - armLength, top), Offset(right, top), style.width)
    drawLine(color, Offset(right, top), Offset(right, top + armLength), style.width)

    // Bottom-left corner
    drawLine(color, Offset(left, bottom - armLength), Offset(left, bottom), style.width)
    drawLine(color, Offset(left, bottom), Offset(left + armLength, bottom), style.width)

    // Bottom-right corner
    drawLine(color, Offset(right - armLength, bottom), Offset(right, bottom), style.width)
    drawLine(color, Offset(right, bottom), Offset(right, bottom - armLength), style.width)
}
