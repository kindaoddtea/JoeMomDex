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
import com.pokedex.animal.ui.theme.RedGlow

/**
 * Horizontal light bar that sweeps top → bottom across the view.
 * Visible only while scanning. Fills within the reticle region.
 */
@Composable
fun ScanLineSweep(modifier: Modifier = Modifier) {
    val sweepY by rememberInfiniteTransition(label = "sweep").animateFloat(
        initialValue = 0f,
        targetValue  = 1f,
        animationSpec = infiniteRepeatable(
            animation  = tween(1800, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "sweepFraction",
    )

    Canvas(modifier = modifier.fillMaxSize()) {
        val w = size.width
        val h = size.height
        val lineY = h * sweepY
        val lineH = 42f

        // The sweep beam: Transparent → RedGlow(40%) → bright line → Transparent
        drawRect(
            brush = Brush.verticalGradient(
                colors = listOf(
                    Color.Transparent,
                    RedGlow.copy(alpha = 0.18f),
                    RedGlow.copy(alpha = 0.55f),
                    RedGlow.copy(alpha = 0.18f),
                    Color.Transparent,
                ),
                startY = lineY - lineH,
                endY   = lineY + lineH,
            ),
            topLeft = Offset(0f, lineY - lineH),
            size    = Size(w, lineH * 2f),
        )

        // Bright 1dp core line
        drawLine(
            color       = RedGlow.copy(alpha = 0.9f),
            start       = Offset(0f, lineY),
            end         = Offset(w, lineY),
            strokeWidth = 1.5f,
        )
    }
}
