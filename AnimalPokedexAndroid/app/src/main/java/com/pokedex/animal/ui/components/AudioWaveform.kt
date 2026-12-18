package com.pokedex.animal.ui.components

import androidx.compose.animation.core.*
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.pokedex.animal.ui.theme.RedCore
import com.pokedex.animal.ui.theme.Silver40
import kotlin.math.sin

/**
 * 5-bar audio waveform indicator.
 * While [isPlaying] the bars animate with sine wave offsets.
 * When done they all collapse to a flat minimal line.
 */
@Composable
fun AudioWaveform(
    isPlaying: Boolean,
    modifier: Modifier = Modifier,
    barWidth: Dp = 3.dp,
    maxBarHeightDp: Dp = 18.dp,
    barCount: Int = 5,
) {
    val infiniteTransition = rememberInfiniteTransition(label = "wave")
    val phase by infiniteTransition.animateFloat(
        initialValue  = 0f,
        targetValue   = (2 * Math.PI).toFloat(),
        animationSpec = infiniteRepeatable(
            animation  = tween(1200, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "phase",
    )

    val activeAlpha by animateFloatAsState(
        targetValue   = if (isPlaying) 1f else 0f,
        animationSpec = tween(400),
        label         = "waveAlpha",
    )

    Canvas(
        modifier = modifier
            .height(maxBarHeightDp)
            .width((barWidth * barCount * 2).coerceAtLeast(40.dp))
    ) {
        val maxH = size.height
        val bw   = barWidth.toPx()
        val gap  = bw
        val totalW = barCount * (bw + gap) - gap
        val startX = (size.width - totalW) / 2f
        val cy = size.height / 2f

        repeat(barCount) { i ->
            val phaseOffset = i * (Math.PI.toFloat() / barCount)
            val rawH = if (isPlaying) {
                ((sin(phase + phaseOffset) + 1f) / 2f) * maxH * 0.85f + maxH * 0.12f
            } else {
                maxH * 0.08f
            }
            val barH = rawH.coerceAtLeast(3f)
            val color = if (isPlaying) RedCore.copy(alpha = activeAlpha) else Silver40.copy(alpha = 0.5f)
            val x = startX + i * (bw + gap) + bw / 2f
            drawLine(
                color       = color,
                start       = Offset(x, cy - barH / 2f),
                end         = Offset(x, cy + barH / 2f),
                strokeWidth = bw,
            )
        }
    }
}
