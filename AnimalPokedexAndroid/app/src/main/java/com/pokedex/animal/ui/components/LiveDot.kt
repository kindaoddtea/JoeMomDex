package com.pokedex.animal.ui.components

import androidx.compose.animation.core.*
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.pokedex.animal.ui.theme.RedCore
import com.pokedex.animal.ui.theme.RedGlow
import com.pokedex.animal.ui.theme.Silver50

/**
 * Breathing status dot.
 *  • idle    → Silver50, static
 *  • active  → RedCore, pulsing alpha 0.55 → 1.0
 */
@Composable
fun LiveDot(
    active: Boolean,
    size: Dp = 8.dp,
    modifier: Modifier = Modifier,
) {
    val alpha by rememberInfiniteTransition(label = "dot").animateFloat(
        initialValue  = if (active) 0.55f else 1f,
        targetValue   = 1f,
        animationSpec = infiniteRepeatable(
            animation  = tween(700, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "dotAlpha",
    )

    val color = if (active) RedCore.copy(alpha = if (active) alpha else 1f) else Silver50

    Canvas(modifier = modifier.size(size)) {
        val r = this.size.width / 2f
        drawCircle(color = color, radius = r, center = Offset(r, r))
        if (active) {
            drawCircle(
                color  = RedGlow.copy(alpha = alpha * 0.3f),
                radius = r * 2.0f,
                center = Offset(r, r),
            )
        }
    }
}
