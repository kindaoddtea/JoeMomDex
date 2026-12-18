package com.pokedex.animal.ui.theme

import androidx.compose.animation.core.*
import androidx.compose.ui.unit.IntOffset

/**
 * Shared spring presets — use these everywhere so motion feels
 * consistent across the entire app. NOTHING uses linear or default
 * tween easing except continuous rotations.
 */
object PokedexMotion {
    /** Snappy, responsive — button presses, small state changes */
    val snappy = spring<Float>(
        dampingRatio = Spring.DampingRatioNoBouncy,
        stiffness    = Spring.StiffnessMedium,
    )

    /** The signature "settle with overshoot" — specimen lift, panel rise */
    val settle = spring<Float>(
        dampingRatio = Spring.DampingRatioMediumBouncy,
        stiffness    = Spring.StiffnessLow,
    )

    /** Heavy, deliberate — large panel transitions */
    val weighted = spring<Float>(
        dampingRatio = Spring.DampingRatioLowBouncy,
        stiffness    = Spring.StiffnessVeryLow,
    )

    /** For offset/IntOffset animations (specimen dock) */
    val settleOffset = spring<IntOffset>(
        dampingRatio = Spring.DampingRatioMediumBouncy,
        stiffness    = Spring.StiffnessLow,
    )
}
