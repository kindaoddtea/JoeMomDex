package com.pokedex.animal.ui.components

import androidx.compose.animation.core.*
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pokedex.animal.ui.theme.*

/**
 * Segmented vote lock-on counter — e.g. [2/2].
 * Each segment scale-pops in when filled for a satisfying "tick" feel.
 *
 * @param filled    number of frames voted (0..total)
 * @param total     frames required for confirmation
 */
@Composable
fun VoteCounter(
    filled: Int,
    total: Int,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier          = modifier,
        horizontalArrangement = Arrangement.spacedBy(5.dp),
        verticalAlignment     = Alignment.CenterVertically,
    ) {
        Text(
            text       = "LOCK",
            fontSize   = 10.sp,
            fontWeight = FontWeight.Medium,
            fontFamily = FontFamily.Monospace,
            letterSpacing = 1.5.sp,
            color      = Silver50,
        )
        Spacer(Modifier.width(4.dp))
        repeat(total) { idx ->
            val isFilled = idx < filled
            val scale by animateFloatAsState(
                targetValue   = if (isFilled) 1f else 0.7f,
                animationSpec = spring(
                    dampingRatio = Spring.DampingRatioMediumBouncy,
                    stiffness    = Spring.StiffnessMedium,
                ),
                label = "seg$idx",
            )
            Box(
                modifier = Modifier
                    .scale(scale)
                    .width(16.dp)
                    .height(6.dp)
                    .clip(RoundedCornerShape(3.dp))
                    .background(if (isFilled) RedCore else Silver30),
            )
        }
    }
}
