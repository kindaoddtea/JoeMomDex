package com.pokedex.animal.ui.components

import androidx.compose.foundation.layout.*
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pokedex.animal.ui.theme.Silver50
import com.pokedex.animal.ui.theme.Silver80

/**
 * "LABEL ·········· VALUE" monospace readout row.
 * The dots fill space between label and value giving a data-table look.
 */
@Composable
fun TelemetryRow(
    label: String,
    value: String,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier          = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment     = Alignment.CenterVertically,
    ) {
        Text(
            text       = label,
            fontSize   = 11.sp,
            fontWeight = FontWeight.Medium,
            fontFamily = FontFamily.Monospace,
            letterSpacing = 1.5.sp,
            color      = Silver50,
        )
        // Dotted spacer
        Box(modifier = Modifier.weight(1f).padding(horizontal = 6.dp)) {
            Text(
                text       = "·".repeat(20),
                fontSize   = 11.sp,
                fontFamily = FontFamily.Monospace,
                color      = Silver50.copy(alpha = 0.4f),
                maxLines   = 1,
                modifier   = Modifier.fillMaxWidth(),
            )
        }
        Text(
            text       = value,
            fontSize   = 11.sp,
            fontWeight = FontWeight.Medium,
            fontFamily = FontFamily.Monospace,
            letterSpacing = 0.5.sp,
            color      = Silver80,
        )
    }
}
