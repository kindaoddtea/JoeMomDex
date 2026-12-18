package com.pokedex.animal.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pokedex.animal.ui.theme.Crimson
import com.pokedex.animal.ui.theme.Ink
import com.pokedex.animal.ui.theme.Pearl

/**
 * Primary SCAN button — flat 2D, Crimson fill, pearl label.
 * Always centred in its parent via Modifier.align or Box.
 */
@Composable
fun ScanButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier.width(220.dp),
) {
    Button(
        onClick = onClick,
        shape = RoundedCornerShape(12.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = Pearl.copy(alpha = 0.12f),
            contentColor   = Pearl,
            disabledContainerColor = Pearl.copy(alpha = 0.05f),
            disabledContentColor   = Pearl.copy(alpha = 0.5f),
        ),
        border = BorderStroke(1.5.dp, Pearl.copy(alpha = 0.7f)),
        elevation = ButtonDefaults.buttonElevation(
            defaultElevation = 2.dp,
            pressedElevation = 0.dp,
        ),
        modifier = modifier
            .height(52.dp),
    ) {
        Text(
            text          = "SCAN",
            fontSize      = 15.sp,
            fontFamily    = FontFamily.Monospace,
            fontWeight    = FontWeight.Bold,
            letterSpacing = 4.sp,
            color         = Pearl,
        )
    }
}
