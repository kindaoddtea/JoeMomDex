package com.pokedex.animal.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pokedex.animal.ui.theme.*

/**
 * Primary CATCH button for one-shot photo capture and roll.
 * Styled with iconic Joemomdex pearl/crimson aesthetic.
 */
@Composable
fun CatchButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    Button(
        onClick = onClick,
        enabled = enabled,
        shape = RoundedCornerShape(12.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = Crimson,
            contentColor   = Pearl,
            disabledContainerColor = Crimson.copy(alpha = 0.4f),
            disabledContentColor   = Pearl.copy(alpha = 0.5f),
        ),
        border = BorderStroke(1.5.dp, Crimson),
        elevation = ButtonDefaults.buttonElevation(
            defaultElevation = 4.dp,
            pressedElevation = 1.dp,
        ),
        modifier = modifier
            .height(52.dp)
            .shadow(
                elevation    = 8.dp,
                shape        = RoundedCornerShape(12.dp),
                ambientColor = Crimson.copy(alpha = 0.6f),
                spotColor    = Crimson.copy(alpha = 0.5f),
            ),
    ) {
        Text(
            text          = "◎  CATCH",
            fontSize      = 15.sp,
            fontFamily    = FontFamily.Monospace,
            fontWeight    = FontWeight.Bold,
            letterSpacing = 2.sp,
            color         = Pearl,
        )
    }
}

/**
 * CATCH IT button placed inside the confirmed SpeciesCard (Flow B).
 */
@Composable
fun CatchItButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Button(
        onClick = onClick,
        shape = RoundedCornerShape(14.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = Crimson,
            contentColor   = Pearl,
        ),
        border = BorderStroke(1.5.dp, Pearl.copy(alpha = 0.4f)),
        elevation = ButtonDefaults.buttonElevation(
            defaultElevation = 4.dp,
            pressedElevation = 1.dp,
        ),
        modifier = modifier
            .height(50.dp)
            .shadow(
                elevation    = 6.dp,
                shape        = RoundedCornerShape(14.dp),
                ambientColor = Crimson.copy(alpha = 0.6f),
                spotColor    = Crimson.copy(alpha = 0.6f),
            ),
    ) {
        Text(
            text          = "◎  CATCH IT",
            fontSize      = 14.sp,
            fontFamily    = FontFamily.SansSerif,
            fontWeight    = FontWeight.Bold,
            letterSpacing = 1.sp,
        )
    }
}
