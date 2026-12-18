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
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pokedex.animal.ui.theme.Crimson
import com.pokedex.animal.ui.theme.Ink
import com.pokedex.animal.ui.theme.Pearl
import com.pokedex.animal.ui.theme.Pearl15

/**
 * HOME button on the species card to return back to the camera view with the SCAN button.
 */
@Composable
fun HomeButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Box(
        contentAlignment = Alignment.Center,
        modifier = modifier.fillMaxWidth(),
    ) {
        Button(
            onClick = onClick,
            shape = RoundedCornerShape(14.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = Pearl15,
                contentColor   = Pearl,
            ),
            border = BorderStroke(1.5.dp, Crimson),
            elevation = ButtonDefaults.buttonElevation(
                defaultElevation = 4.dp,
                pressedElevation = 1.dp,
            ),
            modifier = Modifier
                .width(220.dp)
                .height(52.dp)
                .shadow(
                    elevation    = 6.dp,
                    shape        = RoundedCornerShape(14.dp),
                    ambientColor = Ink.copy(alpha = 0.5f),
                    spotColor    = Ink.copy(alpha = 0.5f),
                ),
        ) {
            Text(
                text          = "⌂  HOME",
                fontSize      = 14.sp,
                fontFamily    = FontFamily.SansSerif,
                fontWeight    = FontWeight.Bold,
                letterSpacing = 2.sp,
                color         = Pearl,
            )
        }
    }
}

@Composable
fun RescanButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) = HomeButton(onClick = onClick, modifier = modifier)
