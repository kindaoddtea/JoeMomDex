package com.pokedex.animal.ui.components

import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.material3.Text
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay

/**
 * Reusable typewriter text that reveals [text] letter-by-letter.
 * Triggers whenever [text] changes (LaunchedEffect keyed on text).
 *
 * @param charDelay ms between each character reveal (default 50ms = ~20 chars/sec)
 * @param onComplete called once all characters are displayed
 */
@Composable
fun TypewriterText(
    text: String,
    modifier: Modifier = Modifier,
    style: TextStyle = TextStyle(
        fontFamily = FontFamily.Default,
        fontWeight = FontWeight.ExtraBold,
        fontSize = 28.sp,
        letterSpacing = 2.sp,
        color = Color.Unspecified,
    ),
    charDelay: Long = 50L,
    onComplete: () -> Unit = {},
) {
    var displayed by remember { mutableStateOf("") }

    LaunchedEffect(text) {
        displayed = ""
        for (i in text.indices) {
            displayed = text.substring(0, i + 1)
            delay(charDelay)
        }
        onComplete()
    }

    Text(
        text     = displayed,
        modifier = modifier,
        style    = style,
    )
}
