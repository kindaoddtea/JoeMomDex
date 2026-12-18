package com.pokedex.animal.ui.components

import androidx.compose.foundation.layout.Column
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.sp
import com.pokedex.animal.ui.theme.Pearl
import com.pokedex.animal.ui.theme.Silver60

/**
 * Shared CatchLabel component:
 * Shows nickname as primary if set (with kind in secondary subtitle),
 * otherwise kind as primary.
 */
@Composable
fun CatchLabel(
    nickname: String?,
    kind: String,
    modifier: Modifier = Modifier,
    primaryFontSize: Int = 13,
) {
    Column(modifier = modifier) {
        if (!nickname.isNullOrBlank()) {
            Text(
                text = nickname,
                color = Pearl,
                fontSize = primaryFontSize.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.SansSerif,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Text(
                text = kind,
                color = Silver60,
                fontSize = (primaryFontSize - 2).coerceAtLeast(10).sp,
                fontWeight = FontWeight.Normal,
                fontFamily = FontFamily.SansSerif,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        } else {
            Text(
                text = kind,
                color = Pearl,
                fontSize = primaryFontSize.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.SansSerif,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}
