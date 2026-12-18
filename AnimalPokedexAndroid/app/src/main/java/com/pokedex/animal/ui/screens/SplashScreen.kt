package com.pokedex.animal.ui.screens

import androidx.compose.animation.core.*
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pokedex.animal.R
import com.pokedex.animal.data.ModelManager
import com.pokedex.animal.ui.theme.*
import kotlinx.coroutines.delay

/**
 * SplashScreen — Clean, friendly loading screen for Joemomdex.
 * No technical jargon, no fake boot sequences.
 */
@Composable
fun SplashScreen(
    manager: ModelManager,
    onComplete: () -> Unit,
) {
    val progress by manager.progress.collectAsState()

    LaunchedEffect(progress) {
        if (progress >= 1f) onComplete()
    }

    var contentAlpha by remember { mutableStateOf(0f) }
    val contentFade by animateFloatAsState(
        targetValue   = contentAlpha,
        animationSpec = tween(500),
        label         = "contentFade",
    )
    LaunchedEffect(Unit) {
        delay(100)
        contentAlpha = 1f
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Pearl08),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 36.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            // App Icon
            Image(
                painter            = painterResource(R.drawable.pokedex_icon),
                contentDescription = "Joemomdex",
                modifier           = Modifier
                    .size(100.dp)
                    .clip(RoundedCornerShape(24.dp))
                    .shadow(
                        elevation    = 16.dp,
                        shape        = RoundedCornerShape(24.dp),
                        spotColor    = Crimson.copy(alpha = 0.5f),
                        ambientColor = Ink.copy(alpha = 0.4f),
                    ),
            )

            Spacer(Modifier.height(32.dp))

            // App Name
            Text(
                text          = "JOEMOMDEX",
                color         = Pearl.copy(alpha = contentFade),
                fontSize      = 24.sp,
                fontWeight    = FontWeight.Bold,
                letterSpacing = 4.sp,
                fontFamily    = FontFamily.SansSerif,
                textAlign     = TextAlign.Center,
            )

            Spacer(Modifier.height(12.dp))

            // Friendly status text
            Text(
                text          = "Hold on, Joemomdex is getting ready…",
                color         = Pearl70.copy(alpha = contentFade),
                fontSize      = 15.sp,
                fontWeight    = FontWeight.Normal,
                fontFamily    = FontFamily.SansSerif,
                textAlign     = TextAlign.Center,
            )

            Spacer(Modifier.height(36.dp))

            // Centered progress bar & percentage
            Column(
                modifier = Modifier.width(220.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                LinearProgressIndicator(
                    progress   = { progress },
                    modifier   = Modifier
                        .fillMaxWidth()
                        .height(6.dp)
                        .clip(RoundedCornerShape(3.dp)),
                    color      = Crimson,
                    trackColor = Pearl15,
                )
                Spacer(Modifier.height(10.dp))
                Text(
                    text       = "${(progress * 100).toInt()}%",
                    color      = Pearl50,
                    fontSize   = 12.sp,
                    fontFamily = FontFamily.SansSerif,
                    fontWeight = FontWeight.Medium,
                )
            }
        }
    }
}
