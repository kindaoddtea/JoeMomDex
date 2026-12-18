package com.pokedex.animal.ui.screens

import androidx.compose.animation.core.*
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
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

@Composable
fun DownloadScreen(manager: ModelManager, onComplete: () -> Unit) {
    val progress    by manager.progress.collectAsState()
    val currentFile by manager.currentFile.collectAsState()
    val totalMB     by manager.totalSizeMB.collectAsState()

    LaunchedEffect(progress) {
        if (progress >= 1f) onComplete()
    }

    Box(
        Modifier
            .fillMaxSize()
            .background(Pearl08), 
        contentAlignment = Alignment.Center
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = Modifier.padding(32.dp),
        ) {
            // App Icon
            Image(
                painter             = painterResource(R.drawable.pokedex_icon),
                contentDescription  = "Pokédex",
                modifier            = Modifier
                    .size(90.dp)
                    .clip(RoundedCornerShape(20.dp))
                    .shadow(
                        elevation    = 12.dp,
                        shape        = RoundedCornerShape(20.dp),
                        spotColor    = Crimson.copy(alpha = 0.5f),
                        ambientColor = Ink.copy(alpha = 0.5f),
                    ),
            )

            Spacer(Modifier.height(32.dp))

            Text(
                text          = "JOEMOMDEX",
                color         = Pearl,
                fontSize      = 22.sp,
                fontWeight    = FontWeight.Bold,
                letterSpacing = 4.sp,
                fontFamily    = FontFamily.SansSerif,
            )

            Spacer(Modifier.height(8.dp))

            Text(
                "Downloading animal database (~${totalMB} MB)\nConnect to WiFi for faster download",
                color      = Pearl50,
                fontSize   = 12.sp,
                textAlign  = TextAlign.Center,
                lineHeight = 18.sp,
                fontFamily = FontFamily.SansSerif,
            )

            Spacer(Modifier.height(40.dp))

            // Progress bar
            LinearProgressIndicator(
                progress   = { progress },
                modifier   = Modifier.fillMaxWidth().height(4.dp).clip(RoundedCornerShape(2.dp)),
                color      = Crimson,
                trackColor = Pearl15,
            )

            Spacer(Modifier.height(12.dp))

            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(
                    currentFile.ifEmpty { "Starting…" },
                    color      = Pearl50,
                    fontSize   = 10.sp,
                    fontFamily = FontFamily.Monospace,
                    modifier   = Modifier.weight(1f),
                )
                Text(
                    "${(progress * 100).toInt()}%",
                    color      = Crimson,
                    fontSize   = 10.sp,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.Bold,
                )
            }
        }
    }
}
