package com.pokedex.animal.ui.theme

import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

// ── Typography system — all system fonts ─────────────────────────────────────
//  FontFamily.SansSerif  = Roboto  (display / species names)
//  FontFamily.Monospace  = Roboto Mono (telemetry / data readouts)
//  FontFamily.Default    = Roboto (body text)

val PokedexTypography = Typography(
    // Large species name display (BENGAL TIGER)
    displayLarge = TextStyle(
        fontFamily    = FontFamily.SansSerif,
        fontWeight    = FontWeight.Bold,
        fontSize      = 34.sp,
        letterSpacing = 1.5.sp,
        lineHeight    = 38.sp,
    ),
    // Latin name / secondary identifier
    titleMedium = TextStyle(
        fontFamily    = FontFamily.Monospace,
        fontWeight    = FontWeight.Normal,
        fontSize      = 14.sp,
        letterSpacing = 0.5.sp,
    ),
    // Telemetry labels ("CONFIDENCE ·· 98%")
    labelSmall = TextStyle(
        fontFamily    = FontFamily.Monospace,
        fontWeight    = FontWeight.Medium,
        fontSize      = 11.sp,
        letterSpacing = 2.sp,
    ),
    // Body narration text
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize   = 14.sp,
        lineHeight = 20.sp,
    ),
    // Boot log / status text
    bodySmall = TextStyle(
        fontFamily    = FontFamily.Monospace,
        fontWeight    = FontWeight.Normal,
        fontSize      = 12.sp,
        letterSpacing = 0.5.sp,
        lineHeight    = 18.sp,
    ),
)

// ── Material3 dark color scheme wired to Silver/Red palette ─────────────────
private val PrecisionDarkScheme = darkColorScheme(
    primary           = RedCore,
    onPrimary         = SilverChrome,
    primaryContainer  = Red20,
    secondary         = Silver50,
    onSecondary       = Silver90,
    background        = Silver05,
    surface           = Silver10,
    onBackground      = Silver90,
    onSurface         = Silver80,
    surfaceVariant    = Silver20,
    outline           = Silver30,
    error             = RedGlow,
)

// ── Theme composable ─────────────────────────────────────────────────────────
@Composable
fun PokedexTheme(
    content: @Composable () -> Unit,
) {
    MaterialTheme(
        colorScheme = PrecisionDarkScheme,
        typography  = PokedexTypography,
        content     = content,
    )
}
