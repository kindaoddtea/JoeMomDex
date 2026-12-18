package com.pokedex.animal.ui.components

import androidx.compose.animation.*
import androidx.compose.animation.core.*
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pokedex.animal.ui.theme.*
import kotlinx.coroutines.delay

/**
 * The confirmed-species data panel — slides up from below the frozen image.
 *
 * Animation sequence:
 *   1. Card fades in (300ms delay, 400ms fade)
 *   2. Species name types in character-by-character (ChakraPetch style via SansSerif bold)
 *   3. Scientific name fades in after typewriter finishes
 *   4. Narration streams word-by-word with last-word highlight
 *   5. Rescan button ALWAYS appears once narration completes (bug fix: no longer
 *      gated on narration.isNotEmpty())
 */
@Composable
fun SpeciesCard(
    species: String,
    scientificName: String,
    confidence: Float,
    narration: String,
    isNarrating: Boolean,
    onScanAgain: () -> Unit,
    onCatchIt: (() -> Unit)? = null,
    modifier: Modifier = Modifier,
) {
    // ── Card fade-in ─────────────────────────────────────────────────────────
    var cardVisible by remember(species) { mutableStateOf(false) }
    LaunchedEffect(species) {
        if (species.isNotEmpty()) { delay(50); cardVisible = true }
    }
    val cardAlpha by animateFloatAsState(
        targetValue   = if (cardVisible) 1f else 0f,
        animationSpec = tween(250),
        label         = "cardAlpha",
    )

    // ── Typewriter state ──────────────────────────────────────────────────────
    var displayedChars by remember(species) { mutableStateOf(0) }
    LaunchedEffect(species) {
        if (species.isEmpty()) return@LaunchedEffect
        delay(50)
        species.forEachIndexed { idx, _ ->
            displayedChars = idx + 1
            delay(12L) // Fast, futuristic 12ms ticker
        }
    }
    val displayedName = species.uppercase().take(displayedChars)

    // ── Scientific name fade-in after typewriter ───────────────────────────────
    var sciVisible by remember(species) { mutableStateOf(false) }
    LaunchedEffect(species) {
        delay(50L + species.length * 12L + 60L)
        sciVisible = true
    }
    val sciAlpha by animateFloatAsState(
        targetValue   = if (sciVisible) 1f else 0f,
        animationSpec = tween(200),
        label         = "sciAlpha",
    )

    // ── Rescan button: show once isNarrating becomes false (even if narration empty) ───
    val showButton = !isNarrating

    // ── Word highlight for narration ──────────────────────────────────────────
    val words = narration.trim().split(" ").filter { it.isNotEmpty() }
    val highlightIdx = if (isNarrating && words.isNotEmpty()) words.lastIndex else -1

    // ── Panel background with RedCore top edge ────────────────────────────────
    Box(
        modifier = modifier
            .alpha(cardAlpha)
            .drawBehind {
                // RedCore 2dp accent line along top edge
                drawLine(
                    color = RedCore,
                    start = Offset(0f, 1f),
                    end   = Offset(size.width, 1f),
                    strokeWidth = 2f,
                )
            }
            .background(Silver10)
            .padding(horizontal = 24.dp, vertical = 20.dp),
    ) {
        Column {
            // ── Species name — typewriter + large bold display ────────────────
            Row(verticalAlignment = Alignment.Bottom) {
                Text(
                    text          = displayedName,
                    color         = Silver90,
                    fontWeight    = FontWeight.Bold,
                    fontSize      = 30.sp,
                    fontFamily    = FontFamily.SansSerif,
                    letterSpacing = 1.5.sp,
                    lineHeight    = 34.sp,
                    modifier      = Modifier.weight(1f),
                )
                // Blinking cursor during typewriter
                if (displayedChars < species.length) {
                    val cursorAlpha by rememberInfiniteTransition(label = "cursor")
                        .animateFloat(0f, 1f, infiniteRepeatable(tween(500), RepeatMode.Reverse), label = "cur")
                    Text("|", color = RedCore.copy(alpha = cursorAlpha), fontSize = 28.sp, fontWeight = FontWeight.Bold)
                }
            }

            // ── Scientific name (italic, monospace, muted) ─────────────────────
            if (scientificName.isNotEmpty() && !scientificName.equals(species, ignoreCase = true)) {
                Text(
                    text      = scientificName,
                    color     = Silver60.copy(alpha = sciAlpha),
                    fontSize  = 13.sp,
                    fontStyle = FontStyle.Italic,
                    fontFamily = FontFamily.Monospace,
                    modifier  = Modifier.padding(top = 3.dp),
                )
            }

            Spacer(Modifier.height(14.dp))

            // ── Animated hairline divider ──────────────────────────────────────
            var dividerW by remember { mutableStateOf(0f) }
            LaunchedEffect(species) {
                delay(600)
                dividerW = 1f
            }
            val dividerProgress by animateFloatAsState(
                targetValue   = dividerW,
                animationSpec = tween(350, easing = FastOutSlowInEasing),
                label         = "divider",
            )
            Box(
                Modifier
                    .fillMaxWidth(dividerProgress.coerceAtLeast(0.001f))
                    .height(1.dp)
                    .background(Silver30)
            )

            Spacer(Modifier.height(14.dp))

            // ── Narration (word-by-word highlight) ────────────────────────────
            if (narration.isNotEmpty()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    AudioWaveform(isPlaying = isNarrating)
                    Spacer(Modifier.width(10.dp))
                    Text(
                        text = buildAnnotatedString {
                            words.forEachIndexed { idx, word ->
                                if (idx == highlightIdx) {
                                    withStyle(SpanStyle(
                                        color      = SilverChrome,
                                        fontWeight = FontWeight.SemiBold,
                                        background = RedCore.copy(alpha = 0.12f),
                                    )) { append(word) }
                                } else {
                                    withStyle(SpanStyle(color = Silver70)) { append(word) }
                                }
                                if (idx < words.lastIndex) append(" ")
                            }
                        },
                        fontSize   = 13.sp,
                        fontFamily = FontFamily.SansSerif,
                        lineHeight = 19.sp,
                    )
                }
                Spacer(Modifier.height(14.dp))
            }

            // ── Telemetry rows ────────────────────────────────────────────────
            TelemetryRow(
                label = "CONFIDENCE",
                value = "${(confidence * 100).toInt()}%",
            )

            Spacer(Modifier.height(18.dp))

            // ── Home & Catch It buttons ──────────────────────────────────────
            AnimatedVisibility(
                visible = showButton,
                enter   = fadeIn(tween(400)) + slideInVertically(
                    initialOffsetY = { 24 },
                    animationSpec  = PokedexMotion.settleOffset,
                ),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (onCatchIt != null) {
                        CatchItButton(
                            onClick  = onCatchIt,
                            modifier = Modifier.weight(1f),
                        )
                    }
                    HomeButton(
                        onClick  = onScanAgain,
                        modifier = if (onCatchIt != null) Modifier.weight(1f) else Modifier.fillMaxWidth(),
                    )
                }
            }

            // Bottom safe-area padding
            Spacer(Modifier.height(8.dp))
        }
    }
}
