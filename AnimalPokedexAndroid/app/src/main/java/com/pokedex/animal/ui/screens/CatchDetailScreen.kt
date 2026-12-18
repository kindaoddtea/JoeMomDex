package com.pokedex.animal.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.rememberAsyncImagePainter
import coil.request.ImageRequest
import com.pokedex.animal.data.SpeciesDb
import com.pokedex.animal.data.catches.*
import com.pokedex.animal.ml.PokedexNarrator
import com.pokedex.animal.ml.PokedexSpeaker
import com.pokedex.animal.ui.components.CatchLabel
import com.pokedex.animal.ui.components.color
import com.pokedex.animal.ui.theme.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.*

@Composable
fun CatchDetailScreen(
    catchEntity: CatchEntity,
    catchRepository: CatchRepository,
    speciesDb: SpeciesDb?,
    speaker: PokedexSpeaker?,
    narrator: PokedexNarrator?,
    onBack: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()

    var currentCatch by remember { mutableStateOf(catchEntity) }
    var nicknameText by remember { mutableStateOf(catchEntity.nickname ?: "") }
    var isEditingNickname by remember { mutableStateOf(false) }
    var showReleaseDialog by remember { mutableStateOf(false) }
    var isSpeaking by remember { mutableStateOf(false) }

    val photoFile = remember(currentCatch.photoPath) { File(context.filesDir, currentCatch.photoPath) }
    val tierEnum = runCatching { Tier.valueOf(currentCatch.tier.uppercase()) }.getOrDefault(Tier.COMMON)

    // Lookup taxonomy from SpeciesDb
    val speciesRecord = remember(currentCatch.idScientific) {
        if (speciesDb != null) {
            speciesDb.getByScientificName(currentCatch.idScientific)
                ?: speciesDb.getByCommonName(currentCatch.kindLabel)
        } else null
    }

    val formattedDate = remember(currentCatch.caughtAt) {
        val sdf = SimpleDateFormat("MMM dd, yyyy · HH:mm", Locale.getDefault())
        sdf.format(Date(currentCatch.caughtAt))
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Silver05),
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .verticalScroll(rememberScrollState()),
        ) {
            // ── Top Navigation Bar ───────────────────────────────────────────
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                IconButton(onClick = onBack) {
                    Text("←", color = Pearl, fontSize = 22.sp, fontWeight = FontWeight.Bold)
                }

                // Release Button
                IconButton(onClick = { showReleaseDialog = true }) {
                    Text("🗑", color = Silver60, fontSize = 18.sp)
                }
            }

            // ── Photo View (360p short-side) ──────────────────────────────────
            Image(
                painter = rememberAsyncImagePainter(
                    ImageRequest.Builder(context)
                        .data(photoFile)
                        .crossfade(true)
                        .build()
                ),
                contentDescription = currentCatch.kindLabel,
                contentScale = ContentScale.Crop,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(260.dp)
                    .padding(horizontal = 16.dp)
                    .clip(RoundedCornerShape(16.dp))
                    .border(1.dp, GlassBorder, RoundedCornerShape(16.dp)),
            )

            Spacer(Modifier.height(16.dp))

            // ── Species Names & Tier Badge ────────────────────────────────────
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    CatchLabel(
                        nickname = currentCatch.nickname,
                        kind = currentCatch.kindLabel,
                        primaryFontSize = 22,
                        modifier = Modifier.weight(1f),
                    )

                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .background(tierEnum.color())
                            .padding(horizontal = 10.dp, vertical = 4.dp),
                    ) {
                        Text(
                            text = currentCatch.tier.uppercase(),
                            color = if (tierEnum == Tier.LEGENDARY) Ink else Pearl,
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 1.sp,
                        )
                    }
                }

                Spacer(Modifier.height(4.dp))

                Text(
                    text = currentCatch.idScientific,
                    color = Silver70,
                    fontSize = 14.sp,
                    fontStyle = FontStyle.Italic,
                    fontFamily = FontFamily.SansSerif,
                )

                Spacer(Modifier.height(4.dp))

                Text(
                    text = "Captured $formattedDate · Source: ${currentCatch.source}",
                    color = Silver50,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                )

                // Audio Narration Button
                if (speaker != null && narrator != null) {
                    Spacer(Modifier.height(16.dp))
                    Button(
                        onClick = {
                            if (isSpeaking) {
                                speaker.stop()
                                isSpeaking = false
                            } else {
                                isSpeaking = true
                                coroutineScope.launch {
                                    val sentences = narrator.collectSentences(
                                        species = currentCatch.kindLabel,
                                        index = currentCatch.idSpeciesIndex ?: -1,
                                        scientificName = currentCatch.idScientific
                                    )
                                    withContext(Dispatchers.IO) {
                                        speaker.speakAll(sentences)
                                    }
                                    isSpeaking = false
                                }
                            }
                        },
                        shape = RoundedCornerShape(10.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = Silver20,
                            contentColor = Pearl,
                        ),
                        border = androidx.compose.foundation.BorderStroke(1.dp, GlassBorder),
                        modifier = Modifier.fillMaxWidth().height(42.dp),
                    ) {
                        Text(
                            text = if (isSpeaking) "■  STOP NARRATION" else "▶  PLAY POKÉDEX ENTRY",
                            fontSize = 12.sp,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Bold,
                            letterSpacing = 1.sp,
                            color = if (isSpeaking) Crimson else Pearl,
                        )
                    }
                }

                // ── Taxonomy Hierarchy Chips ──────────────────────────────────
                if (speciesRecord != null) {
                    Spacer(Modifier.height(18.dp))
                    Text(
                        text = "TAXONOMY",
                        color = Silver50,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace,
                        letterSpacing = 1.5.sp,
                    )
                    Spacer(Modifier.height(8.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        listOfNotNull(
                            speciesRecord.className.takeIf { it.isNotEmpty() },
                            speciesRecord.orderName.takeIf { it.isNotEmpty() },
                            speciesRecord.family.takeIf { it.isNotEmpty() },
                            speciesRecord.genus.takeIf { it.isNotEmpty() },
                        ).forEach { rankTaxon ->
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(Silver15)
                                    .border(0.5.dp, Silver30, RoundedCornerShape(6.dp))
                                    .padding(horizontal = 8.dp, vertical = 4.dp),
                            ) {
                                Text(
                                    text = rankTaxon,
                                    color = Pearl90,
                                    fontSize = 11.sp,
                                    fontFamily = FontFamily.SansSerif,
                                )
                            }
                        }
                    }
                }

                // Fact / Description from database
                if (speciesRecord != null && (speciesRecord.fact.isNotEmpty() || speciesRecord.descriptor.isNotEmpty())) {
                    Spacer(Modifier.height(18.dp))
                    Text(
                        text = "FIELD NOTES",
                        color = Silver50,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace,
                        letterSpacing = 1.5.sp,
                    )
                    Spacer(Modifier.height(8.dp))
                    Surface(
                        color = Silver10,
                        shape = RoundedCornerShape(10.dp),
                        border = androidx.compose.foundation.BorderStroke(0.5.dp, GlassBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(
                            text = if (speciesRecord.fact.isNotEmpty()) speciesRecord.fact else speciesRecord.descriptor,
                            color = Pearl70,
                            fontSize = 13.sp,
                            lineHeight = 18.sp,
                            modifier = Modifier.padding(12.dp),
                        )
                    }
                }

                // ── Nickname Edit Section ─────────────────────────────────────
                Spacer(Modifier.height(18.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "NICKNAME",
                        color = Silver50,
                        fontSize = 10.sp,
                        fontFamily = FontFamily.Monospace,
                        letterSpacing = 1.5.sp,
                    )

                    TextButton(
                        onClick = {
                            if (isEditingNickname) {
                                coroutineScope.launch {
                                    catchRepository.saveCatch(
                                        id = currentCatch.id,
                                        kindLabel = currentCatch.kindLabel,
                                        kindSpeciesIndex = currentCatch.kindSpeciesIndex,
                                        nickname = nicknameText.trim().ifEmpty { null }
                                    )
                                    val updated = catchRepository.getById(currentCatch.id) ?: currentCatch
                                    currentCatch = updated
                                }
                            }
                            isEditingNickname = !isEditingNickname
                        }
                    ) {
                        Text(
                            text = if (isEditingNickname) "SAVE" else "EDIT",
                            color = Crimson,
                            fontSize = 11.sp,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                }

                if (isEditingNickname) {
                    OutlinedTextField(
                        value = nicknameText,
                        onValueChange = { nicknameText = it },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedTextColor = Pearl,
                            unfocusedTextColor = Pearl90,
                            focusedBorderColor = Crimson,
                            unfocusedBorderColor = Silver30,
                        ),
                    )
                } else {
                    Surface(
                        color = Silver10,
                        shape = RoundedCornerShape(10.dp),
                        border = androidx.compose.foundation.BorderStroke(0.5.dp, GlassBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(
                            text = if (nicknameText.isNotBlank()) nicknameText else "No nickname given.",
                            color = if (nicknameText.isNotBlank()) Pearl90 else Silver50,
                            fontSize = 13.sp,
                            fontStyle = if (nicknameText.isBlank()) FontStyle.Italic else FontStyle.Normal,
                            modifier = Modifier.padding(12.dp),
                        )
                    }
                }

                Spacer(Modifier.height(28.dp))

                OutlinedButton(
                    onClick = { showReleaseDialog = true },
                    shape = RoundedCornerShape(12.dp),
                    border = BorderStroke(1.dp, Crimson.copy(alpha = 0.6f)),
                    colors = ButtonDefaults.outlinedButtonColors(
                        contentColor = CrimsonBright,
                    ),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(48.dp),
                ) {
                    Text(
                        text = "RELEASE SPECIMEN",
                        fontSize = 12.sp,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 1.sp,
                    )
                }

                Spacer(Modifier.height(40.dp))
            }
        }

        // ── Release Confirmation Dialog ───────────────────────────────────────
        if (showReleaseDialog) {
            AlertDialog(
                onDismissRequest = { showReleaseDialog = false },
                title = {
                    Text(
                        text = "RELEASE SPECIMEN?",
                        color = Pearl,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        fontSize = 16.sp,
                    )
                },
                text = {
                    Text(
                        text = "Are you sure you want to release ${currentCatch.nickname ?: currentCatch.kindLabel} back to the wild? The photo and Pokédex record will be permanently deleted.",
                        color = Silver70,
                        fontSize = 13.sp,
                        lineHeight = 18.sp,
                    )
                },
                confirmButton = {
                    TextButton(
                        onClick = {
                            showReleaseDialog = false
                            coroutineScope.launch {
                                catchRepository.releaseCatch(currentCatch.id)
                                onBack()
                            }
                        }
                    ) {
                        Text("RELEASE", color = Crimson, fontWeight = FontWeight.Bold)
                    }
                },
                dismissButton = {
                    TextButton(onClick = { showReleaseDialog = false }) {
                        Text("KEEP", color = Silver70)
                    }
                },
                containerColor = Silver15,
                shape = RoundedCornerShape(16.dp),
            )
        }
    }
}
