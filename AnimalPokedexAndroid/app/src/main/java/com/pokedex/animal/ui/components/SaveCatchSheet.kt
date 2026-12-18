package com.pokedex.animal.ui.components

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.rememberAsyncImagePainter
import coil.request.ImageRequest
import com.pokedex.animal.data.SpeciesDb
import com.pokedex.animal.data.SpeciesRecord
import com.pokedex.animal.data.catches.*
import com.pokedex.animal.ui.theme.*
import kotlinx.coroutines.launch
import java.io.File

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SaveCatchSheet(
    result: CatchFlowResult.Success,
    catchRepository: CatchRepository,
    speciesDb: SpeciesDb?,
    onDismiss: () -> Unit,
    onSaved: (CatchEntity) -> Unit,
) {
    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()
    val entity = result.entity

    var kind by remember { mutableStateOf(entity.kindLabel) }
    var scientificName by remember { mutableStateOf(entity.idScientific) }
    var nickname by remember { mutableStateOf(entity.nickname ?: "") }
    var selectedSpeciesIndex by remember { mutableStateOf(entity.kindSpeciesIndex) }
    var suggestions by remember { mutableStateOf<List<SpeciesRecord>>(emptyList()) }
    var showSuggestions by remember { mutableStateOf(false) }

    LaunchedEffect(kind) {
        if (showSuggestions && kind.length >= 2 && speciesDb != null) {
            suggestions = speciesDb.search(kind, limit = 5)
        } else {
            suggestions = emptyList()
        }
    }

    ModalBottomSheet(
        onDismissRequest = {
            coroutineScope.launch {
                catchRepository.releaseCatch(entity.id)
            }
            onDismiss()
        },
        containerColor = Silver10,
        dragHandle = { BottomSheetDefaults.DragHandle(color = Silver50) },
        shape = RoundedCornerShape(topStart = 20.dp, topEnd = 20.dp),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 24.dp)
                .padding(bottom = 32.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            // Header badge + title
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .background(result.tier.color())
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Text(
                        text = result.tier.name,
                        color = Ink,
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 1.sp,
                    )
                }

                Text(
                    text = "SAVE TO MY DEX",
                    color = Pearl,
                    fontSize = 14.sp,
                    fontFamily = FontFamily.SansSerif,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 1.5.sp,
                )
            }

            Spacer(Modifier.height(16.dp))

            val photoFile = remember(entity.photoPath) {
                val permanent = File(context.filesDir, entity.photoPath)
                if (permanent.exists()) permanent else result.photoFile
            }

            // 360p Photo thumbnail preview
            Image(
                painter = rememberAsyncImagePainter(
                    ImageRequest.Builder(context)
                        .data(photoFile)
                        .crossfade(true)
                        .build()
                ),
                contentDescription = "Catch Photo",
                contentScale = ContentScale.Crop,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(160.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .border(1.dp, GlassBorder, RoundedCornerShape(12.dp)),
            )

            Spacer(Modifier.height(16.dp))

            // Kind / Species Name (Autocompleting against SpeciesDb)
            OutlinedTextField(
                value = kind,
                onValueChange = {
                    kind = it
                    showSuggestions = true
                },
                label = { Text("Species / Kind", color = Silver60) },
                singleLine = true,
                colors = OutlinedTextFieldDefaults.colors(
                    focusedTextColor = Pearl,
                    unfocusedTextColor = Pearl90,
                    focusedBorderColor = Crimson,
                    unfocusedBorderColor = Silver30,
                    focusedLabelColor = Crimson,
                ),
                modifier = Modifier.fillMaxWidth(),
            )

            if (suggestions.isNotEmpty()) {
                Surface(
                    color = Silver20,
                    shape = RoundedCornerShape(8.dp),
                    border = androidx.compose.foundation.BorderStroke(1.dp, Silver30),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 4.dp),
                ) {
                    LazyColumn(modifier = Modifier.heightIn(max = 140.dp)) {
                        items(suggestions) { item ->
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable {
                                        kind = if (item.commonName.isNotEmpty()) item.commonName else item.scientificName
                                        scientificName = item.scientificName
                                        selectedSpeciesIndex = item.id
                                        showSuggestions = false
                                    }
                                    .padding(horizontal = 12.dp, vertical = 8.dp),
                            ) {
                                Text(
                                    text = if (item.commonName.isNotEmpty()) item.commonName else item.scientificName,
                                    color = Pearl,
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.Medium,
                                )
                                Text(
                                    text = item.scientificName,
                                    color = Silver60,
                                    fontSize = 11.sp,
                                    fontFamily = FontFamily.SansSerif,
                                )
                            }
                        }
                    }
                }
            }

            Spacer(Modifier.height(12.dp))

            // Nickname field
            OutlinedTextField(
                value = nickname,
                onValueChange = { nickname = it },
                label = { Text("Nickname (optional)", color = Silver60) },
                placeholder = { Text("e.g. Fluffy", color = Silver40) },
                singleLine = true,
                colors = OutlinedTextFieldDefaults.colors(
                    focusedTextColor = Pearl,
                    unfocusedTextColor = Pearl90,
                    focusedBorderColor = Crimson,
                    unfocusedBorderColor = Silver30,
                    focusedLabelColor = Crimson,
                ),
                modifier = Modifier.fillMaxWidth(),
            )

            Spacer(Modifier.height(24.dp))

            // Action buttons: CANCEL & SAVE
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                OutlinedButton(
                    onClick = {
                        coroutineScope.launch {
                            catchRepository.releaseCatch(entity.id)
                        }
                        onDismiss()
                    },
                    shape = RoundedCornerShape(12.dp),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = Silver70),
                    border = androidx.compose.foundation.BorderStroke(1.dp, Silver30),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp),
                ) {
                    Text("CANCEL", fontFamily = FontFamily.Monospace, fontSize = 13.sp)
                }

                Button(
                    onClick = {
                        coroutineScope.launch {
                            catchRepository.saveCatch(
                                id               = entity.id,
                                kindLabel        = kind.trim().ifEmpty { entity.kindLabel },
                                kindSpeciesIndex = selectedSpeciesIndex,
                                nickname         = nickname.trim().ifEmpty { null }
                            )
                            val updated = catchRepository.getById(entity.id) ?: entity
                            onSaved(updated)
                        }
                    },
                    shape = RoundedCornerShape(12.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Crimson,
                        contentColor = Pearl,
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .height(48.dp),
                ) {
                    Text("SAVE", fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold, fontSize = 13.sp)
                }
            }
        }
    }
}
