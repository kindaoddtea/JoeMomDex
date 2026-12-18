package com.pokedex.animal.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.rememberAsyncImagePainter
import coil.request.ImageRequest
import com.pokedex.animal.data.catches.CatchDao
import com.pokedex.animal.data.catches.CatchEntity
import com.pokedex.animal.data.catches.Tier
import com.pokedex.animal.ui.components.CatchLabel
import com.pokedex.animal.ui.components.color
import com.pokedex.animal.ui.theme.*
import java.io.File

enum class CollectionFilter {
    ALL,
    COMMON,
    UNCOMMON,
    RARE,
    EPIC,
    LEGENDARY
}

@Composable
fun CollectionScreen(
    catchDao: CatchDao,
    onBack: () -> Unit,
    onSelectCatch: (CatchEntity) -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val allCatches: List<CatchEntity> by catchDao.getAllSavedFlow().collectAsState(initial = emptyList())
    var currentFilter by remember { mutableStateOf(CollectionFilter.ALL) }

    val filteredCatches = remember(allCatches, currentFilter) {
        when (currentFilter) {
            CollectionFilter.ALL -> allCatches
            CollectionFilter.COMMON -> allCatches.filter { it.tier.equals("COMMON", ignoreCase = true) }
            CollectionFilter.UNCOMMON -> allCatches.filter { it.tier.equals("UNCOMMON", ignoreCase = true) }
            CollectionFilter.RARE -> allCatches.filter { it.tier.equals("RARE", ignoreCase = true) }
            CollectionFilter.EPIC -> allCatches.filter { it.tier.equals("EPIC", ignoreCase = true) }
            CollectionFilter.LEGENDARY -> allCatches.filter { it.tier.equals("LEGENDARY", ignoreCase = true) }
        }
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Silver05),
    ) {
        Column(modifier = Modifier.fillMaxSize().statusBarsPadding()) {
            // ── Top Bar ───────────────────────────────────────────────────────
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    IconButton(onClick = onBack) {
                        Text("←", color = Pearl, fontSize = 22.sp, fontWeight = FontWeight.Bold)
                    }
                    Spacer(Modifier.width(4.dp))
                    Text(
                        text = "MY DEX",
                        color = Pearl,
                        fontSize = 18.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 2.sp,
                        fontFamily = FontFamily.SansSerif,
                    )
                }

                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(12.dp))
                        .background(Silver20)
                        .border(1.dp, GlassBorder, RoundedCornerShape(12.dp))
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Text(
                        text = "${allCatches.size} CAUGHT",
                        color = Crimson,
                        fontSize = 11.sp,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                    )
                }
            }

            // ── Filter Chips ──────────────────────────────────────────────────
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(horizontal = 16.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                CollectionFilter.entries.forEach { filter ->
                    val isSelected = currentFilter == filter
                    val filterColor = when (filter) {
                        CollectionFilter.ALL -> Crimson
                        CollectionFilter.COMMON -> TierCommon
                        CollectionFilter.UNCOMMON -> TierUncommon
                        CollectionFilter.RARE -> TierRare
                        CollectionFilter.EPIC -> TierEpic
                        CollectionFilter.LEGENDARY -> TierLegendary
                    }

                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(16.dp))
                            .background(if (isSelected) filterColor else Silver15)
                            .border(
                                1.dp,
                                if (isSelected) Color.Transparent else Silver30,
                                RoundedCornerShape(16.dp)
                            )
                            .clickable { currentFilter = filter }
                            .padding(horizontal = 12.dp, vertical = 6.dp),
                    ) {
                        Text(
                            text = filter.name,
                            color = if (isSelected) (if (filter == CollectionFilter.LEGENDARY) Ink else Pearl) else Pearl70,
                            fontSize = 11.sp,
                            fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium,
                            fontFamily = FontFamily.Monospace,
                        )
                    }
                }
            }

            Spacer(Modifier.height(8.dp))

            // ── 3-Column Catch Grid ───────────────────────────────────────────
            if (filteredCatches.isEmpty()) {
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(bottom = 60.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text("◎", fontSize = 48.sp, color = Silver40)
                        Spacer(Modifier.height(12.dp))
                        Text(
                            text = if (allCatches.isEmpty()) "NO SPECIMENS CAUGHT YET" else "NO SPECIMENS IN THIS CATEGORY",
                            color = Silver60,
                            fontSize = 13.sp,
                            fontFamily = FontFamily.Monospace,
                            letterSpacing = 1.sp,
                        )
                        Spacer(Modifier.height(6.dp))
                        Text(
                            text = "Point camera and tap CATCH to add entries",
                            color = Silver50,
                            fontSize = 12.sp,
                        )
                    }
                }
            } else {
                LazyVerticalGrid(
                    columns = GridCells.Fixed(3),
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(horizontal = 12.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                    contentPadding = PaddingValues(bottom = 24.dp),
                ) {
                    items(items = filteredCatches, key = { it.id }) { item ->
                        val photoFile = File(context.filesDir, item.photoPath)
                        val tierEnum = runCatching { Tier.valueOf(item.tier.uppercase()) }.getOrDefault(Tier.COMMON)

                        Box(
                            modifier = Modifier
                                .aspectRatio(1f)
                                .clip(RoundedCornerShape(10.dp))
                                .background(Silver20)
                                .border(0.5.dp, GlassBorder, RoundedCornerShape(10.dp))
                                .clickable { onSelectCatch(item) },
                        ) {
                            // Photo
                            Image(
                                painter = rememberAsyncImagePainter(
                                    ImageRequest.Builder(context)
                                        .data(photoFile)
                                        .crossfade(true)
                                        .build()
                                ),
                                contentDescription = item.kindLabel,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier.fillMaxSize(),
                            )

                            // Top tier dot
                            Box(
                                modifier = Modifier
                                    .padding(6.dp)
                                    .size(8.dp)
                                    .clip(CircleShape)
                                    .background(tierEnum.color())
                                    .align(Alignment.TopStart),
                            )

                            // Bottom gradient label
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .align(Alignment.BottomCenter)
                                    .background(
                                        Brush.verticalGradient(
                                            listOf(Color.Transparent, Color.Black.copy(alpha = 0.85f))
                                        )
                                    )
                                    .padding(horizontal = 6.dp, vertical = 4.dp),
                            ) {
                                CatchLabel(
                                    nickname = item.nickname,
                                    kind = item.kindLabel,
                                    primaryFontSize = 10,
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}
