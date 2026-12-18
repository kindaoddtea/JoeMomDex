package com.pokedex.animal.pipeline

import android.graphics.Bitmap
import android.util.Log
import com.pokedex.animal.data.catches.*
import com.pokedex.animal.ml.*
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*
import java.io.File

private const val TAG = "PokedexCatch"

sealed interface ScanState {
    data object Idle : ScanState
    data class Scanning(
        val candidate: String,
        val confidence: Float,
        val votesFilled: Int,
        val totalVotes: Int = 2
    ) : ScanState
    data class Confirmed(
        val rank: String,
        val species: String,
        val scientificName: String,
        val confidence: Float,
        val source: String
    ) : ScanState
}

/**
 * Central pipeline orchestrator for fast Snapdragon 8 Gen 5 inference.
 *
 * Coordinates:
 *   - BioCLIP 2 (447K species) + ARM NEON SimilarityEngine
 *   - Temporal voting (buffer=2, 80ms min frame spacing)
 *   - Speculative narration pre-fetch
 *   - Domestic breed specialist routing (strictly scoped to domestic dogs/cats)
 *   - Joemomdex Catch flows (Flow A one-shot & Flow B scan roll)
 */
class LivePipeline(
    private val bioclip: BioCLIPClassifier,
    private val dogBreed: BreedClassifier? = null,
    private val catBreed: BreedClassifier? = null,
    private val supervisedHeads: SupervisedHeads? = null,
    private val narrator: PokedexNarrator,
    private val speaker: PokedexSpeaker,
    val speciesDb: com.pokedex.animal.data.SpeciesDb? = null,
    val catchRepository: CatchRepository? = null,
    val resolver: CatchRateResolver? = null,
) {
    val photoStore: PhotoStore? get() = catchRepository?.photoStore
    val voter = TemporalVoter(
        bufferSize         = 2,
        minConfidence      = 0.12f,
        cooldownMs         = 10_000L,
        minFrameSpacingMs  = 80L,
    )

    // Instant-confirm threshold for high-confidence detections
    private val INSTANT_CONFIRM_THRESHOLD = 0.48f

    private val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())

    // ── Observable UI state ──────────────────────────────────────────────────
    private val _scanState = MutableStateFlow<ScanState>(ScanState.Idle)
    val scanState: StateFlow<ScanState> = _scanState.asStateFlow()

    private val _statusLine = MutableStateFlow("Ready to scan")
    val statusLine: StateFlow<String> = _statusLine.asStateFlow()

    private val _speciesName = MutableStateFlow("")
    val speciesName: StateFlow<String> = _speciesName.asStateFlow()

    private val _scientificName = MutableStateFlow("")
    val scientificName: StateFlow<String> = _scientificName.asStateFlow()

    private val _narration = MutableStateFlow("")
    val narration: StateFlow<String> = _narration.asStateFlow()

    private val _isNarrating = MutableStateFlow(false)
    val isNarrating: StateFlow<Boolean> = _isNarrating.asStateFlow()

    private val _isScanning = MutableStateFlow(false)
    val isScanning: StateFlow<Boolean> = _isScanning.asStateFlow()

    private val _currentScanCatch = MutableStateFlow<ScanCatchData?>(null)
    val currentScanCatch: StateFlow<ScanCatchData?> = _currentScanCatch.asStateFlow()

    var lastConfidence: Float = 0f
        private set

    @Volatile private var speculativeSpecies: String = ""
    @Volatile private var speculativeIndex: Int = -1
    @Volatile private var speculativeSentences: List<String> = emptyList()

    private val isClassifying = java.util.concurrent.atomic.AtomicBoolean(false)

    private data class RoutedClassification(
        val result: ClassificationResult,
        val isDomesticOverride: Boolean,
        val resolvedCommon: String,
        val resolvedScientific: String,
        val record: com.pokedex.animal.data.SpeciesRecord?,
    )

    private companion object {
        val CANID_PREFIXES = listOf(
            "Canis ", "Vulpes ", "Lycaon ", "Cuon ", "Chrysocyon ",
            "Urocyon ", "Nyctereutes ", "Otocyon ", "Speothos "
        )
        val FELID_PREFIXES = listOf(
            "Felis ", "Panthera ", "Acinonyx ", "Puma ", "Lynx ",
            "Leopardus ", "Caracal ", "Leptailurus ", "Neofelis ",
            "Prionailurus ", "Pardofelis ", "Catopuma ", "Herpailurus "
        )
    }

    /**
     * Unified Phase 1 router used by both Scan (Flow B) and One-Shot Catch (Flow A).
     * Eliminates substring matching, combines BioCLIP taxonomic neighborhood with supervised
     * 1024-d heads (v2.5) + ConvNeXt breed ensemble, and falls back safely to v2 anchors.
     */
    private suspend fun classifyWithRouting(
        bitmap: Bitmap,
        precomputedRaw: ClassificationResult? = null
    ): RoutedClassification {
        val raw = precomputedRaw ?: bioclip.classify(bitmap, topK = 20)

        var finalResult = raw
        var isDomesticOverride = false

        val heads = supervisedHeads
        if (heads != null && heads.isAvailable() && raw.embedding.size == 1024) {
            val top5 = raw.topK.take(5)
            val hasCanidInTop5 = top5.any { (lbl, _) -> CANID_PREFIXES.any { lbl.startsWith(it, ignoreCase = true) } }
            val hasFelidInTop5 = top5.any { (lbl, _) -> FELID_PREFIXES.any { lbl.startsWith(it, ignoreCase = true) } }
            val hasDomDogInTop5 = top5.any { (lbl, _) -> lbl.equals("Canis lupus familiaris", ignoreCase = true) }
            val hasDomCatInTop5 = top5.any { (lbl, _) -> lbl.equals("Felis catus", ignoreCase = true) }

            val gate = heads.predictGate(raw.embedding)!!
            val chooseDog = hasCanidInTop5 && (
                (gate.domesticDogProb >= 0.20f) ||
                (hasDomDogInTop5 && gate.domesticDogProb >= 0.08f)
            )
            val chooseCat = hasFelidInTop5 && !chooseDog && (
                hasDomCatInTop5 ||
                gate.domesticCatProb >= 0.55f ||
                (raw.genus == "felis" && gate.domesticCatProb >= 0.20f)
            )

            Log.d(
                TAG,
                "v2.5 Gate: canid=$hasCanidInTop5 felid=$hasFelidInTop5 gate=(dog=${"%.3f".format(gate.domesticDogProb)}, cat=${"%.3f".format(gate.domesticCatProb)}, wild=${"%.3f".format(gate.wildAnimalProb)}) -> chooseDog=$chooseDog chooseCat=$chooseCat"
            )

            if (chooseDog) {
                val v25Probs = heads.predictDogProbs(raw.embedding)
                val v25Labels = heads.dogHead?.labels
                val convRes = dogBreed?.classify(bitmap)?.takeIf { !it.isFailed }

                if (convRes != null && convRes.isWildOverride && gate.wildAnimalProb >= 0.45f) {
                    finalResult = convRes
                    isDomesticOverride = false
                } else {
                    val blended = LinkedHashMap<String, Float>()
                    if (v25Probs != null && v25Labels != null) {
                        val wBio = if (convRes != null) 0.35f else 1.0f
                        for (i in v25Labels.indices) {
                            blended[v25Labels[i]] = v25Probs[i] * wBio
                        }
                    }
                    if (convRes != null) {
                        val wConv = if (v25Probs != null) 0.65f else 1.0f
                        val keyLookup = blended.keys.associateBy { it.lowercase() }
                        for ((lbl, p) in convRes.topK) {
                            val matchedKey = keyLookup[lbl.lowercase()] ?: lbl
                            blended[matchedKey] = (blended[matchedKey] ?: 0f) + p * wConv
                        }
                    }

                    val ranked = blended.entries.sortedByDescending { it.value }
                    val topEntry = ranked.firstOrNull()
                    val bestBreed = topEntry?.key ?: "Domestic Dog"
                    val bestProb = topEntry?.value ?: gate.domesticDogProb
                    val isGeneric = bestProb < 0.28f || bestBreed == "Domestic Dog"
                    val resolvedConf = if (isGeneric) {
                        maxOf(raw.canisFamiliarisMass, gate.domesticDogProb, raw.confidence).coerceIn(0f, 0.90f)
                    } else {
                        bestProb.coerceIn(0f, 0.99f)
                    }

                    finalResult = ClassificationResult(
                        species = if (isGeneric) "Domestic Dog" else bestBreed,
                        confidence = resolvedConf,
                        source = "dog_breed",
                        genus = "Canis",
                        speciesIndex = -1,
                        topK = ranked.take(5).map { it.key to it.value },
                        genusConfidence = resolvedConf,
                        topGenus = "canis",
                        isGenericFallback = isGeneric,
                        scientificNameOverride = "Canis lupus familiaris",
                    )
                    isDomesticOverride = true
                }
            } else if (chooseCat) {
                val catProbs = heads.predictCatProbs(raw.embedding)
                val catLabels = heads.catHead?.labels
                if (catProbs != null && catLabels != null) {
                    val bestIdx = catProbs.indices.maxByOrNull { catProbs[it] } ?: 0
                    val rawCatName = catLabels.getOrElse(bestIdx) { "Domestic Cat" }
                    val bestProb = catProbs[bestIdx]
                    val isGeneric = bestProb < 0.45f
                    val displayCat = if (isGeneric) {
                        "Domestic Cat"
                    } else if (rawCatName.endsWith("Cat", ignoreCase = true)) {
                        rawCatName
                    } else {
                        "$rawCatName Cat"
                    }
                    val resolvedConf = if (isGeneric) {
                        maxOf(raw.felisCatusMass, gate.domesticCatProb, raw.confidence).coerceIn(0f, 0.90f)
                    } else {
                        bestProb.coerceIn(0f, 0.99f)
                    }
                    finalResult = ClassificationResult(
                        species = displayCat,
                        confidence = resolvedConf,
                        source = "cat_breed",
                        genus = "Felis",
                        speciesIndex = -1,
                        topK = catProbs.indices.sortedByDescending { catProbs[it] }.take(5).map { idx ->
                            val lbl = catLabels[idx]
                            (if (lbl.endsWith("Cat", ignoreCase = true)) lbl else "$lbl Cat") to catProbs[idx]
                        },
                        genusConfidence = resolvedConf,
                        topGenus = "felis",
                        isGenericFallback = isGeneric,
                        scientificNameOverride = "Felis catus",
                    )
                    isDomesticOverride = true
                }
            }
        } else {
            val domDogAnchor = raw.anchorScores["domestic_dog"] ?: 0f
            val wildWolfAnchor = raw.anchorScores["wild_wolf"] ?: 0f
            val domCatAnchor = raw.anchorScores["domestic_cat"] ?: 0f
            val wildFelidAnchor = raw.anchorScores["wild_felid"] ?: 0f
            val hasAnchors = raw.anchorScores.isNotEmpty()

            val dogAnchorOk = !hasAnchors || (domDogAnchor - wildWolfAnchor >= -0.01f)
            val catAnchorOk = !hasAnchors || (domCatAnchor - wildFelidAnchor >= -0.01f)

            val isTopCanisLupus = raw.species.equals("Canis lupus", ignoreCase = true)
            val isTopFelisCatus = raw.species.equals("Felis catus", ignoreCase = true)

            val dogGatePass = (isTopCanisLupus || raw.canisLupusMass >= 0.25f) &&
                raw.wildFelidMass < 0.10f &&
                raw.wildCanidMass < 0.20f &&
                dogAnchorOk

            val catGatePass = (isTopFelisCatus || raw.felisCatusMass >= 0.25f) &&
                raw.wildFelidMass < 0.10f &&
                catAnchorOk

            val chooseDog = dogGatePass && (!catGatePass || raw.canisLupusMass >= raw.felisCatusMass)
            val chooseCat = catGatePass && !chooseDog

            if (chooseDog && dogBreed != null) {
                val breedRes = dogBreed.classify(bitmap)
                if (!breedRes.isFailed) {
                    if (breedRes.isWildOverride) {
                        finalResult = breedRes
                        isDomesticOverride = false
                    } else if (breedRes.isGenericFallback) {
                        val gateConf = maxOf(raw.confidence, raw.canisLupusMass).coerceIn(0f, 0.90f)
                        finalResult = breedRes.copy(confidence = gateConf)
                        isDomesticOverride = true
                    } else {
                        finalResult = breedRes
                        isDomesticOverride = true
                    }
                }
            } else if (chooseCat && catBreed != null) {
                val breedRes = catBreed.classify(bitmap)
                if (!breedRes.isFailed) {
                    if (breedRes.isGenericFallback) {
                        val gateConf = maxOf(raw.confidence, raw.felisCatusMass).coerceIn(0f, 0.90f)
                        finalResult = breedRes.copy(confidence = gateConf)
                        isDomesticOverride = true
                    } else {
                        finalResult = breedRes
                        isDomesticOverride = true
                    }
                }
            } else if (isTopCanisLupus && hasAnchors && (domDogAnchor - wildWolfAnchor >= 0.015f)) {
                isDomesticOverride = true
                finalResult = raw.copy(
                    species = "Domestic Dog",
                    scientificNameOverride = "Canis lupus familiaris",
                )
            }
        }

        val rec = if (finalResult.scientificNameOverride != null && speciesDb != null) {
            speciesDb.getByScientificName(finalResult.scientificNameOverride)
        } else if (finalResult.speciesIndex >= 0 && speciesDb != null) {
            speciesDb.getById(finalResult.speciesIndex)
        } else if (speciesDb != null) {
            speciesDb.getByScientificName(finalResult.species) ?: speciesDb.getByCommonName(finalResult.species)
        } else null

        val resolvedCommon = when {
            finalResult.source == "dog_breed" || finalResult.source == "cat_breed" -> finalResult.species
            finalResult.scientificNameOverride != null -> finalResult.species
            rec != null && rec.commonName.isNotEmpty() -> rec.commonName
            else -> finalResult.species
        }
        val resolvedScientific = when {
            finalResult.scientificNameOverride != null -> finalResult.scientificNameOverride
            finalResult.source == "dog_breed" -> "Canis lupus familiaris"
            finalResult.source == "cat_breed" -> "Felis catus"
            rec != null && rec.scientificName.isNotEmpty() -> rec.scientificName
            else -> finalResult.species
        }

        return RoutedClassification(
            result = finalResult,
            isDomesticOverride = isDomesticOverride,
            resolvedCommon = resolvedCommon,
            resolvedScientific = resolvedScientific,
            record = rec,
        )
    }

    fun classifyFrame(bitmap: Bitmap) {
        if (!_isScanning.value) return
        if (_isNarrating.value) return

        if (!isClassifying.compareAndSet(false, true)) return

        scope.launch {
            try {
                val routed = classifyWithRouting(bitmap)
                val result = routed.result
                val rec = routed.record
                val resolvedCommon = routed.resolvedCommon
                val resolvedScientific = routed.resolvedScientific

                // Speculative pre-fetch of narration sentences
                if (resolvedCommon != speculativeSpecies) {
                    speculativeSpecies = resolvedCommon
                    speculativeIndex = result.speciesIndex
                    speculativeSentences = narrator.collectSentences(resolvedCommon, result.speciesIndex, resolvedScientific)
                }

                val confirmed = when {
                    result.confidence >= INSTANT_CONFIRM_THRESHOLD && !result.isGenericFallback -> {
                        voter.reset()
                        ConfirmedSpecies(
                            rank           = if (result.source.contains("breed") && !result.isWildOverride) "BREED" else "SPECIES",
                            species        = resolvedCommon,
                            scientificName = resolvedScientific,
                            confidence     = result.confidence,
                            source         = result.source,
                            speciesIndex   = result.speciesIndex
                        )
                    }
                    else -> {
                        val v = voter.submit(
                            species         = result.species,
                            confidence      = result.confidence,
                            source          = result.source,
                            speciesIndex    = result.speciesIndex,
                            genus           = result.topGenus,
                            genusConfidence = result.genusConfidence
                        )
                        v?.copy(
                            species        = resolvedCommon,
                            scientificName = resolvedScientific,
                            rank           = if (result.source.contains("breed") && !result.isWildOverride) "BREED" else v.rank
                        )
                    }
                }

                val streak = voter.currentStreak
                val confPct = (result.confidence * 100).toInt()

                _statusLine.value = if (result.confidence >= INSTANT_CONFIRM_THRESHOLD) {
                    "⚡ ▸ $resolvedCommon ($confPct%)"
                } else {
                    "Scanning… ▸ $resolvedCommon ($confPct%) [$streak/2]"
                }

                _scanState.value = ScanState.Scanning(
                    candidate   = resolvedCommon,
                    confidence  = result.confidence,
                    votesFilled = streak,
                    totalVotes  = 2
                )

                if (confirmed != null) {
                    _isScanning.value = false
                    photoStore?.let { ps ->
                        try {
                            val (pid, pfile) = ps.savePending(bitmap)
                            _currentScanCatch.value = ScanCatchData(
                                pendingId = pid,
                                pendingFile = pfile,
                                record = rec,
                                resolvedCommon = resolvedCommon,
                                resolvedScientific = resolvedScientific,
                                rank = if (result.source.contains("breed") && !result.isWildOverride) "species" else confirmed.rank.lowercase(),
                                confidence = result.confidence,
                                isDomesticOverride = routed.isDomesticOverride
                            )
                        } catch (e: Exception) {
                            Log.w(TAG, "Failed to save pending frame from scan: ${e.message}")
                        }
                    }
                    onConfirmed(confirmed)
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Frame classification error: ${t.message}", t)
            } finally {
                isClassifying.set(false)
            }
        }
    }

    private fun onConfirmed(confirmed: ConfirmedSpecies) {
        _isNarrating.value = true
        _speciesName.value = confirmed.species
        _scientificName.value = confirmed.scientificName
        _narration.value   = ""
        _statusLine.value  = "✅ ${confirmed.species}"
        lastConfidence     = confirmed.confidence

        _scanState.value = ScanState.Confirmed(
            rank           = confirmed.rank,
            species        = confirmed.species,
            scientificName = confirmed.scientificName,
            confidence     = confirmed.confidence,
            source         = confirmed.source
        )

        scope.launch {
            try {
                val sentences = if (confirmed.species == speculativeSpecies && speculativeSentences.isNotEmpty()) {
                    speculativeSentences
                } else {
                    narrator.collectSentences(confirmed.species, confirmed.speciesIndex, confirmed.scientificName)
                }


                _narration.value  = sentences.joinToString(" ")
                _statusLine.value = "🔊 Speaking…"

                withContext(Dispatchers.IO) {
                    speaker.speakAll(sentences)
                }
                _statusLine.value = "✅ ${confirmed.species}"
            } catch (e: Exception) {
                _statusLine.value = "❌ Error: ${e.message}"
            } finally {
                delay(3000)
                _isNarrating.value   = false
                _narration.value     = ""
                speculativeSpecies   = ""
                speculativeIndex     = -1
                speculativeSentences = emptyList()
            }
        }
    }

    fun reset() {
        speaker.stop()
        voter.reset()
        _currentScanCatch.value?.let { catchData ->
            photoStore?.deletePending(catchData.pendingId)
            _currentScanCatch.value = null
        }
        _scanState.value     = ScanState.Idle
        _statusLine.value    = "Ready to scan"
        _speciesName.value   = ""
        _scientificName.value = ""
        _narration.value     = ""
        _isNarrating.value   = false
        _isScanning.value    = false
        speculativeSpecies   = ""
        speculativeIndex     = -1
        speculativeSentences = emptyList()
    }

    /**
     * Flow B: CATCH IT after scan.
     * Reuses confirmed classification, executes deterministic roll on pending photo.
     */
    suspend fun rollFromScan(): CatchFlowResult? {
        val catchData = _currentScanCatch.value ?: return null
        val resolver = resolver ?: return null
        val photoBytes = try {
            catchData.pendingFile.readBytes()
        } catch (e: Exception) {
            return null
        }

        val odds = resolver.resolve(
            record = catchData.record,
            idRank = catchData.rank,
            isDomesticOverride = catchData.isDomesticOverride
        ) ?: return null

        val roll = CatchRoller.roll(photoBytes, odds, catchData.resolvedScientific)
        val outcomeStr = if (roll.success) "SUCCESS" else "FAILED"
        Log.i(TAG, "FROM_SCAN reused_id=${catchData.pendingId} roll=${roll.rollValue} outcome=$outcomeStr species=\"${catchData.resolvedScientific}\"")

        return if (roll.success) {
            val entity = catchRepository?.recordSuccessfulCatch(
                id = catchData.pendingId,
                source = "SCAN",
                idRank = catchData.rank,
                idScientific = catchData.resolvedScientific,
                idCommon = catchData.record?.commonName ?: catchData.resolvedCommon,
                idBreed = null,
                idSpeciesIndex = catchData.record?.id,
                idConfidence = catchData.confidence,
                kindLabel = catchData.resolvedCommon,
                kindSpeciesIndex = catchData.record?.id,
                tier = odds.tier.name,
                catchRate = odds.probability,
                roll = roll.rollValue
            ) ?: CatchEntity(
                id = catchData.pendingId,
                photoPath = "catches/${catchData.pendingId}.jpg",
                caughtAt = System.currentTimeMillis(),
                source = "SCAN",
                idRank = catchData.rank,
                idScientific = catchData.resolvedScientific,
                idCommon = catchData.resolvedCommon,
                idBreed = null,
                idSpeciesIndex = catchData.record?.id,
                idConfidence = catchData.confidence,
                kindLabel = catchData.resolvedCommon,
                kindSpeciesIndex = catchData.record?.id,
                nickname = null,
                tier = odds.tier.name,
                catchRate = odds.probability,
                roll = roll.rollValue
            )

            CatchFlowResult.Success(
                entity = entity,
                photoFile = catchData.pendingFile,
                speciesRecord = catchData.record,
                tier = odds.tier,
                rollValue = roll.rollValue,
                threshold = odds.probability
            )
        } else {
            photoStore?.deletePending(catchData.pendingId)
            _currentScanCatch.value = null
            CatchFlowResult.BrokeFree(
                speciesRecord = catchData.record,
                resolvedCommon = catchData.resolvedCommon,
                tier = odds.tier,
                rollValue = roll.rollValue,
                threshold = odds.probability
            )
        }
    }

    /**
     * Flow A: One-shot CATCH.
     * Takes still frame, classifies once, rolls immediately.
     */
    suspend fun classifyOneShot(bitmap: Bitmap, photoMs: Long): CatchFlowResult {
        val tClassify0 = System.currentTimeMillis()
        val photoStore = photoStore ?: return CatchFlowResult.NoLock
        val resolver = resolver ?: return CatchFlowResult.NoLock

        val (pendingId, pendingFile) = photoStore.savePending(bitmap)
        val photoBytes = pendingFile.readBytes()

        val routed = classifyWithRouting(bitmap)
        val result = routed.result
        val isDomestic = routed.isDomesticOverride
        val rec = routed.record
        val resolvedCommon = routed.resolvedCommon
        val resolvedScientific = routed.resolvedScientific

        val classifyMs = System.currentTimeMillis() - tClassify0

        if (result.confidence < 0.12f || result.species.isBlank()) {
            photoStore.deletePending(pendingId)
            Log.i(TAG, "ONE_SHOT photo_ms=$photoMs classify_ms=$classifyMs roll=0.0 outcome=NO_LOCK species=\"${result.species}\"")
            return CatchFlowResult.NoLock
        }

        val rank = "species"
        val odds = resolver.resolve(record = rec, idRank = rank, isDomesticOverride = isDomestic)

        if (odds == null) {
            photoStore.deletePending(pendingId)
            Log.i(TAG, "ONE_SHOT photo_ms=$photoMs classify_ms=$classifyMs roll=0.0 outcome=NO_LOCK species=\"$resolvedScientific\"")
            return CatchFlowResult.NoLock
        }

        val roll = CatchRoller.roll(photoBytes, odds, resolvedScientific)
        val outcomeStr = if (roll.success) "SUCCESS" else "FAILED"
        Log.i(TAG, "ONE_SHOT photo_ms=$photoMs classify_ms=$classifyMs roll=${roll.rollValue} outcome=$outcomeStr species=\"$resolvedScientific\"")

        return if (roll.success) {
            val entity = catchRepository?.recordSuccessfulCatch(
                id = pendingId,
                source = "CATCH",
                idRank = rank,
                idScientific = resolvedScientific,
                idCommon = rec?.commonName ?: resolvedCommon,
                idBreed = if (result.source.contains("breed")) result.species else null,
                idSpeciesIndex = rec?.id,
                idConfidence = result.confidence,
                kindLabel = resolvedCommon,
                kindSpeciesIndex = rec?.id,
                tier = odds.tier.name,
                catchRate = odds.probability,
                roll = roll.rollValue
            ) ?: CatchEntity(
                id = pendingId,
                photoPath = "catches/$pendingId.jpg",
                caughtAt = System.currentTimeMillis(),
                source = "CATCH",
                idRank = rank,
                idScientific = resolvedScientific,
                idCommon = resolvedCommon,
                idBreed = null,
                idSpeciesIndex = rec?.id,
                idConfidence = result.confidence,
                kindLabel = resolvedCommon,
                kindSpeciesIndex = rec?.id,
                nickname = null,
                tier = odds.tier.name,
                catchRate = odds.probability,
                roll = roll.rollValue
            )

            CatchFlowResult.Success(
                entity = entity,
                photoFile = pendingFile,
                speciesRecord = rec,
                tier = odds.tier,
                rollValue = roll.rollValue,
                threshold = odds.probability
            )
        } else {
            photoStore.deletePending(pendingId)
            CatchFlowResult.BrokeFree(
                speciesRecord = rec,
                resolvedCommon = resolvedCommon,
                tier = odds.tier,
                rollValue = roll.rollValue,
                threshold = odds.probability
            )
        }
    }

    data class DebugEvalResult(
        val resolvedCommon: String,
        val resolvedScientific: String,
        val confidence: Float,
        val source: String,
        val isDomesticOverride: Boolean,
        val bioclipTop5: List<Pair<String, Float>>,
        val anchors: Map<String, Float>,
        val latencyMs: Long,
    )

    suspend fun evaluateForDebug(bitmap: Bitmap): DebugEvalResult {
        val t0 = System.currentTimeMillis()
        val raw = bioclip.classify(bitmap, topK = 20)
        val routed = classifyWithRouting(bitmap, precomputedRaw = raw)
        val dt = System.currentTimeMillis() - t0
        return DebugEvalResult(
            resolvedCommon = routed.resolvedCommon,
            resolvedScientific = routed.resolvedScientific,
            confidence = routed.result.confidence,
            source = routed.result.source,
            isDomesticOverride = routed.isDomesticOverride,
            bioclipTop5 = raw.topK.take(5),
            anchors = raw.anchorScores,
            latencyMs = dt,
        )
    }

    fun setScanning(active: Boolean) {
        if (active) voter.reset()
        _scanState.value  = if (active) ScanState.Scanning("", 0f, 0) else ScanState.Idle
        _statusLine.value = if (active) "Scanning…" else "Ready to scan"
        _isScanning.value = active
    }

    fun close() {
        scope.cancel()
        bioclip.close()
        dogBreed?.close()
        catBreed?.close()
        speaker.close()
        narrator.close()
    }
}
