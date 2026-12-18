package com.pokedex.animal.ui.theme

import androidx.compose.ui.graphics.Color

// ══════════════════════════════════════════════════════════════════════
// POKÉDEX BRAND PALETTE — derived from pokedex_icon.png
//
// Exact pixel samples from the icon:
//   #C1373F  — Crimson (bottom half background + bow)
//   #F6F6F6  — Pearl White (cat body + top background)
//   #000000  — Pure Black (all outlines + eyes)
//
// All other shades are derived mathematically from these 3 anchors.
// ══════════════════════════════════════════════════════════════════════

// ── PEARL WHITES (from #F6F6F6 base, stepping down) ──────────────────
val Pearl      = Color(0xFFF6F6F6)   // exact icon off-white — cat body
val Pearl90    = Color(0xFFE8E8E8)   // slightly dimmer white — card surface
val Pearl70    = Color(0xFFB8B8B8)   // mid grey — secondary text
val Pearl50    = Color(0xFF888888)   // half-tone grey — muted labels
val Pearl30    = Color(0xFF555555)   // dark grey — dividers
val Pearl15    = Color(0xFF282828)   // near-black surface — panels
val Pearl08    = Color(0xFF141414)   // deep near-black — app background
val Pearl04    = Color(0xFF0A0A0A)   // absolute darkest background

// ── CRIMSON (from #C1373F, stepping out) ─────────────────────────────
val Crimson    = Color(0xFFC1373F)   // exact icon red — primary accent
val CrimsonBright = Color(0xFFD94550) // lighter red — hover / glow
val CrimsonDeep   = Color(0xFF8A2329) // darker red — pressed / container
val CrimsonFaint  = Color(0xFF3D1013) // very dark red — tinted background

// ── INK BLACK (from #000000) ──────────────────────────────────────────
val Ink        = Color(0xFF000000)   // pure outline black from icon
val InkSoft    = Color(0xFF1A1A1A)   // slightly lifted black for surfaces

// ── GLASS / SCRIM HELPERS ─────────────────────────────────────────────
val GlassTint   = Color(0x14F6F6F6)  // pearl-tinted glass panel (8% pearl on dark)
val GlassBorder = Color(0x33F6F6F6)  // 20% pearl for hairline borders
val ScrimDark   = Color(0xCC000000)  // heavy dark scrim for overlays

// ── LEGACY ALIASES (keep existing code compiling) ────────────────────
val Silver00      = Pearl04
val Silver05      = Pearl08
val Silver10      = Pearl15
val Silver15      = Pearl15
val Silver20      = Pearl15
val Silver30      = Pearl30
val Silver40      = Pearl50
val Silver50      = Pearl50
val Silver60      = Pearl70
val Silver70      = Pearl70
val Silver80      = Pearl90
val Silver90      = Pearl90
val SilverChrome  = Pearl

val Red20         = CrimsonFaint
val Red40         = CrimsonDeep
val RedCore       = Crimson
val RedBright     = CrimsonBright
val RedGlow       = CrimsonBright

val ConfirmGreen     = Color(0xFF3DD68C)
val PokedexBlue      = Crimson
val PokedexBlueDark  = CrimsonDeep
val PokedexBlueDeep  = Pearl08
val PokedexWhite     = Pearl
val PokedexGray      = Pearl50
val ScanGreen        = ConfirmGreen
val ConfirmGold      = CrimsonBright
val TextOnBlue       = Pearl
val TextOnWhite      = Pearl30
val ScanLineBlue     = Crimson.copy(alpha = 0.5f)

// ── CATCH TIER COLORS ────────────────────────────────────────────────
val TierCommon    = Color(0xFFB0BEC5)
val TierUncommon  = Color(0xFF66BB6A)
val TierRare      = Color(0xFF42A5F5)
val TierEpic      = Color(0xFFAB47BC)
val TierLegendary = Color(0xFFFFCA28)
