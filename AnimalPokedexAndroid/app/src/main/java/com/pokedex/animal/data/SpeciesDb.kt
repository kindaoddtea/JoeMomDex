package com.pokedex.animal.data

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.util.Log
import java.io.File

private const val TAG = "SpeciesDb"

data class SpeciesRecord(
    val id: Int,
    val scientificName: String,
    val commonName: String,
    val genus: String,
    val family: String,
    val orderName: String,
    val className: String,
    val phylum: String,
    val descriptor: String,
    val fact: String
)

/**
 * High-performance offline SQLite helper for 447,233 species.
 * Provides O(1) indexed lookups by row ID (matching the embedding index)
 * without keeping 447K objects on the JVM heap.
 */
class SpeciesDb(private val dbPath: String) {

    private var db: SQLiteDatabase? = null

    init {
        try {
            val file = File(dbPath)
            if (file.exists()) {
                db = SQLiteDatabase.openDatabase(dbPath, null, SQLiteDatabase.OPEN_READONLY)
                Log.i(TAG, "Opened species.db (${file.length() / 1_000_000} MB)")
            } else {
                Log.w(TAG, "species.db not found at $dbPath")
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to open species.db: ${e.message}")
        }
    }

    /**
     * Looks up a species record by its 0-indexed embedding position in O(1) time.
     */
    fun getById(id: Int): SpeciesRecord? {
        val database = db ?: return null
        val cursor = database.rawQuery(
            "SELECT id, scientific_name, common_name, genus, family, order_name, class_name, phylum, descriptor, fact FROM species WHERE id = ? LIMIT 1",
            arrayOf(id.toString())
        )
        cursor.use {
            if (it.moveToFirst()) {
                return SpeciesRecord(
                    id             = it.getInt(0),
                    scientificName = it.getString(1) ?: "",
                    commonName     = it.getString(2) ?: "",
                    genus          = it.getString(3) ?: "",
                    family         = it.getString(4) ?: "",
                    orderName      = it.getString(5) ?: "",
                    className      = it.getString(6) ?: "",
                    phylum         = it.getString(7) ?: "",
                    descriptor     = it.getString(8) ?: "",
                    fact           = it.getString(9) ?: ""
                )
            }
        }
        return null
    }

    /**
     * Looks up a species record by exact scientific binomial name.
     */
    fun getByScientificName(name: String): SpeciesRecord? {
        val database = db ?: return null
        val cursor = database.rawQuery(
            "SELECT id, scientific_name, common_name, genus, family, order_name, class_name, phylum, descriptor, fact FROM species WHERE scientific_name = ? LIMIT 1",
            arrayOf(name)
        )
        cursor.use {
            if (it.moveToFirst()) {
                return SpeciesRecord(
                    id             = it.getInt(0),
                    scientificName = it.getString(1) ?: "",
                    commonName     = it.getString(2) ?: "",
                    genus          = it.getString(3) ?: "",
                    family         = it.getString(4) ?: "",
                    orderName      = it.getString(5) ?: "",
                    className      = it.getString(6) ?: "",
                    phylum         = it.getString(7) ?: "",
                    descriptor     = it.getString(8) ?: "",
                    fact           = it.getString(9) ?: ""
                )
            }
        }
        return null
    }

    /**
     * Looks up a representative species record for a genus.
     */
    fun getByGenus(genus: String): SpeciesRecord? {
        val database = db ?: return null
        val cursor = database.rawQuery(
            "SELECT id, scientific_name, common_name, genus, family, order_name, class_name, phylum, descriptor, fact FROM species WHERE genus = ? AND fact != '' LIMIT 1",
            arrayOf(genus.lowercase().replaceFirstChar(Char::uppercaseChar))
        )
        cursor.use {
            if (it.moveToFirst()) {
                return SpeciesRecord(
                    id             = it.getInt(0),
                    scientificName = it.getString(1) ?: "",
                    commonName     = it.getString(2) ?: "",
                    genus          = it.getString(3) ?: "",
                    family         = it.getString(4) ?: "",
                    orderName      = it.getString(5) ?: "",
                    className      = it.getString(6) ?: "",
                    phylum         = it.getString(7) ?: "",
                    descriptor     = it.getString(8) ?: "",
                    fact           = it.getString(9) ?: ""
                )
            }
        }
        return null
    }

    /**
     * Looks up a species record by exact or case-insensitive common name.
     */
    fun getByCommonName(name: String): SpeciesRecord? {
        val database = db ?: return null
        val cursor = database.rawQuery(
            "SELECT id, scientific_name, common_name, genus, family, order_name, class_name, phylum, descriptor, fact FROM species WHERE common_name = ? COLLATE NOCASE LIMIT 1",
            arrayOf(name)
        )
        cursor.use {
            if (it.moveToFirst()) {
                return SpeciesRecord(
                    id             = it.getInt(0),
                    scientificName = it.getString(1) ?: "",
                    commonName     = it.getString(2) ?: "",
                    genus          = it.getString(3) ?: "",
                    family         = it.getString(4) ?: "",
                    orderName      = it.getString(5) ?: "",
                    className      = it.getString(6) ?: "",
                    phylum         = it.getString(7) ?: "",
                    descriptor     = it.getString(8) ?: "",
                    fact           = it.getString(9) ?: ""
                )
            }
        }
        return null
    }

    fun search(prefix: String, limit: Int = 10): List<SpeciesRecord> {
        val database = db ?: return emptyList()
        val trimmed = prefix.trim()
        if (trimmed.isEmpty()) return emptyList()
        val cursor = database.rawQuery(
            "SELECT id, scientific_name, common_name, genus, family, order_name, class_name, phylum, descriptor, fact FROM species WHERE common_name LIKE ? OR scientific_name LIKE ? LIMIT ?",
            arrayOf("$trimmed%", "$trimmed%", limit.toString())
        )
        val list = mutableListOf<SpeciesRecord>()
        cursor.use {
            while (it.moveToNext()) {
                list.add(
                    SpeciesRecord(
                        id             = it.getInt(0),
                        scientificName = it.getString(1) ?: "",
                        commonName     = it.getString(2) ?: "",
                        genus          = it.getString(3) ?: "",
                        family         = it.getString(4) ?: "",
                        orderName      = it.getString(5) ?: "",
                        className      = it.getString(6) ?: "",
                        phylum         = it.getString(7) ?: "",
                        descriptor     = it.getString(8) ?: "",
                        fact           = it.getString(9) ?: ""
                    )
                )
            }
        }
        return list
    }

    fun close() {
        try {
            db?.close()
            db = null
        } catch (_: Exception) {}
    }
}

