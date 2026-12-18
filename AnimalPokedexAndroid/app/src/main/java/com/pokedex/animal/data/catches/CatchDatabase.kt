package com.pokedex.animal.data.catches

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase

@Database(entities = [CatchEntity::class], version = 1, exportSchema = false)
abstract class CatchDatabase : RoomDatabase() {
    abstract fun catchDao(): CatchDao

    companion object {
        @Volatile
        private var INSTANCE: CatchDatabase? = null

        fun getInstance(context: Context): CatchDatabase {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    CatchDatabase::class.java,
                    "catches.db"
                ).build().also { INSTANCE = it }
            }
        }

        fun getDatabase(context: Context): CatchDatabase = getInstance(context)
    }
}
