package com.example.di

import android.content.Context
import com.example.data.local.KopnusposDatabase
import com.example.data.preferences.UserPreferencesRepository
import com.example.data.repository.PhotoHistoryRepository
import com.example.engine.LocationTracker
import com.example.engine.OfflineAddressSyncManager
import com.example.engine.PhotoStorageManager

class AppContainer(context: Context) {
    private val appContext = context.applicationContext
    private val database = KopnusposDatabase.getInstance(appContext)

    val preferencesRepository = UserPreferencesRepository(appContext)
    val photoHistoryRepository = PhotoHistoryRepository(appContext, database.photoRecordDao())
    val locationTracker = LocationTracker(appContext)
    val photoStorageManager = PhotoStorageManager(appContext)
    val offlineAddressSyncManager = OfflineAddressSyncManager(appContext, database.photoRecordDao())
}
