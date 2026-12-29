package com.example

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import com.example.ui.KopnusposAppRoot
import com.example.ui.MainViewModel
import com.example.ui.theme.KopnusposCamTheme

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels {
        val container = (application as KopnusposApp).container
        MainViewModel.Factory(
            preferencesRepository = container.preferencesRepository,
            photoHistoryRepository = container.photoHistoryRepository,
            locationTracker = container.locationTracker,
            photoStorageManager = container.photoStorageManager,
            offlineAddressSyncManager = container.offlineAddressSyncManager,
        )
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
        )
        setContent {
            KopnusposCamTheme(darkTheme = true) {
                KopnusposAppRoot(viewModel = viewModel)
            }
        }
    }
}
