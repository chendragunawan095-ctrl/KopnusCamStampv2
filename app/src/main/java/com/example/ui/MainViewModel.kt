package com.example.ui

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.data.local.PhotoRecordEntity
import com.example.data.model.BeautyPreset
import com.example.data.model.BeautySettings
import com.example.data.model.DeviceCameraCapabilities
import com.example.data.model.EmployeeProfile
import com.example.data.model.GeofenceConfig
import com.example.data.model.GeofenceEvaluation
import com.example.data.model.GpsData
import com.example.data.model.IndonesianTimeFormatter
import com.example.data.model.PhotoQualitySettings
import com.example.data.model.PhotoResolutionOption
import com.example.data.model.StampPosition
import com.example.data.model.StampPreferences
import com.example.data.model.StampStyle
import com.example.data.model.TimerOption
import com.example.data.model.VisitInfo
import com.example.data.preferences.UserPreferencesRepository
import com.example.data.repository.PhotoHistoryRepository
import com.example.engine.AntiFakeGpsDetector
import com.example.engine.LocationTracker
import com.example.engine.OfflineAddressSyncManager
import com.example.engine.PhotoStorageManager
import com.example.engine.ReportExporter
import com.example.engine.StampPayload
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.Calendar

enum class AppTab {
    CAMERA,
    GALLERY,
    PROFILE,
}

enum class FlashOption(val label: String) {
    OFF("Mati"),
    ON("Nyala"),
    AUTO("Otomatis");

    fun next(): FlashOption = when (this) {
        OFF -> AUTO
        AUTO -> ON
        ON -> OFF
    }
}

data class MainUiState(
    val selectedTab: AppTab = AppTab.CAMERA,
    val profile: EmployeeProfile = EmployeeProfile(),
    val beauty: BeautySettings = BeautySettings(),
    val stamp: StampPreferences = StampPreferences(),
    val geofenceConfig: GeofenceConfig = GeofenceConfig(),
    val photoQuality: PhotoQualitySettings = PhotoQualitySettings(),
    val deviceCameraCaps: DeviceCameraCapabilities = DeviceCameraCapabilities(),
    val activeActivityNote: String = "Kunjungan Nasabah",
    val visitInfo: VisitInfo = VisitInfo(),
    val timerOption: TimerOption = TimerOption.OFF,
    val gps: GpsData = GpsData(),
    val currentTimeMillis: Long = System.currentTimeMillis(),
    val isCapturing: Boolean = false,
    val isExporting: Boolean = false,
    val isSyncingAddresses: Boolean = false,
    val isOnline: Boolean = true,
    val hasSeenWelcomePrompt: Boolean = true,
    val isLoaded: Boolean = false,
    val photos: List<PhotoRecordEntity> = emptyList(),
    val galleryQuery: String = "",
    val galleryFilter: String = "Semua",
    val selectedPhoto: PhotoRecordEntity? = null,
    val isFrontCamera: Boolean = true,
    val flashMode: FlashOption = FlashOption.OFF,
    val showBeautySheet: Boolean = false,
    val showStampSheet: Boolean = false,
    val showActivitySheet: Boolean = false,
    val showVisitSheet: Boolean = false,
    val showExportSheet: Boolean = false,
    val showWelcomeDialog: Boolean = false,
    val showFakeGpsDialog: Boolean = false,
    val showSecuritySheet: Boolean = false,
) {
    val latestPhoto: PhotoRecordEntity?
        get() = photos.firstOrNull()

    val geofenceEvaluation: GeofenceEvaluation
        get() = GeofenceEvaluation.evaluate(geofenceConfig, gps)

    val pendingAddressCount: Int
        get() = photos.count { it.addressPending }

    val todayPhotos: List<PhotoRecordEntity>
        get() {
            val start = Calendar.getInstance().apply {
                set(Calendar.HOUR_OF_DAY, 0)
                set(Calendar.MINUTE, 0)
                set(Calendar.SECOND, 0)
                set(Calendar.MILLISECOND, 0)
            }.timeInMillis
            return photos.filter { it.timestampMillis >= start }
        }

    val filteredPhotos: List<PhotoRecordEntity>
        get() {
            val q = galleryQuery.trim().lowercase()
            return photos.filter { item ->
                val matchesFilter = galleryFilter == "Semua" ||
                    item.activityNote.equals(galleryFilter, ignoreCase = true)
                val matchesQuery = q.isEmpty() ||
                    item.employeeName.lowercase().contains(q) ||
                    item.activityNote.lowercase().contains(q) ||
                    item.customerName.lowercase().contains(q) ||
                    item.visitStatus.lowercase().contains(q) ||
                    item.fullAddress.lowercase().contains(q) ||
                    item.branchName.lowercase().contains(q)
                matchesFilter && matchesQuery
            }
        }
}

sealed interface UiEvent {
    data class ShowMessage(val message: String, val isError: Boolean = false) : UiEvent
    data object CaptureFlash : UiEvent
}

class MainViewModel(
    private val preferencesRepository: UserPreferencesRepository,
    private val photoHistoryRepository: PhotoHistoryRepository,
    private val locationTracker: LocationTracker,
    private val photoStorageManager: PhotoStorageManager,
    private val offlineAddressSyncManager: OfflineAddressSyncManager,
) : ViewModel() {

    private val _uiState = MutableStateFlow(MainUiState())
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private val _events = MutableSharedFlow<UiEvent>(extraBufferCapacity = 4)
    val events: SharedFlow<UiEvent> = _events.asSharedFlow()

    private var activityInitializedFromPrefs = false
    private var gallerySyncJob: Job? = null

    init {
        observeSources()
        startLiveClock()
        offlineAddressSyncManager.start()
        syncDeletedGalleryPhotos(notifyIfRemoved = false)
    }

    override fun onCleared() {
        super.onCleared()
        offlineAddressSyncManager.stop()
    }

    private fun observeSources() {
        viewModelScope.launch {
            combine(
                preferencesRepository.settingsFlow,
                locationTracker.gpsState,
                photoHistoryRepository.allPhotos,
                offlineAddressSyncManager.isOnline,
                offlineAddressSyncManager.isSyncing,
            ) { stored, gps, photos, online, syncing ->
                CombinedSnapshot(stored, gps, photos, online, syncing)
            }.collect { snap ->
                if (!activityInitializedFromPrefs) {
                    activityInitializedFromPrefs = true
                    _uiState.update { state ->
                        state.copy(
                            activeActivityNote = snap.stored.profile.defaultActivity.ifBlank { "Kunjungan Nasabah" },
                            showWelcomeDialog = !snap.stored.hasSeenWelcomePrompt && !snap.stored.profile.hasValidName,
                        )
                    }
                }
                var removedOpenDetail = false
                _uiState.update { state ->
                    val openPhoto = state.selectedPhoto
                    val stillExists = openPhoto == null || snap.photos.any { it.id == openPhoto.id }
                    if (!stillExists) removedOpenDetail = true
                    state.copy(
                        profile = snap.stored.profile,
                        beauty = snap.stored.beauty,
                        stamp = snap.stored.stamp,
                        geofenceConfig = snap.stored.geofence,
                        photoQuality = snap.stored.photoQuality,
                        hasSeenWelcomePrompt = snap.stored.hasSeenWelcomePrompt,
                        gps = snap.gps,
                        photos = snap.photos,
                        selectedPhoto = if (stillExists) openPhoto else null,
                        isOnline = snap.online,
                        isSyncingAddresses = snap.syncing,
                        isLoaded = true,
                    )
                }
                if (removedOpenDetail) {
                    _events.tryEmit(UiEvent.ShowMessage("Foto sudah dihapus dari galeri"))
                }
            }
        }
    }

    private data class CombinedSnapshot(
        val stored: com.example.data.preferences.StoredAppSettings,
        val gps: GpsData,
        val photos: List<PhotoRecordEntity>,
        val online: Boolean,
        val syncing: Boolean,
    )

    private fun startLiveClock() {
        viewModelScope.launch {
            while (isActive) {
                _uiState.update { it.copy(currentTimeMillis = System.currentTimeMillis()) }
                delay(1_000L)
            }
        }
    }

    fun selectTab(tab: AppTab) {
        _uiState.update { it.copy(selectedTab = tab, selectedPhoto = null) }
        if (tab == AppTab.GALLERY) {
            syncDeletedGalleryPhotos(notifyIfRemoved = true)
        }
    }

    /** Removes any database record whose image file was deleted from the device Gallery. */
    fun syncDeletedGalleryPhotos(notifyIfRemoved: Boolean = true) {
        viewModelScope.launch {
            val removed = runCatching { photoHistoryRepository.pruneDeletedFromGallery() }.getOrDefault(0)
            if (removed > 0 && notifyIfRemoved) {
                _events.tryEmit(UiEvent.ShowMessage("$removed foto ikut dihapus karena dihapus dari galeri"))
            }
        }
    }

    /** Debounced sync triggered by live MediaStore ContentObserver updates. */
    fun scheduleGallerySync() {
        gallerySyncJob?.cancel()
        gallerySyncJob = viewModelScope.launch {
            delay(450L)
            val removed = runCatching { photoHistoryRepository.pruneDeletedFromGallery() }.getOrDefault(0)
            if (removed > 0) {
                _events.tryEmit(UiEvent.ShowMessage("$removed foto ikut dihapus karena dihapus dari galeri"))
            }
        }
    }

    fun startLocationTracking() = locationTracker.startTracking()
    fun stopLocationTracking() = locationTracker.stopTracking()

    fun refreshLocation() {
        locationTracker.refreshNow()
        _events.tryEmit(UiEvent.ShowMessage("Memperbarui koordinat GPS…"))
    }

    fun toggleCameraFacing() {
        _uiState.update { it.copy(isFrontCamera = !it.isFrontCamera) }
    }

    fun cycleFlashMode() {
        _uiState.update { it.copy(flashMode = it.flashMode.next()) }
    }

    fun cycleTimerOption() {
        val next = _uiState.value.timerOption.next()
        _uiState.update { it.copy(timerOption = next) }
        _events.tryEmit(UiEvent.ShowMessage("Timer kamera: ${next.label}"))
    }

    fun toggleGrid() {
        val updated = _uiState.value.stamp.copy(showGrid = !_uiState.value.stamp.showGrid)
        _uiState.update { it.copy(stamp = updated) }
        viewModelScope.launch { preferencesRepository.saveStampPreferences(updated) }
    }

    fun setBeautySheetVisible(visible: Boolean) = _uiState.update { it.copy(showBeautySheet = visible) }
    fun setStampSheetVisible(visible: Boolean) = _uiState.update { it.copy(showStampSheet = visible) }
    fun setActivitySheetVisible(visible: Boolean) = _uiState.update { it.copy(showActivitySheet = visible) }
    fun setVisitSheetVisible(visible: Boolean) = _uiState.update { it.copy(showVisitSheet = visible) }
    fun setExportSheetVisible(visible: Boolean) = _uiState.update { it.copy(showExportSheet = visible) }
    fun setFakeGpsDialogVisible(visible: Boolean) = _uiState.update { it.copy(showFakeGpsDialog = visible) }
    fun setSecuritySheetVisible(visible: Boolean) = _uiState.update { it.copy(showSecuritySheet = visible) }

    fun dismissWelcomeDialog() {
        _uiState.update { it.copy(showWelcomeDialog = false) }
        viewModelScope.launch { preferencesRepository.markWelcomeSeen() }
    }

    fun selectActivityNote(note: String) {
        val clean = note.trim().ifEmpty { "Kunjungan Nasabah" }
        _uiState.update { it.copy(activeActivityNote = clean, showActivitySheet = false) }
    }

    fun updateVisitInfo(visitInfo: VisitInfo) {
        _uiState.update { it.copy(visitInfo = visitInfo, showVisitSheet = false) }
        if (visitInfo.hasContent) {
            _events.tryEmit(UiEvent.ShowMessage("Data kunjungan disematkan ke stamp"))
        }
    }

    fun selectBeautyPreset(preset: BeautyPreset) {
        val updated = BeautySettings(
            preset = preset,
            smoothLevel = preset.smooth,
            brightenLevel = preset.brighten,
            warmthLevel = preset.warmth,
            deShineLevel = preset.deShine,
            clarityLevel = preset.clarity,
            temperature = preset.temperature,
        )
        _uiState.update { it.copy(beauty = updated) }
        viewModelScope.launch { preferencesRepository.saveBeautySettings(updated) }
    }

    fun resetBeautyToPreset() {
        selectBeautyPreset(_uiState.value.beauty.preset)
    }

    fun updateBeautySliders(
        smooth: Float? = null,
        brighten: Float? = null,
        warmth: Float? = null,
        deShine: Float? = null,
        clarity: Float? = null,
        temperature: Float? = null,
    ) {
        val current = _uiState.value.beauty
        val updated = current.copy(
            smoothLevel = (smooth ?: current.smoothLevel).coerceIn(0f, 1f),
            brightenLevel = (brighten ?: current.brightenLevel).coerceIn(0f, 1f),
            warmthLevel = (warmth ?: current.warmthLevel).coerceIn(0f, 1f),
            deShineLevel = (deShine ?: current.deShineLevel).coerceIn(0f, 1f),
            clarityLevel = (clarity ?: current.clarityLevel).coerceIn(0f, 1f),
            temperature = (temperature ?: current.temperature).coerceIn(-1f, 1f),
        )
        _uiState.update { it.copy(beauty = updated) }
        viewModelScope.launch { preferencesRepository.saveBeautySettings(updated) }
    }

    fun updateStampStyle(style: StampStyle) {
        val updated = _uiState.value.stamp.copy(style = style)
        _uiState.update { it.copy(stamp = updated) }
        viewModelScope.launch { preferencesRepository.saveStampPreferences(updated) }
    }

    fun updateStampPosition(position: StampPosition) {
        val updated = _uiState.value.stamp.copy(position = position)
        _uiState.update { it.copy(stamp = updated) }
        viewModelScope.launch { preferencesRepository.saveStampPreferences(updated) }
    }

    fun updateStampPreferences(transform: (StampPreferences) -> StampPreferences) {
        val updated = transform(_uiState.value.stamp)
        _uiState.update { it.copy(stamp = updated) }
        viewModelScope.launch { preferencesRepository.saveStampPreferences(updated) }
    }

    fun saveGeofenceConfig(config: GeofenceConfig) {
        _uiState.update { it.copy(geofenceConfig = config) }
        viewModelScope.launch {
            preferencesRepository.saveGeofenceConfig(config)
            _events.tryEmit(UiEvent.ShowMessage("Pengaturan geofence cabang disimpan"))
        }
    }

    fun setDeviceCameraCapabilities(caps: DeviceCameraCapabilities) {
        _uiState.update { it.copy(deviceCameraCaps = caps) }
    }

    fun updatePhotoResolution(option: PhotoResolutionOption) {
        val updated = _uiState.value.photoQuality.copy(resolution = option)
        _uiState.update { it.copy(photoQuality = updated) }
        viewModelScope.launch {
            preferencesRepository.savePhotoQuality(updated)
            _events.tryEmit(UiEvent.ShowMessage("Resolusi foto: ${option.label}"))
        }
    }

    fun updateJpegQuality(quality: Int) {
        val updated = _uiState.value.photoQuality.copy(jpegQuality = quality.coerceIn(70, 100))
        _uiState.update { it.copy(photoQuality = updated) }
        viewModelScope.launch { preferencesRepository.savePhotoQuality(updated) }
    }

    fun saveEmployeeProfile(profile: EmployeeProfile, showToast: Boolean = true) {
        val normalized = profile.copy(
            name = profile.name.trim(),
            nip = profile.nip.trim(),
            role = profile.role.trim().ifEmpty { "Petugas Lapangan" },
            branch = profile.branch.trim(),
            defaultActivity = profile.defaultActivity.trim().ifEmpty { "Kunjungan Nasabah" },
        )
        _uiState.update {
            it.copy(
                profile = normalized,
                activeActivityNote = normalized.defaultActivity,
                showWelcomeDialog = false,
            )
        }
        viewModelScope.launch {
            preferencesRepository.saveProfile(normalized)
            if (showToast) _events.tryEmit(UiEvent.ShowMessage("Identitas pegawai tersimpan"))
        }
    }

    fun triggerPendingAddressSync() {
        viewModelScope.launch {
            val resolved = offlineAddressSyncManager.syncPendingAddresses()
            if (resolved > 0) {
                _events.tryEmit(UiEvent.ShowMessage("$resolved alamat berhasil dilengkapi"))
            } else if (!_uiState.value.isOnline) {
                _events.tryEmit(UiEvent.ShowMessage("Belum ada koneksi internet untuk memuat alamat", isError = true))
            } else {
                _events.tryEmit(UiEvent.ShowMessage("Semua alamat sudah lengkap"))
            }
        }
    }

    fun exportAndShareReport(
        context: Context,
        todayOnly: Boolean,
        asPdf: Boolean,
    ) {
        val state = _uiState.value
        val targets = if (todayOnly) state.todayPhotos else state.photos
        if (targets.isEmpty()) {
            _events.tryEmit(UiEvent.ShowMessage("Belum ada foto untuk diekspor", isError = true))
            return
        }
        val scopeLabel = if (todayOnly) {
            "Hari Ini (${IndonesianTimeFormatter.formatShortDate(System.currentTimeMillis())})"
        } else {
            "Semua Riwayat"
        }
        _uiState.update { it.copy(isExporting = true, showExportSheet = false) }

        viewModelScope.launch {
            try {
                if (asPdf) {
                    val file = ReportExporter.exportPdf(context, targets, state.profile, scopeLabel)
                    ReportExporter.shareReportFile(
                        context = context,
                        file = file,
                        mimeType = "application/pdf",
                        subject = "Laporan Kopnuspos - $scopeLabel",
                    )
                } else {
                    val suffix = if (todayOnly) "HariIni" else "Semua"
                    val file = ReportExporter.exportCsv(context, targets, suffix)
                    ReportExporter.shareReportFile(
                        context = context,
                        file = file,
                        mimeType = "text/csv",
                        subject = "Rekap CSV Kopnuspos - $scopeLabel",
                    )
                }
            } catch (e: Exception) {
                _events.tryEmit(
                    UiEvent.ShowMessage(e.localizedMessage ?: "Gagal membuat laporan", isError = true),
                )
            } finally {
                _uiState.update { it.copy(isExporting = false) }
            }
        }
    }

    fun processCapturedPhoto(
        jpegBytes: ByteArray,
        rotationDegrees: Int,
        mirrorHorizontally: Boolean,
    ) {
        if (_uiState.value.isCapturing) return
        val snapshot = _uiState.value

        if (snapshot.stamp.strictAntiFakeGps && snapshot.gps.security.isBlocked) {
            _uiState.update { it.copy(showFakeGpsDialog = true) }
            _events.tryEmit(
                UiEvent.ShowMessage("Pengambilan foto diblokir: indikasi Fake GPS terdeteksi", isError = true),
            )
            return
        }

        val captureTime = if (snapshot.gps.gpsUtcTimeMillis != null &&
            kotlin.math.abs(System.currentTimeMillis() - snapshot.gps.gpsUtcTimeMillis) > 180_000L
        ) {
            snapshot.gps.gpsUtcTimeMillis
        } else {
            System.currentTimeMillis()
        }

        val geoEval = snapshot.geofenceEvaluation
        val verifyCode = AntiFakeGpsDetector.generateVerificationCode(
            employeeName = snapshot.profile.displayName,
            employeeNip = snapshot.profile.nip,
            timestampMillis = captureTime,
            latitude = snapshot.gps.latitude,
            longitude = snapshot.gps.longitude,
            activityNote = snapshot.activeActivityNote,
            trustScore = snapshot.gps.security.trustScore,
        )

        _uiState.update { it.copy(isCapturing = true) }
        _events.tryEmit(UiEvent.CaptureFlash)

        viewModelScope.launch {
            try {
                val payload = StampPayload(
                    timestampMillis = captureTime,
                    gps = snapshot.gps,
                    profile = snapshot.profile,
                    activityNote = snapshot.activeActivityNote,
                    visitInfo = snapshot.visitInfo,
                    geofence = geoEval,
                    verificationCode = verifyCode,
                    securityLevelLabel = snapshot.gps.security.level.label,
                    preferences = snapshot.stamp,
                )

                val saved = photoStorageManager.processAndSaveCapture(
                    jpegBytes = jpegBytes,
                    rotationDegrees = rotationDegrees,
                    mirrorHorizontally = mirrorHorizontally,
                    beautySettings = snapshot.beauty,
                    stampPayload = payload,
                    qualitySettings = snapshot.photoQuality,
                )

                val addressPending = snapshot.gps.hasCoordinates && snapshot.gps.fullAddress.isBlank()

                photoHistoryRepository.saveRecord(
                    PhotoRecordEntity(
                        mediaUri = saved.uriString,
                        fileName = saved.fileName,
                        employeeName = snapshot.profile.displayName,
                        employeeNip = snapshot.profile.nip,
                        employeeRole = snapshot.profile.role,
                        branchName = snapshot.profile.branch,
                        activityNote = snapshot.activeActivityNote,
                        latitude = snapshot.gps.latitude,
                        longitude = snapshot.gps.longitude,
                        altitude = snapshot.gps.altitude,
                        accuracyMeters = snapshot.gps.accuracyMeters,
                        compassLabel = snapshot.gps.compassLabel,
                        fullAddress = snapshot.gps.fullAddress,
                        timestampMillis = captureTime,
                        beautyPreset = snapshot.beauty.preset.label,
                        beautyPercent = snapshot.beauty.overallPercent,
                        stampStyle = snapshot.stamp.style.label,
                        verificationCode = verifyCode,
                        securityLevel = snapshot.gps.security.level.label,
                        trustScore = snapshot.gps.security.trustScore,
                        customerName = snapshot.visitInfo.customerName.trim(),
                        visitStatus = if (snapshot.visitInfo.status != com.example.data.model.VisitStatus.NONE) {
                            snapshot.visitInfo.status.label
                        } else "",
                        visitNote = snapshot.visitInfo.note.trim(),
                        geofenceStatus = geoEval.statusText,
                        geofenceInside = if (geoEval.isActive) geoEval.insideRadius else null,
                        geofenceDistanceMeters = geoEval.distanceMeters,
                        addressPending = addressPending,
                    ),
                )

                val suffix = if (addressPending) " (alamat menyusul online)" else ""
                _events.tryEmit(
                    UiEvent.ShowMessage("Tersimpan ${saved.width}×${saved.height} (Q${saved.jpegQuality}%) • $verifyCode$suffix"),
                )
            } catch (e: Exception) {
                _events.tryEmit(
                    UiEvent.ShowMessage(e.localizedMessage ?: "Gagal memproses foto", isError = true),
                )
            } finally {
                _uiState.update { it.copy(isCapturing = false) }
            }
        }
    }

    fun updateGalleryQuery(query: String) = _uiState.update { it.copy(galleryQuery = query) }
    fun updateGalleryFilter(filter: String) = _uiState.update { it.copy(galleryFilter = filter) }
    fun openPhotoDetail(record: PhotoRecordEntity) = _uiState.update { it.copy(selectedPhoto = record) }
    fun closePhotoDetail() = _uiState.update { it.copy(selectedPhoto = null) }

    fun deletePhoto(record: PhotoRecordEntity) {
        viewModelScope.launch {
            photoHistoryRepository.deletePhoto(record)
            _uiState.update { state ->
                state.copy(selectedPhoto = if (state.selectedPhoto?.id == record.id) null else state.selectedPhoto)
            }
            _events.tryEmit(UiEvent.ShowMessage("Foto berhasil dihapus"))
        }
    }

    fun notifyMessage(message: String, isError: Boolean = false) {
        _events.tryEmit(UiEvent.ShowMessage(message, isError = isError))
    }

    class Factory(
        private val preferencesRepository: UserPreferencesRepository,
        private val photoHistoryRepository: PhotoHistoryRepository,
        private val locationTracker: LocationTracker,
        private val photoStorageManager: PhotoStorageManager,
        private val offlineAddressSyncManager: OfflineAddressSyncManager,
    ) : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T {
            return MainViewModel(
                preferencesRepository,
                photoHistoryRepository,
                locationTracker,
                photoStorageManager,
                offlineAddressSyncManager,
            ) as T
        }
    }
}
