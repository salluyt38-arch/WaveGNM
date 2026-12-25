package com.wavegnm.app

import android.app.Application
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.net.Uri
import androidx.core.content.FileProvider
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.wavegnm.app.gl.GnmHeadMeshGenerator
import com.wavegnm.app.gnm.AudioWaveDriver
import com.wavegnm.app.gnm.AudioWaveFrame
import com.wavegnm.app.gnm.BackendClient
import com.wavegnm.app.gnm.GnmAiEngine
import com.wavegnm.app.gnm.GnmGlrEngine
import com.wavegnm.app.gnm.GnmModelManager
import com.wavegnm.app.gnm.ModelDownloadState
import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmHeadState
import com.wavegnm.app.model.GnmIdentityParams
import com.wavegnm.app.model.GnmPoseParams
import com.wavegnm.app.model.RenderMode
import com.wavegnm.app.model.WaveGnmMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.max

class WaveGnmViewModel(application: Application) : AndroidViewModel(application) {

    val visionConfig = VisionConfig(application)
    val modelManager = GnmModelManager(application)
    val backendClient = BackendClient(application)
    val meshGenerator = GnmHeadMeshGenerator()
    private val glrEngine = GnmGlrEngine()
    private val audioWaveDriver = AudioWaveDriver()

    val modelState: StateFlow<ModelDownloadState> = modelManager.state
    val audioWaveFrame: StateFlow<AudioWaveFrame> = audioWaveDriver.waveFrame

    private val _mode = MutableStateFlow(WaveGnmMode.LIVE_CAMERA)
    val mode: StateFlow<WaveGnmMode> = _mode.asStateFlow()

    private val _targetState = MutableStateFlow(GnmHeadState())
    private val _headState = MutableStateFlow(GnmHeadState())
    val headState: StateFlow<GnmHeadState> = _headState.asStateFlow()

    private val _landmarksNormalized = MutableStateFlow(FloatArray(0))
    val landmarksNormalized: StateFlow<FloatArray> = _landmarksNormalized.asStateFlow()

    private val _aiStatus = MutableStateFlow("Same-Face 3D Ready! (Tap Download GLR for 729-pt precision)")
    val aiStatus: StateFlow<String> = _aiStatus.asStateFlow()

    private val _isLiveActive = MutableStateFlow(true)
    val isLiveActive: StateFlow<Boolean> = _isLiveActive.asStateFlow()

    private val _isProcessing = MutableStateFlow(false)
    val isProcessing: StateFlow<Boolean> = _isProcessing.asStateFlow()

    private val _reconstructPreview = MutableStateFlow<Bitmap?>(null)
    val reconstructPreview: StateFlow<Bitmap?> = _reconstructPreview.asStateFlow()

    private val _isAudioRunning = MutableStateFlow(false)
    val isAudioRunning: StateFlow<Boolean> = _isAudioRunning.asStateFlow()

    var liveIntervalMs: Long = 1000L
    private var lastAiCallMs: Long = 0L
    @Volatile
    private var aiInFlight = false
    private var smoothJob: Job? = null

    init {
        viewModelScope.launch(Dispatchers.IO) {
            if (meshGenerator.loadFromAssets(getApplication())) {
                _headState.update { it.copy() }
            }
            modelManager.refreshState()
            modelManager.getModelFileOrNull()?.let { file ->
                if (glrEngine.loadModel(file, modelManager.getMetadataFileOrNull())) {
                    _aiStatus.value = "GNM GLR 729-pt Live Mirror Ready"
                }
            }
        }
        smoothJob = viewModelScope.launch(Dispatchers.Default) {
            while (isActive) {
                val cur = _headState.value
                val tgt = _targetState.value
                val a = 0.28f
                _headState.value = GnmHeadState(
                    identity = GnmIdentityParams(
                        faceWidth = lerp(cur.identity.faceWidth, tgt.identity.faceWidth, a),
                        jawWidth = lerp(cur.identity.jawWidth, tgt.identity.jawWidth, a),
                        noseProminence = lerp(cur.identity.noseProminence, tgt.identity.noseProminence, a),
                        browRidge = lerp(cur.identity.browRidge, tgt.identity.browRidge, a),
                        faceLength = lerp(cur.identity.faceLength, tgt.identity.faceLength, a)
                    ),
                    expression = GnmExpressionParams(
                        jawOpen = lerp(cur.expression.jawOpen, tgt.expression.jawOpen, a),
                        mouthSmile = lerp(cur.expression.mouthSmile, tgt.expression.mouthSmile, a),
                        mouthFunnel = lerp(cur.expression.mouthFunnel, tgt.expression.mouthFunnel, a),
                        browRaise = lerp(cur.expression.browRaise, tgt.expression.browRaise, a),
                        eyeBlinkLeft = lerp(cur.expression.eyeBlinkLeft, tgt.expression.eyeBlinkLeft, a),
                        eyeBlinkRight = lerp(cur.expression.eyeBlinkRight, tgt.expression.eyeBlinkRight, a),
                        tongueOut = lerp(cur.expression.tongueOut, tgt.expression.tongueOut, a)
                    ),
                    pose = GnmPoseParams(
                        yawDeg = lerp(cur.pose.yawDeg, tgt.pose.yawDeg, a),
                        pitchDeg = lerp(cur.pose.pitchDeg, tgt.pose.pitchDeg, a),
                        rollDeg = lerp(cur.pose.rollDeg, tgt.pose.rollDeg, a),
                        gazeYawDeg = lerp(cur.pose.gazeYawDeg, tgt.pose.gazeYawDeg, a),
                        gazePitchDeg = lerp(cur.pose.gazePitchDeg, tgt.pose.gazePitchDeg, a)
                    ),
                    renderMode = tgt.renderMode,
                    skinR = lerp(cur.skinR, tgt.skinR, 0.15f),
                    skinG = lerp(cur.skinG, tgt.skinG, 0.15f),
                    skinB = lerp(cur.skinB, tgt.skinB, 0.15f),
                    faceTexture = tgt.faceTexture
                )
                delay(33L)
            }
        }
        viewModelScope.launch {
            audioWaveDriver.waveFrame.collect { frame ->
                if (_mode.value == WaveGnmMode.AUDIO_WAVE && _isAudioRunning.value) {
                    _targetState.update { it.copy(expression = frame.expression, pose = frame.pose) }
                }
            }
        }
    }

    private fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t

    fun downloadAndLoadGlrModel() {
        viewModelScope.launch {
            modelManager.downloadGlrEdgeModel()
            modelManager.getModelFileOrNull()?.let { file ->
                val ok = withContext(Dispatchers.IO) {
                    glrEngine.loadModel(file, modelManager.getMetadataFileOrNull())
                }
                if (ok) {
                    _isLiveActive.value = true
                    _aiStatus.value = "GNM GLR 729-pt Live Mirror Active!"
                }
            }
        }
    }

    fun selectMode(newMode: WaveGnmMode) {
        if (newMode != WaveGnmMode.AUDIO_WAVE && _isAudioRunning.value) stopAudioWave()
        _mode.value = newMode
    }

    fun setRenderMode(rm: RenderMode) {
        _targetState.update { it.copy(renderMode = rm) }
        _headState.update { it.copy(renderMode = rm) }
    }

    fun updateIdentity(transform: (GnmIdentityParams) -> GnmIdentityParams) {
        _targetState.update { it.copy(identity = transform(it.identity)) }
    }

    fun updateExpression(transform: (GnmExpressionParams) -> GnmExpressionParams) {
        _targetState.update { it.copy(expression = transform(it.expression)) }
    }

    fun resetHeadState() {
        val rm = _targetState.value.renderMode
        _targetState.value = GnmHeadState(renderMode = rm)
        _headState.value = GnmHeadState(renderMode = rm)
    }

    fun toggleLiveTracking(): Boolean {
        val next = !_isLiveActive.value
        _isLiveActive.value = next
        _aiStatus.value = if (next) {
            when {
                glrEngine.isLoaded() && visionConfig.configured -> "Hybrid Mirror Active (GLR 729-pt + AI API)"
                glrEngine.isLoaded() -> "GNM GLR 729-pt Mirror Active"
                visionConfig.configured -> "AI API Mirror Active"
                else -> "Tap 'Download GLR' (33 MB) or 'AI Key' to track!"
            }
        } else "Live Mirror paused"
        return next
    }

    fun testAndSaveProvider(
        provider: VisionConfig.Provider,
        apiKey: String,
        baseUrl: String,
        model: String,
        onDone: (Result<String>) -> Unit
    ) {
        visionConfig.save(provider, apiKey, baseUrl, model)
        val settings = visionConfig.load()
        if (settings == null) {
            onDone(Result.failure(IllegalArgumentException("API Key cannot be empty")))
            return
        }
        viewModelScope.launch {
            _isProcessing.value = true
            _aiStatus.value = "Testing ${settings.effectiveProvider.label}..."
            val res = withContext(Dispatchers.IO) { GnmAiEngine(settings).testConnection() }
            _isProcessing.value = false
            res.onSuccess { _aiStatus.value = it }
                .onFailure { _aiStatus.value = "API Error: ${it.localizedMessage}" }
            onDone(res)
        }
    }

    fun onCameraFrame(bitmap: Bitmap) {
        if (_mode.value != WaveGnmMode.LIVE_CAMERA || !_isLiveActive.value) return

        // 1. Real-time on-device Same-Face 3D projection (729-pt GLR if loaded, or built-in OS FaceDetector fallback)
        val glrLoaded = glrEngine.isLoaded()
        glrEngine.infer(bitmap, _targetState.value.renderMode)?.let { glr ->
            if (glr.isFullGlr) {
                _landmarksNormalized.value = glr.landmarksNormalized
            }
            _targetState.value = glr.headState
        }

        // 2. Optional BYOK AI API (enhances identity/eyelids/tongue if configured)
        val settings = visionConfig.load() ?: return
        val now = System.currentTimeMillis()
        if (aiInFlight || now - lastAiCallMs < liveIntervalMs) return

        aiInFlight = true
        lastAiCallMs = now
        val copy = bitmap.copy(Bitmap.Config.ARGB_8888, false)
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val res = GnmAiEngine(settings).analyzeFaceBitmap(copy, _targetState.value.renderMode)
                res.onSuccess { out ->
                    _targetState.update { cur ->
                        cur.copy(
                            identity = out.headState.identity,
                            expression = cur.expression.copy(
                                eyeBlinkLeft = out.headState.expression.eyeBlinkLeft,
                                eyeBlinkRight = out.headState.expression.eyeBlinkRight,
                                tongueOut = out.headState.expression.tongueOut
                            ),
                            pose = if (glrLoaded) cur.pose else out.headState.pose
                        )
                    }
                    _aiStatus.value = if (glrLoaded) "GLR 729-pt + ${out.summary}" else "Same-Face + ${out.summary}"
                }.onFailure { err ->
                    if (!glrLoaded) _aiStatus.value = "Same-Face 3D (AI: ${err.localizedMessage?.take(50)})"
                }
            } finally {
                copy.recycle()
                aiInFlight = false
            }
        }
    }

    fun reconstructFromPhoto(uri: Uri) {
        val settings = visionConfig.load()
        viewModelScope.launch {
            _isProcessing.value = true
            _aiStatus.value = "Reconstructing Same-Face 3D GNM Head from photo..."
            try {
                val (bmp, aiRes, glrRes) = withContext(Dispatchers.IO) {
                    val decoded = decodeDownsampledBitmap(uri, maxDim = 768)
                    val gRes = glrEngine.infer(decoded, _targetState.value.renderMode)
                    val aRes = settings?.let { GnmAiEngine(it).analyzeFaceBitmap(decoded, _targetState.value.renderMode) }
                    Triple(decoded, aRes, gRes)
                }
                _reconstructPreview.value = bmp
                glrRes?.let {
                    if (it.isFullGlr) _landmarksNormalized.value = it.landmarksNormalized
                }

                if (aiRes != null) {
                    aiRes.onSuccess { out ->
                        _targetState.value = out.headState.copy(
                            skinR = glrRes?.headState?.skinR ?: out.headState.skinR,
                            skinG = glrRes?.headState?.skinG ?: out.headState.skinG,
                            skinB = glrRes?.headState?.skinB ?: out.headState.skinB,
                            faceTexture = glrRes?.headState?.faceTexture
                        )
                        _aiStatus.value = if (glrRes != null && glrRes.isFullGlr) {
                            "GLR (${glrRes.numLandmarks} pts) + ${out.summary}"
                        } else {
                            "Same-Face 3D + ${out.summary}"
                        }
                    }.onFailure { err ->
                        if (glrRes != null) {
                            _targetState.value = glrRes.headState
                            _aiStatus.value = if (glrRes.isFullGlr) "GLR (${glrRes.numLandmarks} pts) fitted" else "Same-Face 3D fitted from photo"
                        } else {
                            _aiStatus.value = "AI Error: ${err.localizedMessage}"
                        }
                    }
                } else if (glrRes != null) {
                    _targetState.value = glrRes.headState
                    _aiStatus.value = if (glrRes.isFullGlr) {
                        "Fitted with GNM GLR (${glrRes.numLandmarks} landmarks)"
                    } else {
                        "Same-Face 3D fitted from photo!"
                    }
                }
            } catch (e: Exception) {
                _aiStatus.value = "Photo error: ${e.localizedMessage}"
            } finally {
                _isProcessing.value = false
            }
        }
    }

    fun reconstructFromVideo(uri: Uri) {
        val settings = visionConfig.load()
        viewModelScope.launch {
            _isProcessing.value = true
            _aiStatus.value = "Sampling video frames for 3D GNM reconstruction..."
            try {
                val (bmp, aiRes, glrRes) = withContext(Dispatchers.IO) {
                    val ctx = getApplication<Application>()
                    val retriever = MediaMetadataRetriever()
                    try {
                        retriever.setDataSource(ctx, uri)
                        val durMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                            ?.toLongOrNull()?.coerceAtLeast(500L) ?: 2000L
                        var bestFrame: Bitmap? = null
                        var bestGlr: com.wavegnm.app.gnm.GlrResult? = null
                        var sumWidth = 0f; var glrCount = 0

                        for (i in 0 until 4) {
                            val tUs = (durMs * 1000L * (i + 1)) / 5L
                            val f = retriever.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST)
                                ?: retriever.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                            if (f != null) {
                                val g = glrEngine.infer(f, _targetState.value.renderMode)
                                var kept = false
                                if (g != null) {
                                    sumWidth += g.headState.identity.faceWidth
                                    glrCount++
                                    if (bestGlr == null || (g.faceDetected && !bestGlr.faceDetected) || g.headState.expression.jawOpen > bestGlr.headState.expression.jawOpen) {
                                        bestFrame?.recycle()
                                        bestGlr = g
                                        bestFrame = f
                                        kept = true
                                    }
                                } else if (bestFrame == null) {
                                    bestFrame = f
                                    kept = true
                                }
                                if (!kept) f.recycle()
                            }
                        }
                        val chosen = bestFrame ?: throw IllegalStateException("Could not decode video frame")
                        val mergedGlr = bestGlr?.let {
                            val avgW = sumWidth / glrCount.coerceAtLeast(1)
                            it.copy(headState = it.headState.copy(identity = it.headState.identity.copy(faceWidth = avgW)))
                        }
                        val aRes = settings?.let { GnmAiEngine(it).analyzeFaceBitmap(chosen, _targetState.value.renderMode) }
                        Triple(chosen, aRes, mergedGlr)
                    } finally {
                        retriever.release()
                    }
                }
                _reconstructPreview.value = bmp
                glrRes?.let {
                    if (it.isFullGlr) _landmarksNormalized.value = it.landmarksNormalized
                }

                if (aiRes != null) {
                    aiRes.onSuccess { out ->
                        _targetState.value = out.headState.copy(
                            skinR = glrRes?.headState?.skinR ?: out.headState.skinR,
                            skinG = glrRes?.headState?.skinG ?: out.headState.skinG,
                            skinB = glrRes?.headState?.skinB ?: out.headState.skinB,
                            faceTexture = glrRes?.headState?.faceTexture
                        )
                        _aiStatus.value = if (glrRes != null && glrRes.isFullGlr) {
                            "Video GLR (${glrRes.numLandmarks} pts) + ${out.summary}"
                        } else {
                            "Video Same-Face + ${out.summary}"
                        }
                    }.onFailure {
                        if (glrRes != null) {
                            _targetState.value = glrRes.headState
                            _aiStatus.value = if (glrRes.isFullGlr) "Video fitted with GNM GLR (${glrRes.numLandmarks} pts)" else "Video Same-Face 3D fitted"
                        } else {
                            _aiStatus.value = "AI Error: ${it.localizedMessage}"
                        }
                    }
                } else if (glrRes != null) {
                    _targetState.value = glrRes.headState
                    _aiStatus.value = if (glrRes.isFullGlr) {
                        "Video fitted with GNM GLR (${glrRes.numLandmarks} landmarks)"
                    } else {
                        "Video Same-Face 3D fitted!"
                    }
                }
            } catch (e: Exception) {
                _aiStatus.value = "Video error: ${e.localizedMessage}"
            } finally {
                _isProcessing.value = false
            }
        }
    }

    private fun decodeDownsampledBitmap(uri: Uri, maxDim: Int): Bitmap {
        val ctx = getApplication<Application>()
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        ctx.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        val largest = max(bounds.outWidth, bounds.outHeight)
        while (largest / sample > maxDim) sample *= 2
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return ctx.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalStateException("Could not decode image")
    }

    fun exportCurrentMeshObjAsync(onResult: (Intent?) -> Unit) {
        val snapshot = _headState.value
        viewModelScope.launch {
            val intent = withContext(Dispatchers.IO) {
                try {
                    val ctx = getApplication<Application>()
                    val dir = File(ctx.cacheDir, "exports").apply { mkdirs() }
                    dir.listFiles()?.sortedByDescending { it.lastModified() }?.drop(4)?.forEach { it.delete() }
                    val file = File(dir, "wavegnm_head_${System.currentTimeMillis()}.obj")
                    file.writeText(meshGenerator.exportToObj(snapshot))
                    val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.fileprovider", file)
                    Intent(Intent.ACTION_SEND).apply {
                        type = "text/plain"
                        putExtra(Intent.EXTRA_STREAM, uri)
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    }
                } catch (_: Exception) {
                    null
                }
            }
            onResult(intent)
        }
    }

    fun startAudioWave(useMic: Boolean) {
        _isAudioRunning.value = true
        if (useMic) audioWaveDriver.startMicCapture(viewModelScope)
        else audioWaveDriver.startSynthesizedDemo(viewModelScope)
    }

    fun stopAudioWave() {
        _isAudioRunning.value = false
        audioWaveDriver.stop()
    }

    fun syncToBackend(onDone: (Result<Int>) -> Unit) {
        val snapshot = _headState.value
        val curMode = _mode.value
        viewModelScope.launch {
            _aiStatus.value = "Syncing 3D GNM Head to backend..."
            val res = withContext(Dispatchers.IO) { backendClient.syncSession(snapshot, curMode) }
            res.onSuccess { id -> _aiStatus.value = "Synced Session #$id to WaveGNM Backend" }
                .onFailure { err -> _aiStatus.value = "Sync failed: ${err.localizedMessage?.take(60)}" }
            onDone(res)
        }
    }

    override fun onCleared() {
        super.onCleared()
        smoothJob?.cancel()
        audioWaveDriver.stop()
        glrEngine.close()
    }
}
