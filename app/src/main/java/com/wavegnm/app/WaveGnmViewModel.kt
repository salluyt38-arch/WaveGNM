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
import com.wavegnm.app.gnm.GnmAiEngine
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
    val meshGenerator = GnmHeadMeshGenerator()
    private val audioWaveDriver = AudioWaveDriver()

    val audioWaveFrame: StateFlow<AudioWaveFrame> = audioWaveDriver.waveFrame

    private val _mode = MutableStateFlow(WaveGnmMode.LIVE_CAMERA)
    val mode: StateFlow<WaveGnmMode> = _mode.asStateFlow()

    // Target state from AI / Audio / Sliders; renderedState smoothly lerps toward it
    private val _targetState = MutableStateFlow(GnmHeadState())
    private val _headState = MutableStateFlow(GnmHeadState())
    val headState: StateFlow<GnmHeadState> = _headState.asStateFlow()

    private val _aiStatus = MutableStateFlow(
        if (visionConfig.configured) "AI Ready (${visionConfig.load()?.effectiveProvider?.label})"
        else "API Key required to run 3D AI"
    )
    val aiStatus: StateFlow<String> = _aiStatus.asStateFlow()

    private val _isLiveAiActive = MutableStateFlow(false)
    val isLiveAiActive: StateFlow<Boolean> = _isLiveAiActive.asStateFlow()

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
        }
        // 30 FPS smooth interpolation toward _targetState for fluid 3D avatar mirror
        smoothJob = viewModelScope.launch(Dispatchers.Default) {
            while (isActive) {
                val cur = _headState.value
                val tgt = _targetState.value
                val a = 0.25f
                val next = GnmHeadState(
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
                    renderMode = tgt.renderMode
                )
                _headState.value = next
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

    fun selectMode(newMode: WaveGnmMode) {
        if (newMode != WaveGnmMode.AUDIO_WAVE && _isAudioRunning.value) stopAudioWave()
        if (newMode != WaveGnmMode.LIVE_CAMERA && _isLiveAiActive.value) _isLiveAiActive.value = false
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

    fun toggleLiveAi(): Boolean {
        if (!visionConfig.configured) {
            _aiStatus.value = "Configure your AI API Key first!"
            return false
        }
        val next = !_isLiveAiActive.value
        _isLiveAiActive.value = next
        _aiStatus.value = if (next) "Live AI Mirror active..." else "Live AI Mirror paused"
        return true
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
        if (_mode.value != WaveGnmMode.LIVE_CAMERA || !_isLiveAiActive.value) return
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
                    _targetState.value = out.headState
                    _aiStatus.value = out.summary
                }.onFailure { err ->
                    _aiStatus.value = "AI Error: ${err.localizedMessage?.take(80)}"
                }
            } finally {
                copy.recycle()
                aiInFlight = false
            }
        }
    }

    fun reconstructFromPhoto(uri: Uri) {
        val settings = visionConfig.load()
        if (settings == null) {
            _aiStatus.value = "API Key required! Open AI Key setup."
            return
        }
        viewModelScope.launch {
            _isProcessing.value = true
            _aiStatus.value = "Analyzing photo via ${settings.effectiveProvider.label}..."
            try {
                val (bmp, res) = withContext(Dispatchers.IO) {
                    val decoded = decodeDownsampledBitmap(uri, maxDim = 768)
                    val out = GnmAiEngine(settings).analyzeFaceBitmap(decoded, _targetState.value.renderMode)
                    decoded to out
                }
                val old = _reconstructPreview.value
                _reconstructPreview.value = bmp
                if (old != null && old !== bmp && !old.isRecycled) old.recycle()

                res.onSuccess { out ->
                    _targetState.value = out.headState
                    _aiStatus.value = out.summary
                }.onFailure { err ->
                    _aiStatus.value = "AI Error: ${err.localizedMessage}"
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
        if (settings == null) {
            _aiStatus.value = "API Key required! Open AI Key setup."
            return
        }
        viewModelScope.launch {
            _isProcessing.value = true
            _aiStatus.value = "Extracting video frame for ${settings.effectiveProvider.label}..."
            try {
                val (bmp, res) = withContext(Dispatchers.IO) {
                    val ctx = getApplication<Application>()
                    val retriever = MediaMetadataRetriever()
                    try {
                        retriever.setDataSource(ctx, uri)
                        val durMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                            ?.toLongOrNull()?.coerceAtLeast(500L) ?: 2000L
                        val frame = retriever.getFrameAtTime(durMs * 500L, MediaMetadataRetriever.OPTION_CLOSEST)
                            ?: retriever.getFrameAtTime(durMs * 500L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                            ?: throw IllegalStateException("Could not decode video frame")
                        val out = GnmAiEngine(settings).analyzeFaceBitmap(frame, _targetState.value.renderMode)
                        frame to out
                    } finally {
                        retriever.release()
                    }
                }
                val old = _reconstructPreview.value
                _reconstructPreview.value = bmp
                if (old != null && old !== bmp && !old.isRecycled) old.recycle()

                res.onSuccess { out ->
                    _targetState.value = out.headState
                    _aiStatus.value = out.summary
                }.onFailure { err ->
                    _aiStatus.value = "AI Error: ${err.localizedMessage}"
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

    override fun onCleared() {
        super.onCleared()
        smoothJob?.cancel()
        audioWaveDriver.stop()
        _reconstructPreview.value?.recycle()
    }
}
