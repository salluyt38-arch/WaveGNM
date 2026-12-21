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
import com.wavegnm.app.gnm.GnmLandmarkEngine
import com.wavegnm.app.gnm.GnmModelManager
import com.wavegnm.app.gnm.LandmarkInferenceResult
import com.wavegnm.app.gnm.ModelDownloadState
import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmHeadState
import com.wavegnm.app.model.GnmIdentityParams
import com.wavegnm.app.model.GnmPoseParams
import com.wavegnm.app.model.RenderMode
import com.wavegnm.app.model.WaveGnmMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.max

class WaveGnmViewModel(application: Application) : AndroidViewModel(application) {

    val meshGenerator = GnmHeadMeshGenerator()
    private val modelManager = GnmModelManager(application)
    private val landmarkEngine = GnmLandmarkEngine()
    private val audioWaveDriver = AudioWaveDriver()

    val modelState: StateFlow<ModelDownloadState> = modelManager.state
    val audioWaveFrame: StateFlow<AudioWaveFrame> = audioWaveDriver.waveFrame

    private val _mode = MutableStateFlow(WaveGnmMode.LIVE_CAMERA)
    val mode: StateFlow<WaveGnmMode> = _mode.asStateFlow()

    private val _headState = MutableStateFlow(GnmHeadState())
    val headState: StateFlow<GnmHeadState> = _headState.asStateFlow()

    private val _lastInference = MutableStateFlow<LandmarkInferenceResult?>(null)
    val lastInference: StateFlow<LandmarkInferenceResult?> = _lastInference.asStateFlow()

    private val _reconstructPreview = MutableStateFlow<Bitmap?>(null)
    val reconstructPreview: StateFlow<Bitmap?> = _reconstructPreview.asStateFlow()

    private val _reconstructStatus = MutableStateFlow("Pick a photo or video to reconstruct a 3D GNM Head.")
    val reconstructStatus: StateFlow<String> = _reconstructStatus.asStateFlow()

    private val _isProcessingMedia = MutableStateFlow(false)
    val isProcessingMedia: StateFlow<Boolean> = _isProcessingMedia.asStateFlow()

    private val _isAudioRunning = MutableStateFlow(false)
    val isAudioRunning: StateFlow<Boolean> = _isAudioRunning.asStateFlow()

    init {
        viewModelScope.launch(Dispatchers.IO) {
            if (meshGenerator.loadFromAssets(getApplication())) {
                // Trigger a state refresh so GL renderer picks up the real 17.8K GNM mesh
                _headState.update { it.copy() }
            }
            modelManager.getModelFileOrNull()?.let { file ->
                landmarkEngine.loadModel(file, modelManager.getMetadataFileOrNull())
            }
        }
        viewModelScope.launch {
            audioWaveDriver.waveFrame.collect { frame ->
                if (_mode.value == WaveGnmMode.AUDIO_WAVE && _isAudioRunning.value) {
                    _headState.update {
                        it.copy(expression = frame.expression, pose = frame.pose)
                    }
                }
            }
        }
    }

    fun selectMode(newMode: WaveGnmMode) {
        if (newMode != WaveGnmMode.AUDIO_WAVE && _isAudioRunning.value) {
            stopAudioWave()
        }
        _mode.value = newMode
    }

    fun setRenderMode(renderMode: RenderMode) {
        _headState.update { it.copy(renderMode = renderMode) }
    }

    fun updateIdentity(transform: (GnmIdentityParams) -> GnmIdentityParams) {
        _headState.update { it.copy(identity = transform(it.identity)) }
    }

    fun updateExpression(transform: (GnmExpressionParams) -> GnmExpressionParams) {
        _headState.update { it.copy(expression = transform(it.expression)) }
    }

    fun resetHeadState() {
        _headState.update { GnmHeadState(renderMode = it.renderMode) }
    }

    fun downloadAndLoadModel() {
        viewModelScope.launch {
            modelManager.downloadGlrEdgeModel()
            val file = modelManager.getModelFileOrNull()
            if (file != null) {
                withContext(Dispatchers.IO) {
                    landmarkEngine.loadModel(file, modelManager.getMetadataFileOrNull())
                }
            }
        }
    }

    fun clearModelCache() {
        viewModelScope.launch {
            landmarkEngine.close()
            modelManager.clearCache()
        }
    }

    fun onLiveCameraFrame(bitmap: Bitmap) {
        if (_mode.value != WaveGnmMode.LIVE_CAMERA) return
        val result = landmarkEngine.infer(bitmap)
        _lastInference.value = result
        _headState.update { current ->
            val a = 0.45f
            current.copy(
                expression = current.expression.copy(
                    jawOpen = current.expression.jawOpen * (1 - a) + result.expression.jawOpen * a,
                    mouthSmile = current.expression.mouthSmile * (1 - a) + result.expression.mouthSmile * a,
                    browRaise = current.expression.browRaise * (1 - a) + result.expression.browRaise * a,
                    eyeBlinkLeft = current.expression.eyeBlinkLeft * (1 - a) + result.expression.eyeBlinkLeft * a,
                    eyeBlinkRight = current.expression.eyeBlinkRight * (1 - a) + result.expression.eyeBlinkRight * a
                ),
                pose = GnmPoseParams(
                    yawDeg = current.pose.yawDeg * (1 - a) + result.pose.yawDeg * a,
                    pitchDeg = current.pose.pitchDeg * (1 - a) + result.pose.pitchDeg * a,
                    rollDeg = current.pose.rollDeg * (1 - a) + result.pose.rollDeg * a
                )
            )
        }
    }

    private fun decodeDownsampledBitmap(uri: Uri, maxDim: Int = 1080): Bitmap {
        val ctx = getApplication<Application>()
        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        ctx.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, boundsOpts)
        }
        var sampleSize = 1
        val largest = max(boundsOpts.outWidth, boundsOpts.outHeight)
        while (largest / sampleSize > maxDim) {
            sampleSize *= 2
        }
        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return ctx.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, decodeOpts)
        } ?: throw IllegalStateException("Could not decode image")
    }

    fun reconstructFromPhoto(uri: Uri) {
        viewModelScope.launch {
            _isProcessingMedia.value = true
            _reconstructStatus.value = "Running ML Kit + GNM reconstruction on photo..."
            try {
                val (bmp, result) = withContext(Dispatchers.IO) {
                    val decoded = decodeDownsampledBitmap(uri, maxDim = 1080)
                    val res = landmarkEngine.infer(decoded)
                    decoded to res
                }
                _reconstructPreview.value = bmp
                _lastInference.value = result
                _headState.update {
                    it.copy(
                        identity = result.identity,
                        expression = result.expression,
                        pose = result.pose
                    )
                }
                _reconstructStatus.value = when {
                    result.usingTflite -> "Fitted 3D GNM Head using ${result.numLandmarks} GLR + ML Kit landmarks."
                    result.faceDetected -> "Fitted with ML Kit (${result.numLandmarks} pts). Download GLR 33MB for 729 pts."
                    else -> "No face detected in photo. Try a clearer front portrait."
                }
            } catch (e: Exception) {
                _reconstructStatus.value = "Photo error: ${e.localizedMessage}"
            } finally {
                _isProcessingMedia.value = false
            }
        }
    }

    fun reconstructFromVideo(uri: Uri) {
        viewModelScope.launch {
            _isProcessingMedia.value = true
            _reconstructStatus.value = "Sampling video frames for shared GNM identity + peak expression..."
            try {
                val (previewBmp, finalRes) = withContext(Dispatchers.IO) {
                    val ctx = getApplication<Application>()
                    val retriever = MediaMetadataRetriever()
                    try {
                        retriever.setDataSource(ctx, uri)
                        val durationMs = retriever.extractMetadata(
                            MediaMetadataRetriever.METADATA_KEY_DURATION
                        )?.toLongOrNull()?.coerceAtLeast(500L) ?: 2000L

                        val sampleCount = 6
                        var decodedCount = 0
                        var sumWidth = 0f
                        var peakRes: LandmarkInferenceResult? = null
                        var peakScore = -1f
                        var peakFrame: Bitmap? = null

                        for (i in 0 until sampleCount) {
                            val timeUs = (durationMs * 1000L * i) / sampleCount
                            val frame = retriever.getFrameAtTime(
                                timeUs,
                                MediaMetadataRetriever.OPTION_CLOSEST_SYNC
                            )
                            if (frame != null) {
                                val res = landmarkEngine.infer(frame)
                                sumWidth += res.identity.faceWidth
                                decodedCount++
                                val exprScore = res.expression.jawOpen + res.expression.mouthSmile +
                                    (if (res.faceDetected) 0.5f else 0f)
                                if (exprScore > peakScore || peakRes == null) {
                                    peakScore = exprScore
                                    peakRes = res
                                    peakFrame?.recycle()
                                    peakFrame = frame.copy(Bitmap.Config.ARGB_8888, false)
                                }
                                frame.recycle()
                            }
                        }
                        val base = peakRes ?: throw IllegalStateException("No frames decoded from video")
                        val denom = decodedCount.coerceAtLeast(1).toFloat()
                        val merged = base.copy(
                            identity = base.identity.copy(faceWidth = sumWidth / denom)
                        )
                        peakFrame to merged
                    } finally {
                        retriever.release()
                    }
                }
                if (previewBmp != null) _reconstructPreview.value = previewBmp
                _lastInference.value = finalRes
                _headState.update {
                    it.copy(
                        identity = finalRes.identity,
                        expression = finalRes.expression,
                        pose = finalRes.pose
                    )
                }
                _reconstructStatus.value = if (finalRes.usingTflite) {
                    "Video fit complete: shared identity + peak expression (${finalRes.numLandmarks} GLR pts)."
                } else {
                    "Video fit complete with ML Kit. Download GLR 33MB for 729-pt fitting."
                }
            } catch (e: Exception) {
                _reconstructStatus.value = "Video error: ${e.localizedMessage}"
            } finally {
                _isProcessingMedia.value = false
            }
        }
    }

    fun exportCurrentMeshObjAsync(onResult: (Intent?) -> Unit) {
        val snapshot = _headState.value
        viewModelScope.launch {
            val intent = withContext(Dispatchers.IO) {
                try {
                    val ctx = getApplication<Application>()
                    val exportsDir = File(ctx.cacheDir, "exports").apply { mkdirs() }
                    exportsDir.listFiles()?.sortedByDescending { it.lastModified() }?.drop(4)?.forEach {
                        it.delete()
                    }
                    val outFile = File(exportsDir, "wavegnm_head_${System.currentTimeMillis()}.obj")
                    outFile.writeText(meshGenerator.exportToObj(snapshot))
                    val uri = FileProvider.getUriForFile(ctx, "${ctx.packageName}.fileprovider", outFile)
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
        if (useMic) {
            audioWaveDriver.startMicCapture(viewModelScope)
        } else {
            audioWaveDriver.startSynthesizedDemo(viewModelScope)
        }
    }

    fun stopAudioWave() {
        _isAudioRunning.value = false
        audioWaveDriver.stop()
    }

    override fun onCleared() {
        super.onCleared()
        audioWaveDriver.stop()
        landmarkEngine.close()
    }
}
