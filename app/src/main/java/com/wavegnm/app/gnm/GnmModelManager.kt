package com.wavegnm.app.gnm

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

sealed class ModelDownloadState {
    data object NotDownloaded : ModelDownloadState()
    data class Downloading(val progress: Float, val bytesReadMb: Float) : ModelDownloadState()
    data class Ready(val modelFile: File) : ModelDownloadState()
    data class Error(val message: String) : ModelDownloadState()
}

/**
 * Manages downloading and caching official google/GNM TFLite artifacts (GLR v4 edge_xxs, ~33 MB)
 * on-demand so the Play Store AAB stays lightweight and compliant.
 */
class GnmModelManager(context: Context) {

    companion object {
        private const val MODEL_URL =
            "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite"
        private const val METADATA_URL =
            "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/metadata.json"
        private const val MODEL_FILENAME = "glr_v4_edge_xxs.tflite"
        private const val METADATA_FILENAME = "glr_v4_edge_xxs_metadata.json"
    }

    private val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
    private val modelFile = File(modelsDir, MODEL_FILENAME)
    private val metadataFile = File(modelsDir, METADATA_FILENAME)

    private val _state = MutableStateFlow<ModelDownloadState>(
        if (modelFile.exists() && modelFile.length() > 1_000_000L) {
            ModelDownloadState.Ready(modelFile)
        } else {
            ModelDownloadState.NotDownloaded
        }
    )
    val state: StateFlow<ModelDownloadState> = _state.asStateFlow()

    fun isModelReady(): Boolean = modelFile.exists() && modelFile.length() > 1_000_000L

    fun getModelFileOrNull(): File? = if (isModelReady()) modelFile else null

    suspend fun downloadGlrEdgeModel() = withContext(Dispatchers.IO) {
        if (isModelReady()) {
            _state.value = ModelDownloadState.Ready(modelFile)
            return@withContext
        }
        try {
            _state.value = ModelDownloadState.Downloading(0f, 0f)
            downloadFile(METADATA_URL, metadataFile, reportProgress = false)
            val tempFile = File(modelsDir, "$MODEL_FILENAME.tmp")
            downloadFile(MODEL_URL, tempFile, reportProgress = true)
            if (tempFile.exists() && tempFile.length() > 1_000_000L) {
                if (modelFile.exists()) modelFile.delete()
                tempFile.renameTo(modelFile)
                _state.value = ModelDownloadState.Ready(modelFile)
            } else {
                tempFile.delete()
                _state.value = ModelDownloadState.Error("Downloaded file was incomplete.")
            }
        } catch (e: Exception) {
            _state.value = ModelDownloadState.Error(e.localizedMessage ?: "Download failed")
        }
    }

    private fun downloadFile(urlStr: String, dest: File, reportProgress: Boolean) {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 15_000
            readTimeout = 30_000
        }
        conn.connect()
        if (conn.responseCode !in 200..299) {
            throw IllegalStateException("HTTP ${conn.responseCode} fetching $urlStr")
        }
        val total = conn.contentLengthLong.coerceAtLeast(33_000_000L)
        conn.inputStream.use { input ->
            FileOutputStream(dest).use { output ->
                val buf = ByteArray(16 * 1024)
                var readTotal = 0L
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    output.write(buf, 0, n)
                    readTotal += n
                    if (reportProgress) {
                        val prog = (readTotal.toFloat() / total.toFloat()).coerceIn(0f, 0.99f)
                        _state.value = ModelDownloadState.Downloading(
                            progress = prog,
                            bytesReadMb = readTotal / (1024f * 1024f)
                        )
                    }
                }
            }
        }
        conn.disconnect()
    }
}
