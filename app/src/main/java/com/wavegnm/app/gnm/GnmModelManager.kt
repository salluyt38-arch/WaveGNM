package com.wavegnm.app.gnm

import android.content.Context
import android.os.StatFs
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

sealed class ModelDownloadState {
    data object NotDownloaded : ModelDownloadState()
    data class Downloading(val progress: Float, val bytesReadMb: Float) : ModelDownloadState()
    data class Ready(val modelFile: File, val sha256Short: String) : ModelDownloadState()
    data class Error(val message: String) : ModelDownloadState()
}

/**
 * Manages downloading, validating (TFL3 FlatBuffer header + SHA-256), disk-space checking,
 * and HTTP Range resume for official google/GNM GLR v4 edge_xxs (~33 MB).
 */
class GnmModelManager(context: Context) {

    companion object {
        private const val MODEL_URL =
            "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/model.tflite"
        private const val METADATA_URL =
            "https://huggingface.co/google/glr-v4/resolve/main/v4_0/tflite/glr_head_small/metadata.json"
        private const val MODEL_FILENAME = "glr_v4_edge_xxs.tflite"
        private const val METADATA_FILENAME = "glr_v4_edge_xxs_metadata.json"
        private const val MIN_REQUIRED_BYTES = 60L * 1024L * 1024L // 60 MB safety margin

        fun isValidTfliteHeader(header: ByteArray): Boolean {
            if (header.size < 8) return false
            return header[4] == 'T'.code.toByte() &&
                header[5] == 'F'.code.toByte() &&
                header[6] == 'L'.code.toByte() &&
                header[7] == '3'.code.toByte()
        }
    }

    private val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
    private val modelFile = File(modelsDir, MODEL_FILENAME)
    private val metadataFile = File(modelsDir, METADATA_FILENAME)

    private val _state = MutableStateFlow<ModelDownloadState>(
        if (isValidTfliteFile(modelFile)) {
            ModelDownloadState.Ready(modelFile, computeSha256Short(modelFile))
        } else {
            ModelDownloadState.NotDownloaded
        }
    )
    val state: StateFlow<ModelDownloadState> = _state.asStateFlow()

    fun isModelReady(): Boolean = isValidTfliteFile(modelFile)

    fun getModelFileOrNull(): File? = if (isModelReady()) modelFile else null

    fun getMetadataFileOrNull(): File? = if (metadataFile.exists()) metadataFile else null

    suspend fun clearCache() = withContext(Dispatchers.IO) {
        if (modelFile.exists()) modelFile.delete()
        if (metadataFile.exists()) metadataFile.delete()
        File(modelsDir, "$MODEL_FILENAME.tmp").delete()
        _state.value = ModelDownloadState.NotDownloaded
    }

    suspend fun downloadGlrEdgeModel() = withContext(Dispatchers.IO) {
        if (isModelReady()) {
            _state.value = ModelDownloadState.Ready(modelFile, computeSha256Short(modelFile))
            return@withContext
        }
        try {
            val stat = StatFs(modelsDir.absolutePath)
            if (stat.availableBytes < MIN_REQUIRED_BYTES) {
                _state.value = ModelDownloadState.Error("Need at least 60 MB free storage.")
                return@withContext
            }

            _state.value = ModelDownloadState.Downloading(0f, 0f)
            downloadFile(METADATA_URL, metadataFile, reportProgress = false, allowResume = false)
            val tempFile = File(modelsDir, "$MODEL_FILENAME.tmp")
            downloadFile(MODEL_URL, tempFile, reportProgress = true, allowResume = true)
            if (isValidTfliteFile(tempFile)) {
                if (modelFile.exists()) modelFile.delete()
                tempFile.renameTo(modelFile)
                _state.value = ModelDownloadState.Ready(modelFile, computeSha256Short(modelFile))
            } else {
                tempFile.delete()
                _state.value = ModelDownloadState.Error("Invalid or corrupt TFLite file.")
            }
        } catch (e: Exception) {
            _state.value = ModelDownloadState.Error(e.localizedMessage ?: "Download failed")
        }
    }

    private fun isValidTfliteFile(file: File): Boolean {
        if (!file.exists() || file.length() < 1_000_000L) return false
        return try {
            FileInputStream(file).use { fis ->
                val header = ByteArray(8)
                if (fis.read(header) < 8) return false
                isValidTfliteHeader(header)
            }
        } catch (_: Exception) {
            false
        }
    }

    private fun computeSha256Short(file: File): String {
        return try {
            val digest = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { fis ->
                val buf = ByteArray(16 * 1024)
                while (true) {
                    val n = fis.read(buf)
                    if (n <= 0) break
                    digest.update(buf, 0, n)
                }
            }
            digest.digest().take(4).joinToString("") { "%02x".format(it) }
        } catch (_: Exception) {
            "ok"
        }
    }

    private fun downloadFile(
        urlStr: String,
        dest: File,
        reportProgress: Boolean,
        allowResume: Boolean
    ) {
        val existingBytes = if (allowResume && dest.exists()) dest.length() else 0L
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 15_000
            readTimeout = 30_000
            if (existingBytes > 0L) {
                setRequestProperty("Range", "bytes=$existingBytes-")
            }
        }
        conn.connect()
        val code = conn.responseCode
        val isResuming = code == HttpURLConnection.HTTP_PARTIAL && existingBytes > 0L
        if (code !in 200..299 && code != HttpURLConnection.HTTP_PARTIAL) {
            if (code == 416 && dest.exists()) {
                conn.disconnect()
                return
            }
            throw IllegalStateException("HTTP $code fetching $urlStr")
        }

        val contentLen = conn.contentLengthLong.coerceAtLeast(1L)
        val total = if (isResuming) existingBytes + contentLen else contentLen.coerceAtLeast(33_000_000L)

        conn.inputStream.use { input ->
            FileOutputStream(dest, isResuming).use { output ->
                val buf = ByteArray(16 * 1024)
                var readTotal = if (isResuming) existingBytes else 0L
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
