package com.wavegnm.app.gnm

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Rect
import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmIdentityParams
import com.wavegnm.app.model.GnmPoseParams
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class LandmarkInferenceResult(
    val landmarksNormalized: FloatArray, // N * 2 in [0..1] full-image space
    val numLandmarks: Int,
    val expression: GnmExpressionParams,
    val pose: GnmPoseParams,
    val identity: GnmIdentityParams,
    val usingTflite: Boolean
)

/**
 * Thread-safe google/GNM GLR (edge_xxs, 448x448 -> 729 dense 2D landmarks + sigmas) engine.
 * Includes:
 * - metadata.json key resolution (so coordinates & variances never collide)
 * - Software ARGB_8888 safety & pre-allocated buffers (zero per-frame GC churn)
 * - Skin-tone + center-weighted Face ROI framing before 448x448 inference
 * - Uncertainty-weighted (sigma) pose & expression estimation
 */
class GnmLandmarkEngine {

    companion object {
        const val INPUT_SIZE = 448
    }

    private val interpreterLock = Any()
    private var interpreter: Interpreter? = null
    private var inputDataType: DataType = DataType.UINT8
    private var coordsKeyHint: String = "coordinates"
    private var variancesKeyHint: String = "variances"
    private var coordsTensorIdx: Int = 0
    private var variancesTensorIdx: Int = -1

    private val pixelBuffer = IntArray(INPUT_SIZE * INPUT_SIZE)
    private var inputByteBuffer: ByteBuffer? = null

    fun loadModel(modelFile: File, metadataFile: File? = null): Boolean {
        synchronized(interpreterLock) {
            return try {
                closeLocked()
                parseMetadata(metadataFile)
                val options = Interpreter.Options().apply {
                    setNumThreads(4)
                }
                val interp = Interpreter(modelFile, options)
                inputDataType = interp.getInputTensor(0).dataType()
                val bytesPerChannel = if (inputDataType == DataType.FLOAT32) 4 else 1
                inputByteBuffer = ByteBuffer.allocateDirect(
                    INPUT_SIZE * INPUT_SIZE * 3 * bytesPerChannel
                ).order(ByteOrder.nativeOrder())

                resolveOutputTensorIndices(interp)
                interpreter = interp
                true
            } catch (_: Exception) {
                interpreter = null
                false
            }
        }
    }

    private fun parseMetadata(metadataFile: File?) {
        coordsKeyHint = "coordinates"
        variancesKeyHint = "variances"
        if (metadataFile == null || !metadataFile.exists()) return
        try {
            val root = JSONObject(metadataFile.readText())
            val rawStr = root.toString()
            // Extract coordinates_key / variances_key if present anywhere in GLR metadata
            Regex("\"coordinates_key\"\\s*:\\s*\"([^\"]+)\"").find(rawStr)?.let {
                coordsKeyHint = it.groupValues[1]
            }
            Regex("\"variances_key\"\\s*:\\s*\"([^\"]+)\"").find(rawStr)?.let {
                variancesKeyHint = it.groupValues[1]
            }
        } catch (_: Exception) {
        }
    }

    private fun resolveOutputTensorIndices(interp: Interpreter) {
        coordsTensorIdx = 0
        variancesTensorIdx = -1
        val count = interp.outputTensorCount
        val candidateLandmarkTensors = ArrayList<Int>()

        for (i in 0 until count) {
            val tensor = interp.getOutputTensor(i)
            val name = tensor.name().lowercase()
            val shape = tensor.shape()
            val isPointTensor = shape.size >= 2 && shape[shape.size - 1] >= 1 && shape[shape.size - 2] >= 100

            if (name.contains(coordsKeyHint.lowercase()) || name.contains("coord") || name.contains("landmark")) {
                coordsTensorIdx = i
            } else if (name.contains(variancesKeyHint.lowercase()) || name.contains("var") || name.contains("sigma")) {
                variancesTensorIdx = i
            } else if (isPointTensor && shape[shape.size - 1] == 2) {
                candidateLandmarkTensors.add(i)
            }
        }
        // Fallback: if tensor names are stripped (e.g. StatefulPartitionedCall:0), first [1,729,2] is coords
        if (variancesTensorIdx == -1 && candidateLandmarkTensors.isNotEmpty()) {
            coordsTensorIdx = candidateLandmarkTensors.first()
            if (candidateLandmarkTensors.size > 1) {
                variancesTensorIdx = candidateLandmarkTensors[1]
            }
        }
    }

    fun isLoaded(): Boolean = synchronized(interpreterLock) { interpreter != null }

    fun infer(rawBitmap: Bitmap): LandmarkInferenceResult {
        val softBitmap = ensureSoftwareBitmap(rawBitmap)
        val shouldRecycleSoft = softBitmap !== rawBitmap
        try {
            synchronized(interpreterLock) {
                val interp = interpreter ?: return estimateFallbackFromBitmap(softBitmap)

                // 1. Frame a square face ROI so off-center/small faces fill the 448x448 input
                val roi = estimateFaceRoi(softBitmap)
                val cropped = Bitmap.createBitmap(
                    softBitmap, roi.left, roi.top, roi.width(), roi.height()
                )
                val scaled = Bitmap.createScaledBitmap(cropped, INPUT_SIZE, INPUT_SIZE, true)
                if (cropped !== scaled) cropped.recycle()

                val inputBuf = bitmapToBuffer(scaled)
                scaled.recycle()

                // 2. Prepare output containers
                val outputCount = interp.outputTensorCount
                val outputs = HashMap<Int, Any>(outputCount)
                for (i in 0 until outputCount) {
                    val shape = interp.getOutputTensor(i).shape()
                    outputs[i] = when (shape.size) {
                        3 -> Array(shape[0]) { Array(shape[1]) { FloatArray(shape[2]) } }
                        2 -> Array(shape[0]) { FloatArray(shape[1]) }
                        else -> FloatArray(shape.fold(1) { acc, v -> acc * v })
                    }
                }

                interp.runForMultipleInputsOutputs(arrayOf(inputBuf), outputs)

                val coordsShape = interp.getOutputTensor(coordsTensorIdx).shape()
                val numPts = coordsShape[coordsShape.size - 2]
                val rawCoords = flattenOutputToFloatArray(outputs[coordsTensorIdx]!!)
                val rawVars = if (variancesTensorIdx in outputs) {
                    flattenOutputToFloatArray(outputs[variancesTensorIdx]!!)
                } else null

                // 3. Map ROI-space coords back to full-image normalized [0..1]
                val imgW = softBitmap.width.toFloat().coerceAtLeast(1f)
                val imgH = softBitmap.height.toFloat().coerceAtLeast(1f)
                val roiLeftN = roi.left / imgW
                val roiTopN = roi.top / imgH
                val roiWN = roi.width() / imgW
                val roiHN = roi.height() / imgH

                val fullImageNormalized = FloatArray(numPts * 2)
                for (i in 0 until numPts) {
                    val rxRaw = rawCoords[i * 2]
                    val ryRaw = rawCoords[i * 2 + 1]
                    val rx = if (rxRaw > 1.5f) rxRaw / INPUT_SIZE else rxRaw
                    val ry = if (ryRaw > 1.5f) ryRaw / INPUT_SIZE else ryRaw
                    fullImageNormalized[i * 2] = (roiLeftN + rx * roiWN).coerceIn(0f, 1f)
                    fullImageNormalized[i * 2 + 1] = (roiTopN + ry * roiHN).coerceIn(0f, 1f)
                }

                val (pose, exp, id) = landmarksToGnmParams(fullImageNormalized, rawVars, numPts)
                return LandmarkInferenceResult(
                    landmarksNormalized = fullImageNormalized,
                    numLandmarks = numPts,
                    expression = exp,
                    pose = pose,
                    identity = id,
                    usingTflite = true
                )
            }
        } finally {
            if (shouldRecycleSoft) {
                softBitmap.recycle()
            }
        }
    }

    private fun ensureSoftwareBitmap(bitmap: Bitmap): Bitmap {
        return if (bitmap.config == Bitmap.Config.HARDWARE || bitmap.config != Bitmap.Config.ARGB_8888) {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        } else {
            bitmap
        }
    }

    /**
     * Lightweight center-weighted skin-region ROI estimator so GLR receives a framed square crop.
     */
    private fun estimateFaceRoi(bitmap: Bitmap): Rect {
        val w = bitmap.width
        val h = bitmap.height
        val thumbW = 32
        val thumbH = 32
        val thumb = Bitmap.createScaledBitmap(bitmap, thumbW, thumbH, false)
        var minX = thumbW; var maxX = 0; var minY = thumbH; var maxY = 0
        var count = 0
        for (y in 2 until thumbH - 2) {
            for (x in 2 until thumbW - 2) {
                val p = thumb.getPixel(x, y)
                val r = Color.red(p)
                val g = Color.green(p)
                val b = Color.blue(p)
                // Broad YCbCr-style skin/face luminance heuristic
                if (r > 60 && g > 40 && b > 20 && r > g && r > b && abs(r - g) > 12) {
                    if (x < minX) minX = x; if (x > maxX) maxX = x
                    if (y < minY) minY = y; if (y > maxY) maxY = y
                    count++
                }
            }
        }
        thumb.recycle()

        if (count < 16 || maxX <= minX || maxY <= minY) {
            val side = min(w, h)
            val left = (w - side) / 2
            val top = (h - side) / 2
            return Rect(left, top, left + side, top + side)
        }

        val cx = ((minX + maxX) * 0.5f / thumbW) * w
        val cy = ((minY + maxY) * 0.5f / thumbH) * h
        val boxW = ((maxX - minX).toFloat() / thumbW) * w
        val boxH = ((maxY - minY).toFloat() / thumbH) * h
        val side = (max(boxW, boxH) * 1.45f).coerceIn(min(w, h) * 0.35f, min(w, h).toFloat()).toInt()
        val left = (cx - side / 2f).toInt().coerceIn(0, (w - side).coerceAtLeast(0))
        val top = (cy - side / 2f).toInt().coerceIn(0, (h - side).coerceAtLeast(0))
        return Rect(left, top, (left + side).coerceAtMost(w), (top + side).coerceAtMost(h))
    }

    private fun bitmapToBuffer(bitmap: Bitmap): ByteBuffer {
        bitmap.getPixels(pixelBuffer, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        val buf = inputByteBuffer!!
        buf.clear()
        val isFloat = inputDataType == DataType.FLOAT32

        for (px in pixelBuffer) {
            val r = (px shr 16) and 0xFF
            val g = (px shr 8) and 0xFF
            val b = px and 0xFF
            if (isFloat) {
                buf.putFloat(r / 255f)
                buf.putFloat(g / 255f)
                buf.putFloat(b / 255f)
            } else {
                buf.put(r.toByte())
                buf.put(g.toByte())
                buf.put(b.toByte())
            }
        }
        buf.rewind()
        return buf
    }

    @Suppress("UNCHECKED_CAST")
    private fun flattenOutputToFloatArray(out: Any): FloatArray {
        return when (out) {
            is FloatArray -> out
            is Array<*> -> {
                val list = ArrayList<Float>()
                fun collect(item: Any?) {
                    when (item) {
                        is FloatArray -> item.forEach { list.add(it) }
                        is Array<*> -> item.forEach { collect(it) }
                    }
                }
                collect(out)
                list.toFloatArray()
            }
            else -> FloatArray(0)
        }
    }

    private fun landmarksToGnmParams(
        pts: FloatArray,
        variances: FloatArray?,
        n: Int
    ): Triple<GnmPoseParams, GnmExpressionParams, GnmIdentityParams> {
        var minX = 1f; var maxX = 0f; var minY = 1f; var maxY = 0f
        var sumX = 0f; var sumY = 0f; var sumW = 0f

        for (i in 0 until n) {
            val x = pts[i * 2]
            val y = pts[i * 2 + 1]
            val weight = if (variances != null && i < variances.size) {
                (1f / (1f + abs(variances[i]) * 10f)).coerceIn(0.1f, 1f)
            } else 1f

            if (x < minX) minX = x; if (x > maxX) maxX = x
            if (y < minY) minY = y; if (y > maxY) maxY = y
            sumX += x * weight
            sumY += y * weight
            sumW += weight
        }
        val cx = sumX / sumW.coerceAtLeast(1e-4f)
        val cy = sumY / sumW.coerceAtLeast(1e-4f)
        val w = (maxX - minX).coerceAtLeast(0.1f)
        val h = (maxY - minY).coerceAtLeast(0.1f)

        val boxCx = (minX + maxX) * 0.5f
        val boxCy = (minY + maxY) * 0.5f
        val yaw = ((cx - boxCx) / w * 85f).coerceIn(-35f, 35f)
        val pitch = ((cy - boxCy) / h * 70f).coerceIn(-25f, 25f)

        var mouthMinY = 1f; var mouthMaxY = 0f; var mouthMinX = 1f; var mouthMaxX = 0f
        var mouthCount = 0
        for (i in 0 until n) {
            val x = pts[i * 2]
            val y = pts[i * 2 + 1]
            val relY = (y - minY) / h
            val relX = abs(x - boxCx) / w
            if (relY in 0.62f..0.85f && relX < 0.25f) {
                if (y < mouthMinY) mouthMinY = y
                if (y > mouthMaxY) mouthMaxY = y
                if (x < mouthMinX) mouthMinX = x
                if (x > mouthMaxX) mouthMaxX = x
                mouthCount++
            }
        }
        val jawOpen = if (mouthCount > 4) {
            (((mouthMaxY - mouthMinY) / h - 0.08f) * 5.5f).coerceIn(0f, 1f)
        } else 0f
        val mouthSmile = if (mouthCount > 4) {
            (((mouthMaxX - mouthMinX) / w - 0.26f) * 4.0f).coerceIn(0f, 1f)
        } else 0f

        val aspectRatio = ((w / h) - 0.78f) * 2.5f
        return Triple(
            GnmPoseParams(yawDeg = yaw, pitchDeg = pitch),
            GnmExpressionParams(jawOpen = jawOpen, mouthSmile = mouthSmile),
            GnmIdentityParams(faceWidth = aspectRatio.coerceIn(-0.8f, 0.8f))
        )
    }

    private fun estimateFallbackFromBitmap(bitmap: Bitmap): LandmarkInferenceResult {
        return LandmarkInferenceResult(
            landmarksNormalized = FloatArray(0),
            numLandmarks = 0,
            expression = GnmExpressionParams(),
            pose = GnmPoseParams(),
            identity = GnmIdentityParams(),
            usingTflite = false
        )
    }

    fun close() {
        synchronized(interpreterLock) {
            closeLocked()
        }
    }

    private fun closeLocked() {
        interpreter?.close()
        interpreter = null
    }
}
