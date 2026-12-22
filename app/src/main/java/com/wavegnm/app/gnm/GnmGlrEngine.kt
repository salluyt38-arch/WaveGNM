package com.wavegnm.app.gnm

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.PointF
import android.graphics.Rect
import android.media.FaceDetector
import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmHeadState
import com.wavegnm.app.model.GnmIdentityParams
import com.wavegnm.app.model.GnmPoseParams
import com.wavegnm.app.model.RenderMode
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.min

data class GlrResult(
    val headState: GnmHeadState,
    val landmarksNormalized: FloatArray,
    val numLandmarks: Int,
    val faceDetected: Boolean
)

/**
 * Thread-safe google/GNM GLR (edge_xxs, 448x448 -> 729 dense facial + intraoral landmarks)
 * using Android's built-in FaceDetector for ROI framing and LiteRT Interpreter.
 * Extracts pose (yaw/pitch/roll), expressions (jawOpen/smile/funnel/browRaise),
 * identity proportions (faceWidth/jawWidth), skin tone RGB, and all 729 normalized landmarks.
 */
class GnmGlrEngine {

    companion object {
        const val INPUT_SIZE = 448
        private const val DETECT_MAX_DIM = 240
    }

    private val interpreterLock = Any()
    private var interpreter: Interpreter? = null
    private var inputDataType: DataType = DataType.UINT8
    private var coordsKeyHint = "coordinates"
    private var variancesKeyHint = "variances"
    private var coordsTensorIdx = 0
    private var variancesTensorIdx = -1

    private val pixelBuffer = IntArray(INPUT_SIZE * INPUT_SIZE)
    private var inputByteBuffer: ByteBuffer? = null

    fun loadModel(modelFile: File, metadataFile: File? = null): Boolean {
        synchronized(interpreterLock) {
            return try {
                closeLocked()
                parseMetadata(metadataFile)
                val options = Interpreter.Options().apply { setNumThreads(4) }
                val interp = Interpreter(modelFile, options)
                inputDataType = interp.getInputTensor(0).dataType()
                val bytesPerChannel = if (inputDataType == DataType.FLOAT32) 4 else 1
                inputByteBuffer = ByteBuffer.allocateDirect(
                    INPUT_SIZE * INPUT_SIZE * 3 * bytesPerChannel
                ).order(ByteOrder.nativeOrder())
                resolveOutputTensorIndices(interp)
                interpreter = interp
                true
            } catch (_: Throwable) {
                interpreter = null
                false
            }
        }
    }

    fun isLoaded(): Boolean = synchronized(interpreterLock) { interpreter != null }

    fun infer(rawBitmap: Bitmap, renderMode: RenderMode): GlrResult? {
        val soft = ensureSoftwareBitmap(rawBitmap)
        val shouldRecycle = soft !== rawBitmap
        try {
            val (roi, foundFace) = detectFaceRoi(soft)
            val skinRgb = sampleSkinTone(soft, roi)

            synchronized(interpreterLock) {
                val interp = interpreter ?: return null
                val cropped = Bitmap.createBitmap(soft, roi.left, roi.top, roi.width(), roi.height())
                val scaled = Bitmap.createScaledBitmap(cropped, INPUT_SIZE, INPUT_SIZE, true)
                if (cropped !== scaled) cropped.recycle()
                val inputBuf = bitmapToBuffer(scaled)
                scaled.recycle()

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

                val imgW = soft.width.toFloat().coerceAtLeast(1f)
                val imgH = soft.height.toFloat().coerceAtLeast(1f)
                val roiLeftN = roi.left / imgW
                val roiTopN = roi.top / imgH
                val roiWN = roi.width() / imgW
                val roiHN = roi.height() / imgH

                val fullPts = FloatArray(numPts * 2)
                for (i in 0 until numPts) {
                    val rxRaw = rawCoords[i * 2]
                    val ryRaw = rawCoords[i * 2 + 1]
                    val rx = if (rxRaw > 1.5f) rxRaw / INPUT_SIZE else rxRaw
                    val ry = if (ryRaw > 1.5f) ryRaw / INPUT_SIZE else ryRaw
                    fullPts[i * 2] = (roiLeftN + rx * roiWN).coerceIn(0f, 1f)
                    fullPts[i * 2 + 1] = (roiTopN + ry * roiHN).coerceIn(0f, 1f)
                }

                val state = landmarksToGnmState(fullPts, rawVars, numPts, renderMode, skinRgb)
                return GlrResult(state, fullPts, numPts, foundFace)
            }
        } catch (_: Throwable) {
            return null
        } finally {
            if (shouldRecycle) soft.recycle()
        }
    }

    private fun sampleSkinTone(bitmap: Bitmap, roi: Rect): FloatArray {
        val cx = roi.centerX().coerceIn(0, bitmap.width - 1)
        val cy = (roi.top + (roi.height() * 0.45f).toInt()).coerceIn(0, bitmap.height - 1)
        var rSum = 0f; var gSum = 0f; var bSum = 0f; var cnt = 0
        for (dy in -4..4 step 4) {
            for (dx in -4..4 step 4) {
                val px = bitmap.getPixel((cx + dx).coerceIn(0, bitmap.width - 1), (cy + dy).coerceIn(0, bitmap.height - 1))
                rSum += Color.red(px) / 255f
                gSum += Color.green(px) / 255f
                bSum += Color.blue(px) / 255f
                cnt++
            }
        }
        val d = cnt.coerceAtLeast(1).toFloat()
        return floatArrayOf(
            (rSum / d).coerceIn(0.25f, 0.96f),
            (gSum / d).coerceIn(0.18f, 0.85f),
            (bSum / d).coerceIn(0.15f, 0.78f)
        )
    }

    private fun parseMetadata(metadataFile: File?) {
        coordsKeyHint = "coordinates"
        variancesKeyHint = "variances"
        if (metadataFile == null || !metadataFile.exists()) return
        try {
            val rawStr = JSONObject(metadataFile.readText()).toString()
            Regex("\"coordinates_key\"\\s*:\\s*\"([^\"]+)\"").find(rawStr)?.let { coordsKeyHint = it.groupValues[1] }
            Regex("\"variances_key\"\\s*:\\s*\"([^\"]+)\"").find(rawStr)?.let { variancesKeyHint = it.groupValues[1] }
        } catch (_: Throwable) {}
    }

    private fun resolveOutputTensorIndices(interp: Interpreter) {
        coordsTensorIdx = 0
        variancesTensorIdx = -1
        val candidates = ArrayList<Int>()
        for (i in 0 until interp.outputTensorCount) {
            val t = interp.getOutputTensor(i)
            val name = t.name().lowercase()
            val shape = t.shape()
            val isPts = shape.size >= 2 && shape[shape.size - 1] >= 1 && shape[shape.size - 2] >= 100
            if (name.contains(coordsKeyHint.lowercase()) || name.contains("coord") || name.contains("landmark")) {
                coordsTensorIdx = i
            } else if (name.contains(variancesKeyHint.lowercase()) || name.contains("var") || name.contains("sigma")) {
                variancesTensorIdx = i
            } else if (isPts && shape[shape.size - 1] == 2) {
                candidates.add(i)
            }
        }
        if (variancesTensorIdx == -1 && candidates.isNotEmpty()) {
            coordsTensorIdx = candidates.first()
            if (candidates.size > 1) variancesTensorIdx = candidates[1]
        }
    }

    private fun detectFaceRoi(bitmap: Bitmap): Pair<Rect, Boolean> {
        val w = bitmap.width; val h = bitmap.height
        val scale = (DETECT_MAX_DIM.toFloat() / maxOf(w, h).coerceAtLeast(1)).coerceAtMost(1f)
        val dw = ((w * scale).toInt() and 0xFFFE).coerceAtLeast(16)
        val dh = (h * scale).toInt().coerceAtLeast(16)
        val rgb565 = Bitmap.createBitmap(dw, dh, Bitmap.Config.RGB_565)
        try {
            Canvas(rgb565).drawBitmap(bitmap, null, Rect(0, 0, dw, dh), null)
            val faces = arrayOfNulls<FaceDetector.Face>(1)
            val found = FaceDetector(dw, dh, 1).findFaces(rgb565, faces)
            val face = if (found > 0) faces[0] else null
            if (face != null) {
                val mid = PointF()
                face.getMidPoint(mid)
                val eyeDist = face.eyesDistance() / scale
                val cx = mid.x / scale; val cy = mid.y / scale
                val side = (eyeDist * 3.4f).coerceIn(min(w, h) * 0.28f, min(w, h).toFloat()).toInt()
                val left = (cx - side / 2f).toInt().coerceIn(0, (w - side).coerceAtLeast(0))
                val top = (cy - side * 0.42f).toInt().coerceIn(0, (h - side).coerceAtLeast(0))
                return Rect(left, top, (left + side).coerceAtMost(w), (top + side).coerceAtMost(h)) to true
            }
        } catch (_: Throwable) {
        } finally {
            rgb565.recycle()
        }
        val side = min(w, h)
        return Rect((w - side) / 2, (h - side) / 2, (w + side) / 2, (h + side) / 2) to false
    }

    private fun landmarksToGnmState(
        pts: FloatArray,
        variances: FloatArray?,
        n: Int,
        renderMode: RenderMode,
        skinRgb: FloatArray
    ): GnmHeadState {
        var minX = 1f; var maxX = 0f; var minY = 1f; var maxY = 0f
        var sumX = 0f; var sumY = 0f; var sumW = 0f
        for (i in 0 until n) {
            val x = pts[i * 2]; val y = pts[i * 2 + 1]
            val w = if (variances != null && i < variances.size) (1f / (1f + abs(variances[i]) * 10f)).coerceIn(0.1f, 1f) else 1f
            if (x < minX) minX = x; if (x > maxX) maxX = x
            if (y < minY) minY = y; if (y > maxY) maxY = y
            sumX += x * w; sumY += y * w; sumW += w
        }
        val w = (maxX - minX).coerceAtLeast(0.1f)
        val h = (maxY - minY).coerceAtLeast(0.1f)
        val boxCx = (minX + maxX) * 0.5f; val boxCy = (minY + maxY) * 0.5f
        val cx = sumX / sumW.coerceAtLeast(1e-4f); val cy = sumY / sumW.coerceAtLeast(1e-4f)

        var mouthMinY = 1f; var mouthMaxY = 0f; var mouthMinX = 1f; var mouthMaxX = 0f; var mouthCount = 0
        var browMinY = 1f; var browCount = 0
        var jawMinX = 1f; var jawMaxX = 0f; var jawCount = 0
        var leX = 0f; var leY = 0f; var leC = 0
        var reX = 0f; var reY = 0f; var reC = 0

        for (i in 0 until n) {
            val x = pts[i * 2]; val y = pts[i * 2 + 1]
            val relY = (y - minY) / h; val relX = abs(x - boxCx) / w
            if (relY in 0.62f..0.85f && relX < 0.25f) {
                if (y < mouthMinY) mouthMinY = y; if (y > mouthMaxY) mouthMaxY = y
                if (x < mouthMinX) mouthMinX = x; if (x > mouthMaxX) mouthMaxX = x
                mouthCount++
            } else if (relY in 0.22f..0.35f && relX in 0.10f..0.35f) {
                if (y < browMinY) browMinY = y
                browCount++
            } else if (relY in 0.34f..0.48f && relX in 0.12f..0.35f) {
                if (x < boxCx) { leX += x; leY += y; leC++ } else { reX += x; reY += y; reC++ }
            }
            if (relY > 0.72f) {
                if (x < jawMinX) jawMinX = x; if (x > jawMaxX) jawMaxX = x
                jawCount++
            }
        }
        val jawOpen = if (mouthCount > 4) (((mouthMaxY - mouthMinY) / h - 0.08f) * 5.5f).coerceIn(0f, 1f) else 0f
        val mouthW = if (mouthCount > 4) (mouthMaxX - mouthMinX) / w else 0.26f
        val mouthSmile = ((mouthW - 0.26f) * 4.0f).coerceIn(0f, 1f)
        val mouthFunnel = ((0.22f - mouthW) * 5.0f).coerceIn(0f, 0.8f)
        val browRaise = if (browCount > 4) ((0.30f - (browMinY - minY) / h) * 8.0f).coerceIn(-0.5f, 1.0f) else 0f

        val roll = if (leC > 2 && reC > 2) {
            val dx = (reX / reC) - (leX / leC)
            val dy = (reY / reC) - (leY / leC)
            Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat().coerceIn(-30f, 30f)
        } else 0f

        val yaw = ((cx - boxCx) / w * 85f).coerceIn(-35f, 35f)
        val pitch = ((cy - boxCy) / h * 70f).coerceIn(-25f, 25f)
        val faceWidth = (((w / h) - 0.78f) * 2.5f).coerceIn(-0.8f, 0.8f)
        val jawWidth = if (jawCount > 4) ((((jawMaxX - jawMinX) / w) - 0.68f) * 2.5f).coerceIn(-0.8f, 0.8f) else 0f

        return GnmHeadState(
            identity = GnmIdentityParams(faceWidth = faceWidth, jawWidth = jawWidth),
            expression = GnmExpressionParams(
                jawOpen = jawOpen, mouthSmile = mouthSmile, mouthFunnel = mouthFunnel, browRaise = browRaise
            ),
            pose = GnmPoseParams(yawDeg = yaw, pitchDeg = pitch, rollDeg = roll),
            renderMode = renderMode,
            skinR = skinRgb[0], skinG = skinRgb[1], skinB = skinRgb[2]
        )
    }

    private fun ensureSoftwareBitmap(bitmap: Bitmap): Bitmap =
        if (bitmap.config == Bitmap.Config.HARDWARE || bitmap.config != Bitmap.Config.ARGB_8888) {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        } else bitmap

    private fun bitmapToBuffer(bitmap: Bitmap): ByteBuffer {
        bitmap.getPixels(pixelBuffer, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        val buf = inputByteBuffer!!
        buf.clear()
        val isFloat = inputDataType == DataType.FLOAT32
        for (px in pixelBuffer) {
            val r = (px shr 16) and 0xFF; val g = (px shr 8) and 0xFF; val b = px and 0xFF
            if (isFloat) { buf.putFloat(r / 255f); buf.putFloat(g / 255f); buf.putFloat(b / 255f) }
            else { buf.put(r.toByte()); buf.put(g.toByte()); buf.put(b.toByte()) }
        }
        buf.rewind()
        return buf
    }

    @Suppress("UNCHECKED_CAST")
    private fun flattenOutputToFloatArray(out: Any): FloatArray = when (out) {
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

    fun close() {
        synchronized(interpreterLock) { closeLocked() }
    }

    private fun closeLocked() {
        interpreter?.close()
        interpreter = null
    }
}
