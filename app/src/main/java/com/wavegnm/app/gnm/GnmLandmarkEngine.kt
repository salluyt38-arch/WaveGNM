package com.wavegnm.app.gnm

import android.graphics.Bitmap
import android.graphics.Color
import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmIdentityParams
import com.wavegnm.app.model.GnmPoseParams
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

data class LandmarkInferenceResult(
    val landmarksNormalized: FloatArray, // N * 2 in [0..1]
    val numLandmarks: Int,
    val expression: GnmExpressionParams,
    val pose: GnmPoseParams,
    val identity: GnmIdentityParams,
    val usingTflite: Boolean
)

/**
 * Runs google/GNM GLR (edge_xxs, 448x448 -> 729 dense 2D landmarks) via LiteRT/TFLite,
 * and maps dense facial/intraoral landmarks into disentangled GNM Expression, Pose & Identity.
 */
class GnmLandmarkEngine {

    companion object {
        const val INPUT_SIZE = 448
    }

    private var interpreter: Interpreter? = null
    private var inputDataType: DataType = DataType.UINT8

    fun loadModel(modelFile: File): Boolean {
        return try {
            close()
            val options = Interpreter.Options().apply {
                setNumThreads(4)
            }
            val interp = Interpreter(modelFile, options)
            inputDataType = interp.getInputTensor(0).dataType()
            interpreter = interp
            true
        } catch (_: Exception) {
            interpreter = null
            false
        }
    }

    fun isLoaded(): Boolean = interpreter != null

    fun infer(bitmap: Bitmap): LandmarkInferenceResult {
        val interp = interpreter
        if (interp == null) {
            return estimateFallbackFromBitmap(bitmap)
        }

        val scaled = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        val inputBuf = bitmapToBuffer(scaled, inputDataType)

        val outputCount = interp.outputTensorCount
        val outputs = HashMap<Int, Any>(outputCount)
        var coordsTensorIdx = 0
        var coordsShape = intArrayOf(1, 729, 2)

        for (i in 0 until outputCount) {
            val tensor = interp.getOutputTensor(i)
            val shape = tensor.shape()
            val totalElems = shape.fold(1) { acc, v -> acc * v }
            val buf = FloatArray(totalElems)
            outputs[i] = when (shape.size) {
                3 -> Array(shape[0]) { Array(shape[1]) { FloatArray(shape[2]) } }
                2 -> Array(shape[0]) { FloatArray(shape[1]) }
                else -> buf
            }
            if (shape.size >= 2 && shape[shape.size - 1] == 2 && shape[shape.size - 2] >= 100) {
                coordsTensorIdx = i
                coordsShape = shape
            }
        }

        interp.runForMultipleInputsOutputs(arrayOf(inputBuf), outputs)

        val rawCoords = flattenOutputToFloatArray(outputs[coordsTensorIdx]!!)
        val numPts = coordsShape[coordsShape.size - 2]
        val normalized = FloatArray(numPts * 2)
        for (i in 0 until numPts * 2) {
            // Normalize pixel [0..448] or [0..1] safely to [0..1]
            val v = rawCoords[i]
            normalized[i] = if (v > 1.5f) (v / INPUT_SIZE.toFloat()).coerceIn(0f, 1f) else v.coerceIn(0f, 1f)
        }

        val (pose, exp, id) = landmarksToGnmParams(normalized, numPts)
        return LandmarkInferenceResult(
            landmarksNormalized = normalized,
            numLandmarks = numPts,
            expression = exp,
            pose = pose,
            identity = id,
            usingTflite = true
        )
    }

    private fun bitmapToBuffer(bitmap: Bitmap, dataType: DataType): ByteBuffer {
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        bitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        val isFloat = dataType == DataType.FLOAT32
        val buf = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * if (isFloat) 4 else 1)
            .order(ByteOrder.nativeOrder())

        for (px in pixels) {
            val r = Color.red(px)
            val g = Color.green(px)
            val b = Color.blue(px)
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

    /**
     * Extracts GNM Pose, Expression, and Identity estimates from dense 2D landmarks.
     * Uses spatial bounding & facial region heuristics across the normalized [0..1] point cloud.
     */
    private fun landmarksToGnmParams(
        pts: FloatArray,
        n: Int
    ): Triple<GnmPoseParams, GnmExpressionParams, GnmIdentityParams> {
        var minX = 1f; var maxX = 0f; var minY = 1f; var maxY = 0f
        var sumX = 0f; var sumY = 0f
        for (i in 0 until n) {
            val x = pts[i * 2]
            val y = pts[i * 2 + 1]
            if (x < minX) minX = x; if (x > maxX) maxX = x
            if (y < minY) minY = y; if (y > maxY) maxY = y
            sumX += x; sumY += y
        }
        val cx = sumX / n.coerceAtLeast(1)
        val cy = sumY / n.coerceAtLeast(1)
        val w = (maxX - minX).coerceAtLeast(0.1f)
        val h = (maxY - minY).coerceAtLeast(0.1f)

        // Approximate yaw/pitch from centroid shift relative to bounding box center
        val boxCx = (minX + maxX) * 0.5f
        val boxCy = (minY + maxY) * 0.5f
        val yaw = ((cx - boxCx) / w * 85f).coerceIn(-35f, 35f)
        val pitch = ((cy - boxCy) / h * 70f).coerceIn(-25f, 25f)

        // Measure mouth region vertical spread (lower third of face box)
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
        val pose = GnmPoseParams(yawDeg = yaw, pitchDeg = pitch)
        val exp = GnmExpressionParams(jawOpen = jawOpen, mouthSmile = mouthSmile)
        val id = GnmIdentityParams(faceWidth = aspectRatio.coerceIn(-0.8f, 0.8f))
        return Triple(pose, exp, id)
    }

    /**
     * Lightweight preview estimator when the 33 MB TFLite checkpoint hasn't been downloaded yet.
     */
    private fun estimateFallbackFromBitmap(bitmap: Bitmap): LandmarkInferenceResult {
        val sample = Bitmap.createScaledBitmap(bitmap, 32, 32, true)
        var sumBright = 0f
        for (y in 8 until 24) {
            for (x in 8 until 24) {
                val p = sample.getPixel(x, y)
                sumBright += (Color.red(p) + Color.green(p) + Color.blue(p)) / (3f * 255f)
            }
        }
        val avg = sumBright / 256f
        return LandmarkInferenceResult(
            landmarksNormalized = FloatArray(0),
            numLandmarks = 0,
            expression = GnmExpressionParams(jawOpen = (avg * 0.25f).coerceIn(0f, 0.4f)),
            pose = GnmPoseParams(),
            identity = GnmIdentityParams(),
            usingTflite = false
        )
    }

    fun close() {
        interpreter?.close()
        interpreter = null
    }
}
