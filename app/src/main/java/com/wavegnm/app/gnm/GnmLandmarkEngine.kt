package com.wavegnm.app.gnm

import android.graphics.Bitmap
import android.graphics.Rect
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmIdentityParams
import com.wavegnm.app.model.GnmPoseParams
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class LandmarkInferenceResult(
    val landmarksNormalized: FloatArray, // N * 2 in [0..1] full-image space
    val numLandmarks: Int,
    val expression: GnmExpressionParams,
    val pose: GnmPoseParams,
    val identity: GnmIdentityParams,
    val usingTflite: Boolean,
    val faceDetected: Boolean = false
)

/**
 * Combines Google ML Kit Face Detection (exact Face ROI + yaw/pitch/roll + eye blink + smile)
 * with google/GNM GLR edge_xxs TFLite (448x448 -> 729 dense facial + intraoral landmarks).
 */
class GnmLandmarkEngine {

    companion object {
        const val INPUT_SIZE = 448
    }

    @Volatile
    private var faceDetector: com.google.mlkit.vision.face.FaceDetector? = null
    private var detectorInitAttempted = false

    private fun getOrCreateFaceDetector(): com.google.mlkit.vision.face.FaceDetector? {
        if (faceDetector != null) return faceDetector
        if (detectorInitAttempted) return null
        detectorInitAttempted = true
        return try {
            FaceDetection.getClient(
                FaceDetectorOptions.Builder()
                    .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                    .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                    .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                    .setMinFaceSize(0.15f)
                    .build()
            ).also { faceDetector = it }
        } catch (_: Throwable) {
            null
        }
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
            val rawStr = JSONObject(metadataFile.readText()).toString()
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
        val candidates = ArrayList<Int>()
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
                candidates.add(i)
            }
        }
        if (variancesTensorIdx == -1 && candidates.isNotEmpty()) {
            coordsTensorIdx = candidates.first()
            if (candidates.size > 1) variancesTensorIdx = candidates[1]
        }
    }

    fun isLoaded(): Boolean = synchronized(interpreterLock) { interpreter != null }

    fun infer(rawBitmap: Bitmap): LandmarkInferenceResult {
        val softBitmap = ensureSoftwareBitmap(rawBitmap)
        val shouldRecycleSoft = softBitmap !== rawBitmap
        try {
            val mlFace = detectPrimaryFace(softBitmap)
            val roi = computeFaceRoi(softBitmap, mlFace)

            synchronized(interpreterLock) {
                val interp = interpreter
                if (interp == null) {
                    return mlKitOnlyResult(softBitmap, mlFace)
                }

                val cropped = Bitmap.createBitmap(
                    softBitmap, roi.left, roi.top, roi.width(), roi.height()
                )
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

                val (pose, exp, id) = combineGnmAndMlKit(
                    fullImageNormalized, rawVars, numPts, mlFace
                )
                return LandmarkInferenceResult(
                    landmarksNormalized = fullImageNormalized,
                    numLandmarks = numPts,
                    expression = exp,
                    pose = pose,
                    identity = id,
                    usingTflite = true,
                    faceDetected = mlFace != null
                )
            }
        } finally {
            if (shouldRecycleSoft) softBitmap.recycle()
        }
    }

    private fun detectPrimaryFace(bitmap: Bitmap): Face? {
        val detector = getOrCreateFaceDetector() ?: return null
        return try {
            val image = InputImage.fromBitmap(bitmap, 0)
            val faces = Tasks.await(detector.process(image), 250, TimeUnit.MILLISECONDS)
            faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
        } catch (_: Throwable) {
            null
        }
    }

    private fun computeFaceRoi(bitmap: Bitmap, face: Face?): Rect {
        val w = bitmap.width
        val h = bitmap.height
        if (face == null) {
            val side = min(w, h)
            val left = (w - side) / 2
            val top = (h - side) / 2
            return Rect(left, top, left + side, top + side)
        }
        val box = face.boundingBox
        val cx = box.exactCenterX()
        val cy = box.exactCenterY()
        val side = (max(box.width(), box.height()) * 1.40f)
            .coerceIn(min(w, h) * 0.25f, min(w, h).toFloat())
            .toInt()
        val left = (cx - side / 2f).toInt().coerceIn(0, (w - side).coerceAtLeast(0))
        val top = (cy - side / 2f).toInt().coerceIn(0, (h - side).coerceAtLeast(0))
        return Rect(left, top, (left + side).coerceAtMost(w), (top + side).coerceAtMost(h))
    }

    private fun mlKitOnlyResult(bitmap: Bitmap, face: Face?): LandmarkInferenceResult {
        if (face == null) {
            return LandmarkInferenceResult(
                landmarksNormalized = FloatArray(0),
                numLandmarks = 0,
                expression = GnmExpressionParams(),
                pose = GnmPoseParams(),
                identity = GnmIdentityParams(),
                usingTflite = false,
                faceDetected = false
            )
        }
        val blinkL = (1f - (face.leftEyeOpenProbability ?: 1f)).coerceIn(0f, 1f)
        val blinkR = (1f - (face.rightEyeOpenProbability ?: 1f)).coerceIn(0f, 1f)
        val smile = (face.smilingProbability ?: 0f).coerceIn(0f, 1f)
        val box = face.boundingBox
        val aspect = ((box.width().toFloat() / box.height().coerceAtLeast(1)) - 0.85f) * 2.0f

        // Extract ML Kit sparse landmarks if available for overlay
        val ptsList = ArrayList<Float>()
        val w = bitmap.width.toFloat().coerceAtLeast(1f)
        val h = bitmap.height.toFloat().coerceAtLeast(1f)
        face.allLandmarks.forEach { lm ->
            ptsList.add((lm.position.x / w).coerceIn(0f, 1f))
            ptsList.add((lm.position.y / h).coerceIn(0f, 1f))
        }

        // Estimate mouth openness from mouth bottom vs nose base
        val mouthBot = face.getLandmark(FaceLandmark.MOUTH_BOTTOM)?.position
        val noseBase = face.getLandmark(FaceLandmark.NOSE_BASE)?.position
        val jawOpen = if (mouthBot != null && noseBase != null) {
            (((mouthBot.y - noseBase.y) / box.height().coerceAtLeast(1)) - 0.22f) * 4.5f
        } else 0f

        return LandmarkInferenceResult(
            landmarksNormalized = ptsList.toFloatArray(),
            numLandmarks = ptsList.size / 2,
            expression = GnmExpressionParams(
                jawOpen = jawOpen.coerceIn(0f, 1f),
                mouthSmile = smile,
                eyeBlinkLeft = blinkL,
                eyeBlinkRight = blinkR
            ),
            pose = GnmPoseParams(
                yawDeg = face.headEulerAngleY.coerceIn(-40f, 40f),
                pitchDeg = face.headEulerAngleX.coerceIn(-30f, 30f),
                rollDeg = face.headEulerAngleZ.coerceIn(-30f, 30f)
            ),
            identity = GnmIdentityParams(faceWidth = aspect.coerceIn(-0.8f, 0.8f)),
            usingTflite = false,
            faceDetected = true
        )
    }

    private fun combineGnmAndMlKit(
        pts: FloatArray,
        variances: FloatArray?,
        n: Int,
        face: Face?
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
        val w = (maxX - minX).coerceAtLeast(0.1f)
        val h = (maxY - minY).coerceAtLeast(0.1f)
        val boxCx = (minX + maxX) * 0.5f
        val boxCy = (minY + maxY) * 0.5f
        val cx = sumX / sumW.coerceAtLeast(1e-4f)
        val cy = sumY / sumW.coerceAtLeast(1e-4f)

        // Mouth & Brow ratios from dense 729-point GNM cloud
        var mouthMinY = 1f; var mouthMaxY = 0f; var mouthMinX = 1f; var mouthMaxX = 0f
        var mouthCount = 0
        var browMinY = 1f; var browCount = 0
        for (i in 0 until n) {
            val x = pts[i * 2]
            val y = pts[i * 2 + 1]
            val relY = (y - minY) / h
            val relX = abs(x - boxCx) / w
            if (relY in 0.62f..0.85f && relX < 0.25f) {
                if (y < mouthMinY) mouthMinY = y; if (y > mouthMaxY) mouthMaxY = y
                if (x < mouthMinX) mouthMinX = x; if (x > mouthMaxX) mouthMaxX = x
                mouthCount++
            } else if (relY in 0.22f..0.35f && relX in 0.10f..0.35f) {
                if (y < browMinY) browMinY = y
                browCount++
            }
        }
        val jawOpen = if (mouthCount > 4) {
            (((mouthMaxY - mouthMinY) / h - 0.08f) * 5.5f).coerceIn(0f, 1f)
        } else 0f
        val glrSmile = if (mouthCount > 4) {
            (((mouthMaxX - mouthMinX) / w - 0.26f) * 4.0f).coerceIn(0f, 1f)
        } else 0f
        val browRaise = if (browCount > 4) {
            ((0.30f - (browMinY - minY) / h) * 8.0f).coerceIn(-0.5f, 1.0f)
        } else 0f

        val yaw = face?.headEulerAngleY?.coerceIn(-40f, 40f)
            ?: ((cx - boxCx) / w * 85f).coerceIn(-35f, 35f)
        val pitch = face?.headEulerAngleX?.coerceIn(-30f, 30f)
            ?: ((cy - boxCy) / h * 70f).coerceIn(-25f, 25f)
        val roll = face?.headEulerAngleZ?.coerceIn(-30f, 30f) ?: 0f

        val blinkL = face?.leftEyeOpenProbability?.let { (1f - it).coerceIn(0f, 1f) } ?: 0f
        val blinkR = face?.rightEyeOpenProbability?.let { (1f - it).coerceIn(0f, 1f) } ?: 0f
        val mlSmile = face?.smilingProbability?.coerceIn(0f, 1f) ?: glrSmile
        val smile = (glrSmile * 0.5f + mlSmile * 0.5f).coerceIn(0f, 1f)

        val aspectRatio = ((w / h) - 0.78f) * 2.5f
        return Triple(
            GnmPoseParams(yawDeg = yaw, pitchDeg = pitch, rollDeg = roll),
            GnmExpressionParams(
                jawOpen = jawOpen,
                mouthSmile = smile,
                browRaise = browRaise,
                eyeBlinkLeft = blinkL,
                eyeBlinkRight = blinkR
            ),
            GnmIdentityParams(faceWidth = aspectRatio.coerceIn(-0.8f, 0.8f))
        )
    }

    private fun ensureSoftwareBitmap(bitmap: Bitmap): Bitmap {
        return if (bitmap.config == Bitmap.Config.HARDWARE || bitmap.config != Bitmap.Config.ARGB_8888) {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        } else {
            bitmap
        }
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
                buf.putFloat(r / 255f); buf.putFloat(g / 255f); buf.putFloat(b / 255f)
            } else {
                buf.put(r.toByte()); buf.put(g.toByte()); buf.put(b.toByte())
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

    fun close() {
        synchronized(interpreterLock) { closeLocked() }
        try {
            faceDetector?.close()
        } catch (_: Throwable) {
        }
        faceDetector = null
    }

    private fun closeLocked() {
        interpreter?.close()
        interpreter = null
    }
}
