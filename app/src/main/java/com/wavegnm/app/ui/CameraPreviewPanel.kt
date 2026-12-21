package com.wavegnm.app.ui

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.wavegnm.app.gnm.LandmarkInferenceResult
import java.util.concurrent.Executors

@Composable
fun CameraPreviewWithLandmarks(
    modifier: Modifier = Modifier,
    lastInference: LandmarkInferenceResult?,
    onFrameBitmap: (Bitmap) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val executor = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(Unit) {
        onDispose {
            executor.shutdown()
        }
    }

    Box(modifier = modifier) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }
                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                cameraProviderFuture.addListener({
                    val cameraProvider = cameraProviderFuture.get()
                    val preview = Preview.Builder().build().also {
                        it.surfaceProvider = previewView.surfaceProvider
                    }
                    val analysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build()

                    var lastRunMs = 0L
                    analysis.setAnalyzer(executor) { imageProxy ->
                        val now = System.currentTimeMillis()
                        if (now - lastRunMs >= 66L) { // ~15 FPS inference for smooth battery & thermal
                            lastRunMs = now
                            val rawBmp = imageProxy.toBitmap()
                            val rot = imageProxy.imageInfo.rotationDegrees.toFloat()
                            val matrix = Matrix().apply {
                                postRotate(rot)
                                postScale(-1f, 1f) // mirror front camera
                            }
                            val oriented = Bitmap.createBitmap(
                                rawBmp, 0, 0, rawBmp.width, rawBmp.height, matrix, true
                            )
                            onFrameBitmap(oriented)
                        }
                        imageProxy.close()
                    }

                    try {
                        cameraProvider.unbindAll()
                        cameraProvider.bindToLifecycle(
                            lifecycleOwner,
                            CameraSelector.DEFAULT_FRONT_CAMERA,
                            preview,
                            analysis
                        )
                    } catch (_: Exception) {
                    }
                }, ContextCompat.getMainExecutor(ctx))
                previewView
            }
        )

        if (lastInference != null && lastInference.numLandmarks > 0) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val pts = lastInference.landmarksNormalized
                val n = lastInference.numLandmarks
                for (i in 0 until n) {
                    val x = pts[i * 2] * size.width
                    val y = pts[i * 2 + 1] * size.height
                    drawCircle(
                        color = Color(0xFF4CC9F0),
                        radius = 2.5f,
                        center = Offset(x, y)
                    )
                }
            }
        }
    }
}
