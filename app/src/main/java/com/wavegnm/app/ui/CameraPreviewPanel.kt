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
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Cameraswitch
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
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
    var cameraError by remember { mutableStateOf<String?>(null) }
    var useFrontCamera by remember { mutableStateOf(true) }
    var previewViewRef by remember { mutableStateOf<PreviewView?>(null) }
    var frameAspectRatio by remember { mutableStateOf(0.75f) } // width / height

    DisposableEffect(Unit) {
        onDispose { executor.shutdown() }
    }

    LaunchedEffect(useFrontCamera, previewViewRef) {
        val pv = previewViewRef ?: return@LaunchedEffect
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        cameraProviderFuture.addListener({
            try {
                val cameraProvider = cameraProviderFuture.get()
                val preview = Preview.Builder().build().also {
                    it.surfaceProvider = pv.surfaceProvider
                }
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()

                var lastRunMs = 0L
                analysis.setAnalyzer(executor) { imageProxy ->
                    val now = System.currentTimeMillis()
                    if (now - lastRunMs >= 66L) {
                        lastRunMs = now
                        val rawBmp = imageProxy.toBitmap()
                        val rot = imageProxy.imageInfo.rotationDegrees.toFloat()
                        val matrix = Matrix().apply {
                            postRotate(rot)
                            if (useFrontCamera) postScale(-1f, 1f)
                        }
                        val oriented = Bitmap.createBitmap(
                            rawBmp, 0, 0, rawBmp.width, rawBmp.height, matrix, true
                        )
                        if (rawBmp !== oriented) rawBmp.recycle()
                        frameAspectRatio = oriented.width.toFloat() / oriented.height.coerceAtLeast(1)
                        try {
                            onFrameBitmap(oriented)
                        } finally {
                            oriented.recycle()
                        }
                    }
                    imageProxy.close()
                }

                val hasFront = cameraProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)
                val hasBack = cameraProvider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)
                val useFront = if (useFrontCamera && hasFront) true else !hasBack
                val selector = if (useFront && hasFront) {
                    CameraSelector.DEFAULT_FRONT_CAMERA
                } else if (hasBack) {
                    CameraSelector.DEFAULT_BACK_CAMERA
                } else {
                    throw IllegalStateException("No camera hardware found on this device.")
                }
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(lifecycleOwner, selector, preview, analysis)
                cameraError = null
            } catch (e: Exception) {
                cameraError = e.localizedMessage ?: "Camera unavailable"
            }
        }, ContextCompat.getMainExecutor(context))
    }

    Box(modifier = modifier) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                PreviewView(ctx).apply {
                    scaleType = PreviewView.ScaleType.FIT_CENTER
                    previewViewRef = this
                }
            }
        )

        if (cameraError != null) {
            Text(
                text = cameraError!!,
                color = Color(0xFFF87171),
                fontSize = 11.sp,
                modifier = Modifier.align(Alignment.Center).padding(8.dp)
            )
        }

        if (lastInference != null && lastInference.numLandmarks > 0) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                // Match FIT_CENTER letterboxed area 1:1
                val viewAspect = size.width / size.height.coerceAtLeast(1f)
                val drawW: Float
                val drawH: Float
                if (viewAspect > frameAspectRatio) {
                    drawH = size.height
                    drawW = drawH * frameAspectRatio
                } else {
                    drawW = size.width
                    drawH = drawW / frameAspectRatio.coerceAtLeast(0.1f)
                }
                val offsetX = (size.width - drawW) * 0.5f
                val offsetY = (size.height - drawH) * 0.5f

                val pts = lastInference.landmarksNormalized
                val n = lastInference.numLandmarks
                for (i in 0 until n) {
                    val x = offsetX + pts[i * 2] * drawW
                    val y = offsetY + pts[i * 2 + 1] * drawH
                    drawCircle(
                        color = Color(0xFF4CC9F0),
                        radius = 2.5f,
                        center = Offset(x, y)
                    )
                }
            }
        }

        FilledTonalIconButton(
            onClick = { useFrontCamera = !useFrontCamera },
            modifier = Modifier.align(Alignment.BottomEnd).padding(6.dp)
        ) {
            Icon(Icons.Default.Cameraswitch, contentDescription = "Switch Camera")
        }
    }
}
