package com.wavegnm.app

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.wavegnm.app.gl.GnmGlRenderer
import com.wavegnm.app.gl.GnmGlSurfaceView
import com.wavegnm.app.gnm.LandmarkInferenceResult
import com.wavegnm.app.gnm.ModelDownloadState
import com.wavegnm.app.model.RenderMode
import com.wavegnm.app.model.WaveGnmMode
import com.wavegnm.app.ui.CameraPreviewWithLandmarks

class MainActivity : ComponentActivity() {

    private val viewModel: WaveGnmViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        try {
            enableEdgeToEdge(
                statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
                navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
            )
        } catch (_: Throwable) {
        }
        setContent {
            WaveGnmTheme {
                WaveGnmScreen(viewModel)
            }
        }
    }
}

@Composable
fun WaveGnmTheme(content: @Composable () -> Unit) {
    val colors = darkColorScheme(
        primary = Color(0xFF4CC9F0),
        secondary = Color(0xFFF72585),
        background = Color(0xFF0B1020),
        surface = Color(0xFF131B33),
        onBackground = Color(0xFFF1F5F9),
        onSurface = Color(0xFFF1F5F9)
    )
    MaterialTheme(colorScheme = colors, content = content)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun WaveGnmScreen(vm: WaveGnmViewModel) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val mode by vm.mode.collectAsState()
    val headState by vm.headState.collectAsState()
    val modelState by vm.modelState.collectAsState()
    val lastInference by vm.lastInference.collectAsState()
    val reconstructPreview by vm.reconstructPreview.collectAsState()
    val reconstructStatus by vm.reconstructStatus.collectAsState()
    val isProcessingMedia by vm.isProcessingMedia.collectAsState()
    val audioWave by vm.audioWaveFrame.collectAsState()
    val isAudioRunning by vm.isAudioRunning.collectAsState()

    var showPrivacyDialog by remember { mutableStateOf(false) }

    val glRenderer = remember { GnmGlRenderer(vm.meshGenerator) }
    var glSurfaceView by remember { mutableStateOf<GnmGlSurfaceView?>(null) }

    LaunchedEffect(headState) {
        glRenderer.targetState = headState
    }

    DisposableEffect(lifecycleOwner, glSurfaceView) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> glSurfaceView?.onResume()
                Lifecycle.Event.ON_PAUSE -> glSurfaceView?.onPause()
                else -> {}
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("WaveGNM", fontWeight = FontWeight.Bold)
                        Spacer(Modifier.width(8.dp))
                        Surface(
                            color = Color(0xFF1E293B),
                            shape = RoundedCornerShape(12.dp)
                        ) {
                            Text(
                                text = if (vm.meshGenerator.isRealGnmMesh) "GNM v4 • 17.8K" else "GNM v4",
                                fontSize = 11.sp,
                                color = Color(0xFF4CC9F0),
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp)
                            )
                        }
                    }
                },
                actions = {
                    IconButton(onClick = {
                        vm.resetHeadState()
                        glRenderer.orbitYaw = 0f
                        glRenderer.orbitPitch = 5f
                        glRenderer.cameraDistance = 2.65f
                    }) {
                        Icon(Icons.Default.Refresh, contentDescription = "Reset Head")
                    }
                    IconButton(onClick = { showPrivacyDialog = true }) {
                        Icon(Icons.Default.Info, contentDescription = "Privacy & License")
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = Color(0xFF0B1020)
                )
            )
        },
        bottomBar = {
            NavigationBar(containerColor = Color(0xFF131B33)) {
                WaveGnmMode.entries.forEach { tab ->
                    val icon = when (tab) {
                        WaveGnmMode.LIVE_CAMERA -> Icons.Default.Face
                        WaveGnmMode.RECONSTRUCT -> Icons.Default.PhotoLibrary
                        WaveGnmMode.AUDIO_WAVE -> Icons.Default.GraphicEq
                    }
                    NavigationBarItem(
                        selected = mode == tab,
                        onClick = { vm.selectMode(tab) },
                        icon = { Icon(icon, contentDescription = tab.title) },
                        label = { Text(tab.title) }
                    )
                }
            }
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .background(Color(0xFF0B1020))
        ) {
            ModelStatusBanner(
                modelState = modelState,
                onDownload = { vm.downloadAndLoadModel() },
                onClearCache = { vm.clearModelCache() }
            )

            BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
                val isWide = maxWidth >= 600.dp

                val viewport: @Composable (Modifier) -> Unit = { mod ->
                    Box(
                        modifier = mod
                            .padding(horizontal = 12.dp, vertical = 6.dp)
                            .clip(RoundedCornerShape(16.dp))
                            .background(Color(0xFF0E162B))
                    ) {
                        AndroidView(
                            modifier = Modifier.fillMaxSize(),
                            factory = { ctx ->
                                GnmGlSurfaceView(ctx, glRenderer).also { glSurfaceView = it }
                            }
                        )

                        Row(
                            modifier = Modifier
                                .align(Alignment.TopStart)
                                .padding(8.dp),
                            horizontalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            RenderMode.entries.forEach { rm ->
                                FilterChip(
                                    selected = headState.renderMode == rm,
                                    onClick = { vm.setRenderMode(rm) },
                                    label = { Text(rm.label, fontSize = 11.sp) }
                                )
                            }
                        }

                        FilledTonalIconButton(
                            onClick = {
                                vm.exportCurrentMeshObjAsync { intent ->
                                    intent?.let {
                                        context.startActivity(
                                            Intent.createChooser(it, "Export GNM 3D Mesh (.obj)")
                                        )
                                    }
                                }
                            },
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .padding(8.dp)
                        ) {
                            Icon(Icons.Default.Share, contentDescription = "Export 3D OBJ")
                        }

                        Text(
                            text = "Drag to orbit • Pinch to zoom",
                            fontSize = 11.sp,
                            color = Color(0xFF94A3B8),
                            modifier = Modifier
                                .align(Alignment.BottomCenter)
                                .padding(6.dp)
                        )
                    }
                }

                val controls: @Composable (Modifier) -> Unit = { mod ->
                    Box(modifier = mod.padding(horizontal = 12.dp, vertical = 6.dp)) {
                        when (mode) {
                            WaveGnmMode.LIVE_CAMERA -> LiveCameraPanel(
                                lastInference = lastInference,
                                onFrame = { vm.onLiveCameraFrame(it) }
                            )
                            WaveGnmMode.RECONSTRUCT -> ReconstructPanel(
                                vm = vm,
                                headState = headState,
                                previewBitmap = reconstructPreview,
                                lastInference = lastInference,
                                status = reconstructStatus,
                                isProcessing = isProcessingMedia
                            )
                            WaveGnmMode.AUDIO_WAVE -> AudioWavePanel(
                                waveFrame = audioWave,
                                isRunning = isAudioRunning,
                                onStartMic = { vm.startAudioWave(useMic = true) },
                                onStartDemo = { vm.startAudioWave(useMic = false) },
                                onStop = { vm.stopAudioWave() }
                            )
                        }
                    }
                }

                if (isWide) {
                    Row(modifier = Modifier.fillMaxSize()) {
                        viewport(Modifier.weight(1f).fillMaxHeight())
                        controls(Modifier.weight(1f).fillMaxHeight())
                    }
                } else {
                    Column(modifier = Modifier.fillMaxSize()) {
                        viewport(Modifier.fillMaxWidth().weight(0.48f))
                        controls(Modifier.fillMaxWidth().weight(0.52f))
                    }
                }
            }
        }
    }

    if (showPrivacyDialog) {
        AlertDialog(
            onDismissRequest = { showPrivacyDialog = false },
            title = { Text("WaveGNM — Privacy & Open Source") },
            text = {
                Text(
                    "• 100% On-Device Processing: Camera frames, photos, videos, and microphone audio never leave your device.\n" +
                    "• Real google/GNM v4 Head: Uses the 17,821-vertex GNM Head mesh + Android FaceDetector + GLR edge_xxs landmarks (Apache 2.0).\n" +
                    "• No Account / No Tracking: Zero analytics, zero cloud uploads."
                )
            },
            confirmButton = {
                TextButton(onClick = { showPrivacyDialog = false }) { Text("OK") }
            }
        )
    }
}

@Composable
private fun ModelStatusBanner(
    modelState: ModelDownloadState,
    onDownload: () -> Unit,
    onClearCache: () -> Unit
) {
    Surface(
        color = Color(0xFF131B33),
        modifier = Modifier.fillMaxWidth()
    ) {
        when (modelState) {
            is ModelDownloadState.NotDownloaded -> {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        "OS FaceDetector active • Download GLR 729-pt (33 MB)",
                        fontSize = 12.sp,
                        color = Color(0xFFCBD5E1),
                        modifier = Modifier.weight(1f)
                    )
                    TextButton(onClick = onDownload) { Text("Download GLR") }
                }
            }
            is ModelDownloadState.Downloading -> {
                Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)) {
                    Text(
                        "Downloading google/glr-v4 edge_xxs (${String.format("%.1f", modelState.bytesReadMb)} MB)...",
                        fontSize = 12.sp,
                        color = Color(0xFF4CC9F0)
                    )
                    Spacer(Modifier.height(4.dp))
                    LinearProgressIndicator(
                        progress = { modelState.progress },
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            }
            is ModelDownloadState.Ready -> {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 2.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.weight(1f)) {
                        Icon(
                            Icons.Default.CheckCircle,
                            contentDescription = null,
                            tint = Color(0xFF4ADE80),
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text(
                            "GLR edge_xxs Ready (729 pts • #${modelState.sha256Short})",
                            fontSize = 12.sp,
                            color = Color(0xFF4ADE80)
                        )
                    }
                    TextButton(onClick = onClearCache) {
                        Text("Clear", fontSize = 11.sp, color = Color(0xFF94A3B8))
                    }
                }
            }
            is ModelDownloadState.Error -> {
                Row(
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        "Download error: ${modelState.message}",
                        fontSize = 12.sp,
                        color = Color(0xFFF87171),
                        modifier = Modifier.weight(1f)
                    )
                    TextButton(onClick = onDownload) { Text("Retry") }
                }
            }
        }
    }
}

private fun openAppSettings(context: Context) {
    val intent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
        data = Uri.fromParts("package", context.packageName, null)
    }
    context.startActivity(intent)
}

@Composable
private fun LiveCameraPanel(
    lastInference: LandmarkInferenceResult?,
    onFrame: (Bitmap) -> Unit
) {
    val context = LocalContext.current
    var hasCameraPerm by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }
    var permanentlyDenied by remember { mutableStateOf(false) }

    val launcher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPerm = granted
        if (!granted && context is Activity) {
            permanentlyDenied = !ActivityCompat.shouldShowRequestPermissionRationale(
                context, Manifest.permission.CAMERA
            )
        }
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = Color(0xFF131B33)),
        modifier = Modifier.fillMaxSize()
    ) {
        if (!hasCameraPerm) {
            Column(
                modifier = Modifier.fillMaxSize().padding(16.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text("Camera permission is needed for Live 3D GNM Face Tracking.")
                Spacer(Modifier.height(10.dp))
                if (permanentlyDenied) {
                    Button(onClick = { openAppSettings(context) }) { Text("Open App Settings") }
                } else {
                    Button(onClick = { launcher.launch(Manifest.permission.CAMERA) }) {
                        Text("Enable Camera")
                    }
                }
            }
        } else {
            Row(modifier = Modifier.fillMaxSize().padding(8.dp)) {
                CameraPreviewWithLandmarks(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .clip(RoundedCornerShape(12.dp)),
                    lastInference = lastInference,
                    onFrameBitmap = onFrame
                )
                Spacer(Modifier.width(10.dp))
                Column(
                    modifier = Modifier.weight(1f).fillMaxHeight(),
                    verticalArrangement = Arrangement.Center
                ) {
                    Text("Live Telemetry", fontWeight = FontWeight.SemiBold, color = Color(0xFF4CC9F0))
                    Spacer(Modifier.height(6.dp))
                    val modeText = if (lastInference?.usingTflite == true) "GLR (729 pts)" else "OS FaceDetector"
                    Text("Engine: $modeText", fontSize = 11.sp)
                    Text("Yaw/Pitch/Roll: ${String.format("%.0f", lastInference?.pose?.yawDeg ?: 0f)}° / ${String.format("%.0f", lastInference?.pose?.pitchDeg ?: 0f)}° / ${String.format("%.0f", lastInference?.pose?.rollDeg ?: 0f)}°", fontSize = 11.sp)
                    Text("Jaw / Smile: ${String.format("%.2f", lastInference?.expression?.jawOpen ?: 0f)} / ${String.format("%.2f", lastInference?.expression?.mouthSmile ?: 0f)}", fontSize = 11.sp)
                    Text("Blink L/R: ${String.format("%.2f", lastInference?.expression?.eyeBlinkLeft ?: 0f)} / ${String.format("%.2f", lastInference?.expression?.eyeBlinkRight ?: 0f)}", fontSize = 11.sp)
                }
            }
        }
    }
}

@Composable
private fun ReconstructPanel(
    vm: WaveGnmViewModel,
    headState: com.wavegnm.app.model.GnmHeadState,
    previewBitmap: Bitmap?,
    lastInference: LandmarkInferenceResult?,
    status: String,
    isProcessing: Boolean
) {
    val photoPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri -> uri?.let { vm.reconstructFromPhoto(it) } }

    val videoPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri -> uri?.let { vm.reconstructFromVideo(it) } }

    Card(
        colors = CardDefaults.cardColors(containerColor = Color(0xFF131B33)),
        modifier = Modifier.fillMaxSize()
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(12.dp)
                .verticalScroll(rememberScrollState())
        ) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(
                    onClick = { photoPicker.launch("image/*") },
                    enabled = !isProcessing,
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.Image, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text("Pick Photo")
                }
                OutlinedButton(
                    onClick = { videoPicker.launch("video/*") },
                    enabled = !isProcessing,
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.Videocam, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text("Pick Video")
                }
            }
            Spacer(Modifier.height(6.dp))
            if (isProcessing) {
                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                Spacer(Modifier.height(6.dp))
            }
            Text(status, fontSize = 12.sp, color = Color(0xFF94A3B8))

            if (previewBitmap != null) {
                Spacer(Modifier.height(8.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(140.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(Color(0xFF0B1020))
                ) {
                    Image(
                        bitmap = previewBitmap.asImageBitmap(),
                        contentDescription = "Picked Media Preview",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier.fillMaxSize()
                    )
                    if (lastInference != null && lastInference.numLandmarks > 0) {
                        val bmpAspect = previewBitmap.width.toFloat() / previewBitmap.height.coerceAtLeast(1)
                        Canvas(modifier = Modifier.fillMaxSize()) {
                            val viewAspect = size.width / size.height.coerceAtLeast(1f)
                            val drawW = if (viewAspect > bmpAspect) size.height * bmpAspect else size.width
                            val drawH = if (viewAspect > bmpAspect) size.height else size.width / bmpAspect.coerceAtLeast(0.1f)
                            val ox = (size.width - drawW) * 0.5f
                            val oy = (size.height - drawH) * 0.5f
                            val pts = lastInference.landmarksNormalized
                            for (i in 0 until lastInference.numLandmarks) {
                                drawCircle(
                                    color = Color(0xFF4CC9F0),
                                    radius = 2f,
                                    center = Offset(ox + pts[i * 2] * drawW, oy + pts[i * 2 + 1] * drawH)
                                )
                            }
                        }
                    }
                }
            }

            Spacer(Modifier.height(8.dp))
            ParamSlider("Identity: Face Width", headState.identity.faceWidth, -1f..1f) { v ->
                vm.updateIdentity { it.copy(faceWidth = v) }
            }
            ParamSlider("Identity: Jaw Width", headState.identity.jawWidth, -1f..1f) { v ->
                vm.updateIdentity { it.copy(jawWidth = v) }
            }
            ParamSlider("Identity: Nose", headState.identity.noseProminence, -1f..1f) { v ->
                vm.updateIdentity { it.copy(noseProminence = v) }
            }
            ParamSlider("Expression: Jaw Open", headState.expression.jawOpen, 0f..1f) { v ->
                vm.updateExpression { it.copy(jawOpen = v) }
            }
            ParamSlider("Expression: Smile", headState.expression.mouthSmile, 0f..1f) { v ->
                vm.updateExpression { it.copy(mouthSmile = v) }
            }
            ParamSlider("Expression: Tongue Out", headState.expression.tongueOut, 0f..1f) { v ->
                vm.updateExpression { it.copy(tongueOut = v) }
            }
        }
    }
}

@Composable
private fun ParamSlider(
    label: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    onChange: (Float) -> Unit
) {
    Column {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(label, fontSize = 12.sp)
            Text(String.format("%.2f", value), fontSize = 12.sp, color = Color(0xFF4CC9F0))
        }
        Slider(value = value, onValueChange = onChange, valueRange = range)
    }
}

@Composable
private fun AudioWavePanel(
    waveFrame: com.wavegnm.app.gnm.AudioWaveFrame,
    isRunning: Boolean,
    onStartMic: () -> Unit,
    onStartDemo: () -> Unit,
    onStop: () -> Unit
) {
    val context = LocalContext.current
    var hasMicPerm by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED
        )
    }
    var permanentlyDenied by remember { mutableStateOf(false) }

    val micLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasMicPerm = granted
        if (granted) {
            onStartMic()
        } else if (context is Activity) {
            permanentlyDenied = !ActivityCompat.shouldShowRequestPermissionRationale(
                context, Manifest.permission.RECORD_AUDIO
            )
        }
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = Color(0xFF131B33)),
        modifier = Modifier.fillMaxSize()
    ) {
        Column(
            modifier = Modifier.fillMaxSize().padding(12.dp),
            verticalArrangement = Arrangement.SpaceBetween
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    "Wave Talk — Audio Articulation",
                    fontWeight = FontWeight.SemiBold,
                    color = Color(0xFFF72585)
                )
                if (isRunning) {
                    Text(
                        if (waveFrame.isSpeechActive) "Speech Active" else "Noise Gated",
                        fontSize = 11.sp,
                        color = if (waveFrame.isSpeechActive) Color(0xFF4ADE80) else Color(0xFF94A3B8)
                    )
                }
            }

            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(90.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color(0xFF0B1020))
                    .padding(8.dp)
            ) {
                val bars = waveFrame.waveform
                val barW = size.width / (bars.size * 1.5f)
                val gap = barW * 0.5f
                bars.forEachIndexed { idx, amp ->
                    val h = (amp * size.height).coerceAtLeast(4f)
                    val x = idx * (barW + gap)
                    val y = (size.height - h) * 0.5f
                    drawRoundRect(
                        color = if (waveFrame.isLiveMic) Color(0xFF4CC9F0) else Color(0xFFF72585),
                        topLeft = Offset(x, y),
                        size = Size(barW, h),
                        cornerRadius = CornerRadius(4f, 4f)
                    )
                }
            }

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (permanentlyDenied && !hasMicPerm) {
                    Button(
                        onClick = { openAppSettings(context) },
                        modifier = Modifier.weight(1f)
                    ) { Text("Mic Settings") }
                } else {
                    Button(
                        onClick = {
                            if (hasMicPerm) onStartMic()
                            else micLauncher.launch(Manifest.permission.RECORD_AUDIO)
                        },
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.Mic, contentDescription = null)
                        Spacer(Modifier.width(4.dp))
                        Text("Live Mic")
                    }
                }
                OutlinedButton(
                    onClick = onStartDemo,
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Default.PlayArrow, contentDescription = null)
                    Spacer(Modifier.width(4.dp))
                    Text("Demo Wave")
                }
                if (isRunning) {
                    FilledTonalButton(onClick = onStop) {
                        Icon(Icons.Default.Stop, contentDescription = "Stop")
                    }
                }
            }
        }
    }
}
