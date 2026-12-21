package com.wavegnm.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.Canvas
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.wavegnm.app.gl.GnmGlRenderer
import com.wavegnm.app.gl.GnmGlSurfaceView
import com.wavegnm.app.gnm.ModelDownloadState
import com.wavegnm.app.model.RenderMode
import com.wavegnm.app.model.WaveGnmMode
import com.wavegnm.app.ui.CameraPreviewWithLandmarks

class MainActivity : ComponentActivity() {

    private val viewModel: WaveGnmViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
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
    val mode by vm.mode.collectAsState()
    val headState by vm.headState.collectAsState()
    val modelState by vm.modelState.collectAsState()
    val lastInference by vm.lastInference.collectAsState()
    val reconstructStatus by vm.reconstructStatus.collectAsState()
    val isProcessingMedia by vm.isProcessingMedia.collectAsState()
    val audioWave by vm.audioWaveFrame.collectAsState()
    val isAudioRunning by vm.isAudioRunning.collectAsState()

    var showPrivacyDialog by remember { mutableStateOf(false) }

    val glRenderer = remember { GnmGlRenderer(vm.meshGenerator) }
    LaunchedEffect(headState) {
        glRenderer.targetState = headState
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
                                text = "GNM v4",
                                fontSize = 11.sp,
                                color = Color(0xFF4CC9F0),
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp)
                            )
                        }
                    }
                },
                actions = {
                    IconButton(onClick = { vm.resetHeadState() }) {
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
            // 1. Model Status Bar (Downloads official google/glr-v4 edge_xxs 33MB TFLite on demand)
            ModelStatusBanner(
                modelState = modelState,
                onDownload = { vm.downloadAndLoadModel() }
            )

            // 2. 3D OpenGL ES GNM Head Viewport
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(0.48f)
                    .padding(horizontal = 12.dp, vertical = 6.dp)
                    .clip(RoundedCornerShape(16.dp))
                    .background(Color(0xFF0E162B))
            ) {
                AndroidView(
                    modifier = Modifier.fillMaxSize(),
                    factory = { ctx -> GnmGlSurfaceView(ctx, glRenderer) }
                )

                // Render Mode Pills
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

                // Export .OBJ quick action
                FilledTonalIconButton(
                    onClick = {
                        vm.exportCurrentMeshObj()?.let { intent ->
                            context.startActivity(Intent.createChooser(intent, "Export GNM 3D Mesh (.obj)"))
                        }
                    },
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(8.dp)
                ) {
                    Icon(Icons.Default.Share, contentDescription = "Export 3D OBJ")
                }

                Text(
                    text = "Drag to orbit 3D GNM Head",
                    fontSize = 11.sp,
                    color = Color(0xFF94A3B8),
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(6.dp)
                )
            }

            // 3. Mode-Specific Controls
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(0.52f)
                    .padding(horizontal = 12.dp, vertical = 4.dp)
            ) {
                when (mode) {
                    WaveGnmMode.LIVE_CAMERA -> LiveCameraPanel(
                        lastInference = lastInference,
                        onFrame = { vm.onLiveCameraFrame(it) }
                    )
                    WaveGnmMode.RECONSTRUCT -> ReconstructPanel(
                        vm = vm,
                        headState = headState,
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
    }

    if (showPrivacyDialog) {
        AlertDialog(
            onDismissRequest = { showPrivacyDialog = false },
            title = { Text("WaveGNM — Privacy & Open Source") },
            text = {
                Text(
                    "• 100% On-Device Processing: Camera frames, photos, videos, and microphone audio never leave your device.\n" +
                    "• Parametric 3D Representation: Uses google/GNM (Apache 2.0 License) statistical head geometry and GLR edge_xxs landmarks.\n" +
                    "• No Account / No Tracking: Zero analytics, zero cloud uploads."
                )
            },
            confirmButton = {
                TextButton(onClick = { showPrivacyDialog = false }) {
                    Text("OK")
                }
            }
        )
    }
}

@Composable
private fun ModelStatusBanner(
    modelState: ModelDownloadState,
    onDownload: () -> Unit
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
                        "GLR 729-pt TFLite (33 MB) not downloaded",
                        fontSize = 12.sp,
                        color = Color(0xFFCBD5E1),
                        modifier = Modifier.weight(1f)
                    )
                    TextButton(onClick = onDownload) {
                        Text("Download GLR")
                    }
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
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        Icons.Default.CheckCircle,
                        contentDescription = null,
                        tint = Color(0xFF4ADE80),
                        modifier = Modifier.size(16.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        "GLR edge_xxs TFLite Ready (729 landmarks)",
                        fontSize = 12.sp,
                        color = Color(0xFF4ADE80)
                    )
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

@Composable
private fun LiveCameraPanel(
    lastInference: com.wavegnm.app.gnm.LandmarkInferenceResult?,
    onFrame: (android.graphics.Bitmap) -> Unit
) {
    val context = LocalContext.current
    var hasCameraPerm by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }
    val launcher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> hasCameraPerm = granted }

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
                Button(onClick = { launcher.launch(Manifest.permission.CAMERA) }) {
                    Text("Enable Camera")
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
                    Spacer(Modifier.height(8.dp))
                    val modeText = if (lastInference?.usingTflite == true) "GLR TFLite (729 pts)" else "Preview Estimator"
                    Text("Engine: $modeText", fontSize = 12.sp)
                    Text("Yaw: ${String.format("%.1f", lastInference?.pose?.yawDeg ?: 0f)}°", fontSize = 12.sp)
                    Text("Pitch: ${String.format("%.1f", lastInference?.pose?.pitchDeg ?: 0f)}°", fontSize = 12.sp)
                    Text("Jaw Open: ${String.format("%.2f", lastInference?.expression?.jawOpen ?: 0f)}", fontSize = 12.sp)
                    Text("Smile: ${String.format("%.2f", lastInference?.expression?.mouthSmile ?: 0f)}", fontSize = 12.sp)
                }
            }
        }
    }
}

@Composable
private fun ReconstructPanel(
    vm: WaveGnmViewModel,
    headState: com.wavegnm.app.model.GnmHeadState,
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
    val micLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasMicPerm = granted
        if (granted) onStartMic()
    }

    Card(
        colors = CardDefaults.cardColors(containerColor = Color(0xFF131B33)),
        modifier = Modifier.fillMaxSize()
    ) {
        Column(
            modifier = Modifier.fillMaxSize().padding(12.dp),
            verticalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                "Wave Talk — Audio-Driven GNM Articulation",
                fontWeight = FontWeight.SemiBold,
                color = Color(0xFFF72585)
            )

            // 48-bar live waveform canvas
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
