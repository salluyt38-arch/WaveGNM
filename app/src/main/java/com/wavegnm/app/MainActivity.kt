package com.wavegnm.app

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.*
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.wavegnm.app.gl.GnmGlRenderer
import com.wavegnm.app.gl.GnmGlSurfaceView
import com.wavegnm.app.gnm.ModelDownloadState
import com.wavegnm.app.model.RenderMode
import com.wavegnm.app.model.WaveGnmMode
import kotlinx.coroutines.launch
import java.util.concurrent.Executors

/**
 * Pure Android View MainActivity (WaveGuard architecture):
 * - Opens directly into 3D Studio (no hard AI-key lock: works with Google GNM GLR 729-pt AND/OR BYOK AI API)
 * - Top: OpenGL ES 17.8K GNM v4 Head (orbit + pinch-to-zoom + skin tone + gaze)
 * - Bottom: Live 3D Mirror (CameraX + 729-pt LandmarkOverlayView), Photo/Video Reconstructor, Wave Talk
 */
class MainActivity : ComponentActivity() {

    private val vm: WaveGnmViewModel by viewModels()
    private val cameraExecutor = Executors.newSingleThreadExecutor()

    private lateinit var rootLayout: LinearLayout
    private lateinit var statusLabel: TextView
    private var modelBarLabel: TextView? = null
    private var modelBarBtn: Button? = null
    private lateinit var glRenderer: GnmGlRenderer
    private var glView: GnmGlSurfaceView? = null
    private var previewView: PreviewView? = null
    private var landmarkOverlay: LandmarkOverlayView? = null
    private var useFrontCamera = true
    @Volatile
    private var frameAspectRatio = 0.75f

    private var modeContainer: FrameLayout? = null
    private var glContainerView: FrameLayout? = null
    private var arOverlayEnabled = false
    private var photoPreviewImg: ImageView? = null
    private var photoOverlay: LandmarkOverlayView? = null

    private val cameraPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCameraPreview()
        else Toast.makeText(this, "Camera permission needed for Live 3D Mirror", Toast.LENGTH_SHORT).show()
    }

    private val micPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) vm.startAudioWave(useMic = true)
        else Toast.makeText(this, "Mic permission needed for Live Mic Wave Talk", Toast.LENGTH_SHORT).show()
    }

    private val photoPicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        uri?.let { vm.reconstructFromPhoto(it) }
    }

    private val videoPicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        uri?.let { vm.reconstructFromVideo(it) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        glRenderer = GnmGlRenderer(vm.meshGenerator)

        rootLayout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#0B1020"))
            fitsSystemWindows = true
        }
        setContentView(rootLayout)

        lifecycleScope.launch {
            vm.headState.collect { glRenderer.targetState = it }
        }
        lifecycleScope.launch {
            vm.aiStatus.collect { msg ->
                if (::statusLabel.isInitialized) statusLabel.text = msg
            }
        }
        lifecycleScope.launch {
            vm.modelState.collect { st -> updateModelBar(st) }
        }
        lifecycleScope.launch {
            vm.landmarksNormalized.collect { pts ->
                landmarkOverlay?.updatePoints(pts, frameAspectRatio)
                val bmp = vm.reconstructPreview.value
                val aspect = if (bmp != null) bmp.width.toFloat() / bmp.height.coerceAtLeast(1) else 1f
                photoOverlay?.updatePoints(pts, aspect)
            }
        }
        lifecycleScope.launch {
            vm.reconstructPreview.collect { bmp ->
                photoPreviewImg?.apply {
                    if (bmp != null) {
                        visibility = View.VISIBLE
                        setImageBitmap(bmp)
                    } else {
                        visibility = View.GONE
                    }
                }
            }
        }

        // Open directly to 3D Studio so Google GNM GLR works without forcing an AI Key first
        showHome()
    }

    override fun onResume() {
        super.onResume()
        glView?.onResume()
    }

    override fun onPause() {
        super.onPause()
        glView?.onPause()
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }

    private fun showSetup() {
        glView?.onPause()
        rootLayout.removeAllViews()
        glView = null
        previewView = null
        landmarkOverlay = null

        val scroll = ScrollView(this).apply { isFillViewport = true }
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(24), dp(20), dp(24))
        }

        val title = TextView(this).apply {
            text = "WaveGNM — AI Provider Setup (Optional)"
            textSize = 20f
            setTextColor(Color.parseColor("#4CC9F0"))
        }
        val subtitle = TextView(this).apply {
            text = "Optional: Apna Custom AI API Key lagayein (Gemini, OpenAI, OpenRouter, Groq, Custom URL). Bina key ke bhi Google GNM GLR 729-pt offline chalta hai."
            textSize = 13f
            setTextColor(Color.parseColor("#CBD5E1"))
            setPadding(0, dp(6), 0, dp(16))
        }

        val providers = VisionConfig.Provider.entries
        val existing = vm.visionConfig.load()
        val spinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                providers.map { it.label }
            )
            setBackgroundColor(Color.parseColor("#131B33"))
            existing?.let { setSelection(providers.indexOf(it.provider).coerceAtLeast(0)) }
        }

        val keyInput = makeInput("Paste API Key (AIza..., sk-..., gsk_..., sk-or-...)", existing?.apiKey.orEmpty(), isPassword = true)
        val urlInput = makeInput("Base URL (optional for Auto/Preset)", existing?.baseUrl.orEmpty())
        val modelInput = makeInput("Model Name (e.g. gemini-2.5-flash, gpt-4o-mini)", existing?.model.orEmpty())
        val backendInput = makeInput("WaveGNM Backend URL (e.g. http://10.0.2.2:8080)", vm.backendClient.getBaseUrl())

        statusLabel = TextView(this).apply {
            text = vm.aiStatus.value
            textSize = 12f
            setTextColor(Color.parseColor("#94A3B8"))
            setPadding(0, dp(10), 0, dp(10))
        }

        val saveBtn = makeButton("Save & Test AI Key", "#4CC9F0", "#0B1020") {
            vm.backendClient.setBaseUrl(backendInput.text.toString())
            val prov = providers[spinner.selectedItemPosition]
            val key = keyInput.text.toString().trim()
            if (key.isEmpty()) {
                statusLabel.text = "Please enter a valid AI API key!"
                return@makeButton
            }
            vm.testAndSaveProvider(prov, key, urlInput.text.toString(), modelInput.text.toString()) { res ->
                res.onSuccess {
                    Toast.makeText(this, "Connected: $it", Toast.LENGTH_SHORT).show()
                    showHome()
                }.onFailure { err ->
                    statusLabel.text = "Connection failed: ${err.localizedMessage}"
                }
            }
        }

        val clearKeyBtn = makeButton("Clear AI Key (Use GNM Offline)", "#1E293B", "#F87171") {
            vm.visionConfig.clear()
            showHome()
        }

        val backBtn = makeButton("Save Backend & Back", "#0E162B", "#F1F5F9") {
            vm.backendClient.setBaseUrl(backendInput.text.toString())
            showHome()
        }

        card.addView(title)
        card.addView(subtitle)
        card.addView(spinner, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(10) })
        card.addView(keyInput, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(10) })
        card.addView(urlInput, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(10) })
        card.addView(modelInput, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(10) })
        card.addView(backendInput, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(10) })
        card.addView(statusLabel)
        card.addView(saveBtn, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(8) })
        card.addView(clearKeyBtn, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(8) })
        card.addView(backBtn)

        scroll.addView(card)
        rootLayout.addView(scroll, MATCH_PARENT, MATCH_PARENT)
    }

    private fun showHome() {
        glView?.onPause()
        rootLayout.removeAllViews()

        // 1. Top Header Bar
        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), dp(8), dp(12), dp(6))
            setBackgroundColor(Color.parseColor("#131B33"))
        }
        val brand = TextView(this).apply {
            text = "WaveGNM"
            textSize = 18f
            setTextColor(Color.parseColor("#F1F5F9"))
        }
        val keyBtn = makeButton("Setup", "#1E293B", "#4CC9F0") { showSetup() }
        val syncBtn = makeButton("Sync", "#1E293B", "#4ADE80") {
            vm.syncToBackend { res ->
                res.onSuccess { id -> Toast.makeText(this, "Synced Session #$id", Toast.LENGTH_SHORT).show() }
                    .onFailure { err -> Toast.makeText(this, "Sync failed: ${err.localizedMessage}", Toast.LENGTH_SHORT).show() }
            }
        }
        val resetBtn = makeButton("Reset", "#1E293B", "#F1F5F9") {
            vm.resetHeadState()
            glRenderer.orbitYaw = 0f; glRenderer.orbitPitch = 5f; glRenderer.cameraDistance = 2.65f
        }
        val objBtn = makeButton("OBJ", "#1E293B", "#F72585") {
            vm.exportCurrentMeshObjAsync { intent ->
                intent?.let { startActivity(Intent.createChooser(it, "Export 3D GNM Mesh (.obj)")) }
            }
        }
        topBar.addView(brand, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        topBar.addView(keyBtn, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = dp(4) })
        topBar.addView(syncBtn, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = dp(4) })
        topBar.addView(resetBtn, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = dp(4) })
        topBar.addView(objBtn)
        rootLayout.addView(topBar, MATCH_PARENT, WRAP_CONTENT)

        // 2. Status Strip + Google GNM GLR Model Bar
        statusLabel = TextView(this).apply {
            text = vm.aiStatus.value
            textSize = 12f
            setTextColor(Color.parseColor("#4CC9F0"))
            setPadding(dp(12), dp(4), dp(12), dp(2))
            setBackgroundColor(Color.parseColor("#0E162B"))
        }
        rootLayout.addView(statusLabel, MATCH_PARENT, WRAP_CONTENT)

        val modelBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12), dp(2), dp(12), dp(4))
            setBackgroundColor(Color.parseColor("#0E162B"))
        }
        val mLabel = TextView(this).apply {
            textSize = 11f
            setTextColor(Color.parseColor("#CBD5E1"))
            modelBarLabel = this
        }
        val mBtn = makeButton("Download GLR", "#1E293B", "#4CC9F0") {
            when (vm.modelState.value) {
                is ModelDownloadState.Ready -> {
                    Toast.makeText(this, "Google GNM GLR 729-pt model is active & locked", Toast.LENGTH_SHORT).show()
                }
                is ModelDownloadState.Downloading -> {}
                else -> vm.downloadAndLoadGlrModel()
            }
        }.also { modelBarBtn = it }
        modelBar.addView(mLabel, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        modelBar.addView(mBtn, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        rootLayout.addView(modelBar, MATCH_PARENT, WRAP_CONTENT)
        updateModelBar(vm.modelState.value)

        // 3. Top 3D OpenGL ES GNM Head Viewport (46% height, or 90% in AR Overlay mode)
        val glContainer = FrameLayout(this).apply {
            setBackgroundColor(Color.parseColor("#0E162B"))
        }.also { glContainerView = it }
        val gView = GnmGlSurfaceView(this, glRenderer).also { glView = it }
        glContainer.addView(gView, MATCH_PARENT, MATCH_PARENT)

        val renderBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(dp(8), dp(8), dp(8), dp(8))
        }
        RenderMode.entries.forEach { rm ->
            val b = makeButton(rm.label, "#1E293B", "#F1F5F9") { vm.setRenderMode(rm) }
            renderBar.addView(b, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginEnd = dp(6) })
        }
        val arBtn = makeButton(if (arOverlayEnabled) "Split View" else "AR Overlay", "#F72585", "#FFFFFF") {
            arOverlayEnabled = !arOverlayEnabled
            if (arOverlayEnabled && vm.mode.value != WaveGnmMode.LIVE_CAMERA) {
                vm.selectMode(WaveGnmMode.LIVE_CAMERA)
            }
            showHome()
        }
        renderBar.addView(arBtn, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        glContainer.addView(renderBar, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.START))
        val glWeight = if (arOverlayEnabled && vm.mode.value == WaveGnmMode.LIVE_CAMERA) 0.90f else 0.46f
        rootLayout.addView(glContainer, LinearLayout.LayoutParams(MATCH_PARENT, 0, glWeight))

        // 4. Mode Content Container (44% height, hidden in AR Overlay mode)
        val mContainer = FrameLayout(this).also { modeContainer = it }
        if (arOverlayEnabled && vm.mode.value == WaveGnmMode.LIVE_CAMERA) {
            mContainer.visibility = View.GONE
        }
        rootLayout.addView(mContainer, LinearLayout.LayoutParams(MATCH_PARENT, 0, 0.44f))

        // 5. Bottom Mode Tabs
        val tabBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(Color.parseColor("#131B33"))
            setPadding(dp(8), dp(6), dp(8), dp(6))
        }
        WaveGnmMode.entries.forEach { m ->
            val btn = makeButton(m.title, "#1E293B", "#F1F5F9") {
                if (m != WaveGnmMode.LIVE_CAMERA && arOverlayEnabled) {
                    arOverlayEnabled = false
                    vm.selectMode(m)
                    showHome()
                    return@makeButton
                }
                vm.selectMode(m)
                renderModePanel(m)
            }
            tabBar.addView(btn, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply {
                marginStart = dp(4); marginEnd = dp(4)
            })
        }
        rootLayout.addView(tabBar, MATCH_PARENT, WRAP_CONTENT)

        renderModePanel(vm.mode.value)
    }

    private fun renderModePanel(mode: WaveGnmMode) {
        val container = modeContainer ?: return
        container.removeAllViews()
        previewView = null
        landmarkOverlay = null
        photoPreviewImg = null
        photoOverlay = null

        when (mode) {
            WaveGnmMode.LIVE_CAMERA -> {
                if (arOverlayEnabled) {
                    val glBox = glContainerView
                    val gView = glView
                    if (glBox != null && gView != null) {
                        glRenderer.isTransparentOverlay = true
                        gView.setZOrderMediaOverlay(true)
                        val pv = PreviewView(this).apply {
                            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                            scaleType = PreviewView.ScaleType.FIT_CENTER
                            previewView = this
                        }
                        val ov = LandmarkOverlayView(this).also { landmarkOverlay = it }
                        glBox.addView(pv, 0, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
                        glBox.addView(ov, 1, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
                    }
                    if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                        startCameraPreview()
                    } else {
                        cameraPermLauncher.launch(Manifest.permission.CAMERA)
                    }
                    return
                }
                glRenderer.isTransparentOverlay = false
                val row = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(dp(10), dp(8), dp(10), dp(8))
                }
                val camFrame = FrameLayout(this)
                val pv = PreviewView(this).apply {
                    scaleType = PreviewView.ScaleType.FIT_CENTER
                    previewView = this
                }
                val ov = LandmarkOverlayView(this).also { landmarkOverlay = it }
                camFrame.addView(pv, MATCH_PARENT, MATCH_PARENT)
                camFrame.addView(ov, MATCH_PARENT, MATCH_PARENT)

                val controls = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(10), 0, 0, 0)
                }
                val startBtn = makeButton(
                    if (vm.isLiveActive.value) "Pause Live Mirror" else "Start Live Mirror",
                    "#4CC9F0",
                    "#0B1020"
                ) {
                    val active = vm.toggleLiveTracking()
                    (it as Button).text = if (active) "Pause Live Mirror" else "Start Live Mirror"
                }
                val switchCamBtn = makeButton("Switch Camera", "#1E293B", "#F1F5F9") {
                    useFrontCamera = !useFrontCamera
                    startCameraPreview()
                }
                val fpsNote = TextView(this).apply {
                    text = "Face saamne rakhein: Download GLR (33 MB) se 729-pt real-time Same-Face 3D Mirror chalega!"
                    textSize = 11f
                    setTextColor(Color.parseColor("#94A3B8"))
                    setPadding(0, dp(8), 0, 0)
                }
                controls.addView(startBtn, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(8) })
                controls.addView(switchCamBtn, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
                controls.addView(fpsNote)

                row.addView(camFrame, LinearLayout.LayoutParams(0, MATCH_PARENT, 1f))
                row.addView(controls, LinearLayout.LayoutParams(0, MATCH_PARENT, 1f))
                container.addView(row, MATCH_PARENT, MATCH_PARENT)

                if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    startCameraPreview()
                } else {
                    cameraPermLauncher.launch(Manifest.permission.CAMERA)
                }
            }

            WaveGnmMode.RECONSTRUCT -> {
                val scroll = ScrollView(this)
                val col = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(12), dp(8), dp(12), dp(8))
                }
                val btnRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
                val photoBtn = makeButton("Pick Photo", "#4CC9F0", "#0B1020") { photoPicker.launch("image/*") }
                val videoBtn = makeButton("Pick Video", "#1E293B", "#F1F5F9") { videoPicker.launch("video/*") }
                btnRow.addView(photoBtn, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { marginEnd = dp(6) })
                btnRow.addView(videoBtn, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
                col.addView(btnRow, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(8) })

                val imgBox = FrameLayout(this)
                val img = ImageView(this).apply {
                    scaleType = ImageView.ScaleType.FIT_CENTER
                    visibility = View.GONE
                    photoPreviewImg = this
                }
                val pOv = LandmarkOverlayView(this).also { photoOverlay = it }
                imgBox.addView(img, MATCH_PARENT, MATCH_PARENT)
                imgBox.addView(pOv, MATCH_PARENT, MATCH_PARENT)
                col.addView(imgBox, LinearLayout.LayoutParams(MATCH_PARENT, dp(120)).apply { bottomMargin = dp(8) })

                col.addView(makeSlider("Face Width", -1f, 1f) { v -> vm.updateIdentity { it.copy(faceWidth = v) } })
                col.addView(makeSlider("Jaw Width", -1f, 1f) { v -> vm.updateIdentity { it.copy(jawWidth = v) } })
                col.addView(makeSlider("Jaw Open", 0f, 1f) { v -> vm.updateExpression { it.copy(jawOpen = v) } })
                col.addView(makeSlider("Smile", 0f, 1f) { v -> vm.updateExpression { it.copy(mouthSmile = v) } })
                col.addView(makeSlider("Tongue Out", 0f, 1f) { v -> vm.updateExpression { it.copy(tongueOut = v) } })

                scroll.addView(col)
                container.addView(scroll, MATCH_PARENT, MATCH_PARENT)
            }

            WaveGnmMode.AUDIO_WAVE -> {
                val col = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(12), dp(12), dp(12), dp(12))
                    gravity = Gravity.CENTER_VERTICAL
                }
                val info = TextView(this).apply {
                    text = "Wave Talk: Mic speech-band (450–1200 Hz) se 3D Head ke jaw, lips aur tongue animate honge."
                    textSize = 13f
                    setTextColor(Color.parseColor("#CBD5E1"))
                    setPadding(0, 0, 0, dp(12))
                }
                val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
                val micBtn = makeButton("Live Mic", "#F72585", "#FFFFFF") {
                    if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                        vm.startAudioWave(useMic = true)
                    } else {
                        micPermLauncher.launch(Manifest.permission.RECORD_AUDIO)
                    }
                }
                val demoBtn = makeButton("Demo Wave", "#4CC9F0", "#0B1020") { vm.startAudioWave(useMic = false) }
                val stopBtn = makeButton("Stop", "#1E293B", "#F1F5F9") { vm.stopAudioWave() }
                row.addView(micBtn, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { marginEnd = dp(6) })
                row.addView(demoBtn, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f).apply { marginEnd = dp(6) })
                row.addView(stopBtn, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))

                col.addView(info)
                col.addView(row)
                container.addView(col, MATCH_PARENT, MATCH_PARENT)
            }
        }
    }

    private fun startCameraPreview() {
        val pv = previewView ?: return
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                val preview = Preview.Builder().build().also { it.surfaceProvider = pv.surfaceProvider }
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()

                var lastMs = 0L
                var frameBusy = false
                analysis.setAnalyzer(cameraExecutor) { proxy ->
                    val now = System.currentTimeMillis()
                    if (!frameBusy && now - lastMs >= 66L) {
                        frameBusy = true
                        lastMs = now
                        var oriented: Bitmap? = null
                        try {
                            val raw = proxy.toBitmap()
                            val rot = proxy.imageInfo.rotationDegrees.toFloat()
                            val m = Matrix().apply {
                                postRotate(rot)
                                if (useFrontCamera) postScale(-1f, 1f)
                            }
                            oriented = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
                            if (raw !== oriented) raw.recycle()
                            frameAspectRatio = oriented.width.toFloat() / oriented.height.coerceAtLeast(1)
                            vm.onCameraFrame(oriented)
                        } catch (_: Throwable) {
                        } finally {
                            oriented?.recycle()
                            frameBusy = false
                        }
                    }
                    proxy.close()
                }

                val hasFront = provider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)
                val hasBack = provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)
                val selector = when {
                    useFrontCamera && hasFront -> CameraSelector.DEFAULT_FRONT_CAMERA
                    hasBack -> CameraSelector.DEFAULT_BACK_CAMERA
                    hasFront -> CameraSelector.DEFAULT_FRONT_CAMERA
                    else -> throw IllegalStateException("No camera found")
                }
                provider.unbindAll()
                provider.bindToLifecycle(this, selector, preview, analysis)
            } catch (e: Exception) {
                statusLabel.text = "Camera error: ${e.localizedMessage}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun updateModelBar(st: ModelDownloadState) {
        val lbl = modelBarLabel ?: return
        val btn = modelBarBtn ?: return
        when (st) {
            is ModelDownloadState.NotDownloaded -> {
                lbl.text = "Google GNM glr-v4 (33 MB) not downloaded"
                lbl.setTextColor(Color.parseColor("#CBD5E1"))
                btn.text = "Download GLR"
                btn.isEnabled = true
            }
            is ModelDownloadState.Downloading -> {
                lbl.text = "Downloading GLR edge_xxs (${"%.1f".format(st.bytesReadMb)} MB)..."
                lbl.setTextColor(Color.parseColor("#4CC9F0"))
                btn.text = "${(st.progress * 100).toInt()}%"
                btn.isEnabled = false
            }
            is ModelDownloadState.Ready -> {
                lbl.text = "GNM GLR 729-pt Active (#${st.sha256Short})"
                lbl.setTextColor(Color.parseColor("#4ADE80"))
                btn.text = "Active ✓"
                btn.isEnabled = true
            }
            is ModelDownloadState.Error -> {
                lbl.text = "GLR error: ${st.message}"
                lbl.setTextColor(Color.parseColor("#F87171"))
                btn.text = "Retry"
                btn.isEnabled = true
            }
        }
    }

    private fun makeInput(hintText: String, initial: String, isPassword: Boolean = false): EditText =
        EditText(this).apply {
            hint = hintText
            setText(initial)
            setTextColor(Color.parseColor("#F1F5F9"))
            setHintTextColor(Color.parseColor("#64748B"))
            setBackgroundColor(Color.parseColor("#131B33"))
            setPadding(dp(12), dp(10), dp(12), dp(10))
            if (isPassword) {
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            }
        }

    private fun makeButton(label: String, bgHex: String, fgHex: String, onClick: (View) -> Unit): Button =
        Button(this).apply {
            text = label
            isAllCaps = false
            textSize = 12f
            setTextColor(Color.parseColor(fgHex))
            background = GradientDrawable().apply {
                setColor(Color.parseColor(bgHex))
                cornerRadius = dp(10).toFloat()
            }
            setPadding(dp(10), dp(6), dp(10), dp(6))
            setOnClickListener(onClick)
        }

    private fun makeSlider(label: String, min: Float, max: Float, onValue: (Float) -> Unit): View {
        val wrap = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val tv = TextView(this).apply {
            text = label
            textSize = 12f
            setTextColor(Color.parseColor("#CBD5E1"))
        }
        val seek = SeekBar(this).apply {
            this.max = 100
            progress = ((0f - min) / (max - min) * 100).toInt().coerceIn(0, 100)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) {
                    if (fromUser) onValue(min + (p / 100f) * (max - min))
                }
                override fun onStartTrackingTouch(sb: SeekBar?) {}
                override fun onStopTrackingTouch(sb: SeekBar?) {}
            })
        }
        wrap.addView(tv)
        wrap.addView(seek)
        return wrap
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()
}

private class LandmarkOverlayView(context: Context) : View(context) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#4CC9F0")
        style = Paint.Style.FILL
    }
    @Volatile
    private var pts = FloatArray(0)
    @Volatile
    private var frameAspect = 0.75f

    fun updatePoints(points: FloatArray, aspect: Float) {
        pts = points
        frameAspect = aspect
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (pts.size < 2 || width <= 0 || height <= 0) return
        val viewAspect = width.toFloat() / height.toFloat()
        val drawW: Float
        val drawH: Float
        if (viewAspect > frameAspect) {
            drawH = height.toFloat()
            drawW = drawH * frameAspect
        } else {
            drawW = width.toFloat()
            drawH = drawW / frameAspect.coerceAtLeast(0.1f)
        }
        val ox = (width - drawW) * 0.5f
        val oy = (height - drawH) * 0.5f
        for (i in pts.indices step 2) {
            canvas.drawCircle(ox + pts[i] * drawW, oy + pts[i + 1] * drawH, 2.5f, paint)
        }
    }
}
