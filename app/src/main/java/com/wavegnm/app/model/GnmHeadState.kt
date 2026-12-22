package com.wavegnm.app.model

enum class RenderMode(val label: String) {
    SHADED("Shaded"),
    WIREFRAME("Wireframe"),
    ANATOMY("UDIM Regions")
}

enum class WaveGnmMode(val title: String) {
    LIVE_CAMERA("Live 3D"),
    RECONSTRUCT("Photo / Video"),
    AUDIO_WAVE("Wave Talk")
}

data class GnmIdentityParams(
    val faceWidth: Float = 0f,     // -1f..1f
    val jawWidth: Float = 0f,      // -1f..1f
    val noseProminence: Float = 0f,// -1f..1f
    val browRidge: Float = 0f,     // -1f..1f
    val faceLength: Float = 0f     // -1f..1f
)

data class GnmExpressionParams(
    val jawOpen: Float = 0f,       // 0f..1f
    val mouthSmile: Float = 0f,    // 0f..1f
    val mouthFunnel: Float = 0f,   // 0f..1f
    val browRaise: Float = 0f,     // -1f..1f
    val eyeBlinkLeft: Float = 0f,  // 0f..1f
    val eyeBlinkRight: Float = 0f, // 0f..1f
    val tongueOut: Float = 0f      // 0f..1f
)

data class GnmPoseParams(
    val yawDeg: Float = 0f,
    val pitchDeg: Float = 0f,
    val rollDeg: Float = 0f,
    val gazeYawDeg: Float = 0f,
    val gazePitchDeg: Float = 0f
)

data class GnmHeadState(
    val identity: GnmIdentityParams = GnmIdentityParams(),
    val expression: GnmExpressionParams = GnmExpressionParams(),
    val pose: GnmPoseParams = GnmPoseParams(),
    val renderMode: RenderMode = RenderMode.SHADED,
    val skinR: Float = 0.86f,
    val skinG: Float = 0.72f,
    val skinB: Float = 0.63f
)
