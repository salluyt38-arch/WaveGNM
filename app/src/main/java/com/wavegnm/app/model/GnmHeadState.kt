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

/**
 * Aligned 2D face RGB patch extracted from live camera or photo for real-time
 * projective same-face texture mapping onto the 17.8K GNM v4 3D Head mesh.
 */
class FaceTexturePatch(
    val width: Int,
    val height: Int,
    val pixels: IntArray,
    val eyeMidX: Float,
    val eyeMidY: Float,
    val eyeDist: Float,
    val rollRad: Float,
    val id: Long
) {
    override fun equals(other: Any?): Boolean =
        this === other || (other is FaceTexturePatch && id == other.id)

    override fun hashCode(): Int = id.hashCode()
}

data class GnmHeadState(
    val identity: GnmIdentityParams = GnmIdentityParams(),
    val expression: GnmExpressionParams = GnmExpressionParams(),
    val pose: GnmPoseParams = GnmPoseParams(),
    val renderMode: RenderMode = RenderMode.SHADED,
    val skinR: Float = 0.86f,
    val skinG: Float = 0.72f,
    val skinB: Float = 0.63f,
    val faceTexture: FaceTexturePatch? = null
)
