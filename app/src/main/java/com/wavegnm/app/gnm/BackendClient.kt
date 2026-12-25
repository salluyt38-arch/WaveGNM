package com.wavegnm.app.gnm

import android.content.Context
import com.wavegnm.app.model.GnmHeadState
import com.wavegnm.app.model.WaveGnmMode
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

/**
 * Lightweight stdlib HTTP client for WaveGNM Full-Stack Backend (/api/v1/sessions).
 */
class BackendClient(context: Context) {

    private val prefs = context.getSharedPreferences("wavegnm_backend", Context.MODE_PRIVATE)

    fun getBaseUrl(): String =
        prefs.getString("base_url", "http://10.0.2.2:8080")!!.trimEnd('/')

    fun setBaseUrl(url: String) {
        val clean = url.trim().trimEnd('/')
        if (clean.startsWith("http://") || clean.startsWith("https://")) {
            prefs.edit().putString("base_url", clean).apply()
        }
    }

    fun syncSession(state: GnmHeadState, mode: WaveGnmMode): Result<Int> {
        return try {
            val source = when (mode) {
                WaveGnmMode.LIVE_CAMERA -> "live_camera"
                WaveGnmMode.RECONSTRUCT -> "photo"
                WaveGnmMode.AUDIO_WAVE -> "audio_wave"
            }
            val body = JSONObject().apply {
                put("label", "WaveGNM ${mode.title}")
                put("source", source)
                put("skinR", state.skinR.toDouble())
                put("skinG", state.skinG.toDouble())
                put("skinB", state.skinB.toDouble())
                put("identity", JSONObject().apply {
                    put("faceWidth", state.identity.faceWidth.toDouble())
                    put("jawWidth", state.identity.jawWidth.toDouble())
                    put("noseProminence", state.identity.noseProminence.toDouble())
                    put("browRidge", state.identity.browRidge.toDouble())
                    put("faceLength", state.identity.faceLength.toDouble())
                })
                put("expression", JSONObject().apply {
                    put("jawOpen", state.expression.jawOpen.toDouble())
                    put("mouthSmile", state.expression.mouthSmile.toDouble())
                    put("mouthFunnel", state.expression.mouthFunnel.toDouble())
                    put("browRaise", state.expression.browRaise.toDouble())
                    put("eyeBlinkLeft", state.expression.eyeBlinkLeft.toDouble())
                    put("eyeBlinkRight", state.expression.eyeBlinkRight.toDouble())
                    put("tongueOut", state.expression.tongueOut.toDouble())
                })
                put("pose", JSONObject().apply {
                    put("yawDeg", state.pose.yawDeg.toDouble())
                    put("pitchDeg", state.pose.pitchDeg.toDouble())
                    put("rollDeg", state.pose.rollDeg.toDouble())
                    put("gazeYawDeg", state.pose.gazeYawDeg.toDouble())
                    put("gazePitchDeg", state.pose.gazePitchDeg.toDouble())
                })
            }.toString()

            val conn = (URL("${getBaseUrl()}/api/v1/sessions").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 5_000
                readTimeout = 8_000
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
            conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            val respStr = (if (code in 200..299) conn.inputStream else conn.errorStream)
                ?.bufferedReader()?.readText().orEmpty()
            conn.disconnect()
            if (code !in 200..299) {
                return Result.failure(IllegalStateException("HTTP $code: ${respStr.take(80)}"))
            }
            val id = JSONObject(respStr).optInt("id", 0)
            Result.success(id)
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }
}
