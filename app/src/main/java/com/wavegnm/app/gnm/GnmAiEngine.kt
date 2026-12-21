package com.wavegnm.app.gnm

import android.graphics.Bitmap
import android.util.Base64
import com.wavegnm.app.VisionConfig
import com.wavegnm.app.VisionConfig.Provider
import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmHeadState
import com.wavegnm.app.model.GnmIdentityParams
import com.wavegnm.app.model.GnmPoseParams
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL

data class AiAnalysisResult(
    val headState: GnmHeadState,
    val summary: String
)

/**
 * Pure cloud/custom AI API engine (WaveGuard-style HttpURLConnection client).
 * Supports Google Gemini, OpenAI-compatible (OpenAI, OpenRouter, Groq, Grok, DeepSeek, HF, Custom),
 * and Anthropic Claude using the user's own API key.
 */
class GnmAiEngine(private val settings: VisionConfig.Settings) {

    companion object {
        private const val SYSTEM_PROMPT = """
You are a 3D facial anthropometric analyzer for the google/GNM parametric 3D Head model.
Analyze the human face in the image and return ONLY valid minified JSON with this exact schema:
{"faceDetected":true,"identity":{"faceWidth":0.0,"jawWidth":0.0,"noseProminence":0.0,"browRidge":0.0,"faceLength":0.0},"expression":{"jawOpen":0.0,"mouthSmile":0.0,"mouthFunnel":0.0,"browRaise":0.0,"eyeBlinkLeft":0.0,"eyeBlinkRight":0.0,"tongueOut":0.0},"pose":{"yawDeg":0.0,"pitchDeg":0.0,"rollDeg":0.0,"gazeYawDeg":0.0,"gazePitchDeg":0.0}}
Ranges:
- identity fields: -1.0 to 1.0
- jawOpen, mouthSmile, mouthFunnel, eyeBlinkLeft, eyeBlinkRight, tongueOut: 0.0 to 1.0
- browRaise: -0.5 to 1.0
- yawDeg: -45 to 45 (head left/right), pitchDeg: -35 to 35 (up/down), rollDeg: -35 to 35
- gazeYawDeg, gazePitchDeg: -25 to 25
Return ONLY JSON, no markdown or extra text."""
    }

    fun testConnection(): Result<String> {
        return try {
            val active = settings.effectiveProvider
            val raw = when (active) {
                Provider.GEMINI -> callGeminiText("Reply with ONLY: {\"ok\":true}")
                Provider.ANTHROPIC -> callAnthropicText("Reply with ONLY: {\"ok\":true}")
                else -> callOpenAiCompatibleText("Reply with ONLY: {\"ok\":true}")
            }
            if (raw.isBlank()) Result.failure(IllegalStateException("Empty response"))
            else Result.success("${active.label} (${settings.model}) connected")
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    fun analyzeFaceBitmap(bitmap: Bitmap, currentRenderMode: com.wavegnm.app.model.RenderMode): Result<AiAnalysisResult> {
        return try {
            val maxDim = 512
            val scale = (maxDim.toFloat() / maxOf(bitmap.width, bitmap.height).coerceAtLeast(1)).coerceAtMost(1f)
            val w = (bitmap.width * scale).toInt().coerceAtLeast(16)
            val h = (bitmap.height * scale).toInt().coerceAtLeast(16)
            val scaled = if (scale < 1f) Bitmap.createScaledBitmap(bitmap, w, h, true) else bitmap
            val jpegB64 = ByteArrayOutputStream().use { out ->
                scaled.compress(Bitmap.CompressFormat.JPEG, 70, out)
                Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
            }
            if (scaled !== bitmap) scaled.recycle()

            val active = settings.effectiveProvider
            val raw = when (active) {
                Provider.GEMINI -> callGeminiVision(jpegB64)
                Provider.ANTHROPIC -> callAnthropicVision(jpegB64)
                else -> callOpenAiCompatibleVision(jpegB64)
            }
            val parsed = parseGnmJson(raw, currentRenderMode)
            Result.success(parsed)
        } catch (t: Throwable) {
            Result.failure(t)
        }
    }

    internal fun parseGnmJson(rawText: String, renderMode: com.wavegnm.app.model.RenderMode): AiAnalysisResult {
        val clean = rawText.trim()
            .removePrefix("```json")
            .removePrefix("```")
            .removeSuffix("```")
            .trim()
        val start = clean.indexOf('{')
        val end = clean.lastIndexOf('}')
        if (start < 0 || end <= start) {
            throw IllegalStateException("AI did not return JSON: ${clean.take(120)}")
        }
        val root = JSONObject(clean.substring(start, end + 1))
        val detected = root.optBoolean("faceDetected", true)
        val idObj = root.optJSONObject("identity") ?: JSONObject()
        val expObj = root.optJSONObject("expression") ?: JSONObject()
        val poseObj = root.optJSONObject("pose") ?: JSONObject()

        val identity = GnmIdentityParams(
            faceWidth = idObj.optDouble("faceWidth", 0.0).toFloat().coerceIn(-1f, 1f),
            jawWidth = idObj.optDouble("jawWidth", 0.0).toFloat().coerceIn(-1f, 1f),
            noseProminence = idObj.optDouble("noseProminence", 0.0).toFloat().coerceIn(-1f, 1f),
            browRidge = idObj.optDouble("browRidge", 0.0).toFloat().coerceIn(-1f, 1f),
            faceLength = idObj.optDouble("faceLength", 0.0).toFloat().coerceIn(-1f, 1f)
        )
        val expression = GnmExpressionParams(
            jawOpen = expObj.optDouble("jawOpen", 0.0).toFloat().coerceIn(0f, 1f),
            mouthSmile = expObj.optDouble("mouthSmile", 0.0).toFloat().coerceIn(0f, 1f),
            mouthFunnel = expObj.optDouble("mouthFunnel", 0.0).toFloat().coerceIn(0f, 1f),
            browRaise = expObj.optDouble("browRaise", 0.0).toFloat().coerceIn(-0.5f, 1f),
            eyeBlinkLeft = expObj.optDouble("eyeBlinkLeft", 0.0).toFloat().coerceIn(0f, 1f),
            eyeBlinkRight = expObj.optDouble("eyeBlinkRight", 0.0).toFloat().coerceIn(0f, 1f),
            tongueOut = expObj.optDouble("tongueOut", 0.0).toFloat().coerceIn(0f, 1f)
        )
        val pose = GnmPoseParams(
            yawDeg = poseObj.optDouble("yawDeg", 0.0).toFloat().coerceIn(-45f, 45f),
            pitchDeg = poseObj.optDouble("pitchDeg", 0.0).toFloat().coerceIn(-35f, 35f),
            rollDeg = poseObj.optDouble("rollDeg", 0.0).toFloat().coerceIn(-35f, 35f),
            gazeYawDeg = poseObj.optDouble("gazeYawDeg", 0.0).toFloat().coerceIn(-25f, 25f),
            gazePitchDeg = poseObj.optDouble("gazePitchDeg", 0.0).toFloat().coerceIn(-25f, 25f)
        )
        val summary = if (detected) {
            "AI Mirror: yaw=${pose.yawDeg.toInt()}° jaw=${"%.2f".format(expression.jawOpen)} smile=${"%.2f".format(expression.mouthSmile)}"
        } else {
            "No face visible in frame"
        }
        return AiAnalysisResult(
            headState = GnmHeadState(identity = identity, expression = expression, pose = pose, renderMode = renderMode),
            summary = summary
        )
    }

    private fun callGeminiText(prompt: String): String {
        val base = settings.baseUrl.ifBlank { Provider.GEMINI.defaultUrl }.trimEnd('/')
        val url = "$base/models/${settings.model}:generateContent?key=${settings.apiKey}"
        val body = JSONObject().apply {
            put("contents", JSONArray().put(JSONObject().put("parts", JSONArray().put(JSONObject().put("text", prompt)))))
        }
        val resp = postJson(url, body.toString(), emptyMap())
        return JSONObject(resp)
            .getJSONArray("candidates").getJSONObject(0)
            .getJSONObject("content").getJSONArray("parts").getJSONObject(0)
            .getString("text")
    }

    private fun callGeminiVision(jpegB64: String): String {
        val base = settings.baseUrl.ifBlank { Provider.GEMINI.defaultUrl }.trimEnd('/')
        val url = "$base/models/${settings.model}:generateContent?key=${settings.apiKey}"
        val parts = JSONArray()
            .put(JSONObject().put("text", SYSTEM_PROMPT))
            .put(
                JSONObject().put(
                    "inlineData",
                    JSONObject().put("mimeType", "image/jpeg").put("data", jpegB64)
                )
            )
        val body = JSONObject().apply {
            put("contents", JSONArray().put(JSONObject().put("parts", parts)))
            put("generationConfig", JSONObject().put("responseMimeType", "application/json").put("temperature", 0.1))
        }
        val resp = postJson(url, body.toString(), emptyMap())
        return JSONObject(resp)
            .getJSONArray("candidates").getJSONObject(0)
            .getJSONObject("content").getJSONArray("parts").getJSONObject(0)
            .getString("text")
    }

    private fun callOpenAiCompatibleText(prompt: String): String {
        val base = settings.baseUrl.ifBlank { settings.effectiveProvider.defaultUrl }.trimEnd('/')
        val url = "$base/chat/completions"
        val body = JSONObject().apply {
            put("model", settings.model)
            put("max_tokens", 64)
            put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", prompt)))
        }
        val resp = postJson(url, body.toString(), mapOf("Authorization" to "Bearer ${settings.apiKey}"))
        return JSONObject(resp)
            .getJSONArray("choices").getJSONObject(0)
            .getJSONObject("message").getString("content")
    }

    private fun callOpenAiCompatibleVision(jpegB64: String): String {
        val base = settings.baseUrl.ifBlank { settings.effectiveProvider.defaultUrl }.trimEnd('/')
        val url = "$base/chat/completions"
        val userContent = JSONArray()
            .put(JSONObject().put("type", "text").put("text", "Analyze this face for 3D GNM avatar."))
            .put(
                JSONObject().put("type", "image_url").put(
                    "image_url",
                    JSONObject().put("url", "data:image/jpeg;base64,$jpegB64")
                )
            )
        val messages = JSONArray()
            .put(JSONObject().put("role", "system").put("content", SYSTEM_PROMPT))
            .put(JSONObject().put("role", "user").put("content", userContent))
        val body = JSONObject().apply {
            put("model", settings.model)
            put("max_tokens", 300)
            put("temperature", 0.1)
            put("messages", messages)
        }
        val resp = postJson(url, body.toString(), mapOf("Authorization" to "Bearer ${settings.apiKey}"))
        return JSONObject(resp)
            .getJSONArray("choices").getJSONObject(0)
            .getJSONObject("message").getString("content")
    }

    private fun callAnthropicText(prompt: String): String {
        val base = settings.baseUrl.ifBlank { Provider.ANTHROPIC.defaultUrl }.trimEnd('/')
        val url = "$base/messages"
        val body = JSONObject().apply {
            put("model", settings.model)
            put("max_tokens", 64)
            put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", prompt)))
        }
        val resp = postJson(
            url,
            body.toString(),
            mapOf("x-api-key" to settings.apiKey, "anthropic-version" to "2023-06-01")
        )
        return JSONObject(resp).getJSONArray("content").getJSONObject(0).getString("text")
    }

    private fun callAnthropicVision(jpegB64: String): String {
        val base = settings.baseUrl.ifBlank { Provider.ANTHROPIC.defaultUrl }.trimEnd('/')
        val url = "$base/messages"
        val content = JSONArray()
            .put(
                JSONObject().put("type", "image").put(
                    "source",
                    JSONObject().put("type", "base64").put("media_type", "image/jpeg").put("data", jpegB64)
                )
            )
            .put(JSONObject().put("type", "text").put("text", SYSTEM_PROMPT))
        val body = JSONObject().apply {
            put("model", settings.model)
            put("max_tokens", 300)
            put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", content)))
        }
        val resp = postJson(
            url,
            body.toString(),
            mapOf("x-api-key" to settings.apiKey, "anthropic-version" to "2023-06-01")
        )
        return JSONObject(resp).getJSONArray("content").getJSONObject(0).getString("text")
    }

    private fun postJson(urlStr: String, jsonBody: String, headers: Map<String, String>): String {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 12_000
            readTimeout = 20_000
            setRequestProperty("Content-Type", "application/json")
            headers.forEach { (k, v) -> setRequestProperty(k, v) }
        }
        conn.outputStream.use { it.write(jsonBody.toByteArray(Charsets.UTF_8)) }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val text = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
        conn.disconnect()
        if (code !in 200..299) {
            throw IllegalStateException("HTTP $code: ${text.take(180)}")
        }
        return text
    }
}
