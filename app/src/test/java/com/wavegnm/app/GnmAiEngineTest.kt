package com.wavegnm.app

import com.wavegnm.app.gnm.AudioWaveDriver
import com.wavegnm.app.gnm.GnmAiEngine
import com.wavegnm.app.model.RenderMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class GnmAiEngineTest {

    @Test
    fun providerAutoDetectionMatchesWaveGuardPrefixes() {
        assertEquals(VisionConfig.Provider.GEMINI, VisionConfig.detectProvider("AIzaSyDummyKey123"))
        assertEquals(VisionConfig.Provider.HUGGINGFACE, VisionConfig.detectProvider("hf_DummyKey123"))
        assertEquals(VisionConfig.Provider.GROK, VisionConfig.detectProvider("xai-DummyKey123"))
        assertEquals(VisionConfig.Provider.OPENROUTER, VisionConfig.detectProvider("sk-or-v1-DummyKey"))
        assertEquals(VisionConfig.Provider.GROQ, VisionConfig.detectProvider("gsk_DummyKey123"))
        assertEquals(VisionConfig.Provider.ANTHROPIC, VisionConfig.detectProvider("sk-ant-DummyKey123"))
        assertEquals(VisionConfig.Provider.OPENAI, VisionConfig.detectProvider("sk-proj-DummyKey123"))
    }

    @Test
    fun aiJsonParserExtractsClampedGnmParameters() {
        val settings = VisionConfig.Settings(
            provider = VisionConfig.Provider.GEMINI,
            apiKey = "AIzaTest",
            baseUrl = VisionConfig.Provider.GEMINI.defaultUrl,
            model = VisionConfig.Provider.GEMINI.defaultModel
        )
        val engine = GnmAiEngine(settings)
        val raw = """
            ```json
            {"faceDetected":true,"identity":{"faceWidth":0.4,"jawWidth":-0.2},"expression":{"jawOpen":0.75,"mouthSmile":0.5,"tongueOut":1.8},"pose":{"yawDeg":18.0,"pitchDeg":-5.0,"gazeYawDeg":10.0}}
            ```
        """.trimIndent()
        val parsed = engine.parseGnmJson(raw, RenderMode.SHADED)
        assertEquals(0.4f, parsed.headState.identity.faceWidth, 0.001f)
        assertEquals(0.75f, parsed.headState.expression.jawOpen, 0.001f)
        assertEquals(1.0f, parsed.headState.expression.tongueOut, 0.001f) // clamped
        assertEquals(18.0f, parsed.headState.pose.yawDeg, 0.001f)
        assertEquals(10.0f, parsed.headState.pose.gazeYawDeg, 0.001f)
    }

    @Test
    fun goertzelSpeechBandDetects450HzOverSilence() {
        val samples = ShortArray(1024) { i ->
            (sin(2.0 * PI * 450.0 * i / 16000.0) * 16000.0).toInt().toShort()
        }
        val speechMag = AudioWaveDriver.goertzelMagnitude(samples, samples.size, 450.0)
        val offMag = AudioWaveDriver.goertzelMagnitude(samples, samples.size, 2500.0)
        assertTrue("Expected 450Hz tone magnitude > 0.1, got $speechMag", speechMag > 0.1f)
        assertTrue("Expected 450Hz > 2500Hz", speechMag > offMag * 5f)
    }
}
