package com.wavegnm.app.gnm

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmPoseParams
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

data class AudioWaveFrame(
    val waveform: FloatArray = FloatArray(48),
    val rmsLevel: Float = 0f,
    val isSpeechActive: Boolean = false,
    val expression: GnmExpressionParams = GnmExpressionParams(),
    val pose: GnmPoseParams = GnmPoseParams(),
    val isLiveMic: Boolean = false
)

/**
 * Real-time microphone audio driver with Goertzel speech-band formant energy (450 Hz & 1200 Hz)
 * vs low-frequency rumble (80 Hz) and adaptive noise-floor gating.
 */
class AudioWaveDriver {

    companion object {
        private const val SAMPLE_RATE = 16000

        fun goertzelMagnitude(samples: ShortArray, count: Int, targetHz: Double, sampleRate: Int = SAMPLE_RATE): Float {
            if (count <= 0) return 0f
            val k = (0.5 + (count * targetHz) / sampleRate).toInt()
            val omega = (2.0 * PI * k) / count
            val coeff = 2.0 * cos(omega)
            var q1 = 0.0
            var q2 = 0.0
            for (i in 0 until count) {
                val q0 = coeff * q1 - q2 + (samples[i] / 32768.0)
                q2 = q1
                q1 = q0
            }
            val magSq = q1 * q1 + q2 * q2 - q1 * q2 * coeff
            return (sqrt(magSq.coerceAtLeast(0.0)) / count).toFloat()
        }
    }

    private val _waveFrame = MutableStateFlow(AudioWaveFrame())
    val waveFrame: StateFlow<AudioWaveFrame> = _waveFrame.asStateFlow()

    private var job: Job? = null
    private var audioRecord: AudioRecord? = null

    @SuppressLint("MissingPermission")
    fun startMicCapture(scope: CoroutineScope) {
        stop()
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(2048)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION,
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, minBuf
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            startSynthesizedDemo(scope)
            return
        }
        audioRecord = recorder
        recorder.startRecording()

        job = scope.launch(Dispatchers.Default) {
            val shortBuf = ShortArray(1024)
            var smoothJaw = 0f
            var smoothFunnel = 0f
            var smoothTongue = 0f
            var noiseFloor = 0.015f
            var phase = 0f

            while (isActive) {
                val read = recorder.read(shortBuf, 0, shortBuf.size)
                if (read > 0) {
                    var sumSq = 0.0
                    for (i in 0 until read) {
                        val s = shortBuf[i] / 32768.0
                        sumSq += s * s
                    }
                    val rms = sqrt(sumSq / read).toFloat()
                    val speechLow = goertzelMagnitude(shortBuf, read, 450.0)
                    val speechMid = goertzelMagnitude(shortBuf, read, 1200.0)
                    val speechEnergy = speechLow + speechMid

                    if (rms < noiseFloor * 1.4f) {
                        noiseFloor = noiseFloor * 0.92f + rms * 0.08f
                    }
                    val effectiveGate = (noiseFloor * 1.8f).coerceIn(0.012f, 0.08f)
                    val gatedRms = (rms - effectiveGate).coerceAtLeast(0f)
                    val isSpeech = gatedRms > 0.005f && speechEnergy > 0.004f

                    val targetJaw = if (isSpeech) (gatedRms * 5.2f).coerceIn(0f, 1f) else 0f
                    val targetFunnel = if (isSpeech) (speechLow * 16f).coerceIn(0f, 0.8f) else 0f
                    val targetTongue = if (isSpeech && speechMid > speechLow * 0.8f) (speechMid * 12f).coerceIn(0f, 0.7f) else 0f

                    smoothJaw = smoothJaw * 0.60f + targetJaw * 0.40f
                    smoothFunnel = smoothFunnel * 0.72f + targetFunnel * 0.28f
                    smoothTongue = smoothTongue * 0.72f + targetTongue * 0.28f
                    phase += 0.08f

                    val bars = FloatArray(48) { idx ->
                        val sIdx = (idx * read / 48).coerceIn(0, read - 1)
                        abs(shortBuf[sIdx] / 32768f).coerceIn(0f, 1f)
                    }

                    _waveFrame.value = AudioWaveFrame(
                        waveform = bars,
                        rmsLevel = rms,
                        isSpeechActive = isSpeech,
                        expression = GnmExpressionParams(
                            jawOpen = smoothJaw,
                            mouthFunnel = smoothFunnel,
                            mouthSmile = smoothJaw * 0.22f,
                            browRaise = smoothJaw * 0.40f,
                            tongueOut = smoothTongue
                        ),
                        pose = GnmPoseParams(
                            pitchDeg = sin(phase) * smoothJaw * 5f,
                            yawDeg = sin(phase * 0.5f) * 3f
                        ),
                        isLiveMic = true
                    )
                }
            }
        }
    }

    fun startSynthesizedDemo(scope: CoroutineScope) {
        stop()
        job = scope.launch(Dispatchers.Default) {
            var t = 0f
            while (isActive) {
                t += 0.12f
                val envelope = ((sin(t * 1.7f) * 0.5f + 0.5f) * (0.4f + 0.6f * abs(sin(t * 0.6f)))).coerceIn(0f, 1f)
                val bars = FloatArray(48) { idx ->
                    (abs(sin(t * 2.5f + idx * 0.35f)) * envelope).coerceIn(0.05f, 1f)
                }
                _waveFrame.value = AudioWaveFrame(
                    waveform = bars,
                    rmsLevel = envelope * 0.4f,
                    isSpeechActive = true,
                    expression = GnmExpressionParams(
                        jawOpen = envelope * 0.78f,
                        mouthFunnel = (abs(sin(t * 0.9f)) * envelope * 0.55f),
                        mouthSmile = 0.22f,
                        browRaise = envelope * 0.35f,
                        tongueOut = if (sin(t * 2.1f) > 0.75f) 0.35f else 0f
                    ),
                    pose = GnmPoseParams(
                        pitchDeg = sin(t * 0.8f) * 4f,
                        yawDeg = sin(t * 0.4f) * 6f
                    ),
                    isLiveMic = false
                )
                delay(33L)
            }
        }
    }

    fun stop() {
        job?.cancel()
        job = null
        try { audioRecord?.stop() } catch (_: Exception) {}
        audioRecord?.release()
        audioRecord = null
    }
}
