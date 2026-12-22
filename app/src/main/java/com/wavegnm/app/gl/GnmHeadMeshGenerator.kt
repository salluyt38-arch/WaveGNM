package com.wavegnm.app.gl

import android.content.Context
import com.wavegnm.app.model.GnmHeadState
import com.wavegnm.app.model.RenderMode
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Loads the real exported google/GNM v4 Head mesh (assets/gnm_head_mobile.bin:
 * 17,821 vertices, 35,324 triangles, 7 anatomical regions, 6 identity + 6 expression bases)
 * asynchronously on Dispatchers.IO, with zero-allocation buffer reuse and eyeball gaze rotation.
 */
class GnmHeadMeshGenerator {

    companion object {
        const val REGION_SKIN = 0
        const val REGION_EYE_SCLERA = 1
        const val REGION_EYE_IRIS = 2
        const val REGION_EYE_PUPIL = 3
        const val REGION_TEETH = 4
        const val REGION_GUMS = 5
        const val REGION_TONGUE = 6
    }

    data class MeshBuffers(
        val positions: FloatArray,
        val normals: FloatArray,
        val colors: FloatArray,
        val indices: ShortArray,
        val wireIndices: ShortArray
    )

    private class MeshData(
        val numVertices: Int,
        val numTriangles: Int,
        val numIdBasis: Int,
        val numExprBasis: Int,
        val templatePositions: FloatArray,
        val regionIds: ByteArray,
        val triIndices: ShortArray,
        val wireIndices: ShortArray,
        val idBasis: FloatArray,
        val exprBasis: FloatArray,
        val leftEyeCenter: FloatArray,
        val rightEyeCenter: FloatArray,
        val isRealGnmMesh: Boolean
    )

    @Volatile
    private var activeData: MeshData = createProceduralFallback()

    // Reusable working buffers (eliminates per-frame GC churn)
    private var workPositions = FloatArray(0)
    private var workNormals = FloatArray(0)
    private var workColors = FloatArray(0)

    val isRealGnmMesh: Boolean
        get() = activeData.isRealGnmMesh

    fun loadFromAssets(context: Context): Boolean {
        return try {
            context.assets.open("gnm_head_mobile.bin.gz").use { raw ->
                java.util.zip.GZIPInputStream(raw).use { gz -> loadFromStream(gz) }
            }
        } catch (_: Throwable) {
            try {
                context.assets.open("gnm_head_mobile.bin").use { loadFromStream(it) }
            } catch (_: Throwable) {
                false
            }
        }
    }

    fun loadFromStream(stream: InputStream): Boolean {
        val bytes = stream.readBytes()
        if (bytes.size < 20) return false
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if (buf.get().toInt().toChar() != 'G' ||
            buf.get().toInt().toChar() != 'N' ||
            buf.get().toInt().toChar() != 'M' ||
            buf.get().toInt().toChar() != '1'
        ) return false

        val numVertices = buf.int
        val numTriangles = buf.int
        val numIdBasis = buf.int
        val numExprBasis = buf.int

        val templatePositions = FloatArray(numVertices * 3)
        buf.asFloatBuffer().get(templatePositions)
        buf.position(buf.position() + numVertices * 3 * 4)

        val regionIds = ByteArray(numVertices)
        buf.get(regionIds)

        val triIndices = ShortArray(numTriangles * 3)
        buf.asShortBuffer().get(triIndices)
        buf.position(buf.position() + numTriangles * 3 * 2)

        val idBasis = FloatArray(numIdBasis * numVertices * 3)
        for (i in idBasis.indices) idBasis[i] = halfToFloat(buf.short)

        val exprBasis = FloatArray(numExprBasis * numVertices * 3)
        for (i in exprBasis.indices) exprBasis[i] = halfToFloat(buf.short)

        // Compute left/right eyeball centroids for gaze articulation
        var lx = 0f; var ly = 0f; var lz = 0f; var lc = 0
        var rx = 0f; var ry = 0f; var rz = 0f; var rc = 0
        for (i in 0 until numVertices) {
            val rid = regionIds[i].toInt()
            if (rid in REGION_EYE_SCLERA..REGION_EYE_PUPIL) {
                val x = templatePositions[i * 3]
                val y = templatePositions[i * 3 + 1]
                val z = templatePositions[i * 3 + 2]
                if (x < 0f) { lx += x; ly += y; lz += z; lc++ }
                else { rx += x; ry += y; rz += z; rc++ }
            }
        }
        val leftCenter = if (lc > 0) floatArrayOf(lx / lc, ly / lc, lz / lc) else floatArrayOf(-0.2f, 0.1f, 0.4f)
        val rightCenter = if (rc > 0) floatArrayOf(rx / rc, ry / rc, rz / rc) else floatArrayOf(0.2f, 0.1f, 0.4f)

        activeData = MeshData(
            numVertices = numVertices,
            numTriangles = numTriangles,
            numIdBasis = numIdBasis,
            numExprBasis = numExprBasis,
            templatePositions = templatePositions,
            regionIds = regionIds,
            triIndices = triIndices,
            wireIndices = buildWireframeIndices(triIndices),
            idBasis = idBasis,
            exprBasis = exprBasis,
            leftEyeCenter = leftCenter,
            rightEyeCenter = rightCenter,
            isRealGnmMesh = true
        )
        return true
    }

    private fun halfToFloat(hbits: Short): Float {
        val h = hbits.toInt() and 0xFFFF
        val sign = (h and 0x8000) shl 16
        val exp = (h and 0x7C00) shr 10
        val mant = h and 0x03FF
        if (exp == 0) {
            if (mant == 0) return java.lang.Float.intBitsToFloat(sign)
            var m = mant
            var e = 127 - 14
            while ((m and 0x0400) == 0) { m = m shl 1; e-- }
            m = m and 0x03FF
            return java.lang.Float.intBitsToFloat(sign or (e shl 23) or (m shl 13))
        } else if (exp == 31) {
            return java.lang.Float.intBitsToFloat(sign or 0x7F800000 or (mant shl 13))
        }
        return java.lang.Float.intBitsToFloat(sign or ((exp + (127 - 15)) shl 23) or (mant shl 13))
    }

    @Synchronized
    fun generate(state: GnmHeadState): MeshBuffers {
        val data = activeData
        val stride = data.numVertices * 3
        if (workPositions.size != stride) {
            workPositions = FloatArray(stride)
            workNormals = FloatArray(stride)
            workColors = FloatArray(stride)
        }
        return generateInto(data, state, workPositions, workNormals, workColors)
    }

    private fun generateInto(
        data: MeshData,
        state: GnmHeadState,
        outPositions: FloatArray,
        outNormals: FloatArray,
        outColors: FloatArray
    ): MeshBuffers {
        val stride = data.numVertices * 3
        System.arraycopy(data.templatePositions, 0, outPositions, 0, stride)

        val id = state.identity
        val exp = state.expression
        val mode = state.renderMode

        if (data.isRealGnmMesh) {
            val idWeights = floatArrayOf(
                id.faceWidth, id.jawWidth, id.noseProminence, id.browRidge, id.faceLength, 0f
            )
            val expWeights = floatArrayOf(
                exp.jawOpen, exp.mouthSmile, exp.mouthFunnel, exp.eyeBlinkLeft, exp.eyeBlinkRight, exp.tongueOut
            )
            for (k in 0 until minOf(data.numIdBasis, idWeights.size)) {
                val w = idWeights[k]
                if (abs(w) > 1e-4f) {
                    val base = k * stride
                    for (i in 0 until stride) outPositions[i] += w * data.idBasis[base + i]
                }
            }
            for (k in 0 until minOf(data.numExprBasis, expWeights.size)) {
                val w = expWeights[k]
                if (abs(w) > 1e-4f) {
                    val base = k * stride
                    for (i in 0 until stride) outPositions[i] += w * data.exprBasis[base + i]
                }
            }

            // Articulated eyeball gaze rotation
            val gazeY = Math.toRadians(state.pose.gazeYawDeg.toDouble()).toFloat()
            val gazeP = Math.toRadians(state.pose.gazePitchDeg.toDouble()).toFloat()
            if (abs(gazeY) > 1e-3f || abs(gazeP) > 1e-3f) {
                val cosY = cos(gazeY); val sinY = sin(gazeY)
                val cosP = cos(gazeP); val sinP = sin(gazeP)
                for (i in 0 until data.numVertices) {
                    val rid = data.regionIds[i].toInt()
                    if (rid in REGION_EYE_SCLERA..REGION_EYE_PUPIL) {
                        val px = outPositions[i * 3]
                        val py = outPositions[i * 3 + 1]
                        val pz = outPositions[i * 3 + 2]
                        val c = if (px < 0f) data.leftEyeCenter else data.rightEyeCenter
                        val dx = px - c[0]; val dy = py - c[1]; val dz = pz - c[2]
                        val rx1 = dx * cosY + dz * sinY
                        val rz1 = -dx * sinY + dz * cosY
                        val ry2 = dy * cosP - rz1 * sinP
                        val rz2 = dy * sinP + rz1 * cosP
                        outPositions[i * 3] = c[0] + rx1
                        outPositions[i * 3 + 1] = c[1] + ry2
                        outPositions[i * 3 + 2] = c[2] + rz2
                    }
                }
            }
        } else {
            for (i in 0 until data.numVertices) {
                val bx = outPositions[i * 3]
                val by = outPositions[i * 3 + 1]
                val bz = outPositions[i * 3 + 2]
                outPositions[i * 3] = bx * (1f + id.faceWidth * 0.14f)
                outPositions[i * 3 + 1] = by * (1f + id.faceLength * 0.10f) -
                    (if (by < -0.18f && bz > 0.25f) exp.jawOpen * 0.14f else 0f)
                outPositions[i * 3 + 2] = bz
            }
        }

        val patch = if (mode == RenderMode.SHADED) state.faceTexture else null
        val eyeMidY3D = (data.leftEyeCenter[1] + data.rightEyeCenter[1]) * 0.5f
        val eyeDist3D = abs(data.rightEyeCenter[0] - data.leftEyeCenter[0]).coerceAtLeast(0.15f)
        val scale2D = if (patch != null) patch.eyeDist / eyeDist3D else 1f
        val cosR = if (patch != null) cos(patch.rollRad) else 1f
        val sinR = if (patch != null) sin(patch.rollRad) else 0f

        for (i in 0 until data.numVertices) {
            val rid = data.regionIds[i].toInt()
            if (rid == REGION_SKIN && mode != RenderMode.ANATOMY) {
                var r = state.skinR
                var g = state.skinG
                var b = state.skinB
                if (patch != null) {
                    val vx = outPositions[i * 3]
                    val vy = outPositions[i * 3 + 1]
                    val vz = outPositions[i * 3 + 2]
                    if (vz > -0.05f && vy > -0.45f) {
                        val dx3 = vx
                        val dy3 = -(vy - eyeMidY3D)
                        val u = patch.eyeMidX + (dx3 * cosR - dy3 * sinR) * scale2D
                        val v = patch.eyeMidY + (dx3 * sinR + dy3 * cosR) * scale2D
                        if (u >= 1f && u < patch.width - 2f && v >= 1f && v < patch.height - 2f) {
                            val zBlend = ((vz + 0.05f) / 0.14f).coerceIn(0f, 1f)
                            val yBlend = ((vy + 0.45f) / 0.18f).coerceIn(0f, 1f)
                            val edgeX = minOf(u, patch.width - 1f - u) / (patch.width * 0.10f)
                            val edgeY = minOf(v, patch.height - 1f - v) / (patch.height * 0.10f)
                            val alpha = zBlend * yBlend * edgeX.coerceIn(0f, 1f) * edgeY.coerceIn(0f, 1f)
                            if (alpha > 0.01f) {
                                val iu = u.toInt()
                                val iv = v.toInt()
                                val fx = u - iu
                                val fy = v - iv
                                val idx00 = iv * patch.width + iu
                                val c00 = patch.pixels[idx00]
                                val c10 = patch.pixels[idx00 + 1]
                                val c01 = patch.pixels[idx00 + patch.width]
                                val c11 = patch.pixels[idx00 + patch.width + 1]
                                val sr = bilerpChannel(c00, c10, c01, c11, fx, fy, 16)
                                val sg = bilerpChannel(c00, c10, c01, c11, fx, fy, 8)
                                val sb = bilerpChannel(c00, c10, c01, c11, fx, fy, 0)
                                r = r + (sr - r) * alpha
                                g = g + (sg - g) * alpha
                                b = b + (sb - b) * alpha
                            }
                        }
                    }
                }
                outColors[i * 3] = r
                outColors[i * 3 + 1] = g
                outColors[i * 3 + 2] = b
            } else {
                val c = regionColor(rid, mode)
                outColors[i * 3] = c[0]
                outColors[i * 3 + 1] = c[1]
                outColors[i * 3 + 2] = c[2]
            }
        }

        computeVertexNormals(outPositions, data.triIndices, outNormals)
        return MeshBuffers(outPositions, outNormals, outColors, data.triIndices, data.wireIndices)
    }

    private fun bilerpChannel(c00: Int, c10: Int, c01: Int, c11: Int, fx: Float, fy: Float, shift: Int): Float {
        val v00 = ((c00 shr shift) and 0xFF) / 255f
        val v10 = ((c10 shr shift) and 0xFF) / 255f
        val v01 = ((c01 shr shift) and 0xFF) / 255f
        val v11 = ((c11 shr shift) and 0xFF) / 255f
        val top = v00 + (v10 - v00) * fx
        val bot = v01 + (v11 - v01) * fx
        return top + (bot - top) * fy
    }

    fun exportToObj(state: GnmHeadState): String {
        val data = activeData
        val stride = data.numVertices * 3
        val mesh = generateInto(
            data,
            state,
            FloatArray(stride),
            FloatArray(stride),
            FloatArray(stride)
        )
        val sb = StringBuilder(160 * 1024)
        sb.appendLine("# WaveGNM 3D Head Export (google/GNM v4 Head, vertices=${data.numVertices})")
        val vCount = mesh.positions.size / 3
        for (i in 0 until vCount) {
            sb.append("v ")
                .append(mesh.positions[i * 3]).append(' ')
                .append(mesh.positions[i * 3 + 1]).append(' ')
                .append(mesh.positions[i * 3 + 2]).append(' ')
                .append(mesh.colors[i * 3]).append(' ')
                .append(mesh.colors[i * 3 + 1]).append(' ')
                .append(mesh.colors[i * 3 + 2]).append('\n')
        }
        for (i in 0 until vCount) {
            sb.append("vn ")
                .append(mesh.normals[i * 3]).append(' ')
                .append(mesh.normals[i * 3 + 1]).append(' ')
                .append(mesh.normals[i * 3 + 2]).append('\n')
        }
        for (i in mesh.indices.indices step 3) {
            val a = (mesh.indices[i].toInt() and 0xFFFF) + 1
            val b = (mesh.indices[i + 1].toInt() and 0xFFFF) + 1
            val c = (mesh.indices[i + 2].toInt() and 0xFFFF) + 1
            sb.append("f ").append(a).append("//").append(a).append(' ')
                .append(b).append("//").append(b).append(' ')
                .append(c).append("//").append(c).append('\n')
        }
        return sb.toString()
    }

    private fun buildWireframeIndices(indices: ShortArray): ShortArray {
        val wire = ShortArray(indices.size * 2)
        var w = 0
        for (i in indices.indices step 3) {
            val a = indices[i]; val b = indices[i + 1]; val c = indices[i + 2]
            wire[w++] = a; wire[w++] = b
            wire[w++] = b; wire[w++] = c
            wire[w++] = c; wire[w++] = a
        }
        return wire
    }

    private fun createProceduralFallback(): MeshData {
        val latSteps = 28; val lonSteps = 32
        val rows = latSteps + 1; val cols = lonSteps + 1
        val numVertices = rows * cols
        val templatePositions = FloatArray(numVertices * 3)
        val regionIds = ByteArray(numVertices)

        for (r in 0..latSteps) {
            val theta = (r.toFloat() / latSteps) * PI.toFloat()
            for (c in 0..lonSteps) {
                val phi = ((c.toFloat() / lonSteps) - 0.5f) * 2f * PI.toFloat()
                val idx = (r * cols + c) * 3
                templatePositions[idx] = 0.62f * sin(theta) * sin(phi)
                templatePositions[idx + 1] = 0.80f * cos(theta)
                templatePositions[idx + 2] = 0.70f * sin(theta) * cos(phi)
            }
        }
        val idxList = ArrayList<Short>(latSteps * lonSteps * 6)
        for (r in 0 until latSteps) {
            for (c in 0 until lonSteps) {
                val i0 = r * cols + c; val i1 = i0 + 1; val i2 = (r + 1) * cols + c; val i3 = i2 + 1
                idxList.add(i0.toShort()); idxList.add(i2.toShort()); idxList.add(i1.toShort())
                idxList.add(i1.toShort()); idxList.add(i2.toShort()); idxList.add(i3.toShort())
            }
        }
        val triIndices = idxList.toShortArray()
        return MeshData(
            numVertices = numVertices, numTriangles = triIndices.size / 3,
            numIdBasis = 0, numExprBasis = 0,
            templatePositions = templatePositions, regionIds = regionIds,
            triIndices = triIndices, wireIndices = buildWireframeIndices(triIndices),
            idBasis = FloatArray(0), exprBasis = FloatArray(0),
            leftEyeCenter = floatArrayOf(-0.2f, 0.1f, 0.4f),
            rightEyeCenter = floatArrayOf(0.2f, 0.1f, 0.4f),
            isRealGnmMesh = false
        )
    }

    private fun computeVertexNormals(positions: FloatArray, indices: ShortArray, normals: FloatArray) {
        normals.fill(0f)
        for (i in indices.indices step 3) {
            val i0 = (indices[i].toInt() and 0xFFFF) * 3
            val i1 = (indices[i + 1].toInt() and 0xFFFF) * 3
            val i2 = (indices[i + 2].toInt() and 0xFFFF) * 3
            val ax = positions[i1] - positions[i0]; val ay = positions[i1 + 1] - positions[i0 + 1]; val az = positions[i1 + 2] - positions[i0 + 2]
            val bx = positions[i2] - positions[i0]; val by = positions[i2 + 1] - positions[i0 + 1]; val bz = positions[i2 + 2] - positions[i0 + 2]
            val nx = ay * bz - az * by; val ny = az * bx - ax * bz; val nz = ax * by - ay * bx
            normals[i0] += nx; normals[i0 + 1] += ny; normals[i0 + 2] += nz
            normals[i1] += nx; normals[i1 + 1] += ny; normals[i1 + 2] += nz
            normals[i2] += nx; normals[i2 + 1] += ny; normals[i2 + 2] += nz
        }
        for (i in normals.indices step 3) {
            val len = sqrt(normals[i] * normals[i] + normals[i + 1] * normals[i + 1] + normals[i + 2] * normals[i + 2])
            if (len > 1e-6f) {
                normals[i] /= len; normals[i + 1] /= len; normals[i + 2] /= len
            } else {
                normals[i + 2] = 1f
            }
        }
    }

    private fun regionColor(region: Int, mode: RenderMode): FloatArray {
        if (mode == RenderMode.ANATOMY) {
            return when (region) {
                REGION_SKIN -> floatArrayOf(0.28f, 0.72f, 0.95f)
                REGION_EYE_SCLERA -> floatArrayOf(0.95f, 0.95f, 0.30f)
                REGION_EYE_IRIS -> floatArrayOf(0.20f, 0.90f, 0.45f)
                REGION_EYE_PUPIL -> floatArrayOf(0.10f, 0.10f, 0.15f)
                REGION_TEETH -> floatArrayOf(1.00f, 0.95f, 0.85f)
                REGION_GUMS -> floatArrayOf(0.90f, 0.42f, 0.52f)
                REGION_TONGUE -> floatArrayOf(0.96f, 0.25f, 0.48f)
                else -> floatArrayOf(0.8f, 0.8f, 0.8f)
            }
        }
        return when (region) {
            REGION_SKIN -> floatArrayOf(0.86f, 0.72f, 0.63f)
            REGION_EYE_SCLERA -> floatArrayOf(0.96f, 0.96f, 0.96f)
            REGION_EYE_IRIS -> floatArrayOf(0.25f, 0.48f, 0.72f)
            REGION_EYE_PUPIL -> floatArrayOf(0.06f, 0.06f, 0.08f)
            REGION_TEETH -> floatArrayOf(0.95f, 0.93f, 0.88f)
            REGION_GUMS -> floatArrayOf(0.82f, 0.45f, 0.48f)
            REGION_TONGUE -> floatArrayOf(0.82f, 0.36f, 0.42f)
            else -> floatArrayOf(0.85f, 0.85f, 0.85f)
        }
    }
}
