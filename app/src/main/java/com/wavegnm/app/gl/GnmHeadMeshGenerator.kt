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
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Loads the real exported google/GNM v4 Head mesh (assets/gnm_head_mobile.bin:
 * 17,821 vertices, 35,324 triangles, 7 anatomical regions, 6 identity + 6 expression bases)
 * when Context is provided, with a lightweight procedural fallback for JVM unit tests.
 */
class GnmHeadMeshGenerator(context: Context? = null) {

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

    private var numVertices: Int = 0
    private var numTriangles: Int = 0
    private var numIdBasis: Int = 0
    private var numExprBasis: Int = 0

    private lateinit var templatePositions: FloatArray
    private lateinit var regionIds: ByteArray
    private lateinit var triIndices: ShortArray
    private lateinit var wireIndices: ShortArray
    private lateinit var idBasis: FloatArray
    private lateinit var exprBasis: FloatArray

    var isRealGnmMesh: Boolean = false
        private set

    init {
        val loaded = context?.let { ctx ->
            try {
                ctx.assets.open("gnm_head_mobile.bin").use { parseGnmBinary(it) }
            } catch (_: Exception) {
                false
            }
        } ?: false

        if (!loaded) {
            initProceduralFallback()
        }
    }

    private fun parseGnmBinary(stream: InputStream): Boolean {
        val bytes = stream.readBytes()
        if (bytes.size < 20) return false
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if (buf.get().toInt().toChar() != 'G' ||
            buf.get().toInt().toChar() != 'N' ||
            buf.get().toInt().toChar() != 'M' ||
            buf.get().toInt().toChar() != '1'
        ) return false

        numVertices = buf.int
        numTriangles = buf.int
        numIdBasis = buf.int
        numExprBasis = buf.int

        templatePositions = FloatArray(numVertices * 3)
        buf.asFloatBuffer().get(templatePositions)
        buf.position(buf.position() + numVertices * 3 * 4)

        regionIds = ByteArray(numVertices)
        buf.get(regionIds)

        triIndices = ShortArray(numTriangles * 3)
        buf.asShortBuffer().get(triIndices)
        buf.position(buf.position() + numTriangles * 3 * 2)

        idBasis = FloatArray(numIdBasis * numVertices * 3)
        for (i in idBasis.indices) {
            idBasis[i] = halfToFloat(buf.short)
        }

        exprBasis = FloatArray(numExprBasis * numVertices * 3)
        for (i in exprBasis.indices) {
            exprBasis[i] = halfToFloat(buf.short)
        }

        wireIndices = buildWireframeIndices(triIndices)
        isRealGnmMesh = true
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
            while ((m and 0x0400) == 0) {
                m = m shl 1
                e--
            }
            m = m and 0x03FF
            return java.lang.Float.intBitsToFloat(sign or (e shl 23) or (m shl 13))
        } else if (exp == 31) {
            return java.lang.Float.intBitsToFloat(sign or 0x7F800000 or (mant shl 13))
        }
        return java.lang.Float.intBitsToFloat(sign or ((exp + (127 - 15)) shl 23) or (mant shl 13))
    }

    fun generate(state: GnmHeadState): MeshBuffers {
        val positions = templatePositions.copyOf()
        val id = state.identity
        val exp = state.expression
        val mode = state.renderMode

        if (isRealGnmMesh) {
            val idWeights = floatArrayOf(
                id.faceWidth,
                id.jawWidth,
                id.noseProminence,
                id.browRidge,
                id.faceLength,
                0f
            )
            val expWeights = floatArrayOf(
                exp.jawOpen,
                exp.mouthSmile,
                exp.mouthFunnel,
                exp.eyeBlinkLeft,
                exp.eyeBlinkRight,
                exp.tongueOut
            )
            val stride = numVertices * 3
            for (k in 0 until minOf(numIdBasis, idWeights.size)) {
                val w = idWeights[k]
                if (abs(w) > 1e-4f) {
                    val base = k * stride
                    for (i in 0 until stride) {
                        positions[i] += w * idBasis[base + i]
                    }
                }
            }
            for (k in 0 until minOf(numExprBasis, expWeights.size)) {
                val w = expWeights[k]
                if (abs(w) > 1e-4f) {
                    val base = k * stride
                    for (i in 0 until stride) {
                        positions[i] += w * exprBasis[base + i]
                    }
                }
            }
        } else {
            // Procedural fallback (used in JVM unit tests without AssetManager)
            for (i in 0 until numVertices) {
                val bx = positions[i * 3]
                val by = positions[i * 3 + 1]
                val bz = positions[i * 3 + 2]
                positions[i * 3] = bx * (1f + id.faceWidth * 0.14f)
                positions[i * 3 + 1] = by * (1f + id.faceLength * 0.10f) -
                    (if (by < -0.18f && bz > 0.25f) exp.jawOpen * 0.14f else 0f)
                positions[i * 3 + 2] = bz
            }
        }

        val colors = FloatArray(numVertices * 3)
        for (i in 0 until numVertices) {
            val c = regionColor(regionIds[i].toInt(), mode)
            colors[i * 3] = c[0]
            colors[i * 3 + 1] = c[1]
            colors[i * 3 + 2] = c[2]
        }

        val normals = computeVertexNormals(positions, triIndices)
        return MeshBuffers(positions, normals, colors, triIndices, wireIndices)
    }

    fun exportToObj(state: GnmHeadState): String {
        val mesh = generate(state)
        val sb = StringBuilder(128 * 1024)
        sb.appendLine("# WaveGNM 3D Head Export (google/GNM v4 Head, vertices=$numVertices)")
        val vCount = mesh.positions.size / 3
        for (i in 0 until vCount) {
            sb.append("v ")
                .append(mesh.positions[i * 3]).append(' ')
                .append(mesh.positions[i * 3 + 1]).append(' ')
                .append(mesh.positions[i * 3 + 2]).append('\n')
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
            val a = indices[i]
            val b = indices[i + 1]
            val c = indices[i + 2]
            wire[w++] = a; wire[w++] = b
            wire[w++] = b; wire[w++] = c
            wire[w++] = c; wire[w++] = a
        }
        return wire
    }

    private fun initProceduralFallback() {
        val latSteps = 28
        val lonSteps = 32
        val rows = latSteps + 1
        val cols = lonSteps + 1
        numVertices = rows * cols
        templatePositions = FloatArray(numVertices * 3)
        regionIds = ByteArray(numVertices)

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
                val i0 = r * cols + c
                val i1 = i0 + 1
                val i2 = (r + 1) * cols + c
                val i3 = i2 + 1
                idxList.add(i0.toShort()); idxList.add(i2.toShort()); idxList.add(i1.toShort())
                idxList.add(i1.toShort()); idxList.add(i2.toShort()); idxList.add(i3.toShort())
            }
        }
        triIndices = idxList.toShortArray()
        numTriangles = triIndices.size / 3
        wireIndices = buildWireframeIndices(triIndices)
        numIdBasis = 0
        numExprBasis = 0
        idBasis = FloatArray(0)
        exprBasis = FloatArray(0)
        isRealGnmMesh = false
    }

    private fun computeVertexNormals(positions: FloatArray, indices: ShortArray): FloatArray {
        val normals = FloatArray(positions.size)
        for (i in indices.indices step 3) {
            val i0 = (indices[i].toInt() and 0xFFFF) * 3
            val i1 = (indices[i + 1].toInt() and 0xFFFF) * 3
            val i2 = (indices[i + 2].toInt() and 0xFFFF) * 3
            val ax = positions[i1] - positions[i0]
            val ay = positions[i1 + 1] - positions[i0 + 1]
            val az = positions[i1 + 2] - positions[i0 + 2]
            val bx = positions[i2] - positions[i0]
            val by = positions[i2 + 1] - positions[i0 + 1]
            val bz = positions[i2 + 2] - positions[i0 + 2]
            val nx = ay * bz - az * by
            val ny = az * bx - ax * bz
            val nz = ax * by - ay * bx
            normals[i0] += nx; normals[i0 + 1] += ny; normals[i0 + 2] += nz
            normals[i1] += nx; normals[i1 + 1] += ny; normals[i1 + 2] += nz
            normals[i2] += nx; normals[i2 + 1] += ny; normals[i2 + 2] += nz
        }
        for (i in normals.indices step 3) {
            val len = sqrt(normals[i] * normals[i] + normals[i + 1] * normals[i + 1] + normals[i + 2] * normals[i + 2])
            if (len > 1e-6f) {
                normals[i] /= len
                normals[i + 1] /= len
                normals[i + 2] /= len
            } else {
                normals[i + 2] = 1f
            }
        }
        return normals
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
