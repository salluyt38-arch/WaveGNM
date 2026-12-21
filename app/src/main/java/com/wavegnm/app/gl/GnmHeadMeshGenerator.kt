package com.wavegnm.app.gl

import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmHeadState
import com.wavegnm.app.model.GnmIdentityParams
import com.wavegnm.app.model.RenderMode
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Generates an anatomically structured 3D GNM Head mesh with separate UDIM-aligned parts:
 * - Skin (cranium, face, nose, lips, jaw, neck)
 * - Left & Right Eyeballs (sclera, iris, pupil)
 * - Upper & Lower Teeth
 * - Articulated Tongue
 *
 * Designed to mirror google/GNM's disentangled Identity + Expression + Pose parameterization
 * on-device at 60 FPS without Python/JAX overhead.
 */
class GnmHeadMeshGenerator {

    companion object {
        const val LAT_STEPS = 44
        const val LON_STEPS = 48
        const val REGION_SKIN = 0
        const val REGION_EYE_SCLERA = 1
        const val REGION_EYE_IRIS = 2
        const val REGION_EYE_PUPIL = 3
        const val REGION_TEETH = 4
        const val REGION_TONGUE = 5
    }

    data class MeshBuffers(
        val positions: FloatArray,
        val normals: FloatArray,
        val colors: FloatArray,
        val indices: ShortArray,
        val wireIndices: ShortArray
    )

    private val skinBasePositions: FloatArray
    private val skinIndices: ShortArray
    private val eyeTemplatePositions: FloatArray
    private val eyeRegionIds: IntArray
    private val eyeIndices: ShortArray
    private val teethPositions: FloatArray
    private val teethIndices: ShortArray
    private val tonguePositions: FloatArray
    private val tongueIndices: ShortArray

    init {
        val (sPos, sIdx) = buildBaseHeadGrid()
        skinBasePositions = sPos
        skinIndices = sIdx

        val (ePos, eReg, eIdx) = buildEyeballGrid()
        eyeTemplatePositions = ePos
        eyeRegionIds = eReg
        eyeIndices = eIdx

        val (tPos, tIdx) = buildTeethArc()
        teethPositions = tPos
        teethIndices = tIdx

        val (tgPos, tgIdx) = buildTongueMesh()
        tonguePositions = tgPos
        tongueIndices = tgIdx
    }

    fun generate(state: GnmHeadState): MeshBuffers {
        val id = state.identity
        val exp = state.expression
        val mode = state.renderMode

        val skinCount = skinBasePositions.size / 3
        val eyeCount = eyeTemplatePositions.size / 3
        val teethCount = teethPositions.size / 3
        val tongueCount = tonguePositions.size / 3

        val totalVerts = skinCount + eyeCount * 2 + teethCount * 2 + tongueCount
        val positions = FloatArray(totalVerts * 3)
        val colors = FloatArray(totalVerts * 3)

        // 1. Deform Skin with Identity + Expression
        for (i in 0 until skinCount) {
            val bx = skinBasePositions[i * 3]
            val by = skinBasePositions[i * 3 + 1]
            val bz = skinBasePositions[i * 3 + 2]
            val deformed = deformSkinVertex(bx, by, bz, id, exp)
            positions[i * 3] = deformed[0]
            positions[i * 3 + 1] = deformed[1]
            positions[i * 3 + 2] = deformed[2]

            val c = regionColor(REGION_SKIN, mode)
            colors[i * 3] = c[0]
            colors[i * 3 + 1] = c[1]
            colors[i * 3 + 2] = c[2]
        }

        var vOffset = skinCount
        val gazeYaw = Math.toRadians(state.pose.gazeYawDeg.toDouble()).toFloat()
        val gazePitch = Math.toRadians(state.pose.gazePitchDeg.toDouble()).toFloat()
        val eyeOffsetX = 0.23f * (1f + id.faceWidth * 0.10f)
        val eyeOffsetY = 0.14f
        val eyeOffsetZ = 0.56f

        // 2. Left & Right Eyeballs
        for (side in intArrayOf(-1, 1)) {
            val cx = side * eyeOffsetX
            for (i in 0 until eyeCount) {
                val ex = eyeTemplatePositions[i * 3]
                val ey = eyeTemplatePositions[i * 3 + 1]
                val ez = eyeTemplatePositions[i * 3 + 2]
                // Rotate eyeball by gaze
                val rx1 = ex * cos(gazeYaw) + ez * sin(gazeYaw)
                val rz1 = -ex * sin(gazeYaw) + ez * cos(gazeYaw)
                val ry2 = ey * cos(gazePitch) - rz1 * sin(gazePitch)
                val rz2 = ey * sin(gazePitch) + rz1 * cos(gazePitch)

                val idx = vOffset + i
                positions[idx * 3] = cx + rx1
                positions[idx * 3 + 1] = eyeOffsetY + ry2
                positions[idx * 3 + 2] = eyeOffsetZ + rz2

                val c = regionColor(eyeRegionIds[i], mode)
                colors[idx * 3] = c[0]
                colors[idx * 3 + 1] = c[1]
                colors[idx * 3 + 2] = c[2]
            }
            vOffset += eyeCount
        }

        // 3. Upper & Lower Teeth (lower teeth articulate with jawOpen)
        val jawDrop = exp.jawOpen * 0.13f
        for (isLower in booleanArrayOf(false, true)) {
            val yShift = if (isLower) -0.255f - jawDrop else -0.175f
            val zShift = if (isLower) 0.54f - exp.jawOpen * 0.03f else 0.56f
            for (i in 0 until teethCount) {
                val idx = vOffset + i
                positions[idx * 3] = teethPositions[i * 3]
                positions[idx * 3 + 1] = teethPositions[i * 3 + 1] + yShift
                positions[idx * 3 + 2] = teethPositions[i * 3 + 2] + zShift
                val c = regionColor(REGION_TEETH, mode)
                colors[idx * 3] = c[0]
                colors[idx * 3 + 1] = c[1]
                colors[idx * 3 + 2] = c[2]
            }
            vOffset += teethCount
        }

        // 4. Articulated Tongue
        val tongueExt = exp.tongueOut * 0.14f
        val tongueDrop = -0.24f - jawDrop * 0.7f
        for (i in 0 until tongueCount) {
            val idx = vOffset + i
            positions[idx * 3] = tonguePositions[i * 3]
            positions[idx * 3 + 1] = tonguePositions[i * 3 + 1] + tongueDrop
            positions[idx * 3 + 2] = tonguePositions[i * 3 + 2] + 0.45f + tongueExt
            val c = regionColor(REGION_TONGUE, mode)
            colors[idx * 3] = c[0]
            colors[idx * 3 + 1] = c[1]
            colors[idx * 3 + 2] = c[2]
        }

        // Combine all indices with vertex offsets
        val totalIndices = skinIndices.size + eyeIndices.size * 2 + teethIndices.size * 2 + tongueIndices.size
        val indices = ShortArray(totalIndices)
        var iOffset = 0
        var baseV = 0

        System.arraycopy(skinIndices, 0, indices, iOffset, skinIndices.size)
        iOffset += skinIndices.size
        baseV += skinCount

        for (side in 0..1) {
            for (k in eyeIndices.indices) {
                indices[iOffset + k] = (eyeIndices[k].toInt() + baseV).toShort()
            }
            iOffset += eyeIndices.size
            baseV += eyeCount
        }

        for (jaw in 0..1) {
            for (k in teethIndices.indices) {
                indices[iOffset + k] = (teethIndices[k].toInt() + baseV).toShort()
            }
            iOffset += teethIndices.size
            baseV += teethCount
        }

        for (k in tongueIndices.indices) {
            indices[iOffset + k] = (tongueIndices[k].toInt() + baseV).toShort()
        }

        val normals = computeVertexNormals(positions, indices)
        val wireIndices = buildWireframeIndices(indices)
        return MeshBuffers(positions, normals, colors, indices, wireIndices)
    }

    private fun buildWireframeIndices(triIndices: ShortArray): ShortArray {
        val wire = ShortArray(triIndices.size * 2)
        var w = 0
        for (i in triIndices.indices step 3) {
            val a = triIndices[i]
            val b = triIndices[i + 1]
            val c = triIndices[i + 2]
            wire[w++] = a; wire[w++] = b
            wire[w++] = b; wire[w++] = c
            wire[w++] = c; wire[w++] = a
        }
        return wire
    }

    fun exportToObj(state: GnmHeadState): String {
        val mesh = generate(state)
        val sb = StringBuilder(65536)
        sb.appendLine("# WaveGNM 3D Head Export (GNM Parametric Topology)")
        sb.appendLine("# Identity: width=${state.identity.faceWidth}, jaw=${state.identity.jawWidth}, nose=${state.identity.noseProminence}")
        sb.appendLine("# Expression: jawOpen=${state.expression.jawOpen}, smile=${state.expression.mouthSmile}, tongue=${state.expression.tongueOut}")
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
            val a = mesh.indices[i].toInt() + 1
            val b = mesh.indices[i + 1].toInt() + 1
            val c = mesh.indices[i + 2].toInt() + 1
            sb.append("f ").append(a).append("//").append(a).append(' ')
                .append(b).append("//").append(b).append(' ')
                .append(c).append("//").append(c).append('\n')
        }
        return sb.toString()
    }

    private fun deformSkinVertex(
        bx: Float,
        by: Float,
        bz: Float,
        id: GnmIdentityParams,
        exp: GnmExpressionParams
    ): FloatArray {
        var x = bx * (1f + id.faceWidth * 0.14f)
        var y = by * (1f + id.faceLength * 0.10f)
        var z = bz

        // Jaw width identity
        if (y < -0.15f && z > -0.1f) {
            val jawMask = ((-0.15f - y) / 0.55f).coerceIn(0f, 1f)
            x *= (1f + id.jawWidth * 0.16f * jawMask)
        }

        // Nose prominence identity
        val noseDist = gauss2(x, y, 0f, -0.02f, 0.12f, 0.14f)
        if (z > 0.35f) {
            z += id.noseProminence * 0.08f * noseDist
        }

        // Brow ridge identity + expression
        val browMask = gauss2(abs(x), y, 0.20f, 0.27f, 0.18f, 0.08f)
        if (z > 0.3f) {
            z += id.browRidge * 0.05f * browMask
            y += exp.browRaise * 0.055f * browMask
        }

        // Eye sockets / blinking
        if (z > 0.35f) {
            val leftEye = gauss2(x, y, -0.23f, 0.14f, 0.11f, 0.06f)
            val rightEye = gauss2(x, y, 0.23f, 0.14f, 0.11f, 0.06f)
            if (y > 0.14f) {
                y -= exp.eyeBlinkLeft * 0.055f * leftEye
                y -= exp.eyeBlinkRight * 0.055f * rightEye
            }
        }

        // Mouth & Jaw articulation
        if (z > 0.25f) {
            val lowerJawMask = smoothStep(-0.18f, -0.52f, y)
            y -= exp.jawOpen * 0.14f * lowerJawMask
            z -= exp.jawOpen * 0.035f * lowerJawMask

            // Smile lifts mouth corners outward and upward
            val cornerMask = gauss2(abs(x), y, 0.16f, -0.22f, 0.09f, 0.07f)
            y += exp.mouthSmile * 0.065f * cornerMask
            x += kotlin.math.sign(x) * exp.mouthSmile * 0.045f * cornerMask

            // Mouth funnel pushes lips forward and narrows corners
            val lipMask = gauss2(x, y, 0f, -0.22f, 0.18f, 0.09f)
            z += exp.mouthFunnel * 0.065f * lipMask
            x -= kotlin.math.sign(x) * exp.mouthFunnel * 0.035f * lipMask
        }

        return floatArrayOf(x, y, z)
    }

    private fun buildBaseHeadGrid(): Pair<FloatArray, ShortArray> {
        val rows = LAT_STEPS + 1
        val cols = LON_STEPS + 1
        val verts = FloatArray(rows * cols * 3)

        for (r in 0..LAT_STEPS) {
            val v = r.toFloat() / LAT_STEPS
            val theta = v * PI.toFloat() // 0 (top) to PI (bottom)
            val sinT = sin(theta)
            val cosT = cos(theta)

            for (c in 0..LON_STEPS) {
                val u = c.toFloat() / LON_STEPS
                val phi = (u - 0.5f) * 2f * PI.toFloat() // 0 = front (+Z)
                val sinP = sin(phi)
                val cosP = cos(phi)

                // Base cranial ellipsoid
                var x = 0.62f * sinT * sinP
                var y = 0.80f * cosT
                var z = 0.70f * sinT * cosP

                // Taper lower jaw & chin
                if (y < 0f && z > -0.1f) {
                    val jawFactor = (-y / 0.80f).coerceIn(0f, 1f)
                    x *= (1f - 0.28f * jawFactor)
                    z *= (1f - 0.10f * jawFactor)
                }

                // Neck cylinder transition at bottom
                if (y < -0.58f) {
                    val neckT = ((-0.58f - y) / 0.22f).coerceIn(0f, 1f)
                    x *= (1f - 0.25f * neckT)
                    z = z * (1f - 0.30f * neckT) - 0.08f * neckT
                }

                // Anatomical facial sculpting on front (+Z)
                if (z > 0.15f) {
                    // Eye sockets indentation
                    val lSocket = gauss2(x, y, -0.23f, 0.14f, 0.10f, 0.065f)
                    val rSocket = gauss2(x, y, 0.23f, 0.14f, 0.10f, 0.065f)
                    z -= 0.095f * (lSocket + rSocket)

                    // Nose bridge & tip
                    val noseBridge = gauss2(x, y, 0f, 0.04f, 0.07f, 0.15f)
                    val noseTip = gauss2(x, y, 0f, -0.06f, 0.085f, 0.065f)
                    z += 0.13f * noseBridge + 0.14f * noseTip

                    // Cheekbones
                    val lCheek = gauss2(x, y, -0.28f, -0.02f, 0.12f, 0.10f)
                    val rCheek = gauss2(x, y, 0.28f, -0.02f, 0.12f, 0.10f)
                    z += 0.055f * (lCheek + rCheek)

                    // Upper & lower lips + oral cavity recess
                    val upperLip = gauss2(x, y, 0f, -0.18f, 0.14f, 0.032f)
                    val lowerLip = gauss2(x, y, 0f, -0.255f, 0.12f, 0.032f)
                    val mouthOpening = gauss2(x, y, 0f, -0.218f, 0.13f, 0.022f)
                    z += 0.065f * (upperLip + lowerLip) - 0.10f * mouthOpening

                    // Chin
                    val chin = gauss2(x, y, 0f, -0.42f, 0.13f, 0.09f)
                    z += 0.07f * chin
                }

                val idx = (r * cols + c) * 3
                verts[idx] = x
                verts[idx + 1] = y
                verts[idx + 2] = z
            }
        }

        val idxList = ArrayList<Short>(LAT_STEPS * LON_STEPS * 6)
        for (r in 0 until LAT_STEPS) {
            for (c in 0 until LON_STEPS) {
                val i0 = r * cols + c
                val i1 = i0 + 1
                val i2 = (r + 1) * cols + c
                val i3 = i2 + 1
                idxList.add(i0.toShort())
                idxList.add(i2.toShort())
                idxList.add(i1.toShort())
                idxList.add(i1.toShort())
                idxList.add(i2.toShort())
                idxList.add(i3.toShort())
            }
        }
        return verts to idxList.toShortArray()
    }

    private fun buildEyeballGrid(): Triple<FloatArray, IntArray, ShortArray> {
        val lat = 14
        val lon = 18
        val radius = 0.088f
        val rows = lat + 1
        val cols = lon + 1
        val verts = FloatArray(rows * cols * 3)
        val regions = IntArray(rows * cols)

        for (r in 0..lat) {
            val theta = (r.toFloat() / lat) * PI.toFloat()
            for (c in 0..lon) {
                val phi = ((c.toFloat() / lon) - 0.5f) * 2f * PI.toFloat()
                val x = radius * sin(theta) * sin(phi)
                val y = radius * cos(theta)
                val z = radius * sin(theta) * cos(phi)
                val vIdx = r * cols + c
                verts[vIdx * 3] = x
                verts[vIdx * 3 + 1] = y
                verts[vIdx * 3 + 2] = z

                val frontDist = sqrt(x * x + y * y)
                regions[vIdx] = when {
                    z > 0f && frontDist < radius * 0.22f -> REGION_EYE_PUPIL
                    z > 0f && frontDist < radius * 0.48f -> REGION_EYE_IRIS
                    else -> REGION_EYE_SCLERA
                }
            }
        }
        val idxList = ArrayList<Short>(lat * lon * 6)
        for (r in 0 until lat) {
            for (c in 0 until lon) {
                val i0 = r * cols + c
                val i1 = i0 + 1
                val i2 = (r + 1) * cols + c
                val i3 = i2 + 1
                idxList.add(i0.toShort()); idxList.add(i2.toShort()); idxList.add(i1.toShort())
                idxList.add(i1.toShort()); idxList.add(i2.toShort()); idxList.add(i3.toShort())
            }
        }
        return Triple(verts, regions, idxList.toShortArray())
    }

    private fun buildTeethArc(): Pair<FloatArray, ShortArray> {
        val segs = 10
        val verts = FloatArray((segs + 1) * 2 * 3)
        for (i in 0..segs) {
            val t = (i.toFloat() / segs - 0.5f) * 1.4f
            val x = 0.14f * sin(t)
            val z = 0.06f * cos(t)
            val topIdx = i * 2
            val botIdx = i * 2 + 1
            verts[topIdx * 3] = x; verts[topIdx * 3 + 1] = 0.018f; verts[topIdx * 3 + 2] = z
            verts[botIdx * 3] = x; verts[botIdx * 3 + 1] = -0.018f; verts[botIdx * 3 + 2] = z
        }
        val idxList = ArrayList<Short>(segs * 6)
        for (i in 0 until segs) {
            val t0 = i * 2
            val b0 = i * 2 + 1
            val t1 = (i + 1) * 2
            val b1 = (i + 1) * 2 + 1
            idxList.add(t0.toShort()); idxList.add(b0.toShort()); idxList.add(t1.toShort())
            idxList.add(t1.toShort()); idxList.add(b0.toShort()); idxList.add(b1.toShort())
        }
        return verts to idxList.toShortArray()
    }

    private fun buildTongueMesh(): Pair<FloatArray, ShortArray> {
        val lat = 8
        val lon = 10
        val rows = lat + 1
        val cols = lon + 1
        val verts = FloatArray(rows * cols * 3)
        for (r in 0..lat) {
            val theta = (r.toFloat() / lat) * PI.toFloat()
            for (c in 0..lon) {
                val phi = ((c.toFloat() / lon) - 0.5f) * 2f * PI.toFloat()
                val vIdx = r * cols + c
                verts[vIdx * 3] = 0.09f * sin(theta) * sin(phi)
                verts[vIdx * 3 + 1] = 0.025f * cos(theta)
                verts[vIdx * 3 + 2] = 0.14f * sin(theta) * cos(phi)
            }
        }
        val idxList = ArrayList<Short>(lat * lon * 6)
        for (r in 0 until lat) {
            for (c in 0 until lon) {
                val i0 = r * cols + c
                val i1 = i0 + 1
                val i2 = (r + 1) * cols + c
                val i3 = i2 + 1
                idxList.add(i0.toShort()); idxList.add(i2.toShort()); idxList.add(i1.toShort())
                idxList.add(i1.toShort()); idxList.add(i2.toShort()); idxList.add(i3.toShort())
            }
        }
        return verts to idxList.toShortArray()
    }

    private fun computeVertexNormals(positions: FloatArray, indices: ShortArray): FloatArray {
        val normals = FloatArray(positions.size)
        for (i in indices.indices step 3) {
            val i0 = indices[i].toInt() * 3
            val i1 = indices[i + 1].toInt() * 3
            val i2 = indices[i + 2].toInt() * 3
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
                REGION_SKIN -> floatArrayOf(0.28f, 0.72f, 0.95f)       // UDIM 1001
                REGION_EYE_SCLERA -> floatArrayOf(0.95f, 0.95f, 0.30f) // UDIM 1003/1005
                REGION_EYE_IRIS -> floatArrayOf(0.20f, 0.90f, 0.45f)
                REGION_EYE_PUPIL -> floatArrayOf(0.10f, 0.10f, 0.15f)
                REGION_TEETH -> floatArrayOf(1.00f, 0.95f, 0.85f)      // UDIM 1006
                REGION_TONGUE -> floatArrayOf(0.96f, 0.25f, 0.48f)     // UDIM 1007
                else -> floatArrayOf(0.8f, 0.8f, 0.8f)
            }
        }
        return when (region) {
            REGION_SKIN -> floatArrayOf(0.86f, 0.72f, 0.63f)
            REGION_EYE_SCLERA -> floatArrayOf(0.96f, 0.96f, 0.96f)
            REGION_EYE_IRIS -> floatArrayOf(0.25f, 0.48f, 0.72f)
            REGION_EYE_PUPIL -> floatArrayOf(0.06f, 0.06f, 0.08f)
            REGION_TEETH -> floatArrayOf(0.95f, 0.93f, 0.88f)
            REGION_TONGUE -> floatArrayOf(0.82f, 0.36f, 0.42f)
            else -> floatArrayOf(0.85f, 0.85f, 0.85f)
        }
    }

    private fun gauss2(x: Float, y: Float, cx: Float, cy: Float, sx: Float, sy: Float): Float {
        val dx = (x - cx) / sx
        val dy = (y - cy) / sy
        return exp(-0.5f * (dx * dx + dy * dy))
    }

    private fun smoothStep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }
}
