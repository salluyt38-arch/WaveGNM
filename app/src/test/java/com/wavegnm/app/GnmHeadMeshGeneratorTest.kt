package com.wavegnm.app

import com.wavegnm.app.gl.GnmHeadMeshGenerator
import com.wavegnm.app.model.GnmExpressionParams
import com.wavegnm.app.model.GnmHeadState
import com.wavegnm.app.model.RenderMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class GnmHeadMeshGeneratorTest {

    @Test
    fun meshGenerationAndWireframeIndicesAreValid() {
        val gen = GnmHeadMeshGenerator()
        val mesh = gen.generate(GnmHeadState(renderMode = RenderMode.SHADED))
        assertTrue(mesh.positions.isNotEmpty())
        assertEquals(mesh.positions.size, mesh.normals.size)
        assertEquals(mesh.positions.size, mesh.colors.size)
        assertEquals(mesh.indices.size * 2, mesh.wireIndices.size)
    }

    @Test
    fun jawOpenDeformsMeshAndObjExportIncludesNormals() {
        val gen = GnmHeadMeshGenerator()
        val neutralPositions = gen.generate(GnmHeadState()).positions.copyOf()
        val openPositions = gen.generate(
            GnmHeadState(expression = GnmExpressionParams(jawOpen = 1.0f))
        ).positions
        var maxDelta = 0f
        for (i in neutralPositions.indices) {
            val d = kotlin.math.abs(neutralPositions[i] - openPositions[i])
            if (d > maxDelta) maxDelta = d
        }
        assertTrue("Expected jawOpen to deform vertices", maxDelta > 0.05f)

        val obj = gen.exportToObj(GnmHeadState())
        assertTrue(obj.contains("v "))
        assertTrue(obj.contains("vn "))
        assertTrue(obj.contains("f "))
    }

    @Test
    fun realGnmMobileBinaryLoadsAndDeformsCleanly() {
        val gzFile = java.io.File("src/main/assets/gnm_head_mobile.bin.gz")
        if (!gzFile.exists()) return
        val gen = GnmHeadMeshGenerator()
        val ok = gzFile.inputStream().use { raw ->
            java.util.zip.GZIPInputStream(raw).use { gz -> gen.loadFromStream(gz) }
        }
        assertTrue("Expected gnm_head_mobile.bin.gz to load", ok)
        assertTrue(gen.isRealGnmMesh)
        val mesh = gen.generate(GnmHeadState(expression = GnmExpressionParams(jawOpen = 0.8f)))
        assertEquals(17821 * 3, mesh.positions.size)
        assertEquals(35324 * 3, mesh.indices.size)
        assertEquals(35324 * 6, mesh.wireIndices.size)
    }

    @Test
    fun faceTexturePatchProjectsOntoFrontSkinVertices() {
        val gzFile = java.io.File("src/main/assets/gnm_head_mobile.bin.gz")
        if (!gzFile.exists()) return
        val gen = GnmHeadMeshGenerator()
        gzFile.inputStream().use { raw ->
            java.util.zip.GZIPInputStream(raw).use { gz -> gen.loadFromStream(gz) }
        }
        val pixels = IntArray(160 * 160) { 0xFF3399CC.toInt() }
        val patch = com.wavegnm.app.model.FaceTexturePatch(
            width = 160,
            height = 160,
            pixels = pixels,
            eyeMidX = 80f,
            eyeMidY = 64f,
            eyeDist = 48f,
            rollRad = 0f,
            id = 42L
        )
        val mesh = gen.generate(GnmHeadState(faceTexture = patch))
        var hasProjectedBlue = false
        for (i in 0 until mesh.colors.size step 3) {
            if (mesh.colors[i + 2] > 0.72f && mesh.colors[i] < 0.35f) {
                hasProjectedBlue = true
                break
            }
        }
        assertTrue("Expected faceTexture RGB to project onto front skin vertices", hasProjectedBlue)
    }
}
