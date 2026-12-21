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
        val neutral = gen.generate(GnmHeadState())
        val open = gen.generate(
            GnmHeadState(expression = GnmExpressionParams(jawOpen = 1.0f))
        )
        var maxDelta = 0f
        for (i in neutral.positions.indices) {
            val d = kotlin.math.abs(neutral.positions[i] - open.positions[i])
            if (d > maxDelta) maxDelta = d
        }
        assertTrue("Expected jawOpen to deform vertices", maxDelta > 0.05f)

        val obj = gen.exportToObj(GnmHeadState())
        assertTrue(obj.contains("v "))
        assertTrue(obj.contains("vn "))
        assertTrue(obj.contains("f "))
    }
}
