package com.wavegnm.app

import com.wavegnm.app.gnm.GnmModelManager
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class GnmModelManagerTest {

    @Test
    fun tfliteHeaderValidationChecksMagicBytes() {
        val valid = byteArrayOf(0x1C, 0x00, 0x00, 0x00, 'T'.code.toByte(), 'F'.code.toByte(), 'L'.code.toByte(), '3'.code.toByte())
        val invalid = byteArrayOf(0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07)
        val tooShort = byteArrayOf(0x00, 0x01, 0x02)

        assertTrue(GnmModelManager.isValidTfliteHeader(valid))
        assertFalse(GnmModelManager.isValidTfliteHeader(invalid))
        assertFalse(GnmModelManager.isValidTfliteHeader(tooShort))
    }
}
