package com.nightdelaycam

import org.junit.Assert.assertTrue
import org.junit.Test

class NightImageFiltersTest {
    @Test
    fun shadowLiftMakesVeryDarkFramesBrighter() {
        val width = 16
        val height = 16
        val ySize = width * height
        val frame = ByteArray(ySize + ySize / 2) { 128.toByte() }
        for (i in 0 until ySize) frame[i] = 22.toByte()

        NightImageFilters.brightenNv21(frame, width, height)

        val medianLikePixel = frame[width * 8 + 8].toInt() and 0xFF
        assertTrue("dark pixel should be lifted substantially", medianLikePixel > 80)
    }

    @Test
    fun spatialFilterReducesLowLightLumaVariation() {
        val width = 32
        val height = 32
        val ySize = width * height
        val frame = ByteArray(ySize + ySize / 2) { 128.toByte() }
        for (y in 0 until height) {
            for (x in 0 until width) {
                frame[y * width + x] = if ((x + y) % 2 == 0) 32.toByte() else 48.toByte()
            }
        }

        fun standardDeviation(): Double {
            var sum = 0.0
            var sumSquared = 0.0
            var count = 0
            for (y in 2 until height - 2) {
                for (x in 2 until width - 2) {
                    val value = (frame[y * width + x].toInt() and 0xFF).toDouble()
                    sum += value
                    sumSquared += value * value
                    count++
                }
            }
            val mean = sum / count
            return kotlin.math.sqrt((sumSquared / count - mean * mean).coerceAtLeast(0.0))
        }

        val before = standardDeviation()
        NightImageFilters.spatialDenoiseNv21(frame, width, height)
        val after = standardDeviation()

        assertTrue("spatial denoising should reduce dark-frame noise", after < before)
    }
}
