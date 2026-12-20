package com.nightdelaycam

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DelayFrameBufferTest {
    @Test
    fun returnsNewestFrameNotLaterThanTarget() {
        val buffer = DelayFrameBuffer()
        buffer.add(DelayFrameBuffer.Frame(1_000L, byteArrayOf(1)))
        buffer.add(DelayFrameBuffer.Frame(1_100L, byteArrayOf(2)))
        buffer.add(DelayFrameBuffer.Frame(1_200L, byteArrayOf(3)))
        assertEquals(1_100L, buffer.frameAtOrBefore(1_150L)?.timestampMs)
    }

    @Test
    fun returnsNullWhenTargetPrecedesEveryFrame() {
        val buffer = DelayFrameBuffer()
        buffer.add(DelayFrameBuffer.Frame(1_000L, byteArrayOf(1)))
        assertNull(buffer.frameAtOrBefore(999L))
    }

    @Test
    fun removesFramesOutsideRetentionWindow() {
        val buffer = DelayFrameBuffer(maxBytes = 100L, maxAgeMs = 1_000L)
        buffer.add(DelayFrameBuffer.Frame(1_000L, byteArrayOf(1)))
        buffer.add(DelayFrameBuffer.Frame(2_100L, byteArrayOf(2)), nowMs = 2_100L)
        assertEquals(1, buffer.frameCount())
        assertEquals(2_100L, buffer.frameAtOrBefore(3_000L)?.timestampMs)
    }

    @Test
    fun enforcesByteLimitWithoutDroppingNewestFrame() {
        val buffer = DelayFrameBuffer(maxBytes = 4L, maxAgeMs = 10_000L)
        buffer.add(DelayFrameBuffer.Frame(1L, ByteArray(3)))
        buffer.add(DelayFrameBuffer.Frame(2L, ByteArray(3)))
        assertEquals(1, buffer.frameCount())
        assertEquals(3L, buffer.bytesInUse())
        assertEquals(2L, buffer.frameAtOrBefore(2L)?.timestampMs)
    }

    @Test
    fun countsPreEnhancedFrameBytesImmediately() {
        val buffer = DelayFrameBuffer(maxBytes = 100L)
        val original = byteArrayOf(1, 2, 3)
        val brightened = byteArrayOf(4, 5, 6, 7)
        assertTrue(
            buffer.add(DelayFrameBuffer.Frame(100L, original, brightened))
        )
        assertEquals(7L, buffer.bytesInUse())
    }

    @Test
    fun storesEnhancedFrameWithoutLosingOriginal() {
        val buffer = DelayFrameBuffer(maxBytes = 100L)
        val original = byteArrayOf(1, 2)
        val enhanced = byteArrayOf(3, 4, 5)
        buffer.add(DelayFrameBuffer.Frame(100L, original))
        assertTrue(buffer.setEnhanced(100L, enhanced, nowMs = 100L))
        val frame = buffer.frameAtOrBefore(100L)!!
        assertTrue(frame.originalJpeg.contentEquals(original))
        assertTrue(frame.preferredJpeg(true).contentEquals(enhanced))
        assertTrue(frame.preferredJpeg(false).contentEquals(original))
        assertEquals(5L, buffer.bytesInUse())
    }

    @Test
    fun rejectsOutOfOrderOrDuplicateTimestamps() {
        val buffer = DelayFrameBuffer()
        assertTrue(buffer.add(DelayFrameBuffer.Frame(100L, byteArrayOf(1))))
        assertFalse(buffer.add(DelayFrameBuffer.Frame(100L, byteArrayOf(2))))
        assertFalse(buffer.add(DelayFrameBuffer.Frame(99L, byteArrayOf(3))))
        assertEquals(1, buffer.frameCount())
    }

    @Test
    fun recentOriginalFramesAreChronologicalAndBounded() {
        val buffer = DelayFrameBuffer()
        for (i in 1..15) {
            buffer.add(DelayFrameBuffer.Frame(i.toLong(), byteArrayOf(i.toByte())))
        }
        val recent = buffer.recentOriginals(13L, 4)
        assertEquals(listOf(10L, 11L, 12L, 13L), recent.map { it.timestampMs })
    }

    @Test
    fun enhancedFrameUpdateMayEvictOldFramesToRespectMemoryCap() {
        val buffer = DelayFrameBuffer(maxBytes = 6L, maxAgeMs = 10_000L)
        buffer.add(DelayFrameBuffer.Frame(1L, ByteArray(2)))
        buffer.add(DelayFrameBuffer.Frame(2L, ByteArray(2)))
        assertTrue(buffer.setEnhanced(2L, ByteArray(4), nowMs = 2L))
        assertEquals(1, buffer.frameCount())
        assertNotNull(buffer.frameAtOrBefore(2L))
        assertEquals(6L, buffer.bytesInUse())
    }
}
