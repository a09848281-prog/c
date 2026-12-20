package com.nightdelaycam

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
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
}
