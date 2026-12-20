package com.nightdelaycam

import java.util.ArrayDeque

/**
 * Keeps compressed JPEG frames in memory for local delayed playback.
 * The buffer is bounded by age, frame count and bytes.
 */
internal class DelayFrameBuffer(
    private val maxBytes: Long = 64L * 1024L * 1024L,
    private val maxAgeMs: Long = 35_000L,
    private val maxFrames: Int = 1_000
) {
    internal data class Frame(val timestampMs: Long, val jpeg: ByteArray)

    private val frames = ArrayDeque<Frame>()
    private var bytesInUse = 0L

    @Synchronized
    fun add(frame: Frame, nowMs: Long = frame.timestampMs) {
        if (frame.jpeg.isEmpty()) return
        frames.addLast(frame)
        bytesInUse += frame.jpeg.size
        prune(nowMs)
    }

    @Synchronized
    fun frameAtOrBefore(timestampMs: Long): Frame? {
        val iterator = frames.descendingIterator()
        while (iterator.hasNext()) {
            val frame = iterator.next()
            if (frame.timestampMs <= timestampMs) return frame
        }
        return null
    }

    @Synchronized
    fun bufferedDurationMs(): Long {
        if (frames.size < 2) return 0L
        return (frames.peekLast().timestampMs - frames.peekFirst().timestampMs).coerceAtLeast(0L)
    }

    @Synchronized fun frameCount(): Int = frames.size
    @Synchronized fun bytesInUse(): Long = bytesInUse

    @Synchronized
    fun clear() {
        frames.clear()
        bytesInUse = 0L
    }

    private fun prune(nowMs: Long) {
        val oldestAllowed = nowMs - maxAgeMs
        while (frames.isNotEmpty()) {
            val first = frames.peekFirst()
            val tooOld = first.timestampMs < oldestAllowed
            val overLimit = bytesInUse > maxBytes || frames.size > maxFrames
            if (!tooOld && !overLimit) break
            bytesInUse -= frames.removeFirst().jpeg.size
        }
    }
}
