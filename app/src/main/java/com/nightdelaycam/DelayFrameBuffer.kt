package com.nightdelaycam

import java.util.ArrayDeque

/**
 * Bounded local ring buffer. Frames are timestamped in elapsedRealtime milliseconds.
 * Original frames are kept for provenance; enhanced frames are optional and may arrive later.
 */
internal class DelayFrameBuffer(
    private val maxBytes: Long = 100L * 1024L * 1024L,
    private val maxAgeMs: Long = 35_000L,
    private val maxFrames: Int = 1_050
) {
    internal data class Frame(
        val timestampMs: Long,
        val originalJpeg: ByteArray,
        @Volatile var enhancedJpeg: ByteArray? = null
    ) {
        fun preferredJpeg(enhanced: Boolean): ByteArray =
            if (enhanced) enhancedJpeg ?: originalJpeg else originalJpeg
    }

    private val frames = ArrayDeque<Frame>()
    private var bytesInUse = 0L

    @Synchronized
    fun add(frame: Frame, nowMs: Long = frame.timestampMs): Boolean {
        if (frame.originalJpeg.isEmpty()) return false
        val last = frames.peekLast()
        if (last != null && frame.timestampMs <= last.timestampMs) return false
        frames.addLast(frame)
        bytesInUse += frame.originalJpeg.size
        prune(nowMs)
        return frames.peekLast() === frame
    }

    @Synchronized
    fun setEnhanced(timestampMs: Long, jpeg: ByteArray): Boolean {
        if (jpeg.isEmpty()) return false
        val iterator = frames.descendingIterator()
        while (iterator.hasNext()) {
            val frame = iterator.next()
            if (frame.timestampMs == timestampMs) {
                val previous = frame.enhancedJpeg
                bytesInUse -= previous?.size ?: 0
                frame.enhancedJpeg = jpeg
                bytesInUse += jpeg.size
                prune(SystemClockCompat.elapsedRealtime())
                return frames.contains(frame)
            }
            if (frame.timestampMs < timestampMs) break
        }
        return false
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
    fun recentOriginals(timestampMs: Long, count: Int): List<Frame> =
        frames.asSequence()
            .filter { it.timestampMs <= timestampMs }
            .takeLast(count.coerceIn(1, 12))
            .toList()

    @Synchronized
    fun snapshot(): List<Frame> = frames.toList()

    @Synchronized
    fun oldestTimestampMs(): Long? = frames.peekFirst()?.timestampMs

    @Synchronized
    fun newestTimestampMs(): Long? = frames.peekLast()?.timestampMs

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
            val overAge = first.timestampMs < oldestAllowed
            val overLimit = bytesInUse > maxBytes || frames.size > maxFrames
            if (!overAge && !overLimit) break
            val removed = frames.removeFirst()
            bytesInUse -= removed.originalJpeg.size + (removed.enhancedJpeg?.size ?: 0)
        }
    }
}

/** Keeps the buffer independent from an Android clock in unit tests. */
internal object SystemClockCompat {
    fun elapsedRealtime(): Long = android.os.SystemClock.elapsedRealtime()
}
