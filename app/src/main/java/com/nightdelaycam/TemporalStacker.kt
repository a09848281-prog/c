package com.nightdelaycam

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Multi-frame denoising with low-resolution global registration and full-resolution fusion.
 * Alignment is estimated on thumbnails, but pixels are blended at the source camera resolution.
 */
internal object TemporalStacker {
    private const val ALIGN_WIDTH = 320
    private const val ALIGN_HEIGHT = 180

    fun chooseFrameCount(jpeg: ByteArray): Int {
        val sample = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size) ?: return 4
        val scaled = Bitmap.createScaledBitmap(sample, 80, 45, true)
        if (scaled !== sample) sample.recycle()
        val pixels = IntArray(80 * 45)
        scaled.getPixels(pixels, 0, 80, 0, 0, 80, 45)
        scaled.recycle()
        var total = 0L
        for (color in pixels) {
            total += (0.299 * android.graphics.Color.red(color) +
                0.587 * android.graphics.Color.green(color) +
                0.114 * android.graphics.Color.blue(color)).toInt()
        }
        val mean = total.toFloat() / pixels.size
        return when {
            mean < 28f -> 12
            mean < 48f -> 10
            mean < 72f -> 8
            mean < 105f -> 6
            else -> 4
        }
    }

    fun stack(jpegs: List<ByteArray>): Bitmap? {
        if (jpegs.isEmpty()) return null
        val thumbnails = ArrayList<Bitmap>(jpegs.size)
        val sourceIndices = ArrayList<Int>(jpegs.size)
        try {
            for ((sourceIndex, bytes) in jpegs.withIndex()) {
                val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: continue
                val scaled = Bitmap.createScaledBitmap(decoded, ALIGN_WIDTH, ALIGN_HEIGHT, true)
                if (scaled !== decoded) decoded.recycle()
                thumbnails.add(scaled)
                sourceIndices.add(sourceIndex)
            }
            if (thumbnails.isEmpty()) return null

            val referenceThumb = thumbnails.last()
            val referenceSmall = IntArray(ALIGN_WIDTH * ALIGN_HEIGHT)
            referenceThumb.getPixels(referenceSmall, 0, ALIGN_WIDTH, 0, 0, ALIGN_WIDTH, ALIGN_HEIGHT)
            val referenceGray = makeGray(referenceSmall)
            val shifts = ArrayList<Pair<Int, Int>>(max(0, thumbnails.size - 1))
            for (i in 0 until thumbnails.size - 1) {
                val pixels = IntArray(ALIGN_WIDTH * ALIGN_HEIGHT)
                thumbnails[i].getPixels(pixels, 0, ALIGN_WIDTH, 0, 0, ALIGN_WIDTH, ALIGN_HEIGHT)
                shifts.add(estimateShift(makeGray(pixels), referenceGray))
            }

            // Decode the final frame at its original dimensions. This avoids the previous
            // 320x180 bottleneck and keeps fine details for later AI enhancement and MP4.
            val referenceBytes = jpegs[sourceIndices.last()]
            val referenceBitmap = BitmapFactory.decodeByteArray(
                referenceBytes, 0, referenceBytes.size
            ) ?: return null
            try {
                val width = referenceBitmap.width
                val height = referenceBitmap.height
                val reference = IntArray(width * height)
                referenceBitmap.getPixels(reference, 0, width, 0, 0, width, height)
                val output = reference.copyOf()
                val counts = ByteArray(output.size) { 1 }

                for (frameIndex in shifts.indices) {
                    val sourceBytes = jpegs[sourceIndices[frameIndex]]
                    val decoded = BitmapFactory.decodeByteArray(sourceBytes, 0, sourceBytes.size)
                        ?: continue
                    val alignedBitmap = if (decoded.width == width && decoded.height == height) {
                        decoded
                    } else {
                        Bitmap.createScaledBitmap(decoded, width, height, true).also {
                            if (it !== decoded) decoded.recycle()
                        }
                    }
                    try {
                        val candidate = IntArray(width * height)
                        alignedBitmap.getPixels(candidate, 0, width, 0, 0, width, height)
                        val dx = shifts[frameIndex].first * width / ALIGN_WIDTH
                        val dy = shifts[frameIndex].second * height / ALIGN_HEIGHT

                        for (y in 0 until height) {
                            val sourceY = y + dy
                            if (sourceY !in 0 until height) continue
                            val targetRow = y * width
                            val sourceRow = sourceY * width
                            for (x in 0 until width) {
                                val sourceX = x + dx
                                if (sourceX !in 0 until width) continue
                                val target = targetRow + x
                                val source = sourceRow + sourceX
                                val incoming = candidate[source]
                                val current = reference[target]
                                // Ignore independently moving pixels and newly occluded regions.
                                if (abs(luma(incoming) - luma(current)) <= 34) {
                                    val n = counts[target].toInt().coerceIn(1, 12)
                                    output[target] = average(output[target], incoming, n)
                                    counts[target] = min(n + 1, 12).toByte()
                                }
                            }
                        }
                    } finally {
                        alignedBitmap.recycle()
                    }
                }
                return Bitmap.createBitmap(output, width, height, Bitmap.Config.ARGB_8888)
            } finally {
                referenceBitmap.recycle()
            }
        } finally {
            thumbnails.forEach { if (!it.isRecycled) it.recycle() }
        }
    }

    private fun estimateShift(candidate: IntArray, reference: IntArray): Pair<Int, Int> {
        val sampleStep = 4
        var bestDx = 0
        var bestDy = 0
        var bestScore = Double.MAX_VALUE
        for (dy in -5..5) {
            for (dx in -7..7) {
                var error = 0L
                var samples = 0
                for (y in 8 until ALIGN_HEIGHT - 8 step sampleStep) {
                    val cy = y + dy
                    if (cy !in 0 until ALIGN_HEIGHT) continue
                    for (x in 8 until ALIGN_WIDTH - 8 step sampleStep) {
                        val cx = x + dx
                        if (cx !in 0 until ALIGN_WIDTH) continue
                        error += abs(candidate[cy * ALIGN_WIDTH + cx] - reference[y * ALIGN_WIDTH + x])
                        samples++
                    }
                }
                if (samples > 0) {
                    val score = error.toDouble() / samples
                    if (score < bestScore) {
                        bestScore = score
                        bestDx = dx
                        bestDy = dy
                    }
                }
            }
        }
        return Pair(bestDx, bestDy)
    }

    private fun makeGray(pixels: IntArray): IntArray = IntArray(pixels.size) { luma(pixels[it]) }

    private fun luma(color: Int): Int =
        (0.299 * android.graphics.Color.red(color) +
            0.587 * android.graphics.Color.green(color) +
            0.114 * android.graphics.Color.blue(color)).toInt()

    private fun average(existing: Int, incoming: Int, count: Int): Int {
        val n = max(1, count)
        val r = (android.graphics.Color.red(existing) * n + android.graphics.Color.red(incoming)) / (n + 1)
        val g = (android.graphics.Color.green(existing) * n + android.graphics.Color.green(incoming)) / (n + 1)
        val b = (android.graphics.Color.blue(existing) * n + android.graphics.Color.blue(incoming)) / (n + 1)
        return android.graphics.Color.rgb(r, g, b)
    }
}
