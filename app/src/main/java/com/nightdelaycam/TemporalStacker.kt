package com.nightdelaycam

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Multi-frame denoising with aspect-preserving thumbnail registration and full-resolution fusion.
 */
internal object TemporalStacker {
    private const val ALIGN_MAX_SIZE = 320

    fun chooseFrameCount(jpeg: ByteArray): Int {
        val sample = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size) ?: return 4
        val scaled = Bitmap.createScaledBitmap(sample, 80, 45, true)
        val pixels = IntArray(80 * 45)
        scaled.getPixels(pixels, 0, 80, 0, 0, 80, 45)
        if (scaled !== sample) scaled.recycle()
        sample.recycle()

        var total = 0L
        for (color in pixels) {
            total += (0.299 * android.graphics.Color.red(color) +
                0.587 * android.graphics.Color.green(color) +
                0.114 * android.graphics.Color.blue(color)).toInt()
        }
        val mean = total.toFloat() / pixels.size
        // Short bursts keep temporal denoising useful without leaving visible trails.
        return when {
            mean < 36f -> 4
            mean < 78f -> 3
            else -> 2
        }
    }

    fun stack(jpegs: List<ByteArray>): Bitmap? {
        if (jpegs.isEmpty()) return null
        val thumbnails = ArrayList<Bitmap>(jpegs.size)
        val sourceIndices = ArrayList<Int>(jpegs.size)
        var alignWidth = 0
        var alignHeight = 0

        try {
            for ((sourceIndex, bytes) in jpegs.withIndex()) {
                val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: continue
                if (alignWidth == 0 || alignHeight == 0) {
                    val scale = min(
                        ALIGN_MAX_SIZE.toFloat() / decoded.width,
                        ALIGN_MAX_SIZE.toFloat() / decoded.height
                    )
                    alignWidth = (decoded.width * scale).toInt().coerceAtLeast(1)
                    alignHeight = (decoded.height * scale).toInt().coerceAtLeast(1)
                }

                val thumbnail = Bitmap.createScaledBitmap(decoded, alignWidth, alignHeight, true)
                if (thumbnail !== decoded) decoded.recycle()
                thumbnails.add(thumbnail)
                sourceIndices.add(sourceIndex)
            }

            if (thumbnails.isEmpty()) return null

            val referenceThumb = thumbnails.last()
            val referenceSmall = IntArray(alignWidth * alignHeight)
            referenceThumb.getPixels(
                referenceSmall, 0, alignWidth, 0, 0, alignWidth, alignHeight
            )
            val referenceGray = makeGray(referenceSmall)
            val shifts = ArrayList<Pair<Int, Int>>(max(0, thumbnails.size - 1))

            for (index in 0 until thumbnails.size - 1) {
                val pixels = IntArray(alignWidth * alignHeight)
                thumbnails[index].getPixels(
                    pixels, 0, alignWidth, 0, 0, alignWidth, alignHeight
                )
                shifts.add(
                    estimateShift(makeGray(pixels), referenceGray, alignWidth, alignHeight)
                )
            }

            // The thumbnails are only for alignment. The actual fusion uses the latest
            // frame's original resolution, preserving detail for the AI and MP4 stages.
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
                        val dx = shifts[frameIndex].first * width / alignWidth
                        val dy = shifts[frameIndex].second * height / alignHeight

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

                                // Reject moving/occluded pixels rather than blending ghost trails.
                                if (abs(luma(incoming) - luma(reference[target])) <= 20) {
                                    val count = counts[target].toInt().coerceIn(1, 4)
                                    output[target] = average(output[target], incoming, count)
                                    counts[target] = min(count + 1, 4).toByte()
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

    private fun estimateShift(
        candidate: IntArray,
        reference: IntArray,
        width: Int,
        height: Int
    ): Pair<Int, Int> {
        val sampleStep = 4
        var bestDx = 0
        var bestDy = 0
        var bestScore = Double.MAX_VALUE

        for (dy in -5..5) {
            for (dx in -7..7) {
                var error = 0L
                var samples = 0
                for (y in 8 until height - 8 step sampleStep) {
                    val candidateY = y + dy
                    if (candidateY !in 0 until height) continue
                    for (x in 8 until width - 8 step sampleStep) {
                        val candidateX = x + dx
                        if (candidateX !in 0 until width) continue
                        error += abs(
                            candidate[candidateY * width + candidateX] -
                                reference[y * width + x]
                        )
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

    private fun makeGray(pixels: IntArray): IntArray =
        IntArray(pixels.size) { luma(pixels[it]) }

    private fun luma(color: Int): Int =
        (0.299 * android.graphics.Color.red(color) +
            0.587 * android.graphics.Color.green(color) +
            0.114 * android.graphics.Color.blue(color)).toInt()

    private fun average(existing: Int, incoming: Int, count: Int): Int {
        val denominator = max(1, count)
        val red = (
            android.graphics.Color.red(existing) * denominator +
                android.graphics.Color.red(incoming)
            ) / (denominator + 1)
        val green = (
            android.graphics.Color.green(existing) * denominator +
                android.graphics.Color.green(incoming)
            ) / (denominator + 1)
        val blue = (
            android.graphics.Color.blue(existing) * denominator +
                android.graphics.Color.blue(incoming)
            ) / (denominator + 1)
        return android.graphics.Color.rgb(red, green, blue)
    }
}
