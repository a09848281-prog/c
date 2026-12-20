package com.nightdelaycam

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Small CPU temporal denoiser. It estimates a global shift for each nearby frame,
 * aligns static background, and rejects pixels that disagree with the reference
 * (moving objects) instead of blending them into ghosts.
 */
internal object TemporalStacker {
    private const val OUT_WIDTH = 320
    private const val OUT_HEIGHT = 180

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
        val bitmaps = ArrayList<Bitmap>(jpegs.size)
        try {
            for (bytes in jpegs) {
                val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: continue
                val scaled = Bitmap.createScaledBitmap(decoded, OUT_WIDTH, OUT_HEIGHT, true)
                if (scaled !== decoded) decoded.recycle()
                bitmaps.add(scaled)
            }
            if (bitmaps.isEmpty()) return null
            val referenceBitmap = bitmaps.last()
            val reference = IntArray(OUT_WIDTH * OUT_HEIGHT)
            referenceBitmap.getPixels(reference, 0, OUT_WIDTH, 0, 0, OUT_WIDTH, OUT_HEIGHT)
            if (bitmaps.size == 1) return referenceBitmap.copy(Bitmap.Config.ARGB_8888, false)

            val refGray = makeGray(reference)
            val aligned = ArrayList<IntArray>(bitmaps.size - 1)
            val shifts = ArrayList<Pair<Int, Int>>(bitmaps.size - 1)

            for (i in 0 until bitmaps.size - 1) {
                val pixels = IntArray(OUT_WIDTH * OUT_HEIGHT)
                bitmaps[i].getPixels(pixels, 0, OUT_WIDTH, 0, 0, OUT_WIDTH, OUT_HEIGHT)
                val gray = makeGray(pixels)
                val shift = estimateShift(gray, refGray)
                shifts.add(shift)
                aligned.add(pixels)
            }

            val output = IntArray(OUT_WIDTH * OUT_HEIGHT)
            val count = IntArray(output.size)
            for (index in reference.indices) {
                output[index] = reference[index]
                count[index] = 1
            }

            for (frameIndex in aligned.indices) {
                val pixels = aligned[frameIndex]
                val (dx, dy) = shifts[frameIndex]
                for (y in 0 until OUT_HEIGHT) {
                    val sourceY = y + dy
                    if (sourceY !in 0 until OUT_HEIGHT) continue
                    for (x in 0 until OUT_WIDTH) {
                        val sourceX = x + dx
                        if (sourceX !in 0 until OUT_WIDTH) continue
                        val target = y * OUT_WIDTH + x
                        val source = sourceY * OUT_WIDTH + sourceX
                        val a = pixels[source]
                        val b = reference[target]
                        val delta = abs(luma(a) - luma(b))
                        // Large changes are probably moving content: keep the newest frame.
                        if (delta <= 34) {
                            output[target] = average(output[target], a, count[target])
                            count[target] = min(count[target] + 1, 12)
                        }
                    }
                }
            }

            return Bitmap.createBitmap(output, OUT_WIDTH, OUT_HEIGHT, Bitmap.Config.ARGB_8888)
        } finally {
            bitmaps.forEach { it.recycle() }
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
                for (y in 8 until OUT_HEIGHT - 8 step sampleStep) {
                    val cy = y + dy
                    if (cy !in 0 until OUT_HEIGHT) continue
                    for (x in 8 until OUT_WIDTH - 8 step sampleStep) {
                        val cx = x + dx
                        if (cx !in 0 until OUT_WIDTH) continue
                        error += abs(candidate[cy * OUT_WIDTH + cx] - reference[y * OUT_WIDTH + x])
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
