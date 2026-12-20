package com.nightdelaycam

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.DataType
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

/**
 * Offline enhancement pipeline:
 * 1) multi-frame motion-aware denoising
 * 2) Zero-DCE neural low-light curve estimation
 * 3) strength-controlled blend with the denoised original
 *
 * Inference is throttled on purpose to protect mid-range phones from heat.
 */
internal class NightProcessingEngine(
    context: Context,
    private val buffer: DelayFrameBuffer,
    private val onStatus: (String) -> Unit
) {
    private val appContext = context.applicationContext
    private val thread = HandlerThread("NightDelayAI").also { it.start() }
    private val handler = Handler(thread.looper)
    private val busy = AtomicBoolean(false)
    private var frameCounter = 0
    @Volatile private var everyNFrames = 4
    private var enhancer: ZeroDceEnhancer? = null
    @Volatile private var closed = false

    fun onCapturedFrame(timestampMs: Long, strength: Int) {
        if (closed) return
        frameCounter++
        if (frameCounter % everyNFrames != 0) return
        if (!busy.compareAndSet(false, true)) return

        val posted = handler.post {
            val started = SystemClock.elapsedRealtime()
            try {
                val latest = buffer.recentOriginals(timestampMs, 12)
                if (latest.isEmpty()) return@post
                val count = TemporalStacker.chooseFrameCount(latest.last().originalJpeg)
                val selected = latest.takeLast(min(count, latest.size)).map { it.originalJpeg }
                val denoised = TemporalStacker.stack(selected) ?: return@post
                val enhanced = try {
                    if (strength > 0) {
                        val model = enhancer ?: ZeroDceEnhancer(appContext).also { enhancer = it }
                        model.enhance(denoised, strength.coerceIn(0, 100))
                    } else {
                        NightImageFilters.gentleTone(denoised)
                    }
                } catch (error: Exception) {
                    onStatus("AIモデル推論を一時停止: " + error.javaClass.simpleName)
                    NightImageFilters.gentleTone(denoised)
                } finally {
                    denoised.recycle()
                }

                val encoded = try {
                    val output = java.io.ByteArrayOutputStream()
                    enhanced.compress(Bitmap.CompressFormat.JPEG, 84, output)
                    output.toByteArray()
                } finally {
                    enhanced.recycle()
                }
                buffer.setEnhanced(
                    timestampMs,
                    encoded,
                    nowMs = SystemClock.elapsedRealtime()
                )

                val elapsed = SystemClock.elapsedRealtime() - started
                everyNFrames = when {
                    elapsed > 650L -> 12
                    elapsed > 350L -> 8
                    elapsed > 180L -> 6
                    else -> 4
                }
                onStatus("暗所処理: " + count + "枚合成 / AI " +
                    strength.coerceIn(0, 100) + "% / " + elapsed + "ms")
            } catch (error: OutOfMemoryError) {
                everyNFrames = 16
                onStatus("メモリ負荷を検出。AI処理頻度を低下しました")
            } catch (error: Exception) {
                everyNFrames = 12
                onStatus("暗所処理エラー: " + error.javaClass.simpleName)
            } finally {
                busy.set(false)
            }
        }
        if (!posted) busy.set(false)
    }

    fun close() {
        closed = true
        handler.post {
            try {
                enhancer?.close()
            } catch (_: Exception) {
            }
            enhancer = null
            thread.quitSafely()
        }
    }
}

internal class ZeroDceEnhancer(context: Context) : AutoCloseable {
    private val interpreter: Interpreter
    private val input = ByteBuffer.allocateDirect(MODEL_BYTES).order(ByteOrder.nativeOrder())
    private val output = ByteBuffer.allocateDirect(MODEL_BYTES).order(ByteOrder.nativeOrder())

    init {
        val bytes = context.assets.open("zerodce_512.tflite").use { it.readBytes() }
        val model = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        model.put(bytes)
        model.rewind()
        val options = Interpreter.Options().setNumThreads(2)
        interpreter = Interpreter(model, options)
        require(interpreter.getInputTensor(0).shape().contentEquals(intArrayOf(1, SIZE, SIZE, 3))) {
            "Zero-DCE input tensor shape mismatch"
        }
        require(interpreter.getOutputTensor(0).shape().contentEquals(intArrayOf(1, SIZE, SIZE, 3))) {
            "Zero-DCE output tensor shape mismatch"
        }
        require(interpreter.getInputTensor(0).dataType() == DataType.FLOAT32 &&
            interpreter.getOutputTensor(0).dataType() == DataType.FLOAT32
        ) {
            "Zero-DCE tensor type must be FLOAT32"
        }
    }

    fun enhance(source: Bitmap, strength: Int): Bitmap {
        if (strength <= 0) return source.copy(Bitmap.Config.ARGB_8888, false)

        // Fit without distortion and letterbox to the square model tensor.
        val scale = min(SIZE.toFloat() / source.width, SIZE.toFloat() / source.height)
        val contentWidth = (source.width * scale).toInt().coerceIn(1, SIZE)
        val contentHeight = (source.height * scale).toInt().coerceIn(1, SIZE)
        val offsetX = (SIZE - contentWidth) / 2
        val offsetY = (SIZE - contentHeight) / 2

        val inputImage = Bitmap.createScaledBitmap(source, contentWidth, contentHeight, true)
        val square = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        try {
            Canvas(square).apply {
                drawColor(Color.BLACK)
                drawBitmap(
                    inputImage,
                    offsetX.toFloat(),
                    offsetY.toFloat(),
                    Paint(Paint.FILTER_BITMAP_FLAG)
                )
            }
        } finally {
            if (inputImage !== source) inputImage.recycle()
        }

        val pixels = IntArray(SIZE * SIZE)
        try {
            square.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        } finally {
            square.recycle()
        }

        input.clear()
        for (color in pixels) {
            input.putFloat(Color.red(color) / 255f)
            input.putFloat(Color.green(color) / 255f)
            input.putFloat(Color.blue(color) / 255f)
        }
        input.rewind()
        output.clear()
        interpreter.run(input, output)
        output.rewind()

        val modelPixels = IntArray(contentWidth * contentHeight)
        for (y in 0 until contentHeight) {
            for (x in 0 until contentWidth) {
                val modelIndex = ((y + offsetY) * SIZE + x + offsetX) * 3 * 4
                val r = (output.getFloat(modelIndex).coerceIn(0f, 1f) * 255f).toInt()
                val g = (output.getFloat(modelIndex + 4).coerceIn(0f, 1f) * 255f).toInt()
                val b = (output.getFloat(modelIndex + 8).coerceIn(0f, 1f) * 255f).toInt()
                modelPixels[y * contentWidth + x] = Color.rgb(r, g, b)
            }
        }

        val modelSmall = Bitmap.createBitmap(
            modelPixels, contentWidth, contentHeight, Bitmap.Config.ARGB_8888
        )
        val sourceSmall = Bitmap.createScaledBitmap(source, contentWidth, contentHeight, true)
        val modelLarge = Bitmap.createScaledBitmap(modelSmall, source.width, source.height, true)
        val sourceLowLarge = Bitmap.createScaledBitmap(sourceSmall, source.width, source.height, true)

        val pixelCount = source.width * source.height
        val originalPixels = IntArray(pixelCount)
        val modelPixelsLarge = IntArray(pixelCount)
        val sourceLowPixels = IntArray(pixelCount)
        source.getPixels(originalPixels, 0, source.width, 0, 0, source.width, source.height)
        modelLarge.getPixels(modelPixelsLarge, 0, source.width, 0, 0, source.width, source.height)
        sourceLowLarge.getPixels(sourceLowPixels, 0, source.width, 0, 0, source.width, source.height)
        if (modelLarge !== modelSmall) modelSmall.recycle()
        modelLarge.recycle()
        if (sourceLowLarge !== source) sourceLowLarge.recycle()
        if (sourceSmall !== source && sourceSmall !== sourceLowLarge) sourceSmall.recycle()

        val result = IntArray(pixelCount)
        val blend = strength.coerceIn(0, 100) / 100f
        val detailGain = 0.65f
        for (i in 0 until pixelCount) {
            val original = originalPixels[i]
            val base = sourceLowPixels[i]
            val model = modelPixelsLarge[i]
            // Restore high-frequency source detail after the 512px neural pass.
            val rDetail = Color.red(original) - Color.red(base)
            val gDetail = Color.green(original) - Color.green(base)
            val bDetail = Color.blue(original) - Color.blue(base)
            val correctedR = (Color.red(model) + rDetail * detailGain).coerceIn(0f, 255f)
            val correctedG = (Color.green(model) + gDetail * detailGain).coerceIn(0f, 255f)
            val correctedB = (Color.blue(model) + bDetail * detailGain).coerceIn(0f, 255f)
            val r = (Color.red(original) * (1f - blend) + correctedR * blend).toInt().coerceIn(0, 255)
            val g = (Color.green(original) * (1f - blend) + correctedG * blend).toInt().coerceIn(0, 255)
            val b = (Color.blue(original) * (1f - blend) + correctedB * blend).toInt().coerceIn(0, 255)
            result[i] = Color.rgb(r, g, b)
        }
        return Bitmap.createBitmap(result, source.width, source.height, Bitmap.Config.ARGB_8888)
    }

    override fun close() {
        interpreter.close()
    }

    companion object {
        private const val SIZE = 512
        private const val CONTENT_HEIGHT = 288
        private const val PADDING = (SIZE - CONTENT_HEIGHT) / 2
        private const val MODEL_BYTES = SIZE * SIZE * 3 * 4
    }
}

/** Fallback used when the model fails or AI strength is set to zero. */
internal object NightImageFilters {
    fun gentleTone(source: Bitmap): Bitmap {
        val scaled = Bitmap.createScaledBitmap(source, source.width, source.height, true)
        val pixels = IntArray(scaled.width * scaled.height)
        scaled.getPixels(pixels, 0, scaled.width, 0, 0, scaled.width, scaled.height)
        var totalLuma = 0.0
        for (color in pixels) {
            totalLuma += Color.red(color) * 0.299 +
                Color.green(color) * 0.587 + Color.blue(color) * 0.114
        }
        val mean = totalLuma / max(1, pixels.size)
        val gamma = when {
            mean < 35.0 -> 0.62
            mean < 65.0 -> 0.72
            mean < 100.0 -> 0.82
            else -> 0.94
        }
        val lut = IntArray(256) { i ->
            (255.0 * Math.pow(i / 255.0, gamma)).toInt().coerceIn(0, 255)
        }
        for (i in pixels.indices) {
            val c = pixels[i]
            pixels[i] = Color.rgb(
                lut[Color.red(c)],
                lut[Color.green(c)],
                lut[Color.blue(c)]
            )
        }
        val result = Bitmap.createBitmap(pixels, scaled.width, scaled.height, Bitmap.Config.ARGB_8888)
        if (scaled !== source) scaled.recycle()
        return result
    }
}
