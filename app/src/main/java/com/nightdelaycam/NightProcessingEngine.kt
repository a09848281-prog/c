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
import kotlin.math.ln
import kotlin.math.pow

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
    @Volatile private var everyNFrames = 3
    private var denoiser: NafNetDenoiser? = null
    private var denoiserAttempted = false
    private var enhancer: ZeroDceEnhancer? = null
    private var enhancerAttempted = false
    @Volatile private var closed = false

    fun onCapturedFrame(timestampMs: Long, strength: Int) {
        if (closed) return
        frameCounter++
        // Allow Camera2 to finish opening and populate its frame ring before AI setup.
        if (frameCounter < 32) return
        if (frameCounter % everyNFrames != 0) return
        if (!busy.compareAndSet(false, true)) return

        val posted = handler.post {
            val started = SystemClock.elapsedRealtime()
            try {
                if (!denoiserAttempted) {
                    denoiserAttempted = true
                    denoiser = try {
                        NafNetDenoiser(appContext).also {
                            onStatus("AIノイズ除去モデル NAFNet CPU 準備完了")
                        }
                    } catch (error: Throwable) {
                        onStatus("NAFNet CPUモデルを利用できないため時間方向ノイズ低減を使用: " +
                            error.javaClass.simpleName)
                        null
                    }
                }
                if (!enhancerAttempted) {
                    enhancerAttempted = true
                    enhancer = try {
                        ZeroDceEnhancer(appContext).also {
                            onStatus("Zero-DCE AI実行: " + it.backendLabel)
                        }
                    } catch (error: Throwable) {
                        onStatus("Zero-DCEモデルを利用できないため安全な明るさ補正を使用: " +
                            error.javaClass.simpleName)
                        null
                    }
                }

                val recent = buffer.recentOriginals(timestampMs, 8)
                if (recent.isEmpty()) return@post
                val count = TemporalStacker.chooseFrameCount(recent.last().originalJpeg)
                val selected = recent.takeLast(min(count, recent.size)).map { it.originalJpeg }
                val fused = TemporalStacker.stack(selected) ?: return@post

                val denoised = try {
                    denoiser?.denoise(fused) ?: fused.copy(Bitmap.Config.ARGB_8888, false)
                } catch (error: Throwable) {
                    onStatus("NAFNet処理をスキップ: " + error.javaClass.simpleName)
                    fused.copy(Bitmap.Config.ARGB_8888, false)
                } finally {
                    fused.recycle()
                }

                val neuralEnhanced = try {
                    enhancer?.enhance(denoised, strength.coerceIn(0, 100))
                        ?: denoised.copy(Bitmap.Config.ARGB_8888, false)
                } finally {
                    denoised.recycle()
                }

                val finalImage = try {
                    NightImageFilters.strongTone(neuralEnhanced)
                } finally {
                    neuralEnhanced.recycle()
                }

                val encoded = try {
                    val stream = java.io.ByteArrayOutputStream()
                    finalImage.compress(Bitmap.CompressFormat.JPEG, 88, stream)
                    stream.toByteArray()
                } finally {
                    finalImage.recycle()
                }

                buffer.setEnhanced(timestampMs, encoded, nowMs = SystemClock.elapsedRealtime())
                val elapsed = SystemClock.elapsedRealtime() - started
                everyNFrames = when {
                    elapsed > 900L -> 12
                    elapsed > 600L -> 9
                    elapsed > 350L -> 6
                    elapsed > 180L -> 4
                    else -> 3
                }
                val noiseStage = if (denoiser != null) "NAFNet CPU" else "Temporal/ISP"
                onStatus("暗所AI: " + noiseStage + " + Zero-DCE " +
                    strength.coerceIn(0, 100) + "% / " + elapsed + "ms / " + count + "枚融合")
            } catch (_: OutOfMemoryError) {
                everyNFrames = 16
                onStatus("AIメモリ負荷を検出。AI処理頻度を低下しました")
            } catch (error: Throwable) {
                everyNFrames = 12
                onStatus("暗所AIエラー: " + error.javaClass.simpleName)
            } finally {
                busy.set(false)
            }
        }
        if (!posted) busy.set(false)
    }

    fun close() {
        closed = true
        handler.post {
            try { denoiser?.close() } catch (_: Exception) { }
            try { enhancer?.close() } catch (_: Exception) { }
            denoiser = null
            enhancer = null
            thread.quitSafely()
        }
    }
}

/**
 * NAFNet-SIDD-width32 real-image denoiser.
 * The published model expects NCHW [1,3,256,256] RGB values in [0,1].
 * It is run on the TensorFlow Lite CPU backend for stability across Android GPU drivers.
 * Model setup occurs only after the camera has started, on the dedicated AI worker.
 */
internal class NafNetDenoiser(context: Context) : AutoCloseable {
    private val interpreter: Interpreter
    private val input = ByteBuffer.allocateDirect(TENSOR_BYTES).order(ByteOrder.nativeOrder())
    private val output = ByteBuffer.allocateDirect(TENSOR_BYTES).order(ByteOrder.nativeOrder())

    init {
        val bytes = context.assets.open(MODEL_NAME).use { it.readBytes() }
        val model = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        model.put(bytes)
        model.rewind()

        interpreter = Interpreter(model, Interpreter.Options().setNumThreads(2))

        require(interpreter.getInputTensor(0).shape().contentEquals(intArrayOf(1, 3, SIZE, SIZE))) {
            "NAFNet input tensor must be [1,3,256,256]"
        }
        require(interpreter.getOutputTensor(0).shape().contentEquals(intArrayOf(1, 3, SIZE, SIZE))) {
            "NAFNet output tensor must be [1,3,256,256]"
        }

        // Compile the GPU graph on the AI worker, never on the UI thread.
        input.clear()
        repeat(INPUT_FLOATS) { input.putFloat(0f) }
        input.rewind()
        output.clear()
        interpreter.run(input, output)
    }

    fun denoise(source: Bitmap): Bitmap {
        val scaled = Bitmap.createScaledBitmap(source, SIZE, CONTENT_HEIGHT, true)
        val contentPixels = IntArray(SIZE * CONTENT_HEIGHT)
        scaled.getPixels(contentPixels, 0, SIZE, 0, 0, SIZE, CONTENT_HEIGHT)
        scaled.recycle()

        // Edge-replicated padding preserves the camera's 16:9 aspect ratio.
        val padded = IntArray(SIZE * SIZE)
        for (y in 0 until SIZE) {
            val sourceY = when {
                y < PAD_TOP -> 0
                y >= PAD_TOP + CONTENT_HEIGHT -> CONTENT_HEIGHT - 1
                else -> y - PAD_TOP
            }
            System.arraycopy(contentPixels, sourceY * SIZE, padded, y * SIZE, SIZE)
        }

        input.clear()
        for (channel in 0..2) {
            for (color in padded) {
                val value = when (channel) {
                    0 -> Color.red(color)
                    1 -> Color.green(color)
                    else -> Color.blue(color)
                }
                input.putFloat(value / 255f)
            }
        }
        input.rewind()
        output.clear()
        interpreter.run(input, output)
        output.rewind()

        val denoisedPixels = IntArray(SIZE * CONTENT_HEIGHT)
        for (y in 0 until CONTENT_HEIGHT) {
            val modelY = y + PAD_TOP
            for (x in 0 until SIZE) {
                val outIndex = modelY * SIZE + x
                val r = (output.getFloat(outIndex * 4) * 255f).toInt().coerceIn(0, 255)
                val g = (output.getFloat((SIZE * SIZE + outIndex) * 4) * 255f).toInt().coerceIn(0, 255)
                val b = (output.getFloat((2 * SIZE * SIZE + outIndex) * 4) * 255f).toInt().coerceIn(0, 255)
                denoisedPixels[y * SIZE + x] = Color.rgb(r, g, b)
            }
        }

        val small = Bitmap.createBitmap(
            denoisedPixels, SIZE, CONTENT_HEIGHT, Bitmap.Config.ARGB_8888
        )
        val full = Bitmap.createScaledBitmap(small, source.width, source.height, true)
        small.recycle()

        val original = IntArray(source.width * source.height)
        val clean = IntArray(original.size)
        source.getPixels(original, 0, source.width, 0, 0, source.width, source.height)
        full.getPixels(clean, 0, source.width, 0, 0, source.width, source.height)
        full.recycle()

        // Blend back a little original texture to avoid a waxy/plastic appearance.
        val mixed = IntArray(original.size)
        for (i in original.indices) {
            val a = original[i]
            val b = clean[i]
            mixed[i] = Color.rgb(
                (Color.red(b) * 0.90f + Color.red(a) * 0.10f).toInt().coerceIn(0, 255),
                (Color.green(b) * 0.90f + Color.green(a) * 0.10f).toInt().coerceIn(0, 255),
                (Color.blue(b) * 0.90f + Color.blue(a) * 0.10f).toInt().coerceIn(0, 255)
            )
        }
        return Bitmap.createBitmap(mixed, source.width, source.height, Bitmap.Config.ARGB_8888)
    }

    override fun close() {
        interpreter.close()
    }

    companion object {
        private const val MODEL_NAME = "nafnet_sidd_width32_fp16.tflite"
        private const val SIZE = 256
        private const val CONTENT_HEIGHT = 144
        private const val PAD_TOP = (SIZE - CONTENT_HEIGHT) / 2
        private const val INPUT_FLOATS = 3 * SIZE * SIZE
        private const val TENSOR_BYTES = INPUT_FLOATS * 4
    }
}

internal class ZeroDceEnhancer(context: Context) : AutoCloseable {
    private val interpreter: Interpreter
    private val input = ByteBuffer.allocateDirect(MODEL_BYTES).order(ByteOrder.nativeOrder())
    private val output = ByteBuffer.allocateDirect(MODEL_BYTES).order(ByteOrder.nativeOrder())
    val backendLabel: String

    init {
        val bytes = context.assets.open("zerodce_512.tflite").use { it.readBytes() }
        val model = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        model.put(bytes)
        model.rewind()

        // Avoid native GPU delegate initialization here: several mid-range Android
        // drivers terminate the whole process instead of returning a recoverable error.
        // XNNPACK/CPU keeps the camera path independent from vendor GPU drivers.
        interpreter = Interpreter(model, Interpreter.Options().setNumThreads(2))
        backendLabel = "CPU 安定モード"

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

/** Per-frame adaptive exposure lift plus a stronger post-neural tone curve. */
internal object NightImageFilters {
    /**
     * Fast edge-aware spatial denoising on NV21, before shadow lifting.
     * Luma and chroma are filtered independently so color speckles are reduced
     * without smearing luminance edges as much as a plain RGB blur would.
     */
    fun spatialDenoiseNv21(nv21: ByteArray, width: Int, height: Int) {
        val ySize = width * height
        if (width < 4 || height < 4 || width % 2 != 0 || height % 2 != 0 ||
            nv21.size < ySize + ySize / 2
        ) return

        val sourceY = nv21.copyOfRange(0, ySize)
        // 5-tap bilateral-like luma filter. Noise is reduced more in shadows,
        // while large local gradients protect real edges and fine detail.
        for (y in 1 until height - 1) {
            val row = y * width
            for (x in 1 until width - 1) {
                val index = row + x
                val center = sourceY[index].toInt() and 0xFF
                val left = sourceY[index - 1].toInt() and 0xFF
                val right = sourceY[index + 1].toInt() and 0xFF
                val up = sourceY[index - width].toInt() and 0xFF
                val down = sourceY[index + width].toInt() and 0xFF

                val wl = rangeWeight(kotlin.math.abs(left - center), 28f)
                val wr = rangeWeight(kotlin.math.abs(right - center), 28f)
                val wu = rangeWeight(kotlin.math.abs(up - center), 28f)
                val wd = rangeWeight(kotlin.math.abs(down - center), 28f)
                val totalWeight = 3f + wl + wr + wu + wd
                val smooth = (
                    center * 3f + left * wl + right * wr + up * wu + down * wd
                ) / totalWeight

                val shadow = ((150 - center).coerceIn(0, 150)) / 150f
                val gradient = max(
                    kotlin.math.abs(left - right),
                    kotlin.math.abs(up - down)
                )
                val edgeProtection = (1f - gradient / 150f).coerceIn(0.34f, 1f)
                val amount = (0.20f + 0.42f * shadow) * edgeProtection
                nv21[index] = (center * (1f - amount) + smooth * amount)
                    .toInt().coerceIn(0, 255).toByte()
            }
        }

        // Chroma is already 4:2:0 subsampled. A separate edge-aware cross filter
        // removes colored speckles (red/blue blotches) with less visible detail loss.
        val uvStart = ySize
        val uvSource = nv21.copyOfRange(uvStart, nv21.size)
        val chromaWidth = width / 2
        val chromaHeight = height / 2
        for (cy in 1 until chromaHeight - 1) {
            for (cx in 1 until chromaWidth - 1) {
                val uvIndex = cy * width + cx * 2
                val yIndex = (cy * 2) * width + cx * 2
                val centerY = sourceY[yIndex].toInt() and 0xFF
                val neighborOffsets = intArrayOf(-width, -2, 2, width)
                val neighborYOffsets = intArrayOf(-2 * width, -2, 2, 2 * width)

                for (channel in 0..1) {
                    val localIndex = uvIndex + channel
                    val center = uvSource[localIndex].toInt() and 0xFF
                    var weighted = center * 4f
                    var weights = 4f
                    for (n in neighborOffsets.indices) {
                        val neighbor = uvSource[localIndex + neighborOffsets[n]].toInt() and 0xFF
                        val neighborY = sourceY[yIndex + neighborYOffsets[n]].toInt() and 0xFF
                        val edgeWeight = rangeWeight(kotlin.math.abs(neighborY - centerY), 42f)
                        weighted += neighbor * edgeWeight
                        weights += edgeWeight
                    }
                    val smooth = weighted / weights
                    val shadow = ((150 - centerY).coerceIn(0, 150)) / 150f
                    val amount = 0.30f + 0.28f * shadow
                    nv21[uvStart + localIndex] =
                        (center * (1f - amount) + smooth * amount)
                            .toInt().coerceIn(0, 255).toByte()
                }
            }
        }
    }

    /**
     * Adaptive shadow lift applied to every captured frame.
     * The median is moved higher than the previous build, while a soft shoulder
     * keeps lamps and other bright areas from clipping as quickly.
     */
    fun brightenNv21(nv21: ByteArray, width: Int, height: Int) {
        val ySize = width * height
        if (nv21.size < ySize + ySize / 2 || ySize <= 0) return
        val histogram = IntArray(256)
        var samples = 0
        var index = 0
        while (index < ySize) {
            histogram[nv21[index].toInt() and 0xFF]++
            samples++
            index += 32
        }
        val median = percentile(histogram, samples, 0.50).coerceAtLeast(1)
        val p95 = percentile(histogram, samples, 0.95)
        val desiredMid = when {
            p95 >= 250 -> 106f
            p95 >= 232 -> 116f
            else -> 128f
        }
        val gamma = (ln(desiredMid / 255f) / ln(median / 255f)).coerceIn(0.18f, 0.92f)
        val lut = IntArray(256) { value ->
            val x = value / 255f
            val raised = 255f * x.pow(gamma)
            val shoulder = if (raised > 212f) 212f + (raised - 212f) * 0.60f else raised
            shoulder.toInt().coerceIn(0, 255)
        }
        for (i in 0 until ySize) {
            nv21[i] = lut[nv21[i].toInt() and 0xFF].toByte()
        }
    }

    /**
     * Second shadow recovery pass after the neural enhancer. It operates on
     * luminance deltas, rather than independently stretching RGB channels.
     */
    fun strongTone(source: Bitmap): Bitmap {
        val width = source.width
        val height = source.height
        val pixels = IntArray(width * height)
        source.getPixels(pixels, 0, width, 0, 0, width, height)
        val histogram = IntArray(256)
        for (color in pixels) histogram[luma(color)]++

        val median = percentile(histogram, pixels.size, 0.50).coerceAtLeast(1)
        val p95 = percentile(histogram, pixels.size, 0.95)
        val desiredMid = when {
            p95 > 242 -> 108f
            p95 > 222 -> 118f
            else -> 130f
        }
        val gamma = (ln(desiredMid / 255f) / ln(median / 255f)).coerceIn(0.20f, 0.94f)
        val lut = IntArray(256) { value ->
            val x = value / 255f
            val raised = 255f * x.pow(gamma)
            val shoulder = if (raised > 216f) 216f + (raised - 216f) * 0.58f else raised
            shoulder.toInt().coerceIn(0, 255)
        }

        for (i in pixels.indices) {
            val color = pixels[i]
            val oldY = luma(color)
            val delta = lut[oldY] - oldY
            pixels[i] = Color.rgb(
                (Color.red(color) + delta).coerceIn(0, 255),
                (Color.green(color) + delta).coerceIn(0, 255),
                (Color.blue(color) + delta).coerceIn(0, 255)
            )
        }
        return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
    }

    /** Legacy fallback entry point. */
    fun gentleTone(source: Bitmap): Bitmap = strongTone(source)

    private fun rangeWeight(difference: Int, sigma: Float): Float =
        1f / (1f + difference / sigma)

    private fun percentile(histogram: IntArray, total: Int, fraction: Double): Int {
        if (total <= 0) return 0
        val target = (total * fraction).toInt().coerceAtLeast(1)
        var accumulated = 0
        for (i in histogram.indices) {
            accumulated += histogram[i]
            if (accumulated >= target) return i
        }
        return 255
    }

    private fun luma(color: Int): Int =
        (Color.red(color) * 0.299 + Color.green(color) * 0.587 +
            Color.blue(color) * 0.114).toInt().coerceIn(0, 255)
}
