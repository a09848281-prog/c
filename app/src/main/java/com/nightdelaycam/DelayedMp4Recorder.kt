package com.nightdelaycam

import android.content.ContentValues
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.media.MediaRecorder
import android.net.Uri
import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.os.SystemClock
import android.provider.MediaStore
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import java.io.Closeable
import java.nio.ByteBuffer
import java.util.ArrayDeque
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

internal enum class RecordingMode {
    ORIGINAL, ENHANCED, BOTH
}

/**
 * Encodes delayed frames (not the live camera stream) to H.264/AAC MP4.
 * BOTH creates a synchronized split-screen comparison file to avoid running two
 * heavyweight video encoders on a mid-range phone.
 */
internal class DelayedMp4Recorder(
    context: Context,
    private val mode: RecordingMode,
    private val fps: Int,
    includeAudio: Boolean,
    private val onStatus: (String) -> Unit
) : Closeable {
    private val appContext = context.applicationContext
    private val resolver = appContext.contentResolver
    private val worker = HandlerThread("NightDelayRecorder").also { it.start() }
    private val handler = Handler(worker.looper)
    private val requestedAudio = includeAudio
    private val recordingStartTimestampMs = SystemClock.elapsedRealtime()
    private val audioActive = AtomicBoolean(false)
    private val queuedAudioChunks = AtomicInteger(0)
    private val queuedVideoFrames = AtomicInteger(0)

    private var videoCodec: MediaCodec? = null
    private var audioCodec: MediaCodec? = null
    private var audioRecord: AudioRecord? = null
    private var audioThread: Thread? = null
    private var muxer: MediaMuxer? = null
    private var outputUri: Uri? = null
    private var outputDescriptor: android.os.ParcelFileDescriptor? = null

    private var videoTrack = -1
    private var audioTrack = -1
    private var muxerStarted = false
    private var videoEos = false
    private var audioEos = false
    private var frameNumber = 0L
    private var audioSampleFrames = 0L
    private var lastVideoPtsUs = -1L
    @Volatile private var failed = false
    @Volatile private var finishing = false
    private val pendingSamples = ArrayDeque<EncodedSample>()
    private val audioChunks = ArrayDeque<AudioChunk>()
    private var audioStartOffsetUs = 0L
    private var audioEnabled = includeAudio

    private data class EncodedSample(
        val isVideo: Boolean,
        val bytes: ByteArray,
        val ptsUs: Long,
        val flags: Int
    )

    private data class AudioChunk(val pcm: ByteArray, val ptsUs: Long)

    init {
        handler.post { startInternal() }
    }

    fun enqueueFrame(originalJpeg: ByteArray, enhancedJpeg: ByteArray?, captureTimestampMs: Long) {
        if (finishing || failed || captureTimestampMs < recordingStartTimestampMs) return
        // AI enhancement is asynchronous; keep every captured frame so video motion never freezes.
        // A slow codec must never create an unbounded queue of copied camera frames.
        if (queuedVideoFrames.incrementAndGet() > MAX_QUEUED_VIDEO_FRAMES) {
            queuedVideoFrames.decrementAndGet()
            return
        }
        val originalCopy = originalJpeg.copyOf()
        val enhancedCopy = enhancedJpeg?.copyOf()
        val posted = handler.post {
            try {
                if (!finishing && !failed) {
                    encodeVideoFrame(originalCopy, enhancedCopy, captureTimestampMs)
                }
            } catch (error: Exception) {
                fail("動画エンコードに失敗: " + error.javaClass.simpleName)
            } finally {
                originalCopy.fill(0)
                enhancedCopy?.fill(0)
                queuedVideoFrames.decrementAndGet()
            }
        }
        if (!posted) {
            originalCopy.fill(0)
            enhancedCopy?.fill(0)
            queuedVideoFrames.decrementAndGet()
        }
    }

    fun stop() {
        if (finishing) return
        finishing = true
        handler.post { finishInternal() }
    }

    private fun startInternal() {
        try {
            createOutput()
            startVideoEncoder()
            if (requestedAudio) {
                try {
                    startAudioEncoder()
                } catch (error: Exception) {
                    audioEnabled = false
                    onStatus("マイク録音を開始できないため映像のみで録画します")
                    releaseAudio()
                }
            }
            onStatus("録画中: " + outputName())
        } catch (error: Exception) {
            fail("録画開始失敗: " + error.javaClass.simpleName)
        }
    }

    private fun createOutput() {
        val stamp = java.text.SimpleDateFormat("yyyyMMdd_HHmmss", java.util.Locale.US)
            .format(java.util.Date())
        val label = when (mode) {
            RecordingMode.ORIGINAL -> "Original"
            RecordingMode.ENHANCED -> "Enhanced"
            RecordingMode.BOTH -> "Compare"
        }
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, "NightDelay_${label}_${stamp}.mp4")
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/NightDelayCam")
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        outputUri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
            ?: error("MediaStore URIを作成できません")
        outputDescriptor = resolver.openFileDescriptor(outputUri!!, "rw")
            ?: error("保存先ファイルを開けません")
        muxer = MediaMuxer(
            outputDescriptor!!.fileDescriptor,
            MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4
        )
    }

    private fun startVideoEncoder() {
        val format = MediaFormat.createVideoFormat(MIME_AVC, VIDEO_WIDTH, VIDEO_HEIGHT).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, VIDEO_BIT_RATE)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps.coerceIn(15, 30))
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
            setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR)
        }
        videoCodec = MediaCodec.createEncoderByType(MIME_AVC).also {
            it.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            it.start()
        }
    }

    private fun startAudioEncoder() {
        val sampleRate = 48_000
        val minBuffer = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )
        require(minBuffer > 0) { "AudioRecord buffer size unavailable" }
        val bufferSize = maxOf(minBuffer * 2, 8192)
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufferSize
        )
        require(recorder.state == AudioRecord.STATE_INITIALIZED) { "AudioRecord not initialized" }

        val format = MediaFormat.createAudioFormat(MIME_AAC, sampleRate, 1).apply {
            setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
            setInteger(MediaFormat.KEY_BIT_RATE, AUDIO_BIT_RATE)
            setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, bufferSize)
        }
        audioCodec = MediaCodec.createEncoderByType(MIME_AAC).also {
            it.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            it.start()
        }
        audioRecord = recorder
        recorder.startRecording()
        audioStartOffsetUs =
            (SystemClock.elapsedRealtime() - recordingStartTimestampMs) * 1_000L
        audioActive.set(true)
        audioThread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
            val pcm = ByteArray(4096)
            while (audioActive.get()) {
                val read = try {
                    recorder.read(pcm, 0, pcm.size, AudioRecord.READ_BLOCKING)
                } catch (_: Exception) {
                    -1
                }
                if (read > 0) {
                    val ptsUs = audioStartOffsetUs +
                        audioSampleFrames * 1_000_000L / AUDIO_SAMPLE_RATE
                    audioSampleFrames += read / 2
                    if (queuedAudioChunks.incrementAndGet() <= MAX_QUEUED_AUDIO_CHUNKS) {
                        val copy = pcm.copyOf(read)
                        synchronized(audioChunks) {
                            audioChunks.addLast(AudioChunk(copy, ptsUs))
                        }
                        handler.post {
                            if (!finishing && !failed) drainPendingAudioChunks()
                        }
                    } else {
                        queuedAudioChunks.decrementAndGet()
                    }
                } else if (read < 0) {
                    break
                }
            }
        }, "NightDelayAudioCapture").also { it.start() }
    }

    private fun encodeVideoFrame(originalJpeg: ByteArray, enhancedJpeg: ByteArray?, captureTimestampMs: Long) {
        val codec = videoCodec ?: return
        val pts = (captureTimestampMs - recordingStartTimestampMs) * 1_000L
        if (pts <= lastVideoPtsUs) return
        val bitmap = when (mode) {
            RecordingMode.ORIGINAL -> BitmapFactory.decodeByteArray(originalJpeg, 0, originalJpeg.size)
            RecordingMode.ENHANCED -> {
                val bytes = enhancedJpeg ?: originalJpeg
                BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            }
            RecordingMode.BOTH -> composeComparison(originalJpeg, enhancedJpeg ?: originalJpeg)
        } ?: throw IllegalStateException("JPEGデコードに失敗")

        try {
            val scaled = fitToVideoFrame(bitmap)
            try {
                val inputIndex = codec.dequeueInputBuffer(INPUT_TIMEOUT_US)
                if (inputIndex < 0) {
                    drainCodec(codec, isVideo = true)
                    return
                }
                val image = codec.getInputImage(inputIndex)
                    ?: throw IllegalStateException("H.264 encoder has no flexible YUV input image")
                val inputSize = try {
                    writeBitmapToYuvImage(scaled, image)
                    image.planes.sumOf { it.buffer.capacity() }
                } finally {
                    image.close()
                }
                lastVideoPtsUs = pts
                codec.queueInputBuffer(inputIndex, 0, inputSize, pts, 0)
                frameNumber++
                drainCodec(codec, isVideo = true)
            } finally {
                if (scaled !== bitmap) scaled.recycle()
            }
        } finally {
            bitmap.recycle()
        }
    }

    private fun fitToVideoFrame(source: Bitmap): Bitmap {
        if (source.width == VIDEO_WIDTH && source.height == VIDEO_HEIGHT) return source
        val output = Bitmap.createBitmap(VIDEO_WIDTH, VIDEO_HEIGHT, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        canvas.drawColor(Color.BLACK)
        val destination = fitRect(
            source.width, source.height, 0, 0, VIDEO_WIDTH, VIDEO_HEIGHT
        )
        canvas.drawBitmap(source, null, destination, Paint(Paint.FILTER_BITMAP_FLAG))
        return output
    }

    private fun composeComparison(originalJpeg: ByteArray, enhancedJpeg: ByteArray): Bitmap {
        val original = BitmapFactory.decodeByteArray(originalJpeg, 0, originalJpeg.size)
            ?: throw IllegalStateException("Original JPEG decode failed")
        val enhanced = BitmapFactory.decodeByteArray(enhancedJpeg, 0, enhancedJpeg.size)
            ?: run {
                original.recycle()
                throw IllegalStateException("Enhanced JPEG decode failed")
            }
        val output = Bitmap.createBitmap(VIDEO_WIDTH, VIDEO_HEIGHT, Bitmap.Config.ARGB_8888)
        try {
            val canvas = Canvas(output)
            canvas.drawColor(Color.BLACK)
            val paint = Paint(Paint.FILTER_BITMAP_FLAG)
            val left = fitRect(original.width, original.height, 0, 0, VIDEO_WIDTH / 2, VIDEO_HEIGHT)
            val right = fitRect(enhanced.width, enhanced.height, VIDEO_WIDTH / 2, 0, VIDEO_WIDTH / 2, VIDEO_HEIGHT)
            canvas.drawBitmap(original, null, left, paint)
            canvas.drawBitmap(enhanced, null, right, paint)
            paint.color = Color.WHITE
            paint.textSize = 34f
            canvas.drawText("ORIGINAL", 24f, 44f, paint)
            canvas.drawText("ENHANCED", VIDEO_WIDTH / 2f + 24f, 44f, paint)
            return output
        } finally {
            original.recycle()
            enhanced.recycle()
        }
    }

    private fun fitRect(sw: Int, sh: Int, left: Int, top: Int, width: Int, height: Int): android.graphics.RectF {
        val scale = minOf(width.toFloat() / sw, height.toFloat() / sh)
        val w = sw * scale
        val h = sh * scale
        val l = left + (width - w) / 2f
        val t = top + (height - h) / 2f
        return android.graphics.RectF(l, t, l + w, t + h)
    }

    private fun writeBitmapToYuvImage(bitmap: Bitmap, image: android.media.Image) {
        val planes = image.planes
        require(planes.size >= 3) { "YUV420 encoder input has less than three planes" }
        val pixels = IntArray(VIDEO_WIDTH * VIDEO_HEIGHT)
        bitmap.getPixels(pixels, 0, VIDEO_WIDTH, 0, 0, VIDEO_WIDTH, VIDEO_HEIGHT)

        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val yBuffer = yPlane.buffer
        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer
        val yBase = yBuffer.position()
        val uBase = uBuffer.position()
        val vBase = vBuffer.position()

        for (y in 0 until VIDEO_HEIGHT) {
            val row = yBase + y * yPlane.rowStride
            for (x in 0 until VIDEO_WIDTH) {
                val c = pixels[y * VIDEO_WIDTH + x]
                val value = (0.257 * Color.red(c) + 0.504 * Color.green(c) +
                    0.098 * Color.blue(c) + 16.0).toInt().coerceIn(0, 255)
                yBuffer.put(row + x * yPlane.pixelStride, value.toByte())
            }
        }
        for (y in 0 until VIDEO_HEIGHT step 2) {
            for (x in 0 until VIDEO_WIDTH step 2) {
                var r = 0
                var g = 0
                var b = 0
                for (dy in 0..1) for (dx in 0..1) {
                    val c = pixels[(y + dy) * VIDEO_WIDTH + x + dx]
                    r += Color.red(c); g += Color.green(c); b += Color.blue(c)
                }
                r /= 4; g /= 4; b /= 4
                val u = (-0.148 * r - 0.291 * g + 0.439 * b + 128.0).toInt().coerceIn(0, 255)
                val v = (0.439 * r - 0.368 * g - 0.071 * b + 128.0).toInt().coerceIn(0, 255)
                val chromaX = x / 2
                val chromaY = y / 2
                uBuffer.put(uBase + chromaY * uPlane.rowStride + chromaX * uPlane.pixelStride, u.toByte())
                vBuffer.put(vBase + chromaY * vPlane.rowStride + chromaX * vPlane.pixelStride, v.toByte())
            }
        }
    }

    private fun drainPendingAudioChunks() {
        while (true) {
            val chunk = synchronized(audioChunks) {
                if (audioChunks.isEmpty()) null else audioChunks.removeFirst()
            } ?: return
            try {
                encodeAudioChunk(chunk.pcm, chunk.ptsUs)
            } finally {
                chunk.pcm.fill(0)
                queuedAudioChunks.decrementAndGet()
            }
        }
    }

    private fun encodeAudioChunk(pcm: ByteArray, ptsUs: Long) {
        val codec = audioCodec ?: return
        val inputIndex = codec.dequeueInputBuffer(INPUT_TIMEOUT_US)
        if (inputIndex >= 0) {
            val input = codec.getInputBuffer(inputIndex)
            if (input != null) {
                input.clear()
                val size = minOf(pcm.size, input.remaining())
                input.put(pcm, 0, size)
                codec.queueInputBuffer(inputIndex, 0, size, ptsUs, 0)
            } else {
                codec.queueInputBuffer(inputIndex, 0, 0, ptsUs, 0)
            }
        }
        drainCodec(codec, isVideo = false)
    }

    private fun drainCodec(codec: MediaCodec, isVideo: Boolean) {
        val info = MediaCodec.BufferInfo()
        while (true) {
            val index = codec.dequeueOutputBuffer(info, 0)
            when {
                index == MediaCodec.INFO_TRY_AGAIN_LATER -> return
                index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    val format = codec.outputFormat
                    if (isVideo && videoTrack < 0) {
                        videoTrack = muxer!!.addTrack(format)
                    } else if (!isVideo && audioTrack < 0) {
                        audioTrack = muxer!!.addTrack(format)
                    }
                    maybeStartMuxer()
                }
                index >= 0 -> {
                    val output = codec.getOutputBuffer(index)
                    if (output != null && info.size > 0 &&
                        info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0
                    ) {
                        val data = output.duplicate()
                        data.position(info.offset)
                        data.limit(info.offset + info.size)
                        val bytes = ByteArray(data.remaining())
                        data.get(bytes)
                        writeOrQueueSample(EncodedSample(isVideo, bytes, info.presentationTimeUs, info.flags))
                    }
                    val isEos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    codec.releaseOutputBuffer(index, false)
                    if (isEos) {
                        if (isVideo) videoEos = true else audioEos = true
                        return
                    }
                }
            }
        }
    }

    private fun writeOrQueueSample(sample: EncodedSample) {
        if (muxerStarted) {
            writeSample(sample)
        } else {
            if (pendingSamples.size >= MAX_PENDING_SAMPLES) pendingSamples.removeFirst()
            pendingSamples.addLast(sample)
        }
    }

    private fun maybeStartMuxer() {
        if (muxerStarted || videoTrack < 0) return
        if (audioEnabled && audioTrack < 0) return
        muxer!!.start()
        muxerStarted = true
        while (pendingSamples.isNotEmpty()) writeSample(pendingSamples.removeFirst())
    }

    private fun writeSample(sample: EncodedSample) {
        val track = if (sample.isVideo) videoTrack else audioTrack
        if (!muxerStarted || track < 0 || sample.bytes.isEmpty()) return
        val buffer = ByteBuffer.wrap(sample.bytes)
        val info = MediaCodec.BufferInfo().apply {
            set(0, sample.bytes.size, sample.ptsUs, sample.flags)
        }
        muxer?.writeSampleData(track, buffer, info)
    }

    private fun finishInternal() {
        if (failed) {
            try {
                releaseEverything(deleteOutput = true)
            } finally {
                worker.quitSafely()
            }
            return
        }
        try {
            audioActive.set(false)
            try { audioRecord?.stop() } catch (_: Exception) { }
            try { audioThread?.join(500) } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
            drainPendingAudioChunks()

            val video = videoCodec
            val audio = audioCodec
            var videoEosQueued = video == null || videoEos
            var audioEosQueued = !audioEnabled || audio == null || audioEos

            // Retry input-buffer acquisition until EOS is actually queued, then drain
            // both encoders to EOS. Never publish a file with a silently truncated tail.
            for (attempt in 0 until 600) {
                if (!videoEosQueued) {
                    val index = video!!.dequeueInputBuffer(INPUT_TIMEOUT_US)
                    if (index >= 0) {
                        video.queueInputBuffer(
                            index, 0, 0, (lastVideoPtsUs + 1L).coerceAtLeast(0L),
                            MediaCodec.BUFFER_FLAG_END_OF_STREAM
                        )
                        videoEosQueued = true
                    }
                }
                if (!audioEosQueued) {
                    val index = audio!!.dequeueInputBuffer(INPUT_TIMEOUT_US)
                    if (index >= 0) {
                        val pts = audioStartOffsetUs +
                            audioSampleFrames * 1_000_000L / AUDIO_SAMPLE_RATE
                        audio.queueInputBuffer(
                            index, 0, 0, pts, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                        )
                        audioEosQueued = true
                    }
                }

                if (video != null && !videoEos) drainCodec(video, isVideo = true)
                if (audioEnabled && audio != null && !audioEos) drainCodec(audio, isVideo = false)

                if ((videoEos || video == null) && (audioEos || !audioEnabled || audio == null)) {
                    break
                }
                Thread.sleep(5)
            }
            if (!videoEos && video != null) {
                throw IllegalStateException("H.264 encoder did not reach end-of-stream")
            }
            if (audioEnabled && audioTrack >= 0 && !audioEos) {
                throw IllegalStateException("AAC encoder did not reach end-of-stream")
            }

            if (frameNumber == 0L) {
                throw IllegalStateException("遅延バッファから録画フレームを取得できませんでした")
            }
            if (audioEnabled && audioTrack < 0) {
                audioEnabled = false
                onStatus("音声データを取得できなかったため映像のみ保存します")
            }
            if (!muxerStarted) maybeStartMuxer()
            if (!muxerStarted) throw IllegalStateException("MP4 muxer did not start")
            muxer?.stop()
            muxerStarted = false
            muxer?.release()
            muxer = null
            outputDescriptor?.close()
            outputDescriptor = null
            updatePublishedOutput()
            onStatus("録画を保存しました: Movies/NightDelayCam")
        } catch (error: Exception) {
            failed = true
            onStatus("録画の確定に失敗: " + error.javaClass.simpleName)
        } finally {
            releaseEverything(deleteOutput = failed)
            worker.quitSafely()
        }
    }

    private fun updatePublishedOutput() {
        val uri = outputUri ?: return
        val values = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
        resolver.update(uri, values, null, null)
    }

    private fun fail(message: String) {
        failed = true
        if (!finishing) {
            finishing = true
            handler.post {
                releaseEverything(deleteOutput = true)
                onStatus(message)
                worker.quitSafely()
            }
        } else {
            onStatus(message)
        }
    }

    private fun releaseAudio() {
        audioActive.set(false)
        try { audioRecord?.stop() } catch (_: Exception) { }
        try { audioRecord?.release() } catch (_: Exception) { }
        audioRecord = null
        try { audioCodec?.stop() } catch (_: Exception) { }
        try { audioCodec?.release() } catch (_: Exception) { }
        audioCodec = null
        audioEnabled = false
    }

    private fun releaseEverything(deleteOutput: Boolean) {
        audioActive.set(false)
        try { audioRecord?.stop() } catch (_: Exception) { }
        try { audioRecord?.release() } catch (_: Exception) { }
        audioRecord = null
        try { audioThread?.join(200) } catch (_: Exception) { }
        audioThread = null
        try { videoCodec?.stop() } catch (_: Exception) { }
        try { videoCodec?.release() } catch (_: Exception) { }
        videoCodec = null
        try { audioCodec?.stop() } catch (_: Exception) { }
        try { audioCodec?.release() } catch (_: Exception) { }
        audioCodec = null
        try { if (muxerStarted) muxer?.stop() } catch (_: Exception) { }
        try { muxer?.release() } catch (_: Exception) { }
        muxer = null
        try { outputDescriptor?.close() } catch (_: Exception) { }
        outputDescriptor = null
        if (deleteOutput) {
            outputUri?.let { try { resolver.delete(it, null, null) } catch (_: Exception) { } }
        }
        outputUri = null
        pendingSamples.clear()
        synchronized(audioChunks) {
            while (audioChunks.isNotEmpty()) {
                audioChunks.removeFirst().pcm.fill(0)
            }
        }
        queuedAudioChunks.set(0)
    }

    private fun outputName(): String = when (mode) {
        RecordingMode.ORIGINAL -> "Original"
        RecordingMode.ENHANCED -> "Enhanced"
        RecordingMode.BOTH -> "Original / Enhanced 比較"
    }

    override fun close() = stop()

    companion object {
        private const val MIME_AVC = "video/avc"
        private const val MIME_AAC = "audio/mp4a-latm"
        private const val VIDEO_WIDTH = 1280
        private const val VIDEO_HEIGHT = 720
        private const val VIDEO_BIT_RATE = 3_500_000
        private const val AUDIO_SAMPLE_RATE = 48_000
        private const val AUDIO_BIT_RATE = 96_000
        private const val INPUT_TIMEOUT_US = 10_000L
        private const val MAX_PENDING_SAMPLES = 2_200
        private const val MAX_QUEUED_AUDIO_CHUNKS = 5
        private const val MAX_QUEUED_VIDEO_FRAMES = 3
    }
}
