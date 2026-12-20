package com.nightdelaycam

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.Image
import android.media.ImageReader
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Range
import android.util.Size
import android.view.Gravity
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import java.io.ByteArrayOutputStream
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class MainActivity : android.app.Activity() {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val frameBuffer = DelayFrameBuffer()

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var decoderThread: HandlerThread? = null
    private var decoderHandler: Handler? = null
    private var frameThread: HandlerThread? = null
    private var frameHandler: Handler? = null
    private val queuedConversionFrames = AtomicInteger(0)

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    private var repeatingRequest: CaptureRequest.Builder? = null
    private var selectedCameraId: String? = null
    private var selectedSize = Size(1280, 720)

    @Volatile private var cameraWanted = false
    @Volatile private var activityResumed = false
    @Volatile private var cameraOpening = false
    @Volatile private var cameraTimestampRealtime = false
    private var torchEnabled = false
    private var flashAvailable = false
    private var manualExposureSupported = false
    private var sensitivityRange: Range<Int>? = null
    private var exposureRange: Range<Long>? = null
    private var manualExposure = false
    private var manualIso = 800
    private var manualExposureNs = 100_000_000L
    private var targetFps = 24
    private var maxFrameDurationNs = 250_000_000L
    private var aeCompensationRange: Range<Int>? = null
    private var aeCompensationStep = 0.0f
    private var aeCompensation = 0
    private var nightSceneSupported = false
    private var highQualityNoiseReduction = false
    private var selectedAwbMode = CaptureRequest.CONTROL_AWB_MODE_AUTO
    private var awbModes = listOf("自動" to CaptureRequest.CONTROL_AWB_MODE_AUTO)
    private var delaySeconds = 5
    @Volatile private var aiStrength = DEFAULT_AI_STRENGTH

    private var playbackPlaying = true
    private var playbackCursorMs: Long? = null
    private var timelineTracking = false
    private var lastTickMs = 0L
    private var lastDisplayedTimestamp = -1L
    private var lastDisplayedBytes: ByteArray? = null
    private var lastBitmap: Bitmap? = null
    private var lastRecordedTimestamp = -1L
    private var recorderStartTimestampMs = 0L
    private var recorder: DelayedMp4Recorder? = null
    private var recordingFinalizing = false
    private var pendingAudioPermission = false

    private var nightProcessor: NightProcessingEngine? = null

    private lateinit var previewImage: ImageView
    private lateinit var statusText: TextView
    private lateinit var processingText: TextView
    private lateinit var delayText: TextView
    private lateinit var timelineText: TextView
    private lateinit var aiText: TextView
    private lateinit var exposureText: TextView
    private lateinit var fpsText: TextView
    private lateinit var fpsSpinner: Spinner
    private lateinit var recordModeSpinner: Spinner
    private lateinit var timelineSeek: SeekBar
    private lateinit var aiSeek: SeekBar
    private lateinit var isoSeek: SeekBar
    private lateinit var exposureSeek: SeekBar
    private lateinit var evText: TextView
    private lateinit var evSeek: SeekBar
    private lateinit var whiteBalanceSpinner: Spinner
    private lateinit var startButton: Button
    private lateinit var torchButton: Button
    private lateinit var manualButton: Button
    private lateinit var playButton: Button
    private lateinit var recordButton: Button
    private lateinit var audioCheck: CheckBox

    private val fpsOptions = listOf(8, 10, 15, 20, 24, 30)
    private val awbCandidates = listOf(
        "自動" to CaptureRequest.CONTROL_AWB_MODE_AUTO,
        "太陽光" to CaptureRequest.CONTROL_AWB_MODE_DAYLIGHT,
        "曇り" to CaptureRequest.CONTROL_AWB_MODE_CLOUDY_DAYLIGHT,
        "蛍光灯" to CaptureRequest.CONTROL_AWB_MODE_FLUORESCENT,
        "白熱灯" to CaptureRequest.CONTROL_AWB_MODE_INCANDESCENT
    )

    private val playbackTicker = object : Runnable {
        override fun run() {
            if (!activityResumed) return
            val now = SystemClock.elapsedRealtime()
            val delta = if (lastTickMs == 0L) 16L else (now - lastTickMs).coerceIn(8L, 50L)
            lastTickMs = now
            if (cameraWanted) {
                val liveTarget = now - delaySeconds * 1_000L
                if (playbackPlaying) {
                    val current = playbackCursorMs ?: liveTarget
                    playbackCursorMs = min(liveTarget, current + delta)
                }
                val oldestAvailable = frameBuffer.oldestTimestampMs()
                var cursor = playbackCursorMs ?: liveTarget
                if (oldestAvailable != null && cursor < oldestAvailable) {
                    cursor = oldestAvailable
                    playbackCursorMs = oldestAvailable
                }
                val frame = frameBuffer.frameAtOrBefore(cursor)
                if (frame != null) {
                    // Prefer the enhanced frame when ready, but use this captured frame
                    // immediately as a fallback so slow AI inference never freezes motion.
                    val bytes = frame.enhancedJpeg ?: frame.originalJpeg
                    if (
                        (frame.timestampMs != lastDisplayedTimestamp || bytes !== lastDisplayedBytes)
                    ) {
                        lastDisplayedTimestamp = frame.timestampMs
                        lastDisplayedBytes = bytes
                        decoderHandler?.post {
                            val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                            if (decoded != null) {
                                mainHandler.post {
                                    if (!isFinishing && !isDestroyed && activityResumed && cameraWanted) {
                                        previewImage.setImageBitmap(decoded)
                                        lastBitmap = decoded
                                    } else {
                                        decoded.recycle()
                                    }
                                }
                            } else {
                                mainHandler.post {
                                    if (lastDisplayedTimestamp == frame.timestampMs &&
                                        lastDisplayedBytes === bytes
                                    ) {
                                        lastDisplayedTimestamp = -1L
                                        lastDisplayedBytes = null
                                    }
                                }
                            }
                        }
                    }

                    val activeRecorder = recorder
                    if (activeRecorder != null && playbackPlaying &&
                        frame.timestampMs > recorderStartTimestampMs &&
                        frame.timestampMs != lastRecordedTimestamp
                    ) {
                        lastRecordedTimestamp = frame.timestampMs
                        activeRecorder.enqueueFrame(
                            frame.originalJpeg,
                            frame.enhancedJpeg,
                            frame.timestampMs
                        )
                    }
                }

                val bufferedMs = frameBuffer.bufferedDurationMs()
                val oldest = frameBuffer.oldestTimestampMs()
                val newest = frameBuffer.newestTimestampMs()
                statusText.text = when {
                    frame == null && bufferedMs < delaySeconds * 1_000L ->
                        "遅延バッファ準備中  " + (bufferedMs / 1_000L) + "/" + delaySeconds + "秒"
                    frame == null ->
                        "遅延対象フレームを保持できていません。FPSまたは遅延秒数を調整してください。"
                    else ->
                        "遅延 " + delaySeconds + "秒  •  " + frameBuffer.frameCount() +
                            " frames  •  " + (frameBuffer.bytesInUse() / (1024 * 1024)) + "MB"
                }
                if (!timelineTracking && oldest != null && newest != null) {
                    val playableEnd = max(oldest, newest - delaySeconds * 1_000L)
                    val current = (playbackCursorMs ?: liveTarget).coerceIn(oldest, playableEnd)
                    val span = max(1L, playableEnd - oldest)
                    timelineSeek.progress =
                        (((current - oldest).toDouble() / span) * timelineSeek.max).toInt()
                    timelineText.text = "再生位置  " + formatClock(current - oldest) +
                        " / " + formatClock(playableEnd - oldest) +
                        if (playbackPlaying) "  •  再生中" else "  •  一時停止"
                }
            }
            if (activityResumed) mainHandler.postDelayed(this, 16L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        ensureWorkerThreads()
        nightProcessor = NightProcessingEngine(this, frameBuffer) { message ->
            runOnUiThread { processingText.text = message }
        }
    }

    override fun onResume() {
        super.onResume()
        activityResumed = true
        mainHandler.removeCallbacks(playbackTicker)
        mainHandler.post(playbackTicker)
        if (cameraWanted && playbackPlaying) playbackCursorMs = null
        if (cameraWanted && hasCameraPermission()) openCamera()
    }

    override fun onPause() {
        activityResumed = false
        mainHandler.removeCallbacks(playbackTicker)
        lastTickMs = 0L
        stopCapture(clearBuffer = false)
        stopRecording()
        super.onPause()
    }

    override fun onDestroy() {
        cameraWanted = false
        mainHandler.removeCallbacks(playbackTicker)
        stopCapture(clearBuffer = true)
        nightProcessor?.close()
        nightProcessor = null
        decoderThread?.quitSafely()
        frameThread?.quitSafely()
        cameraThread?.quitSafely()
        super.onDestroy()
    }

    private fun buildUi() {
        window.statusBarColor = Color.rgb(244, 246, 249)
        window.navigationBarColor = Color.rgb(244, 246, 249)
        window.decorView.systemUiVisibility =
            View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR

        val scroll = ScrollView(this).apply {
            setFillViewport(true)
            setBackgroundColor(Color.rgb(244, 246, 249))
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(8), dp(14), dp(18))
        }
        scroll.addView(root)

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val title = label("NIGHTDELAY CAM", 19f, true)
        header.addView(title, LinearLayout.LayoutParams(0, -2, 1f))
        header.addView(label("LOCAL AI  •  OFFLINE", 10f, false).apply {
            setTextColor(Color.rgb(45, 108, 82))
        })
        root.addView(header)

        val previewFrame = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            layoutParams = LinearLayout.LayoutParams(-1, dp(225)).apply {
                topMargin = dp(10)
                bottomMargin = dp(8)
            }
        }
        previewImage = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            setBackgroundColor(Color.BLACK)
            contentDescription = "5秒以上遅延した暗所補正カメラ映像"
        }
        previewFrame.addView(previewImage, FrameLayout.LayoutParams(-1, -1))
        previewFrame.addView(TextView(this).apply {
            text = "DELAYED VIEW"
            textSize = 10f
            setTextColor(Color.WHITE)
            setPadding(dp(8), dp(5), dp(8), dp(5))
            setBackgroundColor(0x88000000.toInt())
            layoutParams = FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.START)
        })
        root.addView(previewFrame)

        statusText = label("カメラ停止中", 12f, false)
        root.addView(statusText)
        processingText = label("AIモデル: 起動時にロード", 11f, false)
        processingText.setTextColor(Color.rgb(70, 91, 120))
        root.addView(processingText)

        section(root, "遅延・再生")
        delayText = label("遅延時間  5秒", 14f, true)
        root.addView(delayText)
        val delaySeek = SeekBar(this).apply {
            max = 25
            progress = 0
            contentDescription = "遅延秒数 5から30秒"
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                    if (fromUser) {
                        delaySeconds = 5 + progress
                        delayText.text = "遅延時間  " + delaySeconds + "秒"
                        if (playbackPlaying) playbackCursorMs = null
                    }
                }
                override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
                override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
            })
        }
        root.addView(delaySeek)

        timelineText = label("再生位置  --", 12f, false)
        root.addView(timelineText)
        timelineSeek = SeekBar(this).apply {
            max = 1_000
            progress = 1_000
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                    if (!fromUser) return
                    val oldest = frameBuffer.oldestTimestampMs() ?: return
                    val newest = frameBuffer.newestTimestampMs() ?: return
                    val end = max(oldest, newest - delaySeconds * 1_000L)
                    playbackCursorMs = oldest + ((end - oldest) * progress / max(1, max))
                }
                override fun onStartTrackingTouch(seekBar: SeekBar?) {
                    timelineTracking = true
                    playbackPlaying = false
                    updatePlayButton()
                }
                override fun onStopTrackingTouch(seekBar: SeekBar?) {
                    timelineTracking = false
                    playbackPlaying = false
                    updatePlayButton()
                }
            })
        }
        root.addView(timelineSeek)

        val playbackRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        playbackRow.addView(actionButton("−5秒") { skipPlayback(-5_000L) },
            LinearLayout.LayoutParams(0, dp(46), 1f))
        playButton = actionButton("一時停止") {
            if (playbackPlaying) {
                playbackCursorMs = playbackCursorMs ?:
                    (SystemClock.elapsedRealtime() - delaySeconds * 1_000L)
                playbackPlaying = false
            } else {
                playbackPlaying = true
            }
            updatePlayButton()
        }
        playbackRow.addView(playButton, LinearLayout.LayoutParams(0, dp(46), 1f))
        playbackRow.addView(actionButton("+5秒") { skipPlayback(5_000L) },
            LinearLayout.LayoutParams(0, dp(46), 1f))
        playbackRow.addView(actionButton("最新へ") {
            playbackCursorMs = null
            playbackPlaying = true
            updatePlayButton()
        }, LinearLayout.LayoutParams(0, dp(46), 1f))
        root.addView(playbackRow)

        section(root, "暗所補正 AI")
        aiText = label("暗所AI補正  " + DEFAULT_AI_STRENGTH + "%", 14f, true)
        root.addView(aiText)
        aiSeek = SeekBar(this).apply {
            max = 100
            progress = DEFAULT_AI_STRENGTH
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                    if (fromUser) {
                        aiStrength = progress
                        aiText.text = "暗所AI補正  " + progress + "%"
                    }
                }
                override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
                override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
            })
        }
        root.addView(aiSeek)
        root.addView(label("NAFNet AI・複数フレーム合成・輝度/色ノイズ分離低減・自動シャドウ補正を併用。動く部分は残像を避けて合成から除外します。", 10f, false))

        section(root, "撮影設定")
        val cameraRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        fpsSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                fpsOptions.map {
                    when (it) {
                        8 -> "8 FPS・暗所優先"
                        10 -> "10 FPS・暗所優先"
                        24 -> "24 FPS・標準"
                        30 -> "30 FPS・滑らかさ優先"
                        else -> it.toString() + " FPS"
                    }
                }
            )
            setSelection(fpsOptions.indexOf(targetFps).coerceAtLeast(0))
            onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) {
                    targetFps = fpsOptions[position]
                    updateRepeatingRequest()
                }
                override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
            }
        }
        cameraRow.addView(fpsSpinner, LinearLayout.LayoutParams(0, dp(48), 1f))
        torchButton = actionButton("LED OFF") {
            torchEnabled = !torchEnabled
            updateRepeatingRequest()
            updateTorchButton()
        }
        cameraRow.addView(torchButton, LinearLayout.LayoutParams(0, dp(48), 1f))
        root.addView(cameraRow)
        root.addView(label("暗所優先は8〜10FPS（長い露光）。動きの滑らかさ優先は24〜30FPS。", 10f, false))

        manualButton = actionButton("露出: AUTO") {
            if (!manualExposureSupported) {
                Toast.makeText(this, "このカメラは手動ISO/露出に非対応です", Toast.LENGTH_SHORT).show()
            } else {
                manualExposure = !manualExposure
                updateManualControls()
                updateRepeatingRequest()
            }
        }
        root.addView(manualButton, LinearLayout.LayoutParams(-1, dp(46)))
        exposureText = label("ISO 400  •  シャッター 8ms", 12f, false)
        root.addView(exposureText)
        isoSeek = SeekBar(this).apply {
            max = 1_000
            progress = 500
            isEnabled = false
            setOnSeekBarChangeListener(simpleSeekListener { progress ->
                val range = sensitivityRange ?: return@simpleSeekListener
                manualIso = range.lower + ((range.upper - range.lower) * progress / max)
                updateExposureLabel()
                updateRepeatingRequest()
            })
        }
        root.addView(isoSeek)
        exposureSeek = SeekBar(this).apply {
            max = 1_000
            progress = 80
            isEnabled = false
            setOnSeekBarChangeListener(simpleSeekListener { progress ->
                val range = exposureRange ?: return@simpleSeekListener
                val upper = max(
                    range.lower,
                    min(range.upper, min(MAX_MANUAL_EXPOSURE_NS, maxFrameDurationNs))
                )
                manualExposureNs = range.lower + ((upper - range.lower) * progress / max)
                updateExposureLabel()
                updateRepeatingRequest()
            })
        }
        root.addView(exposureSeek)

        evText = label("自動露出 EV補正  +2.0", 12f, false)
        root.addView(evText)
        evSeek = SeekBar(this).apply {
            max = 0
            isEnabled = false
            setOnSeekBarChangeListener(simpleSeekListener { progress ->
                val range = aeCompensationRange ?: return@simpleSeekListener
                if (!manualExposure) {
                    aeCompensation = (range.lower + progress).coerceIn(range.lower, range.upper)
                    updateEvLabel()
                    updateRepeatingRequest()
                }
            })
        }
        root.addView(evSeek)

        root.addView(label("ホワイトバランス", 12f, false))
        whiteBalanceSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                awbModes.map { it.first }
            )
            onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) {
                    selectedAwbMode = awbModes.getOrNull(position)?.second
                        ?: CaptureRequest.CONTROL_AWB_MODE_AUTO
                    updateRepeatingRequest()
                }
                override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
            }
        }
        root.addView(whiteBalanceSpinner)

        section(root, "MP4録画")
        recordModeSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                listOf("Enhanced", "Original", "Both（左右比較）")
            )
        }
        root.addView(recordModeSpinner)
        audioCheck = CheckBox(this).apply {
            text = "マイク音声をAACで録音"
            isChecked = false
        }
        root.addView(audioCheck)
        recordButton = actionButton("録画開始") { toggleRecording() }
        root.addView(recordButton, LinearLayout.LayoutParams(-1, dp(50)))
        root.addView(label("録画は遅延再生中の映像をH.264に変換します。Bothは1本の左右比較MP4にします。録画開始直後は遅延秒数分、映像が追いつくまで待ちます。", 10f, false))

        startButton = actionButton("カメラ開始") {
            if (cameraWanted) {
                cameraWanted = false
                stopRecording()
                stopCapture(clearBuffer = true)
                playbackCursorMs = null
                startButton.text = "カメラ開始"
                statusText.text = "カメラ停止中"
            } else {
                cameraWanted = true
                startButton.text = "カメラ停止"
                if (hasCameraPermission()) {
                    if (activityResumed) openCamera()
                } else {
                    requestPermissions(arrayOf(Manifest.permission.CAMERA), REQUEST_CAMERA_PERMISSION)
                }
            }
        }
        root.addView(startButton, LinearLayout.LayoutParams(-1, dp(52)).apply {
            topMargin = dp(12)
        })
        root.addView(label("試作版  •  完全ローカル処理  •  AIモデルはアプリ内に同梱", 10f, false).apply {
            gravity = Gravity.CENTER
        })

        setContentView(scroll)
        delayText.text = "遅延時間  " + delaySeconds + "秒"
        updatePlayButton()
        updateExposureLabel()
    }

    private fun simpleSeekListener(onChange: (Int) -> Unit) =
        object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (fromUser) onChange(progress)
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
            override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
        }

    private fun label(textValue: String, size: Float, bold: Boolean): TextView =
        TextView(this).apply {
            text = textValue
            textSize = size
            setTextColor(Color.rgb(30, 38, 50))
            if (bold) typeface = android.graphics.Typeface.DEFAULT_BOLD
            setPadding(0, dp(4), 0, dp(4))
        }

    private fun section(parent: LinearLayout, textValue: String) {
        parent.addView(TextView(this).apply {
            text = textValue
            textSize = 14f
            typeface = android.graphics.Typeface.DEFAULT_BOLD
            setTextColor(Color.rgb(38, 66, 104))
            setPadding(0, dp(12), 0, dp(5))
        })
        val divider = View(this).apply {
            setBackgroundColor(Color.rgb(218, 224, 232))
            layoutParams = LinearLayout.LayoutParams(-1, dp(1))
        }
        parent.addView(divider)
    }

    private fun actionButton(textValue: String, action: () -> Unit): Button =
        Button(this).apply {
            text = textValue
            isAllCaps = false
            setOnClickListener { action() }
        }

    private fun ensureWorkerThreads() {
        if (cameraThread == null) {
            cameraThread = HandlerThread("NightDelayCamera").also { it.start() }
            cameraHandler = Handler(cameraThread!!.looper)
        }
        if (decoderThread == null) {
            decoderThread = HandlerThread("NightDelayDecoder").also { it.start() }
            decoderHandler = Handler(decoderThread!!.looper)
        }
        if (frameThread == null) {
            frameThread = HandlerThread("NightDelayFrameConvert").also { it.start() }
            frameHandler = Handler(frameThread!!.looper)
        }
    }

    private fun hasCameraPermission(): Boolean =
        checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun hasAudioPermission(): Boolean =
        checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    @Deprecated("Callback retained for compatibility with the target API")
    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CAMERA_PERMISSION) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                if (activityResumed) openCamera()
            } else {
                cameraWanted = false
                startButton.text = "カメラ開始"
                statusText.text = "カメラ権限が必要です"
            }
        } else if (requestCode == REQUEST_AUDIO_PERMISSION) {
            val granted = grantResults.isNotEmpty() &&
                grantResults[0] == PackageManager.PERMISSION_GRANTED
            if (pendingAudioPermission && granted) {
                pendingAudioPermission = false
                beginRecording()
            } else {
                pendingAudioPermission = false
                audioCheck.isChecked = false
                Toast.makeText(this, "マイク権限がないため映像のみ録画します", Toast.LENGTH_LONG).show()
                beginRecording()
            }
        }
    }

    private fun openCamera() {
        if (!cameraWanted || !activityResumed || cameraDevice != null ||
            cameraOpening || !hasCameraPermission()
        ) return
        ensureWorkerThreads()
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        try {
            val cameraId = manager.cameraIdList.firstOrNull { id ->
                manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_FACING) ==
                    CameraCharacteristics.LENS_FACING_BACK
            } ?: manager.cameraIdList.firstOrNull()

            if (cameraId == null) {
                cameraWanted = false
                startButton.text = "カメラ開始"
                statusText.text = "利用可能なカメラがありません"
                return
            }

            selectedCameraId = cameraId
            val characteristics = manager.getCameraCharacteristics(cameraId)
            cameraTimestampRealtime =
                characteristics.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
                    CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
            flashAvailable = characteristics.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
            torchEnabled = false
            updateTorchButton()

            val capabilities = characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
                ?.toList().orEmpty()
            sensitivityRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
            exposureRange = characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
            manualExposureSupported =
                capabilities.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) &&
                    sensitivityRange != null && exposureRange != null
            maxFrameDurationNs = characteristics.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION)
                ?: MAX_MANUAL_EXPOSURE_NS
            manualExposureNs = min(manualExposureNs, maxFrameDurationNs)
            manualExposure = false

            aeCompensationRange = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE)
            aeCompensationStep = characteristics.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_STEP)
                ?.toFloat() ?: 0.0f
            aeCompensation = aeCompensationRange?.let { range ->
                val twoEvSteps = if (aeCompensationStep > 0f) (2.5f / aeCompensationStep).toInt() else range.upper
                twoEvSteps.coerceIn(range.lower, range.upper)
            } ?: 0
            evSeek.max = aeCompensationRange?.let { max(0, it.upper - it.lower) } ?: 0
            evSeek.progress = aeCompensationRange?.let { aeCompensation - it.lower } ?: 0
            evSeek.isEnabled = aeCompensationRange != null
            updateEvLabel()

            nightSceneSupported = characteristics.get(CameraCharacteristics.CONTROL_AVAILABLE_SCENE_MODES)
                ?.contains(CaptureRequest.CONTROL_SCENE_MODE_NIGHT) == true
            highQualityNoiseReduction =
                characteristics.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES)
                    ?.contains(CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY) == true

            val supportedAwb = characteristics.get(CameraCharacteristics.CONTROL_AWB_AVAILABLE_MODES)
                ?.toSet().orEmpty()
            awbModes = awbCandidates.filter { supportedAwb.contains(it.second) }
                .ifEmpty { listOf("自動" to CaptureRequest.CONTROL_AWB_MODE_AUTO) }
            selectedAwbMode = CaptureRequest.CONTROL_AWB_MODE_AUTO
            whiteBalanceSpinner.adapter = ArrayAdapter(
                this,
                android.R.layout.simple_spinner_dropdown_item,
                awbModes.map { it.first }
            )
            whiteBalanceSpinner.setSelection(0)

            manualButton.isEnabled = manualExposureSupported
            updateManualControls()

            val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val sizes = map?.getOutputSizes(ImageFormat.YUV_420_888)
            if (sizes.isNullOrEmpty()) {
                cameraWanted = false
                startButton.text = "カメラ開始"
                statusText.text = "YUVカメラ出力に対応していません"
                return
            }
            selectedSize = chooseOutputSize(sizes.toList())
            imageReader = ImageReader.newInstance(
                selectedSize.width,
                selectedSize.height,
                ImageFormat.YUV_420_888,
                4
            ).also { reader ->
                reader.setOnImageAvailableListener({ source ->
                    val image = try {
                        source.acquireLatestImage()
                    } catch (_: IllegalStateException) {
                        null
                    } ?: return@setOnImageAvailableListener

                    val width = image.width
                    val height = image.height
                    val captureTimestampMs = if (cameraTimestampRealtime && image.timestamp > 0L) {
                        image.timestamp / 1_000_000L
                    } else {
                        SystemClock.elapsedRealtime()
                    }
                    val nv21 = try {
                        imageToNv21(image)
                    } catch (_: OutOfMemoryError) {
                        runOnUiThread { statusText.text = "メモリ不足。解像度/FPSを下げてください。" }
                        null
                    } catch (_: Exception) {
                        null
                    } finally {
                        image.close()
                    } ?: return@setOnImageAvailableListener

                    // Copy YUV planes quickly, then move the expensive JPEG compression off
                    // the Camera2 callback thread. Bound pending copies to prevent OOM.
                    if (!cameraWanted) {
                        nv21.fill(0)
                        return@setOnImageAvailableListener
                    }
                    if (queuedConversionFrames.incrementAndGet() > MAX_PENDING_CONVERSIONS) {
                        queuedConversionFrames.decrementAndGet()
                        nv21.fill(0)
                        return@setOnImageAvailableListener
                    }
                    val frameBytes = nv21
                    val posted = frameHandler?.post {
                        try {
                            if (cameraWanted) {
                                val originalJpeg = nv21ToJpeg(
                                    frameBytes, width, height, ORIGINAL_JPEG_QUALITY
                                )
                                val liftedNv21 = frameBytes.copyOf()
                                try {
                                    NightImageFilters.spatialDenoiseNv21(liftedNv21, width, height)\n                                    NightImageFilters.brightenNv21(liftedNv21, width, height)
                                    val brightJpeg = nv21ToJpeg(
                                        liftedNv21, width, height, ENHANCED_JPEG_QUALITY
                                    )
                                    if (originalJpeg != null && brightJpeg != null) {
                                        val accepted = frameBuffer.add(
                                            DelayFrameBuffer.Frame(
                                                captureTimestampMs,
                                                originalJpeg,
                                                brightJpeg
                                            ),
                                            nowMs = SystemClock.elapsedRealtime()
                                        )
                                        if (accepted) {
                                            nightProcessor?.onCapturedFrame(captureTimestampMs, aiStrength)
                                        }
                                    }
                                } finally {
                                    liftedNv21.fill(0)
                                }
                            }
                        } catch (_: OutOfMemoryError) {
                            runOnUiThread {
                                statusText.text = "メモリ不足。解像度/FPSを下げてください。"
                            }
                        } catch (_: Exception) {
                            // A dropped frame does not terminate the conversion loop.
                        } finally {
                            frameBytes.fill(0)
                            queuedConversionFrames.decrementAndGet()
                        }
                    } ?: false
                    if (!posted) {
                        frameBytes.fill(0)
                        queuedConversionFrames.decrementAndGet()
                    }
                }, cameraHandler)
            }

            cameraOpening = true
            manager.openCamera(cameraId, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    cameraOpening = false
                    if (!cameraWanted || !activityResumed) {
                        camera.close()
                        return
                    }
                    cameraDevice = camera
                    createCaptureSession()
                }

                override fun onDisconnected(camera: CameraDevice) {
                    cameraOpening = false
                    camera.close()
                    if (cameraDevice == camera) cameraDevice = null
                    runOnUiThread {
                        cameraWanted = false
                        stopCapture(clearBuffer = false)
                        startButton.text = "カメラ開始"
                        statusText.text = "カメラ接続が切断されました"
                    }
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    cameraOpening = false
                    camera.close()
                    if (cameraDevice == camera) cameraDevice = null
                    runOnUiThread {
                        cameraWanted = false
                        stopCapture(clearBuffer = false)
                        startButton.text = "カメラ開始"
                        statusText.text = "カメラエラー: " + error
                    }
                }
            }, cameraHandler)
            statusText.text = "カメラ起動中  •  " +
                selectedSize.width + "×" + selectedSize.height
        } catch (error: SecurityException) {
            cameraWanted = false
            stopCapture(clearBuffer = false)
            startButton.text = "カメラ開始"
            statusText.text = "カメラ権限を確認してください"
        } catch (error: CameraAccessException) {
            cameraWanted = false
            stopCapture(clearBuffer = false)
            startButton.text = "カメラ開始"
            statusText.text = "カメラを開けません: " + error.reason
        } catch (error: Exception) {
            cameraWanted = false
            stopCapture(clearBuffer = false)
            startButton.text = "カメラ開始"
            statusText.text = "起動失敗: " + error.javaClass.simpleName
        }
    }

    private fun createCaptureSession() {
        val camera = cameraDevice ?: return
        val surface = imageReader?.surface ?: return
        try {
            camera.createCaptureSession(
                listOf(surface),
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        if (!cameraWanted) {
                            session.close()
                            return
                        }
                        captureSession = session
                        try {
                            val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                                addTarget(surface)
                                set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
                            }
                            repeatingRequest = request
                            updateRequestParameters(request)
                            session.setRepeatingRequest(request.build(), null, cameraHandler)
                            runOnUiThread {
                                statusText.text = "撮影中  •  " + selectedSize.width + "×" +
                                    selectedSize.height + "  •  " + targetFps + " FPS目標"
                            }
                        } catch (error: Exception) {
                            runOnUiThread {
                                cameraWanted = false
                                stopCapture(clearBuffer = false)
                                startButton.text = "カメラ開始"
                                statusText.text = "撮影設定失敗: " + error.javaClass.simpleName
                            }
                        }
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        session.close()
                        runOnUiThread {
                            cameraWanted = false
                            stopCapture(clearBuffer = false)
                            startButton.text = "カメラ開始"
                            statusText.text = "カメラ出力セッションを作成できません"
                        }
                    }
                },
                cameraHandler
            )
        } catch (error: Exception) {
            cameraWanted = false
            stopCapture(clearBuffer = false)
            startButton.text = "カメラ開始"
            statusText.text = "セッション作成失敗: " + error.javaClass.simpleName
        }
    }

    private fun chooseOutputSize(sizes: List<Size>): Size {
        val usable = sizes.filter { it.width % 2 == 0 && it.height % 2 == 0 }
        val pool = if (usable.isNotEmpty()) usable else sizes
        val closeTo16By9 = pool.filter {
            abs(it.width.toDouble() / it.height - 16.0 / 9.0) <= 0.08
        }
        val aspectPool = if (closeTo16By9.isNotEmpty()) closeTo16By9 else pool
        val targetPixels = 1280L * 720L
        val atOrBelow720p = aspectPool.filter { it.width.toLong() * it.height <= targetPixels }
        return if (atOrBelow720p.isNotEmpty()) {
            atOrBelow720p.maxByOrNull { it.width.toLong() * it.height }
        } else {
            aspectPool.minByOrNull { it.width.toLong() * it.height }
        } ?: Size(1280, 720)
    }

    private fun updateRepeatingRequest() {
        val session = captureSession ?: return
        val request = repeatingRequest ?: return
        try {
            updateRequestParameters(request)
            session.setRepeatingRequest(request.build(), null, cameraHandler)
        } catch (error: Exception) {
            statusText.text = "撮影設定更新エラー: " + error.javaClass.simpleName
        }
    }

    private fun updateRequestParameters(request: CaptureRequest.Builder) {
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val id = selectedCameraId ?: return
        val chars = manager.getCameraCharacteristics(id)
        if (manualExposure && manualExposureSupported) {
            request.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
            val iso = sensitivityRange?.let { manualIso.coerceIn(it.lower, it.upper) } ?: manualIso
            val exposureLimit = min(MAX_MANUAL_EXPOSURE_NS, maxFrameDurationNs)
            val exposure = exposureRange?.let {
                it.let { range -> manualExposureNs.coerceIn(range.lower, min(range.upper, exposureLimit)) }
            } ?: manualExposureNs.coerceAtMost(exposureLimit)
            val frameDuration = max(exposure, 1_000_000_000L / targetFps.coerceAtLeast(1))
                .coerceAtMost(maxFrameDurationNs)
            request.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
            request.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
            request.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposure)
            request.set(CaptureRequest.SENSOR_FRAME_DURATION, frameDuration)
        } else {
            request.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
            request.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, aeCompensation)
            val ranges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                ?.toList().orEmpty()
            chooseFpsRange(ranges)?.let {
                request.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it)
            }
            if (nightSceneSupported && targetFps <= 10) {
                request.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_USE_SCENE_MODE)
                request.set(CaptureRequest.CONTROL_SCENE_MODE, CaptureRequest.CONTROL_SCENE_MODE_NIGHT)
            } else {
                request.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
            }
        }
        if (awbModes.any { it.second == selectedAwbMode }) {
            request.set(CaptureRequest.CONTROL_AWB_MODE, selectedAwbMode)
        }
        request.set(
            CaptureRequest.NOISE_REDUCTION_MODE,
            if (highQualityNoiseReduction && targetFps <= 15)
                CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY
            else CaptureRequest.NOISE_REDUCTION_MODE_FAST
        )
        request.set(
            CaptureRequest.FLASH_MODE,
            if (torchEnabled && flashAvailable) CaptureRequest.FLASH_MODE_TORCH
            else CaptureRequest.FLASH_MODE_OFF
        )
    }

    private fun chooseFpsRange(ranges: List<Range<Int>>): Range<Int>? {
        if (ranges.isEmpty()) return null
        val containing = ranges.filter { it.lower <= targetFps && it.upper >= targetFps }
        return if (containing.isNotEmpty()) {
            containing.minByOrNull { (it.upper - it.lower) + abs(it.upper - targetFps) }
        } else {
            ranges.minByOrNull { abs(it.lower - targetFps) + abs(it.upper - targetFps) }
        }
    }

    private fun updateManualControls() {
        manualButton.text = if (manualExposure) "露出: MANUAL" else "露出: AUTO"
        isoSeek.isEnabled = manualExposure && manualExposureSupported
        exposureSeek.isEnabled = manualExposure && manualExposureSupported
        updateEvLabel()
        if (manualExposureSupported) {
            val iso = sensitivityRange!!
            val exp = exposureRange!!
            manualIso = manualIso.coerceIn(iso.lower, iso.upper)
            manualExposureNs = manualExposureNs.coerceIn(exp.lower, exp.upper)
            isoSeek.progress = (((manualIso - iso.lower).toDouble() /
                max(1, iso.upper - iso.lower)) * isoSeek.max).toInt()
            val maxExp = max(exp.lower, min(exp.upper, min(MAX_MANUAL_EXPOSURE_NS, maxFrameDurationNs)))
            manualExposureNs = manualExposureNs.coerceIn(exp.lower, maxExp)
            exposureSeek.progress = if (maxExp == exp.lower) 0 else
                (((manualExposureNs - exp.lower).toDouble() /
                    (maxExp - exp.lower)) * exposureSeek.max).toInt()
        }
        updateExposureLabel()
    }

    private fun updateExposureLabel() {
        exposureText.text = "ISO " + manualIso + "  •  シャッター " +
            String.format(java.util.Locale.US, "%.1f", manualExposureNs / 1_000_000.0) + "ms" +
            if (manualExposure) "  •  MANUAL" else "  •  AUTO"
    }

    private fun updateEvLabel() {
        if (!::evText.isInitialized || !::evSeek.isInitialized) return
        val value = aeCompensation * aeCompensationStep
        evText.text = "自動露出 EV補正  " +
            String.format(java.util.Locale.US, "%+.1f", value)
        evSeek.isEnabled = aeCompensationRange != null && !manualExposure
    }

    private fun updateTorchButton() {
        if (!::torchButton.isInitialized) return
        torchButton.isEnabled = flashAvailable
        torchButton.text = when {
            !flashAvailable -> "LED非対応"
            torchEnabled -> "LED ON"
            else -> "LED OFF"
        }
    }

    private fun imageToNv21(image: Image): ByteArray? {
        val width = image.width
        val height = image.height
        if (width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0) return null
        val planes = image.planes
        if (planes.size < 3) return null
        val ySize = width * height
        val nv21 = ByteArray(ySize + ySize / 2)
        val yPlane = planes[0]
        val uPlane = planes[1]
        val vPlane = planes[2]
        val yBuffer = yPlane.buffer.duplicate()
        val uBuffer = uPlane.buffer.duplicate()
        val vBuffer = vPlane.buffer.duplicate()
        val yBase = yBuffer.position()
        val uBase = uBuffer.position()
        val vBase = vBuffer.position()
        var out = 0
        for (row in 0 until height) {
            val rowStart = yBase + row * yPlane.rowStride
            for (column in 0 until width) {
                val index = rowStart + column * yPlane.pixelStride
                if (index >= yBuffer.limit()) return null
                nv21[out++] = yBuffer.get(index)
            }
        }
        for (row in 0 until height / 2) {
            val uRow = uBase + row * uPlane.rowStride
            val vRow = vBase + row * vPlane.rowStride
            for (column in 0 until width / 2) {
                val ui = uRow + column * uPlane.pixelStride
                val vi = vRow + column * vPlane.pixelStride
                if (ui >= uBuffer.limit() || vi >= vBuffer.limit()) return null
                nv21[out++] = vBuffer.get(vi)
                nv21[out++] = uBuffer.get(ui)
            }
        }
        return nv21
    }

    private fun nv21ToJpeg(
        nv21: ByteArray,
        width: Int,
        height: Int,
        quality: Int = JPEG_QUALITY
    ): ByteArray? {
        if (nv21.size < width * height * 3 / 2) return null
        val yuvImage = YuvImage(nv21, ImageFormat.NV21, width, height, null)
        return ByteArrayOutputStream().use { stream ->
            if (yuvImage.compressToJpeg(Rect(0, 0, width, height), quality, stream)) {
                stream.toByteArray()
            } else null
        }
    }

    private fun skipPlayback(deltaMs: Long) {
        val oldest = frameBuffer.oldestTimestampMs() ?: return
        val newest = frameBuffer.newestTimestampMs() ?: return
        val end = max(oldest, newest - delaySeconds * 1_000L)
        val current = playbackCursorMs ?: (SystemClock.elapsedRealtime() - delaySeconds * 1_000L)
        playbackCursorMs = (current + deltaMs).coerceIn(oldest, end)
        playbackPlaying = false
        updatePlayButton()
    }

    private fun updatePlayButton() {
        if (::playButton.isInitialized) {
            playButton.text = if (playbackPlaying) "一時停止" else "再生"
        }
    }

    private fun toggleRecording() {
        if (recordingFinalizing) {
            Toast.makeText(this, "前の録画を保存中です", Toast.LENGTH_SHORT).show()
            return
        }
        if (recorder != null) {
            stopRecording()
            return
        }
        if (!cameraWanted) {
            Toast.makeText(this, "先にカメラを開始してください", Toast.LENGTH_SHORT).show()
            return
        }
        if (!playbackPlaying) {
            Toast.makeText(this, "録画開始前に再生を再開してください", Toast.LENGTH_SHORT).show()
            return
        }
        if (audioCheck.isChecked && !hasAudioPermission()) {
            pendingAudioPermission = true
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_AUDIO_PERMISSION)
            return
        }
        beginRecording()
    }

    private fun beginRecording() {
        if (recordingFinalizing || recorder != null) return
        val mode = when (recordModeSpinner.selectedItemPosition) {
            1 -> RecordingMode.ORIGINAL
            2 -> RecordingMode.BOTH
            else -> RecordingMode.ENHANCED
        }
        recorderStartTimestampMs = SystemClock.elapsedRealtime()
        lastRecordedTimestamp = -1L
        recordModeSpinner.isEnabled = false
        audioCheck.isEnabled = false
        recorder = DelayedMp4Recorder(
            this,
            mode,
            targetFps,
            audioCheck.isChecked && hasAudioPermission()
        ) { message ->
            runOnUiThread {
                processingText.text = message
                if (message.startsWith("録画を保存") || message.contains("失敗")) {
                    recorder = null
                    recordingFinalizing = false
                    recordButton.text = "録画開始"
                    recordButton.isEnabled = true
                    recordModeSpinner.isEnabled = true
                    audioCheck.isEnabled = true
                }
            }
        }
        recordButton.text = "録画停止"
        Toast.makeText(this, "遅延映像が追いついたら録画が始まります", Toast.LENGTH_LONG).show()
    }

    private fun stopRecording() {
        val active = recorder ?: return
        recorder = null
        recordingFinalizing = true
        if (::recordButton.isInitialized) {
            recordButton.text = "保存中..."
            recordButton.isEnabled = false
        }
        active.stop()
    }

    private fun recordButtonSafeText(value: String) {
        if (::recordButton.isInitialized) recordButton.text = value
    }

    private fun stopCapture(clearBuffer: Boolean) {
        cameraOpening = false
        try {
            imageReader?.setOnImageAvailableListener(null, null)
            captureSession?.stopRepeating()
        } catch (_: Exception) {
        }
        try {
            captureSession?.close()
        } catch (_: Exception) {
        }
        captureSession = null
        repeatingRequest = null
        try {
            cameraDevice?.close()
        } catch (_: Exception) {
        }
        cameraDevice = null
        try {
            imageReader?.close()
        } catch (_: Exception) {
        }
        imageReader = null
        torchEnabled = false
        updateTorchButton()
        if (clearBuffer) {
            frameBuffer.clear()
            playbackCursorMs = null
            lastDisplayedTimestamp = -1L
            lastDisplayedBytes = null
            previewImage.setImageDrawable(null)
            lastBitmap?.recycle()
            lastBitmap = null
        }
    }

    private fun formatClock(milliseconds: Long): String {
        val seconds = milliseconds.coerceAtLeast(0L) / 1_000L
        return String.format(java.util.Locale.US, "%02d:%02d", seconds / 60, seconds % 60)
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    companion object {
        private const val REQUEST_CAMERA_PERMISSION = 410
        private const val REQUEST_AUDIO_PERMISSION = 411
        private const val JPEG_QUALITY = 76
        private const val ORIGINAL_JPEG_QUALITY = 64
        private const val ENHANCED_JPEG_QUALITY = 76
        private const val DEFAULT_AI_STRENGTH = 100
        private const val MAX_MANUAL_EXPOSURE_NS = 250_000_000L
        private const val MAX_PENDING_CONVERSIONS = 3
    }
}
