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
import android.util.Size
import android.view.Gravity
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import java.io.ByteArrayOutputStream
import kotlin.math.abs

class MainActivity : android.app.Activity() {
    private val mainHandler = Handler(Looper.getMainLooper())
    private val frameBuffer = DelayFrameBuffer()

    private var cameraThread: HandlerThread? = null
    private var cameraHandler: Handler? = null
    private var decoderThread: HandlerThread? = null
    private var decoderHandler: Handler? = null

    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    private var repeatingRequest: CaptureRequest.Builder? = null
    private var selectedCameraId: String? = null

    private var cameraWanted = false
    private var activityResumed = false
    private var cameraOpening = false
    private var torchEnabled = false
    private var flashAvailable = false
    private var cameraTimestampIsRealtime = false
    private var delaySeconds = 5
    private var targetFps = 15
    private var lastSubmittedTimestamp = -1L
    private var lastDisplayedTimestamp = -1L
    private var lastBitmap: Bitmap? = null

    private lateinit var previewImage: ImageView
    private lateinit var statusText: TextView
    private lateinit var delayText: TextView
    private lateinit var torchButton: Button
    private lateinit var startButton: Button

    private val fpsOptions = listOf(15, 20, 24, 30)

    private val playbackTicker = object : Runnable {
        override fun run() {
            if (cameraWanted) {
                val targetTimestamp = SystemClock.elapsedRealtime() - delaySeconds * 1_000L
                val frame = frameBuffer.frameAtOrBefore(targetTimestamp)
                if (frame != null && frame.timestampMs != lastSubmittedTimestamp) {
                    lastSubmittedTimestamp = frame.timestampMs
                    val frameBytes = frame.jpeg
                    decoderHandler?.post {
                        val decoded = BitmapFactory.decodeByteArray(frameBytes, 0, frameBytes.size)
                        if (decoded != null) {
                            mainHandler.post {
                                if (!isFinishing && cameraWanted &&
                                    frame.timestampMs > lastDisplayedTimestamp
                                ) {
                                    previewImage.setImageBitmap(decoded)
                                    lastDisplayedTimestamp = frame.timestampMs
                                    lastBitmap?.recycle()
                                    lastBitmap = decoded
                                } else {
                                    decoded.recycle()
                                }
                            }
                        }
                    }
                }

                val bufferedMs = frameBuffer.bufferedDurationMs()
                statusText.text = when {
                    frame == null && bufferedMs < delaySeconds * 1_000L ->
                        "遅延バッファ準備中  " + (bufferedMs / 1_000L) + "/" + delaySeconds + "秒"
                    frame == null ->
                        "指定時刻のフレームを保持できていません。FPSを下げるか遅延を短くしてください。"
                    else ->
                        "遅延再生中  " + delaySeconds + "秒  •  " + targetFps +
                            " FPS目標  •  " + frameBuffer.frameCount() + " frames"
                }
            }
            mainHandler.postDelayed(this, 40L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        ensureWorkerThreads()
        mainHandler.post(playbackTicker)
    }

    override fun onResume() {
        super.onResume()
        activityResumed = true
        if (cameraWanted && hasCameraPermission()) openCamera()
    }

    override fun onPause() {
        activityResumed = false
        stopCapture(clearBuffer = true)
        super.onPause()
    }

    override fun onDestroy() {
        cameraWanted = false
        mainHandler.removeCallbacks(playbackTicker)
        stopCapture(clearBuffer = true)
        decoderThread?.quitSafely()
        cameraThread?.quitSafely()
        lastBitmap?.recycle()
        super.onDestroy()
    }

    private fun buildUi() {
        window.statusBarColor = Color.rgb(244, 245, 247)
        window.navigationBarColor = Color.rgb(244, 245, 247)
        window.decorView.systemUiVisibility =
            View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.rgb(244, 245, 247))
            setPadding(dp(14), dp(8), dp(14), dp(10))
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val title = TextView(this).apply {
            text = "NIGHTDELAY CAM"
            textSize = 19f
            setTextColor(Color.rgb(24, 31, 42))
            typeface = android.graphics.Typeface.DEFAULT_BOLD
        }
        val localLabel = TextView(this).apply {
            text = "LOCAL ONLY"
            textSize = 10f
            setTextColor(Color.rgb(54, 103, 85))
        }
        header.addView(title, LinearLayout.LayoutParams(0, -2, 1f))
        header.addView(localLabel)
        root.addView(header)

        val previewFrame = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
            layoutParams = LinearLayout.LayoutParams(-1, 0, 1f).apply {
                topMargin = dp(9)
                bottomMargin = dp(9)
            }
        }
        previewImage = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            setBackgroundColor(Color.BLACK)
            contentDescription = "遅延カメラ映像"
        }
        previewFrame.addView(previewImage, FrameLayout.LayoutParams(-1, -1))
        val previewHint = TextView(this).apply {
            text = "遅延映像のみ表示"
            textSize = 12f
            setTextColor(Color.WHITE)
            setPadding(dp(8), dp(5), dp(8), dp(5))
            setBackgroundColor(0x66000000)
            layoutParams = FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.START)
        }
        previewFrame.addView(previewHint)
        root.addView(previewFrame)

        statusText = TextView(this).apply {
            text = "カメラ停止中"
            textSize = 12f
            setTextColor(Color.rgb(50, 58, 68))
            setPadding(0, dp(3), 0, dp(5))
        }
        root.addView(statusText)

        delayText = TextView(this).apply {
            textSize = 14f
            setTextColor(Color.rgb(24, 31, 42))
            typeface = android.graphics.Typeface.DEFAULT_BOLD
        }
        root.addView(delayText)

        val delaySeek = SeekBar(this).apply {
            max = 25
            progress = 0
            contentDescription = "遅延秒数 5から30秒"
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                    delaySeconds = 5 + progress
                    delayText.text = "遅延時間  " + delaySeconds + "秒"
                    lastSubmittedTimestamp = -1L
                    lastDisplayedTimestamp = -1L
                }
                override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
                override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
            })
        }
        root.addView(delaySeek)

        val settingRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val fpsSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                fpsOptions.map { it.toString() + " FPS" }
            )
            setSelection(0)
            onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
                override fun onItemSelected(
                    parent: android.widget.AdapterView<*>?,
                    view: View?,
                    position: Int,
                    id: Long
                ) {
                    targetFps = fpsOptions[position]
                    updateRepeatingRequest()
                }
                override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
            }
        }
        settingRow.addView(fpsSpinner, LinearLayout.LayoutParams(0, dp(48), 1f))

        torchButton = Button(this).apply {
            text = "LED OFF"
            isAllCaps = false
            setOnClickListener {
                torchEnabled = !torchEnabled
                updateRepeatingRequest()
                text = if (torchEnabled) "LED ON" else "LED OFF"
            }
        }
        settingRow.addView(torchButton, LinearLayout.LayoutParams(-2, dp(48)))
        root.addView(settingRow)

        startButton = Button(this).apply {
            text = "カメラ開始"
            isAllCaps = false
            setOnClickListener {
                if (cameraWanted) {
                    cameraWanted = false
                    stopCapture(clearBuffer = true)
                    text = "カメラ開始"
                    statusText.text = "カメラ停止中"
                } else {
                    cameraWanted = true
                    text = "カメラ停止"
                    if (hasCameraPermission()) {
                        if (activityResumed) openCamera()
                    } else {
                        requestCameraPermission()
                    }
                }
            }
        }
        root.addView(startButton, LinearLayout.LayoutParams(-1, dp(50)).apply {
            topMargin = dp(6)
        })

        val note = TextView(this).apply {
            text = "試作 v0.1  •  端末内処理  •  AI補正/MP4録画は次段階"
            textSize = 10f
            setTextColor(Color.rgb(100, 107, 117))
            gravity = Gravity.CENTER
            setPadding(0, dp(7), 0, 0)
        }
        root.addView(note)
        setContentView(root)
        delayText.text = "遅延時間  " + delaySeconds + "秒"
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
    }

    private fun hasCameraPermission(): Boolean =
        checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun requestCameraPermission() {
        requestPermissions(arrayOf(Manifest.permission.CAMERA), REQUEST_CAMERA_PERMISSION)
    }

    @Deprecated("Deprecated by Android; callback remains compatible with API 30+")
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
                statusText.text = "利用可能なカメラがありません"
                cameraWanted = false
                startButton.text = "カメラ開始"
                return
            }

            selectedCameraId = cameraId
            val characteristics = manager.getCameraCharacteristics(cameraId)
            cameraTimestampIsRealtime =
                characteristics.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
                    CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
            flashAvailable = characteristics.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
            torchButton.isEnabled = flashAvailable
            if (!flashAvailable) {
                torchEnabled = false
                torchButton.text = "LED非対応"
            }

            val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val outputSizes = map?.getOutputSizes(ImageFormat.YUV_420_888)
            if (outputSizes.isNullOrEmpty()) {
                statusText.text = "YUVカメラ出力に対応していません"
                cameraWanted = false
                startButton.text = "カメラ開始"
                return
            }

            val chosenSize = chooseOutputSize(outputSizes.toList())
            imageReader = ImageReader.newInstance(
                chosenSize.width,
                chosenSize.height,
                ImageFormat.YUV_420_888,
                4
            ).also { reader ->
                reader.setOnImageAvailableListener({ source ->
                    val image = try {
                        source.acquireLatestImage()
                    } catch (_: IllegalStateException) {
                        null
                    } ?: return@setOnImageAvailableListener

                    val captureTimestampMs =
                        if (cameraTimestampIsRealtime && image.timestamp > 0L) {
                            image.timestamp / 1_000_000L
                        } else {
                            SystemClock.elapsedRealtime()
                        }
                    try {
                        val jpeg = imageToJpeg(image)
                        if (jpeg != null && cameraWanted) {
                            frameBuffer.add(
                                DelayFrameBuffer.Frame(captureTimestampMs, jpeg),
                                nowMs = SystemClock.elapsedRealtime()
                            )
                        }
                    } catch (_: Exception) {
                        // Ignore a dropped frame; keep the capture loop alive.
                    } finally {
                        image.close()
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
                    createCaptureSession(chosenSize)
                }

                override fun onDisconnected(camera: CameraDevice) {
                    cameraOpening = false
                    camera.close()
                    if (cameraDevice == camera) cameraDevice = null
                    runOnUiThread {
                        cameraWanted = false
                        stopCapture(clearBuffer = true)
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
                        stopCapture(clearBuffer = true)
                        startButton.text = "カメラ開始"
                        statusText.text = "カメラエラー: " + error
                    }
                }
            }, cameraHandler)
            statusText.text = "カメラを起動しています  •  " +
                chosenSize.width + "×" + chosenSize.height
        } catch (error: SecurityException) {
            cameraWanted = false
            stopCapture(clearBuffer = true)
            startButton.text = "カメラ開始"
            statusText.text = "カメラ権限を確認してください"
        } catch (error: CameraAccessException) {
            cameraWanted = false
            stopCapture(clearBuffer = true)
            startButton.text = "カメラ開始"
            statusText.text = "カメラを開けません: " + error.reason
        } catch (error: Exception) {
            cameraWanted = false
            stopCapture(clearBuffer = true)
            startButton.text = "カメラ開始"
            statusText.text = "起動失敗: " + error.javaClass.simpleName
        }
    }

    private fun createCaptureSession(size: Size) {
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
                                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                            }
                            repeatingRequest = request
                            applyFrameRate(request)
                            applyTorch(request)
                            session.setRepeatingRequest(request.build(), null, cameraHandler)
                            runOnUiThread {
                                statusText.text = "撮影中  •  " + size.width + "×" +
                                    size.height + "  •  " + targetFps + " FPS目標"
                            }
                        } catch (error: CameraAccessException) {
                            runOnUiThread {
                                statusText.text = "撮影設定エラー: " + error.reason
                            }
                        }
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        session.close()
                        runOnUiThread {
                            cameraWanted = false
                            stopCapture(clearBuffer = true)
                            startButton.text = "カメラ開始"
                            statusText.text = "カメラ出力セッションを作成できません"
                        }
                    }
                },
                cameraHandler
            )
        } catch (error: CameraAccessException) {
            runOnUiThread {
                cameraWanted = false
                stopCapture(clearBuffer = true)
                startButton.text = "カメラ開始"
                statusText.text = "セッション作成失敗: " + error.reason
            }
        }
    }

    private fun chooseOutputSize(sizes: List<Size>): Size {
        val targetRatio = 16.0 / 9.0
        return sizes.minWithOrNull(
            compareBy<Size> { abs(it.width.toDouble() / it.height - targetRatio) }
                .thenBy { abs(it.width * it.height - 1280 * 720) }
        ) ?: Size(1280, 720)
    }

    private fun applyFrameRate(request: CaptureRequest.Builder) {
        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val cameraId = selectedCameraId ?: return
        val characteristics = manager.getCameraCharacteristics(cameraId)
        val ranges = characteristics.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
            ?.toList().orEmpty()
        if (ranges.isEmpty()) return

        val containing = ranges.filter { it.lower <= targetFps && it.upper >= targetFps }
        val selected = if (containing.isNotEmpty()) {
            containing.minByOrNull { (it.upper - it.lower) + abs(it.upper - targetFps) }
        } else {
            ranges.minByOrNull { abs(it.lower - targetFps) + abs(it.upper - targetFps) }
        }
        if (selected != null) request.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, selected)
    }

    private fun updateRepeatingRequest() {
        val session = captureSession ?: return
        val request = repeatingRequest ?: return
        try {
            applyFrameRate(request)
            applyTorch(request)
            session.setRepeatingRequest(request.build(), null, cameraHandler)
            statusText.text = "撮影設定更新  •  " + targetFps + " FPS目標"
        } catch (error: CameraAccessException) {
            statusText.text = "設定更新エラー: " + error.reason
        }
    }

    private fun applyTorch(request: CaptureRequest.Builder) {
        request.set(
            CaptureRequest.FLASH_MODE,
            if (torchEnabled && flashAvailable) CaptureRequest.FLASH_MODE_TORCH
            else CaptureRequest.FLASH_MODE_OFF
        )
    }

    private fun imageToJpeg(image: Image): ByteArray? {
        val width = image.width
        val height = image.height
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

        var outputIndex = 0
        for (row in 0 until height) {
            val rowStart = yBase + row * yPlane.rowStride
            for (column in 0 until width) {
                nv21[outputIndex++] = yBuffer.get(rowStart + column * yPlane.pixelStride)
            }
        }

        for (row in 0 until height / 2) {
            val uRow = uBase + row * uPlane.rowStride
            val vRow = vBase + row * vPlane.rowStride
            for (column in 0 until width / 2) {
                nv21[outputIndex++] = vBuffer.get(vRow + column * vPlane.pixelStride)
                nv21[outputIndex++] = uBuffer.get(uRow + column * uPlane.pixelStride)
            }
        }

        val yuvImage = YuvImage(nv21, ImageFormat.NV21, width, height, null)
        return ByteArrayOutputStream().use { stream ->
            val success = yuvImage.compressToJpeg(
                Rect(0, 0, width, height),
                JPEG_QUALITY,
                stream
            )
            if (success) stream.toByteArray() else null
        }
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
        if (::torchButton.isInitialized) {
            torchButton.text = if (flashAvailable) "LED OFF" else "LED非対応"
        }
        lastSubmittedTimestamp = -1L
        lastDisplayedTimestamp = -1L
        if (clearBuffer) frameBuffer.clear()
        if (::previewImage.isInitialized) {
            previewImage.setImageDrawable(null)
        }
        lastBitmap?.recycle()
        lastBitmap = null
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    companion object {
        private const val REQUEST_CAMERA_PERMISSION = 410
        private const val JPEG_QUALITY = 62
    }
}
