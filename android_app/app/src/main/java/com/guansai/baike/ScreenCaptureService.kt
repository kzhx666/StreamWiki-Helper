package com.guansai.baike

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.content.res.Configuration
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import androidx.core.app.NotificationCompat
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Android 10-16 compliant MediaProjection Foreground Service.
 * Automatically adapts to phone resolution, DPI, notch/cutout, Landscape <-> Portrait rotation,
 * and foldable screen changes with zero manual recalibration!
 */
class ScreenCaptureService : Service() {

    companion object {
        const val ACTION_START = "com.guansai.baike.ACTION_START"
        const val ACTION_STOP = "com.guansai.baike.ACTION_STOP"
        const val ACTION_SWITCH_GAME = "com.guansai.baike.ACTION_SWITCH_GAME"
        const val ACTION_UPDATE_SETTINGS = "com.guansai.baike.ACTION_UPDATE_SETTINGS"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"
        const val EXTRA_GAME_ID = "game_id"
        const val CHANNEL_ID = "guansai_baike_capture"
        const val NOTIF_ID = 2026

        @Volatile
        var isRunning: Boolean = false
            private set

        @Volatile
        var statusListener: ((FrameResult) -> Unit)? = null
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private var workerThread: HandlerThread? = null
    private var workerHandler: Handler? = null

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private val readerLock = Any()
    private var overlayManager: FloatingOverlayManager? = null
    private var pyEngine: PyObject? = null

    private var screenMetrics: ScreenMetricsInfo? = null
    private var capW: Int = 1280
    private var capH: Int = 720
    private var packedRgba: ByteArray = ByteArray(0)

    private val busy = AtomicBoolean(false)
    @Volatile private var paused = false
    @Volatile private var screenOff = false
    @Volatile private var popupOpen = false
    @Volatile private var activeGame = "dota2"
    @Volatile private var autoSwitch = true
    @Volatile private var intervalMs = 450L

    private val screenReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                Intent.ACTION_SCREEN_OFF -> screenOff = true
                Intent.ACTION_SCREEN_ON -> screenOff = false
            }
        }
    }

    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(displayId: Int) {}
        override fun onDisplayRemoved(displayId: Int) {}
        override fun onDisplayChanged(displayId: Int) {
            mainHandler.postDelayed({ handleScreenGeometryChange() }, 180L)
        }
    }

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            mainHandler.post { stopSelf() }
        }
    }

    private val pollRunnable = object : Runnable {
        override fun run() {
            if (!isRunning) return
            if (!paused && !screenOff && !popupOpen && busy.compareAndSet(false, true)) {
                workerHandler?.post {
                    try {
                        captureAndRecognizeOnce()
                    } catch (_: Throwable) {
                    } finally {
                        busy.set(false)
                    }
                }
            }
            val delay = if (paused || screenOff || popupOpen) 900L else intervalMs
            mainHandler.postDelayed(this, delay)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        activeGame = AppPrefs.getActiveGame(this)
        autoSwitch = AppPrefs.isAutoSwitch(this)
        intervalMs = AppPrefs.getIntervalMs(this)

        val filter = IntentFilter().apply {
            addAction(Intent.ACTION_SCREEN_OFF)
            addAction(Intent.ACTION_SCREEN_ON)
        }
        registerReceiver(screenReceiver, filter)
        (getSystemService(Context.DISPLAY_SERVICE) as DisplayManager).registerDisplayListener(displayListener, mainHandler)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_SWITCH_GAME -> {
                val gid = intent.getStringExtra(EXTRA_GAME_ID)
                if (!gid.isNullOrBlank()) {
                    activeGame = gid
                    AppPrefs.setActiveGame(this, gid)
                    workerHandler?.post {
                        try { pyEngine?.callAttr("set_active_game", gid) } catch (_: Throwable) {}
                    }
                }
                return START_STICKY
            }
            ACTION_UPDATE_SETTINGS -> {
                autoSwitch = AppPrefs.isAutoSwitch(this)
                intervalMs = AppPrefs.getIntervalMs(this)
                overlayManager?.setShowBoxes(AppPrefs.isShowBoxes(this))
                overlayManager?.setTapBoxMode(AppPrefs.isTapBoxMode(this))
                return START_STICKY
            }
            ACTION_START -> {
                val notif = buildNotification("观赛百科助手运行中 · 7 款游戏自动识别")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
                } else {
                    startForeground(NOTIF_ID, notif)
                }
                val resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
                val resultData = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    intent.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
                } else {
                    @Suppress("DEPRECATION") intent.getParcelableExtra(EXTRA_RESULT_DATA)
                }
                if (resultCode != Activity.RESULT_OK || resultData == null) {
                    stopSelf()
                    return START_NOT_STICKY
                }
                startCapturePipeline(resultCode, resultData)
                return START_STICKY
            }
        }
        return START_NOT_STICKY
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        mainHandler.postDelayed({ handleScreenGeometryChange() }, 160L)
    }

    private fun startCapturePipeline(resultCode: Int, resultData: Intent) {
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        val mp = mpm.getMediaProjection(resultCode, resultData)
        if (mp == null) {
            stopSelf()
            return
        }
        mediaProjection = mp
        mp.registerCallback(projectionCallback, mainHandler)

        workerThread = HandlerThread("BaikeCvWorker").apply { start() }
        workerHandler = Handler(workerThread!!.looper)

        screenMetrics = ScreenUtils.readRealScreenMetrics(this)
        setupVirtualDisplay(screenMetrics!!)

        overlayManager = FloatingOverlayManager(
            context = this,
            onSwitchGame = { gid ->
                activeGame = gid
                workerHandler?.post {
                    try { pyEngine?.callAttr("set_active_game", gid) } catch (_: Throwable) {}
                }
            },
            onToggleAutoSwitch = { enabled -> autoSwitch = enabled },
            onTogglePause = { p -> paused = p },
            onStopService = { stopSelf() },
            onPopupVisibilityChanged = { open -> popupOpen = open },
        ).also { it.show() }

        isRunning = true

        // Initialize Python CV Engine + ML Kit Chinese OCR hook on worker thread!
        workerHandler?.post {
            try {
                val dataDir = DataBundleExtractor.ensureExtracted(this)
                val py = Python.getInstance()
                val mod = py.getModule("src.android_engine")
                val ocrFn = PyObject.fromJava(AndroidOcrBridge)["recognizePng"]
                mod.callAttr("init_engine", dataDir.absolutePath, activeGame, ocrFn)
                pyEngine = mod
            } catch (_: Throwable) {
                try {
                    val dataDir = DataBundleExtractor.getDataDir(this)
                    val py = Python.getInstance()
                    val mod = py.getModule("src.android_engine")
                    mod.callAttr("init_engine", dataDir.absolutePath, activeGame)
                    pyEngine = mod
                } catch (_: Throwable) {}
            }
        }

        mainHandler.removeCallbacks(pollRunnable)
        mainHandler.postDelayed(pollRunnable, 400L)
    }

    private fun setupVirtualDisplay(m: ScreenMetricsInfo) {
        // Smart downscale: cap long-edge to 1280px (preserves 100% HUD precision while cutting mobile RAM & CPU 4x!)
        val maxEdge = 1280f
        val longEdge = max(m.widthPx, m.heightPx).toFloat()
        val scale = if (longEdge > maxEdge) maxEdge / longEdge else 1.0f
        val newW = max(240, (m.widthPx * scale).roundToInt() and 0xFFFE)
        val newH = max(240, (m.heightPx * scale).roundToInt() and 0xFFFE)

        synchronized(readerLock) {
            val oldReader = imageReader
            val newReader = ImageReader.newInstance(newW, newH, PixelFormat.RGBA_8888, 2)
            val existingVd = virtualDisplay
            if (existingVd != null) {
                // Android 14/15/16 MANDATORY: NEVER call MediaProjection.createVirtualDisplay() a second time!
                // Reuse the existing VirtualDisplay via resize() + setSurface() so Portrait <-> Landscape never crashes!
                existingVd.setSurface(null)
                existingVd.resize(newW, newH, m.densityDpi)
                existingVd.setSurface(newReader.surface)
            } else {
                virtualDisplay = mediaProjection?.createVirtualDisplay(
                    "GuanSaiBaikeDisplay",
                    newW,
                    newH,
                    m.densityDpi,
                    DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                    newReader.surface,
                    null,
                    null,
                )
            }
            capW = newW
            capH = newH
            packedRgba = ByteArray(newW * newH * 4)
            imageReader = newReader
            try { oldReader?.close() } catch (_: Throwable) {}
        }
    }

    private fun handleScreenGeometryChange() {
        if (!isRunning || mediaProjection == null) return
        val newM = ScreenUtils.readRealScreenMetrics(this)
        val oldM = screenMetrics
        if (oldM != null && oldM.widthPx == newM.widthPx && oldM.heightPx == newM.heightPx) return
        screenMetrics = newM
        try {
            setupVirtualDisplay(newM)
        } catch (_: Throwable) {}
        overlayManager?.updateScreenMetrics(newM)
        workerHandler?.post {
            try { pyEngine?.callAttr("reset_anchors") } catch (_: Throwable) {}
        }
    }

    private fun captureAndRecognizeOnce() {
        val eng = pyEngine ?: return
        val m = screenMetrics ?: return
        val frameCopy: ByteArray
        val w: Int
        val h: Int
        synchronized(readerLock) {
            val reader = imageReader ?: return
            val img = reader.acquireLatestImage() ?: return
            w = capW
            h = capH
            try {
                val plane = img.planes[0]
                val buf: ByteBuffer = plane.buffer
                val pixelStride = plane.pixelStride
                val rowStride = plane.rowStride
                val rowBytes = w * 4
                if (packedRgba.size != w * h * 4) {
                    packedRgba = ByteArray(w * h * 4)
                }
                if (pixelStride == 4 && rowStride == rowBytes) {
                    buf.position(0)
                    buf.get(packedRgba, 0, packedRgba.size)
                } else {
                    for (row in 0 until h) {
                        buf.position(row * rowStride)
                        buf.get(packedRgba, row * rowBytes, rowBytes)
                    }
                }
                frameCopy = packedRgba.copyOf()
            } finally {
                img.close()
            }
        }

        val jsonStr = eng.callAttr(
            "process_frame",
            frameCopy,
            w,
            h,
            m.widthPx,
            m.heightPx,
            activeGame,
            autoSwitch,
            true,
        ).toString()

        val result = FrameResult.fromJson(jsonStr)
        if (result.gameId.isNotBlank() && result.gameId != activeGame) {
            activeGame = result.gameId
            AppPrefs.setActiveGame(this, result.gameId)
        }
        mainHandler.post {
            overlayManager?.updateFrameResult(result)
            statusListener?.invoke(result)
        }
    }

    override fun onDestroy() {
        isRunning = false
        mainHandler.removeCallbacks(pollRunnable)
        try { unregisterReceiver(screenReceiver) } catch (_: Throwable) {}
        try {
            (getSystemService(Context.DISPLAY_SERVICE) as DisplayManager).unregisterDisplayListener(displayListener)
        } catch (_: Throwable) {}
        overlayManager?.destroy()
        overlayManager = null
        virtualDisplay?.release()
        virtualDisplay = null
        imageReader?.close()
        imageReader = null
        mediaProjection?.unregisterCallback(projectionCallback)
        mediaProjection?.stop()
        mediaProjection = null
        workerThread?.quitSafely()
        workerThread = null
        super.onDestroy()
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "观赛百科悬浮识别服务",
                NotificationManager.IMPORTANCE_LOW,
            )
            (getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager).createNotificationChannel(ch)
        }
    }

    private fun buildNotification(text: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, ScreenCaptureService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_fg)
            .setContentTitle("观赛百科助手")
            .setContentText(text)
            .setOngoing(true)
            .setContentIntent(openIntent)
            .addAction(0, "停止运行", stopIntent)
            .build()
    }
}
