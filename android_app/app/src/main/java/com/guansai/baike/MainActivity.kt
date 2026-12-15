package com.guansai.baike

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Outline
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import android.text.Editable
import android.text.TextWatcher
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewOutlineProvider
import android.widget.Button
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File

/**
 * Clean, bright iOS-style Control Panel & 7-Game Offline Encyclopedia Browser for Android.
 * Design language: iOS Grouped Inset Lists (#F2F2F7 canvas, #FFFFFF elevated cards, #007AFF system blue,
 * #34C759 toggles, hairline #E5E5EA separators, pill segmented tabs, light status bar).
 */
class MainActivity : AppCompatActivity() {

    private companion object {
        const val IOS_BG = "#F2F2F7"
        const val IOS_CARD = "#FFFFFF"
        const val IOS_SEP = "#E5E5EA"
        const val IOS_TEXT = "#1C1C1E"
        const val IOS_SUB = "#6E6E73"
        const val IOS_MUTED = "#8E8E93"
        const val IOS_BLUE = "#007AFF"
        const val IOS_BLUE_SOFT = "#EBF5FF"
        const val IOS_GREEN = "#34C759"
        const val IOS_ORANGE = "#FF9500"
        const val IOS_RED = "#FF3B30"
        const val IOS_SEG_TRACK = "#E5E5EA"
        const val IOS_CHIP_OFF = "#F2F2F7"
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var d = 1f

    private lateinit var statusDot: View
    private lateinit var screenInfoTv: TextView
    private lateinit var statusTv: TextView
    private lateinit var extractProgress: ProgressBar
    private lateinit var permOverlayTv: TextView
    private lateinit var permOverlayBadge: TextView
    private lateinit var permBatteryTv: TextView
    private lateinit var permBatteryBadge: TextView
    private lateinit var startStopBtn: Button
    private lateinit var tabOverlayContainer: LinearLayout
    private lateinit var tabCatalogContainer: LinearLayout
    private lateinit var tabOverlayBtn: TextView
    private lateinit var tabCatalogBtn: TextView
    private lateinit var gameChipRow: LinearLayout

    // 7-Game Version Monitor & Auto-Translation widgets
    private lateinit var updateSummaryTv: TextView
    private lateinit var updateDetailTv: TextView
    private lateinit var updateProgressBar: ProgressBar
    private lateinit var btnCheckUpdates: Button
    private lateinit var btnRunUpdate: Button
    private var updatePollingActive = false

    // Offline Catalog widgets
    private var catalogGameId = "dota2"
    private var catalogCategory = "all"
    private var catalogQuery = ""
    private lateinit var catalogGameRow: LinearLayout
    private lateinit var catalogListBox: LinearLayout
    private lateinit var catalogCountTv: TextView
    private var engineReady = false

    private val mediaProjectionLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
            if (res.resultCode == Activity.RESULT_OK && res.data != null) {
                val svcIntent = Intent(this, ScreenCaptureService::class.java).apply {
                    action = ScreenCaptureService.ACTION_START
                    putExtra(ScreenCaptureService.EXTRA_RESULT_CODE, res.resultCode)
                    putExtra(ScreenCaptureService.EXTRA_RESULT_DATA, res.data)
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    startForegroundService(svcIntent)
                } else {
                    startService(svcIntent)
                }
                refreshUiState()
                Toast.makeText(this, "悬浮观赛助手已启动，切换到直播即可识别", Toast.LENGTH_LONG).show()
                moveTaskToBack(true)
            } else {
                Toast.makeText(this, "未授予录屏权限，无法实时识别屏幕", Toast.LENGTH_SHORT).show()
            }
        }

    private val notifPermLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) {
            refreshUiState()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        d = resources.displayMetrics.density
        buildContentView()
        bootstrapDataAndEngine()

        ScreenCaptureService.statusListener = { fr ->
            statusTv.text = if (fr.active) {
                "运行中 · ${fr.gameName}（已识别 ${fr.slots.size} 项 · ${fr.ms}ms）"
            } else {
                "运行中 · ${fr.gameName} 待机（${fr.orientation}）"
            }
            updateStatusDot(if (fr.active) IOS_GREEN else IOS_BLUE)
        }
    }

    override fun onResume() {
        super.onResume()
        refreshUiState()
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        refreshScreenInfo()
    }

    override fun onDestroy() {
        ScreenCaptureService.statusListener = null
        scope.cancel()
        super.onDestroy()
    }

    private fun dp(v: Float): Int = (v * d).toInt()

    private fun iosCardBg(fill: String = IOS_CARD, stroke: String = IOS_SEP, radius: Float = 16f) =
        GradientDrawable().apply {
            setColor(Color.parseColor(fill))
            cornerRadius = dp(radius).toFloat()
            setStroke(maxOf(1, dp(0.6f)), Color.parseColor(stroke))
        }

    private fun makeSectionLabel(text: String): TextView = TextView(this).apply {
        this.text = text
        setTextColor(Color.parseColor(IOS_SUB))
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        setPadding(dp(6f), dp(14f), dp(6f), dp(6f))
    }

    private fun makeDivider(insetStartDp: Float = 0f): View = View(this).apply {
        setBackgroundColor(Color.parseColor(IOS_SEP))
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, maxOf(1, dp(0.6f))).apply {
            marginStart = dp(insetStartDp)
        }
    }

    private fun updateStatusDot(hexColor: String) {
        statusDot.background = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(Color.parseColor(hexColor))
        }
    }

    private fun styleRoundedIcon(iv: ImageView, radiusDp: Float = 9f) {
        iv.clipToOutline = true
        iv.outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) {
                outline.setRoundRect(0, 0, view.width, view.height, dp(radiusDp).toFloat())
            }
        }
    }

    private fun buildContentView() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor(IOS_BG))
            setPadding(dp(16f), dp(12f), dp(16f), dp(10f))
        }

        // iOS Large Navigation Header
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(12f) }
        }
        val titleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        titleRow.addView(TextView(this).apply {
            text = "观赛百科助手"
            setTextColor(Color.parseColor("#000000"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 26f)
            typeface = Typeface.DEFAULT_BOLD
            letterSpacing = -0.02f
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        })
        titleRow.addView(TextView(this).apply {
            text = "7 款游戏"
            setTextColor(Color.parseColor(IOS_BLUE))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(9f), dp(4f), dp(9f), dp(4f))
            background = GradientDrawable().apply {
                setColor(Color.parseColor(IOS_BLUE_SOFT))
                cornerRadius = dp(12f).toFloat()
            }
        })
        header.addView(titleRow)

        val statusRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(4f), 0, dp(10f))
        }
        statusDot = View(this).apply {
            layoutParams = LinearLayout.LayoutParams(dp(8f), dp(8f)).apply { marginEnd = dp(6f) }
            background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(Color.parseColor(IOS_BLUE))
            }
        }
        statusTv = TextView(this).apply {
            text = "正在准备 7 款游戏离线词库..."
            setTextColor(Color.parseColor(IOS_SUB))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
        }
        statusRow.addView(statusDot)
        statusRow.addView(statusTv)
        header.addView(statusRow)

        // Authentic iOS Segmented Control
        val segControl = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            background = GradientDrawable().apply {
                setColor(Color.parseColor(IOS_SEG_TRACK))
                cornerRadius = dp(10f).toFloat()
            }
            setPadding(dp(2.5f), dp(2.5f), dp(2.5f), dp(2.5f))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            )
        }
        tabOverlayBtn = makeSegmentedButton("悬浮观赛", true) { switchTab(0) }
        tabCatalogBtn = makeSegmentedButton("离线图鉴", false) { switchTab(1) }
        segControl.addView(tabOverlayBtn)
        segControl.addView(tabCatalogBtn)
        header.addView(segControl)
        root.addView(header)

        extractProgress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 10
            progressTintList = ColorStateList.valueOf(Color.parseColor(IOS_BLUE))
            progressBackgroundTintList = ColorStateList.valueOf(Color.parseColor(IOS_SEP))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(4f)).apply {
                bottomMargin = dp(8f)
            }
        }
        root.addView(extractProgress)

        // Tab 0: Floating Overlay Control
        val overlayScroll = ScrollView(this).apply {
            isVerticalScrollBarEnabled = false
            descendantFocusability = LinearLayout.FOCUS_BEFORE_DESCENDANTS
            isFocusableInTouchMode = true
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
        }
        tabOverlayContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, 0, 0, dp(24f))
        }
        buildOverlayTab(tabOverlayContainer)
        overlayScroll.addView(tabOverlayContainer)
        overlayScroll.post { overlayScroll.scrollTo(0, 0) }
        root.addView(overlayScroll)

        // Tab 1: 7-Game Offline Encyclopedia Browser
        tabCatalogContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
        }
        buildCatalogTab(tabCatalogContainer)
        root.addView(tabCatalogContainer)

        setContentView(root)
        // Bright iOS Light Status Bar & Navigation Bar + Edge-to-Edge Cutout Safe Padding
        window.statusBarColor = Color.parseColor(IOS_BG)
        window.navigationBarColor = Color.parseColor(IOS_BG)
        WindowCompat.getInsetsController(window, window.decorView).apply {
            isAppearanceLightStatusBars = true
            isAppearanceLightNavigationBars = true
        }
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, windowInsets ->
            val bars = windowInsets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            v.setPadding(
                bars.left + dp(16f),
                bars.top + dp(10f),
                bars.right + dp(16f),
                bars.bottom + dp(10f),
            )
            windowInsets
        }
        ViewCompat.requestApplyInsets(root)
    }

    private fun makeSegmentedButton(label: String, selected: Boolean, onClick: () -> Unit): TextView {
        return TextView(this).apply {
            text = label
            gravity = Gravity.CENTER
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setPadding(dp(8f), dp(7f), dp(8f), dp(7f))
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            applySegmentStyle(this, selected)
            setOnClickListener { onClick() }
        }
    }

    private fun applySegmentStyle(tv: TextView, selected: Boolean) {
        tv.setTextColor(Color.parseColor(if (selected) "#000000" else IOS_SUB))
        tv.typeface = if (selected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        tv.background = if (selected) GradientDrawable().apply {
            setColor(Color.WHITE)
            cornerRadius = dp(8f).toFloat()
            setStroke(maxOf(1, dp(0.5f)), Color.parseColor("#DCDCE0"))
        } else null
        tv.elevation = if (selected) dp(1.5f).toFloat() else 0f
    }

    private fun switchTab(idx: Int) {
        val showOverlay = idx == 0
        (tabOverlayContainer.parent as View).visibility = if (showOverlay) View.VISIBLE else View.GONE
        tabCatalogContainer.visibility = if (showOverlay) View.GONE else View.VISIBLE

        applySegmentStyle(tabOverlayBtn, showOverlay)
        applySegmentStyle(tabCatalogBtn, !showOverlay)

        if (!showOverlay && engineReady) {
            loadCatalogAsync()
        }
    }

    private fun buildOverlayTab(box: LinearLayout) {
        // 1. Primary iOS Pill CTA
        startStopBtn = Button(this).apply {
            text = "启动悬浮观赛助手"
            isAllCaps = false
            stateListAnimator = null
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
            typeface = Typeface.DEFAULT_BOLD
            background = GradientDrawable().apply {
                setColor(Color.parseColor(IOS_BLUE))
                cornerRadius = dp(14f).toFloat()
            }
            elevation = dp(2f).toFloat()
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(50f)).apply {
                topMargin = dp(2f)
                bottomMargin = dp(4f)
            }
            setOnClickListener { onStartStopClicked() }
        }
        box.addView(startStopBtn)

        // 2. Game Selection & Live Recognition Settings (iOS Grouped Inset Card)
        box.addView(makeSectionLabel("游戏与识别设置"))
        val gameCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = iosCardBg()
            elevation = dp(1f).toFloat()
            setPadding(dp(16f), dp(12f), dp(16f), dp(6f))
        }
        val gScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(10f) }
        }
        gameChipRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        gScroll.addView(gameChipRow)
        gameCard.addView(gScroll)
        rebuildGameChips()

        gameCard.addView(makeDivider())
        gameCard.addView(makeIosSwitchRow("自动识别并切换 7 款游戏", "1 秒内自动检测当前画面游戏", AppPrefs.isAutoSwitch(this)) { on ->
            AppPrefs.setAutoSwitch(this, on)
            notifyServiceSettingsChanged()
        })
        gameCard.addView(makeDivider())
        gameCard.addView(makeIosSwitchRow("画面角标识别框", "仅在图标外围绘角标，不遮挡画面", AppPrefs.isShowBoxes(this)) { on ->
            AppPrefs.setShowBoxes(this, on)
            notifyServiceSettingsChanged()
        })
        gameCard.addView(makeDivider())
        gameCard.addView(makeIosSwitchRow("点击识别框直接看详情", "轻点任意框即弹出中文百科卡片", AppPrefs.isTapBoxMode(this)) { on ->
            AppPrefs.setTapBoxMode(this, on)
            notifyServiceSettingsChanged()
        })
        box.addView(gameCard)

        // 3. 7-Game Version Monitor + Full Pull + Auto-Translation Card
        box.addView(makeSectionLabel("版本监测与自动汉化"))
        val updateCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = iosCardBg()
            elevation = dp(1f).toFloat()
            setPadding(dp(16f), dp(14f), dp(16f), dp(14f))
        }
        updateSummaryTv = TextView(this).apply {
            text = "正在等待词库就绪后自动检测版本..."
            setTextColor(Color.parseColor(IOS_BLUE))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            typeface = Typeface.DEFAULT_BOLD
        }
        updateCard.addView(updateSummaryTv)

        updateDetailTv = TextView(this).apply {
            text = "检测到游戏更新后，自动拉取最新数据与图标，并翻译新增英文词条。"
            setTextColor(Color.parseColor(IOS_SUB))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setLineSpacing(dp(3f).toFloat(), 1.0f)
            setPadding(0, dp(5f), 0, dp(8f))
        }
        updateCard.addView(updateDetailTv)

        updateProgressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = 0
            visibility = View.GONE
            progressTintList = ColorStateList.valueOf(Color.parseColor(IOS_BLUE))
            progressBackgroundTintList = ColorStateList.valueOf(Color.parseColor(IOS_SEP))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(4f)).apply {
                bottomMargin = dp(8f)
            }
        }
        updateCard.addView(updateProgressBar)

        updateCard.addView(makeDivider())
        updateCard.addView(makeIosSwitchRow("启动时自动监测更新并汉化", "有新版本自动后台全量同步", AppPrefs.isAutoUpdate(this)) { on ->
            AppPrefs.setAutoUpdate(this, on)
        })

        val updBtnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(10f)
            }
        }
        btnCheckUpdates = Button(this).apply {
            text = "检测 7 游更新"
            isAllCaps = false
            stateListAnimator = null
            setTextColor(Color.parseColor(IOS_BLUE))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            typeface = Typeface.DEFAULT_BOLD
            background = GradientDrawable().apply {
                setColor(Color.parseColor(IOS_BLUE_SOFT))
                cornerRadius = dp(11f).toFloat()
            }
            layoutParams = LinearLayout.LayoutParams(0, dp(40f), 1f).apply { marginEnd = dp(10f) }
            setOnClickListener { checkAllUpdatesAsync(autoRunIfOutdated = false, manual = true) }
        }
        btnRunUpdate = Button(this).apply {
            text = "全量更新并翻译"
            isAllCaps = false
            stateListAnimator = null
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            typeface = Typeface.DEFAULT_BOLD
            background = GradientDrawable().apply {
                setColor(Color.parseColor(IOS_BLUE))
                cornerRadius = dp(11f).toFloat()
            }
            layoutParams = LinearLayout.LayoutParams(0, dp(40f), 1f)
            setOnClickListener { showUpdateActionPicker() }
        }
        updBtnRow.addView(btnCheckUpdates)
        updBtnRow.addView(btnRunUpdate)
        updateCard.addView(updBtnRow)
        box.addView(updateCard)

        // 4. Permissions & Screen Adaptation (iOS Grouped Inset List)
        box.addView(makeSectionLabel("系统权限与屏幕适配"))
        val permCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = iosCardBg()
            elevation = dp(1f).toFloat()
            setPadding(dp(16f), dp(4f), dp(16f), dp(4f))
        }
        val (overlayRow, overlayTitle, overlayBadge) = makeIosActionRow("悬浮窗显示权限", "未开启") {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
        }
        permOverlayTv = overlayTitle
        permOverlayBadge = overlayBadge
        permCard.addView(overlayRow)
        permCard.addView(makeDivider())

        val (batRow, batTitle, batBadge) = makeIosActionRow("后台防杀电池白名单", "建议开启") {
            try {
                startActivity(Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$packageName")))
            } catch (_: Throwable) {
                startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
            }
        }
        permBatteryTv = batTitle
        permBatteryBadge = batBadge
        permCard.addView(batRow)
        permCard.addView(makeDivider())

        screenInfoTv = TextView(this).apply {
            setTextColor(Color.parseColor(IOS_SUB))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setLineSpacing(dp(3f).toFloat(), 1.0f)
            setPadding(0, dp(10f), 0, dp(12f))
        }
        permCard.addView(screenInfoTv)
        box.addView(permCard)

        // 5. Crisp Minimal Usage Footer
        box.addView(TextView(this).apply {
            text = "使用提示：启动后边缘出现浅色悬浮胶囊，轻点打开实时清单；开启「点击识别框」后可直接点画面上的技能/装备/羁绊/海克斯/配件框查看详情，点空白处自动关闭。自动适配横屏全屏、挖孔屏黑边及竖屏半屏直播。"
            setTextColor(Color.parseColor(IOS_MUTED))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setLineSpacing(dp(3f).toFloat(), 1.0f)
            setPadding(dp(6f), dp(12f), dp(6f), dp(8f))
        })
    }

    private fun makeIosActionRow(
        title: String,
        initialBadge: String,
        onClick: () -> Unit,
    ): Triple<LinearLayout, TextView, TextView> {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(13f), 0, dp(13f))
            setOnClickListener { onClick() }
        }
        val titleTv = TextView(this).apply {
            text = title
            setTextColor(Color.parseColor(IOS_TEXT))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val badgeTv = TextView(this).apply {
            text = initialBadge
            setTextColor(Color.parseColor(IOS_MUTED))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
            setPadding(0, 0, dp(6f), 0)
        }
        val chevron = TextView(this).apply {
            text = "›"
            setTextColor(Color.parseColor("#C7C7CC"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 19f)
        }
        row.addView(titleTv)
        row.addView(badgeTv)
        row.addView(chevron)
        return Triple(row, titleTv, badgeTv)
    }

    private fun makeIosSwitchRow(
        label: String,
        subtitle: String,
        checked: Boolean,
        onChange: (Boolean) -> Unit,
    ): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(10f), 0, dp(10f))
            val col = LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = dp(10f)
                }
            }
            col.addView(TextView(this@MainActivity).apply {
                text = label
                setTextColor(Color.parseColor(IOS_TEXT))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            })
            if (subtitle.isNotBlank()) {
                col.addView(TextView(this@MainActivity).apply {
                    text = subtitle
                    setTextColor(Color.parseColor(IOS_MUTED))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                    setPadding(0, dp(2f), 0, 0)
                })
            }
            addView(col)
            addView(IosSwitchView(this@MainActivity, checked, onChange))
        }
    }

    /** Pixel-crisp native-drawn iOS UISwitch capsule (#34C759 solid green / #E9E9EB gray + white thumb). */
    private class IosSwitchView(
        context: Context,
        initialChecked: Boolean,
        private val onChange: (Boolean) -> Unit,
    ) : View(context) {
        private val d = context.resources.displayMetrics.density
        private var checked = initialChecked
        private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        private val thumbPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            setShadowLayer(2.2f * d, 0f, 1f * d, Color.argb(55, 0, 0, 0))
        }
        private val trackRect = RectF()

        init {
            setLayerType(LAYER_TYPE_SOFTWARE, null)
            layoutParams = LinearLayout.LayoutParams((50f * d).toInt(), (30f * d).toInt())
            isClickable = true
            setOnClickListener {
                checked = !checked
                invalidate()
                onChange(checked)
            }
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            val r = h * 0.5f
            trackPaint.color = Color.parseColor(if (checked) "#34C759" else "#E2E2E7")
            trackRect.set(0f, 0f, w, h)
            canvas.drawRoundRect(trackRect, r, r, trackPaint)

            val pad = 2.2f * d
            val tr = r - pad
            val cx = if (checked) w - r else r
            canvas.drawCircle(cx, r, tr, thumbPaint)
        }
    }

    private fun rebuildGameChips() {
        gameChipRow.removeAllViews()
        val cur = AppPrefs.getActiveGame(this)
        for ((gid, gname) in AppPrefs.GAMES) {
            val active = gid == cur
            gameChipRow.addView(TextView(this).apply {
                text = gname.substringBefore(" /")
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                setTextColor(Color.parseColor(if (active) "#FFFFFF" else IOS_TEXT))
                typeface = if (active) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                setPadding(dp(13f), dp(7f), dp(13f), dp(7f))
                background = GradientDrawable().apply {
                    setColor(Color.parseColor(if (active) IOS_BLUE else IOS_CHIP_OFF))
                    cornerRadius = dp(16f).toFloat()
                }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { marginEnd = dp(7f) }
                setOnClickListener {
                    AppPrefs.setActiveGame(this@MainActivity, gid)
                    rebuildGameChips()
                    if (ScreenCaptureService.isRunning) {
                        startService(Intent(this@MainActivity, ScreenCaptureService::class.java).apply {
                            action = ScreenCaptureService.ACTION_SWITCH_GAME
                            putExtra(ScreenCaptureService.EXTRA_GAME_ID, gid)
                        })
                    }
                }
            })
        }
    }

    private fun buildCatalogTab(box: LinearLayout) {
        val gScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(10f) }
        }
        catalogGameRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        gScroll.addView(catalogGameRow)
        box.addView(gScroll)
        rebuildCatalogGameChips()

        // iOS Soft Pill Search Bar
        val searchEt = EditText(this).apply {
            hint = "搜索英雄、装备、技能、羁绊、海克斯、卡牌..."
            setHintTextColor(Color.parseColor(IOS_MUTED))
            setTextColor(Color.parseColor(IOS_TEXT))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#E5E5EA"))
                cornerRadius = dp(12f).toFloat()
            }
            setPadding(dp(14f), dp(10f), dp(14f), dp(10f))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(8f) }
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: Editable?) {
                    catalogQuery = s?.toString() ?: ""
                    if (engineReady) loadCatalogAsync()
                }
            })
        }
        box.addView(searchEt)

        catalogCountTv = TextView(this).apply {
            text = "正在加载离线词库..."
            setTextColor(Color.parseColor(IOS_SUB))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setPadding(dp(4f), 0, 0, dp(8f))
        }
        box.addView(catalogCountTv)

        val scroll = ScrollView(this).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
        }
        catalogListBox = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = iosCardBg()
            elevation = dp(1f).toFloat()
            setPadding(dp(14f), dp(4f), dp(14f), dp(4f))
        }
        scroll.addView(catalogListBox)
        box.addView(scroll)
    }

    private fun rebuildCatalogGameChips() {
        catalogGameRow.removeAllViews()
        for ((gid, gname) in AppPrefs.GAMES) {
            val active = gid == catalogGameId
            catalogGameRow.addView(TextView(this).apply {
                text = gname.substringBefore(" /")
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                setTextColor(Color.parseColor(if (active) "#FFFFFF" else IOS_TEXT))
                typeface = if (active) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                setPadding(dp(13f), dp(7f), dp(13f), dp(7f))
                background = GradientDrawable().apply {
                    setColor(Color.parseColor(if (active) IOS_BLUE else "#FFFFFF"))
                    cornerRadius = dp(16f).toFloat()
                    if (!active) setStroke(maxOf(1, dp(0.6f)), Color.parseColor(IOS_SEP))
                }
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { marginEnd = dp(7f) }
                setOnClickListener {
                    catalogGameId = gid
                    catalogCategory = "all"
                    rebuildCatalogGameChips()
                    if (engineReady) loadCatalogAsync()
                }
            })
        }
    }

    private fun loadCatalogAsync() {
        val gid = catalogGameId
        val q = catalogQuery
        scope.launch {
            val raw = withContext(Dispatchers.IO) {
                try {
                    Python.getInstance().getModule("src.android_engine")
                        .callAttr("get_catalog", gid, catalogCategory, q, 60)
                        .toString()
                } catch (_: Throwable) {
                    "{\"items\":[],\"total\":0}"
                }
            }
            renderCatalogJson(raw)
        }
    }

    private fun renderCatalogJson(raw: String) {
        catalogListBox.removeAllViews()
        try {
            val obj = JSONObject(raw)
            val total = obj.optInt("total", 0)
            val arr = obj.optJSONArray("items")
            catalogCountTv.text = "共匹配 $total 条离线百科条目"
            if (arr == null || arr.length() == 0) {
                catalogListBox.addView(TextView(this).apply {
                    text = "没有找到匹配的百科条目"
                    setTextColor(Color.parseColor(IOS_MUTED))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                    gravity = Gravity.CENTER
                    setPadding(dp(12f), dp(28f), dp(12f), dp(28f))
                })
                return
            }
            for (i in 0 until arr.length()) {
                val it = arr.optJSONObject(i) ?: continue
                val title = it.optString("title")
                val badge = it.optString("badge")
                val summary = it.optString("summary")
                val details = it.optString("details")
                val iconPath = it.optString("icon_path")

                if (i > 0) catalogListBox.addView(makeDivider(50f))

                val row = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(0, dp(10f), 0, dp(10f))
                    setOnClickListener {
                        AlertDialog.Builder(this@MainActivity)
                            .setTitle(if (badge.isNotBlank()) "$title · $badge" else title)
                            .setMessage(listOf(summary, details).filter { s -> s.isNotBlank() }.joinToString("\n\n"))
                            .setPositiveButton("好", null)
                            .show()
                    }
                }
                if (iconPath.isNotBlank() && File(iconPath).exists()) {
                    row.addView(ImageView(this).apply {
                        layoutParams = LinearLayout.LayoutParams(dp(40f), dp(40f)).apply { marginEnd = dp(11f) }
                        scaleType = ImageView.ScaleType.CENTER_CROP
                        styleRoundedIcon(this, 9f)
                        BitmapFactory.decodeFile(iconPath)?.let { bmp -> setImageBitmap(bmp) }
                    })
                }
                val col = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                }
                col.addView(TextView(this).apply {
                    text = if (badge.isNotBlank()) "$title  ·  $badge" else title
                    setTextColor(Color.parseColor(IOS_TEXT))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f)
                    typeface = Typeface.DEFAULT_BOLD
                    maxLines = 1
                })
                if (summary.isNotBlank()) {
                    col.addView(TextView(this).apply {
                        text = summary.replace("\n", " ")
                        setTextColor(Color.parseColor(IOS_SUB))
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
                        setPadding(0, dp(2f), 0, 0)
                        maxLines = 2
                    })
                }
                row.addView(col)
                row.addView(TextView(this).apply {
                    text = "›"
                    setTextColor(Color.parseColor("#C7C7CC"))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
                    setPadding(dp(6f), 0, 0, 0)
                })
                catalogListBox.addView(row)
            }
        } catch (_: Throwable) {}
    }

    private fun bootstrapDataAndEngine() {
        scope.launch {
            val ok = withContext(Dispatchers.IO) {
                try {
                    val dataDir = DataBundleExtractor.ensureExtracted(this@MainActivity) { pct, msg ->
                        runOnUiThread {
                            extractProgress.progress = pct
                            statusTv.text = msg
                        }
                    }
                    val py = Python.getInstance()
                    val mod = py.getModule("src.android_engine")
                    val ocrFn = PyObject.fromJava(AndroidOcrBridge)["recognizePng"]
                    mod.callAttr("init_engine", dataDir.absolutePath, AppPrefs.getActiveGame(this@MainActivity), ocrFn)
                    true
                } catch (e: Throwable) {
                    runOnUiThread {
                        statusTv.text = "初始化失败: ${e.message}"
                        updateStatusDot(IOS_RED)
                    }
                    false
                }
            }
            engineReady = ok
            extractProgress.visibility = View.GONE
            if (ok) {
                statusTv.text = "7 款游戏离线词库已就绪"
                updateStatusDot(IOS_GREEN)
                if (AppPrefs.isAutoUpdate(this@MainActivity)) {
                    checkAllUpdatesAsync(autoRunIfOutdated = true, manual = false)
                } else {
                    updateSummaryTv.text = "自动版本监测已关闭 · 点下方按钮可随时检测"
                    updateSummaryTv.setTextColor(Color.parseColor(IOS_SUB))
                }
            }
            refreshUiState()
        }
    }

    private fun checkAllUpdatesAsync(autoRunIfOutdated: Boolean, manual: Boolean) {
        if (!engineReady) {
            if (manual) Toast.makeText(this, "词库尚未初始化完成，请稍候", Toast.LENGTH_SHORT).show()
            return
        }
        btnCheckUpdates.isEnabled = false
        updateSummaryTv.text = "正在并行监测 7 款游戏官方最新版本..."
        updateSummaryTv.setTextColor(Color.parseColor(IOS_BLUE))
        scope.launch {
            val raw = withContext(Dispatchers.IO) {
                try {
                    Python.getInstance().getModule("src.android_engine")
                        .callAttr("check_all_updates")
                        .toString()
                } catch (e: Throwable) {
                    "{\"error\":\"${e.message?.replace("\"", "'") ?: "error"}\"}"
                }
            }
            btnCheckUpdates.isEnabled = true
            try {
                val obj = JSONObject(raw)
                if (obj.has("error")) {
                    updateSummaryTv.text = "版本监测失败，请检查网络连接"
                    updateSummaryTv.setTextColor(Color.parseColor(IOS_ORANGE))
                    return@launch
                }
                val outdated = obj.optInt("outdated_count", 0)
                val gamesArr = obj.optJSONArray("games")
                val lines = mutableListOf<String>()
                if (gamesArr != null) {
                    for (i in 0 until gamesArr.length()) {
                        val g = gamesArr.optJSONObject(i) ?: continue
                        val gname = g.optString("game_name").substringBefore(" /")
                        val lv = g.optString("local_version", "-").ifBlank { "-" }
                        val reason = g.optString("reason", "")
                        val needs = g.optBoolean("has_update", false)
                        val icon = if (needs) "●" else "✓"
                        val verTxt = if (needs && reason.isNotBlank()) "$lv · $reason" else lv
                        lines.add("$icon  $gname：$verTxt")
                    }
                }
                updateDetailTv.text = lines.joinToString("\n")
                if (outdated > 0) {
                    updateSummaryTv.text = "检测到 $outdated 款游戏有新版本"
                    updateSummaryTv.setTextColor(Color.parseColor(IOS_ORANGE))
                    if (autoRunIfOutdated) {
                        startUpdateAsync(targetGameId = "", forceIcons = false)
                    } else if (manual) {
                        Toast.makeText(this@MainActivity, "发现 $outdated 款游戏更新，点「全量更新并翻译」即可升级", Toast.LENGTH_LONG).show()
                    }
                } else {
                    updateSummaryTv.text = "全部 7 款游戏均为最新版本"
                    updateSummaryTv.setTextColor(Color.parseColor(IOS_GREEN))
                    if (manual) {
                        Toast.makeText(this@MainActivity, "全部 7 款游戏已是最新版本", Toast.LENGTH_SHORT).show()
                    }
                }
            } catch (_: Throwable) {
                updateSummaryTv.text = "版本状态解析失败"
            }
        }
    }

    private fun showUpdateActionPicker() {
        if (!engineReady) {
            Toast.makeText(this, "词库尚未初始化完成，请稍候", Toast.LENGTH_SHORT).show()
            return
        }
        val activeGid = AppPrefs.getActiveGame(this)
        val activeName = AppPrefs.GAMES.firstOrNull { it.first == activeGid }?.second ?: activeGid
        val items = arrayOf(
            "仅更新检测到新版本的游戏（推荐）",
            "强制全量重新拉取并汉化：$activeName",
            "强制全量重新拉取并汉化：全部 7 款游戏",
        )
        AlertDialog.Builder(this)
            .setTitle("选择数据更新与汉化范围")
            .setItems(items) { _, which ->
                when (which) {
                    0 -> startUpdateAsync(targetGameId = "", forceIcons = false)
                    1 -> startUpdateAsync(targetGameId = activeGid, forceIcons = false)
                    2 -> startUpdateAsync(targetGameId = "all", forceIcons = false)
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun startUpdateAsync(targetGameId: String, forceIcons: Boolean) {
        if (!engineReady) return
        btnCheckUpdates.isEnabled = false
        btnRunUpdate.isEnabled = false
        updateProgressBar.visibility = View.VISIBLE
        updateProgressBar.progress = 5
        updateSummaryTv.text = "正在拉取官方最新数据并自动汉化..."
        updateSummaryTv.setTextColor(Color.parseColor(IOS_BLUE))
        scope.launch {
            withContext(Dispatchers.IO) {
                try {
                    Python.getInstance().getModule("src.android_engine")
                        .callAttr("start_update_task", targetGameId, forceIcons)
                } catch (_: Throwable) {}
            }
            pollUpdateProgress()
        }
    }

    private fun pollUpdateProgress() {
        if (updatePollingActive) return
        updatePollingActive = true
        scope.launch {
            while (isActive) {
                val raw = withContext(Dispatchers.IO) {
                    try {
                        Python.getInstance().getModule("src.android_engine")
                            .callAttr("get_update_progress")
                            .toString()
                    } catch (_: Throwable) {
                        "{\"running\":false,\"ok\":false,\"message\":\"状态查询失败\"}"
                    }
                }
                val obj = try { JSONObject(raw) } catch (_: Throwable) { JSONObject() }
                val running = obj.optBoolean("running", false)
                val pct = obj.optInt("percent", 0).coerceIn(0, 100)
                val msg = obj.optString("message", "")
                val ok = obj.optBoolean("ok", false)

                updateProgressBar.max = 100
                updateProgressBar.progress = pct
                if (msg.isNotBlank()) {
                    updateSummaryTv.text = msg
                }
                if (!running) {
                    updatePollingActive = false
                    updateProgressBar.visibility = View.GONE
                    btnCheckUpdates.isEnabled = true
                    btnRunUpdate.isEnabled = true
                    updateSummaryTv.setTextColor(Color.parseColor(if (ok) IOS_GREEN else IOS_ORANGE))
                    if (ok && tabCatalogContainer.visibility == View.VISIBLE) {
                        loadCatalogAsync()
                    }
                    checkAllUpdatesAsync(autoRunIfOutdated = false, manual = false)
                    break
                }
                delay(450L)
            }
        }
    }

    private fun onStartStopClicked() {
        if (ScreenCaptureService.isRunning) {
            startService(Intent(this, ScreenCaptureService::class.java).apply {
                action = ScreenCaptureService.ACTION_STOP
            })
            refreshUiState()
            return
        }
        if (!engineReady) {
            Toast.makeText(this, "正在解压离线词库，请稍候几秒...", Toast.LENGTH_SHORT).show()
            return
        }
        if (!Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "请先开启「悬浮窗 / 显示在其他应用上层」权限", Toast.LENGTH_LONG).show()
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            notifPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        mediaProjectionLauncher.launch(mpm.createScreenCaptureIntent())
    }

    private fun notifyServiceSettingsChanged() {
        if (ScreenCaptureService.isRunning) {
            startService(Intent(this, ScreenCaptureService::class.java).apply {
                action = ScreenCaptureService.ACTION_UPDATE_SETTINGS
            })
        }
    }

    private fun refreshScreenInfo() {
        val m = ScreenUtils.readRealScreenMetrics(this)
        val cutoutTxt = if (m.safeLeft > 0 || m.safeTop > 0 || m.safeRight > 0) {
            "安全区 L${m.safeLeft} T${m.safeTop} R${m.safeRight}"
        } else {
            "无遮挡"
        }
        screenInfoTv.text =
            "当前屏幕：${m.widthPx} × ${m.heightPx}（${m.aspectLabel} · ${m.densityDpi} dpi · $cutoutTxt）\n" +
            "自适应：横屏黑边自动裁切 · 竖屏半屏直播区自动锁定"
    }

    private fun refreshUiState() {
        refreshScreenInfo()
        val hasOverlay = Settings.canDrawOverlays(this)
        permOverlayBadge.text = if (hasOverlay) "已开启" else "去开启"
        permOverlayBadge.setTextColor(Color.parseColor(if (hasOverlay) IOS_GREEN else IOS_ORANGE))

        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val ignoringBat = pm.isIgnoringBatteryOptimizations(packageName)
        permBatteryBadge.text = if (ignoringBat) "已开启" else "建议开启"
        permBatteryBadge.setTextColor(Color.parseColor(if (ignoringBat) IOS_GREEN else IOS_MUTED))

        if (ScreenCaptureService.isRunning) {
            startStopBtn.text = "停止悬浮观赛助手"
            startStopBtn.background = GradientDrawable().apply {
                setColor(Color.parseColor(IOS_RED))
                cornerRadius = dp(14f).toFloat()
            }
            updateStatusDot(IOS_GREEN)
        } else {
            startStopBtn.text = "启动悬浮观赛助手"
            startStopBtn.background = GradientDrawable().apply {
                setColor(Color.parseColor(IOS_BLUE))
                cornerRadius = dp(14f).toFloat()
            }
            if (engineReady) updateStatusDot(IOS_GREEN)
        }
        rebuildGameChips()
    }
}
