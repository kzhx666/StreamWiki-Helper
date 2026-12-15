package com.guansai.baike

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Outline
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewOutlineProvider
import android.view.WindowManager
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Mobile touch-first Floating Overlay Manager:
 *  1. Full-screen notch/cutout-aware OverlayBoxesView drawing outer corner-brackets (2dp outside icons ->
 *     0 self-capture distortion and 0 flicker!). Supports pass-through OR direct "Tap Box to Inspect".
 *  2. Compact draggable edge-snapping Floating Pill (观赛 · 游戏名 · 数量) -> tap opens Live Drawer.
 *  3. Sleek dark-glass Live Drawer & Detail Popup Card adapting automatically to Portrait & Landscape!
 */
class FloatingOverlayManager(
    private val context: Context,
    private val onSwitchGame: (String) -> Unit,
    private val onToggleAutoSwitch: (Boolean) -> Unit,
    private val onTogglePause: (Boolean) -> Unit,
    private val onStopService: () -> Unit,
    private val onPopupVisibilityChanged: (Boolean) -> Unit,
) {
    private val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private var metrics = ScreenUtils.readRealScreenMetrics(context)

    private var boxesView: OverlayBoxesView? = null
    private var boxesParams: WindowManager.LayoutParams? = null
    private var bubbleView: LinearLayout? = null
    private var bubbleText: TextView? = null
    private var bubbleParams: WindowManager.LayoutParams? = null

    // Compact clustered transparent touch windows (typically only 2-4 windows covering HUD clusters!):
    // Tapping directly on ANY recognized box opens its detail card immediately (with forgiving finger radius!),
    // while 92%+ of the video screen stays 100% pass-through for swipe/pause/volume/danmaku!
    private class HitClusterHolder(
        val view: HitClusterView,
        val params: WindowManager.LayoutParams,
        var attached: Boolean = false,
    )
    private val hitPool = mutableListOf<HitClusterHolder>()

    private class HitClusterView(
        context: Context,
        private val onTapSlot: (RecognizedSlot) -> Unit,
    ) : View(context) {
        var originX: Int = 0
        var originY: Int = 0
        var slots: List<RecognizedSlot> = emptyList()
        private val d = context.resources.displayMetrics.density
        private var downX = 0f
        private var downY = 0f

        init {
            // Subtle nearly-invisible fill ensures OEM window compositors treat surface as valid touch target
            setBackgroundColor(Color.argb(1, 0, 0, 0))
        }

        @SuppressLint("ClickableViewAccessibility")
        override fun onTouchEvent(event: MotionEvent): Boolean {
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    downX = event.x
                    downY = event.y
                    return true
                }
                MotionEvent.ACTION_UP -> {
                    // Ignore swipes (> 20dp drag)
                    if (abs(event.x - downX) > 20f * d || abs(event.y - downY) > 20f * d) return true
                    val sx = originX + event.x
                    val sy = originY + event.y
                    // 1. Exact/slightly padded containment match (prefer smallest box if nested, e.g. buff over skill!)
                    val pad = 8f * d
                    val direct = slots
                        .filter { it.containsPoint(sx, sy, pad = pad) }
                        .minByOrNull { it.w * it.h }
                    if (direct != null) {
                        onTapSlot(direct)
                        return true
                    }
                    // 2. Nearest box center within forgiving thumb radius (26dp)
                    val maxDistSq = (26f * d) * (26f * d)
                    val nearest = slots.minByOrNull { s ->
                        val cx = s.x + s.w * 0.5f
                        val cy = s.y + s.h * 0.5f
                        (sx - cx) * (sx - cx) + (sy - cy) * (sy - cy)
                    }
                    if (nearest != null) {
                        val cx = nearest.x + nearest.w * 0.5f
                        val cy = nearest.y + nearest.h * 0.5f
                        val distSq = (sx - cx) * (sx - cx) + (sy - cy) * (sy - cy)
                        if (distSq <= maxDistSq) {
                            onTapSlot(nearest)
                        }
                    }
                    return true
                }
            }
            return super.onTouchEvent(event)
        }
    }

    private var drawerView: View? = null
    private var detailView: View? = null

    private var lastResult: FrameResult? = null
    private var showBoxes: Boolean = AppPrefs.isShowBoxes(context)
    private var tapBoxMode: Boolean = AppPrefs.isTapBoxMode(context)
    private var isPaused: Boolean = false

    private val density: Float get() = metrics.density

    private fun dp(v: Float): Int = (v * density).toInt()

    private fun clipRounded(iv: ImageView, radiusDp: Float = 10f) {
        iv.clipToOutline = true
        iv.outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) {
                outline.setRoundRect(0, 0, view.width, view.height, dp(radiusDp).toFloat())
            }
        }
    }

    private fun makeCloseCircle(onClick: () -> Unit): TextView = TextView(context).apply {
        text = "✕"
        gravity = Gravity.CENTER
        setTextColor(Color.parseColor("#6E6E73"))
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
        typeface = Typeface.DEFAULT_BOLD
        layoutParams = LinearLayout.LayoutParams(dp(28f), dp(28f))
        background = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(Color.parseColor("#E5E5EA"))
        }
        setOnClickListener { onClick() }
    }

    private fun overlayWindowType(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        else
            @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE

    private fun applyCutoutMode(lp: WindowManager.LayoutParams) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            lp.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }
    }

    fun show() {
        metrics = ScreenUtils.readRealScreenMetrics(context)
        attachBoxesView()
        attachBubbleView()
    }

    fun updateScreenMetrics(newMetrics: ScreenMetricsInfo) {
        metrics = newMetrics
        boxesParams?.let { lp ->
            lp.width = metrics.widthPx
            lp.height = metrics.heightPx
            boxesView?.let { v ->
                try { wm.updateViewLayout(v, lp) } catch (_: Throwable) {}
                v.invalidate()
            }
        }
        bubbleParams?.let { lp ->
            lp.x = lp.x.coerceIn(metrics.safeLeft + dp(6f), max(dp(8f), metrics.widthPx - metrics.safeRight - dp(120f)))
            lp.y = lp.y.coerceIn(metrics.safeTop + dp(36f), max(dp(40f), metrics.heightPx - metrics.safeBottom - dp(80f)))
            bubbleView?.let { v -> try { wm.updateViewLayout(v, lp) } catch (_: Throwable) {} }
        }
        dismissDetailPopup()
        dismissDrawer()
        syncHitTargets(emptyList())
    }

    fun updateFrameResult(res: FrameResult) {
        lastResult = res
        val visibleSlots = if (showBoxes && res.active) res.slots else emptyList()
        boxesView?.updateSlots(visibleSlots)
        syncHitTargets(if (tapBoxMode && drawerView == null && detailView == null) visibleSlots else emptyList())
        val shortName = when (res.gameId) {
            "dota2" -> "DOTA2"
            "lol" -> "LoL"
            "tft" -> "云顶"
            "jcc" -> "金铲铲"
            "dbd" -> "杀机"
            "valorant" -> "瓦"
            "hearthstone" -> "炉石"
            else -> res.gameName
        }
        bubbleText?.text = when {
            isPaused -> "已暂停"
            res.active && res.slots.isNotEmpty() -> "$shortName · ${res.slots.size}"
            else -> "$shortName · 待机"
        }
    }

    fun setShowBoxes(enabled: Boolean) {
        showBoxes = enabled
        AppPrefs.setShowBoxes(context, enabled)
        val visibleSlots = if (showBoxes && lastResult?.active == true) lastResult!!.slots else emptyList()
        boxesView?.updateSlots(visibleSlots)
        syncHitTargets(if (tapBoxMode && drawerView == null && detailView == null) visibleSlots else emptyList())
    }

    fun setTapBoxMode(enabled: Boolean) {
        tapBoxMode = enabled
        AppPrefs.setTapBoxMode(context, enabled)
        boxesView?.let { v ->
            v.tapModeHighlight = false
            v.invalidate()
        }
        val visibleSlots = if (showBoxes && lastResult?.active == true) lastResult!!.slots else emptyList()
        syncHitTargets(if (tapBoxMode && drawerView == null && detailView == null) visibleSlots else emptyList())
    }

    private fun clusterSlots(slots: List<RecognizedSlot>): List<List<RecognizedSlot>> {
        if (slots.isEmpty()) return emptyList()
        val gap = dp(44f)
        val n = slots.size
        val visited = BooleanArray(n)
        val clusters = mutableListOf<List<RecognizedSlot>>()
        for (i in 0 until n) {
            if (visited[i]) continue
            visited[i] = true
            val queue = ArrayDeque<Int>()
            queue.add(i)
            val group = mutableListOf<RecognizedSlot>()
            while (queue.isNotEmpty()) {
                val cur = queue.removeFirst()
                val a = slots[cur]
                group.add(a)
                for (j in 0 until n) {
                    if (visited[j]) continue
                    val b = slots[j]
                    val nearX = (a.x - gap) <= (b.x + b.w) && (b.x - gap) <= (a.x + a.w)
                    val nearY = (a.y - gap) <= (b.y + b.h) && (b.y - gap) <= (a.y + a.h)
                    if (nearX && nearY) {
                        visited[j] = true
                        queue.add(j)
                    }
                }
            }
            clusters.add(group)
        }
        return clusters
    }

    private fun syncHitTargets(slots: List<RecognizedSlot>) {
        val clusters = clusterSlots(slots).take(6)
        val pad = dp(6f)
        for (i in clusters.indices) {
            val grp = clusters[i]
            val holder = if (i < hitPool.size) {
                hitPool[i]
            } else {
                val lp = WindowManager.LayoutParams(
                    1,
                    1,
                    overlayWindowType(),
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                        WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                    PixelFormat.TRANSLUCENT,
                ).apply {
                    gravity = Gravity.TOP or Gravity.START
                    applyCutoutMode(this)
                }
                val v = HitClusterView(context) { tapped -> showDetailPopup(tapped) }
                val h = HitClusterHolder(v, lp)
                hitPool.add(h)
                h
            }

            var minX = Int.MAX_VALUE
            var minY = Int.MAX_VALUE
            var maxX = 0
            var maxY = 0
            for (s in grp) {
                if (s.x < minX) minX = s.x
                if (s.y < minY) minY = s.y
                if (s.x + s.w > maxX) maxX = s.x + s.w
                if (s.y + s.h > maxY) maxY = s.y + s.h
            }
            val nx = max(0, minX - pad)
            val ny = max(0, minY - pad)
            val nw = min(metrics.widthPx - nx, max(dp(28f), (maxX - minX) + pad * 2))
            val nh = min(metrics.heightPx - ny, max(dp(28f), (maxY - minY) + pad * 2))

            holder.view.originX = nx
            holder.view.originY = ny
            holder.view.slots = grp

            val lp = holder.params
            val moved = !holder.attached ||
                abs(lp.x - nx) > 4 || abs(lp.y - ny) > 4 ||
                abs(lp.width - nw) > 4 || abs(lp.height - nh) > 4
            if (moved) {
                lp.x = nx
                lp.y = ny
                lp.width = nw
                lp.height = nh
                try {
                    if (!holder.attached) {
                        wm.addView(holder.view, lp)
                        holder.attached = true
                    } else {
                        wm.updateViewLayout(holder.view, lp)
                    }
                } catch (e: Throwable) {
                    Log.e("BaikeOverlay", "HitCluster add/update failed: ${e.message}")
                }
            }
        }
        // Detach unused cluster windows cleanly
        for (i in clusters.size until hitPool.size) {
            val h = hitPool[i]
            h.view.slots = emptyList()
            if (h.attached) {
                try { wm.removeView(h.view) } catch (_: Throwable) {}
                h.attached = false
            }
        }
    }

    fun destroy() {
        dismissDetailPopup()
        dismissDrawer()
        syncHitTargets(emptyList())
        hitPool.clear()
        boxesView?.let { try { wm.removeView(it) } catch (_: Throwable) {} }
        bubbleView?.let { try { wm.removeView(it) } catch (_: Throwable) {} }
        boxesView = null
        bubbleView = null
    }

    private fun attachBoxesView() {
        if (boxesView != null) return
        val view = OverlayBoxesView(context) { _ -> }
        view.tapModeHighlight = false
        val flags = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS
        val lp = WindowManager.LayoutParams(
            metrics.widthPx,
            metrics.heightPx,
            overlayWindowType(),
            flags,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = 0
            y = 0
            applyCutoutMode(this)
        }
        wm.addView(view, lp)
        boxesView = view
        boxesParams = lp
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun attachBubbleView() {
        if (bubbleView != null) return
        val pill = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12f), dp(7.5f), dp(12f), dp(7.5f))
            alpha = 0.90f
            elevation = dp(4f).toFloat()
            background = GradientDrawable().apply {
                setColor(Color.argb(240, 255, 255, 255))
                cornerRadius = dp(20f).toFloat()
                setStroke(maxOf(1, dp(0.8f)), Color.parseColor("#D8D8DF"))
            }
        }
        val dot = View(context).apply {
            layoutParams = LinearLayout.LayoutParams(dp(8f), dp(8f)).apply {
                marginEnd = dp(6f)
            }
            background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(Color.parseColor("#007AFF"))
            }
        }
        val label = TextView(context).apply {
            text = "观赛 · 待机"
            setTextColor(Color.parseColor("#1C1C1E"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            typeface = Typeface.DEFAULT_BOLD
        }
        pill.addView(dot)
        pill.addView(label)

        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = metrics.safeLeft + dp(10f)
            y = metrics.safeTop + dp(72f)
            applyCutoutMode(this)
        }

        var downRawX = 0f
        var downRawY = 0f
        var startX = 0
        var startY = 0
        var moved = false

        pill.setOnTouchListener { v, ev ->
            when (ev.action) {
                MotionEvent.ACTION_DOWN -> {
                    v.alpha = 1.0f
                    downRawX = ev.rawX
                    downRawY = ev.rawY
                    startX = lp.x
                    startY = lp.y
                    moved = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (ev.rawX - downRawX).toInt()
                    val dy = (ev.rawY - downRawY).toInt()
                    if (abs(dx) > dp(4f) || abs(dy) > dp(4f)) moved = true
                    lp.x = (startX + dx).coerceIn(metrics.safeLeft, max(0, metrics.widthPx - v.width - metrics.safeRight))
                    lp.y = (startY + dy).coerceIn(metrics.safeTop, max(0, metrics.heightPx - v.height - metrics.safeBottom))
                    try { wm.updateViewLayout(v, lp) } catch (_: Throwable) {}
                    true
                }
                MotionEvent.ACTION_UP -> {
                    v.alpha = 0.90f
                    if (!moved) {
                        toggleDrawer()
                    } else {
                        // Snap neatly to left or right edge so the video center stays unobstructed!
                        val mid = metrics.widthPx / 2
                        lp.x = if (lp.x + v.width / 2 < mid) {
                            metrics.safeLeft + dp(8f)
                        } else {
                            max(dp(8f), metrics.widthPx - v.width - metrics.safeRight - dp(8f))
                        }
                        try { wm.updateViewLayout(v, lp) } catch (_: Throwable) {}
                    }
                    true
                }
                else -> false
            }
        }

        wm.addView(pill, lp)
        bubbleView = pill
        bubbleText = label
        bubbleParams = lp
    }

    private fun toggleDrawer() {
        if (drawerView != null) {
            dismissDrawer()
        } else {
            showDrawer()
        }
    }

    private fun dismissDrawer() {
        drawerView?.let {
            try { wm.removeView(it) } catch (_: Throwable) {}
            drawerView = null
            onPopupVisibilityChanged(detailView != null)
            if (detailView == null && tapBoxMode && showBoxes && lastResult?.active == true) {
                syncHitTargets(lastResult!!.slots)
            }
        }
    }

    private fun dismissDetailPopup() {
        detailView?.let {
            try { wm.removeView(it) } catch (_: Throwable) {}
            detailView = null
            onPopupVisibilityChanged(drawerView != null)
            if (drawerView == null && tapBoxMode && showBoxes && lastResult?.active == true) {
                syncHitTargets(lastResult!!.slots)
            }
        }
    }

    private fun makeChip(
        text: String,
        active: Boolean,
        destructive: Boolean = false,
        onClick: () -> Unit,
    ): TextView {
        return TextView(context).apply {
            this.text = text
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setTextColor(
                when {
                    destructive -> Color.parseColor("#FF3B30")
                    active -> Color.WHITE
                    else -> Color.parseColor("#1C1C1E")
                },
            )
            typeface = if (active || destructive) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            setPadding(dp(12f), dp(6.5f), dp(12f), dp(6.5f))
            background = GradientDrawable().apply {
                setColor(
                    when {
                        destructive -> Color.parseColor("#FFF0EF")
                        active -> Color.parseColor("#007AFF")
                        else -> Color.WHITE
                    },
                )
                cornerRadius = dp(15f).toFloat()
                if (!active && !destructive) {
                    setStroke(maxOf(1, dp(0.6f)), Color.parseColor("#E5E5EA"))
                }
            }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(7f) }
            setOnClickListener { onClick() }
        }
    }

    private fun showDrawer() {
        dismissDetailPopup()
        dismissDrawer()
        syncHitTargets(emptyList())
        onPopupVisibilityChanged(true)

        val backdrop = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = if (metrics.isLandscape) Gravity.END or Gravity.CENTER_VERTICAL else Gravity.BOTTOM
            setBackgroundColor(Color.argb(78, 0, 0, 0))
            setPadding(metrics.safeLeft + dp(10f), metrics.safeTop + dp(10f), metrics.safeRight + dp(10f), metrics.safeBottom + dp(10f))
            setOnClickListener { dismissDrawer() }
        }

        val cardW = if (metrics.isLandscape) min(dp(420f), (metrics.widthPx * 0.48f).toInt()) else LinearLayout.LayoutParams.MATCH_PARENT
        val cardH = if (metrics.isLandscape) (metrics.heightPx * 0.88f).toInt() else min(dp(490f), (metrics.heightPx * 0.64f).toInt())

        val card = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(cardW, cardH)
            setPadding(dp(16f), dp(10f), dp(16f), dp(14f))
            elevation = dp(10f).toFloat()
            background = GradientDrawable().apply {
                setColor(Color.argb(248, 242, 242, 247))
                cornerRadius = dp(22f).toFloat()
                setStroke(maxOf(1, dp(0.8f)), Color.parseColor("#DCDCE0"))
            }
            setOnClickListener { /* consume click */ }
        }

        // iOS Sheet Grabber Handle
        card.addView(View(context).apply {
            layoutParams = LinearLayout.LayoutParams(dp(38f), dp(4.5f)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                bottomMargin = dp(10f)
            }
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#C7C7CC"))
                cornerRadius = dp(3f).toFloat()
            }
        })

        val res = lastResult
        val header = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val titleTv = TextView(context).apply {
            val gname = res?.gameName ?: "观赛百科"
            val hero = if (!res?.activeHero.isNullOrEmpty()) " · ${res?.activeHero}" else ""
            text = "$gname$hero"
            setTextColor(Color.parseColor("#000000"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            typeface = Typeface.DEFAULT_BOLD
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        header.addView(titleTv)
        header.addView(makeCloseCircle { dismissDrawer() })
        card.addView(header)

        // Quick Action Row
        val actionScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(10f)
            }
        }
        val actionRow = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        actionRow.addView(makeChip(if (tapBoxMode) "点框查详情: 开" else "点框查详情: 关", tapBoxMode) {
            setTapBoxMode(!tapBoxMode)
            dismissDrawer()
        })
        actionRow.addView(makeChip(if (showBoxes) "识别框: 显示" else "识别框: 隐藏", showBoxes) {
            setShowBoxes(!showBoxes)
            dismissDrawer()
            showDrawer()
        })
        actionRow.addView(makeChip(if (isPaused) "恢复识别" else "暂停识别", isPaused) {
            isPaused = !isPaused
            onTogglePause(isPaused)
            dismissDrawer()
        })
        val autoSw = AppPrefs.isAutoSwitch(context)
        actionRow.addView(makeChip(if (autoSw) "自动切游戏: 开" else "自动切游戏: 关", autoSw) {
            val nv = !autoSw
            AppPrefs.setAutoSwitch(context, nv)
            onToggleAutoSwitch(nv)
            dismissDrawer()
            showDrawer()
        })
        actionRow.addView(makeChip("停止助手", false, destructive = true) {
            dismissDrawer()
            onStopService()
        })
        actionScroll.addView(actionRow)
        card.addView(actionScroll)

        // 7-Game Quick Switch Row
        val gameScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(7f)
                bottomMargin = dp(10f)
            }
        }
        val gameRow = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        val curGid = res?.gameId ?: AppPrefs.getActiveGame(context)
        for ((gid, gname) in AppPrefs.GAMES) {
            gameRow.addView(makeChip(gname.substringBefore(" /"), gid == curGid) {
                AppPrefs.setActiveGame(context, gid)
                onSwitchGame(gid)
                dismissDrawer()
            })
        }
        gameScroll.addView(gameRow)
        card.addView(gameScroll)

        // Live Recognized Slots List
        val listScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
        }
        val listBox = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
        val slots = res?.slots ?: emptyList()
        if (slots.isEmpty()) {
            val emptyTv = TextView(context).apply {
                text = "当前画面未识别到对局内容\n进入任意支持的游戏画面后将自动识别，支持横屏全屏、挖孔屏黑边与竖屏半屏直播。"
                setTextColor(Color.parseColor("#8E8E93"))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f)
                gravity = Gravity.CENTER
                setLineSpacing(dp(3f).toFloat(), 1.0f)
                setPadding(dp(12f), dp(28f), dp(12f), dp(28f))
                background = GradientDrawable().apply {
                    setColor(Color.WHITE)
                    cornerRadius = dp(14f).toFloat()
                }
            }
            listBox.addView(emptyTv)
        } else {
            for (slot in slots) {
                val row = LinearLayout(context).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
                    layoutParams = LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT,
                    ).apply { bottomMargin = dp(7f) }
                    background = GradientDrawable().apply {
                        setColor(Color.WHITE)
                        cornerRadius = dp(14f).toFloat()
                        setStroke(maxOf(1, dp(0.5f)), Color.parseColor("#E5E5EA"))
                    }
                    setOnClickListener {
                        dismissDrawer()
                        showDetailPopup(slot)
                    }
                }
                if (slot.iconPath.isNotEmpty() && File(slot.iconPath).exists()) {
                    val iv = ImageView(context).apply {
                        layoutParams = LinearLayout.LayoutParams(dp(38f), dp(38f)).apply { marginEnd = dp(11f) }
                        scaleType = ImageView.ScaleType.CENTER_CROP
                        clipRounded(this, 9f)
                        BitmapFactory.decodeFile(slot.iconPath)?.let { setImageBitmap(it) }
                    }
                    row.addView(iv)
                }
                val textCol = LinearLayout(context).apply {
                    orientation = LinearLayout.VERTICAL
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                }
                textCol.addView(TextView(context).apply {
                    text = "${slot.title}  ·  ${slot.label}"
                    setTextColor(Color.parseColor("#1C1C1E"))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                    typeface = Typeface.DEFAULT_BOLD
                    maxLines = 1
                })
                val subLine = slot.badge.ifEmpty { slot.summary.replace("\n", " ") }
                if (subLine.isNotEmpty()) {
                    textCol.addView(TextView(context).apply {
                        text = subLine
                        setTextColor(Color.parseColor("#6E6E73"))
                        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                        setPadding(0, dp(2f), 0, 0)
                        maxLines = 2
                    })
                }
                row.addView(textCol)
                row.addView(TextView(context).apply {
                    text = "›"
                    setTextColor(Color.parseColor("#C7C7CC"))
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f)
                    setPadding(dp(6f), 0, 0, 0)
                })
                listBox.addView(row)
            }
        }
        listScroll.addView(listBox)
        card.addView(listScroll)

        backdrop.addView(card)
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            applyCutoutMode(this)
        }
        wm.addView(backdrop, lp)
        drawerView = backdrop
    }

    private fun showDetailPopup(slot: RecognizedSlot) {
        dismissDetailPopup()
        syncHitTargets(emptyList())
        onPopupVisibilityChanged(true)

        val backdrop = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            setBackgroundColor(Color.argb(82, 0, 0, 0))
            setPadding(metrics.safeLeft + dp(18f), metrics.safeTop + dp(18f), metrics.safeRight + dp(18f), metrics.safeBottom + dp(18f))
            setOnClickListener { dismissDetailPopup() }
        }

        val maxW = min(dp(420f), (metrics.widthPx * 0.88f).toInt())
        val maxH = (metrics.heightPx * 0.78f).toInt()
        val card = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(maxW, LinearLayout.LayoutParams.WRAP_CONTENT)
            setPadding(dp(18f), dp(16f), dp(18f), dp(14f))
            elevation = dp(12f).toFloat()
            background = GradientDrawable().apply {
                setColor(Color.argb(252, 255, 255, 255))
                cornerRadius = dp(22f).toFloat()
                setStroke(maxOf(1, dp(0.8f)), Color.parseColor("#E5E5EA"))
            }
            setOnClickListener { /* consume */ }
        }

        val topRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        if (slot.iconPath.isNotEmpty() && File(slot.iconPath).exists()) {
            val iv = ImageView(context).apply {
                layoutParams = LinearLayout.LayoutParams(dp(50f), dp(50f)).apply { marginEnd = dp(12f) }
                scaleType = ImageView.ScaleType.CENTER_CROP
                clipRounded(this, 11f)
                BitmapFactory.decodeFile(slot.iconPath)?.let { setImageBitmap(it) }
            }
            topRow.addView(iv)
        }
        val titleCol = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        titleCol.addView(TextView(context).apply {
            text = slot.title
            setTextColor(Color.parseColor("#000000"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            typeface = Typeface.DEFAULT_BOLD
        })
        val meta = listOf(slot.label, slot.badge, slot.subtitle).filter { it.isNotBlank() }.joinToString(" · ")
        if (meta.isNotEmpty()) {
            titleCol.addView(TextView(context).apply {
                text = meta
                setTextColor(Color.parseColor("#007AFF"))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                setPadding(0, dp(3f), 0, 0)
            })
        }
        topRow.addView(titleCol)
        topRow.addView(makeCloseCircle { dismissDetailPopup() })
        card.addView(topRow)

        // Hairline iOS Divider
        card.addView(View(context).apply {
            setBackgroundColor(Color.parseColor("#E5E5EA"))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, maxOf(1, dp(0.6f))).apply {
                topMargin = dp(12f)
            }
        })

        val bodyScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                min(maxH - dp(116f), LinearLayout.LayoutParams.WRAP_CONTENT),
            ).apply { topMargin = dp(12f) }
        }
        val bodyCol = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
        if (slot.summary.isNotBlank()) {
            bodyCol.addView(TextView(context).apply {
                text = slot.summary
                setTextColor(Color.parseColor("#1C1C1E"))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
                setLineSpacing(dp(3.5f).toFloat(), 1.0f)
            })
        }
        if (slot.details.isNotBlank()) {
            bodyCol.addView(TextView(context).apply {
                text = slot.details
                setTextColor(Color.parseColor("#48484A"))
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                setLineSpacing(dp(3f).toFloat(), 1.0f)
                setPadding(0, dp(10f), 0, 0)
            })
        }
        bodyScroll.addView(bodyCol)
        card.addView(bodyScroll)

        card.addView(TextView(context).apply {
            text = "观赛百科助手 · 匹配度 ${(slot.confidence * 100).toInt()}%  ·  点空白处关闭"
            setTextColor(Color.parseColor("#8E8E93"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            gravity = Gravity.END
            setPadding(0, dp(10f), 0, 0)
        })

        backdrop.addView(card)
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            overlayWindowType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            applyCutoutMode(this)
        }
        wm.addView(backdrop, lp)
        detailView = backdrop
    }

    /**
     * Full-screen overlay canvas drawing crisp OUTER corner brackets (2dp outside icon interior so
     * MediaProjection never sees polluted inner pixels -> ZERO flicker and ZERO self-capture interference!).
     */
    private class OverlayBoxesView(
        context: Context,
        private val onTapSlot: (RecognizedSlot?) -> Unit,
    ) : View(context) {
        private var slots: List<RecognizedSlot> = emptyList()
        var tapModeHighlight: Boolean = false

        private val d = context.resources.displayMetrics.density
        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = max(2f, 1.8f * d)
            strokeCap = Paint.Cap.ROUND
        }
        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }
        private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#1C1C1E")
            textSize = 10f * d
            typeface = Typeface.DEFAULT_BOLD
        }
        private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(228, 255, 255, 255)
        }

        fun updateSlots(newSlots: List<RecognizedSlot>) {
            slots = newSlots
            invalidate()
        }

        private fun slotColor(kind: String): Int = when (kind) {
            "item" -> Color.parseColor("#38BDF8")
            "augment" -> Color.parseColor("#C084FC")
            "trait" -> Color.parseColor("#F59E0B")
            "hero" -> Color.parseColor("#34D399")
            else -> Color.parseColor("#FBBF24")
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val pad = 2f * d
            for (s in slots) {
                val col = slotColor(s.kind)
                strokePaint.color = col
                val l = s.x - pad
                val t = s.y - pad
                val r = s.x + s.w + pad
                val b = s.y + s.h + pad

                if (tapModeHighlight) {
                    fillPaint.color = Color.argb(38, Color.red(col), Color.green(col), Color.blue(col))
                    canvas.drawRect(l, t, r, b, fillPaint)
                }

                if (s.shape == "diamond") {
                    val cx = (l + r) * 0.5f
                    val cy = (t + b) * 0.5f
                    val path = Path().apply {
                        moveTo(cx, t)
                        lineTo(r, cy)
                        lineTo(cx, b)
                        lineTo(l, cy)
                        close()
                    }
                    canvas.drawPath(path, strokePaint)
                } else {
                    // Draw crisp outer corner brackets (leaves icon interior 100% clean for CV!)
                    val corner = min(min(s.w, s.h) * 0.28f, 9f * d)
                    // Top-Left
                    canvas.drawLine(l, t + corner, l, t, strokePaint)
                    canvas.drawLine(l, t, l + corner, t, strokePaint)
                    // Top-Right
                    canvas.drawLine(r - corner, t, r, t, strokePaint)
                    canvas.drawLine(r, t, r, t + corner, strokePaint)
                    // Bottom-Left
                    canvas.drawLine(l, b - corner, l, b, strokePaint)
                    canvas.drawLine(l, b, l + corner, b, strokePaint)
                    // Bottom-Right
                    canvas.drawLine(r - corner, b, r, b, strokePaint)
                    canvas.drawLine(r, b, r, b - corner, strokePaint)
                }

                // Compact label tag only for larger slots so small icons never clutter
                if (s.w >= 26 * d || s.kind in listOf("trait", "augment")) {
                    val tag = s.title.take(5)
                    val tw = textPaint.measureText(tag)
                    val th = textPaint.textSize
                    val tx = l
                    val ty = max(th + 4f, t - 3f * d)
                    val bgRect = RectF(tx - 2f * d, ty - th, tx + tw + 3f * d, ty + 2f * d)
                    canvas.drawRoundRect(bgRect, 3f * d, 3f * d, bgPaint)
                    canvas.drawText(tag, tx, ty, textPaint)
                }
            }
        }

        @SuppressLint("ClickableViewAccessibility")
        override fun onTouchEvent(event: MotionEvent): Boolean {
            if (!tapModeHighlight) return false
            if (event.action == MotionEvent.ACTION_UP) {
                val hit = slots.firstOrNull { it.containsPoint(event.x, event.y, pad = 14f * d) }
                onTapSlot(hit)
                return true
            }
            return true
        }
    }
}
