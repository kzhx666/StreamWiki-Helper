package com.guansai.baike

import android.content.Context
import android.content.SharedPreferences
import android.os.Build
import android.util.DisplayMetrics
import android.view.WindowManager
import org.json.JSONObject
import kotlin.math.max
import kotlin.math.min

data class ScreenMetricsInfo(
    val widthPx: Int,
    val heightPx: Int,
    val density: Float,
    val densityDpi: Int,
    val safeLeft: Int,
    val safeTop: Int,
    val safeRight: Int,
    val safeBottom: Int,
) {
    val isLandscape: Boolean get() = widthPx >= heightPx
    val aspectLabel: String
        get() {
            val lg = max(widthPx, heightPx).toFloat()
            val sm = max(1, min(widthPx, heightPx)).toFloat()
            val ratio = lg / sm
            return String.format("%.2f:1 (%s)", ratio, if (isLandscape) "横屏" else "竖屏")
        }
}

data class RecognizedSlot(
    val id: String,
    val kind: String,
    val label: String,
    val shape: String,
    val x: Int,
    val y: Int,
    val w: Int,
    val h: Int,
    val confidence: Float,
    val title: String,
    val subtitle: String,
    val badge: String,
    val summary: String,
    val details: String,
    val iconPath: String,
) {
    fun containsPoint(px: Float, py: Float, pad: Float = 10f): Boolean {
        return px >= (x - pad) && px <= (x + w + pad) && py >= (y - pad) && py <= (y + h + pad)
    }
}

data class FrameResult(
    val active: Boolean,
    val held: Boolean,
    val gameId: String,
    val gameName: String,
    val source: String,
    val autoSwitched: String,
    val activeHero: String,
    val orientation: String,
    val ms: Int,
    val slots: List<RecognizedSlot>,
) {
    companion object {
        fun fromJson(raw: String): FrameResult {
            return try {
                val obj = JSONObject(raw)
                val arr = obj.optJSONArray("slots")
                val list = mutableListOf<RecognizedSlot>()
                if (arr != null) {
                    for (i in 0 until arr.length()) {
                        val s = arr.optJSONObject(i) ?: continue
                        list.add(
                            RecognizedSlot(
                                id = s.optString("id"),
                                kind = s.optString("kind"),
                                label = s.optString("label"),
                                shape = s.optString("shape", "rect"),
                                x = s.optInt("x"),
                                y = s.optInt("y"),
                                w = s.optInt("w"),
                                h = s.optInt("h"),
                                confidence = s.optDouble("confidence", 0.0).toFloat(),
                                title = s.optString("title"),
                                subtitle = s.optString("subtitle"),
                                badge = s.optString("badge"),
                                summary = s.optString("summary"),
                                details = s.optString("details"),
                                iconPath = s.optString("icon_path"),
                            )
                        )
                    }
                }
                FrameResult(
                    active = obj.optBoolean("active", false),
                    held = obj.optBoolean("held", false),
                    gameId = obj.optString("game_id", "dota2"),
                    gameName = obj.optString("game_name", "DOTA 2"),
                    source = obj.optString("source", ""),
                    autoSwitched = obj.optString("auto_switched", ""),
                    activeHero = obj.optString("active_hero", ""),
                    orientation = obj.optString("orientation", "landscape"),
                    ms = obj.optInt("ms", 0),
                    slots = list,
                )
            } catch (_: Throwable) {
                FrameResult(false, false, "dota2", "DOTA 2", "", "", "", "landscape", 0, emptyList())
            }
        }
    }
}

object ScreenUtils {
    /**
     * Accurately reads FULL physical screen pixels (including status bar, nav bar & display cutout)
     * across Android 8..16, foldables, tablets, and punch-hole phones!
     */
    fun readRealScreenMetrics(context: Context): ScreenMetricsInfo {
        val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val dm = context.resources.displayMetrics
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val metrics = wm.currentWindowMetrics
            val bounds = metrics.bounds
            val cutout = metrics.windowInsets.displayCutout
            return ScreenMetricsInfo(
                widthPx = bounds.width(),
                heightPx = bounds.height(),
                density = dm.density,
                densityDpi = dm.densityDpi,
                safeLeft = cutout?.safeInsetLeft ?: 0,
                safeTop = cutout?.safeInsetTop ?: 0,
                safeRight = cutout?.safeInsetRight ?: 0,
                safeBottom = cutout?.safeInsetBottom ?: 0,
            )
        } else {
            val realDm = DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(realDm)
            return ScreenMetricsInfo(
                widthPx = realDm.widthPixels,
                heightPx = realDm.heightPixels,
                density = realDm.density,
                densityDpi = realDm.densityDpi,
                safeLeft = 0,
                safeTop = 0,
                safeRight = 0,
                safeBottom = 0,
            )
        }
    }
}

object AppPrefs {
    private const val PREF_NAME = "guansai_mobile_prefs"

    val GAMES = listOf(
        "dota2" to "DOTA 2",
        "lol" to "英雄联盟 / 大乱斗",
        "tft" to "云顶之弈",
        "jcc" to "金铲铲之战",
        "dbd" to "黎明杀机",
        "valorant" to "无畏契约",
        "hearthstone" to "炉石传说",
    )

    private fun sp(ctx: Context): SharedPreferences =
        ctx.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)

    fun getActiveGame(ctx: Context): String = sp(ctx).getString("active_game", "dota2") ?: "dota2"
    fun setActiveGame(ctx: Context, gid: String) = sp(ctx).edit().putString("active_game", gid).apply()

    fun isAutoSwitch(ctx: Context): Boolean = sp(ctx).getBoolean("auto_switch", true)
    fun setAutoSwitch(ctx: Context, v: Boolean) = sp(ctx).edit().putBoolean("auto_switch", v).apply()

    fun isShowBoxes(ctx: Context): Boolean = sp(ctx).getBoolean("show_boxes", true)
    fun setShowBoxes(ctx: Context, v: Boolean) = sp(ctx).edit().putBoolean("show_boxes", v).apply()

    fun isTapBoxMode(ctx: Context): Boolean = sp(ctx).getBoolean("direct_tap_v2", true)
    fun setTapBoxMode(ctx: Context, v: Boolean) = sp(ctx).edit().putBoolean("direct_tap_v2", v).apply()

    fun getIntervalMs(ctx: Context): Long = sp(ctx).getLong("interval_ms", 450L)
    fun setIntervalMs(ctx: Context, ms: Long) = sp(ctx).edit().putLong("interval_ms", ms).apply()

    fun isAutoUpdate(ctx: Context): Boolean = sp(ctx).getBoolean("auto_update_v1", true)
    fun setAutoUpdate(ctx: Context, v: Boolean) = sp(ctx).edit().putBoolean("auto_update_v1", v).apply()
}
