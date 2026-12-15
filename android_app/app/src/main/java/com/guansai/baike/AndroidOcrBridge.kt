package com.guansai.baike

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.chinese.ChineseTextRecognizerOptions
import java.util.concurrent.TimeUnit
import kotlin.math.max

/**
 * Offline on-device Chinese/English OCR bridge using Google ML Kit.
 * Automatically upscales small HUD text crops (>= 72px tall) and adds a clean quiet border
 * so ML Kit reliably reads TFT/JCC trait names, DBD survivor names, and Valorant weapon labels!
 */
object AndroidOcrBridge {
    private val recognizer by lazy {
        TextRecognition.getClient(ChineseTextRecognizerOptions.Builder().build())
    }

    @JvmStatic
    fun recognizePng(pngBytes: ByteArray, langTag: String): String {
        var rawBmp: Bitmap? = null
        var scaledBmp: Bitmap? = null
        var paddedBmp: Bitmap? = null
        return try {
            if (pngBytes.isEmpty()) return ""
            rawBmp = BitmapFactory.decodeByteArray(pngBytes, 0, pngBytes.size) ?: return ""
            val rw = rawBmp.width
            val rh = rawBmp.height
            if (rw <= 2 || rh <= 2) return ""

            // ML Kit Chinese OCR drops glyphs if height < 48px or text touches bitmap edges -> upscale + pad!
            val scale = max(1.0f, max(72f / rh.toFloat(), 140f / rw.toFloat())).coerceAtMost(4.0f)
            val tw = max(36, (rw * scale).toInt())
            val th = max(36, (rh * scale).toInt())
            scaledBmp = if (scale > 1.05f) {
                Bitmap.createScaledBitmap(rawBmp, tw, th, true)
            } else {
                rawBmp
            }
            val pad = 16
            // Sample corner pixel to match background polarity (white-on-black vs black-on-white)
            val cornerCol = scaledBmp.getPixel(0, 0)
            val lum = (Color.red(cornerCol) + Color.green(cornerCol) + Color.blue(cornerCol)) / 3
            val borderCol = if (lum > 128) Color.WHITE else Color.BLACK
            paddedBmp = Bitmap.createBitmap(tw + pad * 2, th + pad * 2, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(paddedBmp)
            canvas.drawColor(borderCol)
            canvas.drawBitmap(scaledBmp, pad.toFloat(), pad.toFloat(), null)

            val image = InputImage.fromBitmap(paddedBmp, 0)
            val result = Tasks.await(recognizer.process(image), 1200, TimeUnit.MILLISECONDS)
            result?.text?.replace("\\s+".toRegex(), "") ?: ""
        } catch (_: Throwable) {
            ""
        } finally {
            if (paddedBmp != null && !paddedBmp.isRecycled) paddedBmp.recycle()
            if (scaledBmp != null && scaledBmp !== rawBmp && !scaledBmp.isRecycled) scaledBmp.recycle()
            if (rawBmp != null && !rawBmp.isRecycled) rawBmp.recycle()
        }
    }
}
