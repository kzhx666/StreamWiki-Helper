package com.guansai.baike

import android.content.Context
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.util.zip.ZipInputStream

/**
 * Extracts `assets/data_bundle.zip` once into writable `context.filesDir/data`.
 * Skips extraction on subsequent launches when `bundle_version.txt` matches.
 */
object DataBundleExtractor {
    private const val BUNDLE_ASSET = "data_bundle.zip"
    private const val EXPECTED_VERSION = "2026.12.14.1"

    fun getDataDir(context: Context): File = File(context.filesDir, "data")

    fun isExtracted(context: Context): Boolean {
        val verFile = File(getDataDir(context), "bundle_version.txt")
        if (!verFile.exists()) return false
        return try {
            verFile.readText().trim() == EXPECTED_VERSION
        } catch (_: Throwable) {
            false
        }
    }

    fun ensureExtracted(context: Context, onProgress: (Int, String) -> Unit = { _, _ -> }): File {
        val outDir = getDataDir(context)
        if (isExtracted(context)) {
            onProgress(100, "本地 7 款游戏词库已就绪")
            return outDir
        }
        outDir.mkdirs()
        onProgress(5, "首次启动：正在解压 7 款游戏离线词库与图标...")

        val totalEntriesApprox = 21200
        var count = 0
        val buf = ByteArray(65536)

        context.assets.open(BUNDLE_ASSET).use { rawIn ->
            ZipInputStream(BufferedInputStream(rawIn, 65536)).use { zis ->
                var entry = zis.nextEntry
                while (entry != null) {
                    val outFile = File(outDir, entry.name)
                    if (entry.isDirectory) {
                        outFile.mkdirs()
                    } else {
                        outFile.parentFile?.mkdirs()
                        FileOutputStream(outFile).use { fos ->
                            while (true) {
                                val r = zis.read(buf)
                                if (r <= 0) break
                                fos.write(buf, 0, r)
                            }
                        }
                    }
                    count++
                    if (count % 400 == 0) {
                        val pct = (5 + (count * 92 / totalEntriesApprox)).coerceIn(5, 97)
                        onProgress(pct, "正在解压离线词库 ($pct%)...")
                    }
                    zis.closeEntry()
                    entry = zis.nextEntry
                }
            }
        }
        onProgress(100, "7 款游戏离线词库解压完成")
        return outDir
    }
}
