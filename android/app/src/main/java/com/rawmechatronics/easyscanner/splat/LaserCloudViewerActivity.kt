package com.rawmechatronics.easyscanner.splat

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.widget.FrameLayout
import android.widget.TextView
import com.rawmechatronics.easyscanner.CloudView
import com.rawmechatronics.easyscanner.PlyCloud
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Native OpenGL viewer for laser point clouds and `.splat` exports using EasyScanner's `CloudView`.
 */
class LaserCloudViewerActivity : Activity() {

    private var cloudView: CloudView? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val rawPath = intent.getStringExtra(EXTRA_PATH)
        val name = intent.getStringExtra(EXTRA_FILE)
        val file = when {
            !rawPath.isNullOrBlank() -> File(rawPath).takeIf { SplatLibrary.isInsideAppStorage(this, it) }
            !name.isNullOrBlank() -> File(SplatLibrary.directory(this), name)
            else -> null
        } ?: run { finish(); return }
        val label = intent.getStringExtra(EXTRA_TITLE) ?: file.name
        val root = FrameLayout(this)
        val view = CloudView(this)
        cloudView = view
        root.addView(view, FrameLayout.LayoutParams(-1, -1))
        val bar = TextView(this).apply {
            setTextColor(Color.WHITE)
            setBackgroundColor(0xCC000000.toInt())
            textSize = 13f
            setPadding(24, 24, 24, 24)
            text = "$label - loading"
        }
        root.addView(bar, FrameLayout.LayoutParams(-1, -2, android.view.Gravity.TOP))
        setContentView(root)
        Thread {
            val cloud = try { load(file) } catch (_: Exception) { null }
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                if (cloud == null) {
                    bar.text = "$label - could not read"
                } else {
                    bar.text = "$label - ${cloud.count} points - double-tap to reframe"
                    view.show(cloud)
                }
            }
        }.start()
    }

    override fun onResume() {
        super.onResume()
        cloudView?.onResume()
    }

    override fun onPause() {
        cloudView?.onPause()
        super.onPause()
    }

    private fun load(file: File): PlyCloud? = when (file.extension.lowercase()) {
        "ply" -> PlyCloud.read(file, MAX_POINTS)
        "splat" -> readSplat(file)
        else -> null
    }

    /** 32-byte .splat rows: position xyz float, scale xyz, RGBA bytes, quaternion wxyz. */
    private fun readSplat(file: File): PlyCloud? {
        val bytes = file.readBytes()
        if (bytes.size < 32) return null
        val n = bytes.size / 32
        val stride = if (n <= MAX_POINTS) 1 else ((n.toLong() + MAX_POINTS.toLong() - 1L) / MAX_POINTS.toLong()).toInt().coerceAtLeast(1)
        val keep = ((n.toLong() + stride.toLong() - 1L) / stride.toLong()).toInt()
        val xyz = FloatArray(keep * 3)
        val rgb = ByteArray(keep * 3)
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        var k = 0
        var i = 0
        while (i < n && k < keep) {
            val o = i * 32
            val x = bb.getFloat(o); val y = bb.getFloat(o + 4); val z = bb.getFloat(o + 8)
            // .splat is right-handed COLMAP Y-down; CloudView is right-handed Z-up:
            // exact det = +1 inverse (sx, +sz, -sy).
            xyz[k * 3] = x
            xyz[k * 3 + 1] = z
            xyz[k * 3 + 2] = -y
            rgb[k * 3] = bytes[o + 24]
            rgb[k * 3 + 1] = bytes[o + 25]
            rgb[k * 3 + 2] = bytes[o + 26]
            k++
            i += stride
        }
        return PlyCloud(xyz.copyOf(k * 3), rgb.copyOf(k * 3), n)
    }

    companion object {
        const val EXTRA_FILE = "file"
        const val EXTRA_PATH = "path"
        const val EXTRA_TITLE = "title"
        private const val MAX_POINTS = 400_000
    }
}
