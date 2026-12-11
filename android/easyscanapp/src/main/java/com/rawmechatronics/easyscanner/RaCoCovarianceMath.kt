package com.rawmechatronics.easyscanner

import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Analytical 2x2 symmetric covariance eigendecomposition for cvg/RaCo uncertainty ellipses.
 * Given `[[sxx, sxy], [sxy, syy]]` in pixel^2, returns `(sigmaMajorPx, sigmaMinorPx, angleDeg)`
 * where `angleDeg` is the orientation of the major axis in degrees for `Canvas.rotate`.
 */
internal object RaCoCovarianceMath {
    data class Ellipse(
        val sigmaMajorPx: Float,
        val sigmaMinorPx: Float,
        val angleDeg: Float,
    )

    fun decompose(sxx: Float, sxy: Float, syy: Float): Ellipse {
        val a = if (sxx.isFinite() && sxx > 0f) sxx.toDouble() else 0.0
        val b = if (sxy.isFinite()) sxy.toDouble() else 0.0
        val d = if (syy.isFinite() && syy > 0f) syy.toDouble() else 0.0
        val trace = a + d
        val diff = a - d
        val disc = sqrt(diff * diff + 4.0 * b * b)
        val lamMax = ((trace + disc) * 0.5).coerceAtLeast(0.0)
        val lamMin = ((trace - disc) * 0.5).coerceAtLeast(0.0)
        val angleRad = 0.5 * atan2(2.0 * b, diff)
        return Ellipse(
            sigmaMajorPx = sqrt(lamMax).toFloat(),
            sigmaMinorPx = sqrt(lamMin).toFloat(),
            angleDeg = Math.toDegrees(angleRad).toFloat(),
        )
    }

    /** Median RMS pixel standard deviation `sqrt(0.5 * (sxx + syy))` across packed `[sxx, sxy, syy, ...]`. */
    fun medianRmsSigmaPx(covs: FloatArray?, count: Int): Double {
        if (covs == null || count <= 0) return 0.0
        val n = minOf(count, covs.size / 3)
        if (n <= 0) return 0.0
        val vals = DoubleArray(n)
        for (i in 0 until n) {
            val sxx = covs[i * 3].toDouble().coerceAtLeast(0.0)
            val syy = covs[i * 3 + 2].toDouble().coerceAtLeast(0.0)
            vals[i] = sqrt(0.5 * (sxx + syy))
        }
        vals.sort()
        return if (n % 2 == 1) vals[n / 2] else 0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}
