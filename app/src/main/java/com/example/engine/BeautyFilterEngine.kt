package com.example.engine

import android.graphics.Bitmap
import com.example.data.model.BeautySettings
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * On-device high-resolution "Real Skin" portrait retouching engine matching the real-time
 * GPU shader (`BeautyGlShader`) so saved photos look like **authentic healthy human skin**
 * rather than a blurry camera filter.
 *
 * Techniques:
 * 1. **Chroma-vs-Luma Frequency Separation**: Evens out blotchy color stronger than luminance
 *    so natural 3D facial contours, cheekbones, & nose bridge stay realistic.
 * 2. **Natural Micro-Pore Retention**: Preserves subtle clamped high-frequency pore grain
 *    (`srcLuma - blurLuma`) so skin stays believable up close.
 * 3. **Local Redness Tamer**: Gently calms reddish acne/irritation spikes vs neighbors.
 * 4. **Midtone Bell Radiance**: Lifts tired dull midtones while keeping shadows & highlights real.
 * 5. **Subtle Organic Micro-Grain**: Prevents flat waxy banding on smoothed skin areas.
 */
object BeautyFilterEngine {

    fun applyBeauty(
        source: Bitmap,
        settings: BeautySettings,
        maxDimension: Int = 1920,
    ): Bitmap {
        if (!settings.isEnabled) return source

        val working = scaleDownIfNeeded(source, maxDimension)
        val width = working.width
        val height = working.height
        val count = width * height
        if (count == 0) return working

        val srcPixels = IntArray(count)
        working.getPixels(srcPixels, 0, width, 0, 0, width, height)

        val smooth = settings.smoothLevel.coerceIn(0f, 1f)
        val brighten = settings.brightenLevel.coerceIn(0f, 1f)
        val warmth = settings.warmthLevel.coerceIn(0f, 1f)
        val deShine = settings.deShineLevel.coerceIn(0f, 1f)
        val clarity = settings.clarityLevel.coerceIn(0f, 1f)
        val temperature = settings.temperature.coerceIn(-1f, 1f)

        // Precompute Gaussian bilateral range lookup indexed by integer RGB Euclidean distance
        val sigma = (0.068f + smooth * 0.082f) * 255f
        val twoSigmaSq = 2f * sigma * sigma
        val rangeWeightLut = FloatArray(443) { dist ->
            exp(-(dist * dist) / twoSigmaSq)
        }

        val warmR = warmth * 8.2f
        val warmG = warmth * 2.6f
        val warmB = -(warmth * 2.8f)

        val tempR = temperature * 14.0f
        val tempG = temperature * 2.5f
        val tempB = -(temperature * 15.8f)

        val poreKeep = 0.30f + (1f - smooth) * 0.25f
        val grainStrength = 2.55f * smooth // ~0.010 in 0..1 scale

        val luma = IntArray(count)
        val skinMask = FloatArray(count)

        for (i in 0 until count) {
            val px = srcPixels[i]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            val y = (77 * r + 150 * g + 29 * b) ushr 8
            luma[i] = y
            skinMask[i] = computeSkinMask(r, g, b, y)
        }

        val blurPixels = if (smooth > 0.01f || clarity > 0.01f) {
            val minDim = min(width, height)
            val radius = (minDim * (0.007f + smooth * 0.015f)).toInt().coerceIn(3, 22)
            val temp = IntArray(count)
            val pass1 = boxBlurSeparable(srcPixels, temp, width, height, radius)
            boxBlurSeparable(pass1, temp, width, height, (radius * 0.7f).toInt().coerceAtLeast(2))
        } else {
            null
        }

        val outPixels = IntArray(count)
        val applyTemp = abs(temperature) > 0.01f
        val applyClarity = clarity > 0.01f
        val clarityGain = clarity * 0.62f
        val applyContrast = brighten > 0.10f || smooth > 0.30f
        val contrastFactor = 1f + brighten * 0.04f + smooth * 0.03f

        for (i in 0 until count) {
            val px = srcPixels[i]
            val a = px and 0xFF000000.toInt()
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF

            val mask = skinMask[i]
            val srcY = luma[i].toFloat()

            var outR = r.toFloat()
            var outG = g.toFloat()
            var outB = b.toFloat()

            if (blurPixels != null) {
                val bp = blurPixels[i]
                val br = ((bp ushr 16) and 0xFF).toFloat()
                val bg = ((bp ushr 8) and 0xFF).toFloat()
                val bb = (bp and 0xFF).toFloat()
                val dr = r - br
                val dg = g - bg
                val db = b - bb
                val blurY = 0.299f * br + 0.587f * bg + 0.114f * bb

                if (smooth > 0.01f && mask > 0.01f) {
                    val dist = sqrt(dr * dr + dg * dg + db * db).toInt().coerceIn(0, 442)
                    val rangeW = rangeWeightLut[dist]
                    val contourGuard = smoothstep(36f, 77f, srcY)
                    val baseW = mask * rangeW * (0.45f + 0.55f * contourGuard)

                    // 1) Stronger chroma evening (natural even skin tone without waxiness)
                    val chromaMix = (baseW * smooth * 0.80f).coerceIn(0f, 0.82f)
                    val evenCr = (r - srcY) * (1f - chromaMix) + (br - blurY) * chromaMix
                    val evenCg = (g - srcY) * (1f - chromaMix) + (bg - blurY) * chromaMix
                    val evenCb = (b - srcY) * (1f - chromaMix) + (bb - blurY) * chromaMix

                    // 2) Gentler luma smoothing + subtle natural pore retention
                    val lumaMix = (baseW * smooth * 0.52f).coerceIn(0f, 0.58f)
                    val evenY = srcY * (1f - lumaMix) + blurY * lumaMix
                    val microPore = (srcY - blurY).coerceIn(-5.6f, 5.6f) * poreKeep * baseW

                    val finalY = evenY + microPore
                    outR = finalY + evenCr
                    outG = finalY + evenCg
                    outB = finalY + evenCb

                    // 3) Subtle local redness tamer
                    val excessRed = ((r - g) - (br - bg) - 3.0f).coerceAtLeast(0f)
                    outR -= excessRed * 0.55f * baseW * smooth

                    // 4) Ultra-subtle deterministic organic grain inside smoothed skin
                    val hash = ((i * 374761393) xor (i ushr 13)) and 0xFF
                    val grain = (hash / 255f - 0.5f) * grainStrength * baseW
                    outR += grain
                    outG += grain
                    outB += grain
                }

                // Clamped gentle clarity on eyes, brows, hair, glasses, & uniform (no lamp halos)
                if (applyClarity && mask < 0.65f) {
                    val nonSkinW = 1f - mask * 0.90f
                    val dLuma = abs(srcY - blurY)
                    val edgeFade = 1f - smoothstep(20f, 56f, dLuma)
                    val mult = clarityGain * nonSkinW * edgeFade
                    if (mult > 0.001f) {
                        outR += dr.coerceIn(-12f, 12f) * mult
                        outG += dg.coerceIn(-12f, 12f) * mult
                        outB += db.coerceIn(-12f, 12f) * mult
                    }
                }
            }

            // Midtone-only bell curve radiance lift (brightens tired skin without washing shadows)
            if (brighten > 0.01f && mask > 0.01f) {
                val yOut = ((0.299f * outR + 0.587f * outG + 0.114f * outB) / 255f).coerceIn(0f, 1f)
                val midBell = 4f * yOut * (1f - yOut)
                val lift = brighten * 37f * midBell * mask
                outR += lift
                outG += lift
                outB += lift
            }

            // Very subtle healthy warmth on skin only
            if (warmth > 0.01f && mask > 0.01f) {
                outR += warmR * mask
                outG += warmG * mask
                outB += warmB * mask
            }

            // Gentle T-zone glare / oil roll-off
            if (deShine > 0.01f && mask > 0.15f && srcY > 173f) {
                val reduceAmt = (srcY - 173f) * deShine * 0.30f * mask
                outR -= reduceAmt
                outG -= reduceAmt
                outB -= reduceAmt
            }

            if (applyTemp) {
                outR += tempR
                outG += tempG
                outB += tempB
            }

            if (applyContrast) {
                outR = ((outR - 128f) * contrastFactor) + 128f
                outG = ((outG - 128f) * contrastFactor) + 128f
                outB = ((outB - 128f) * contrastFactor) + 128f
            }

            outPixels[i] = a or
                (outR.toInt().coerceIn(0, 255) shl 16) or
                (outG.toInt().coerceIn(0, 255) shl 8) or
                outB.toInt().coerceIn(0, 255)
        }

        val result = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        result.setPixels(outPixels, 0, width, 0, 0, width, height)
        if (working !== source) {
            working.recycle()
        }
        return result
    }

    private fun computeSkinMask(r: Int, g: Int, b: Int, y: Int): Float {
        if (y < 26 || y > 245) return 0f
        val maxC = max(r, max(g, b))
        val minC = min(r, min(g, b))
        val sat = maxC - minC
        if (sat < 14) return 0f
        if (r <= (g * 0.98f) || r <= (b * 1.02f)) return 0f

        val cb = 128f + (-0.168736f * r - 0.331264f * g + 0.5f * b)
        val cr = 128f + (0.5f * r - 0.418688f * g - 0.081312f * b)

        val wCb = smoothstep(71f, 92f, cb) * (1f - smoothstep(125f, 139f, cb))
        if (wCb <= 0f) return 0f
        val wCr = smoothstep(124f, 138f, cr) * (1f - smoothstep(173f, 189f, cr))
        if (wCr <= 0f) return 0f
        val wLuma = smoothstep(26f, 61f, y.toFloat()) * (1f - smoothstep(230f, 250f, y.toFloat()))
        val wSat = smoothstep(14f, 33f, sat.toFloat())
        return (wCb * wCr * wLuma * wSat).coerceIn(0f, 1f)
    }

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun boxBlurSeparable(
        src: IntArray,
        temp: IntArray,
        width: Int,
        height: Int,
        radius: Int,
    ): IntArray {
        val dst = IntArray(src.size)
        val window = radius * 2 + 1

        for (y in 0 until height) {
            val rowOffset = y * width
            var rSum = 0
            var gSum = 0
            var bSum = 0

            for (dx in -radius..radius) {
                val px = src[rowOffset + dx.coerceIn(0, width - 1)]
                rSum += (px ushr 16) and 0xFF
                gSum += (px ushr 8) and 0xFF
                bSum += px and 0xFF
            }

            for (x in 0 until width) {
                temp[rowOffset + x] = (0xFF shl 24) or
                    ((rSum / window) shl 16) or
                    ((gSum / window) shl 8) or
                    (bSum / window)

                val outX = (x - radius).coerceIn(0, width - 1)
                val inX = (x + radius + 1).coerceIn(0, width - 1)
                val pOut = src[rowOffset + outX]
                val pIn = src[rowOffset + inX]

                rSum += ((pIn ushr 16) and 0xFF) - ((pOut ushr 16) and 0xFF)
                gSum += ((pIn ushr 8) and 0xFF) - ((pOut ushr 8) and 0xFF)
                bSum += (pIn and 0xFF) - (pOut and 0xFF)
            }
        }

        for (x in 0 until width) {
            var rSum = 0
            var gSum = 0
            var bSum = 0

            for (dy in -radius..radius) {
                val px = temp[dy.coerceIn(0, height - 1) * width + x]
                rSum += (px ushr 16) and 0xFF
                gSum += (px ushr 8) and 0xFF
                bSum += px and 0xFF
            }

            for (y in 0 until height) {
                dst[y * width + x] = (0xFF shl 24) or
                    ((rSum / window) shl 16) or
                    ((gSum / window) shl 8) or
                    (bSum / window)

                val outY = (y - radius).coerceIn(0, height - 1)
                val inY = (y + radius + 1).coerceIn(0, height - 1)
                val pOut = temp[outY * width + x]
                val pIn = temp[inY * width + x]

                rSum += ((pIn ushr 16) and 0xFF) - ((pOut ushr 16) and 0xFF)
                gSum += ((pIn ushr 8) and 0xFF) - ((pOut ushr 8) and 0xFF)
                bSum += (pIn and 0xFF) - (pOut and 0xFF)
            }
        }

        return dst
    }

    private fun scaleDownIfNeeded(source: Bitmap, maxDimension: Int): Bitmap {
        val largest = max(source.width, source.height)
        if (largest <= maxDimension) return source
        val ratio = maxDimension.toFloat() / largest.toFloat()
        val newW = (source.width * ratio).toInt().coerceAtLeast(1)
        val newH = (source.height * ratio).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(source, newW, newH, true)
    }
}
