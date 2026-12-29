package com.example.engine

import android.content.Context
import android.graphics.Bitmap
import com.example.data.model.BeautySettings
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * On-device studio-grade portrait retouching engine combining:
 * 1. **AI Anatomical Face Masking** ([FaceMaskEngine] / ML Kit Contours) — isolates real facial
 *    skin from background walls, hair, clothes, eyes, eyebrows, nostrils, and lips.
 * 2. **Smart Edge-Aware Chroma Denoise** — cleans night-time ISO color noise on walls, hair,
 *    and shadows before retouching begins.
 * 3. **Fast Multi-Scale Guided Filter (He et al.)** — true edge-preserving smoothing in O(N)
 *    time with zero box-blur halos across nose bridge, cheekbones, jawline, or eyebrows.
 * 4. **Photoshop-Style 2-Layer Frequency Separation** — evens blotchy low/mid-frequency tone
 *    while preserving authentic micro-pore texture via a soft-knee coring curve (no fake grain).
 * 5. **Anatomical Feature Enhancement** — crisp eye/iris clarity, subtle catchlight lift,
 *    sharp eyebrow strands, soft under-eye dark-circle evening, and protected natural lips.
 * 6. **Adaptive Indoor Lamp-Cast Neutralizer + Photographic S-Curve + Soft Highlight Roll-Off**.
 */
object BeautyFilterEngine {

    /**
     * Preferred suspend entry point: runs bundled offline ML Kit Face Detection to build exact
     * anatomical masks before executing the Photoshop-style Frequency Separation pipeline.
     * Falls back cleanly to edge-preserving Guided Filter + YCbCr masking if no face is found.
     */
    suspend fun applyBeautyWithFaceAi(
        context: Context,
        source: Bitmap,
        settings: BeautySettings,
        maxDimension: Int = 2880,
    ): Bitmap {
        if (!settings.isEnabled) return source
        // Context retained for signature clarity; ML Kit uses initialized application context.
        @Suppress("UNUSED_VARIABLE")
        val appCtx = context.applicationContext
        val working = scaleDownIfNeeded(source, maxDimension)
        val masks = runCatching { FaceMaskEngine.detectMasks(working) }.getOrNull()
        val result = applyBeautyInternal(working, settings, masks)
        if (working !== source && working !== result) {
            working.recycle()
        }
        return result
    }

    /** Synchronous entry point (backwards-compatible fallback without ML Kit detection). */
    fun applyBeauty(
        source: Bitmap,
        settings: BeautySettings,
        maxDimension: Int = 2160,
    ): Bitmap {
        if (!settings.isEnabled) return source
        val working = scaleDownIfNeeded(source, maxDimension)
        val result = applyBeautyInternal(working, settings, masks = null)
        if (working !== source && working !== result) {
            working.recycle()
        }
        return result
    }

    private fun applyBeautyInternal(
        working: Bitmap,
        settings: BeautySettings,
        masks: FaceRetouchMasks?,
    ): Bitmap {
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

        // Extract normalized Y, Cb, Cr planes (0..1 / centered around 0 for Cb/Cr)
        val yPlane = FloatArray(count)
        val cbPlane = FloatArray(count)
        val crPlane = FloatArray(count)
        val skinYcbcr = FloatArray(count)

        for (i in 0 until count) {
            val px = srcPixels[i]
            val r = ((px ushr 16) and 0xFF) * INV_255
            val g = ((px ushr 8) and 0xFF) * INV_255
            val b = (px and 0xFF) * INV_255

            val y = 0.299f * r + 0.587f * g + 0.114f * b
            val cb = -0.168736f * r - 0.331264f * g + 0.5f * b
            val cr = 0.5f * r - 0.418688f * g - 0.081312f * b

            yPlane[i] = y
            cbPlane[i] = cb
            crPlane[i] = cr
            skinYcbcr[i] = computeYcbcrSkinWeight(r, g, b, y, cb, cr)
        }

        // Build half-resolution luminance grid for fast, halo-free Guided Filtering & Chroma Denoise
        val gridScale = if (max(width, height) > 960) 2 else 1
        val gw = (width / gridScale).coerceAtLeast(32)
        val gh = (height / gridScale).coerceAtLeast(32)
        val gCount = gw * gh

        val gY = FloatArray(gCount)
        val gCb = FloatArray(gCount)
        val gCr = FloatArray(gCount)
        downsamplePlanes(yPlane, cbPlane, crPlane, width, height, gY, gCb, gCr, gw, gh)

        // 1) Smart Edge-Aware Chroma Denoise (eliminates night-time ISO color blotches everywhere)
        val minGrid = min(gw, gh)
        val denoiseRadius = (minGrid * 0.008f).toInt().coerceIn(2, 7)
        val denoiseEps = 0.0035f
        val denoiseGuide = prepareGuideStats(gY, gw, gh, denoiseRadius)
        val cleanCbGrid = applyGuidedWithStats(denoiseGuide, gCb, denoiseEps)
        val cleanCrGrid = applyGuidedWithStats(denoiseGuide, gCr, denoiseEps)

        // 2) Multi-Scale Guided Filters for True Photoshop Frequency Separation
        //    - Fine base: preserves authentic pores & crisp feature edges
        //    - Coarse base: smooths blotchy uneven tones & redness while respecting 3D contours
        val fineRadius = (minGrid * (0.006f + smooth * 0.006f)).toInt().coerceIn(2, 8)
        val coarseRadius = (minGrid * (0.018f + smooth * 0.020f)).toInt().coerceIn(6, 22)
        val fineEps = 0.0014f + smooth * 0.0028f
        val coarseEps = 0.0055f + smooth * 0.0110f

        val fineGuide = prepareGuideStats(gY, gw, gh, fineRadius)
        val gFineY = applyGuidedWithStats(fineGuide, gY, fineEps)
        val coarseGuide = prepareGuideStats(gY, gw, gh, coarseRadius)
        val gCoarseY = applyGuidedWithStats(coarseGuide, gY, coarseEps)
        val gCoarseCb = applyGuidedWithStats(coarseGuide, cleanCbGrid, coarseEps * 1.4f)
        val gCoarseCr = applyGuidedWithStats(coarseGuide, cleanCrGrid, coarseEps * 1.4f)

        // 3) Adaptive indoor yellow/orange lamp-cast neutralization (guided by ML Kit cheek sample)
        var castCoolR = 0f
        var castCoolG = 0f
        var castCoolB = 0f
        if (masks != null && masks.hasSkinToneSample) {
            val rg = masks.avgSkinR - masks.avgSkinG
            val rb = masks.avgSkinR - masks.avgSkinB
            // Typical natural balanced Indonesian skin under neutral light sits around R-G ~15-22, R-B ~36-46.
            // Stronger values usually indicate warm tungsten/indoor yellow lamp cast.
            val excessYellow = ((rb - 44f) / 36f).coerceIn(0f, 1f)
            val excessRed = ((rg - 21f) / 22f).coerceIn(0f, 1f)
            castCoolR = -(excessYellow * 0.022f + excessRed * 0.024f)
            castCoolG = -(excessYellow * 0.006f)
            castCoolB = excessYellow * 0.030f
        }

        // Gentle balanced warmth & white balance controls (never pushing heavy orange/yellow)
        val warmR = warmth * 0.020f
        val warmG = warmth * 0.007f
        val warmB = -(warmth * 0.008f)

        val tempR = temperature * 0.042f
        val tempG = temperature * 0.006f
        val tempB = -(temperature * 0.048f)

        val hasAi = masks != null
        val applyTemp = abs(temperature) > 0.01f
        val invWMinus1 = 1f / max(1, width - 1)
        val invHMinus1 = 1f / max(1, height - 1)

        // Subtle photographic S-curve strength (preserves deep black hair/brows & 3D cheek shadows!)
        val sCurveAmt = (0.045f + smooth * 0.040f + brighten * 0.025f).coerceIn(0f, 0.12f)

        // Pore retention ratio (authentic skin keeps gentle natural high-frequency texture)
        val poreKeep = (0.58f + (1f - smooth) * 0.28f).coerceIn(0.42f, 0.88f)
        val midEvenStrength = (smooth * 0.56f).coerceIn(0f, 0.62f)
        val chromaEvenStrength = (smooth * 0.72f).coerceIn(0f, 0.76f)

        // Light-level ISO denoise strength on flat non-face areas (walls/clothing/hair shadows)
        val bgChromaDenoise = 0.72f
        val bgLumaDenoise = 0.26f

        val outPixels = IntArray(count)

        for (y in 0 until height) {
            val v = y * invHMinus1
            val rowOffset = y * width

            for (x in 0 until width) {
                val u = x * invWMinus1
                val i = rowOffset + x
                val px = srcPixels[i]
                val a = px and 0xFF000000.toInt()

                val srcY = yPlane[i]
                val srcCb = cbPlane[i]
                val srcCr = crPlane[i]

                // Bilinear sample from guided grids
                val cleanCb = sampleBilinear(cleanCbGrid, gw, gh, u, v)
                val cleanCr = sampleBilinear(cleanCrGrid, gw, gh, u, v)
                val fineY = sampleBilinear(gFineY, gw, gh, u, v)
                val coarseY = sampleBilinear(gCoarseY, gw, gh, u, v)
                val coarseCb = sampleBilinear(gCoarseCb, gw, gh, u, v)
                val coarseCr = sampleBilinear(gCoarseCr, gw, gh, u, v)

                // Frequency Separation layers
                val detailFine = srcY - fineY // Pores, lashes, fine noise, hairs
                val midBand = fineY - coarseY // Blotchy uneven lighting, small blemishes, redness patches

                val ycbcrW = skinYcbcr[i]

                // Anatomical weights from ML Kit (or smart conservative fallback if no face detected)
                val skinW: Float
                val ovalW: Float
                val eyeW: Float
                val browW: Float
                val underEyeW: Float
                val lipW: Float
                if (hasAi) {
                    ovalW = masks!!.sample(masks.faceOvalMask, u, v)
                    eyeW = masks.sample(masks.eyeDetailMask, u, v)
                    browW = masks.sample(masks.browDetailMask, u, v)
                    underEyeW = masks.sample(masks.underEyeMask, u, v)
                    lipW = masks.sample(masks.lipMask, u, v)
                    val aiSkin = masks.sample(masks.skinMask, u, v)
                    // Combine AI oval polygon with YCbCr guard so hair strands over forehead stay untouched
                    skinW = (aiSkin * (0.20f + 0.80f * ycbcrW)).coerceIn(0f, 1f)
                } else {
                    ovalW = ycbcrW
                    eyeW = 0f
                    browW = 0f
                    underEyeW = 0f
                    lipW = 0f
                    // Conservative fallback: reject flat low-contrast wall pixels slightly more strictly
                    val edgeGuard = 1f - smoothstep(0.055f, 0.14f, abs(detailFine))
                    skinW = (ycbcrW * edgeGuard).coerceIn(0f, 1f)
                }

                // --- A) Start from edge-aware chroma-denoised image (silky clean night background!) ---
                var outY = srcY
                var outCb = lerp(srcCb, cleanCb, bgChromaDenoise)
                var outCr = lerp(srcCr, cleanCr, bgChromaDenoise)

                // Gentle luminance noise suppression on flat background walls/dark shadows ONLY
                if (ovalW < 0.35f && eyeW < 0.1f && browW < 0.1f) {
                    val flatMask = (1f - smoothstep(0.016f, 0.045f, abs(detailFine))) * (1f - ovalW)
                    outY = lerp(outY, fineY, bgLumaDenoise * flatMask)
                }

                // --- B) Photoshop Frequency Separation on REAL facial skin ---
                if (smooth > 0.01f && skinW > 0.01f) {
                    // Protect deep natural contours (nose wings, jawline, under-chin shadow)
                    val contourProtect = smoothstep(0.10f, 0.28f, srcY)
                    val effSkinW = skinW * (0.48f + 0.52f * contourProtect)

                    // 1) Low-frequency chroma evening (evens blotchy redness/patchiness without blurring depth)
                    val cMix = effSkinW * chromaEvenStrength
                    outCb = lerp(outCb, coarseCb, cMix)
                    outCr = lerp(outCr, coarseCr, cMix)

                    // 2) Mid-band tone evening (calms patchy shadows & small bumps while keeping 3D cheekbones)
                    val calmedMid = midBand * (1f - midEvenStrength * effSkinW)

                    // 3) High-frequency authentic pore retention via soft-knee coring:
                    //    - Tiny natural skin pores (|d| ~ 0.005..0.032) are retained strongly
                    //    - Large harsh pimple/speckle spikes (|d| > 0.045) are damped smoothly
                    val absD = abs(detailFine)
                    val noiseFloor = smoothstep(0.002f, 0.010f, absD)
                    val blemishDamp = 1f - smoothstep(0.030f, 0.075f, absD) * (0.65f * smooth)
                    val keptPore = (detailFine * noiseFloor * blemishDamp * poreKeep).coerceIn(-0.040f, 0.040f)
                    val finalHigh = lerp(detailFine, keptPore, effSkinW * (0.35f + 0.65f * smooth))

                    outY = coarseY + calmedMid + finalHigh

                    // 4) Gentle local redness tamer (calms localized red spots in Cr channel)
                    val excessCr = (cleanCr - coarseCr - 0.014f).coerceAtLeast(0f)
                    outCr -= excessCr * 0.62f * effSkinW * smooth
                }

                // --- C) Under-eye gentle dark-circle evening (preserves natural lid crease!) ---
                if (underEyeW > 0.02f && smooth > 0.05f) {
                    val shadowDepression = (coarseY - outY).coerceIn(0f, 0.08f)
                    val lift = (0.018f + brighten * 0.028f) * underEyeW * (0.4f + 0.6f * smooth)
                    outY += shadowDepression * 0.35f * underEyeW * smooth + lift * smoothstep(0.18f, 0.42f, outY) * (1f - smoothstep(0.58f, 0.78f, outY))
                    // Slightly cool reddish/purplish under-eye tint toward balanced skin
                    outCr = lerp(outCr, coarseCr, 0.25f * underEyeW * smooth)
                }

                // --- D) Subtle natural lip vibrance & texture protection ---
                if (lipW > 0.05f) {
                    outY += detailFine.coerceIn(-0.03f, 0.03f) * (0.18f * clarity) * lipW
                    outCr += 0.012f * lipW * (0.4f + 0.6f * warmth)
                }

                // --- E) Dedicated crisp Eye / Iris & Eyebrow Micro-Clarity (BeautyPlus secret!) ---
                if (eyeW > 0.02f) {
                    val eyeSharpen = (0.38f + clarity * 0.55f) * eyeW
                    outY += detailFine.coerceIn(-0.075f, 0.075f) * eyeSharpen
                    // Subtle catchlight crispness on bright iris specular specks
                    val catchlight = smoothstep(0.68f, 0.88f, srcY) * eyeW * 0.035f * (0.5f + 0.5f * brighten)
                    outY += catchlight
                }
                if (browW > 0.02f) {
                    val browSharpen = (0.32f + clarity * 0.52f) * browW
                    outY += detailFine.coerceIn(-0.085f, 0.085f) * browSharpen
                    // Slight black-point anchor on brow hair keeps brows natural & defined
                    val darkHair = (1f - smoothstep(0.15f, 0.42f, outY)) * browW
                    outY -= darkHair * 0.016f * (0.4f + 0.6f * clarity)
                }

                // --- F) Edge-Gated Micro-Clarity on non-skin edges ONLY (zero flat wall noise boost!) ---
                if (clarity > 0.01f && skinW < 0.30f && eyeW < 0.05f && browW < 0.05f) {
                    val absD = abs(detailFine)
                    // Strictly ignore flat ISO noise (|d| < 0.018) and avoid giant halo edges (|d| > 0.14)
                    val edgeGate = smoothstep(0.018f, 0.048f, absD) * (1f - smoothstep(0.10f, 0.22f, absD))
                    val gain = clarity * 0.34f * edgeGate * (1f - skinW * 2.5f).coerceIn(0f, 1f)
                    if (gain > 0.001f) {
                        outY += detailFine.coerceIn(-0.045f, 0.045f) * gain
                    }
                }

                // --- G) Controlled midtone radiance (brightens dull skin cleanly without washout) ---
                if (brighten > 0.01f && skinW > 0.01f) {
                    val yClamped = outY.coerceIn(0f, 1f)
                    // Narrower bell centered at midtones (preserves deep shadows & forehead highlights!)
                    val midBell = (4f * yClamped * (1f - yClamped)).pow(1.35f)
                    outY += brighten * 0.082f * midBell * skinW
                }

                // --- H) Soft-knee T-zone highlight roll-off (controls forehead/nose oil glare naturally) ---
                if (deShine > 0.01f && skinW > 0.10f && outY > 0.66f) {
                    val excess = outY - 0.66f
                    val compressed = excess / (1f + excess * (2.6f * deShine))
                    outY = lerp(outY, 0.66f + compressed, skinW * (0.45f + 0.55f * deShine))
                }

                // Convert YCbCr back to RGB
                var outR = outY + 1.402f * outCr
                var outG = outY - 0.344136f * outCb - 0.714136f * outCr
                var outB = outY + 1.772f * outCb

                // --- I) Adaptive lamp-cast neutralization + subtle balanced warmth (on skin zone) ---
                if (skinW > 0.01f) {
                    outR += (castCoolR + warmR) * skinW
                    outG += (castCoolG + warmG) * skinW
                    outB += (castCoolB + warmB) * skinW
                }

                // Optional user white-balance temperature slider
                if (applyTemp) {
                    outR += tempR
                    outG += tempG
                    outB += tempB
                }

                // --- J) Subtle photographic S-curve (keeps hair/eyes/brows rich black & 3D contour crisp!) ---
                if (sCurveAmt > 0.005f) {
                    outR = applySoftSCurve(outR, sCurveAmt)
                    outG = applySoftSCurve(outG, sCurveAmt)
                    outB = applySoftSCurve(outB, sCurveAmt)
                }

                outPixels[i] = a or
                    ((outR.coerceIn(0f, 1f) * 255f + 0.5f).toInt() shl 16) or
                    ((outG.coerceIn(0f, 1f) * 255f + 0.5f).toInt() shl 8) or
                    (outB.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
            }
        }

        val result = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        result.setPixels(outPixels, 0, width, 0, 0, width, height)
        return result
    }

    /** Subtle photographic S-curve keeping blacks grounded and highlights crisp. */
    private fun applySoftSCurve(v: Float, strength: Float): Float {
        val x = v.coerceIn(0f, 1f)
        val s = x * x * (3f - 2f * x)
        return x + (s - x) * (strength * 2.2f)
    }

    /** Smooth YCbCr skin likelihood (0..1) used both as fallback and forehead-hair guard. */
    private fun computeYcbcrSkinWeight(
        r: Float,
        g: Float,
        b: Float,
        y: Float,
        cb: Float,
        cr: Float,
    ): Float {
        if (y < 0.09f || y > 0.96f) return 0f
        val maxC = max(r, max(g, b))
        val minC = min(r, min(g, b))
        val sat = maxC - minC
        if (sat < 0.055f) return 0f
        if (r <= g * 0.98f || r <= b * 1.02f) return 0f

        val cbShift = cb + 0.5f
        val crShift = cr + 0.5f
        val wCb = smoothstep(0.29f, 0.365f, cbShift) * (1f - smoothstep(0.49f, 0.54f, cbShift))
        if (wCb <= 0f) return 0f
        val wCr = smoothstep(0.49f, 0.545f, crShift) * (1f - smoothstep(0.67f, 0.73f, crShift))
        if (wCr <= 0f) return 0f
        val wLuma = smoothstep(0.09f, 0.22f, y) * (1f - smoothstep(0.90f, 0.98f, y))
        val wSat = smoothstep(0.055f, 0.135f, sat)
        return (wCb * wCr * wLuma * wSat).coerceIn(0f, 1f)
    }

    private class GuidedGuideStats(
        val guideI: FloatArray,
        val width: Int,
        val height: Int,
        val radius: Int,
        val meanI: FloatArray,
        val meanII: FloatArray,
        val varI: FloatArray,
        val temp: DoubleArray,
    )

    private fun prepareGuideStats(
        guideI: FloatArray,
        width: Int,
        height: Int,
        radius: Int,
    ): GuidedGuideStats {
        val n = width * height
        val temp = DoubleArray(n)
        val ii = FloatArray(n) { i ->
            val g = guideI[i]
            g * g
        }
        val meanI = boxMeanSeparable(guideI, temp, width, height, radius)
        val meanII = boxMeanSeparable(ii, temp, width, height, radius)
        val varI = FloatArray(n) { i ->
            val mI = meanI[i]
            (meanII[i] - mI * mI).coerceAtLeast(0f)
        }
        return GuidedGuideStats(guideI, width, height, radius, meanI, meanII, varI, temp)
    }

    /**
     * He et al. Fast Guided Filter in O(N) reusing precomputed guide statistics.
     * Preserves sharp edges strictly along guidance luma `I` with zero halo ringing.
     */
    private fun applyGuidedWithStats(
        stats: GuidedGuideStats,
        srcP: FloatArray,
        eps: Float,
    ): FloatArray {
        val n = stats.width * stats.height
        val isSelf = stats.guideI === srcP
        val meanP = if (isSelf) {
            stats.meanI
        } else {
            boxMeanSeparable(srcP, stats.temp, stats.width, stats.height, stats.radius)
        }
        val meanIP = if (isSelf) {
            stats.meanII
        } else {
            val ip = FloatArray(n) { i -> stats.guideI[i] * srcP[i] }
            boxMeanSeparable(ip, stats.temp, stats.width, stats.height, stats.radius)
        }

        val a = FloatArray(n)
        val b = FloatArray(n)
        for (i in 0 until n) {
            val mI = stats.meanI[i]
            val mP = meanP[i]
            val covIP = meanIP[i] - mI * mP
            val ai = (covIP / (stats.varI[i] + eps)).coerceIn(0f, 1f)
            a[i] = ai
            b[i] = mP - ai * mI
        }

        val meanA = boxMeanSeparable(a, stats.temp, stats.width, stats.height, stats.radius)
        val meanB = boxMeanSeparable(b, stats.temp, stats.width, stats.height, stats.radius)

        return FloatArray(n) { i ->
            meanA[i] * stats.guideI[i] + meanB[i]
        }
    }

    /** Exact separable box mean using Double running sums to avoid float cancellation drift. */
    private fun boxMeanSeparable(
        src: FloatArray,
        temp: DoubleArray,
        width: Int,
        height: Int,
        radius: Int,
    ): FloatArray {
        val dst = FloatArray(src.size)
        val window = (radius * 2 + 1).toDouble()
        val invWindow = 1.0 / window

        for (y in 0 until height) {
            val row = y * width
            var sum = 0.0
            for (dx in -radius..radius) {
                sum += src[row + dx.coerceIn(0, width - 1)].toDouble()
            }
            for (x in 0 until width) {
                temp[row + x] = sum * invWindow
                val outX = (x - radius).coerceIn(0, width - 1)
                val inX = (x + radius + 1).coerceIn(0, width - 1)
                sum += src[row + inX].toDouble() - src[row + outX].toDouble()
            }
        }

        for (x in 0 until width) {
            var sum = 0.0
            for (dy in -radius..radius) {
                sum += temp[dy.coerceIn(0, height - 1) * width + x]
            }
            for (y in 0 until height) {
                dst[y * width + x] = (sum * invWindow).toFloat()
                val outY = (y - radius).coerceIn(0, height - 1)
                val inY = (y + radius + 1).coerceIn(0, height - 1)
                sum += temp[inY * width + x] - temp[outY * width + x]
            }
        }
        return dst
    }

    private fun downsamplePlanes(
        ySrc: FloatArray,
        cbSrc: FloatArray,
        crSrc: FloatArray,
        sw: Int,
        sh: Int,
        yDst: FloatArray,
        cbDst: FloatArray,
        crDst: FloatArray,
        dw: Int,
        dh: Int,
    ) {
        val scaleX = sw.toFloat() / dw.toFloat()
        val scaleY = sh.toFloat() / dh.toFloat()
        for (dy in 0 until dh) {
            val y0 = (dy * scaleY).toInt().coerceIn(0, sh - 1)
            val y1 = ((dy + 1) * scaleY).toInt().coerceIn(y0 + 1, sh)
            for (dx in 0 until dw) {
                val x0 = (dx * scaleX).toInt().coerceIn(0, sw - 1)
                val x1 = ((dx + 1) * scaleX).toInt().coerceIn(x0 + 1, sw)
                var sy = 0f
                var scb = 0f
                var scr = 0f
                var c = 0
                for (yy in y0 until y1) {
                    val row = yy * sw
                    for (xx in x0 until x1) {
                        val idx = row + xx
                        sy += ySrc[idx]
                        scb += cbSrc[idx]
                        scr += crSrc[idx]
                        c++
                    }
                }
                val inv = 1f / max(1, c)
                val dIdx = dy * dw + dx
                yDst[dIdx] = sy * inv
                cbDst[dIdx] = scb * inv
                crDst[dIdx] = scr * inv
            }
        }
    }

    private fun sampleBilinear(
        arr: FloatArray,
        width: Int,
        height: Int,
        u: Float,
        v: Float,
    ): Float {
        val fx = (u * (width - 1)).coerceIn(0f, (width - 1).toFloat())
        val fy = (v * (height - 1)).coerceIn(0f, (height - 1).toFloat())
        val x0 = fx.toInt()
        val y0 = fy.toInt()
        val x1 = min(x0 + 1, width - 1)
        val y1 = min(y0 + 1, height - 1)
        val dx = fx - x0
        val dy = fy - y0
        val row0 = y0 * width
        val row1 = y1 * width
        val top = arr[row0 + x0] * (1f - dx) + arr[row0 + x1] * dx
        val bot = arr[row1 + x0] * (1f - dx) + arr[row1 + x1] * dx
        return top * (1f - dy) + bot * dy
    }

    private fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t

    private fun smoothstep(edge0: Float, edge1: Float, x: Float): Float {
        val t = ((x - edge0) / (edge1 - edge0)).coerceIn(0f, 1f)
        return t * t * (3f - 2f * t)
    }

    private fun scaleDownIfNeeded(source: Bitmap, maxDimension: Int): Bitmap {
        val largest = max(source.width, source.height)
        if (largest <= maxDimension) return source
        val ratio = maxDimension.toFloat() / largest.toFloat()
        val newW = (source.width * ratio).toInt().coerceAtLeast(1)
        val newH = (source.height * ratio).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(source, newW, newH, true)
    }

    private const val INV_255 = 1f / 255f
}
