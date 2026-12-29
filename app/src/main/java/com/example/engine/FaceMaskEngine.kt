package com.example.engine

import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PointF
import android.graphics.RectF
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.coroutines.resume
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Compact bilinearly-sampled anatomical face masks produced by on-device ML Kit Face Detection.
 *
 * Strictly isolates real facial skin from background walls, hair, clothing, eyes, eyebrows,
 * nostrils, and lips so portrait retouching behaves like studio Photoshop Frequency Separation
 * rather than a blind YCbCr color filter.
 */
class FaceRetouchMasks(
    val width: Int,
    val height: Int,
    /** Effective skin-retouching zone: face oval minus protected eyes/brows/lips/nostrils. */
    val skinMask: FloatArray,
    /** Raw face oval polygon (includes eyes/brows/lips) for global background exclusion. */
    val faceOvalMask: FloatArray,
    /** Eyes + lashes + iris region for dedicated micro-clarity and subtle catchlight lift. */
    val eyeDetailMask: FloatArray,
    /** Eyebrow polygons for crisp hair-strand sharpening. */
    val browDetailMask: FloatArray,
    /** Crescent under-eye zones for gentle dark-circle evening. */
    val underEyeMask: FloatArray,
    /** Upper + lower lip polygon for natural lip texture protection & subtle vibrance. */
    val lipMask: FloatArray,
    /** Estimated average RGB (0..255) of midtone cheek skin for adaptive lamp-cast neutralization. */
    val hasSkinToneSample: Boolean,
    val avgSkinR: Float,
    val avgSkinG: Float,
    val avgSkinB: Float,
    val faceCount: Int,
) {
    /** Fast bilinear lookup for normalized coordinates u, v in [0, 1]. */
    fun sample(arr: FloatArray, u: Float, v: Float): Float {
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
}

object FaceMaskEngine {

    private const val DETECT_MAX_EDGE = 640
    private const val MASK_MAX_EDGE = 512
    private const val DETECT_TIMEOUT_MS = 2500L

    /**
     * Runs bundled offline ML Kit Face Detection (contours + landmarks) on an upright bitmap
     * and rasterizes feathered anatomical masks. Returns null when no faces are found or if
     * detection fails/times out so callers can fall back cleanly.
     */
    suspend fun detectMasks(source: Bitmap): FaceRetouchMasks? {
        if (source.width < 64 || source.height < 64) return null

        val probeScale = computeScale(source.width, source.height, DETECT_MAX_EDGE)
        val probeW = (source.width * probeScale).toInt().coerceAtLeast(1)
        val probeH = (source.height * probeScale).toInt().coerceAtLeast(1)
        val probe = if (probeScale < 0.999f) {
            Bitmap.createScaledBitmap(source, probeW, probeH, true)
        } else {
            source
        }

        val faces = try {
            withTimeoutOrNull(DETECT_TIMEOUT_MS) {
                detectFacesAsync(probe)
            }.orEmpty()
        } catch (_: Exception) {
            emptyList()
        } finally {
            if (probe !== source) {
                probe.recycle()
            }
        }

        if (faces.isEmpty()) return null

        val maskScale = computeScale(source.width, source.height, MASK_MAX_EDGE)
        val maskW = (source.width * maskScale).toInt().coerceAtLeast(32)
        val maskH = (source.height * maskScale).toInt().coerceAtLeast(32)
        val toMaskX = maskW.toFloat() / probeW.toFloat()
        val toMaskY = maskH.toFloat() / probeH.toFloat()

        return buildMasks(
            source = source,
            faces = faces,
            maskW = maskW,
            maskH = maskH,
            toMaskX = toMaskX,
            toMaskY = toMaskY,
        )
    }

    private suspend fun detectFacesAsync(bitmap: Bitmap): List<Face> {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
            .setMinFaceSize(0.10f)
            .build()

        val detector = FaceDetection.getClient(options)
        val image = InputImage.fromBitmap(bitmap, 0)

        return suspendCancellableCoroutine { cont ->
            cont.invokeOnCancellation {
                runCatching { detector.close() }
            }
            detector.process(image)
                .addOnSuccessListener { faces ->
                    runCatching { detector.close() }
                    if (cont.isActive) cont.resume(faces)
                }
                .addOnFailureListener {
                    runCatching { detector.close() }
                    if (cont.isActive) cont.resume(emptyList())
                }
        }
    }

    private fun buildMasks(
        source: Bitmap,
        faces: List<Face>,
        maskW: Int,
        maskH: Int,
        toMaskX: Float,
        toMaskY: Float,
    ): FaceRetouchMasks? {
        val faceOvalBmp = Bitmap.createBitmap(maskW, maskH, Bitmap.Config.ARGB_8888)
        val protectBmp = Bitmap.createBitmap(maskW, maskH, Bitmap.Config.ARGB_8888)
        val eyeBmp = Bitmap.createBitmap(maskW, maskH, Bitmap.Config.ARGB_8888)
        val browBmp = Bitmap.createBitmap(maskW, maskH, Bitmap.Config.ARGB_8888)
        val underEyeBmp = Bitmap.createBitmap(maskW, maskH, Bitmap.Config.ARGB_8888)
        val lipBmp = Bitmap.createBitmap(maskW, maskH, Bitmap.Config.ARGB_8888)

        val faceOvalCanvas = Canvas(faceOvalBmp)
        val protectCanvas = Canvas(protectBmp)
        val eyeCanvas = Canvas(eyeBmp)
        val browCanvas = Canvas(browBmp)
        val underEyeCanvas = Canvas(underEyeBmp)
        val lipCanvas = Canvas(lipBmp)

        var validFaceCount = 0

        for (face in faces) {
            val box = RectF(
                face.boundingBox.left * toMaskX,
                face.boundingBox.top * toMaskY,
                face.boundingBox.right * toMaskX,
                face.boundingBox.bottom * toMaskY,
            )
            val faceSize = max(box.width(), box.height())
            if (faceSize < 16f) continue
            validFaceCount++

            val faceFeather = (faceSize * 0.065f).coerceIn(2f, 18f)
            val protectFeather = (faceSize * 0.025f).coerceIn(1.2f, 7f)
            val detailFeather = (faceSize * 0.020f).coerceIn(1.0f, 6f)
            val underEyeFeather = (faceSize * 0.045f).coerceIn(2f, 12f)

            val facePaint = blurredFillPaint(faceFeather)
            val protectPaint = blurredFillPaint(protectFeather)
            val detailPaint = blurredFillPaint(detailFeather)
            val underEyePaint = blurredFillPaint(underEyeFeather)

            // 1) Face oval (strictly excludes background walls, hair, ears background, shirt)
            val facePts = face.getContour(FaceContour.FACE)?.points
            if (!facePts.isNullOrEmpty() && facePts.size >= 6) {
                val path = buildClosedPath(facePts, toMaskX, toMaskY)
                faceOvalCanvas.drawPath(path, facePaint)

                // Soft slight upward expansion on forehead (ML Kit oval sometimes trims upper forehead slightly)
                val topY = facePts.minOf { it.y * toMaskY }
                val botY = facePts.maxOf { it.y * toMaskY }
                val fhH = (botY - topY) * 0.08f
                val leftX = facePts.minOf { it.x * toMaskX }
                val rightX = facePts.maxOf { it.x * toMaskX }
                val foreheadRect = RectF(
                    leftX + (rightX - leftX) * 0.14f,
                    topY - fhH * 0.35f,
                    rightX - (rightX - leftX) * 0.14f,
                    topY + fhH * 1.15f,
                )
                faceOvalCanvas.drawOval(foreheadRect, facePaint)

                // Subtle neck transition directly beneath chin so jawline blend stays seamless
                val chinPt = facePts.maxByOrNull { it.y }
                if (chinPt != null) {
                    val cx = chinPt.x * toMaskX
                    val cy = chinPt.y * toMaskY
                    val neckHalfW = (rightX - leftX) * 0.28f
                    val neckH = (botY - topY) * 0.26f
                    val neckRect = RectF(cx - neckHalfW, cy - neckH * 0.15f, cx + neckHalfW, cy + neckH)
                    faceOvalCanvas.drawOval(neckRect, blurredFillPaint(faceFeather * 1.35f))
                }
            } else {
                faceOvalCanvas.drawOval(box, facePaint)
            }

            // 2) Eyes (protect from blur + dedicated eye clarity/catchlight mask)
            drawEyeRegions(face, toMaskX, toMaskY, faceSize, protectCanvas, protectPaint, eyeCanvas, detailPaint, underEyeCanvas, underEyePaint)

            // 3) Eyebrows (protect from blur + crisp hair-strand sharpening mask)
            drawBrowRegion(
                face.getContour(FaceContour.LEFT_EYEBROW_TOP)?.points,
                face.getContour(FaceContour.LEFT_EYEBROW_BOTTOM)?.points,
                toMaskX,
                toMaskY,
                faceSize,
                protectCanvas,
                protectPaint,
                browCanvas,
                detailPaint,
            )
            drawBrowRegion(
                face.getContour(FaceContour.RIGHT_EYEBROW_TOP)?.points,
                face.getContour(FaceContour.RIGHT_EYEBROW_BOTTOM)?.points,
                toMaskX,
                toMaskY,
                faceSize,
                protectCanvas,
                protectPaint,
                browCanvas,
                detailPaint,
            )

            // 4) Lips (protect texture + gentle natural healthy tone boost)
            val upperLip = buildLipPath(
                face.getContour(FaceContour.UPPER_LIP_TOP)?.points,
                face.getContour(FaceContour.UPPER_LIP_BOTTOM)?.points,
                toMaskX,
                toMaskY,
            )
            val lowerLip = buildLipPath(
                face.getContour(FaceContour.LOWER_LIP_TOP)?.points,
                face.getContour(FaceContour.LOWER_LIP_BOTTOM)?.points,
                toMaskX,
                toMaskY,
            )
            if (upperLip != null) {
                protectCanvas.drawPath(upperLip, protectPaint)
                lipCanvas.drawPath(upperLip, detailPaint)
            }
            if (lowerLip != null) {
                protectCanvas.drawPath(lowerLip, protectPaint)
                lipCanvas.drawPath(lowerLip, detailPaint)
            }

            // 5) Nostril / nose bottom edge protection (keeps nose base crisp, not melted)
            val noseBottom = face.getContour(FaceContour.NOSE_BOTTOM)?.points
            if (!noseBottom.isNullOrEmpty() && noseBottom.size >= 3) {
                val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.WHITE
                    style = Paint.Style.STROKE
                    strokeCap = Paint.Cap.ROUND
                    strokeJoin = Paint.Join.ROUND
                    strokeWidth = (faceSize * 0.042f).coerceIn(2f, 12f)
                    maskFilter = BlurMaskFilter(protectFeather, BlurMaskFilter.Blur.NORMAL)
                }
                val nosePath = buildOpenPath(noseBottom, toMaskX, toMaskY)
                protectCanvas.drawPath(nosePath, strokePaint)
            }
        }

        val count = maskW * maskH
        val faceOvalMask = extractChannelAlpha(faceOvalBmp, count)
        val protectMask = extractChannelAlpha(protectBmp, count)
        val eyeDetailMask = extractChannelAlpha(eyeBmp, count)
        val browDetailMask = extractChannelAlpha(browBmp, count)
        val underEyeMask = extractChannelAlpha(underEyeBmp, count)
        val lipMask = extractChannelAlpha(lipBmp, count)

        faceOvalBmp.recycle()
        protectBmp.recycle()
        eyeBmp.recycle()
        browBmp.recycle()
        underEyeBmp.recycle()
        lipBmp.recycle()

        if (validFaceCount == 0) return null

        // Effective skin mask = face oval minus protected facial features
        val skinMask = FloatArray(count) { i ->
            (faceOvalMask[i] * (1f - protectMask[i] * 0.96f)).coerceIn(0f, 1f)
        }

        // Sample average midtone skin RGB from the original bitmap to detect yellow/orange lamp cast
        var sumR = 0.0
        var sumG = 0.0
        var sumB = 0.0
        var samples = 0

        val srcSampleW = min(source.width, maskW)
        val srcSampleH = min(source.height, maskH)
        val sampleBmp = if (source.width != srcSampleW || source.height != srcSampleH) {
            Bitmap.createScaledBitmap(source, srcSampleW, srcSampleH, false)
        } else {
            source
        }
        val samplePx = IntArray(srcSampleW * srcSampleH)
        sampleBmp.getPixels(samplePx, 0, srcSampleW, 0, 0, srcSampleW, srcSampleH)
        if (sampleBmp !== source) sampleBmp.recycle()

        for (y in 0 until srcSampleH step 2) {
            val my = ((y.toFloat() / max(1, srcSampleH - 1)) * (maskH - 1)).toInt().coerceIn(0, maskH - 1)
            for (x in 0 until srcSampleW step 2) {
                val mx = ((x.toFloat() / max(1, srcSampleW - 1)) * (maskW - 1)).toInt().coerceIn(0, maskW - 1)
                val sw = skinMask[my * maskW + mx]
                if (sw < 0.72f) continue
                val px = samplePx[y * srcSampleW + x]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                val luma = 0.299f * r + 0.587f * g + 0.114f * b
                // Exclude specular glare & deep shadows so sample reflects true skin tone
                if (luma in 75f..215f && r > g && r > b) {
                    sumR += r
                    sumG += g
                    sumB += b
                    samples++
                }
            }
        }

        val hasSample = samples >= 40
        val avgR = if (hasSample) (sumR / samples).toFloat() else 0f
        val avgG = if (hasSample) (sumG / samples).toFloat() else 0f
        val avgB = if (hasSample) (sumB / samples).toFloat() else 0f

        return FaceRetouchMasks(
            width = maskW,
            height = maskH,
            skinMask = skinMask,
            faceOvalMask = faceOvalMask,
            eyeDetailMask = eyeDetailMask,
            browDetailMask = browDetailMask,
            underEyeMask = underEyeMask,
            lipMask = lipMask,
            hasSkinToneSample = hasSample,
            avgSkinR = avgR,
            avgSkinG = avgG,
            avgSkinB = avgB,
            faceCount = validFaceCount,
        )
    }

    private fun drawEyeRegions(
        face: Face,
        toMaskX: Float,
        toMaskY: Float,
        faceSize: Float,
        protectCanvas: Canvas,
        protectPaint: Paint,
        eyeCanvas: Canvas,
        detailPaint: Paint,
        underEyeCanvas: Canvas,
        underEyePaint: Paint,
    ) {
        val eyeTypes = listOf(FaceContour.LEFT_EYE, FaceContour.RIGHT_EYE)
        for (type in eyeTypes) {
            val pts = face.getContour(type)?.points
            if (pts.isNullOrEmpty() || pts.size < 4) continue

            val minX = pts.minOf { it.x * toMaskX }
            val maxX = pts.maxOf { it.x * toMaskX }
            val minY = pts.minOf { it.y * toMaskY }
            val maxY = pts.maxOf { it.y * toMaskY }
            val eyeW = max(maxX - minX, faceSize * 0.08f)
            val eyeH = max(maxY - minY, eyeW * 0.42f)
            val cx = (minX + maxX) * 0.5f
            val cy = (minY + maxY) * 0.5f

            // Slightly expanded eye oval protects lashes & crease from blur
            val protectRect = RectF(
                cx - eyeW * 0.68f,
                cy - eyeH * 0.85f,
                cx + eyeW * 0.68f,
                cy + eyeH * 0.72f,
            )
            protectCanvas.drawOval(protectRect, protectPaint)

            // Crisp detail zone around iris, eyelids & lashes
            val eyeDetailRect = RectF(
                cx - eyeW * 0.74f,
                cy - eyeH * 0.90f,
                cx + eyeW * 0.74f,
                cy + eyeH * 0.78f,
            )
            eyeCanvas.drawOval(eyeDetailRect, detailPaint)

            // Gentle crescent under-eye zone below lower lid (for subtle dark-circle lift)
            val underRect = RectF(
                cx - eyeW * 0.66f,
                cy + eyeH * 0.48f,
                cx + eyeW * 0.66f,
                cy + eyeH * 1.85f,
            )
            underEyeCanvas.drawOval(underRect, underEyePaint)
        }
    }

    private fun drawBrowRegion(
        topPts: List<PointF>?,
        bottomPts: List<PointF>?,
        toMaskX: Float,
        toMaskY: Float,
        faceSize: Float,
        protectCanvas: Canvas,
        protectPaint: Paint,
        browCanvas: Canvas,
        detailPaint: Paint,
    ) {
        if (topPts.isNullOrEmpty() && bottomPts.isNullOrEmpty()) return
        val combined = ArrayList<PointF>()
        if (!topPts.isNullOrEmpty()) combined.addAll(topPts)
        if (!bottomPts.isNullOrEmpty()) combined.addAll(bottomPts.reversed())

        if (combined.size >= 4) {
            val path = buildClosedPath(combined, toMaskX, toMaskY)
            protectCanvas.drawPath(path, protectPaint)
            browCanvas.drawPath(path, detailPaint)

            // Slight stroke halo around brow contour so hairs never get softened at the edges
            val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                style = Paint.Style.STROKE
                strokeCap = Paint.Cap.ROUND
                strokeJoin = Paint.Join.ROUND
                strokeWidth = (faceSize * 0.025f).coerceIn(1.5f, 7f)
                maskFilter = BlurMaskFilter((faceSize * 0.015f).coerceIn(1f, 4f), BlurMaskFilter.Blur.NORMAL)
            }
            protectCanvas.drawPath(path, strokePaint)
            browCanvas.drawPath(path, strokePaint)
        }
    }

    private fun buildLipPath(
        topPts: List<PointF>?,
        bottomPts: List<PointF>?,
        toMaskX: Float,
        toMaskY: Float,
    ): Path? {
        if (topPts.isNullOrEmpty() && bottomPts.isNullOrEmpty()) return null
        val combined = ArrayList<PointF>()
        if (!topPts.isNullOrEmpty()) combined.addAll(topPts)
        if (!bottomPts.isNullOrEmpty()) combined.addAll(bottomPts.reversed())
        if (combined.size < 4) return null
        return buildClosedPath(combined, toMaskX, toMaskY)
    }

    private fun buildClosedPath(pts: List<PointF>, scaleX: Float, scaleY: Float): Path {
        val path = Path()
        path.moveTo(pts[0].x * scaleX, pts[0].y * scaleY)
        for (i in 1 until pts.size) {
            val prev = pts[i - 1]
            val curr = pts[i]
            val dist = hypot((curr.x - prev.x).toDouble(), (curr.y - prev.y).toDouble())
            if (dist < 0.01) continue
            path.lineTo(curr.x * scaleX, curr.y * scaleY)
        }
        path.close()
        return path
    }

    private fun buildOpenPath(pts: List<PointF>, scaleX: Float, scaleY: Float): Path {
        val path = Path()
        path.moveTo(pts[0].x * scaleX, pts[0].y * scaleY)
        for (i in 1 until pts.size) {
            path.lineTo(pts[i].x * scaleX, pts[i].y * scaleY)
        }
        return path
    }

    private fun blurredFillPaint(radius: Float): Paint {
        return Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            style = Paint.Style.FILL
            if (radius > 0.5f) {
                maskFilter = BlurMaskFilter(radius, BlurMaskFilter.Blur.NORMAL)
            }
        }
    }

    private fun extractChannelAlpha(bmp: Bitmap, count: Int): FloatArray {
        val px = IntArray(count)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        return FloatArray(count) { i ->
            ((px[i] ushr 24) and 0xFF) / 255f
        }
    }

    private fun computeScale(width: Int, height: Int, maxEdge: Int): Float {
        val largest = max(width, height)
        if (largest <= maxEdge) return 1f
        return abs(maxEdge.toFloat() / largest.toFloat()).coerceIn(0.05f, 1f)
    }
}
