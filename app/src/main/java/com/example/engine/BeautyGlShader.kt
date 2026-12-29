package com.example.engine

/**
 * Natural "Real Skin Pro" 3-pass OpenGL ES 2.0 portrait retouching shader matching
 * [BeautyFilterEngine] so the live viewfinder stays truthful to the saved photo:
 *
 * 1. **Smart Edge-Aware Chroma Denoise**: Cleans night-time ISO color blotches on walls,
 *    clothing, and shadow skin without softening real contours.
 * 2. **Frequency Separation (Edge-Preserving)**: Evens blotchy color/redness stronger than
 *    luminance while preserving 3D cheekbones, nose bridge, jawline, and shadows.
 * 3. **Soft-Knee Micro-Pore Retention (Zero Fake Grain)**: Keeps authentic fine pore texture
 *    up close while calmly suppressing harsh acne/speckle spikes.
 * 4. **Edge-Gated Micro-Clarity**: Enhances crisp eyelashes, brows, and hair edges without
 *    amplifying flat wall ISO noise.
 * 5. **Soft-Knee T-Zone Highlight Roll-Off**: Controls forehead/nose glare naturally.
 * 6. **Balanced Tone & Photographic S-Curve**: Avoids indoor yellow/peach casts while keeping
 *    hair, brows, and eyes deep and rich.
 *
 * Runs at 30-60 fps on both 32-bit and 64-bit Android GPUs (1 OES + 1 RGBA fetch/px).
 */
object BeautyGlShader {

    const val OES_VERTEX_SHADER = """
        attribute vec4 aPosition;
        attribute vec2 aTexCoord;

        uniform mat4 uSTMatrix;
        uniform vec2 uCropScale;

        varying vec2 vOesCoord;
        varying vec2 vScreenCoord;

        void main() {
            gl_Position = aPosition;
            vScreenCoord = aTexCoord;
            vec2 centered = (aTexCoord - 0.5) * uCropScale + 0.5;
            vOesCoord = (uSTMatrix * vec4(centered, 0.0, 1.0)).xy;
        }
    """

    const val QUAD_VERTEX_SHADER = """
        attribute vec4 aPosition;
        attribute vec2 aTexCoord;

        varying vec2 vTexCoord;

        void main() {
            gl_Position = aPosition;
            vTexCoord = aTexCoord;
        }
    """

    const val DOWNSCALE_OES_FRAGMENT = """
        #extension GL_OES_EGL_image_external : require
        precision mediump float;

        uniform samplerExternalOES uOesTexture;
        varying vec2 vOesCoord;

        void main() {
            gl_FragColor = vec4(texture2D(uOesTexture, vOesCoord).rgb, 1.0);
        }
    """

    const val SEPARABLE_BLUR_FRAGMENT = """
        precision mediump float;

        uniform sampler2D uInputTexture;
        uniform vec2 uTexelStep;

        varying vec2 vTexCoord;

        void main() {
            vec3 sum = texture2D(uInputTexture, vTexCoord).rgb * 0.227027;
            vec2 off1 = uTexelStep * 1.38461538;
            vec2 off2 = uTexelStep * 3.23076923;
            sum += texture2D(uInputTexture, vTexCoord + off1).rgb * 0.31621622;
            sum += texture2D(uInputTexture, vTexCoord - off1).rgb * 0.31621622;
            sum += texture2D(uInputTexture, vTexCoord + off2).rgb * 0.07027027;
            sum += texture2D(uInputTexture, vTexCoord - off2).rgb * 0.07027027;
            gl_FragColor = vec4(sum, 1.0);
        }
    """

    const val COMPOSITE_FRAGMENT = """
        #extension GL_OES_EGL_image_external : require
        precision mediump float;

        uniform samplerExternalOES uOesTexture;
        uniform sampler2D uBlurTexture;
        uniform float uEnabled;
        uniform float uHasBlur;
        uniform float uSmooth;
        uniform float uBrighten;
        uniform float uWarmth;
        uniform float uDeShine;
        uniform float uClarity;
        uniform float uTemperature;

        varying vec2 vOesCoord;
        varying vec2 vScreenCoord;

        const vec3 W_LUMA = vec3(0.299, 0.587, 0.114);

        // Smooth saturation-aware YCbCr skin detector tuned for Indonesian skin tones
        float computeSkinMask(vec3 rgb, float y) {
            if (y < 0.09 || y > 0.96) return 0.0;
            float maxC = max(rgb.r, max(rgb.g, rgb.b));
            float minC = min(rgb.r, min(rgb.g, rgb.b));
            float sat = maxC - minC;
            if (sat < 0.055) return 0.0;
            if (rgb.r <= rgb.g * 0.98 || rgb.r <= rgb.b * 1.02) return 0.0;

            float cb = 0.5 - 0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b;
            float cr = 0.5 + 0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b;

            float wCb = smoothstep(0.29, 0.365, cb) * (1.0 - smoothstep(0.49, 0.54, cb));
            float wCr = smoothstep(0.49, 0.545, cr) * (1.0 - smoothstep(0.67, 0.73, cr));
            float wLuma = smoothstep(0.09, 0.22, y) * (1.0 - smoothstep(0.90, 0.98, y));
            float wSat = smoothstep(0.055, 0.135, sat);
            return clamp(wCb * wCr * wLuma * wSat, 0.0, 1.0);
        }

        // Subtle photographic S-curve keeps hair/brows rich black & 3D contour crisp
        vec3 applySoftSCurve(vec3 c, float strength) {
            vec3 x = clamp(c, 0.0, 1.0);
            vec3 s = x * x * (3.0 - 2.0 * x);
            return x + (s - x) * (strength * 2.2);
        }

        void main() {
            vec3 src = texture2D(uOesTexture, vOesCoord).rgb;

            if (uEnabled < 0.5) {
                gl_FragColor = vec4(src, 1.0);
                return;
            }

            float srcLuma = dot(src, W_LUMA);
            float skinMask = computeSkinMask(src, srcLuma);
            vec3 outColor = src;

            if (uHasBlur > 0.5) {
                vec3 blur = texture2D(uBlurTexture, vScreenCoord).rgb;
                float blurLuma = dot(blur, W_LUMA);
                vec3 diffVec = src - blur;
                float detailY = srcLuma - blurLuma;
                float absDetail = abs(detailY);

                // 1) Smart edge-aware chroma denoise (cleans night ISO color speckles on walls & hair)
                float chromaGuard = 1.0 - smoothstep(0.04, 0.14, absDetail);
                vec3 srcChroma = src - vec3(srcLuma);
                vec3 blurChroma = blur - vec3(blurLuma);
                vec3 cleanChroma = mix(srcChroma, blurChroma, 0.45 * chromaGuard);
                float bgLumaDenoise = (1.0 - skinMask) * (1.0 - smoothstep(0.014, 0.042, absDetail)) * 0.22;
                float baseLuma = mix(srcLuma, blurLuma, bgLumaDenoise);
                outColor = clamp(vec3(baseLuma) + cleanChroma, 0.0, 1.0);

                // 2) Edge-preserving Frequency Separation inside facial skin
                if (uSmooth > 0.01 && skinMask > 0.01) {
                    float colorDist = length(diffVec);
                    float sigma = 0.055 + uSmooth * 0.068;
                    float rangeW = exp(-(colorDist * colorDist) / (2.0 * sigma * sigma));
                    float contourGuard = smoothstep(0.11, 0.28, srcLuma);
                    float edgeReject = 1.0 - smoothstep(0.055, 0.14, absDetail);
                    float baseW = skinMask * rangeW * edgeReject * (0.48 + 0.52 * contourGuard);

                    // Low-frequency chroma evening (calms blotches & redness naturally)
                    float chromaMix = clamp(baseW * uSmooth * 0.72, 0.0, 0.75);
                    vec3 evenChroma = mix(cleanChroma, blurChroma, chromaMix);

                    // Gentler mid-tone luma evening (preserves 3D cheekbones & nose bridge)
                    float lumaMix = clamp(baseW * uSmooth * 0.44, 0.0, 0.50);
                    float evenY = mix(srcLuma, blurLuma, lumaMix);

                    // Soft-knee authentic micro-pore retention (ZERO fake grain!)
                    float poreKeep = clamp(0.58 + (1.0 - uSmooth) * 0.28, 0.42, 0.88);
                    float noiseFloor = smoothstep(0.002, 0.010, absDetail);
                    float blemishDamp = 1.0 - smoothstep(0.030, 0.075, absDetail) * (0.65 * uSmooth);
                    float keptPore = clamp(detailY * noiseFloor * blemishDamp * poreKeep, -0.040, 0.040);
                    float finalY = mix(srcLuma, evenY + keptPore, baseW * (0.35 + 0.65 * uSmooth));

                    vec3 realSkin = clamp(vec3(finalY) + evenChroma, 0.0, 1.0);

                    // Local redness tamer
                    float excessRed = max((src.r - src.g) - (blur.r - blur.g) - 0.014, 0.0);
                    realSkin.r -= excessRed * 0.55 * baseW * uSmooth;

                    outColor = clamp(realSkin, 0.0, 1.0);
                }

                // 3) Edge-gated micro-clarity (crisp eyes, brows, hair; NEVER amplifies flat wall noise!)
                if (uClarity > 0.01 && skinMask < 0.40) {
                    float nonSkinW = clamp(1.0 - skinMask * 2.5, 0.0, 1.0);
                    float edgeGate = smoothstep(0.018, 0.048, absDetail) * (1.0 - smoothstep(0.10, 0.22, absDetail));
                    vec3 detail = clamp(diffVec, vec3(-0.045), vec3(0.045));
                    outColor += detail * (uClarity * 0.36 * nonSkinW * edgeGate);
                }
            }

            // Narrow midtone radiance lift (brightens tired skin without washing shadows/highlights)
            if (uBrighten > 0.01 && skinMask > 0.01) {
                float yOut = clamp(dot(outColor, W_LUMA), 0.0, 1.0);
                float midBell = pow(max(4.0 * yOut * (1.0 - yOut), 0.0), 1.35);
                outColor += vec3(uBrighten * 0.082 * midBell * skinMask);
            }

            // Soft-knee T-zone highlight roll-off (controls forehead/nose oil glare naturally)
            if (uDeShine > 0.01 && skinMask > 0.10) {
                float yOut = dot(outColor, W_LUMA);
                if (yOut > 0.66) {
                    float excess = yOut - 0.66;
                    float compressed = excess / (1.0 + excess * (2.6 * uDeShine));
                    float targetY = 0.66 + compressed;
                    float rollAmt = (yOut - targetY) * skinMask * (0.45 + 0.55 * uDeShine);
                    outColor -= vec3(rollAmt);
                }
            }

            // Subtle balanced healthy warmth on skin only (avoids indoor yellow/orange cast)
            if (uWarmth > 0.01 && skinMask > 0.01) {
                outColor += vec3(0.020, 0.007, -0.008) * (uWarmth * skinMask);
            }

            // Optional white-balance temperature slider
            if (abs(uTemperature) > 0.01) {
                outColor += vec3(uTemperature * 0.042, uTemperature * 0.006, -uTemperature * 0.048);
            }

            // Photographic S-curve keeps hair/eyes/brows deep black & 3D contours crisp
            float sCurveAmt = clamp(0.045 + uSmooth * 0.040 + uBrighten * 0.025, 0.0, 0.12);
            outColor = applySoftSCurve(outColor, sCurveAmt);

            gl_FragColor = vec4(clamp(outColor, 0.0, 1.0), 1.0);
        }
    """
}
