package com.example.engine

/**
 * Natural "Real Skin" 3-pass OpenGL ES 2.0 portrait retouching shader.
 *
 * Designed specifically to look like **authentic healthy human skin** rather than a
 * plastic/waxy camera filter by combining studio portrait retouching techniques:
 * 1. **Chroma-vs-Luma Frequency Separation**: Evens out blotchy color/redness stronger
 *    than luminance so 3D facial depth, cheekbones, & nose bridge stay completely natural.
 * 2. **Natural Micro-Pore Retention**: Preserves subtle clamped high-frequency skin grain
 *    (`src - blur`) inside smoothed areas so pores remain believable up close.
 * 3. **Red-Blemish Tamer**: Softly calms local reddish acne/irritation spikes vs neighbors.
 * 4. **Midtone Bell Radiance**: Brightens tired dull midtones while keeping deep shadows
 *    and specular highlights grounded (zero glowing haze or flat washout).
 * 5. **Subtle Organic Micro-Grain**: Prevents flat waxy banding on smoothed cheeks.
 *
 * Runs at 30–60 fps on both 32-bit and 64-bit Android GPUs (only 1 OES + 1 RGBA fetch/px).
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
            if (y < 0.10 || y > 0.96) return 0.0;
            float maxC = max(rgb.r, max(rgb.g, rgb.b));
            float minC = min(rgb.r, min(rgb.g, rgb.b));
            float sat = maxC - minC;
            if (sat < 0.055) return 0.0;
            if (rgb.r <= rgb.g * 0.98 || rgb.r <= rgb.b * 1.02) return 0.0;

            float cb = 0.5 - 0.168736 * rgb.r - 0.331264 * rgb.g + 0.5 * rgb.b;
            float cr = 0.5 + 0.5 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b;

            float wCb = smoothstep(0.28, 0.36, cb) * (1.0 - smoothstep(0.49, 0.545, cb));
            float wCr = smoothstep(0.485, 0.54, cr) * (1.0 - smoothstep(0.68, 0.74, cr));
            float wLuma = smoothstep(0.10, 0.24, y) * (1.0 - smoothstep(0.90, 0.98, y));
            float wSat = smoothstep(0.055, 0.13, sat);
            return clamp(wCb * wCr * wLuma * wSat, 0.0, 1.0);
        }

        // Ultra-subtle organic camera grain (breaks waxy banding on smoothed skin)
        float organicGrain(vec2 uv) {
            float n = fract(sin(dot(uv * 1234.56, vec2(12.9898, 78.233))) * 43758.5453);
            return n - 0.5;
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

                if (uSmooth > 0.01 && skinMask > 0.01) {
                    // Gaussian bilateral range weight — keeps eyes, brows, hair, lips, glasses sharp
                    float colorDist = length(diffVec);
                    float sigma = 0.068 + uSmooth * 0.082;
                    float rangeW = exp(-(colorDist * colorDist) / (2.0 * sigma * sigma));
                    float contourGuard = smoothstep(0.14, 0.30, srcLuma);
                    float baseW = skinMask * rangeW * (0.45 + 0.55 * contourGuard);

                    // 1) Stronger CHROMA evening (removes blotches, redness, dull patches naturally)
                    vec3 srcChroma = src - vec3(srcLuma);
                    vec3 blurChroma = blur - vec3(blurLuma);
                    float chromaMix = clamp(baseW * uSmooth * 0.80, 0.0, 0.82);
                    vec3 evenChroma = mix(srcChroma, blurChroma, chromaMix);

                    // 2) Gentler LUMA smoothing + micro-pore preservation (prevents plastic/wax look!)
                    float lumaMix = clamp(baseW * uSmooth * 0.52, 0.0, 0.58);
                    float evenLuma = mix(srcLuma, blurLuma, lumaMix);

                    // Retain subtle natural skin pore texture (clamped so harsh acne spots stay calm)
                    float poreKeep = 0.30 + (1.0 - uSmooth) * 0.25;
                    float microPore = clamp(srcLuma - blurLuma, -0.022, 0.022) * poreKeep * baseW;

                    vec3 realSkin = clamp(vec3(evenLuma + microPore) + evenChroma, 0.0, 1.0);

                    // 3) Subtle local redness tamer (calms red spots gently vs surrounding skin)
                    float srcRedness = src.r - src.g;
                    float blurRedness = blur.r - blur.g;
                    float excessRed = max(srcRedness - blurRedness - 0.012, 0.0);
                    realSkin.r -= excessRed * 0.55 * baseW * uSmooth;

                    // 4) Ultra-faint organic grain strictly inside smoothed skin to avoid waxy sheen
                    realSkin += vec3(organicGrain(vScreenCoord) * 0.010 * baseW * uSmooth);

                    outColor = clamp(realSkin, 0.0, 1.0);
                }

                // Clamped gentle clarity on eyes, eyebrows, hair, glasses, & uniform (no lamp halos)
                if (uClarity > 0.01 && skinMask < 0.65) {
                    float nonSkinW = 1.0 - skinMask * 0.90;
                    vec3 detail = clamp(diffVec, vec3(-0.048), vec3(0.048));
                    float edgeFade = 1.0 - smoothstep(0.08, 0.22, abs(dot(diffVec, W_LUMA)));
                    outColor += detail * (uClarity * 0.62 * nonSkinW * edgeFade);
                }
            }

            // Midtone-only bell curve radiance lift (brightens tired skin while preserving real shadows)
            if (uBrighten > 0.01 && skinMask > 0.01) {
                float yOut = clamp(dot(outColor, W_LUMA), 0.0, 1.0);
                float midBell = 4.0 * yOut * (1.0 - yOut);
                float lift = uBrighten * 0.145 * midBell * skinMask;
                outColor += vec3(lift);
            }

            // Very natural subtle healthy warmth on skin only (never orange/painted)
            if (uWarmth > 0.01 && skinMask > 0.01) {
                outColor += vec3(0.032, 0.010, -0.011) * (uWarmth * skinMask);
            }

            // Gentle T-zone glare / oil roll-off on shiny forehead & nose
            if (uDeShine > 0.01 && skinMask > 0.15 && srcLuma > 0.68) {
                float reduceAmt = (srcLuma - 0.68) * uDeShine * 0.30 * skinMask;
                outColor -= vec3(reduceAmt);
            }

            // Subtle white balance shift
            if (abs(uTemperature) > 0.01) {
                outColor += vec3(uTemperature * 0.055, uTemperature * 0.010, -uTemperature * 0.062);
            }

            // Tiny photographic contrast anchor keeps facial contours crisp and real
            if (uBrighten > 0.10 || uSmooth > 0.30) {
                float contrast = 1.0 + uBrighten * 0.04 + uSmooth * 0.03;
                outColor = (outColor - 0.5) * contrast + 0.5;
            }

            gl_FragColor = vec4(clamp(outColor, 0.0, 1.0), 1.0);
        }
    """
}
