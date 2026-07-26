// Fragment shader for ICC passthrough windows.
//
// When an ICC profile is active on the output, the hardware applies a 3-stage color
// pipeline to whatever the compositor writes to the framebuffer:
//
//     panel = GAMMA_LUT( CTM( DEGAMMA_LUT( shader_output ) ) )
//
// where DEGAMMA_LUT is the sRGB EOTF (encoded → linear), CTM converts sRGB linear to
// display-native linear, and GAMMA_LUT re-encodes with the display's TRC⁻¹ followed by
// the profile's vcgt calibration ramp. For a color-managed app (mpv, Krita, Firefox
// with CMS) the pixel `p` it writes is *already* the signal it wants to reach the
// display (the app expects the calibration ramp to apply, as it would on any system).
// So we need the shader to produce `s` such that the pipeline outputs vcgt(p):
//
//     GAMMA_LUT( CTM( DEGAMMA_LUT(s) ) ) = vcgt(p)
//   ⇒ CTM( DEGAMMA_LUT(s) ) = display_eotf(p)             // GAMMA_LUT = vcgt ∘ TRC⁻¹
//   ⇒ DEGAMMA_LUT(s) = ctm_inverse · display_eotf(p)      // invert CTM
//   ⇒ s = srgb_oetf( ctm_inverse · display_eotf(p) )      // invert DEGAMMA_LUT
//
// So the shader: linearises with the **display** TRC (not sRGB!), multiplies by the
// inverse CTM, then re-encodes with the **sRGB** OETF (matching the hardware DEGAMMA).
// The display EOTF is evaluated exactly from the profile's parametric coefficients
// (generalised ICC type 4), so the cancellation of the GAMMA_LUT is exact for gamma
// and parametric TRCs; sampled TRCs use a fitted power exponent as an approximation.
//
// When the CRTC lacks CTM/DEGAMMA support the hardware pipeline is a single composed
// GAMMA_LUT; the CPU side then passes an identity ctm_inverse and the same math holds.

#version 100

//_DEFINES_

#if defined(EXTERNAL)
#extension GL_OES_EGL_image_external : require
#endif

precision highp float;

#if defined(EXTERNAL)
uniform samplerExternalOES tex;
#else
uniform sampler2D tex;
#endif

uniform float alpha;
varying vec2 v_coords;

#if defined(DEBUG_FLAGS)
uniform float tint;
#endif

// Inverse of the DRM CTM (display-native linear → sRGB linear), column-major.
// Identity when the hardware CTM is not in use.
uniform mat3 icc_ctm_inverse;

// Per-channel display EOTF as ICC parametric coefficients (components = R, G, B):
//   linear = x >= d ? pow(a*x + b, g) + e : c*x + f
uniform vec3 icc_eotf_g;
uniform vec3 icc_eotf_a;
uniform vec3 icc_eotf_b;
uniform vec3 icc_eotf_c;
uniform vec3 icc_eotf_d;
uniform vec3 icc_eotf_e;
uniform vec3 icc_eotf_f;

float eotf_channel(float x, float g, float a, float b, float c, float d, float e, float f) {
    if (x >= d) {
        return pow(max(a * x + b, 0.0), g) + e;
    } else {
        return c * x + f;
    }
}

// Display TRC EOTF (encoded → linear), exact per-channel parametric evaluation.
vec3 display_to_linear(vec3 v) {
    v = clamp(v, 0.0, 1.0);
    return vec3(
        eotf_channel(v.r, icc_eotf_g.r, icc_eotf_a.r, icc_eotf_b.r, icc_eotf_c.r,
                     icc_eotf_d.r, icc_eotf_e.r, icc_eotf_f.r),
        eotf_channel(v.g, icc_eotf_g.g, icc_eotf_a.g, icc_eotf_b.g, icc_eotf_c.g,
                     icc_eotf_d.g, icc_eotf_e.g, icc_eotf_f.g),
        eotf_channel(v.b, icc_eotf_g.b, icc_eotf_a.b, icc_eotf_b.b, icc_eotf_c.b,
                     icc_eotf_d.b, icc_eotf_e.b, icc_eotf_f.b)
    );
}

// sRGB OETF: linear → encoded. Matches what hardware DEGAMMA_LUT inverts.
float linear_to_srgb_channel(float c) {
    c = clamp(c, 0.0, 1.0);
    if (c <= 0.0031308) {
        return c * 12.92;
    } else {
        return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    }
}

vec3 linear_to_srgb(vec3 c) {
    return vec3(
        linear_to_srgb_channel(c.r),
        linear_to_srgb_channel(c.g),
        linear_to_srgb_channel(c.b)
    );
}

void main() {
    vec4 color = texture2D(tex, v_coords);
#if defined(NO_ALPHA)
    color = vec4(color.rgb, 1.0);
#endif

    // Wayland surfaces use premultiplied alpha. Work on straight-alpha for the colour
    // math (linearisation and the CTM are non-linear / not alpha-affine), then re-multiply.
    float a = color.a;
    vec3 rgb = (a > 0.0) ? color.rgb / a : vec3(0.0);

    // Linearise with the display TRC, undo the CTM, re-encode with the sRGB OETF that
    // the hardware DEGAMMA_LUT inverts.
    rgb = display_to_linear(rgb);
    rgb = icc_ctm_inverse * rgb;
    rgb = linear_to_srgb(rgb);

    color = vec4(rgb * a, a);
    color = color * alpha;

#if defined(DEBUG_FLAGS)
    if (tint == 1.0)
        color = vec4(0.0, 0.0, 0.2, 0.2) + color * 0.8;
#endif

    gl_FragColor = color;
}
