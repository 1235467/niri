/// Minimal ICC v2/v4 profile parser → DRM DEGAMMA_LUT, CTM, GAMMA_LUT blobs.
///
/// Supports matrix/shaper profiles (the common case for display profiles):
///   - rXYZ/gXYZ/bXYZ   primary chromaticities in D50 XYZ
///   - rTRC/gTRC/bTRC   transfer function: parametricCurve or curveType
///   - vcgt             calibration ramp (composed into the GAMMA_LUT)
///
/// The produced blobs can be fed directly to DRM CRTC properties via drm_ffi.
///
/// Full pipeline applied by the KMS hardware (when the CRTC supports all three stages):
///   [sRGB compositor output]
///     → DEGAMMA_LUT  (remove sRGB EOTF → linear light)
///     → CTM          (3×3 matrix: sRGB primaries → display primaries, in linear light)
///     → GAMMA_LUT    (apply display TRC⁻¹, then the vcgt calibration ramp → panel signal)
///     → [panel]
///
/// When the CRTC lacks CTM or DEGAMMA_LUT support, we fall back to a TRC-only mode: a
/// single GAMMA_LUT composing sRGB-EOTF → display-TRC⁻¹ → vcgt. Gamut mapping is skipped
/// (applying the CTM to gamma-encoded values would be mathematically wrong), and the
/// passthrough parameters use an identity matrix so the shader cancels exactly what the
/// hardware applies.
use std::path::Path;

use tracing::warn;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Packed DRM DEGAMMA / GAMMA LUT entry (`drm_color_lut`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrmColorLut {
    pub red: u16,
    pub green: u16,
    pub blue: u16,
    pub reserved: u16,
}

/// DRM CTM blob (`drm_color_ctm`): 3×3 matrix in S31.32 fixed-point, row-major.
/// Encoding: bit 63 = sign, bits 62:32 = integer part, bits 31:0 = fraction.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrmColorCtm {
    pub matrix: [u64; 9],
}

/// Parameters consumed by the GPU-side ICC passthrough shader.
///
/// Carried alongside an output whenever an ICC profile is active, so passthrough windows
/// (mpv, Krita, Firefox with CMS) can be rendered through a shader that pre-cancels the
/// hardware color pipeline (DEGAMMA → CTM → GAMMA).
#[derive(Debug, Clone, Copy)]
pub struct IccPassthroughParams {
    /// Inverse of the DRM CTM, row-major (display-linear → sRGB-linear). Identity when the
    /// hardware CTM is not in use (TRC-only fallback mode).
    pub ctm_inverse: [f32; 9],
    /// Per-channel display EOTF as ICC parametric-curve coefficients [g, a, b, c, d, e, f]:
    /// `linear = x >= d ? (a·x + b)^g + e : c·x + f`.
    ///
    /// Exact for gamma and parametric TRCs; sampled curves fall back to a least-squares
    /// power fit. The vcgt calibration ramp needs no cancellation here: a color-managed app
    /// expects its output to pass through the calibration ramp, and the GAMMA_LUT composes
    /// vcgt *after* TRC⁻¹, so canceling TRC⁻¹ alone leaves exactly vcgt applied.
    pub eotf_params: [[f32; 7]; 3],
}

pub struct IccTransforms {
    /// DEGAMMA_LUT: 1D LUT removing sRGB EOTF (linearise input).
    /// Length matches the CRTC's `DEGAMMA_LUT_SIZE`; values are u16 (0..=65535 = 0.0..=1.0).
    /// `None` in TRC-only fallback mode (the property, if present, should be cleared).
    pub degamma: Option<Vec<DrmColorLut>>,
    /// CTM: sRGB linear → display-primary linear transform.
    /// `None` in TRC-only fallback mode (the property, if present, should be cleared).
    pub ctm: Option<DrmColorCtm>,
    /// GAMMA_LUT. In full mode: linear input → display TRC⁻¹ → vcgt. In TRC-only fallback
    /// mode: sRGB-encoded input → sRGB EOTF → display TRC⁻¹ → vcgt, composed into one LUT.
    /// Length matches the CRTC's `GAMMA_LUT_SIZE`.
    pub gamma: Vec<DrmColorLut>,
    /// See [`IccPassthroughParams::ctm_inverse`].
    pub ctm_inverse: [f32; 9],
    /// See [`IccPassthroughParams::eotf_params`].
    pub eotf_params: [[f32; 7]; 3],
}

impl IccTransforms {
    pub fn passthrough_params(&self) -> IccPassthroughParams {
        IccPassthroughParams {
            ctm_inverse: self.ctm_inverse,
            eotf_params: self.eotf_params,
        }
    }
}

/// Parse an ICC profile from a file and compute the DRM transforms.
///
/// `gamma_size` must be the CRTC's reported `GAMMA_LUT_SIZE`. `degamma_size` must be the
/// CRTC's `DEGAMMA_LUT_SIZE`, or `None` when the CRTC has no DEGAMMA_LUT. `ctm_supported`
/// says whether the CRTC has a CTM property. When either CTM or DEGAMMA is unsupported,
/// the result is in TRC-only fallback mode (see [`IccTransforms`]).
pub fn load_icc(
    path: &Path,
    degamma_size: Option<usize>,
    ctm_supported: bool,
    gamma_size: usize,
) -> anyhow::Result<IccTransforms> {
    let data = std::fs::read(path)?;
    let profile = IccProfile::parse(&data)?;
    profile.into_drm_transforms(degamma_size, ctm_supported, gamma_size)
}

// ---------------------------------------------------------------------------
// S31.32 encoding
// ---------------------------------------------------------------------------

fn f64_to_s31_32(x: f64) -> u64 {
    // Sign-magnitude, per the kernel's drm_color_ctm doc (not two's complement).
    if x >= 0.0 {
        (x * (1u64 << 32) as f64) as u64
    } else {
        let mag = (-x * (1u64 << 32) as f64) as u64;
        (1u64 << 63) | mag
    }
}

// ---------------------------------------------------------------------------
// 3×3 matrix helpers (row-major, f64)
// ---------------------------------------------------------------------------

type Mat3 = [f64; 9];

const MAT3_IDENTITY_F32: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [0f64; 9];
    for row in 0..3 {
        for col in 0..3 {
            out[row * 3 + col] =
                a[row * 3] * b[col] + a[row * 3 + 1] * b[3 + col] + a[row * 3 + 2] * b[6 + col];
        }
    }
    out
}

/// Invert a 3×3 matrix via cofactors.
fn mat3_inv(m: &Mat3) -> anyhow::Result<Mat3> {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if det.abs() < 1e-12 {
        anyhow::bail!("ICC matrix is singular (det={det})");
    }
    let inv_det = 1.0 / det;
    Ok([
        (m[4] * m[8] - m[5] * m[7]) * inv_det,
        (m[2] * m[7] - m[1] * m[8]) * inv_det,
        (m[1] * m[5] - m[2] * m[4]) * inv_det,
        (m[5] * m[6] - m[3] * m[8]) * inv_det,
        (m[0] * m[8] - m[2] * m[6]) * inv_det,
        (m[2] * m[3] - m[0] * m[5]) * inv_det,
        (m[3] * m[7] - m[4] * m[6]) * inv_det,
        (m[1] * m[6] - m[0] * m[7]) * inv_det,
        (m[0] * m[4] - m[1] * m[3]) * inv_det,
    ])
}

// sRGB primaries + D65 white → D50 XYZ (Bradford-adapted, IEC 61966-2-1 values)
// This is the standard matrix used in ICC sRGB profiles.
const SRGB_TO_XYZ_D50: Mat3 = [
    0.4360747, 0.3850649, 0.1430804, // row 0: X
    0.2225045, 0.7168786, 0.0606169, // row 1: Y
    0.0139322, 0.0971045, 0.7141733, // row 2: Z
];

// ---------------------------------------------------------------------------
// sRGB transfer functions
// ---------------------------------------------------------------------------

/// sRGB EOTF: encoded → linear (removes gamma, "degamma").
fn srgb_eotf(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

// ---------------------------------------------------------------------------
// ICC parsing
// ---------------------------------------------------------------------------

/// Cap for sampled tables (TRC 'curv' and vcgt entry counts) so a malformed or malicious
/// profile can't drive a multi-gigabyte allocation. Real display LUTs are ≤ 4096 entries.
const MAX_TABLE_ENTRIES: usize = 1 << 20;

/// Represents a 1D transfer curve from an ICC profile.
enum Trc {
    /// Gamma-only curve (parameter[0] = gamma exponent).
    Gamma(f64),
    /// ICCv4 parametricCurve, type 1: y = x^g  (g=params[0])
    /// type 3: y = (a*x+b)^g + c  (g,a,b,c,d = params[0..5])
    Parametric(Vec<f64>),
    /// Sampled curve: N evenly-spaced u16 samples from the profile.
    Sampled(Vec<u16>),
    /// Identity (gamma = 1.0).
    Identity,
}

impl Trc {
    /// Evaluate the TRC at normalised input x ∈ [0, 1], returning linear value.
    fn eotf(&self, x: f64) -> f64 {
        match self {
            Trc::Identity => x,
            Trc::Gamma(g) => x.powf(*g),
            Trc::Parametric(p) => {
                match p.len() {
                    1 => x.powf(p[0]),
                    3 => {
                        // type 1: (a*x+b)^g  if x >= -b/a, else 0
                        let g = p[0];
                        let a = p[1];
                        let b = p[2];
                        let t = -b / a;
                        if x >= t {
                            (a * x + b).max(0.0).powf(g)
                        } else {
                            0.0
                        }
                    }
                    4 => {
                        // type 2: (a*x+b)^g + c
                        let g = p[0];
                        let a = p[1];
                        let b = p[2];
                        let c = p[3];
                        (a * x + b).max(0.0).powf(g) + c
                    }
                    5 => {
                        // type 3: IEC-like (sRGB shape)
                        // x >= d: (a*x+b)^g
                        // x <  d: c*x
                        let g = p[0];
                        let a = p[1];
                        let b = p[2];
                        let c = p[3];
                        let d = p[4];
                        if x >= d {
                            (a * x + b).max(0.0).powf(g)
                        } else {
                            c * x
                        }
                    }
                    7 => {
                        // type 4: (a*x+b)^g + e  or  c*x+f
                        let g = p[0];
                        let a = p[1];
                        let b = p[2];
                        let c = p[3];
                        let d = p[4];
                        let e = p[5];
                        let f = p[6];
                        if x >= d {
                            (a * x + b).max(0.0).powf(g) + e
                        } else {
                            c * x + f
                        }
                    }
                    _ => x, // unknown, treat as identity
                }
            }
            Trc::Sampled(samples) => {
                let n = samples.len();
                if n == 0 {
                    return x;
                }
                let scaled = x * (n - 1) as f64;
                let lo = scaled.floor() as usize;
                let hi = (lo + 1).min(n - 1);
                let frac = scaled - lo as f64;
                let a = samples[lo] as f64 / 65535.0;
                let b = samples[hi] as f64 / 65535.0;
                a + (b - a) * frac
            }
        }
    }

    /// Evaluate the inverse TRC (OETF) at linear input x → encoded value.
    /// Used for GAMMA_LUT (re-encode to display's transfer function).
    fn oetf(&self, x: f64) -> f64 {
        match self {
            Trc::Identity => x,
            Trc::Gamma(g) => {
                if *g <= 0.0 {
                    x
                } else {
                    x.max(0.0).powf(1.0 / g)
                }
            }
            // For parametric and sampled, invert numerically via binary search.
            other => {
                // OETF(y) = x  where EOTF(x) = y
                // monotone → binary search
                let mut lo = 0.0f64;
                let mut hi = 1.0f64;
                for _ in 0..52 {
                    let mid = (lo + hi) * 0.5;
                    if other.eotf(mid) < x {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                (lo + hi) * 0.5
            }
        }
    }
}

/// Express a TRC's EOTF as ICC parametric-type-4 coefficients [g, a, b, c, d, e, f]:
/// `linear = x >= d ? (a·x + b)^g + e : c·x + f`.
///
/// Exact for Identity, Gamma and all parametric types (0–4 are special cases of type 4).
/// Sampled curves are approximated with a least-squares power fit (see [`estimate_gamma`]).
fn trc_eotf_params(trc: &Trc) -> [f64; 7] {
    match trc {
        Trc::Identity => [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        Trc::Gamma(g) => [*g, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        Trc::Parametric(p) => match p.len() {
            1 => [p[0], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            3 => {
                // type 1: below -b/a the curve is 0.
                let d = if p[1] != 0.0 { -p[2] / p[1] } else { 0.0 };
                [p[0], p[1], p[2], 0.0, d, 0.0, 0.0]
            }
            4 => {
                // type 2: below -b/a the curve is the constant c.
                let d = if p[1] != 0.0 { -p[2] / p[1] } else { 0.0 };
                [p[0], p[1], p[2], 0.0, d, p[3], p[3]]
            }
            5 => [p[0], p[1], p[2], p[3], p[4], 0.0, 0.0],
            7 => [p[0], p[1], p[2], p[3], p[4], p[5], p[6]],
            _ => [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        Trc::Sampled(_) => [estimate_gamma(trc), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
}

/// The vcgt calibration ramp: signal → signal, applied by calibration software as the video
/// card gamma table. Display profiles from calibration tools (DisplayCAL, ArgyllCMS)
/// describe the display *with this ramp loaded*, so it must be composed into the GAMMA_LUT.
enum Vcgt {
    /// Per-channel sampled ramps (r, g, b).
    Table([Vec<u16>; 3]),
    /// Per-channel (gamma, min, max): y = min + (max − min) · x^gamma.
    Formula([[f64; 3]; 3]),
}

impl Vcgt {
    /// Evaluate the ramp for channel `ch` at x ∈ [0, 1].
    fn eval(&self, ch: usize, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        match self {
            Vcgt::Table(tables) => {
                let t = &tables[ch];
                let n = t.len();
                if n < 2 {
                    return x;
                }
                let scaled = x * (n - 1) as f64;
                let lo = scaled.floor() as usize;
                let hi = (lo + 1).min(n - 1);
                let frac = scaled - lo as f64;
                let a = t[lo] as f64 / 65535.0;
                let b = t[hi] as f64 / 65535.0;
                a + (b - a) * frac
            }
            Vcgt::Formula(f) => {
                let [gamma, min, max] = f[ch];
                min + (max - min) * x.powf(gamma)
            }
        }
    }
}

struct IccProfile {
    /// Row-major: row 0 = [rX, gX, bX], row 1 = [rY, gY, bY], row 2 = [rZ, gZ, bZ]
    xyz_matrix: Mat3,
    trc_r: Trc,
    trc_g: Trc,
    trc_b: Trc,
    vcgt: Option<Vcgt>,
}

fn read_u8(data: &[u8], offset: usize) -> anyhow::Result<u8> {
    data.get(offset)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("ICC: out of bounds at offset {offset}"))
}

fn read_u32(data: &[u8], offset: usize) -> anyhow::Result<u32> {
    data.get(offset..offset + 4)
        .ok_or_else(|| anyhow::anyhow!("ICC: out of bounds at offset {offset}"))?
        .try_into()
        .map(u32::from_be_bytes)
        .map_err(|_| anyhow::anyhow!("ICC: slice conversion failed"))
}

fn read_u16(data: &[u8], offset: usize) -> anyhow::Result<u16> {
    data.get(offset..offset + 2)
        .ok_or_else(|| anyhow::anyhow!("ICC: out of bounds at offset {offset}"))?
        .try_into()
        .map(u16::from_be_bytes)
        .map_err(|_| anyhow::anyhow!("ICC: slice conversion failed"))
}

fn read_s15f16(data: &[u8], offset: usize) -> anyhow::Result<f64> {
    let raw = read_u32(data, offset)? as i32;
    Ok(raw as f64 / 65536.0)
}

fn read_sig(data: &[u8], offset: usize) -> anyhow::Result<&[u8]> {
    data.get(offset..offset + 4)
        .ok_or_else(|| anyhow::anyhow!("ICC: out of bounds at offset {offset}"))
}

fn read_xyz_tag(data: &[u8], offset: usize, size: usize) -> anyhow::Result<[f64; 3]> {
    if size < 20 {
        anyhow::bail!("ICC XYZType tag too small");
    }
    let sig = read_sig(data, offset)?;
    if sig != b"XYZ " {
        anyhow::bail!("ICC: expected XYZ tag type, got {:?}", sig);
    }
    let x = read_s15f16(data, offset + 8)?;
    let y = read_s15f16(data, offset + 12)?;
    let z = read_s15f16(data, offset + 16)?;
    Ok([x, y, z])
}

fn read_trc_tag(data: &[u8], offset: usize, size: usize) -> anyhow::Result<Trc> {
    if size < 8 {
        anyhow::bail!("ICC TRC tag too small");
    }
    let sig = read_sig(data, offset)?;

    if sig == b"para" {
        // parametricCurveType
        let func_type = read_u16(data, offset + 8)?;
        let n_params = match func_type {
            0 => 1usize,
            1 => 3,
            2 => 4,
            3 => 5,
            4 => 7,
            _ => anyhow::bail!("ICC: unknown parametric curve type {func_type}"),
        };
        let mut params = Vec::with_capacity(n_params);
        for i in 0..n_params {
            params.push(read_s15f16(data, offset + 12 + i * 4)?);
        }
        return Ok(Trc::Parametric(params));
    }

    if sig == b"curv" {
        let count = read_u32(data, offset + 8)? as usize;
        if count == 0 {
            return Ok(Trc::Identity);
        }
        if count == 1 {
            // Single u8.8 fixed-point value = gamma exponent
            let val = read_u16(data, offset + 12)?;
            return Ok(Trc::Gamma(val as f64 / 256.0));
        }
        if count > MAX_TABLE_ENTRIES {
            anyhow::bail!("ICC: curve table too large ({count} entries)");
        }
        // Sampled curve
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            samples.push(read_u16(data, offset + 12 + i * 2)?);
        }
        return Ok(Trc::Sampled(samples));
    }

    anyhow::bail!("ICC: unknown TRC tag type {:?}", sig)
}

fn read_vcgt_tag(data: &[u8], offset: usize, size: usize) -> anyhow::Result<Vcgt> {
    if size < 12 {
        anyhow::bail!("ICC vcgt tag too small");
    }
    let sig = read_sig(data, offset)?;
    if sig != b"vcgt" {
        anyhow::bail!("ICC: expected vcgt tag type, got {:?}", sig);
    }

    match read_u32(data, offset + 8)? {
        // Table variant.
        0 => {
            let channels = read_u16(data, offset + 12)? as usize;
            let count = read_u16(data, offset + 14)? as usize;
            let entry_size = read_u16(data, offset + 16)? as usize;
            if channels != 1 && channels != 3 {
                anyhow::bail!("ICC vcgt: unsupported channel count {channels}");
            }
            if count < 2 || count > MAX_TABLE_ENTRIES {
                anyhow::bail!("ICC vcgt: bad entry count {count}");
            }
            if entry_size != 1 && entry_size != 2 {
                anyhow::bail!("ICC vcgt: unsupported entry size {entry_size}");
            }

            let base = offset + 18;
            let mut tables = Vec::with_capacity(3);
            for ch in 0..channels {
                let mut table = Vec::with_capacity(count);
                for i in 0..count {
                    let off = base + (ch * count + i) * entry_size;
                    let v = if entry_size == 2 {
                        read_u16(data, off)?
                    } else {
                        let b = read_u8(data, off)? as u16;
                        b << 8 | b
                    };
                    table.push(v);
                }
                tables.push(table);
            }
            if channels == 1 {
                let t = tables[0].clone();
                tables.push(t.clone());
                tables.push(t);
            }
            let [r, g, b] = <[Vec<u16>; 3]>::try_from(tables).unwrap();
            Ok(Vcgt::Table([r, g, b]))
        }
        // Formula variant: 9 × u16.16 fixed-point (per channel: gamma, min, max).
        1 => {
            let mut f = [[0f64; 3]; 3];
            for (ch, params) in f.iter_mut().enumerate() {
                for (k, param) in params.iter_mut().enumerate() {
                    *param = read_u32(data, offset + 12 + (ch * 3 + k) * 4)? as f64 / 65536.0;
                }
            }
            Ok(Vcgt::Formula(f))
        }
        other => anyhow::bail!("ICC vcgt: unknown variant {other}"),
    }
}

impl IccProfile {
    fn parse(data: &[u8]) -> anyhow::Result<Self> {
        if data.len() < 128 {
            anyhow::bail!("ICC: file too small ({} bytes)", data.len());
        }
        // Bytes 36-39: profile / device class signature
        // We accept 'mntr' (display) and 'scnr'/'spac'/'link'/'abst' as best-effort.
        let tag_count = read_u32(data, 128)? as usize;
        if data.len() < 132 + tag_count * 12 {
            anyhow::bail!("ICC: tag table truncated");
        }

        let mut r_xyz = None;
        let mut g_xyz = None;
        let mut b_xyz = None;
        let mut r_trc = None;
        let mut g_trc = None;
        let mut b_trc = None;
        let mut vcgt = None;

        for i in 0..tag_count {
            let base = 132 + i * 12;
            let tag = &data[base..base + 4];
            let offset = read_u32(data, base + 4)? as usize;
            let size = read_u32(data, base + 8)? as usize;

            match tag {
                b"rXYZ" => r_xyz = Some(read_xyz_tag(data, offset, size)?),
                b"gXYZ" => g_xyz = Some(read_xyz_tag(data, offset, size)?),
                b"bXYZ" => b_xyz = Some(read_xyz_tag(data, offset, size)?),
                b"rTRC" => r_trc = Some(read_trc_tag(data, offset, size)?),
                b"gTRC" => g_trc = Some(read_trc_tag(data, offset, size)?),
                b"bTRC" => b_trc = Some(read_trc_tag(data, offset, size)?),
                b"vcgt" => match read_vcgt_tag(data, offset, size) {
                    Ok(v) => vcgt = Some(v),
                    // A broken calibration tag shouldn't reject the whole profile, but
                    // silently dropping it would apply the profile wrong — make it loud.
                    Err(err) => warn!("ignoring malformed vcgt tag in ICC profile: {err:?}"),
                },
                _ => {}
            }
        }

        let r = r_xyz.ok_or_else(|| anyhow::anyhow!("ICC: missing rXYZ"))?;
        let g = g_xyz.ok_or_else(|| anyhow::anyhow!("ICC: missing gXYZ"))?;
        let b = b_xyz.ok_or_else(|| anyhow::anyhow!("ICC: missing bXYZ"))?;

        // Build row-major XYZ matrix:
        //   col 0 = r primaries, col 1 = g primaries, col 2 = b primaries
        //   rows = X, Y, Z
        let xyz_matrix: Mat3 = [
            r[0], g[0], b[0], // X row
            r[1], g[1], b[1], // Y row
            r[2], g[2], b[2], // Z row
        ];

        Ok(Self {
            xyz_matrix,
            trc_r: r_trc.unwrap_or(Trc::Identity),
            trc_g: g_trc.unwrap_or(Trc::Identity),
            trc_b: b_trc.unwrap_or(Trc::Identity),
            vcgt,
        })
    }

    fn into_drm_transforms(
        self,
        degamma_size: Option<usize>,
        ctm_supported: bool,
        gamma_size: usize,
    ) -> anyhow::Result<IccTransforms> {
        anyhow::ensure!(gamma_size >= 2, "GAMMA_LUT_SIZE too small ({gamma_size})");

        let eotf_params = [
            trc_eotf_params(&self.trc_r).map(|v| v as f32),
            trc_eotf_params(&self.trc_g).map(|v| v as f32),
            trc_eotf_params(&self.trc_b).map(|v| v as f32),
        ];

        // Re-encode linear light for the panel: display TRC⁻¹, then the vcgt calibration
        // ramp (the profile describes the display *with* the ramp loaded).
        let encode = |trc: &Trc, ch: usize, linear: f64| -> u16 {
            let encoded = trc.oetf(linear);
            let with_vcgt = match &self.vcgt {
                Some(v) => v.eval(ch, encoded),
                None => encoded,
            };
            (with_vcgt.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
        };

        // Full mode needs both stages surrounding the CTM: DEGAMMA to feed it linear
        // values and GAMMA to re-encode. Without either, applying the CTM would operate
        // on gamma-encoded values, which is invalid — fall back to TRC-only correction.
        if let (Some(degamma_size), true) = (degamma_size, ctm_supported) {
            anyhow::ensure!(
                degamma_size >= 2,
                "DEGAMMA_LUT_SIZE too small ({degamma_size})"
            );

            // --- CTM ---
            // We want: display_linear = CTM × sRGB_linear
            // CTM = M_display^-1 × M_sRGB_D50
            // where M_display = self.xyz_matrix, M_sRGB_D50 = SRGB_TO_XYZ_D50
            let m_disp_inv = mat3_inv(&self.xyz_matrix)?;
            let ctm_mat = mat3_mul(&m_disp_inv, &SRGB_TO_XYZ_D50);

            let matrix = ctm_mat.map(f64_to_s31_32);
            let ctm = DrmColorCtm { matrix };

            // ctm_inverse: display→sRGB in linear light, used by the GPU-side passthrough
            // shader to counteract the DRM CTM for windows that manage their own color.
            let ctm_inverse = mat3_inv(&ctm_mat)?.map(|x| x as f32);

            // --- DEGAMMA_LUT: remove sRGB EOTF → linear ---
            let mut degamma = Vec::with_capacity(degamma_size);
            for i in 0..degamma_size {
                let x = i as f64 / (degamma_size - 1) as f64;
                let lin = srgb_eotf(x);
                let v = (lin.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                degamma.push(DrmColorLut {
                    red: v,
                    green: v,
                    blue: v,
                    reserved: 0,
                });
            }

            // --- GAMMA_LUT: linear → display TRC⁻¹ → vcgt ---
            let mut gamma = Vec::with_capacity(gamma_size);
            for i in 0..gamma_size {
                let x = i as f64 / (gamma_size - 1) as f64;
                gamma.push(DrmColorLut {
                    red: encode(&self.trc_r, 0, x),
                    green: encode(&self.trc_g, 1, x),
                    blue: encode(&self.trc_b, 2, x),
                    reserved: 0,
                });
            }

            Ok(IccTransforms {
                degamma: Some(degamma),
                ctm: Some(ctm),
                gamma,
                ctm_inverse,
                eotf_params,
            })
        } else {
            // TRC-only fallback: one composed GAMMA_LUT over sRGB-encoded input.
            // No gamut mapping; the passthrough matrix is identity accordingly.
            let mut gamma = Vec::with_capacity(gamma_size);
            for i in 0..gamma_size {
                let x = i as f64 / (gamma_size - 1) as f64;
                let lin = srgb_eotf(x);
                gamma.push(DrmColorLut {
                    red: encode(&self.trc_r, 0, lin),
                    green: encode(&self.trc_g, 1, lin),
                    blue: encode(&self.trc_b, 2, lin),
                    reserved: 0,
                });
            }

            Ok(IccTransforms {
                degamma: None,
                ctm: None,
                gamma,
                ctm_inverse: MAT3_IDENTITY_F32,
                eotf_params,
            })
        }
    }
}

/// Approximate the EOTF (encoded → linear) of a TRC as a single gamma exponent.
///
/// Exact for pure-power curves; for sampled curves, fits `linear = encoded^g` by
/// least-squares in log-log on a fixed sample grid (skipping the toe near 0 where any
/// linear segment dominates and would skew the exponent).
fn estimate_gamma(trc: &Trc) -> f64 {
    if let Trc::Gamma(g) = trc {
        return *g;
    }
    if matches!(trc, Trc::Identity) {
        return 1.0;
    }
    // Pure-power parametric (type 0): single exponent, no offset.
    if let Trc::Parametric(p) = trc {
        if p.len() == 1 {
            return p[0];
        }
    }

    // Log-log linear fit on a sample grid in [0.05, 1.0]:
    //   y = EOTF(x); fit  log(y) = g * log(x)  ⇒  g = Σ(log x · log y) / Σ(log x)²
    let mut num = 0.0;
    let mut den = 0.0;
    let n = 64;
    for i in 1..=n {
        let x = 0.05 + (1.0 - 0.05) * (i as f64) / (n as f64);
        let y = trc.eotf(x);
        if y <= 0.0 {
            continue;
        }
        let lx = x.ln();
        let ly = y.ln();
        num += lx * ly;
        den += lx * lx;
    }
    if den.abs() < 1e-12 {
        2.2
    } else {
        (num / den).clamp(1.0, 4.0)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference implementation of the shader's per-channel EOTF evaluation.
    fn eval_eotf_params(p: &[f64; 7], x: f64) -> f64 {
        let [g, a, b, c, d, e, f] = *p;
        if x >= d {
            (a * x + b).max(0.0).powf(g) + e
        } else {
            c * x + f
        }
    }

    fn no_vcgt(xyz_matrix: Mat3, trc: fn() -> Trc) -> IccProfile {
        IccProfile {
            xyz_matrix,
            trc_r: trc(),
            trc_g: trc(),
            trc_b: trc(),
            vcgt: None,
        }
    }

    #[test]
    fn s31_32_roundtrip() {
        for &v in &[0.0f64, 1.0, 0.5, -0.5, 2.5, -1.0] {
            let encoded = f64_to_s31_32(v);
            let sign = if encoded & (1 << 63) != 0 { -1.0 } else { 1.0 };
            let mag = (encoded & !(1u64 << 63)) as f64 / (1u64 << 32) as f64;
            let decoded = sign * mag;
            assert!((decoded - v).abs() < 1e-9, "v={v} decoded={decoded}");
        }
    }

    #[test]
    fn mat3_inv_identity() {
        let id: Mat3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let inv = mat3_inv(&id).unwrap();
        for i in 0..9 {
            assert!((inv[i] - id[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn identity_icc_ctm_is_near_identity() {
        // A "display" with sRGB primaries should give CTM ≈ identity.
        let profile = no_vcgt(SRGB_TO_XYZ_D50, || Trc::Identity);
        let t = profile.into_drm_transforms(Some(256), true, 256).unwrap();
        // Decode the 3×3 and check it's ≈ identity.
        let decode = |v: u64| -> f64 {
            let sign = if v & (1 << 63) != 0 { -1.0 } else { 1.0 };
            let mag = (v & !(1u64 << 63)) as f64 / (1u64 << 32) as f64;
            sign * mag
        };
        let m = t.ctm.unwrap().matrix;
        for row in 0..3 {
            for col in 0..3 {
                let expected = if row == col { 1.0 } else { 0.0 };
                let got = decode(m[row * 3 + col]);
                assert!(
                    (got - expected).abs() < 1e-4,
                    "ctm[{row},{col}] = {got} expected {expected}"
                );
            }
        }
    }

    #[test]
    fn estimate_gamma_pure_power() {
        // A pure-power TRC should round-trip exactly.
        assert!((estimate_gamma(&Trc::Gamma(2.2)) - 2.2).abs() < 1e-9);
        // Parametric type 0 is the same shape.
        assert!((estimate_gamma(&Trc::Parametric(vec![2.4])) - 2.4).abs() < 1e-9);
        // Identity = gamma 1.
        assert!((estimate_gamma(&Trc::Identity) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn eotf_params_match_trc_eotf() {
        // The parametric coefficients handed to the shader must evaluate to exactly the
        // same curve the GAMMA_LUT was built from (so cancellation is exact).
        let curves = [
            Trc::Identity,
            Trc::Gamma(2.2),
            Trc::Parametric(vec![2.4]),
            // Canonical sRGB (parametric type 3).
            Trc::Parametric(vec![2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045]),
            // Type 2 with an offset.
            Trc::Parametric(vec![2.0, 0.9, 0.1, 0.05]),
        ];
        for trc in &curves {
            let p = trc_eotf_params(trc);
            for i in 0..=100 {
                let x = i as f64 / 100.0;
                let direct = trc.eotf(x);
                let via_params = eval_eotf_params(&p, x);
                assert!(
                    (direct - via_params).abs() < 1e-9,
                    "mismatch at x={x}: eotf={direct} params={via_params}"
                );
            }
        }
    }

    #[test]
    fn lut_size_two_is_accepted() {
        // Smallest legal LUT size — make sure we don't underflow.
        let profile = no_vcgt(SRGB_TO_XYZ_D50, || Trc::Gamma(2.2));
        let t = profile.into_drm_transforms(Some(2), true, 2).unwrap();
        assert_eq!(t.degamma.unwrap().len(), 2);
        assert_eq!(t.gamma.len(), 2);
    }

    #[test]
    fn trc_only_fallback_when_ctm_unsupported() {
        for (degamma_size, ctm_supported) in [(None, true), (Some(256), false), (None, false)] {
            let profile = no_vcgt(SRGB_TO_XYZ_D50, || Trc::Gamma(2.2));
            let t = profile
                .into_drm_transforms(degamma_size, ctm_supported, 256)
                .unwrap();
            assert!(t.degamma.is_none());
            assert!(t.ctm.is_none());
            // The shader must not cancel a CTM that isn't applied.
            for (i, &v) in t.ctm_inverse.iter().enumerate() {
                let expected = if i % 4 == 0 { 1.0 } else { 0.0 };
                assert!((v - expected).abs() < 1e-9);
            }
            // Composed LUT: sRGB-encoded input → linear → display 2.2 encoding.
            let i = 128;
            let x = i as f64 / 255.0;
            let expected = srgb_eotf(x).powf(1.0 / 2.2);
            let got = t.gamma[i].red as f64 / 65535.0;
            assert!(
                (got - expected).abs() < 1e-3,
                "composed LUT: got {got} expected {expected}"
            );
        }
    }

    #[test]
    fn vcgt_composes_into_gamma_lut() {
        // Identity TRC + a vcgt ramp that halves the signal: GAMMA_LUT must be the ramp.
        let ramp: Vec<u16> = (0..256).map(|i| (i * 65535 / 255 / 2) as u16).collect();
        let profile = IccProfile {
            xyz_matrix: SRGB_TO_XYZ_D50,
            trc_r: Trc::Identity,
            trc_g: Trc::Identity,
            trc_b: Trc::Identity,
            vcgt: Some(Vcgt::Table([ramp.clone(), ramp.clone(), ramp])),
        };
        let t = profile.into_drm_transforms(Some(256), true, 256).unwrap();
        let mid = t.gamma[128].red as f64 / 65535.0;
        let expected = (128.0 / 255.0) / 2.0;
        assert!(
            (mid - expected).abs() < 1e-2,
            "vcgt not composed: got {mid} expected {expected}"
        );
    }

    #[test]
    fn vcgt_formula_eval() {
        let v = Vcgt::Formula([[1.0, 0.0, 1.0]; 3]);
        assert!((v.eval(0, 0.5) - 0.5).abs() < 1e-9);
        let v = Vcgt::Formula([[2.0, 0.0, 1.0]; 3]);
        assert!((v.eval(1, 0.5) - 0.25).abs() < 1e-9);
    }
}
