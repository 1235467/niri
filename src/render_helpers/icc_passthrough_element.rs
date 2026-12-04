use smithay::backend::renderer::element::surface::WaylandSurfaceRenderElement;
use smithay::backend::renderer::element::{Element, Id, Kind, RenderElement, UnderlyingStorage};
use smithay::backend::renderer::gles::{
    GlesError, GlesFrame, GlesRenderer, GlesTexProgram, Uniform, UniformValue,
};
use smithay::backend::renderer::utils::{CommitCounter, DamageSet, OpaqueRegions};
use smithay::utils::user_data::UserDataMap;
use smithay::utils::{Buffer, Physical, Rectangle, Scale, Transform};

use super::renderer::{AsGlesFrame as _, NiriRenderer};
use super::shaders::Shaders;
use crate::backend::tty::{TtyFrame, TtyRenderer, TtyRendererError};
use crate::icc::IccPassthroughParams;

/// Wraps a `WaylandSurfaceRenderElement` and pre-cancels the hardware ICC pipeline so that
/// color-managed windows (mpv, Krita, Firefox …) are not double-corrected.
///
/// The hardware applies `GAMMA(CTM(DEGAMMA(s)))` to whatever this shader writes. To make a
/// passthrough pixel `p` survive unchanged the shader writes
/// `linear_to_srgb( ctm_inverse · display_eotf(p) )` — linearising with the *display* TRC
/// (not sRGB) is what cancels the GAMMA_LUT alongside the CTM.
#[derive(Debug)]
pub struct IccPassthroughRenderElement<R: NiriRenderer> {
    inner: WaylandSurfaceRenderElement<R>,
    program: GlesTexProgram,
    params: IccPassthroughParams,
}

impl<R: NiriRenderer> IccPassthroughRenderElement<R> {
    pub fn new(
        elem: WaylandSurfaceRenderElement<R>,
        program: GlesTexProgram,
        params: IccPassthroughParams,
    ) -> Self {
        Self {
            inner: elem,
            program,
            params,
        }
    }

    pub fn shader(renderer: &mut R) -> Option<&GlesTexProgram> {
        Shaders::get(renderer).icc_passthrough.as_ref()
    }

    fn uniforms(&self) -> Vec<Uniform<'static>> {
        // ctm_inverse is stored row-major (see src/icc.rs); transpose to column-major on
        // the CPU, since GLES 2.0 requires transpose == false in glUniformMatrix3fv.
        let m = self.params.ctm_inverse;
        let col_major = [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];

        // Per-channel EOTF coefficients, one vec3 (R, G, B) per coefficient.
        let e = self.params.eotf_params;
        let coeff = |i: usize| UniformValue::_3f(e[0][i], e[1][i], e[2][i]);

        vec![
            Uniform::new(
                "icc_ctm_inverse",
                UniformValue::Matrix3x3 {
                    matrices: vec![col_major],
                    transpose: false,
                },
            ),
            Uniform::new("icc_eotf_g", coeff(0)),
            Uniform::new("icc_eotf_a", coeff(1)),
            Uniform::new("icc_eotf_b", coeff(2)),
            Uniform::new("icc_eotf_c", coeff(3)),
            Uniform::new("icc_eotf_d", coeff(4)),
            Uniform::new("icc_eotf_e", coeff(5)),
            Uniform::new("icc_eotf_f", coeff(6)),
        ]
    }
}

impl<R: NiriRenderer> Element for IccPassthroughRenderElement<R> {
    fn id(&self) -> &Id {
        self.inner.id()
    }

    fn current_commit(&self) -> CommitCounter {
        self.inner.current_commit()
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.inner.geometry(scale)
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        self.inner.src()
    }

    fn transform(&self) -> Transform {
        self.inner.transform()
    }

    fn damage_since(
        &self,
        scale: Scale<f64>,
        commit: Option<CommitCounter>,
    ) -> DamageSet<i32, Physical> {
        self.inner.damage_since(scale, commit)
    }

    fn opaque_regions(&self, _scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
        // We can't claim opaque regions because the shader may produce non-opaque results
        // (in practice the CTM is a linear transform that shouldn't add transparency, but
        // it's safest to be conservative here).
        OpaqueRegions::default()
    }

    fn alpha(&self) -> f32 {
        self.inner.alpha()
    }

    fn kind(&self) -> Kind {
        self.inner.kind()
    }
}

impl RenderElement<GlesRenderer> for IccPassthroughRenderElement<GlesRenderer> {
    fn draw(
        &self,
        frame: &mut GlesFrame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), GlesError> {
        frame.override_default_tex_program(self.program.clone(), self.uniforms());
        RenderElement::<GlesRenderer>::draw(
            &self.inner,
            frame,
            src,
            dst,
            damage,
            opaque_regions,
            cache,
        )?;
        frame.clear_tex_program_override();
        Ok(())
    }

    fn underlying_storage(&self, _renderer: &mut GlesRenderer) -> Option<UnderlyingStorage<'_>> {
        None
    }
}

impl<'render> RenderElement<TtyRenderer<'render>>
    for IccPassthroughRenderElement<TtyRenderer<'render>>
{
    fn draw(
        &self,
        frame: &mut TtyFrame<'render, '_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
        cache: Option<&UserDataMap>,
    ) -> Result<(), TtyRendererError<'render>> {
        frame
            .as_gles_frame()
            .override_default_tex_program(self.program.clone(), self.uniforms());
        RenderElement::draw(&self.inner, frame, src, dst, damage, opaque_regions, cache)?;
        frame.as_gles_frame().clear_tex_program_override();
        Ok(())
    }

    fn underlying_storage(
        &self,
        _renderer: &mut TtyRenderer<'render>,
    ) -> Option<UnderlyingStorage<'_>> {
        None
    }
}
