# ICC 色彩管理待修问题

承接 commit `fa72bfb3` (feature: allow icc mapping as well as app passthrough)
后续审查。Fix 1（按硬件 LUT 大小重采样）与 Fix 2（passthrough 用 display TRC
EOTF 抵消 GAMMA_LUT）已在 commit `f6ecc30b` 中完成。下列为剩余问题。

---

## 高优先级

### 3. GAMMA_LUT 与 wlr-gamma-control（gammastep / 夜间模式）冲突

- 位置：`src/backend/tty.rs` `GammaProps::set_color_transform`（写 `self.gamma_lut`）
  与 `GammaProps::set_gamma`（同一属性）。
- 现象：ICC 把 display TRC 写进 `GAMMA_LUT`；gammastep / redshift 后续推送 gamma
  ramp 会直接覆盖这块 blob，但 CTM + DEGAMMA 仍留在原地 → 颜色错乱。后写者获胜，
  ICC 三阶段管线被破坏一半。
- 思路：
  - 在 `set_gamma` 路径中，如果当前 CRTC 已应用 ICC，则把 wlr-gamma-control 的
    ramp 与 ICC 的 display TRC **复合**后再写入（`ramp(icc_trc(x))`）。
  - 或者：当 ICC 处于活跃状态时拒绝 wlr-gamma-control 请求并 warn 一次。
  - 简单做法：把 ICC 的「原始 TRC LUT」缓存到 `GammaProps` 里，每次 wlr 设置
    gamma 时复合后写入；wlr 重置时恢复纯 ICC TRC。

### 4. 颜色属性可能撑不过后续 atomic commit

- 位置：`src/backend/tty.rs` `connector_connected`（仅在那一处通过 `set_property`
  写 CTM/DEGAMMA/GAMMA）。
- 现象：CTM / DEGAMMA 是新引入的属性，不属于 `GbmDrmCompositor` 管理的原子状态
  集；后续 page-flip 提交可能把它们重置为默认。GAMMA_LUT 在 gamma 路径里有
  `restore_gamma` 钩子，但 CTM/DEGAMMA 没有。
- 思路：
  - 在 `GbmDrmCompositor` 的 commit 钩子里检查并重新提交（参考 `set_gamma` 的
    `previous_blob` 机制）。
  - 或者把 ICC blob 句柄存进 `GammaProps`，在 modeset / DPMS 唤醒后自动 re-apply。
  - 真机验证一下 amdgpu 是否真的会丢——可能某些驱动会保留，但不能依赖。

---

## 中优先级

### 5. `IccPassthroughRenderElement::opaque_regions` 永远返回空

- 位置：`src/render_helpers/icc_passthrough_element.rs:73` 附近。
- 现象：线性 CTM 不会改 alpha，但当前实现无条件返回 `OpaqueRegions::default()`，
  导致全屏不透明的 mpv 丢失 opaque 优化、被强制走 blending。这正好抹掉了这个功能
  对视频场景最关心的性能收益。
- 思路：直接转发 `self.inner.opaque_regions(scale)`。Shader 里有 `NO_ALPHA` 分支
  会把 alpha 强制为 1，所以转发是安全的。

---

## 轻微

### 6. 参数化 TRC type 1 除零

- 位置：`src/icc.rs` `Trc::eotf` 的 `p.len() == 3` 分支：`let t = -b / a;`
- 现象：当 `a == 0` 时产生 NaN/inf。实际 ICC 文件极少出现 `a == 0`，但应 guard。
- 思路：`a == 0` 时回退到纯幂 `x^g` 或直接返回 0。

### 7. `IccPassthroughParams.ctm_inverse` 注释自相矛盾

- 位置：`src/icc.rs` `IccPassthroughParams` 字段注释说 row-major；
  `icc_passthrough_element.rs` 的 uniforms 又用 `transpose: true`。
- 现象：行为正确（row-major 数据 + transpose），但两处注释表述不一致，读起来困惑。
- 思路：统一注释为「row-major in memory, uploaded with transpose=true so the
  shader sees column-major」。

### 8. ICC profile 校验过松

- 位置：`src/icc.rs` `IccProfile::parse`。
- 现象：没检查 offset 36 的 `acsp` 签名，也没检查 PCS（profile connection space）。
  非 ICC 文件可能走到中段才报错。
- 思路：parse 起始就校验 `data[36..40] == b"acsp"`，并确认 PCS 是 XYZ（D50）。
