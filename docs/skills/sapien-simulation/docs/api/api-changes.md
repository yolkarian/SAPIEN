# API Changes By Release

Migration-sensitive additions, removals, and behavior changes only, newest first. Signatures and parameter meanings are discoverable at runtime with `help(...)` or `__doc__`; this file records what you would otherwise call and find missing or use with the wrong lifecycle assumptions.

## Unreleased

Removed sensor modules and internal renderer renames:

- **Removed:** `sapien.sensor.activelight` (`ActiveLightSensor`) and `sapien.sensor.depth_processor`
  are gone. `activelight` imported `sapien.core.Renderer`, which does not exist, so it raised on
  import; `depth_processor` was importable but unused by it. `python/py_package/sensor/__init__.py`
  exports only `StereoDepthSensor`/`StereoDepthSensorConfig` (`sapien.sensor.stereodepth`).
- **Breaking (`sapien.internal_renderer`, low-level only):** `Context.create_material(...)`'s
  `specular` argument is now `specular_weight`, and its `ior` default is `1.5` (was `1.01`).
  `Material.set_specular` is now `set_specular_weight`. `Material.set_emission` takes an RGBA
  array (`emission.rgb` colour, `emission.a` strength multiplier); on `dev` it was bound to
  `setRoughness` by mistake, so it wrote the roughness. `Material.set_transmission` is now
  bound to `setTransmission` (it also wrote the roughness before). `create_material`/`Material`
  are the low-level renderer API: the Viewer's own helper visuals call `create_material`
  positionally with `specular_weight`/`ior` values that read the same, and nothing in
  `sapien.render` or `sapien.physx` uses these.

Linux-only platform support:

- **Breaking:** SAPIEN supports Linux (`x86_64`) only. Windows wheel builds, CI jobs, and all Windows/non-Linux runtime, physics (`PhysXGpu_64.dll`, `msvcrt` download lock, `%USERPROFILE%`), renderer (`VK_KHR_EXTERNAL_*_WIN32`, `OpenImageDenoise*.dll`), CUDA (`nvcuda.dll`), and Pinocchio fallback paths have been removed. `setup.py` and CMake now reject non-Linux platforms at configure/build time.

Grouped rasterization single-submit and target/pass trimming:

- **Behavior change (`RenderCameraGroup` with rasterization packs):** `RenderCameraGroup.take_picture()` now records all unique scene shadow passes, all member camera raster passes, and all CUDA-buffer copies into one reusable command buffer with a single queue submit per frame. A group of `rt` cameras is not single-submit: a standalone ray-tracing pack traces one camera per submission, so such a group renders each member in turn. Member raster cameras also trim render targets, `VK_ATTACHMENT_UNUSED` outputs, shadow passes, post chains, and unreferenced passes to the transitive dependencies of the `render_targets` passed to `create_camera_group()` (requesting an unknown target raises `RuntimeError` at `gpu_init()`; closing the group restores all pack targets for standalone capture). Request only the targets you consume (e.g. `["Color"]`, `["Albedo"]`, `["GbufferDepth"]`) to reduce per-camera VRAM and pass overhead. A member camera's own `take_picture()` clears the dirty flags the group's frame checks, so the group re-records its command buffer on the next frame (waiting first for that member's submission): material/texture, opacity/cull-mode and pipeline changes made since the group's last frame show without another `update_render()`.

Half-resolution GTAO in `default` and `vr_default` rasterization packs:

- **Behavior change:** `default` and `vr_default` replace inline SSAO with a half-resolution `ao` pass (`vulkan_shader/common/gtao.glsl`) plus a 3×3 depth-aware bilateral filter/upsample in `deferred.frag`. Controlled by the existing `ambientOcclusionStrength` (default `0.65`, `0` disables) and `ambientOcclusionRadius` (default `0.3` m) parameters.
- `camera.get_picture_names()` on `default` / `vr_default` now includes `AmbientOcclusion` (`float32`, half-resolution shape `(ceil(H/2), ceil(W/2))`, raw GTAO visibility in `[0, 1]`). The bilateral upsample weights a tap by how close its depth is to the pixel's; a pixel with no tap at its own depth (a feature under two pixels wide) reads as unoccluded, never as the AO of the surface behind it.
- Custom packs: output format follows the declared element shape, not its byte size. A scalar `float` output is an `r32f` render target and a scalar `int`/`uint` output an `r32i`/`r32ui` one — a 2D `(H, W)` picture, where all of them used to be 4-channel. `vec2` and `vec3` outputs are rejected at renderer creation ("invalid output attachment format"); declare `vec4` or a scalar.

Rasterization shadow upgrades and scene-owned shared shadow maps:

- **New light softness / radius properties (default `0.0`, real-time):**
  - `RenderDirectionalLightComponent.softness` (`get_softness`/`set_softness`, optional `softness=` on `Scene.add_directional_light`): angular softness for raster PCSS soft shadows and RT directional shadow jitter.
  - `RenderPointLightComponent.radius` and `RenderSpotLightComponent.radius` (`get_radius`/`set_radius`, optional `radius=` on `Scene.add_point_light`/`Scene.add_spot_light`): emitter radius in metres for raster PCSS soft shadows and RT shadow jitter.
  - All three must be finite and non-negative; `NaN` and infinity raise ("must be finite and non-negative").
- **Behavior change:** directional raster shadows use up to 3 concentric cascades (`0.15x`, `0.40x`, `1.0x` of `shadow_half_size`), point shadows use 16-tap cube PCF with slope bias instead of 1-tap un-biased depth comparison, and all raster shadow maps are owned by `Scene` and shared across cameras viewing the same scene (rendering shadows once per scene update instead of once per camera).
- **New `RenderDirectionalLightComponent.shadow_cascades`** (`get_shadow_cascades`/`set_shadow_cascades`, optional `shadow_cascades=` on `Scene.add_directional_light`; C++ `getShadowCascades`/`setShadowCascades`, svulkan2 `DirectionalLight::setShadowCascadeCount`): `1` to `3`, default `3`; fewer cascades keep the outermost ones, so `1` is one map over the whole `shadow_half_size` (fork.16's shadow extent) with a third of the shadow passes and memory. Setup-only like `shadow_map_size` (raises after `RenderSystemGroup.gpu_init()`); other values raise `RuntimeError`. svulkan2's `kShadowCascadeCount` is renamed `kMaxShadowCascadeCount`.
- **Breaking (custom raster packs with shadows):** `samplerDirectionalLightDepths` is now `sampler2DArray` (one layer per cascade, 1 to 3 per directional light; read the count with `textureSize(sampler, 0).z`) and `ShadowBuffer.directionalLightBuffers` holds `3 * N` `LightBuffer` entries, of which each light's first `shadow_cascades` are written (matching `pointLightBuffers` `6 * N`). `SpotLight` in `common/light_data.glsl` uses its last field as `float radius`.

`RenderBodyComponent.cast_shadow` and full post-processing passes:

- `RenderBodyComponent.cast_shadow` (default `True`): controls shadow casting in rasterization, `rt`, `shadow_catcher` and `rt_batch` (via TLAS instance mask bit `0x02`). Setting it to `False` keeps the body visible, also in reflections and behind glass, and lets every shadow ray and shadow map ignore it: it blocks no light that is sampled through shadow rays (point, directional, spot and parallelogram lights, the light-sampled part of environment and emissive light). Paths that bounce into it still hit it, so in `rt` it still darkens ambient light and the BSDF-sampled part of environment light, like Blender's shadow ray visibility. The `shadow_catcher` catcher surface ignores it entirely. Together with `visibility` and `shading_mode`, per-body draw state is setup-only for a sealed `RenderSystemGroup`: the group bakes recorded draws, object tables, and TLAS instance masks at `gpu_init()`, so assigning a different value afterwards raises instead of silently going stale or leaving the group's scene version changed (which used to make every later `update_render()` raise). Standalone `rt` cameras also pick up mid-range `(0, 1)` `visibility` edits immediately without requiring a pose update.
- `toneMapper` now accepts `0..5` in the packs that declare it (`default`, `vr_default`, `rt`, `shadow_catcher`, `rt_batch`; `minimal` keeps a fixed gamma 2.2, `point` applies no curve, `trivial` and `vertex_color` are unlit): `0` gamma 2.2, `1` sRGB, `2` ACES (the default, except `rt_batch` where it is `0`), `3` Khronos PBR Neutral, `4` AgX, `5` Filmic (Hable).
- Built-in `vulkan_shader/post/` adds `bloom`, `color_grade`, `lens` and `fxaa`. The `rt` pack runs `["bloom", "color_grade", "tonemap", "lens"]` (`bloom`, `color_grade` and `lens` default to identity, `tonemap` applies its curve; all parameters are settable via `RenderConfig` and `camera.set_property` without resetting accumulation) and declares presets `"preview"` (`spp=4, maxDepth=4`) and `"production"` (`spp=64, maxDepth=12, clampIndirect=10.0`). `bloomRadius` is at most 8 pixels. White balance is a Bradford adaptation (above 6500 K warms). Lens distortion, chromatic aberration and vignette are circular in pixels on non-square images.
- Custom packs listing a built-in pass: the chain seeds every pass parameter so that an undeclared one leaves its pass at its default effect. `bloom`, `color_grade` and `lens` are identity there (`bloomIntensity` 0, `exposureEV` 0, `cdlSlope` 1, `whiteBalanceTemp` 6500, `lensDistortionK1` 0, ...), but `fxaa` smooths edges (`fxaaEdgeThreshold` 0.125, `fxaaSubpix` 0.75) and `tonemap` applies its curve (`exposure` 1, `toneMapper` 2). Declare a parameter in `pack.json` to tune it.

The `rt` path tracer outputs first-batch AOVs:

- New `rt` pictures from `camera.get_picture(name)`:
  - `Depth` (`float32`, shape `(H, W)`): linear depth in metres along the camera view axis, `0` on sky (matches `rt_batch`).
  - `MotionVector` (`float32`, shape `(H, W, 2)`): screen-space optical flow `(dx, dy)` in pixels (`curr - prev`, `+x` right, `+y` down), covering moving objects, moving cameras and rotating sky; `0` on the initial frame — also for a camera that moved between `gpu_init()` and the first `update_render()` — on the first frame of an object or camera added mid-run, and after an idle `update_render()`. The previous frame is per scene render version: every camera of the scene and repeated `take_picture()` calls of one step see the same motion, and an object moved without a render reports its move on the next one; camera-group cameras with GPU poses (`cuda`, PhysX-mounted) report motion since the previous frame, and `rt_batch` groups seed every camera's previous view in the first update after `gpu_init()`. A Viewer reports motion since the previous rendered frame for every pose transport (CPU, staged and direct PhysX-GPU), CUDA-driven bodies included; an idle frame after a move reports zero, and a paused Viewer whose helper node moved without `update_render()` reports that move on the next frame and then settles to zero.
  - `Emission`, `DiffuseDirect`, `SpecularDirect`, `DiffuseIndirect`, `SpecularIndirect` (`float32`, shape `(H, W, 4)`): accumulated over frames; their RGB sum equals `HdrColor` (before denoising) everywhere in the image. Classes follow scattering events: light reached through an alpha cutout or a semi-transparent surface keeps its class.
- Custom RT packs may declare `rg32f`/`rg16f`/`rgba16f` `out<Name>` storage images and bind `PrevTlasInstances` in the scene set (`rt` uses binding 20).

`shadow_catcher` composites the shadow measure at the path's first scattering vertex:

- **Behavior change:** the catcher surface (segmentation id `1`) is recognised wherever the
  path's first scattering hit is, so a catcher seen through a see-through surface — a `MASK`
  cut-out, `BLEND` coverage, or a body with `visibility < 1` — still reports the shadow
  measure, not ordinary opaque shading with full alpha. `maxDepth` bounds scattering events
  (a pass-through of the uncovered part of a surface neither scatters nor advances the depth
  counter), with a separate cap of 1024 pass-throughs for a path that never scatters.
  `russianRoulette` terminates a path after `russianRouletteMinBounces` scattering events; it
  never ends a pass-through bounce, and a path that still ends before reaching a surface
  writes the sky into the geometric AOVs.

Materials follow the first batch of OpenPBR Surface 1.1:

- **Breaking:** `RenderMaterial(specular=...)` and `.specular` are gone. Use `specular_weight`,
  which scales the normal-incidence reflectance of `ior`; for dielectrics `specular=s` is
  `specular_weight=2*s` at the new default `ior=1.5` (was 1.45). Metals keep
  `specular_weight=1`: their reflectance is the base colour scaled by `specular_weight`
  (clamped to 1), so `metallic=1, specular=0` migrated by the dielectric rule renders black.
  `transmission_roughness` is removed.
- New `RenderMaterial` members: `alpha_mode` (`"opaque"`, `"mask"`, `"blend"`; glTF's alphaMode, `"blend"` for a newly constructed material, `"opaque"` for imported OPAQUE materials) and `alpha_cutoff` (default `0.5`) decide whether `base_color.a` and the base colour texture's alpha become geometry coverage: OPAQUE ignores both, MASK cuts out below the cutoff, and BLEND keeps the alpha as geometry coverage. The ray tracers (`rt`, `shadow_catcher`, `rt_batch`) draw coverage per ray, deterministically per pixel, sample and triangle, so a frame repeats exactly. Rasterization cannot blend in an opaque pass: the G-buffer pass and every `shadow.frag` alpha-test coverage at one half (`materialCoversOpaquePass`), and in a pack with a transparent forward pass a shape whose base-colour factor alpha is below 1 is routed there and blends. `trivial` honours the mode as well (it writes the coverage as its alpha and discards a fragment that covers nothing, so a `MASK` hole leaves no depth); `vertex_color` ignores materials. Nothing in rasterization is stochastic, and raster shadow maps ignore a partial object `visibility` — a body casts a full shadow until it is fully invisible or `cast_shadow=False`. Editing material coverage/texture/alpha mode invalidates shared shadow maps automatically. `two_sided` (default `False`, glTF `doubleSided`) shows back faces in ray tracers (two-sided shadows) and disables backface culling in raster G-buffer draws. OpenPBR fields (defaults): `base_weight` (`1.0`), `specular_weight` (`1.0`), `specular_color` (`[1,1,1]`),
  `specular_roughness_anisotropy` (`0.0`), `transmission_color` (`[1,1,1]`), `transmission_depth` (`0.0` m),
  `coat_weight` (`0.0`), `coat_color` (`[1,1,1]`), `coat_roughness` (`0.0`), `coat_ior` (`1.6`), `fuzz_weight` (`0.0`), `fuzz_color` (`[1,1,1]`),
  `fuzz_roughness` (`0.5`), `thin_walled` (`False`), `occlusion_texture`, `occlusion_strength` (`1.0`: `mix(1, texel, strength)`). `metallic` (`0.0`),
  `roughness` (`0.45`), `ior` (`1.5`), `transmission` (`0.0`), `base_color` and `emission` keep their meaning.
- **Behavior change (glTF import):** `KHR_materials_specular` maps to `specular_weight` and
  `specular_color`, except on fully metallic materials (the extension leaves the metal BRDF
  alone); a colour above 1 moves its excess into `specular_weight`. `KHR_materials_ior` 0 (the
  specular-glossiness mode) becomes `ior=10000` (reflectance 1) and 1 stays 1. Every glTF
  material with transmission is tinted by its whole base colour, factor and texture (the
  renderers-only `transmissionTintByBaseColor` flag, which `rt` and `shadow_catcher` apply
  instead of `transmission_color`); a `KHR_materials_volume` attenuation colour and distance
  still become `transmission_color`/`transmission_depth` and multiply on top, and without a
  volume thickness the material is thin-walled. Editing `transmission_color` therefore does not
  remove the tint of an imported glTF transmission material. The occlusion texture's
  `strength` becomes `occlusion_strength`. Other
  formats keep reading an IOR of 1 or less (OBJ's `Ni 1`) as 1.5, and their light maps
  (Collada's ambient texture) are no longer imported as occlusion.
- **Behavior change (`rt`, `shadow_catcher`):** base-colour alpha is coverage, so a glass made
  with `base_color` alpha now looks cut-out; use `transmission=1.0` (and
  `transmission_color`). Transmission is tinted by `transmission_color`, not the base colour —
  except on an imported glTF transmission material, which keeps the base-colour tint the
  extension asks for (see above). The tint is applied once, where light enters a body; a
  two-sided closed body adds no tint where the light leaves, and a thin-walled sheet tints on
  each face.
  Coat, fuzz, anisotropy, specular colour, thin walls and `transmission_depth` absorption are
  shaded by the path tracers and by `rt_batch`'s `pbr` tier (direct light). The raster packs
  shade coat, fuzz and specular colour over their base BRDF (anisotropy averaged into the
  roughness, no transmission) and the occlusion texture; materials without coat or fuzz render
  as before. Deferred raster packs have a new `uvec4` picture `Material` (packed layers).
  A coat denser than the base no longer gives a bright grazing ring, a coated glass body no
  longer gains energy, glass at an IOR ratio of 1 transmits, a metal's `specular_weight` acts
  as at most 1 everywhere, and fuzz reflects its full albedo (brighter at grazing angles than
  before). Emissive meshes whose visible emission differs from their raw radiance are
  found by BSDF sampling only: an emission texture, a base-colour texture, a coat, fuzz,
  base-colour alpha below 1 or object `transparency`.
- Custom packs: `Material` (`common/material.glsl`) is 512 bytes; `fresnel`, `textureMask`
  and `emission` became `specularWeight` (with `ior`), slot tests (`material.xTexture >= 0`)
  and `emissionColor`/`emissionStrength`; the word after `thinWalled` is `occlusionStrength`,
  which a pack applies as `mix(1.0, occlusionTexel, material.occlusionStrength)`.
  `common/bsdf.glsl` is replaced by `common/openpbr.glsl`.

Rasterization lights have no fixed limit:

- **Behavior change:** the built-in raster packs draw every light of the scene instead of at
  most 3 directional, 10 point and 10 spot lights (`minimal`: 10 point). The bound is the
  device's uniform-buffer range (on NVIDIA 2047 point or directional, 371 spot and textured
  lights); beyond it the camera raises `RuntimeError` and renders again once enough lights are
  removed. Shadow casters and textured lights remain bounded by the pack's shadow maps. In
  `minimal`, textured lights now sample their shadow map.
- **Breaking (custom raster packs):** lights are the uniform buffers `PointLights`,
  `DirectionalLights` and `SpotLights` of the scene set (records of
  `common/light_data.glsl`, formerly `common/rt_light.glsl`), sized by the specialization
  constants `NUM_POINT_LIGHTS`, `NUM_DIRECTIONAL_LIGHTS`, `NUM_SPOT_LIGHTS`; `SceneBuffer` keeps
  only `ambientLight`; textured lights follow the spot lights. Copy `default/scene_set.glsl`
  and use `common/raster_lighting.glsl` (`sapienAddDirectLighting`).

Ray tracing reads the rasterizers' material records:

- **Breaking (custom ray-tracing packs):** `rt`, `shadow_catcher` and `rt_batch` read one
  storage buffer `Materials { Material m[]; } materials` (records of
  `common/material.glsl`; `rt` binding 2, `rt_batch` binding 5). `TextureIndices` is gone:
  read `materials.m[i].baseColorTexture` (and `roughnessTexture`, `normalTexture`,
  `metallicTexture`, `emissionTexture`, `transmissionTexture`, -1 for none).
- **Behavior change:** editing a material after the first `rt` frame restarts accumulation
  (old samples were kept); an emission edit relights the scene through light sampling; a
  texture new to the scene's materials rebuilds its ray-tracing tables (it was ignored).
- `rt_batch` groups apply material edits before each frame. A texture the group did not
  have at `gpu_init()` raises `RuntimeError` from `take_picture()`; assign textures before
  `gpu_init()`. An ambient-light change after `gpu_init()` reaches every output scene: every
  changed environment's ambient is written before the group's renderer uploads the ambient of
  all environments at once.

Shader packs post-process through `pack.json`:

- **Breaking:** `"post"` in `pack.json` lists compute passes (`<pack>/post/<name>.comp`, else
  the built-in `vulkan_shader/post/<name>.comp`) run in order. `rt` declares
  `"post": ["bloom", "color_grade", "tonemap", "lens"]` and `shadow_catcher` declares
  `"post": ["tonemap"]`; `exposure` and `toneMapper` are parameters of the `tonemap` pass and
  are set as before (`cfg["exposure"]`, `camera.set_property`).
- Ray tracing: the first pass reads `HdrColor`, the last writes `Color`; `postprocessing.comp`
  is no longer read and a pack without `"post"` has no `Color` picture. Custom packs: add
  `"post": ["tonemap"]` and remove `exposure`/`toneMapper` from the push constants.
- Rasterization packs may opt in: the chain reads the `Lighting` target and writes
  `PostColor`, sampled by a later pass as `samplerPostColor`. The built-in rasterization
  packs do not use it (it costs throughput with many small cameras) and tone-map in
  `composite0.frag` as before.
- `"post"` raises `RuntimeError` in an `rt_batch` pack and with MSAA. Pass contract and an
  example: `docs/source/tutorial/rendering/customize_shaders.md` ("Post-processing passes").

The `rt` path tracer samples its lights:

- **Behavior change:** the environment map and emissive meshes are light-sampled and combined
  with BSDF sampling by multiple importance sampling; environment radiance is no longer
  clamped to 100. HDR maps and emissive meshes light the scene at full strength, and images
  converge faster and look different. Emissive meshes are sampled at their current pose;
  meshes whose visible emission is not the raw radiance — an emission or base-colour
  texture, a coat, fuzz, base-colour alpha below 1, or a body with `transparency` — are
  only found by BSDF rays.
- **Breaking (default):** `russianRoulette` defaults to `true` in `rt` and `shadow_catcher`.
  Set `config["russianRoulette"] = False` for the previous termination. In
  `shadow_catcher` it now actually terminates paths, after `russianRouletteMinBounces`
  scattering events; before this release the flag had no effect there.
- New `rt` uniform `clampIndirect` (float, default `0` = off): clamps the brightest channel of
  every contribution after the first bounce (firefly control).
- New `rt` variant `lightSampling` (`"mis"` default, `"nee"`, `"bsdf"`) for debugging; set it
  on the `RenderConfig` before creating the camera (`camera.set_property` raises for it). The
  three converge to the same image.
- Shadow rays pass transparent and transmissive occluders with the light they let through
  (base-colour alpha, object `transparency`, `transmission` tinted by the base colour)
  instead of being blocked by them.
- Building needs the Zig module `3rd_party/sapien-vulkan-2/src/renderer/alias_table.zig`
  (linked into svulkan2, whose `cmake/zig.cmake` SAPIEN shares; wheels and the SDK need no Zig
  at run time).
- `rt` and `shadow_catcher` trace shadow rays inline with a ray query from the closest-hit
  shader (`common/rt_shadow.glsl`, `traceShadowTransmittance`), about 5x cheaper per sample than
  the pipeline trace they replace, with unchanged images. A custom ray-tracing pack may omit
  `shadow.rmiss` (miss shader 1 when present); the built-in packs no longer ship it.
- The `rt` camera payload (`rt/ray.glsl`) no longer carries `albedo`, `normal`,
  `prevWorldPos`, `segmentation` and `depth`: the closest-hit or miss shader that finds a
  pixel's first surface writes those outputs (`rt/outputs.glsl`, `writeGeometricAovs`) when
  `camera.rgen` sets the payload's `recordAovs`. The renderer's camera and output descriptor
  sets are visible to raygen, closest-hit and miss stages. Outputs are unchanged.
- **Behavior change:** ray-tracing cameras compile their pack with `SAPIEN_NO_*` defines for the
  material features (`COAT`, `FUZZ`, `TRANSMISSION`, `ANISOTROPY`) and light kinds
  (`POINT_LIGHTS`, `DIRECTIONAL_LIGHTS`, `SPOT_LIGHTS`, `PARALLELOGRAM_LIGHTS`,
  `ENVIRONMENT_SAMPLING`, `EMISSIVE_SAMPLING`) the scene lacks; images are unchanged. Adding or
  removing such a feature recompiles the pack and rebuilds the camera's ray-tracing resources
  on the next frame, which makes that frame slower.
- **Behavior change:** in `rt`, `shadow_catcher` and the `rt_batch` `pbr` tier a dielectric's
  diffuse base is scaled by one minus its specular lobe's directional albedo
  (`openpbrDielectricAlbedo`, tabulated over view angle, roughness and IOR) instead of one minus
  the Fresnel factor at the view direction. Rough surfaces no longer darken toward grazing (a
  ground plane toward the horizon); images of rough dielectrics seen at shallow angles get
  brighter.
- **Behavior change:** the `default` and `vr_default` G-buffer passes keep a front face's
  interpolated normal even where it points away from the camera and flip only a back face's
  (`sapienFacingNormal` in `common/raster_material.glsl`, replacing `faceforward`), which removes
  black stripes along creases of smoothed meshes such as stair nosings seen from above. A custom
  raster pack copying the old G-buffer shaders keeps the old behavior.

Shader packs declare their parameters in `pack.json`:

- **Breaking:** every shader pack directory, built-in or custom, must contain a
  `pack.json` next to `gbuffer.vert` / `camera.rgen` / `batch.comp`. It declares the
  parameters a `RenderConfig` may assign (`kind` `"uniform"` or `"variant"`, `type`,
  `default`, optional `minimum`/`maximum`, `values` for enums, `define` for variants,
  `description`) and optional `presets`. A missing or malformed `pack.json` raises
  `RuntimeError` naming the directory.
- **Breaking:** `RenderConfig.defines` is gone. Preprocessor definitions now come
  from variant parameters of `pack.json`, so `cfg.defines = {"SHADOWS": ""}` becomes
  `cfg["shadows"] = True` and `{"SHADING_PBR": ""}` becomes `cfg["shading"] = "pbr"`
  (or `RenderConfig("rt_batch", preset="pbr")`). `cfg` values are now
  `bool | int | float | str`.
- `cfg[name] = value` is validated immediately against the manifest; `cfg[name]`
  returns the effective value (assignment, else the default); `name in cfg` is true
  only for explicit assignments; `del cfg[name]` reverts to the default. New
  read-only `cfg.parameters` (file order) and `cfg.presets`.
- Defaults moved into `pack.json`: the `rt` defaults (`spp` 32, `maxDepth` 8, `aperture` 0,
  `focusPlane` 1, `russianRoulette` true, `clampIndirect` 0, `lightSampling` `"mis"`, `exposure` 1,
  `toneMapper` 2) and the batched renderer's `exposure` live in the manifest. A pack that declares
  different defaults renders them.
- `camera.set_property` accepts uniform parameters only and also accepts `bool`; a
  variant parameter raises (set it on the `RenderConfig` before creating the camera).
  `camera.get_property` returns the runtime override or the config's effective value.
- `sapien.render.clear_cache(shaders=True)` also drops the cached parsed manifests.
- `RenderWindow.set_render_config` carries over only explicit assignments that the new
  pack declares with a compatible type; the Viewer render panel is built from
  `cfg.parameters`, so its widgets follow the pack (`spp`, `maxDepth`, `aperture`,
  `focusPlane`, `exposure`, `toneMapper`, `ambientOcclusion*`).

Rasterization shader packs read one scene-wide descriptor set:

- **Breaking:** a custom rasterization pack includes `common/scene.glsl` once per pass
  (`#define SET_NUM n` first). Each draw binds it at its own instance and material: shaders
  read the drawn object's `instance` (segmentation, `transformIndex`, transparency, ...) and
  `material` (uniform buffers), and `transforms[]`, `materials[]`, the bindless `textures[]`
  for any entry; shadow passes read `transforms[instance.transformIndex]` too. The
  `object_set.glsl` / `material_set.glsl` sets are removed; packs written against them fail to
  load until ported. `Material` is 512 B; a material texture index of `-1` means no texture.
- **Breaking:** `max_num_textures` (`set_global_config`, default 512) is the number of
  `textures[]` slots; slot 0 is the white default texture and a scene needing more distinct
  textures raises `RuntimeError`. `max_num_materials` is only the initial size of
  `materials[]`, which grows.
- `render_body.set_property` writes pack-declared `CustomObjectData` fields by name;
  `set_texture` stores a `textures[]` slot in an `int` field and `set_texture_array` in an
  `int` array field. These textures must be 2D (1D/3D raise); an unset texture field is 0,
  the default texture; a texture assigned after the first frame is drawn.
- Rasterization requires `runtimeDescriptorArray` and non-uniform descriptor indexing;
  unsupported devices raise a clear error.
- Material edits reach `RenderCameraGroup` cameras after `gpu_init()`, as before.

Batched ray tracing:

- `RenderConfig("rt_batch")` (or any directory holding `batch.comp`) is a **batched**
  ray-tracing pack. `RenderConfig.kind` reports `"batch_ray_tracing"`; `is_ray_tracing` stays
  true and `is_batch_ray_tracing` is new. Such a pack has no per-camera renderer, so
  `camera.take_picture()`, `camera.get_picture()` / `get_picture_cuda()`, `RenderWindow`,
  `Viewer` and VR raise `RuntimeError` telling you to use a `RenderCameraGroup`.
- One `RenderCameraGroup` builds one group renderer for its batch cameras: per frame one
  command buffer refits every environment's acceleration structure and dispatches over all
  cameras, submitted once, and the pictures are written straight into the CUDA-exported
  `[camera][height][width][channel]` buffers. `take_picture()` therefore copies nothing.
- Every camera of one camera group must copy an **equal** `RenderConfig` and have equal width
  and height (one group per resolution); mixing batch and non-batch cameras raises.
- Pictures of the built-in pack: `Color` (8-bit `uint8` by default, `float32` with
  `picture_formats={"Color": "r32g32b32a32Sfloat"}`), `Albedo`, `Depth` (linear depth in metres,
  positive, `0` on a miss), `Normal` (camera space), `Position` (camera-space xyz + normalized depth),
  `Segmentation` (`uvec4`, same semantics as rasterization).
- Shading tier is the `shading` variant parameter: `"visibility"`, `"lambert"` (default) or
  `"pbr"`; the `shadows` bool variant enables deterministic alpha-correct shadows. Coverage
  (`OPAQUE`/`MASK`/`BLEND` and `RenderBodyComponent.visibility` / `object.transparency`) is
  decided per shape — stacked shapes of one body draw independent decisions — and camera and
  shadow rays use independent decisions from the same fixed per-pixel, per-sample hash, so a
  frame repeats exactly. A covered front face blocks, and so do both faces of a two-sided or
  thin-walled material; the back face of an opaque one-sided material is ignored, as for the
  camera ray. Points are spheres: a point does not shadow itself and casts a round shadow.
  Transmission is not modelled. The `spp` uniform adds deterministic supersampling, and there
  is no `SPP` preprocessor definition.
- Uniform parameters of a batch pack come only from the `RenderConfig` and apply to the whole
  group: `exposure` (default 1.0), `toneMapper` (default 0) and `spp` (default 1, 1..32). Variants
  (`shading`, `shadows`, `maxShadowLights`) select shader source and are fixed when the group
  renderer is built. A uniform the shader does not declare raises naming the parameter, its
  declared type and the pack (for a batch pack at `gpu_init()`); `camera.set_property` raises
  for a batch camera.

Render configuration (breaking):

- **Breaking:** the process-global render setters are gone. Replace them with
  `sapien.render.RenderConfig` and the per-target defaults:

  | Removed | Use |
  |---|---|
  | `set_camera_shader_dir` / `get_camera_shader_dir` | `RenderConfig(pack)`; `set_default_render_config("camera", cfg)` / `get_default_render_config("camera")` |
  | `set_viewer_shader_dir` / `get_viewer_shader_dir` | same with `"viewer"` |
  | `RenderCameraComponent(w, h, shader_dir)`, `RenderWindow(w, h, shader_dir)`, `Viewer(shader_dir=...)` | same constructors with `render_config=cfg` |
  | `RenderWindow.set_shader_dir` | `RenderWindow.set_render_config(cfg)` |
  | `set_ray_tracing_samples_per_pixel` / `..._path_depth` / `..._denoiser` / `..._dof_aperture` / `..._dof_plane` and getters | `cfg["spp"]`, `cfg["maxDepth"]`, `cfg.denoiser`, `cfg["aperture"]`, `cfg["focusPlane"]` |
  | `set_picture_format` | `cfg.picture_formats = {name: format}` (raster & `rt_batch`; standalone `rt`/`shadow_catcher` raise) |
  | `set_msaa` / `get_msaa` | `cfg.msaa` |

  Consumers copy the config they are given, so one process can render rasterization and ray
  tracing side by side. `camera.set_property` stays as the runtime per-camera setter.
- **Behavior change:** an unknown property name or a wrong value type raises `RuntimeError`
  naming the key and the shader pack, both from a config when its renderer is created and from
  `camera.set_property` once the camera has a renderer. Unknown names used to be silently
  dropped.
- New C++ `sapien::sapien_renderer::RenderConfig` with
  `createRenderer(context, config)` / `buildRendererConfig(config)`;
  `SapienRendererDefault::setDefaultRenderConfig(target, config)` /
  `getDefaultRenderConfig(target)` replace `setViewerShaderDirectory`,
  `setCameraShaderDirectory` and the ray-tracing/MSAA setters.
- New `svulkan2::renderer::RendererBase::getCustomPropertyType(name)` reports the declared type
  of a shader-pack property (`CustomPropertyType`), which is how SAPIEN validates configs.

Rendering:

- **Behavior change:** ray-traced cameras (`"rt"` pack) use a new random sequence on every render.
  Before, each accumulation restart replayed one sequence, so a `RenderSystemGroup` (which restarts
  accumulation on every `update_render()`) showed the same noise pattern in every frame. Do not
  expect two captures of the same state to be bit-identical in `"rt"`; the n-th render of a camera
  is still reproducible across runs. Custom RT packs can read the counter as push constant
  `int frameSeed`.
- **Behavior change:** `camera.set_property(name, value)` on a ray-traced camera restarts
  accumulation when a path-tracing uniform changes; post-processing pass parameters (`bloom*`,
  `color_grade`, `tonemap`, `lens*`) preserve accumulated samples.
- **Behavior change:** `sapien.render.clear_cache(shaders=True)` now really reloads edited shader
  files and includes, for raster and ray-tracing packs; shader compile errors raise `RuntimeError`
  with `file:line` of each error.
- **Behavior change:** more lights than the raster pack stored no longer add garbage lighting;
  see "Rasterization lights have no fixed limit" above for the current behavior.
- **Behavior change:** HDR environment maps keep radiance above 1 in rough reflections (raster
  image-based lighting); scenes lit by bright HDR maps render brighter than before.
- **Behavior change:** glTF `KHR_materials_specular` reads its colour as the colour instead of
  the factor; see the OpenPBR section above for how it maps to the material.


C++ programs (native trainers such as PufferLib 5.0, no Python):

- **New C++ SDK:** use `sapien-sdk-<version>-linux_x86_64.tar.gz` from the release, not the
  wheel. Unpacked anywhere it holds `include/` (SAPIEN, PhysX, Eigen, glm, Vulkan headers),
  `lib/` (`libsapien.so`, the libraries it loads, `libPhysXGpu_64.so`, the CMake package in
  `lib/cmake/sapien`) and `share/sapien/vulkan_shader`. Compile with
  `-std=c++20 -I<sdk>/include -I<sdk>/include/physx/include` and no `-D` flags, link
  `-L<sdk>/lib -lsapien -Wl,-rpath,<sdk>/lib`; or `find_package(sapien)` with
  `CMAKE_PREFIX_PATH=<sdk>` and link `sapien::sapien`. The libraries load each other through
  `$ORIGIN` RUNPATHs, so no `LD_LIBRARY_PATH` is needed. Rendering programs first make the calls
  the Python package makes on import: `SapienRendererDefault::internalSetShaderSearchPath(
  "<sdk>/share/sapien/vulkan_shader")`, then
  `SapienRendererDefault::setDefaultRenderConfig("camera", RenderConfig("default"))` and the
  same for `"viewer"`.
- New C++ `PhysxDefault::EnableGPU(physxGpuLibrary = "")` selects the PhysX GPU runtime through
  PhysX's own load hook; empty searches `PhysxDefault::GetPhysxGpuLibraryCandidates()`: on Linux
  `libPhysXGpu_64.so` next to `libsapien.so` (the SDK ships it), then the cache
  `sapien.physx.enable_gpu()` downloads into (`GetPhysxGpuCacheDirectory()`). C++ programs no longer
  have to `dlopen` libcuda and the runtime themselves. A process uses one runtime file; concurrent
  calls are serialized, but enabling must still precede every other use of PhysX.
- **Behavior change:** `sapien.physx.enable_gpu()` no longer preloads `libcuda.so` / `cuda.dll` and
  the runtime with `ctypes`; it passes the runtime's path to C++, and PhysX loads the CUDA driver
  (`libcuda.so.1` on Linux) itself when the first GPU system is created. Machines that have only
  the versioned `libcuda.so.1` (no `libcuda.so` development link) now work.
- The installed headers (the SDK's `include/`, also `sapien/include` in the wheel) need no `-D`
  flags: generated `sapien/config.h` and `svulkan2/build_options.h` carry `SAPIEN_CUDA`,
  `SVULKAN2_CUDA_INTEROP`, `VK_NO_PROTOTYPES` and `VULKAN_HPP_STORAGE_SHARED`, and the Eigen 3.4
  headers ship alongside. Before, a program built without `-DSAPIEN_CUDA` silently saw other class
  layouts than `libsapien.so`.

Multi-GPU rendering:

- `sapien.render.RenderSystem(device)` systems on **different devices now coexist in one
  process** (previously the second device raised "current SAPIEN version only supports
  single-GPU rendering"). `RenderSystem()` without a device still uses the default render
  device, so single-GPU code is unchanged.
- Materials, textures, cubemaps, meshes and loaded models are device-independent and may be
  shared across devices; each device uploads lazily and edits reach every device.
- `RenderSystemGroup` and `RenderWindow`/VR raise `RuntimeError` for render systems of
  another device; windows and VR use the default render device. Camera-group CUDA outputs
  are on the group's device.
- New optional `device` arguments: `RenderCudaMeshComponent(max_vertex_count,
  max_triangle_count, device=None)` (raises when added to a scene of another device) and
  `RenderShapeTriangleMeshPart.get_cuda_vertices/get_cuda_triangles(device=None)` (the
  `cuda_vertices`/`cuda_triangles` properties keep returning the default device's copy).
- **Breaking:** `sapien.render.SapienRenderer()` takes no `device` argument. The render engine
  is process-wide and never selected a device for later systems in multi-GPU builds, so a
  passed device was silently ignored by `RenderSystem()`; old calls now raise `TypeError`. Pass
  the device to `RenderSystem(device)` instead.
- Renderer CUDA interop restores the caller's current CUDA context; `torch.cuda.current_device()`
  is unchanged by render calls.
- Fixed: with `SAPIEN_DISABLE_RAY_TRACING=1`, render devices had no CUDA id, so
  `RenderSystem("cuda:N")` failed to find its device.
- `RenderSystemGroup.update_render()`, `gpu_init()`, `close()` and `RenderCameraGroup.take_picture()`,
  `set_cuda_pose()`, `close()` release the GIL, so groups render concurrently from one thread
  each: groups on different devices, and groups on one device that share no render system.
  Calls into one group and its camera groups from several threads are serialized by a per-group
  lock. Build and `gpu_init()` everything on one thread.
- **Behavior change:** `RenderCameraGroup.take_picture()`'s copy into the picture buffers waits
  for all work already submitted to the group's CUDA stream; it used to overwrite pictures that
  a consumer on that stream had not read yet. New `RenderCameraGroup.gpu_wait_for(array)` orders
  that stream after a consumer on another stream (JAX).
- `RenderSystemGroup.set_cuda_stream()` raises `RuntimeError` for a stream of another device.

CUDA interop and threads (JAX/Torch handoff without host synchronization):

- `sapien.CudaArray` implements the array-API DLPack protocol (`__dlpack__(stream=...,
  max_version=...)`, `__dlpack_device__`): `torch.from_dlpack(x)`, `jax.dlpack.from_dlpack(x)`
  and `cupy.from_dlpack(x)` take SAPIEN arrays directly, and the consumer's stream now waits
  for the owner's stream (the PhysX system's configured stream, a camera group's stream,
  otherwise the legacy default stream). `.torch()`, `.jax()` and `.cupy()` use the same
  handshake. `.jax()` used to pass a bare capsule, which current JAX rejects.
- New `CudaArray.copy_from(src)`: copy a same-shape, same-type CUDA array (JAX, Torch, CuPy,
  CAI object, `sapien.CudaArray`) into a SAPIEN buffer on its owner's stream after the
  producer finished it; the producer stays alive until the copy ran. This is how JAX writes
  actions into e.g. `cuda_articulation_target_qpos` before an apply.
- `sapien.CudaArray(obj)` accepts a device pointer given through `__cuda_array_interface__` on
  a thread where no CUDA context is current yet (no Torch/CuPy/JAX call before it); it used to
  raise "invalid cuda pointer" there. The owning device is read with
  `cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL)`, which needs no current context
  and touches no other device; the previous fix entered the current device's primary context,
  which created and retained `cuda:0`'s context in a process that uses another device.
- New `PhysxGpuSystem.gpu_get_cuda_stream()` and `PhysxGpuSystem.gpu_wait_for(array)` (make
  the system's stream wait for a JAX/Torch/CuPy array without blocking the host).
- Indexed GPU calls accept any `__dlpack__` producer, JAX arrays included, order the system's
  stream after the producer and keep it alive until the stream ran past the call. Inputs used
  to be read through `__cuda_array_interface__` with no stream ordering, so a JAX index array
  could be read before JAX had written it.
- **Behavior change:** non-indexed `gpu_apply_*` and the Viewer wrench/teleport helpers no
  longer block the host until PhysX has copied the data; they return once enqueued, and the
  system's stream is ordered after PhysX's read. Indexed overloads still synchronize the
  system's stream once for their index check while `gpu_index_validation` is on. A buffer
  written from another stream after an apply must be ordered after the system's stream
  (Torch's default stream shares the legacy default stream with an unconfigured system and
  needs nothing).
- **Behavior change:** `wait_idle()` waits for the in-flight step and the system's own stream
  only, no longer for the whole device (other systems, Torch/JAX streams). `close()` still
  quiesces the device before releasing.
- `gpu_set_cuda_stream()` makes the new stream wait for work already queued on the previous
  one (on the device, not the host), so `wait_idle()`, DLPack exports and `copy_from` after a
  switch include that work; it used to be left unordered. Exports and `copy_from` of
  camera-group buffers follow `RenderSystemGroup.set_cuda_stream()` the same way.
- **Behavior change:** fetch, apply, compute, contact-query, upload/download and `gpu_init()`
  calls raise `RuntimeError` while a `step_start()` is in flight; PhysX used to drop applies
  silently and fail fetches with a generic error.
- Every steady-state `PhysxGpuSystem` call and `close()` release the GIL; calls into one system
  from several threads are serialized by an internal lock instead of racing. Build scenes and
  call `gpu_init()` from one thread; scene/entity/device/default-material bookkeeping is now
  thread-safe, PhysX object creation is not.
- Indexed calls with an empty index buffer return without touching PhysX. Articulation joint
  buffers (`cuda_articulation_qpos`, `qvel`, `qf`, `qacc`, `target_qpos`, `target_qvel`, the
  compensation buffers) now start on 256-byte boundaries, as XLA expects of imported buffers.

Multi-GPU PhysX:

- Single-GPU code needs no change: the Python API is the same, and `PhysxGpuSystem()`
  without a device still uses the default `"cuda"` device, the only one when one GPU is
  visible. Pass `"cuda:k"` only to choose among several visible GPUs.
- `PhysxGpuSystem(device)` systems on **different CUDA devices now coexist in one
  process** (previously the second device raised "PhysX only supports a single GPU").
  Each device gets its own PhysX CUDA context manager on its primary CUDA context. It now
  stays alive until `sapien.physx.shutdown()` or engine destruction instead of being
  released with the device's last system (fork.15.post1 leases): PhysX keeps per-manager
  kernel handles for the `PxPhysics` lifetime, so recycled managers ran stale kernels. With
  the leases (reproduced on fork.15.post2 and fork.16), closing every GPU system while any
  PhysX object kept the engine alive and then creating another failed with CUDA error 400
  or segfaulted, also on one GPU. Workarounds verified on fork.16: keep one GPU system
  alive for the whole process, or drop every PhysX object and call
  `sapien.physx.shutdown()` (then `enable_gpu()` again) between jobs.
- **Behavior change:** SAPIEN PhysX calls no longer leave the system's device current;
  they restore the caller's current CUDA device (`torch.cuda.current_device()` is
  unchanged) and never create a context on another device. With several visible GPUs,
  code that relied on a SAPIEN call selecting the device for later `device="cuda"` tensors
  must create them on the system's device; one visible GPU is unaffected.
- `gpu_set_cuda_stream(stream)` raises `RuntimeError` for a stream of another device.
- `PhysxGpuSystem.step()`, `step_start()`, `step_finish()` and `PhysxSystem.wait_idle()`
  release the GIL. `step_start()` is asynchronous only with `cpu_workers >= 1`.
- `enable_gpu()` downloads a missing PhysX GPU library under a file lock and renames it
  into place complete, so concurrent ranks no longer race on the first download.

Stream-order fixes for a non-blocking configured stream, e.g.
`gpu_set_cuda_stream(torch.cuda.Stream().cuda_stream)` (Torch's pool streams are non-blocking):

- Fixed: the first indexed `gpu_*` call could raise a false `index buffer entry 0 is outside
  the gpu_index range`; the first contact query could report zero contacts;
  `sync_poses_gpu_to_cpu()` could copy poses from before its own fetch; GPU `articulation.qpos`
  assignment could apply a value whose upload had not landed. `gpu_init()` now allocates and
  fully initializes the index-check and contact buffers. The default stream and blocking
  streams were unaffected, except that contact-buffer growth was unordered.
- Workarounds for released versions with such a stream (checked on fork.15.post2 and fork.16):
  make one indexed call and one contact query on the default stream before
  `gpu_set_cuda_stream()`; before `sync_poses_gpu_to_cpu()`, call
  `gpu_fetch_rigid_dynamic_data()`, `gpu_fetch_articulation_link_pose()` and
  `stream.synchronize()` yourself. Contact-buffer growth and qpos/target uploads have none.

## 3.0.0+fork.16

Joint friction is now **Coulomb effort**, not the deprecated PhysX load-dependent
coefficient: `PhysxArticulationJoint.friction/get_friction/set_friction`,
`set_joint_frictions`, and builder `friction` use N (prismatic) or N*m
(rotational). Static and dynamic efforts are equal, finite, non-negative, default
0.05 (builder/URDF `friction` left unset keeps it); zero disables friction. URDF dynamics friction is applied and clone/reparent
preserves it. Existing GPU between-step property updates remain supported. Material
friction coefficients are unchanged. Old coefficient values are not equivalent efforts.

Other corrected behavior:

- PhysX `gpu_init()` waits for asynchronous contact queries and invalidates the
  contact snapshot, including reinitialization after scene topology changes.
- Orthographic camera aspect ratios use floating-point division; convex collision
  clones retain their properties; rejected attached-shape pose writes are atomic.
  Missing mesh files raise a descriptive RuntimeError rather than invoking UB.
- Attached light setup edits propagate and invalidate renderer resources before
  group sealing. They remain rejected after group `gpu_init()`. An attached textured
  light now rejects `texture=None`; detached components still accept it.
- External `CudaArray` accepts zero-element null-pointer arrays. It uses source
  `__dlpack_device__` if present, otherwise the current CUDA device at import.
  Non-empty pointer checks and borrowed-input ownership are unchanged.
- C++ triangle-mesh constructors add a `char const *` filename overload; string
  literals no longer convert to `bool generateSDF`.
- Native empty CUDA-event synchronization is a no-op. Wheels declare Pillow for
  dome environment-map generation.

New material/body parameters (properties and explicit `get_*`/`set_*` methods):

| API | Contract |
|---|---|
| `PhysxMaterial.friction_combine_mode`, `restitution_combine_mode` | `Literal['average', 'min', 'multiply', 'max']`, default `average`. Invalid strings/non-strings raise `TypeError`. A contact selects the higher-priority mode (`average < min < multiply < max`); friction applies to static/dynamic coefficients independently. Shared shapes/clones observe the same material. The weak default-material cache is unchanged: retain a strong reference; these are not persistent global defaults. |
| `PhysxRigidBodyComponent.max_linear_velocity`, `max_angular_velocity` | COM speed magnitude (length units/s) and angular speed magnitude (rad/s), for rigid dynamics and articulation links. Finite float32 `[0, 1e16f]`, inclusive; otherwise `RuntimeError` without mutation. Defaults remain dynamic `1e16/100`, link `100 * tolerance length/50` (SAPIEN's default tolerance length 0.1 gives linear 10). Articulation clone/reparent preserves limits. PhysX limits before solving, not a hard post-step cap, and link limiting can change momentum. Not joint velocity limits or kinematic target caps. |

For these four new properties, CPU writes are supported between steps (all scenes
sharing a material must be idle). GPU writes are only guaranteed before the first
`gpu_init()`; post-init propagation is not guaranteed, not runtime-frozen, and
CPU readback is not evidence of GPU behavior. Never write during an in-flight step.
Constructors, batch setters, global defaults and material ownership are unchanged.

`gpu_fetch_rigid_dynamic_data()` and `gpu_fetch_articulation_link_pose()` now order PhysX scratch writes after previous consumers on the configured SAPIEN CUDA stream. This fixes earlier snapshots being overwritten by a later fetch across simulation steps. Signatures are unchanged and calls remain asynchronous with respect to the CPU; host/cross-stream consumers still need an explicit wait. See `unittest/test_physx/test_gpu_stream_order.py` for delayed-consumer and contact-order regression coverage.

New configuration:

| API | Contract |
|---|---|
| `PhysxSceneConfig.gpu_index_validation` | `bool`, default `True`. Controls the device-side range check of caller-supplied index buffers (below). Set it to `False` before creating the `PhysxGpuSystem` to remove the per-call stream synchronization for trusted indices; it is frozen at construction, host-side checks (dtype, contiguity, device, entry count) still run, and out-of-range values become undefined behavior. Pickled with the config, so the pickle tuple grows from 15 to 16 fields. |

Behavior changes (signatures unchanged):

| API | Contract |
|---|---|
| Indexed `gpu_apply_*`, `gpu_compute_articulation_*`, `gpu_update_articulation_kinematics` overloads | Index values are range-checked against the rigid-dynamic or articulation `gpu_index` count. Out-of-range or negative entries, or more entries than that count, raise `RuntimeError` before any buffer or PhysX state changes; previously they read and wrote outside SAPIEN/PhysX buffers and could poison the CUDA context. The value check synchronizes the configured SAPIEN CUDA stream once per indexed call unless `PhysxSceneConfig.gpu_index_validation` is off; the entry-count check always runs. Non-indexed overloads are unchanged. |
| `Scene.add_entity`, `Entity.add_component`, `Component.enable()` | When a component rejects an add before modifying its own scene state, previously added components are removed and the entity or component is detached. GPU rigid bodies now check the scene environment ID before registering with PhysX. |
| `RenderTexturedLightComponent` | Adding it to a scene without a `texture` raises `RuntimeError` instead of crashing. |
| Grouped cameras after `RenderSystemGroup.gpu_init()` | Removing the camera's entity (or closing its Scene) waits for in-flight GPU work instead of hanging the group's later `close()`. The group's `update_render()` / `take_picture()` then raise, and re-adding the sealed camera to a scene raises until the group is closed. |
| `sapien.Scene` wrapper | Removed the redundant `__del__` that called `clear()`; `~Scene` already closes the scene. A failing `Scene(...)` constructor now raises its exception instead of segfaulting. |

## 3.0.0+fork.15.post2

PhysX GPU contact-query scheduling:

| API | Contract |
|---|---|
| `gpu_query_contact_pair_impulses(query, synchronize=True)` | Existing behavior remains synchronous by default. `False` enqueues the query on the stream configured by `gpu_set_cuda_stream`. |
| `gpu_query_contact_body_impulses(query, synchronize=True)` | Same optional synchronization contract for net body impulses. |
| `gpu_wait_contact_queries()` | Synchronize queued contact copies/query kernels before host or cross-stream access. `step()` / `step_start()` also wait for an outstanding asynchronous query before the next simulation invalidates contact pointers. |

Contact data storage grows automatically when the reported contact count exceeds the current capacity.

Articulation qpos/qvel/qacc/target, link-velocity, and incoming-joint-force fetches are ordered onto the stream configured by `gpu_set_cuda_stream`. Existing fetch signatures are unchanged. Host download helpers wait for that stream before copying to CPU; callers performing their own host or cross-stream reads must do the same.

## 3.0.0+fork.15.post1

New terminal lifecycle surface:

| API | Contract |
|---|---|
| `Scene.close()` / `is_closed` | Terminal and idempotent; removes entities, detaches systems, returns managed environment-ID slots, and rejects reuse. Use `Scene.clear()` when the Scene must remain reusable. |
| `PhysxSystem.close()` / `is_closed` | Close every owning Scene and release exported CUDA views first. Closed systems reject steady-state APIs. `PhysxGpuSystem.wait_idle()` drains in-flight simulation/CUDA work and is called by `close()`. |
| `RenderCameraGroup.close()`, `RenderSystemGroup.close()`, `RenderSystem.close()` | Close render groups before Scenes, then close detached render systems. `RenderSystemGroup.close()` closes its retained camera groups. |
| `sapien.physx.get_live_resources()` / `can_shutdown()` / `shutdown()` | Diagnose blockers, preflight, then release PhysX caches, per-device CUDA-context-manager leases, engine, and defaults. |
| `sapien.render.get_live_resources()` / `can_shutdown()` / `shutdown()` | Diagnose blockers, clear library-owned default-ground textures, wait for Vulkan/CUDA work, and release the render engine/context. |
| `sapien.get_live_resources()` / `can_shutdown()` / `shutdown()` | Side-effect-free joint preflight; shutdown releases render before PhysX so a later job can initialize both again in the same Python process. |

Behavior and ownership changes:

- `Scene`, `PhysxSystem`, `RenderSystem`, `RenderSystemGroup`, and `RenderCameraGroup` support context managers whose exit calls terminal `close()`.
- CUDA arrays owned by `PhysxGpuSystem`, `RenderSystem.cuda_object_transforms`, and `RenderCameraGroup` image/pose buffers reject raw `__cuda_array_interface__` export. Use `.torch()`, `.jax()`, `.cupy()`, or `.dlpack()`; the derived consumer carries a lifecycle guard and must be released before the owner can close. Component/shape-owned CUDA buffers without an explicit close owner retain borrowed-view semantics.
- `sapien.shutdown()` never calls `cudaDeviceReset()`: it preserves the CUDA primary context shared with Torch/JAX. Use a fresh process when process-exit-equivalent CUDA isolation is required.

Build-only post-release fix:

- `fork.15.post1` renames the C++ parameter identifiers of inline light shadow setters from the Windows SDK macro names `near` / `far` to `value`. Python signatures and setter behavior are unchanged.

## 3.0.0+fork.14

Removed, with replacement:

| Removed | Use instead |
|---|---|
| `PhysxGpuSystem.set_scene_environment_id(s)`, bulk setter, `allow_duplicate` | `Scene.set_environment_id()`, or declare `num_scenes` |
| `Scene.environment_id` setter | `Scene.set_environment_id()`; property is read-only |
| `PhysxSceneConfig.gpu_broadphase_env_id_bits`, writable `gpu_broadphase_nb_bits_env_id_x/y/z` | `set_gpu_broadphase_env_id_bits(x, y, z)` |
| `set_gpu_broadphase_env_count`, `gpu_broadphase_env_band_count`, `gpu_broadphase_max_env_count` | declare `num_scenes` |
| module-level `broadphase_env_id_bits_for_env_count`, `max_broadphase_env_count`, `broadphase_env_id_window` | — |
| `PhysxGpuSystem.has_shared_environment_scene`, `has_managed_broadphase_env_ids`, `manages_collision_group_scene_ids`, `broadphase_env_id_window`, `broadphase_env_band_count` | — |
| `RenderMaterial.diffuse_texture` and its getter/setter | `base_color_texture` |

Behavior that no docstring will warn you about:

- Environment IDs have two disjoint modes. `num_scenes = N` makes SAPIEN the sole assigner and `Scene.set_environment_id()` raises; leaving it unset makes `Scene.get_or_assign_environment_id()` raise instead. In manual mode duplicate IDs are legal and put those scenes in one environment.
- `num_scenes` caps scenes held *at once*, not over the run; destroyed or shared scenes return their slot.
- `Scene.environment_id` is the raw ID; `PhysxGpuSystem.get_broadphase_environment_id()` is what PhysX receives. They differ only when a shared scene exists.
- `set_light_directions` rejects spot and textured lights.
- Misconfigurations raise at `PhysxGpuSystem()` construction, not at first body.

Packaging:

- PhysX Linux binaries moved to the `<version>-Linux` release tag, matching `-windows`. Affects any Docker pre-bake step; see [`../gpu-workflows.md`](../gpu-workflows.md).
- Wheels before fork.14 claimed `manylinux_2_28` but needed glibc 2.38 and failed to import on 2.28–2.37.
