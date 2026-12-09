(customize_shaders)=

# Customize Shaders

SAPIEN renderer shader packs are directories of GLSL files loaded at runtime.
The shader-pack interface is experimental and may change, but the current repo
uses the layout described here.

This page focuses on API names and file locations that match the current source
tree. Read the shader files in `vulkan_shader/` for the exact binding layout.

## Shader-pack directories

The packaged shader directories are copied into `sapien/vulkan_shader` when a
wheel is built. In the source tree they live at the repository root:

- `vulkan_shader/default`: default rasterization shader pack;
- `vulkan_shader/rt`: ray-tracing shader pack;
- `vulkan_shader/rt_batch`: batched ray-tracing compute shader pack for `RenderCameraGroup`;
- additional packs such as `minimal`, `point`, `vertex_color`, `vr_default`, and
  `shadow_catcher`.

To locate the installed shader directory:

```shell
python -c 'import importlib.resources as r; print(r.files("sapien").joinpath("vulkan_shader"))'
```

Every pack declares what a `RenderConfig` may set in its `pack.json`; see
[pack.json](#pack-json) below. Select a shader pack per consumer with
`sapien.render.RenderConfig`, or change the process-wide defaults that new cameras
and windows copy:

```python
import sapien

# one camera with a config of its own
config = sapien.render.RenderConfig("default")
camera = scene.add_camera(
    "camera", 640, 480, 1.0, 0.1, 100.0, render_config=config
)

# ray tracing, for every camera and window created next
rt_config = sapien.render.RenderConfig("rt")
rt_config["spp"] = 32
rt_config["maxDepth"] = 8
rt_config.denoiser = "oidn"
sapien.render.set_default_render_config("camera", rt_config)
sapien.render.set_default_render_config("viewer", rt_config)
```

A relative pack name such as `"rt"` is resolved under the installed shader
search path. A custom directory path can also be supplied, and
`config.shader_pack` returns the canonical directory. Consumers copy the config
they are given: editing it afterwards does not affect cameras or windows that
already exist.

## pack.json

Every shader pack directory must contain a `pack.json` next to its entry point
(`gbuffer.vert`, `camera.rgen` or `batch.comp`). A pack without one, or with a
malformed one, raises when a `RenderConfig` names it, and the message names the
directory and points here. The file declares the pack's **parameters** and its
optional **presets**:

```json
{
  "parameters": {
    "spp": {
      "kind": "uniform",
      "type": "int",
      "default": 32,
      "minimum": 1,
      "description": "Samples per pixel accumulated per frame."
    },
    "shading": {
      "kind": "variant",
      "type": "enum",
      "values": ["visibility", "lambert", "pbr"],
      "default": "lambert",
      "define": {
        "visibility": "SHADING_VISIBILITY",
        "lambert": "SHADING_LAMBERT",
        "pbr": "SHADING_PBR"
      },
      "description": "Shading tier."
    }
  },
  "presets": {"pbr": {"shading": "pbr"}}
}
```

Each parameter takes:

| Field | Meaning |
|---|---|
| `kind` | `"uniform"`: applied to the renderer (a specialization constant of a rasterization pack, a push-constant member of a ray-tracing pack). `"variant"`: selects shader source through a preprocessor definition and is fixed for the life of a renderer. |
| `type` | `"bool"`, `"int"`, `"float"` or `"enum"` (variants only; a uniform enum is rejected). |
| `default` | Required. The value the parameter takes when a config does not assign it. This is the pack's only default: the renderer applies it. |
| `minimum`, `maximum` | Optional inclusive bounds of an int or float, checked at assignment. |
| `values` | Required for an enum: the allowed strings. |
| `define` | Variants only. Required for `bool`, `int`, and `float` variants (a bool defines `NAME` when true; int/float define `NAME value`); for `enum`, maps each value to a definition (`""` defines nothing). |
| `description` | Optional one-sentence text, reported through `RenderConfig.parameters`. |

`presets` maps a preset name to parameter assignments:
`RenderConfig("rt_batch", preset="pbr")` assigns `shading = "pbr"`, exactly as if
every entry had been written to the config. An unknown preset raises naming the
pack and the presets it declares.

`post` lists the [post-processing passes](#post-processing-passes) of a
rasterization or ray-tracing pack, in order: `"post": ["tonemap"]`.

Assignment is checked immediately against the manifest, so a typo or a wrong type
fails where it is written rather than at renderer creation:

```python
config = sapien.render.RenderConfig("rt_batch")
config["spp"] = 8            # int parameter
config["shadows"] = True     # bool variant: defines SHADOWS
config["shading"] = "pbr"    # enum variant: defines SHADING_PBR
config["exposure"]           # 1.0, the pack.json default
print(config.parameters["spp"])   # kind, type, default, minimum, description
print(config.presets)             # ["visibility", "lambert", "pbr"]
```

- `cfg[name] = value` raises `RuntimeError` naming the key and the pack for an
  unknown name, a wrong type and an out-of-range value; an `int` assigned to a
  `float` parameter is accepted and stored as a float.
- `cfg[name]` returns the **effective** value: the assignment, else the default.
  `name in cfg` is true only for explicit assignments; `del cfg[name]` reverts to
  the default.
- `cfg.properties` is the dict of explicit assignments only.
- Assigning `cfg.shader_pack` re-validates every explicit assignment against the
  new pack.json and raises without changing anything if one is invalid.

A **uniform** parameter is applied with its effective value every time a renderer
is created or the config is applied to an existing one: a bool as `0`/`1`, an int
as an integer specialization constant or push-constant member, a float likewise.
When the shader does not declare a uniform the manifest declares (or declares it
with another scalar type) the renderer creation raises `RuntimeError` naming the
parameter, the declared type and the pack, e.g. `<pack>/pack.json declares uniform
"spp" as int but the shader declares it as float`. There are no SAPIEN-side
defaults beyond the manifest: a pack that declares `spp` with default 32 renders
32 samples per pixel without any assignment.

A **variant** parameter produces the pack's preprocessor definitions from the
effective values (`bool true` → `NAME`, `int`/`float` → `NAME value`, enum → its
mapped name). `camera.set_property` rejects a variant parameter: recreate the
camera with a config that assigns it instead.

The parsed manifests are cached per pack directory. After editing a `pack.json`
call `sapien.render.clear_cache(models=False, images=False, shaders=True)`, which
drops them together with the compiled shaders.

## Shader ownership

The shader packs under SAPIEN's `vulkan_shader/` directory are the canonical
runtime assets shipped in the `sapien` wheel. They define SAPIEN-specific render
targets, material behavior, segmentation outputs, and visual defaults. The
`svulkan2` library, vendored in this repository at `3rd_party/sapien-vulkan-2`,
owns the generic shader-pack loader, renderer implementation, and its private
`shader_internal/` compute shaders. Its top-level `shader/`
directory is for standalone examples and is not a second source for SAPIEN's
built-in packs.

Keep product shader changes in SAPIEN unless they require a renderer capability
or fix in `svulkan2`. This separation avoids two copies of the built-in packs
drifting while still keeping renderer-internal shaders next to the code that
uses them.

## Color management

Rasterization and ray tracing both shade in linear HDR and use the same display
transform for the `Color` target. The default raster, VR, ray-tracing, and shadow
catcher packs use ACES fitted tone mapping followed by the sRGB output transfer
function. Gamma 2.2 and plain sRGB transforms remain available for compatibility
and data inspection:

```python
camera.set_property("exposure", 1.0)
camera.set_property("toneMapper", 2)
```

`toneMapper` selects the curve: `0` gamma 2.2, `1` sRGB, `2` ACES fitted + sRGB
(the default), `3` Khronos PBR Neutral + sRGB, `4` AgX + sRGB and `5` Filmic +
sRGB (Hable). The parameter's `description` in `pack.json`, reported through
`RenderConfig.parameters`, spells out the same list.

These are uniform parameters of the pack's `pack.json`, applied from the
`RenderConfig` at creation; `camera.set_property` overrides one at runtime.

The viewer's Render panel builds one widget per uniform parameter from
`RenderConfig.parameters`, so it exposes exactly the parameters of the current
pack (types and ranges included) for both rasterization and ray tracing.
Ray-tracing `HdrColor` and `Radiance` targets remain linear; use `Color` when
saving a display-ready image.

## Default visual style

A newly created render system has a neutral ambient fill of `[0.12, 0.12,
0.12]`. When no environment map is assigned, the default raster shader derives
a neutral studio environment from that fill. It provides image-based diffuse
lighting, visible dielectric reflections, and a sky/ground background instead
of sampling the renderer's black placeholder cubemap. Calling
`scene.set_environment_map(...)` replaces this fallback.

The default raster shader applies half-resolution Ground-Truth Ambient Occlusion
(GTAO) to indirect light. Its camera properties can be tuned per camera, or the
effect can be disabled by setting its strength to zero:

```python
camera.set_property("ambientOcclusionStrength", 0.65)
camera.set_property("ambientOcclusionRadius", 0.3)  # scene units
# camera.set_property("ambientOcclusionStrength", 0.0)
```

The built-in `default` and `vr_default` packs run the `ao` pass (`ao.vert` /
`ao.frag`, writing `AmbientOcclusion` at `ceil(W/2) × ceil(H/2)`) between `gbuffer`
and `deferred`; `deferred.frag` filters it against depth and upsamples it. AO
supplies local contact shading, but cast shadows still require a light
created with `shadow=True`. A useful starting point for a meter-scale robotics
scene is:

```python
scene.set_ambient_light([0.12, 0.12, 0.12])
scene.add_directional_light(
   [1, 1, -1], [2.0, 1.9, 1.8], shadow=True
)
```

With many small cameras, such as a `RenderCameraGroup` over hundreds of
environments, GTAO and the directional shadow cascades are the largest costs of
the `default` pack. Setting `ambientOcclusionStrength` to `0` on the cameras'
`RenderConfig` skips the GTAO work, and `shadow_cascades=1` renders one shadow
map over the light's whole `shadow_scale` instead of 3 nested ones, at a third
of the shadow passes and memory (a 2048 map takes 16 MiB per cascade per
scene), with coarser shadows near the light's origin:

```python
config = sapien.render.RenderConfig("default")
config["ambientOcclusionStrength"] = 0.0
scene.add_directional_light([1, 1, -1], [2.0, 1.9, 1.8], shadow=True, shadow_cascades=1)
```

On an RTX 3090, 256 environments with one shadowed directional light and
128×128 cameras take 22.2 ms per frame with the defaults, 17.9 ms with one
cascade and 14.7 ms with both changes. 1024 environments at `shadow_map_size=2048`
need 48 GiB of shadow maps with 3 cascades and fit in 24 GiB only with one.

`RenderMaterial()` defaults to a neutral white dielectric with `specular_weight=1.0`,
`ior=1.5` (a normal-incidence reflectance of 0.04) and `roughness=0.45`, so adding a color or
color texture retains a useful PBR response. Primitive visuals that omit a material use a
light blue-gray variant.
`Scene.add_ground` and `Scene.add_heightfield` instead use a subtle mipmapped
checker with `roughness=0.6` for scale cues and broader floor reflections.
Explicit render materials are never modified.

These raster effects approximate a polished real-time viewport. Use the `rt`
shader pack when physically traced object-to-object reflection, refraction, or
indirect lighting is required.

## Rasterization pipeline

A rasterization shader pack contains a required `gbuffer` pass and optional
passes. The default pack currently contains files such as:

- `gbuffer.vert` and `gbuffer.frag` for opaque geometry;
- `gbuffer1.vert` and `gbuffer1.frag` for transparent geometry;
- `shadow.vert` and `shadow.frag` for shadow maps (a depth-only pass, so it can only
  alpha-test the material's coverage: `materialCoversOpaquePass` in `common/material.glsl`
  keeps a fragment whose coverage reaches one half, which cuts out `MASK` holes and drops the
  `BLEND` texels below the threshold);
- `deferred.vert` and `deferred.frag` for deferred lighting;
- `composite.vert` and `composite0.frag` for tone mapping and the display
  targets;
- `point.*` and `line.*` for point and line rendering.

`vr_default` and `point` reuse `default`'s sources: most of their files are one-line
`#include "../default/..."` entries, and the shader bodies they share live in
`default/*.glsl`. Includes resolve relative to the including file, so a pack copied
from one of them needs those `default` files too.

Render targets are named by the GLSL output name without the `out` prefix. For
example, `outColor` is read as `camera.get_picture("Color")`. Use
`camera.get_picture_names()` to inspect targets available from the current
shader pack.

```python
scene.update_render()
camera.take_picture()
print(camera.get_picture_names())
color = camera.get_picture("Color")
color_cuda = camera.get_picture_cuda("Color")
```

`get_picture` replaces the old `get_float_texture`, `get_uint32_texture`,
and `get_color_rgba` helpers. `get_picture_cuda` returns a
`sapien.CudaArray`; use its `torch()`, `cupy()`, `jax()`, or
`dlpack()` adapters to interoperate with GPU libraries.

## Common uniform sets

The default rasterization shader pack uses include files that define the current
descriptor-set names and binding layout:

- `camera_set.glsl` defines `CameraBuffer` / `cameraBuffer` with
  `viewMatrix`, `projectionMatrix`, inverse matrices, width, and height.
- `common/scene.glsl` defines the scene-wide set of objects, materials and
  textures; see [Raster shader pack interface](#raster-shader-pack-interface-scene-wide-descriptor-set).
- `scene_set.glsl` defines the lights and shadows: `SceneBuffer` / `sceneBuffer`
  (`ambientLight`), the uniform buffers `PointLights`, `DirectionalLights` and
  `SpotLights` (records of `common/light_data.glsl`, shared with the ray-tracing
  packs), `ShadowBuffer` / `shadowBuffer`, the shadow-map samplers, the
  environment sampler and the BRDF lookup texture.

The renderer sets the light counts as specialization constants:
`NUM_POINT_LIGHTS`, `NUM_DIRECTIONAL_LIGHTS` and `NUM_SPOT_LIGHTS` size the
light arrays (each holds one entry more, so none is empty) and bound the
lighting loops, and a change of count rebuilds the pipelines. There is no fixed
limit on the number of lights of a kind; a scene whose lights of one kind
exceed the device's uniform-buffer range (65536 bytes on NVIDIA: 2047 point or
directional, or 371 spot and textured lights) raises `RuntimeError`. Within
each kind the lights that cast shadows come first and use the shadow map of the
same index; their number is `NUM_POINT_LIGHT_SHADOWS`,
`NUM_DIRECTIONAL_LIGHT_SHADOWS` or `NUM_SPOT_LIGHT_SHADOWS`, bounded by the
shadow-map arrays of the pack. The `NUM_TEXTURED_LIGHT_SHADOWS` textured lights
follow the `NUM_SPOT_LIGHTS` spot lights in `SpotLights`.
`common/raster_lighting.glsl` sums the direct light of all of them
(`sapienAddDirectLighting`) for the passes of the built-in packs. Each
shadow-casting directional light uses 1 to 3 concentric shadow cascades (its
`shadow_cascades`, default 3), one layer each of a `sampler2DArray`
(`samplerDirectionalLightDepths[N]`). `ShadowBuffer.directionalLightBuffers`
keeps 3 entries per light, of which the first `shadow_cascades` are written,
finest first; a shader reads the count with `textureSize(sampler, 0).z`. This
matches point lights' `samplerCube` and `6 * N` entries in `pointLightBuffers`;
shadow maps are owned by the scene and shared across cameras.

When writing a custom shader pack, keep these names and layouts compatible with
the renderer code or copy and modify the provided include files.

## Geometry input

G-buffer vertex shaders may consume built-in mesh attributes including
`position`, `normal`, `uv`, `tangent`, `bitangent`, and `color`.
`position` must be at `location = 0`. Other attributes are optional, but when
used their locations should be consecutive.

```glsl
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 uv;
layout(location = 3) in vec3 tangent;
layout(location = 4) in vec3 bitangent;
```

All `gbuffer` passes in a shader pack should agree on the vertex layout.

## Ray-tracing pipeline

A ray-tracing shader pack is recognized by `camera.rgen`. The current `rt`
pack also includes hit/miss shaders and shared GLSL headers; its `Color` comes
from the post-processing passes of its `pack.json`. Configure ray tracing with a
`RenderConfig`:

```python
config = sapien.render.RenderConfig("rt")
config["spp"] = 32
config["maxDepth"] = 8
config.denoiser = "oidn"
camera = scene.add_camera(
    "camera", 640, 480, 1.0, 0.1, 100.0, render_config=config
)
```

When a key is absent, the pack.json default applies: the built-in `rt` pack
declares `spp=32`, `maxDepth=8`, `aperture=0.0`, `focusPlane=1.0`,
`russianRoulette=True`, `russianRouletteMinBounces=2`, `clampIndirect=0.0`,
`lightSampling="mis"`, `exposure=1.0` and `toneMapper=2`. The denoiser is a
separate `RenderConfig` property and defaults to none.

The renderer fills these optional push-constant members by name when a pack
declares them: `frameCount` (frames accumulated since the last restart; `0`
on the first), `frameSeed` (the camera's render counter, which never resets;
seed random numbers with it so noise changes between frames even when
accumulation restarts every frame), the light counts, `envmap`, and
`ambientLight`. Other `int` and `float` members are set with
`camera.set_property`; changing one restarts accumulation. A name neither the
pack nor one of its post-processing passes declares raises `RuntimeError`
naming the key and the pack, instead of being silently dropped.

The ray-generation shader declares storage images such as `outHdrColor`,
`outAlbedo`, `outNormal`, `outSegmentation`, `outRadiance`, `outPosition`,
`outDepth`, `outMotionVector`, `outEmission`, `outDiffuseDirect`,
`outSpecularDirect`, `outDiffuseIndirect`, and `outSpecularIndirect` (with
previous-frame transforms in `PrevTlasInstances` at scene binding 20). Read
them from Python by target name after `take_picture`.

The scene set (`rt/scene_set.glsl`) holds one record per material of the scene in
`materials.m[]`: the `Material` of the rasterization packs
(`common/material.glsl`), selected by `GeometryInstance.materialIndex`. Its texture
fields are slots of the bindless `textures[]`, `-1` for none:

```glsl
Material mat = materials.m[geometryInstances.i[instanceId].materialIndex];
vec4 albedo = mat.baseColor;
if (mat.baseColorTexture >= 0)
  albedo *= texture(textures[nonuniformEXT(mat.baseColorTexture)],
                    materialUV(mat.textureTransforms[0], uv));
```

`common/openpbr.glsl` turns a record into OpenPBR shading parameters
(`openpbrSurface`) and evaluates (`openpbrEvalReflection`), samples (`openpbrSample`) and
gives the pdf (`openpbrPdfReflection`) of its lobes in a local shading frame; the `rt`,
`shadow_catcher` and `rt_batch` packs all shade with it. `batch.comp` declares the same
`Materials` block (binding 5 of its scene set). Editing a material restarts accumulation.
Giving a material a texture none of the scene's materials used before rebuilds the scene's
ray-tracing tables before the next frame; a batched group cannot grow its `textures[]`
after `gpu_init()` and raises `RuntimeError` instead.

A ray-tracing pack needs `camera.rgen`, `camera.rmiss`, `camera.rchit` and
`camera.rahit`; `point.rint` with `point.rchit` adds point sets, and an optional
`shadow.rmiss` becomes miss shader 1. The built-in `rt` and `shadow_catcher` packs
trace shadow rays inline with a ray query from the closest-hit shader
(`common/rt_shadow.glsl`, `traceShadowTransmittance`) and have no `shadow.rmiss`: a
`traceRayEXT` from the closest-hit shader suspends it and moves its whole state (the
surface's OpenPBR material and the payload) through the ray-tracing stack for every
shadow ray, which cost about five times as much per sample.

The camera ray's payload (`rt/ray.glsl`) carries only the path state. The closest-hit
or miss shader that finds the first surface a pixel's first sample sees writes that
surface's `outAlbedo`, `outNormal`, `outPosition`, `outDepth`, `outMotionVector` and
`outSegmentation` itself (`rt/outputs.glsl`, `writeGeometricAovs`) when `camera.rgen`
sets the payload's `recordAovs`. A pack doing the same must give its camera and output
sets to the closest-hit and miss stages too, as the renderer's descriptor-set layouts
do: each payload word is copied through the ray-tracing stack at every trace call, so
returning these outputs in the payload made every bounce slower.

The renderer compiles its ray-tracing pack once per combination of what the scene
contains: it defines `SAPIEN_NO_COAT`, `SAPIEN_NO_FUZZ`, `SAPIEN_NO_TRANSMISSION` (no
transmission weight or texture) and `SAPIEN_NO_ANISOTROPY` when no material of the
scene uses that OpenPBR feature, and `SAPIEN_NO_POINT_LIGHTS`,
`SAPIEN_NO_DIRECTIONAL_LIGHTS`, `SAPIEN_NO_SPOT_LIGHTS` (spot and textured lights),
`SAPIEN_NO_PARALLELOGRAM_LIGHTS`, `SAPIEN_NO_ENVIRONMENT_SAMPLING` (no environment map)
and `SAPIEN_NO_EMISSIVE_SAMPLING` (no emissive material) when it has none of that light.
`openpbrSurface` and the light loops of `rt/shading.glsl` then replace the parameter or
count by the value it has anyway, so the image does not change while the compiler drops
the unused code. A scene that gains or loses such a feature recompiles the pack and
rebuilds the camera's ray-tracing resources on its next frame, as a scene change does.
Custom packs may test the same defines.

## Post-processing passes

`"post"` in `pack.json` lists compute passes that run in the listed order, each
reading the colour the previous one wrote. A pass `name` is the file
`<pack>/post/<name>.comp` if the pack ships it, else the built-in
`vulkan_shader/post/<name>.comp`.

The built-in passes, in chain order for the `rt` pack, are:

| Pass | Effect | Parameters (neutral value) |
|---|---|---|
| `bloom` | soft-knee thresholded gaussian glow added in linear HDR | `bloomIntensity` (0, off), `bloomThreshold` (1), `bloomRadius` (4 px, 0.5–8), `bloomKnee` (0.5) |
| `color_grade` | EV exposure, Bradford white balance, ASC CDL, contrast, saturation | `exposureEV` (0), `whiteBalanceTemp` (6500 K), `whiteBalanceTint` (0), `contrast` (1), `saturation` (1), `cdlSlope` (1), `cdlOffset` (0), `cdlPower` (1) |
| `tonemap` | exposure, tone curve, display encoding | `exposure` (1), `toneMapper` (2) |
| `lens` | Brown-Conrady distortion, chromatic aberration, vignette, film grain, sensor noise | `lensDistortionK1` (0), `lensDistortionK2` (0), `chromaticAberration` (0), `vignetteStrength` (0), `vignetteSmoothness` (0.5), `filmGrain` (0), `sensorReadNoise` (0), `sensorShotNoise` (0), `noiseSeed` (0) |
| `fxaa` | FXAA 3.11 edge smoothing on display-referred colour | `fxaaEdgeThreshold` (0.125), `fxaaSubpix` (0.75) |

The chain seeds each pass's parameters with the values that leave a pass at its
default effect, so a pass listed without its parameters declared in `pack.json`
still runs at that effect and a pass the shader declares but `pack.json` does not
is simply not tunable: to expose a parameter, declare it as a uniform parameter of
`pack.json`. `bloom`, `color_grade` and `lens` are then identity at their seeded
values (`bloomIntensity` 0, `exposureEV` 0, `lensDistortionK1` 0, ...), while
`fxaa` smooths edges (`fxaaEdgeThreshold` 0.125, `fxaaSubpix` 0.75) and `tonemap`
applies its curve (`exposure` 1, `toneMapper` 2). A seeded value that is not zero
(`cdlSlope`, `toneMapper`, …) therefore never falls back to the zero-filled push
constant. Every lens effect is radial in pixels, so the
distortion, the chromatic aberration and the vignette are circular on
non-square images; `chromaticAberration` scales the green pixel radius by
`1 ± 2 ×` its value for the red and blue channels.

| Pack | First pass reads | Last pass writes |
|---|---|---|
| ray tracing | `HdrColor`, after denoising | `Color`; without `"post"` there is no `Color` |
| rasterization | the render target `Lighting` (must be `r32g32b32a32sfloat`) | `PostColor`, which a later pass samples as `samplerPostColor` |

A rasterization pack runs its chain right before the first pass that samples
`samplerPostColor`; listing passes without such a pass raises, and so does MSAA.
The built-in rasterization packs list no passes and tone-map in
`composite0.frag`: the compute passes between two render passes cost a fixed
amount per camera, which is negligible for a few large images but lowered the
throughput of `default` by 17-19% with 1024 cameras of 64x64 or 128x128 pixels
on an RTX 5090. To post-process a copy of `default`, list the passes in its
`pack.json`, and in `composite0.frag` sample `samplerPostColor` instead of
`samplerLighting` and drop the `sapienToneMap` call and the `exposure` and
`toneMapper` constants. `"post"` in an `rt_batch` pack raises.

```glsl
#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0, rgba32f) uniform readonly image2D inColor;
layout(set = 0, binding = 1, rgba32f) uniform writeonly image2D outColor;
layout(push_constant) uniform Parameters { float gain; };

void main() {
  ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(pixel, imageSize(outColor)))) return;
  vec4 color = imageLoad(inColor, pixel);
  imageStore(outColor, pixel, vec4(color.rgb * gain, color.a));
}
```

- `inColor` and `outColor` (both `rgba32f`, set 0) are required: the colour from
  the previous pass and the colour for the next one.
- In a ray-tracing pack any other storage image is the renderer's image of that
  name, for example `Albedo` or `Normal`; a rasterization pack has none.
- The `int` and `float` members of the push-constant block are parameters:
  declare them as uniform parameters in `pack.json` and set them through the
  `RenderConfig` or `camera.set_property`. Changing one keeps the samples a
  ray-tracing camera accumulated and does not rebuild rasterization pipelines.
  A name used by several passes is one parameter.
- A pass's push-constant member that `pack.json` does not declare is not
  tunable, so a pass is only adjustable through the parameters its pack
  declares; the built-in passes keep their neutral defaults when undeclared.
- Dispatch covers the image rounded up to the local size, so skip pixels
  outside it as above.

## Batched ray-tracing pipeline

A pack containing `batch.comp` is a **batched** ray-tracing pack. `RenderConfig.kind`
reports it as `"batch_ray_tracing"`, and such a pack has no per-camera renderer: a
`RenderCameraGroup` builds one group renderer for all of its cameras. The built-in
example is `vulkan_shader/rt_batch`.

`batch.comp` is a compute shader with `local_size` 8x8x1, compiled at run time like
any other pack, so the variant parameters of its `pack.json` apply:

```
gl_GlobalInvocationID.xy   pixel
gl_GlobalInvocationID.z    camera row of the group
```

One dispatch covers every camera of the group. All cameras share one resolution;
`width`, `height` and `cameraCount` are push-constant members the renderer
writes. Every other push-constant member is a **uniform** parameter of the pack's
`pack.json`, applied from the group's `RenderConfig` (the built-in pack declares
`exposure` default 1.0, `toneMapper` default 0 and `spp` default 1, 1..32); a
uniform the shader does not declare raises at `gpu_init()`. Each camera row
carries the index of its environment; trace with `GL_EXT_ray_query` against
`tlas[nonuniformEXT(envIndex)]`, since neighbouring workgroups may belong to
different environments.

### Output blocks

Each requested picture is declared as a `std430` storage buffer whose block name is
`Out<Name>`. The renderer reflects the block and its element type selects the
picture format:

| Block element | Picture format |
|---|---|
| `vec4 c[]` | `r32g32b32a32Sfloat` |
| `uint c[]` | `r8g8b8a8Unorm` (packed 8-bit colour; default of `Color`) |
| `uvec4 c[]` | `r32g32b32a32Uint` |
| `float c[]` | `r32Sfloat` |

The built-in pack declares `Color`, `Albedo`, `Depth`, `Normal`, `Position` and
`Segmentation`. Only requested pictures are compiled in: the renderer defines
`OUTPUT_<NAME>` for each picture of the camera group, so guard every block:

```glsl
#ifdef OUTPUT_COLOR
layout(std430, set = 0, binding = 0) writeonly buffer OutColor {
#ifdef COLOR_FORMAT_R32G32B32A32SFLOAT
  vec4 c[];
#else
  uint c[];
#endif
} outColor;
#endif
```

Writing a picture nobody asked for is not possible; reading one nobody asked for
fails to compile. `picture_formats` maps to `<NAME>_FORMAT_<FORMAT>` (upper case,
for example `COLOR_FORMAT_R8G8B8A8UNORM`), and after compiling the reflected element
type must equal the requested format or construction raises.

### Shading tiers

The tier is the `shading` **variant** parameter; it is fixed for the life of the
camera group because it selects shader source:

- `visibility` (`SHADING_VISIBILITY`) — primary ray only; albedo, depth, normal, position,
  segmentation.
- `lambert` (`SHADING_LAMBERT`, the default) — emission + the base's diffuse lobe under the
  ambient light and every light.
- `pbr` (`SHADING_PBR`) — every lobe of the OpenPBR material (`common/openpbr.glsl`): fuzz,
  coat, metal, specular and diffuse.

```python
config = sapien.render.RenderConfig("rt_batch", preset="pbr")
config["shadows"] = True    # the `shadows` bool variant defines SHADOWS
config["maxShadowLights"] = 2
```

The `shadows` bool variant casts a shadow ray for each of the first
`maxShadowLights` (default 4) lights facing the surface point, respecting
`alpha_mode`, base-colour alpha, and `object.transparency` (`visibility`);
later lights are unshadowed. Coverage is decided per shape (stacked shapes of one
body decide independently), and camera and shadow rays draw independent decisions
from the same fixed hash of pixel, sample, triangle and shape, so a frame repeats
exactly. A covered front face blocks, and so do both faces of a two-sided or
thin-walled material; the back face of an opaque one-sided material is ignored, as
for the camera ray. Points are spheres and cast round shadows. The `spp` uniform supersamples the primary ray with a fixed,
deterministic Halton pattern; there is no accumulation and no denoiser, and there is
no `SPP` preprocessor definition. The BSDF lives in `vulkan_shader/common/openpbr.glsl`,
shared with the `rt` pack, so a custom batched pack and the `rt` pack shade a surface under
a light identically.

## Changing target formats

Set `picture_formats` on the config of a camera if a target needs a
non-default image format. The setting applies to that camera only.

```python
config = sapien.render.RenderConfig("default")
config.picture_formats = {"Color": "r8g8b8a8unorm"}
camera = scene.add_camera(
    "camera", 640, 480, 1.0, 0.1, 100.0, render_config=config
)
camera.get_picture("Color").dtype  # uint8
```

Standalone ray-tracing packs (`rt`, `shadow_catcher`) write fixed-format storage
images, so `picture_formats` raises on them; rasterization packs and `rt_batch`
(via `<NAME>_FORMAT_<FORMAT>` defines, e.g. `{"Color": "r32g32b32a32Sfloat"}`)
both support `picture_formats`.

## Tips for custom packs

0. Shader files and the pack's `pack.json` are compiled and parsed when a pack
   is first used and then cached. After editing a file, one of its includes or the
   `pack.json`, call
   `sapien.render.clear_cache(models=False, images=False, shaders=True)` and
   create a new camera; a compile error raises `RuntimeError` with the file
   and line.
1. Copy an existing pack from `vulkan_shader/default` or `vulkan_shader/rt`,
   including its `pack.json`, and delete the parameters your shader does not
   declare. A parameter the manifest keeps but the shader drops raises when a
   renderer is created.

2. Point the camera and viewer configs to your copy:
   `sapien.render.RenderConfig("/path/to/pack")`.
3. Keep the required buffer and sampler names unchanged unless you also update
   the renderer code.
4. Add new render targets with `out<Name>` in rasterization or `out<Name>`
   storage images in ray tracing, then read them with `camera.get_picture`.
5. Validate with a tiny scene and `camera.get_picture_names()` before using the
   shader pack in a larger workload.


## Raster shader pack interface (scene-wide descriptor set)

Custom raster packs must include `common/scene.glsl` once per pass (`#define SET_NUM n`
before the include) instead of `object_set.glsl` / `material_set.glsl`. Each draw binds the
set at its own instance and material, so `instance` and `material` are the drawn object's
data in every stage (uniform buffers: storage-buffer reads in a fragment shader cost up to
10% of throughput). `materials[]` and `transforms[]` reach any entry. Shadow passes draw the
same instances and read `transforms[instance.transformIndex]` as well.

Old access -> new access:

```glsl
// old
mat4 model = objectTransformBuffer.modelMatrix;
outSegmentation = objectDataBuffer.segmentation;
vec4 albedo = materialBuffer.baseColor;
albedo *= texture(colorTexture, uv);

// new
mat4 model = transforms[instance.transformIndex];
outSegmentation = instance.segmentation;
vec4 albedo = material.baseColor;
if (material.baseColorTexture >= 0)
  albedo *= texture(textures[nonuniformEXT(material.baseColorTexture)], uv);
```

`Material` is 512 bytes (`common/material.glsl`, `svulkan2/scene/material_data.h`): the first
batch of the OpenPBR Surface 1.1 parameters, seven texture slots (`-1` = none; base colour,
roughness, normal, metallic, emission, transmission, occlusion) with their UV transforms, and
a reserved tail for the OpenPBR parameters to come. Read a texture's UV with
`materialUV(material.textureTransforms[slot], uv)`.

The rasterization packs (`common/raster_material.glsl`) keep their base BRDF (Lambert plus
GGX) with the base colour times `baseWeight` and the F0 `materialDielectricF0` of `ior` and
`specularWeight` tinted by `specularColor` (or the base colour scaled by `specularWeight` for
metals), and lay the OpenPBR fuzz and coat of `common/openpbr.glsl` over it by albedo scaling,
for every light and for the image-based and ambient light; a material without coat or fuzz
takes exactly the base path. Anisotropy is averaged into the roughness, and transmission is
shaded by the ray-tracing packs only. The occlusion texture darkens the ambient and
image-based light. The deferred packs carry the occlusion in the alpha channel of `Specular`
and the rest in the `uvec4` target `Material` (`sapienPackMaterial` in the G-buffer pass,
`sapienUnpackMaterial` in the lighting pass, sampled as `usampler2D samplerMaterial`); a
custom deferred pack that wants the layers declares both. `textures[]` has `max_num_textures`
slots (`sapien.render.set_global_config`, default 512); slot 0 always holds the white
default texture, and a scene that needs more distinct textures raises `RuntimeError`.
`materials[]` grows with the scene. Line and point sets have no material.

Alpha modes: `materialCoverage(material, texelAlpha)` turns `base_color.a` (times the base
colour texture's alpha) into geometry coverage — `alpha_mode` `0` always 1, `1` (`"mask"`) 0 or
1 at `alphaCutoff`, `2` (`"blend"`) the alpha itself. A pass that can blend (the forward
G-buffer pass of `minimal` and `trivial`, the transparent pass of a deferred pack) writes that
coverage as alpha and lets the pipeline blend with `SrcAlpha`/`OneMinusSrcAlpha`. A pass that
cannot blend or vary depth — the opaque G-buffer pass of a deferred pack and any `shadow.frag`
— calls `materialCoversOpaquePass(material, texelAlpha)` instead, the alpha test at one half,
and discards the fragment otherwise; it must also write an alpha of 1, since the deferred
lighting pass reads only RGB. The renderer routes a shape by its base-colour factor alpha
(`SVMetallicMaterial::getOpacity`), so only `BLEND` factors at or above 1 with a partially
transparent texture reach an opaque pass, where the alpha test is the usual approximation.
Reuse both helpers rather than open-coding the threshold.

Per-object custom fields are declared with
`#define SAPIEN_CUSTOM_OBJECT_DATA struct CustomObjectData { ... };` before the include in
**every** pass and read as `customObjectData[instance.customDataIndex]`.
`render_body.set_property(name, value)` writes a field by name;
`render_body.set_texture(name, texture)` stores the texture's `textures[]` slot in an `int`
field and `render_body.set_texture_array(name, textures)` the slots in an `int` array field.
These textures must be 2D. An unset field is 0, so an unset texture field samples the
default texture:

```glsl
#define SAPIEN_CUSTOM_OBJECT_DATA struct CustomObjectData { int decal; vec3 tint; };
#define SET_NUM 1
#include "../common/scene.glsl"
#undef SET_NUM
...
CustomObjectData data = customObjectData[instance.customDataIndex];
outColor = vec4(data.tint, 1) * texture(textures[nonuniformEXT(data.decal)], uv);
```

Device requirement: `runtimeDescriptorArray`,
`shaderSampledImageArrayNonUniformIndexing` and
`shaderStorageBufferArrayNonUniformIndexing` are requested unconditionally; devices without
them are rejected with an explicit error. Custom packs therefore need the same
`GL_EXT_nonuniform_qualifier` extension as the built-in packs.
