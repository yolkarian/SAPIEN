# Render API (`sapien.render`)

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien.render`
- Source files: `python/py_package/pysapien/render.pyi`
- Notes: Only instantiate RenderSystem for viewer/sensors/offscreen rendering. For GPU PhysX dynamic bodies prefer RenderSystemGroup + CUDA poses. Multi-GPU: one RenderSystem/RenderSystemGroup per device, each driven from the thread (or process) that steps that device's PhysX system; materials, textures, meshes and models are shared across devices.

## Functions

| API | Signature | Use | Notes |
|---|---|---|---|
| `sapien.render.clear_cache` | `clear_cache(models: bool=True, images: bool=True, shaders: bool=False) -> None` | Call clear cache. |  |
| `sapien.render.get_live_resources` | `get_live_resources() -> dict[str, object]` | Diagnose render resources blocking job-scope shutdown. | Reports renderer systems and external RenderEngine owners. |
| `sapien.render.can_shutdown` | `can_shutdown() -> bool` | Side-effect-free render shutdown preflight. | False while viewers/groups/systems/materials/textures remain. |
| `sapien.render.shutdown` | `shutdown() -> None` | Wait for Vulkan work and destroy the weak RenderEngine/context. | Idempotent; raises without mutation while resources remain. |
| `sapien.render.enable_vr` | `enable_vr() -> None` | Enable VR via Steam. Must be called before creating RenderSystem or sapien Scene. |  |
| `sapien.render.get_device_summary` | `get_device_summary() -> str` | Get device summary. |  |
| `sapien.render.get_imgui_ini_filename` | `get_imgui_ini_filename() -> str` | Get imgui ini filename. |  |
| `sapien.render.get_vr_action_manifest_filename` | `get_vr_action_manifest_filename() -> str` | Get vr action manifest filename. |  |
| `sapien.render.get_vr_enabled` | `get_vr_enabled() -> bool` | Get vr enabled. |  |
| `sapien.render.load_scene` | `load_scene(filename: str, apply_scale: bool=True) -> RenderSceneLoaderNode` | Load a scene. |  |
| `sapien.render.set_default_render_config` | `set_default_render_config(target: str, render_config: RenderConfig) -> None` | Default config copied by new cameras (`"camera"`) or windows/VR (`"viewer"`). | Consumers created earlier keep their copy. |
| `sapien.render.get_default_render_config` | `get_default_render_config(target: str) -> RenderConfig` | Copy of the default config. | Editing the copy does not change the default. |
| `sapien.render.set_global_config` | `set_global_config(max_num_materials: int=128, max_num_textures: int=512, default_mipmap_levels: int=1, do_not_load_texture: bool=False) -> None` | Sets global properties for SAPIEN renderers. This function should only be called before creating any renderer-related objects. |  |
| `sapien.render.set_imgui_ini_filename` | `set_imgui_ini_filename(filename: str) -> None` | Set imgui ini filename. |  |
| `sapien.render.set_light_colors` | `set_light_colors(lights: list[RenderLightComponent], colors: np.ndarray[Any, np.dtype[Any]] \| list \| tuple) -> None` | Batch-set light colors `[N, 3]` finite non-negative. | Validate-then-apply, zero partial application; works in every pose mode. |
| `sapien.render.set_light_directions` | `set_light_directions(lights: list[RenderLightComponent], directions: np.ndarray[Any, np.dtype[Any]] \| list \| tuple) -> None` | Batch-set light directions `[N, 3]` (directional lights only; SAPIEN lights shine along +x; keeps local position). | Validate-then-apply, zero partial application. |
| `sapien.render.set_light_poses` | `set_light_poses(lights: list[RenderLightComponent], poses: np.ndarray[Any, np.dtype[Any]] \| list \| tuple) -> None` | Batch-set light local poses `[N, 7]` (xyz+wxyz; quaternions normalized). | Sealed lights need pose mode `'cpu'`. Validate-then-apply, zero partial application. |
| `sapien.render.set_log_level` | `set_log_level(level: str) -> None` | Set log level. |  |
| `sapien.render.set_vr_action_manifest_filename` | `set_vr_action_manifest_filename(filename: str) -> None` | Set vr action manifest filename. |  |

## Class index

| Class | Bases | Use | Notes |
|---|---|---|---|
| `sapien.render.RenderBodyComponent` | `sapien.Component` | Render body; holds RenderShape. |  |
| `sapien.render.RenderConfig` |  | Per-camera/window render configuration: shader pack, `pack.json` parameters/presets, denoiser, MSAA, picture formats. | `kind` is `"raster"`, `"ray_tracing"`, or `"batch_ray_tracing"`. Consumers copy it; `picture_formats` works on raster and `rt_batch` packs (standalone `ray_tracing` raises on non-empty maps). |
| `sapien.render.RenderCameraComponent` | `sapien.Component` | Camera component; read image/CUDA image after take_picture. |  |
| `sapien.render.RenderCameraGroup` |  | Batched camera group; take/read CUDA for multiple cameras at once. |  |
| `sapien.render.RenderCubemap` |  | Environment cubemap. |  |
| `sapien.render.RenderCudaMeshComponent` | `sapien.Component` | SAPIEN render API object. |  |
| `sapien.render.RenderDirectionalLightComponent` | `RenderLightComponent` | Concrete render light component. |  |
| `sapien.render.RenderLightComponent` | `sapien.Component` | Light component base class. |  |
| `sapien.render.RenderMaterial` |  | PBR render material. |  |
| `sapien.render.RenderParallelogramLightComponent` | `RenderLightComponent` | Concrete render light component. |  |
| `sapien.render.RenderPointCloudComponent` | `sapien.Component` | SAPIEN render API object. |  |
| `sapien.render.RenderPointLightComponent` | `RenderLightComponent` | Concrete render light component. |  |
| `sapien.render.RenderSceneLoaderNode` |  | SAPIEN render API object. |  |
| `sapien.render.RenderShape` |  | Render shape base class; supports GPU pose batch index. |  |
| `sapien.render.RenderShapeBox` | `RenderShapePrimitive` | Concrete render shape. |  |
| `sapien.render.RenderShapeCapsule` | `RenderShapePrimitive` | Concrete render shape. |  |
| `sapien.render.RenderShapeCylinder` | `RenderShapePrimitive` | Concrete render shape. |  |
| `sapien.render.RenderShapePlane` | `RenderShapePrimitive` | Concrete render shape. |  |
| `sapien.render.RenderShapePrimitive` | `RenderShape` | Concrete render shape. |  |
| `sapien.render.RenderShapeSphere` | `RenderShapePrimitive` | Concrete render shape. |  |
| `sapien.render.RenderShapeTriangleMesh` | `RenderShape` | Concrete render shape. |  |
| `sapien.render.RenderShapeTriangleMeshPart` |  | Concrete render shape. |  |
| `sapien.render.RenderSpotLightComponent` | `RenderLightComponent` | Concrete render light component. |  |
| `sapien.render.RenderSystem` | `sapien.System` | Render system; only needed for viewer/sensor/offscreen. | create only when rendering/viewer/sensors needed |
| `sapien.render.RenderSystemGroup` |  | Batched render group over multiple RenderSystems; can bind CUDA poses. |  |
| `sapien.render.RenderTexture` |  | SAPIEN render API object. |  |
| `sapien.render.RenderTexture2D` |  | 2D render texture. |  |
| `sapien.render.RenderTexturedLightComponent` | `RenderSpotLightComponent` | Concrete render light component. |  |
| `sapien.render.RenderVRDisplay` |  | SAPIEN render API object. |  |
| `sapien.render.RenderWindow` |  | SAPIEN render API object. |  |
| `sapien.render.SapienRenderer` |  | SAPIEN API object. |  |

## `sapien.render.RenderBodyComponent`

- Use: Render body; holds RenderShape.
- Bases: `sapien.Component`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `cast_shadow` | `bool` | Whether the body casts shadows in rasterization and ray tracing (`True` by default). | `False`: shadow rays and shadow maps ignore it; it stays visible (also in reflections and through glass) and path-traced bounces still hit it, so it still darkens ambient light. Setup-only for a sealed `RenderSystemGroup`: set it before `gpu_init()`, because the group records shadow draws and acceleration structures then. |
| `shading_mode` | `int` | Rasterization G-buffer shading mode (`0` by default). | Setup-only for a sealed `RenderSystemGroup`: set before `gpu_init()`, because the group bakes G-buffer draw calls then. |
| `visibility` | `float` | Per-body visibility multiplier in `[0, 1]` (`1.0` by default): part of the body's geometry coverage, in rasterization and in ray tracing. | Setup-only for a sealed `RenderSystemGroup`: set before `gpu_init()`, because the group bakes visibility into recorded draws and object tables then. A raster shadow map cannot vary depth, so it ignores a partial visibility and lets the body cast a full shadow until it reaches 0 (or `cast_shadow = False`). |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `attach` | method | `attach(self, shape: RenderShape) -> RenderBodyComponent` |  |  |
| `clone` | method | `clone(self) -> RenderBodyComponent` |  |  |
| `compute_global_aabb_tight` | method | `compute_global_aabb_tight(self) -> np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.float32]]` | Compute a tight global AABB. |  |
| `disable_render_id` | method | `disable_render_id(self) -> None` |  |  |
| `enable_render_id` | method | `enable_render_id(self) -> None` |  |  |
| `get_global_aabb_fast` | method | `get_global_aabb_fast(self) -> np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.float32]]` |  |  |
| `is_render_id_disabled` | property | `is_render_id_disabled(self) -> bool` |  |  |
| `render_shapes` | property | `render_shapes(self) -> list[RenderShape]` |  |  |
| `set_property` | method | `set_property(self, name: str, value: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None<br>set_property(self, name: str, value: float) -> None<br>set_property(self, name: str, value: int) -> None` |  |  |
| `set_texture` | method | `set_texture(self, name: str, texture: RenderTexture) -> None` |  |  |
| `set_texture_array` | method | `set_texture_array(self, name: str, textures: list[RenderTexture]) -> None` |  |  |
| `__init__` | method | `__init__(self) -> None` |  |  |
| `_internal_node` | property | `_internal_node(self) -> sapien.internal_renderer.Node` |  |  |

## `sapien.render.RenderConfig`

- Use: Per-consumer render configuration; consumers copy it at construction. Every pack directory needs `pack.json`; unknown keys, wrong types, and out-of-range values raise `RuntimeError` at assignment.
- Built-in packs: `default` / `vr_default` (`exposure=1`, `toneMapper=2` [`0..5`: gamma2.2/sRGB/ACES/PBR Neutral/AgX/Filmic], `ambientOcclusionStrength=0.65`, `ambientOcclusionRadius=0.3`, outputs incl. `AmbientOcclusion` (`r32f`, half resolution), `Material`), `point` (declares `exposure`, which its composite does not apply, and no `toneMapper`), `minimal` (fixed gamma 2.2, no parameters), `trivial`, `vertex_color` (unlit; no parameters), `rt` (presets `preview`/`production`; `spp=32`, `maxDepth=8`, `russianRoulette=True`, `lightSampling="mis"`, `clampIndirect=0`, `post=["bloom","color_grade","tonemap","lens"]`; AOVs `Depth`, `MotionVector`, `Emission`, `DiffuseDirect`, `SpecularDirect`, `DiffuseIndirect`, `SpecularIndirect`, `HdrColor`, `Color`), `shadow_catcher` (`spp=32`, `maxDepth=8`, `russianRoulette=True`, `post=["tonemap"]`), `rt_batch` (presets `visibility`/`lambert`/`pbr`; `shading`, `shadows`, `maxShadowLights`, `spp=1`, `exposure=1`, `toneMapper=0..5` (default `0`); renders only via `RenderCameraGroup`).

### Methods/properties

| Member | Kind | Signature | Notes |
|---|---|---|---|
| `__init__` | method | `__init__(self, shader_pack: str='default', preset: str \| None=None) -> None` | Resolves built-in pack name or directory; validates `pack.json` and `preset`. |
| `__getitem__` / `__setitem__` / `__contains__` / `__delitem__` | method | `cfg[name] -> bool \| int \| float \| str`; `cfg[name] = value`; `name in cfg`; `del cfg[name]` | Read returns effective value (assignment else default); `in` checks explicit assignments; `del` reverts to default. |
| `copy` | method | `copy(self) -> RenderConfig` | Deep copy of config. |
| `shader_pack` | property | `str` (r/w) | Canonical pack directory; setting re-validates explicit assignments. |
| `kind` / `is_ray_tracing` / `is_batch_ray_tracing` | property | `Literal['raster', 'ray_tracing', 'batch_ray_tracing']` / `bool` / `bool` | `is_ray_tracing` is `True` for both `ray_tracing` and `batch_ray_tracing`. |
| `parameters` / `presets` / `properties` | property | `dict[str, dict[str, Any]]` / `list[str]` / `dict[str, bool \| int \| float \| str]` | Manifest schema (file order), preset names, and explicit assignments. |
| `denoiser` | property | `Literal['none', 'oidn', 'optix']` (r/w) | Non-`'none'` rejected by raster and `rt_batch` packs. |
| `msaa` | property | `int` (r/w) | One of `1, 2, 4, 8`; assigning anything else raises. Only the forward raster packs (`minimal`, `trivial`, `vertex_color`) honour it: the deferred packs (`default`, `vr_default`, `point`) force it to 1, and the ray-tracing renderers ignore it, both silently. A raster pack's `"post"` chain raises with MSAA > 1. |
| `picture_formats` | property | `dict[str, str]` (r/w) | Supported by raster and `rt_batch` (e.g. `{"Color": "r32g32b32a32Sfloat"}`); standalone `ray_tracing` raises on non-empty maps. |

## `sapien.render.RenderCameraComponent`

The three-argument orthographic setter derives left/right from the floating-point
image width/height ratio, including portrait images.

- Use: Camera component; read image/CUDA image after take_picture.
- Bases: `sapien.Component`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `far` | `float` |  |  |
| `local_pose` | `sapien.Pose` |  |  |
| `near` | `float` |  |  |
| `skew` | `float` |  |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `camera_state_version` | property | `camera_state_version(self) -> int` | Read-only coarse dirty version: projection/intrinsics in every mode, plus the pose in `'cpu'` mode. | Unchanged version means zero per-frame camera uploads. |
| `cx` | property | `cx(self) -> float` |  |  |
| `cy` | property | `cy(self) -> float` |  |  |
| `fovx` | property | `fovx(self) -> float` |  |  |
| `fovy` | property | `fovy(self) -> float` |  |  |
| `fx` | property | `fx(self) -> float` |  |  |
| `fy` | property | `fy(self) -> float` |  |  |
| `get_extrinsic_matrix` | method | `get_extrinsic_matrix(self) -> np.ndarray[tuple[Literal[3], Literal[4]], np.dtype[np.float32]]` | Get 3x4 extrinsic camera matrix in OpenCV format. |  |
| `get_far` | method | `get_far(self) -> float` |  |  |
| `get_global_pose` | method | `get_global_pose(self) -> sapien.Pose` |  |  |
| `get_height` | method | `get_height(self) -> int` |  |  |
| `get_intrinsic_matrix` | method | `get_intrinsic_matrix(self) -> np.ndarray[tuple[Literal[3], Literal[3]], np.dtype[np.float32]]` | Get 3x3 intrinsic camera matrix in OpenCV format. |  |
| `get_local_pose` | method | `get_local_pose(self) -> sapien.Pose` |  |  |
| `get_mode` | method | `get_mode(self) -> Literal['perspective', 'orthographic']` |  |  |
| `get_model_matrix` | method | `get_model_matrix(self) -> np.ndarray[tuple[Literal[4], Literal[4]], np.dtype[np.float32]]` | Get model matrix (inverse of extrinsic matrix) used in rendering (Y up, Z back) |  |
| `get_near` | method | `get_near(self) -> float` |  |  |
| `get_picture` | method | `get_picture(self, name: str) -> np.ndarray[Any, np.dtype[Any]]` |  | GPU PhysX dynamic bodies read CPU poses; prefer the CUDA pose path for offscreen. |
| `get_picture_cuda` | method | `get_picture_cuda(self, name: str) -> sapien.CudaArray` | Transfer rendered image into a CUDA buffer (`torch.as_tensor(cam.get_picture_cuda("Color"), device="cuda")`). | Direct GPU render path; no `sync_poses_gpu_to_cpu` needed. |
| `get_picture_names` | method | `get_picture_names(self) -> list[str]` |  |  |
| `get_projection_matrix` | method | `get_projection_matrix(self) -> np.ndarray[tuple[Literal[4], Literal[4]], np.dtype[np.float32]]` | Get projection matrix in used in rendering (right-handed NDC with [-1,1] XY and [0,1] Z) |  |
| `get_skew` | method | `get_skew(self) -> float` |  |  |
| `get_width` | method | `get_width(self) -> int` |  |  |
| `global_pose` | property | `global_pose(self) -> sapien.Pose` |  |  |
| `height` | property | `height(self) -> int` |  |  |
| `mode` | property | `mode(self) -> Literal['perspective', 'orthographic']` |  |  |
| `ortho_bottom` | property | `ortho_bottom(self) -> float` |  |  |
| `ortho_left` | property | `ortho_left(self) -> float` |  |  |
| `ortho_right` | property | `ortho_right(self) -> float` |  |  |
| `ortho_top` | property | `ortho_top(self) -> float` |  |  |
| `pose_mode` | property | `pose_mode(self) -> Literal['static', 'cpu', 'cuda']` | Read-only configured pose mode. | `'static'`/`'cpu'`/`'cuda'`; configured via `RenderCameraGroup.set_pose_mode`. |
| `render_config` | property | `render_config(self) -> RenderConfig` | Copy of the render config the camera copied at construction. | Editing the copy does not change the camera. |
| `set_far` | method | `set_far(self, far: float) -> None` |  |  |
| `set_focal_lengths` | method | `set_focal_lengths(self, fx: float, fy: float) -> None` |  |  |
| `set_fovx` | method | `set_fovx(self, fov: float, compute_y: bool=True) -> None` |  |  |
| `set_fovy` | method | `set_fovy(self, fov: float, compute_x: bool=True) -> None` |  |  |
| `set_gpu_pose_batch_index` | method | `set_gpu_pose_batch_index(self, index: int) -> None` | Bind GPU pose index for batched/direct GPU rendering. | Direct GPU render path; no sync_poses_gpu_to_cpu needed. |
| `set_local_pose` | method | `set_local_pose(self, pose: sapien.Pose) -> None` |  |  |
| `set_scenes` | method | `set_scenes(self, scenes: list[sapien.Scene]) -> None` | Select base scenes; associated shared scenes are included once. | No render offsets are applied. |
| `set_near` | method | `set_near(self, near: float) -> None` |  |  |
| `set_orthographic_parameters` | method | `set_orthographic_parameters(self, near: float, far: float, top: float) -> None<br>set_orthographic_parameters(self, near: float, far: float, left: float, right: float, bottom: float, top: float) -> None` |  |  |
| `set_perspective_parameters` | method | `set_perspective_parameters(self, near: float, far: float, fx: float, fy: float, cx: float, cy: float, skew: float) -> None` |  |  |
| `set_principal_point` | method | `set_principal_point(self, cx: float, cy: float) -> None` |  |  |
| `set_property` | method | `set_property(self, name: str, value: bool \| int \| float) -> None` | Runtime override of one **uniform** parameter of the camera's pack, validated against its `pack.json` (unknown name, wrong type, out of range). A variant parameter raises (set it on the `RenderConfig` before creating the camera); a `batch_ray_tracing` camera raises for every property, since its properties come from the group's `RenderConfig`. |
| `set_skew` | method | `set_skew(self, skew: float) -> None` |  |  |
| `set_texture` | method | `set_texture(self, name: str, texture: RenderTexture) -> None` |  |  |
| `set_texture_array` | method | `set_texture_array(self, name: str, textures: list[RenderTexture]) -> None` |  |  |
| `take_picture` | method | `take_picture(self) -> None` | Trigger camera/camera-group rendering. |  |
| `get_property` | method | `get_property(self, name: str) -> int \| float` | Runtime override of a uniform parameter, else the config's effective value. | A bool parameter reads as 0 or 1; a variant parameter raises. |
| `width` | property | `width(self) -> int` |  |  |
| `__init__` | method | `__init__(self, width: int, height: int, render_config: RenderConfig | None = None) -> None` |  |  |
| `_cuda_buffer` | property | `_cuda_buffer(self) -> sapien.CudaArray` | Debug only. Get the CUDA buffer containing GPU data for this camera, including transformaion matrices, sizes, and user-defined shader fields. |  |
| `_internal_renderer` | property | `_internal_renderer(self) -> sapien.internal_renderer.Renderer` |  |  |

## `sapien.render.RenderCameraGroup`

- Use: Batched camera group; take/read CUDA for multiple cameras at once.
- Bases: `-`
- Ownership: each camera may belong to only one camera group. `RenderSystemGroup.gpu_init()` validates referenced PhysX GPU systems, resolves final mounted-camera indices, and seals every member camera transform for GPU ownership. Cameras mounted on PhysX GPU bodies are automatically CUDA-attached (reuse the PhysX parent pose row, no group row) and cannot be configured `'static'`/`'cpu'`. Free cameras default to `'static'` pose mode (a one-time CPU snapshot at `gpu_init()`; CPU pose setters raise afterwards, no CUDA row). Configure pose mode with `set_pose_mode(camera, mode)` after `create_camera_group()` and before `gpu_init()`: `'static'` (default), `'cpu'` (CPU pose stays authoritative and uploads per `update_render()`, no CUDA row; use for host-driven follow/anchor cameras), or `'cuda'` (group-owned CUDA pose row seeded once from the CPU pose; move via GPU writes or `set_cuda_pose`; CPU pose setters raise). `cuda_poses` raises when no `'cuda'`-mode camera exists. Destroying a camera group releases its camera ownership, while scene transform buffers remain protected from CPU uploads until their last live camera group is released. Camera projection/intrinsics (fov, near/far, principal point, skew, perspective/ortho) stay CPU real-time in every mode; the CUDA kernel writes only view/inverse-view so a projection change never overrides a GPU pose.
- Lifecycle: supports a context manager; exit calls terminal, idempotent `close()`. `RenderSystemGroup` retains every camera group it creates and closes them when the group closes. Never recreate groups per frame to move a free camera; write its CUDA pose row (`cuda_poses`) for `'cuda'` mode or use `'cpu'` mode instead (see `../gpu-workflows.md`). Release owner-tracked image/pose `CudaArray` handles and all derived `.torch()` / `.jax()` / `.cupy()` / `.dlpack()` consumers before closing; raw `__cuda_array_interface__` export raises.

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `close` | method | `close(self) -> None` | Wait for render/CUDA work, release camera/scene ownership and external semaphores. | Idempotent; raises while exported CUDA image/pose views remain. |
| `is_closed` | property | `is_closed(self) -> bool` | Terminal lifecycle state. |  |
| `outstanding_cuda_view_count` | property | `outstanding_cuda_view_count(self) -> int` | Owner-backed exported image/pose views. | close() raises while non-zero. |
| `cuda_poses` | property | `cuda_poses(self) -> sapien.CudaArray` | World pose rows `[px, py, pz, qw, qx, qy, qz]` of the group's `'cuda'`-mode cameras. | Owner-tracked; raw CUDA-array-interface export raises. Use a tracked converter, and release the handle/consumer before close. Raises when no `'cuda'`-mode camera exists. |
| `get_cuda_pose_index` | method | `get_cuda_pose_index(self, camera: RenderCameraComponent) -> int` | Row index of a `'cuda'`-mode camera. | Raises for mounted cameras and for `'static'`/`'cpu'` cameras. |
| `get_picture_cuda` | method | `get_picture_cuda(self, name: str) -> sapien.CudaArray` | Read CUDA image buffer; avoids CPU copy. | Owner-tracked; use `torch.from_dlpack` / `jax.dlpack.from_dlpack` / `.torch()` / `.cupy()` / `.dlpack()` (consumers on other streams wait for the group's stream) and release before close. The next `take_picture()` overwrites the buffer: copy what must outlive it, fence other-stream consumers with `gpu_wait_for`. No `sync_poses_gpu_to_cpu()` needed. |
| `gpu_wait_for` | method | `gpu_wait_for(self, array: Any) -> None` | Make the group's CUDA stream wait for a JAX/Torch/CuPy array (or `sapien.CudaArray`) without blocking the host. | Pass the output of a consumer that read the pictures (or wrote `cuda_poses`) on another stream; the next `take_picture()` / `update_render()` then runs after it. |
| `set_cuda_pose` | method | `set_cuda_pose(self, camera: RenderCameraComponent, pose: sapien.Pose) -> None` | Synchronous host-to-device copy of one CPU-authored camera pose into its CUDA row, ordered on the group's configured CUDA stream. | Takes effect at the next `update_render()`. |
| `set_pose_mode` | method | `set_pose_mode(self, camera: RenderCameraComponent, mode: Literal['static', 'cpu', 'cuda']) -> None` | Configure a free camera's pose mode after `create_camera_group()` and before `gpu_init()`. | `'static'` default (one-time CPU snapshot); `'cpu'` host-driven uploads per `update_render()`; `'cuda'` group CUDA row moved via `cuda_poses`/`set_cuda_pose`. Mounted cameras cannot be configured. |
| `take_picture` | method | `take_picture(self) -> None` | Render the group's cameras and copy the pictures into its CUDA buffers. | Rasterization and `rt_batch` groups record every camera and copy into one command buffer submitted once; an `rt` group renders each camera in turn, because a standalone ray-tracing pack traces one camera per submission. Returns once submitted; blocks only for the group's previous capture. The copy waits for all work already on the group's CUDA stream. A member camera's own `take_picture()` makes the group re-record on its next frame (after waiting for that submission), so material, opacity/cull-mode and pipeline changes since the group's last frame show without another `update_render()`. Releases the GIL; calls into one group from several threads are serialized. |

## `sapien.render.RenderCubemap`

- Use: Environment cubemap.
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `export` | method | `export(self, filename: str) -> None` |  |  |
| `__init__` | method | `__init__(self, filename: str) -> None<br>__init__(self, px: str, nx: str, py: str, ny: str, pz: str, nz: str) -> None` |  |  |
| `_internal_cubemap` | property | `_internal_cubemap(self) -> sapien.internal_renderer.Cubemap` |  |  |

## `sapien.render.RenderCudaMeshComponent`

- Use: SAPIEN render API object.
- Bases: `sapien.Component`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `material` | `RenderMaterial` |  |  |
| `triangle_count` | `int` |  |  |
| `vertex_count` | `int` |  |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `cuda_triangles` | property | `cuda_triangles(self) -> sapien.CudaArray` | CUDA state/render buffer property. | Get view after gpu_init; reuse torch/cupy/jax view in loop. |
| `cuda_vertices` | property | `cuda_vertices(self) -> sapien.CudaArray` | CUDA state/render buffer property. | Get view after gpu_init; reuse torch/cupy/jax view in loop. |
| `get_cuda_triangles` | method | `get_cuda_triangles(self) -> sapien.CudaArray` |  | On the component's device. |
| `get_cuda_vertices` | method | `get_cuda_vertices(self) -> sapien.CudaArray` |  | On the component's device. |
| `get_material` | method | `get_material(self) -> RenderMaterial` |  |  |
| `get_triangle_count` | method | `get_triangle_count(self) -> int` |  |  |
| `get_vertex_count` | method | `get_vertex_count(self) -> int` |  |  |
| `notify_vertex_updated` | method | `notify_vertex_updated(self, cuda_stream: int=0) -> None` |  |  |
| `set_material` | method | `set_material(self, material: RenderMaterial) -> None` |  |  |
| `set_triangle_count` | method | `set_triangle_count(self, count: int) -> None` |  |  |
| `set_triangles` | method | `set_triangles(self, triangles: np.ndarray[np.uint32[M, 3]]) -> None` |  |  |
| `set_vertex_count` | method | `set_vertex_count(self, count: int) -> None` |  |  |
| `__init__` | method | `__init__(self, max_vertex_count: int, max_triangle_count: int, device: sapien.Device \| None=None) -> None` | CUDA-writable mesh whose buffers live on `device` (default render device when `None`). | Adding it to a scene whose render system uses another device raises `RuntimeError`. |

## `sapien.render.RenderDirectionalLightComponent`

- Use: Concrete render light component.
- Bases: `RenderLightComponent`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `shadow_cascades` | `int` | Number of raster shadow map cascades, `1` to `3` (default `3`). | Fewer cascades keep the outermost ones (`1` = one map over `shadow_half_size`): fewer shadow passes and `shadow_map_size² × 4` bytes per cascade per scene, coarser detail near the light origin. Setup-only (raises after `RenderSystemGroup.gpu_init()`); other values raise `RuntimeError`; ignored by RT packs. |
| `shadow_half_size` | `float` | Half-extent of directional shadow frustum (default `10.0`). | Cascades at `0.15x/0.40x/1.0x` (the last `shadow_cascades` of them); CPU real-time. |
| `softness` | `float` | Angular light softness for raster PCSS and RT shadow jitter (default `0.0`). | CPU real-time; must be finite and non-negative. |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_shadow_cascades` | method | `get_shadow_cascades(self) -> int` |  |  |
| `get_shadow_half_size` | method | `get_shadow_half_size(self) -> float` |  |  |
| `get_softness` | method | `get_softness(self) -> float` |  |  |
| `set_shadow_cascades` | method | `set_shadow_cascades(self, count: int) -> None` |  |  |
| `set_shadow_half_size` | method | `set_shadow_half_size(self, size: float) -> None` |  |  |
| `set_softness` | method | `set_softness(self, softness: float) -> None` |  |  |
| `__init__` | method | `__init__(self) -> None` |  |  |

## `sapien.render.RenderLightComponent`

Before group sealing, attached-light shadow enable/map-size/texture changes reach
the renderer and invalidate resources after waiting for prior GPU use. These
setup-only fields still raise after `RenderSystemGroup.gpu_init()`. An attached
textured light rejects `texture=None` without mutation; detached lights accept it.

- Use: Light component base class.
- Bases: `sapien.Component`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `color` | `np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `local_pose` | `sapien.Pose` |  |  |
| `shadow` | `bool` | Enable shadow map casting (a directly constructed component defaults to `True`; `Scene.add_point_light` / `add_directional_light` / `add_spot_light` default to `shadow=False`). | Setup-only after `RenderSystemGroup.gpu_init()`. |
| `shadow_far` | `float` | Shadow frustum far plane (default `10.0`). | CPU real-time. |
| `shadow_map_size` | `int` | Shadow map resolution in px (default `2048`). | Setup-only after `RenderSystemGroup.gpu_init()`. |
| `shadow_near` | `float` | Shadow frustum near plane (default `0.01`; `Scene.add_directional_light` sets `-10.0`, point/spot set `0.1`). | CPU real-time. |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `disable_shadow` | method | `disable_shadow(self) -> None` |  |  |
| `enable_shadow` | method | `enable_shadow(self) -> None` |  |  |
| `get_color` | method | `get_color(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `get_global_pose` | method | `get_global_pose(self) -> sapien.Pose` |  |  |
| `get_local_pose` | method | `get_local_pose(self) -> sapien.Pose` |  |  |
| `get_pose_mode` | method | `get_pose_mode(self) -> Literal['static', 'cpu']` | Read the configured light pose mode. | Same value as the `pose_mode` property; configured by `set_pose_mode()`. |
| `get_shadow_far` | method | `get_shadow_far(self) -> float` |  |  |
| `get_shadow_map_size` | method | `get_shadow_map_size(self) -> int` |  |  |
| `get_shadow_near` | method | `get_shadow_near(self) -> float` |  |  |
| `global_pose` | property | `global_pose(self) -> sapien.Pose` |  |  |
| `pose_mode` | property | `pose_mode(self) -> Literal['static', 'cpu']` | Read-only configured pose mode. | `'static'` default (one-time snapshot; moving after `gpu_init()` raises); `'cpu'` uploads pose per `update_render()`. `gpu_init()` rejects a `'cpu'` light sharing its entity with a PhysX GPU body. |
| `set_color` | method | `set_color(self, color: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None` |  |  |
| `set_local_pose` | method | `set_local_pose(self, pose: sapien.Pose) -> None` |  |  |
| `set_pose_mode` | method | `set_pose_mode(self, mode: Literal['static', 'cpu']) -> None` | Configure light pose mode before `gpu_init()`. |  |
| `set_shadow_far` | method | `set_shadow_far(self, far: float) -> None` |  |  |
| `set_shadow_map_size` | method | `set_shadow_map_size(self, size: int) -> None` |  |  |
| `set_shadow_near` | method | `set_shadow_near(self, near: float) -> None` |  |  |

## `sapien.render.RenderMaterial`

- Use: PBR render material.
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `alpha_cutoff` | `float` |  | The alpha threshold of "mask" (glTF alphaCutoff, 0.5 by default). |
| `alpha_mode` | `str` |  | glTF alphaMode of base_color.a and of the base colour texture's alpha: "blend" (the default for a new RenderMaterial) keeps it as geometry coverage, "opaque" ignores the alpha (including imported glTF OPAQUE materials), "mask" cuts out below alpha_cutoff. Ray tracers draw the coverage per ray (deterministic per pixel, sample and triangle). In rasterization the opaque G-buffer pass and every shadow map alpha-test it at 0.5 (`materialCoversOpaquePass`); in a pack with a forward transparent pass (`default`, `vr_default`, `point`) a shape whose base-colour factor alpha is below 1 is routed there and blends. `minimal`'s single pass blends the coverage. `trivial` honours the mode as well: it writes the coverage as its alpha (OPAQUE 1, MASK 0 or 1, BLEND the alpha) and discards a fragment that covers nothing, so a `MASK` hole leaves no depth although the pack has no transparent pass. `vertex_color` ignores materials and draws vertex colours. Raster shadow maps ignore a partial object `visibility`: a body casts a full shadow until it is fully invisible or `cast_shadow=False`. Nothing in rasterization is stochastic. |
| `base_color` | `Annotated[list[float], FixedSize(4)]` |  | RGBA base colour; the alpha channel is the geometry coverage (cut-out) in "mask"/"blend" alpha modes, not transparency. |
| `base_color_texture` | `RenderTexture2D \| None` |  |  |
| `base_weight` | `float` |  | OpenPBR `base_weight` (default `1.0`). |
| `coat_color` | `Annotated[list[float], FixedSize(3)]` |  | OpenPBR `coat_color` RGB tint (default `[1, 1, 1]`). |
| `coat_ior` | `float` |  | OpenPBR `coat_ior` (default `1.6`). |
| `coat_roughness` | `float` |  | OpenPBR `coat_roughness` (default `0.0`). |
| `coat_weight` | `float` |  | OpenPBR `coat_weight` (default `0.0`). |
| `emission` | `Annotated[list[float], FixedSize(4)]` |  | RGB emitted colour and alpha emission strength (default `[0, 0, 0, 0]`). |
| `emission_texture` | `RenderTexture2D \| None` |  |  |
| `fuzz_color` | `Annotated[list[float], FixedSize(3)]` |  | OpenPBR `fuzz_color` RGB tint (default `[1, 1, 1]`). |
| `fuzz_roughness` | `float` |  | OpenPBR `fuzz_roughness` (default `0.5`). |
| `fuzz_weight` | `float` |  | OpenPBR `fuzz_weight` (default `0.0`). |
| `ior` | `float` |  | OpenPBR `specular_ior` (default `1.5`). |
| `metallic` | `float` |  | OpenPBR `base_metalness` (default `0.0`). |
| `metallic_texture` | `RenderTexture2D \| None` |  |  |
| `normal_texture` | `RenderTexture2D \| None` |  |  |
| `occlusion_strength` | `float` |  | Scales ambient/IBL occlusion `mix(1, texel, strength)` (default `1.0`). |
| `occlusion_texture` | `RenderTexture2D \| None` |  |  |
| `roughness` | `float` |  | OpenPBR `specular_roughness` (default `0.45`). |
| `roughness_texture` | `RenderTexture2D \| None` |  |  |
| `specular_color` | `Annotated[list[float], FixedSize(3)]` |  | OpenPBR `specular_color` RGB tint (default `[1, 1, 1]`). |
| `specular_roughness_anisotropy` | `float` |  | OpenPBR `specular_roughness_anisotropy` (default `0.0`). |
| `specular_weight` | `float` |  | OpenPBR `specular_weight` (default `1.0`): scales dielectric reflectance of `ior` (old `specular=s` -> `2*s` at `ior=1.5`); metals clamp to `<= 1`. |
| `thin_walled` | `bool` |  | OpenPBR `geometry_thin_walled` (default `False`). |
| `two_sided` | `bool` |  | glTF `doubleSided` (default `False`): shows back faces and casts two-sided shadows in ray tracers; disables backface culling in raster G-buffer draws (raster shadow maps keep fixed front-face culling). |
| `transmission` | `float` |  | OpenPBR `transmission_weight` (default `0.0`). |
| `transmission_color` | `Annotated[list[float], FixedSize(3)]` |  | OpenPBR `transmission_color` RGB tint (default `[1, 1, 1]`). |
| `transmission_depth` | `float` |  | OpenPBR `transmission_depth` in metres (default `0.0`). |
| `transmission_texture` | `RenderTexture2D \| None` |  |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_base_color` | method | `get_base_color(self) -> Annotated[list[float], FixedSize(4)]` |  |  |
| `get_base_color_texture` | method | `get_base_color_texture(self) -> RenderTexture2D \| None` |  |  |
| `get_base_weight` | method | `get_base_weight(self) -> float` |  |  |
| `get_coat_color` | method | `get_coat_color(self) -> Annotated[list[float], FixedSize(3)]` |  |  |
| `get_coat_ior` | method | `get_coat_ior(self) -> float` |  |  |
| `get_coat_roughness` | method | `get_coat_roughness(self) -> float` |  |  |
| `get_coat_weight` | method | `get_coat_weight(self) -> float` |  |  |
| `get_emission` | method | `get_emission(self) -> Annotated[list[float], FixedSize(4)]` |  |  |
| `get_emission_texture` | method | `get_emission_texture(self) -> RenderTexture2D \| None` |  |  |
| `get_fuzz_color` | method | `get_fuzz_color(self) -> Annotated[list[float], FixedSize(3)]` |  |  |
| `get_fuzz_roughness` | method | `get_fuzz_roughness(self) -> float` |  |  |
| `get_fuzz_weight` | method | `get_fuzz_weight(self) -> float` |  |  |
| `get_ior` | method | `get_ior(self) -> float` |  |  |
| `get_metallic` | method | `get_metallic(self) -> float` |  |  |
| `get_metallic_texture` | method | `get_metallic_texture(self) -> RenderTexture2D \| None` |  |  |
| `get_normal_texture` | method | `get_normal_texture(self) -> RenderTexture2D \| None` |  |  |
| `get_occlusion_strength` | method | `get_occlusion_strength(self) -> float` |  |  |
| `get_occlusion_texture` | method | `get_occlusion_texture(self) -> RenderTexture2D \| None` |  |  |
| `get_roughness` | method | `get_roughness(self) -> float` |  |  |
| `get_roughness_texture` | method | `get_roughness_texture(self) -> RenderTexture2D \| None` |  |  |
| `get_specular_color` | method | `get_specular_color(self) -> Annotated[list[float], FixedSize(3)]` |  |  |
| `get_specular_roughness_anisotropy` | method | `get_specular_roughness_anisotropy(self) -> float` |  |  |
| `get_specular_weight` | method | `get_specular_weight(self) -> float` |  |  |
| `get_alpha_cutoff` | method | `get_alpha_cutoff(self) -> float` |  |  |
| `get_alpha_mode` | method | `get_alpha_mode(self) -> str` |  |  |
| `get_thin_walled` | method | `get_thin_walled(self) -> bool` |  |  |
| `get_two_sided` | method | `get_two_sided(self) -> bool` |  |  |
| `get_transmission` | method | `get_transmission(self) -> float` |  |  |
| `get_transmission_color` | method | `get_transmission_color(self) -> Annotated[list[float], FixedSize(3)]` |  |  |
| `get_transmission_depth` | method | `get_transmission_depth(self) -> float` |  |  |
| `get_transmission_texture` | method | `get_transmission_texture(self) -> RenderTexture2D \| None` |  |  |
| `set_base_color` | method | `set_base_color(self, color: Annotated[list[float], FixedSize(4)]) -> None` |  |  |
| `set_base_color_texture` | method | `set_base_color_texture(self, texture: RenderTexture2D \| None) -> None` |  |  |
| `set_base_weight` | method | `set_base_weight(self, weight: float) -> None` |  |  |
| `set_coat_color` | method | `set_coat_color(self, color: Annotated[list[float], FixedSize(3)]) -> None` |  |  |
| `set_coat_ior` | method | `set_coat_ior(self, ior: float) -> None` |  |  |
| `set_coat_roughness` | method | `set_coat_roughness(self, roughness: float) -> None` |  |  |
| `set_coat_weight` | method | `set_coat_weight(self, weight: float) -> None` |  |  |
| `set_emission` | method | `set_emission(self, emission: Annotated[list[float], FixedSize(4)]) -> None` |  |  |
| `set_emission_texture` | method | `set_emission_texture(self, texture: RenderTexture2D \| None) -> None` |  |  |
| `set_fuzz_color` | method | `set_fuzz_color(self, color: Annotated[list[float], FixedSize(3)]) -> None` |  |  |
| `set_fuzz_roughness` | method | `set_fuzz_roughness(self, roughness: float) -> None` |  |  |
| `set_fuzz_weight` | method | `set_fuzz_weight(self, weight: float) -> None` |  |  |
| `set_ior` | method | `set_ior(self, ior: float) -> None` |  |  |
| `set_metallic` | method | `set_metallic(self, metallic: float) -> None` |  |  |
| `set_metallic_texture` | method | `set_metallic_texture(self, texture: RenderTexture2D \| None) -> None` |  |  |
| `set_normal_texture` | method | `set_normal_texture(self, texture: RenderTexture2D \| None) -> None` |  |  |
| `set_occlusion_strength` | method | `set_occlusion_strength(self, strength: float) -> None` |  |  |
| `set_occlusion_texture` | method | `set_occlusion_texture(self, texture: RenderTexture2D \| None) -> None` |  |  |
| `set_roughness` | method | `set_roughness(self, roughness: float) -> None` |  |  |
| `set_roughness_texture` | method | `set_roughness_texture(self, texture: RenderTexture2D \| None) -> None` |  |  |
| `set_specular_color` | method | `set_specular_color(self, color: Annotated[list[float], FixedSize(3)]) -> None` |  |  |
| `set_specular_roughness_anisotropy` | method | `set_specular_roughness_anisotropy(self, anisotropy: float) -> None` |  |  |
| `set_specular_weight` | method | `set_specular_weight(self, weight: float) -> None` |  |  |
| `set_alpha_cutoff` | method | `set_alpha_cutoff(self, cutoff: float) -> None` |  |  |
| `set_alpha_mode` | method | `set_alpha_mode(self, mode: str) -> None` |  |  |
| `set_thin_walled` | method | `set_thin_walled(self, thin_walled: bool) -> None` |  |  |
| `set_two_sided` | method | `set_two_sided(self, two_sided: bool) -> None` |  |  |
| `set_transmission` | method | `set_transmission(self, transmission: float) -> None` |  |  |
| `set_transmission_color` | method | `set_transmission_color(self, color: Annotated[list[float], FixedSize(3)]) -> None` |  |  |
| `set_transmission_depth` | method | `set_transmission_depth(self, depth: float) -> None` |  |  |
| `set_transmission_texture` | method | `set_transmission_texture(self, texture: RenderTexture2D \| None) -> None` |  |  |
| `__eq__` | method | `__eq__(self, arg0: RenderMaterial) -> bool` |  |  |
| `__init__` | method | `__init__(self, emission: Annotated[list[float], FixedSize(4)]=[0.0, 0.0, 0.0, 0.0], base_color: Annotated[list[float], FixedSize(4)]=[1.0, 1.0, 1.0, 1.0], specular_weight: float=1.0, roughness: float=0.44999998807907104, metallic: float=0.0, transmission: float=0.0, ior: float=1.5) -> None` |  |  |

## `sapien.render.RenderParallelogramLightComponent`

- Use: Concrete render light component.
- Bases: `RenderLightComponent`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `angle` | property | `angle(self) -> float` |  |  |
| `get_angle` | method | `get_angle(self) -> float` |  |  |
| `get_half_height` | method | `get_half_height(self) -> float` |  |  |
| `get_half_width` | method | `get_half_width(self) -> float` |  |  |
| `half_height` | property | `half_height(self) -> float` |  |  |
| `half_width` | property | `half_width(self) -> float` |  |  |
| `set_shape` | method | `set_shape(self, half_width: float, half_height: float, angle: float=1.5707963705062866) -> None` |  |  |
| `__init__` | method | `__init__(self) -> None` |  |  |

## `sapien.render.RenderPointCloudComponent`

- Use: SAPIEN render API object.
- Bases: `sapien.Component`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_cuda_aabb` | method | `get_cuda_aabb(self) -> sapien.CudaArray \| None` | this function is a temporary hack to help update the AABBs used for ray tracing BLAS. returns None if ray tracing has not been initialized |  |
| `get_cuda_vertices` | method | `get_cuda_vertices(self) -> sapien.CudaArray` |  | On the device of the scene the point cloud belongs to; raises before it is added to a scene. |
| `get_vertices` | method | `get_vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` | Get previously set vertices. This function does not reflect any changes directly made to the GPU. |  |
| `set_attribute` | method | `set_attribute(self, name: str, attribute: np.ndarray[tuple[M, N], np.dtype[np.float32]] \| list \| tuple) -> RenderPointCloudComponent` |  |  |
| `set_vertices` | method | `set_vertices(self, vertices: np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]] \| list \| tuple) -> RenderPointCloudComponent` |  |  |
| `__init__` | method | `__init__(self, capacity: int=0) -> None` |  |  |

## `sapien.render.RenderPointLightComponent`

- Use: Concrete render light component.
- Bases: `RenderLightComponent`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `radius` | `float` | Emitter radius in metres for raster PCSS and RT shadow jitter (default `0.0`). | CPU real-time; must be finite and non-negative. |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_radius` | method | `get_radius(self) -> float` |  |  |
| `set_radius` | method | `set_radius(self, radius: float) -> None` |  |  |
| `__init__` | method | `__init__(self) -> None` |  |  |

## `sapien.render.RenderSceneLoaderNode`

- Use: SAPIEN render API object.
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `children` | property | `children(self) -> list[RenderSceneLoaderNode]` |  |  |
| `flatten` | method | `flatten(self) -> tuple[list[RenderShapeTriangleMesh], list[RenderLightComponent]]` |  |  |
| `light` | property | `light(self) -> RenderLightComponent` |  |  |
| `mesh` | property | `mesh(self) -> RenderShapeTriangleMesh` |  |  |
| `name` | property | `name(self) -> str` |  |  |
| `pose` | property | `pose(self) -> sapien.Pose` |  |  |
| `scale` | property | `scale(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |

## `sapien.render.RenderShape`

- Use: Render shape base class; supports GPU pose batch index.
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `front_face` | `Literal['counterclockwise', 'clockwise']` |  |  |
| `local_pose` | `sapien.Pose` |  |  |
| `name` | `str` |  |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `clone` | method | `clone(self) -> RenderShape` |  |  |
| `get_front_face` | method | `get_front_face(self) -> Literal['counterclockwise', 'clockwise']` |  |  |
| `get_local_pose` | method | `get_local_pose(self) -> sapien.Pose` |  |  |
| `get_material` | method | `get_material(self) -> RenderMaterial` |  |  |
| `get_name` | method | `get_name(self) -> str` |  |  |
| `get_parts` | method | `get_parts(self) -> list[RenderShapeTriangleMeshPart]` |  |  |
| `get_per_scene_id` | method | `get_per_scene_id(self) -> int` |  |  |
| `material` | property | `material(self) -> RenderMaterial` |  |  |
| `parts` | property | `parts(self) -> list[RenderShapeTriangleMeshPart]` |  |  |
| `per_scene_id` | property | `per_scene_id(self) -> int` |  |  |
| `set_front_face` | method | `set_front_face(self, front_face: Literal['counterclockwise', 'clockwise']) -> None` |  |  |
| `set_gpu_pose_batch_index` | method | `set_gpu_pose_batch_index(self, index: int) -> None` | Bind GPU pose index for batched/direct GPU rendering. | Direct GPU render path; no sync_poses_gpu_to_cpu needed. |
| `set_local_pose` | method | `set_local_pose(self, pose: sapien.Pose) -> None` |  |  |
| `set_name` | method | `set_name(self, name: str) -> None` |  |  |

## `sapien.render.RenderShapeBox`

- Use: Concrete render shape.
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_half_size` | method | `get_half_size(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `half_size` | property | `half_size(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `__init__` | method | `__init__(self, half_size: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple, material: RenderMaterial) -> None` |  |  |

## `sapien.render.RenderShapeCapsule`

- Use: Concrete render shape.
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_half_length` | method | `get_half_length(self) -> float` |  |  |
| `get_radius` | method | `get_radius(self) -> float` |  |  |
| `half_length` | property | `half_length(self) -> float` |  |  |
| `radius` | property | `radius(self) -> float` |  |  |
| `__init__` | method | `__init__(self, radius: float, half_length: float, material: RenderMaterial) -> None` |  |  |

## `sapien.render.RenderShapeCylinder`

- Use: Concrete render shape.
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_half_length` | method | `get_half_length(self) -> float` |  |  |
| `get_radius` | method | `get_radius(self) -> float` |  |  |
| `half_length` | property | `half_length(self) -> float` |  |  |
| `radius` | property | `radius(self) -> float` |  |  |
| `__init__` | method | `__init__(self, radius: float, half_length: float, material: RenderMaterial) -> None` |  |  |

## `sapien.render.RenderShapePlane`

- Use: Concrete render shape.
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_scale` | method | `get_scale(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `scale` | property | `scale(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `__init__` | method | `__init__(self, scale: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple, material: RenderMaterial) -> None` |  |  |

## `sapien.render.RenderShapePrimitive`

- Use: Concrete render shape.
- Bases: `RenderShape`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_triangles` | method | `get_triangles(self) -> np.ndarray[np.uint32[M, 3]]` |  |  |
| `get_vertex_normal` | method | `get_vertex_normal(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  |  |
| `get_vertex_uv` | method | `get_vertex_uv(self) -> np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]]` |  |  |
| `get_vertices` | method | `get_vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  |  |
| `triangles` | property | `triangles(self) -> np.ndarray[np.uint32[M, 3]]` |  |  |
| `vertex_normal` | property | `vertex_normal(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  |  |
| `vertex_uv` | property | `vertex_uv(self) -> np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]]` |  |  |
| `vertices` | property | `vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  |  |

## `sapien.render.RenderShapeSphere`

- Use: Concrete render shape.
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_radius` | method | `get_radius(self) -> float` |  |  |
| `radius` | property | `radius(self) -> float` |  |  |
| `__init__` | method | `__init__(self, radius: float, material: RenderMaterial) -> None` |  |  |

## `sapien.render.RenderShapeTriangleMesh`

- Use: Concrete render shape.
- Bases: `RenderShape`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `scale` | `np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `filename` | property | `filename(self) -> str` |  |  |
| `get_filename` | method | `get_filename(self) -> str` |  |  |
| `get_scale` | method | `get_scale(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `set_scale` | method | `set_scale(self, scale: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None` | Note: this function only works when the shape is not added to scene |  |
| `__init__` | method | `__init__(self, vertices: np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]] \| list \| tuple, triangles: np.ndarray[np.uint32[M, 3]], normals: np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]] \| list \| tuple, uvs: np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]] \| list \| tuple, material: RenderMaterial) -> None<br>__init__(self, filename: str, scale: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple=..., material: RenderMaterial \| None=None) -> None` |  |  |

## `sapien.render.RenderShapeTriangleMeshPart`

- Use: Concrete render shape.
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `cuda_triangles` | property | `cuda_triangles(self) -> sapien.CudaArray` | CUDA state/render buffer property. | Get view after gpu_init; reuse torch/cupy/jax view in loop. |
| `cuda_vertices` | property | `cuda_vertices(self) -> sapien.CudaArray` | CUDA state/render buffer property. | Get view after gpu_init; reuse torch/cupy/jax view in loop. |
| `get_cuda_triangles` | method | `get_cuda_triangles(self, device: sapien.Device \| None=None) -> sapien.CudaArray` | CUDA view of this part's index buffer on `device`. | The mesh is shared across devices; `None` selects the default render device, like the `cuda_triangles` property. |
| `get_cuda_vertices` | method | `get_cuda_vertices(self, device: sapien.Device \| None=None) -> sapien.CudaArray` | CUDA view of this part's vertex buffer on `device`. | The mesh is shared across devices; `None` selects the default render device, like the `cuda_vertices` property. |
| `get_material` | method | `get_material(self) -> RenderMaterial` |  |  |
| `get_triangles` | method | `get_triangles(self) -> np.ndarray[np.uint32[M, 3]]` |  |  |
| `get_vertex_normal` | method | `get_vertex_normal(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  |  |
| `get_vertex_uv` | method | `get_vertex_uv(self) -> np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]]` |  |  |
| `get_vertices` | method | `get_vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  |  |
| `material` | property | `material(self) -> RenderMaterial` |  |  |
| `set_vertex_normal` | method | `set_vertex_normal(self, normal: np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]] \| list \| tuple) -> None` |  |  |
| `set_vertex_uv` | method | `set_vertex_uv(self, uv: np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]] \| list \| tuple) -> None` |  |  |
| `triangles` | property | `triangles(self) -> np.ndarray[np.uint32[M, 3]]` |  |  |
| `vertices` | property | `vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  |  |
| `__eq__` | method | `__eq__(self, arg0: RenderShapeTriangleMeshPart) -> bool` |  |  |

## `sapien.render.RenderSpotLightComponent`

- Use: Concrete render light component.
- Bases: `RenderLightComponent`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `inner_fov` | `float` |  |  |
| `outer_fov` | `float` |  |  |
| `radius` | `float` | Emitter radius in metres for raster PCSS and RT shadow jitter (default `0.0`). | CPU real-time; must be finite and non-negative. |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_inner_fov` | method | `get_inner_fov(self) -> float` |  |  |
| `get_outer_fov` | method | `get_outer_fov(self) -> float` |  |  |
| `get_radius` | method | `get_radius(self) -> float` |  |  |
| `set_inner_fov` | method | `set_inner_fov(self, fov: float) -> None` |  |  |
| `set_outer_fov` | method | `set_outer_fov(self, fov: float) -> None` |  |  |
| `set_radius` | method | `set_radius(self, radius: float) -> None` |  |  |
| `__init__` | method | `__init__(self) -> None` |  |  |

## `sapien.render.RenderSystem`

- Use: Render system; only needed for viewer/sensor/offscreen.
- Bases: `sapien.System`
- Lifecycle: supports a context manager. Close owning Scenes first, then call terminal, idempotent `close()`; release `cuda_object_transforms` handles/consumers before closing.

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `ambient_light` | `np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `batched_render_shared` | `bool` | Whether this render system's objects and lights are shared by every environment in a `RenderSystemGroup`. | Writable. A scene whose PhysX environment ID is shared (`-1`/`0xFFFFFFFF`) starts out marked shared; shared content is included once in each resolved camera/Viewer output without a scene transform. |
| `cubemap` | `RenderCubemap` |  |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `close` | method | `close(self) -> None` | Terminally release the render scene/component registry after owning Scenes close. | Idempotent. |
| `is_closed` | property | `is_closed(self) -> bool` | Terminal lifecycle state. |  |
| `cameras` | property | `cameras(self) -> list[RenderCameraComponent]` |  |  |
| `cuda_object_transforms` | property | `cuda_object_transforms(self) -> sapien.CudaArray` | Owner-tracked CUDA transform buffer. | Raw CUDA-array-interface export raises; use a tracked converter and release the handle/consumer before close. |
| `device` | property | `device(self) -> sapien.Device` | Render device of this system (the default render device when created without one). | Systems on different devices coexist in one process. |
| `get_ambient_light` | method | `get_ambient_light(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `get_batched_render_shared` | method | `get_batched_render_shared(self) -> bool` | Read the shared-render-scene flag. |  |
| `get_cameras` | method | `get_cameras(self) -> list[RenderCameraComponent]` |  |  |
| `get_cubemap` | method | `get_cubemap(self) -> RenderCubemap` |  |  |
| `get_lights` | method | `get_lights(self) -> list[RenderLightComponent]` |  |  |
| `get_point_clouds` | method | `get_point_clouds(self) -> list[RenderPointCloudComponent]` |  |  |
| `get_render_bodies` | method | `get_render_bodies(self) -> list[RenderBodyComponent]` |  |  |
| `lights` | property | `lights(self) -> list[RenderLightComponent]` |  |  |
| `outstanding_cuda_view_count` | property | `outstanding_cuda_view_count(self) -> int` | Number of owner-backed transform view chains. | `close()` raises while non-zero. |
| `point_clouds` | property | `point_clouds(self) -> list[RenderPointCloudComponent]` |  |  |
| `render_bodies` | property | `render_bodies(self) -> list[RenderBodyComponent]` |  |  |
| `scene_light_state_version` | property | `scene_light_state_version(self) -> int` | Read-only scene-level light dirty version. |  |
| `set_ambient_light` | method | `set_ambient_light(self, color: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None` |  |  |
| `set_batched_render_shared` | method | `set_batched_render_shared(self, shared: bool) -> None` | Mark this render system's objects and lights as shared across a `RenderSystemGroup`. |  |
| `set_cubemap` | method | `set_cubemap(self, cubemap: RenderCubemap) -> None` |  |  |
| `__init__` | method | `__init__(self, device: sapien.Device \| None=None) -> None<br>__init__(self, device: str) -> None` |  |  |
| `_internal_scene` | property | `_internal_scene(self) -> sapien.internal_renderer.Scene` |  |  |

## `sapien.render.RenderSystemGroup`

- Use: Batched render group over multiple RenderSystems; can bind CUDA poses.
- Bases: `-`
- Lifecycle note: supports a context manager. Construct, optionally `set_cuda_poses()` when GPU objects or mounted cameras exist, create every camera group, configure each free camera's pose mode via `RenderCameraGroup.set_pose_mode()` and each light's via `RenderLightComponent.set_pose_mode()`, then call `gpu_init()` once. Initialization resolves final output selections (including implicit shared scenes), validates their PhysX GPU systems, binds dynamic bodies and mounted cameras, prepares resources, snapshots static/cuda/cpu-mode state, seeds `'cuda'`-mode camera pose rows, and seals ownership and per-body draw state (`visibility`, `shading_mode`, `cast_shadow`). Afterwards `update_render()` owns every grouped transform: CPU component refresh (raises on static-pose tampering) → dirty CPU camera/scene-light uploads (zero when nothing changed) → Vulkan→CUDA handoff → CUDA transform patch (object transforms + mounted/cuda camera view matrices) → CUDA→Vulkan handoff; `take_picture()` only draws and copies. Camera/light/point-cloud CPU setters that affect sealed snapshots raise, as do later entity-pose changes on the next `scene.update_render()`. Camera projection/intrinsics and light color/FOV/shape/shadow-parameter/ambient stay CPU real-time; setup-only fields (body `visibility`, `shading_mode`, `cast_shadow`, light shadow enable, light shadow map size, light texture, `set_gpu_pose_batch_index`, `set_scenes`) raise after `gpu_init()`. Steady-state calls before `gpu_init()` raise.

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `close` | method | `close(self) -> None` | Close camera groups, release sealed pose sources/objects and destroy Vulkan/CUDA synchronization resources. | Idempotent. |
| `is_closed` | property | `is_closed(self) -> bool` | Terminal lifecycle state. |  |
| `create_camera_group` | method | `create_camera_group(self, cameras: list[RenderCameraComponent], picture_names: list[str]) -> RenderCameraGroup` | Create a batched camera group. |  |
| `set_cuda_poses` | method | `set_cuda_poses(self, pose_buffer: sapien.CudaArray) -> None` | Bind a RenderSystemGroup to a PhysX CUDA pose buffer. | Direct GPU render path; no sync_poses_gpu_to_cpu needed. The buffer must live on the group's device; `gpu_init()`/`update_render()` raise `RuntimeError` otherwise. |
| `gpu_init` | method | `gpu_init(self) -> None` | One-time initialization and seal; call after `set_cuda_poses`, `create_camera_group`, `set_pose_mode`, and every body `visibility`/`shading_mode`/`cast_shadow` assignment. | Prepares resources, seeds CPU snapshots and `'cuda'`-mode camera rows, seals ownership and per-body draw state, freezes topology. |
| `set_cuda_stream` | method | `set_cuda_stream(self, stream: int) -> None` | CUDA stream for the group's and its camera groups' CUDA work. | Use the PhysX system's stream so `update_render()` reads poses its fetches wrote. Must belong to the group's device; another device's stream raises `RuntimeError`. Its camera groups switch with it, and the new stream then waits for work already queued on the previous one. |
| `update_render` | method | `update_render(self) -> None` | Transfer poses from the buffer given to `set_cuda_poses` into the render systems (object transforms, mounted and cuda-mode camera views, RT instances). | The CUDA transfer runs after work already on the group's stream without blocking the host. When CPU camera or light state changed since the previous call (`'cpu'`-mode camera moves, projection or light edits), it first waits on the host for the group's in-flight `take_picture()`. Releases the GIL. Reads `cuda_rigid_body_data` exactly; no implicit PhysX fetch. |
| `__init__` | method | `__init__(self, systems: list[RenderSystem]) -> None` |  | All systems must share one device; otherwise raises `RuntimeError`. Build one group per device. |

## `sapien.render.RenderTexture`

- Use: SAPIEN render API object.
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `address_mode` | property | `address_mode(self) -> Literal['repeat', 'border', 'edge', 'mirror']` |  |  |
| `channels` | property | `channels(self) -> int` |  |  |
| `depth` | property | `depth(self) -> int` |  |  |
| `download` | method | `download(self) -> np.ndarray[Any, np.dtype[Any]]` |  |  |
| `filter_mode` | property | `filter_mode(self) -> Literal['nearest', 'linear']` |  |  |
| `format` | property | `format(self) -> str` |  |  |
| `get_address_mode` | method | `get_address_mode(self) -> Literal['repeat', 'border', 'edge', 'mirror']` |  |  |
| `get_channels` | method | `get_channels(self) -> int` |  |  |
| `get_depth` | method | `get_depth(self) -> int` |  |  |
| `get_filter_mode` | method | `get_filter_mode(self) -> Literal['nearest', 'linear']` |  |  |
| `get_format` | method | `get_format(self) -> str` |  |  |
| `get_height` | method | `get_height(self) -> int` |  |  |
| `get_mipmap_levels` | method | `get_mipmap_levels(self) -> int` |  |  |
| `get_width` | method | `get_width(self) -> int` |  |  |
| `height` | property | `height(self) -> int` |  |  |
| `is_srgb` | property | `is_srgb(self) -> bool` |  |  |
| `mipmap_levels` | property | `mipmap_levels(self) -> int` |  |  |
| `upload` | method | `upload(self, data: np.ndarray[Any, np.dtype[Any]] \| list \| tuple) -> None` |  |  |
| `width` | property | `width(self) -> int` |  |  |
| `__eq__` | method | `__eq__(self, arg0: RenderTexture) -> bool` |  |  |
| `__init__` | method | `__init__(self, array: np.ndarray[Any, np.dtype[Any]] \| list \| tuple, dim: int, format: str, mipmap_levels: int=1, filter_mode: Literal['nearest', 'linear']='linear', address_mode: Literal['repeat', 'border', 'edge', 'mirror']='repeat', srgb: bool=False) -> None` |  |  |

## `sapien.render.RenderTexture2D`

- Use: 2D render texture.
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `address_mode` | property | `address_mode(self) -> Literal['repeat', 'border', 'edge', 'mirror']` |  |  |
| `channels` | property | `channels(self) -> int` |  |  |
| `download` | method | `download(self) -> np.ndarray[Any, np.dtype[Any]]` |  |  |
| `filename` | property | `filename(self) -> str` |  |  |
| `filter_mode` | property | `filter_mode(self) -> Literal['nearest', 'linear']` |  |  |
| `format` | property | `format(self) -> str` |  |  |
| `get_address_mode` | method | `get_address_mode(self) -> Literal['repeat', 'border', 'edge', 'mirror']` |  |  |
| `get_channels` | method | `get_channels(self) -> int` |  |  |
| `get_filename` | method | `get_filename(self) -> str` |  |  |
| `get_filter_mode` | method | `get_filter_mode(self) -> Literal['nearest', 'linear']` |  |  |
| `get_format` | method | `get_format(self) -> str` |  |  |
| `get_height` | method | `get_height(self) -> int` |  |  |
| `get_mipmap_levels` | method | `get_mipmap_levels(self) -> int` |  |  |
| `get_width` | method | `get_width(self) -> int` |  |  |
| `height` | property | `height(self) -> int` |  |  |
| `is_srgb` | property | `is_srgb(self) -> bool` |  |  |
| `mipmap_levels` | property | `mipmap_levels(self) -> int` |  |  |
| `upload` | method | `upload(self, data: np.ndarray[Any, np.dtype[Any]] \| list \| tuple) -> None` |  |  |
| `width` | property | `width(self) -> int` |  |  |
| `__eq__` | method | `__eq__(self, arg0: RenderTexture2D) -> bool` |  |  |
| `__init__` | method | `__init__(self, array: np.ndarray[Any, np.dtype[Any]] \| list \| tuple, format: str, mipmap_levels: int=1, filter_mode: Literal['nearest', 'linear']='linear', address_mode: Literal['repeat', 'border', 'edge', 'mirror']='repeat', srgb: bool=False) -> None<br>__init__(self, filename: str, mipmap_levels: int=1, filter_mode: Literal['nearest', 'linear']='linear', address_mode: Literal['repeat', 'border', 'edge', 'mirror']='repeat', srgb: bool=True) -> None` | Create texture from array or file. `srgb` affects uint8 files: `True` for colour textures (`base_color`, `emission`), `False` for data textures (`normal`, `roughness`, `metallic`, `occlusion`, `transmission`). |  |

## `sapien.render.RenderTexturedLightComponent`

- Use: Concrete render light component.
- Bases: `RenderSpotLightComponent`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `texture` | `RenderTexture2D \| None` | Light texture. | Required before scene insertion and while attached; None is accepted only while detached. Adding without a texture raises `RuntimeError` and leaves the entity unadded. |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_texture` | method | `get_texture(self) -> RenderTexture2D \| None` | Return the texture, or None on a detached untextured light. |  |
| `set_texture` | method | `set_texture(self, texture: RenderTexture2D \| None) -> None` | Update the texture before group sealing. | None requires a detached light; attached writes invalidate renderer resources. |
| `__init__` | method | `__init__(self) -> None` |  |  |

## `sapien.render.RenderVRDisplay`

- Use: SAPIEN render API object.
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `root_pose` | `sapien.Pose` |  |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `fetch_poses` | method | `fetch_poses(self) -> None` | fetches poses of HMD and controllers |  |
| `get_controller_axis_state` | method | `get_controller_axis_state(self, id: int, axis: int) -> Annotated[list[float], FixedSize(2)]` |  |  |
| `get_controller_button_pressed` | method | `get_controller_button_pressed(self, id: int) -> int` |  |  |
| `get_controller_button_touched` | method | `get_controller_button_touched(self, id: int) -> int` |  |  |
| `get_controller_ids` | method | `get_controller_ids(self) -> list[int]` |  |  |
| `get_controller_pose` | method | `get_controller_pose(self, id: int) -> sapien.Pose` | Gets the local pose of a controller. It should be called immediately after fetch_poses |  |
| `get_hmd_pose` | method | `get_hmd_pose(self) -> sapien.Pose` | Gets the local pose of the head set. It should be called immediately after fetch_poses |  |
| `get_left_hand_root_pose` | method | `get_left_hand_root_pose(self) -> sapien.Pose` |  |  |
| `get_left_hand_skeletal_poses` | method | `get_left_hand_skeletal_poses(self) -> list[sapien.Pose]` |  |  |
| `get_right_hand_root_pose` | method | `get_right_hand_root_pose(self) -> sapien.Pose` |  |  |
| `get_right_hand_skeletal_poses` | method | `get_right_hand_skeletal_poses(self) -> list[sapien.Pose]` |  |  |
| `get_root_pose` | method | `get_root_pose(self) -> sapien.Pose` |  |  |
| `render` | method | `render(self) -> None` |  |  |
| `set_camera_parameters` | method | `set_camera_parameters(self, near: float, far: float) -> None` |  |  |
| `set_root_pose` | method | `set_root_pose(self, pose: sapien.Pose) -> None` |  |  |
| `set_scene` | method | `set_scene(self, scene: sapien.Scene) -> None` |  | The scene must render on the VR display's device (the default render device); otherwise `RuntimeError`. |
| `update_render` | method | `update_render(self) -> None` | update_render implicitly calls fetch_poses to make sure the HMD pose is up-to-date | GPU PhysX dynamic bodies read CPU poses; prefer the CUDA pose path for offscreen. |
| `__init__` | method | `__init__(self) -> None` |  |  |
| `_internal_scene` | property | `_internal_scene(self) -> sapien.internal_renderer.Scene` |  |  |

## `sapien.render.RenderWindow`

- Use: SAPIEN render API object.
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `cursor` | `bool` |  |  |
| `denoiser` | `Literal['none', 'oidn', 'optix']` |  |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `alt` | property | `alt(self) -> bool` |  |  |
| `camera_mode` | property | `camera_mode(self) -> Literal['perspective', 'orthographic']` |  |  |
| `ctrl` | property | `ctrl(self) -> bool` |  |  |
| `display_picture_names` | property | `display_picture_names(self) -> list[str]` | Names for available display targets that can be displayed in the render function |  |
| `far` | property | `far(self) -> float` |  |  |
| `fovy` | property | `fovy(self) -> float` |  |  |
| `fps` | property | `fps(self) -> float` |  |  |
| `get_camera_model_matrix` | method | `get_camera_model_matrix(self) -> np.ndarray[tuple[Literal[4], Literal[4]], np.dtype[np.float32]]` |  |  |
| `get_camera_pose` | method | `get_camera_pose(self) -> sapien.Pose` |  |  |
| `get_camera_position` | method | `get_camera_position(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  |  |
| `get_camera_projection_matrix` | method | `get_camera_projection_matrix(self) -> np.ndarray[Any, np.dtype[np.float32]]` |  |  |
| `get_camera_property_float` | method | `get_camera_property_float(self, key: str) -> float` |  |  |
| `get_camera_property_int` | method | `get_camera_property_int(self, key: str) -> int` |  |  |
| `get_camera_rotation` | method | `get_camera_rotation(self) -> np.ndarray[Literal[4], np.dtype[np.float32]]` |  |  |
| `get_content_scale` | method | `get_content_scale(self) -> float` |  |  |
| `get_picture` | method | `get_picture(self, name: str) -> np.ndarray[Any, np.dtype[Any]]` | Read a rendered target of the window's camera, for example `"MotionVector"` of a ray-traced pack. | GPU PhysX dynamic bodies read CPU poses; prefer the CUDA pose path for offscreen. A ray-traced `MotionVector` here reports displacement since the previous rendered frame for every pose transport (CPU, staged and direct PhysX-GPU), CUDA-driven bodies included; an idle frame after a move reports zero. |
| `get_picture_pixel` | method | `get_picture_pixel(self, name: str, x: int, y: int) -> np.ndarray[Any, np.dtype[Any]]` |  |  |
| `get_picture_size` | method | `get_picture_size(self, name: str) -> Annotated[list[int], FixedSize(2)]` |  |  |
| `get_physx_gpu_pose` | method | `get_physx_gpu_pose(self, pose_index: int) -> sapien.Pose \| None` | Read one pose from the latest Viewer submission. | Direct mode performs a 28-byte D2H; staged mode reuses its host slot. |
| `hide` | method | `hide(self) -> None` |  |  |
| `key_down` | method | `key_down(self, key: str) -> bool` |  |  |
| `key_press` | method | `key_press(self, key: str) -> bool` |  |  |
| `mouse_click` | method | `mouse_click(self, key: int) -> bool` |  |  |
| `mouse_delta` | property | `mouse_delta(self) -> Annotated[list[float], FixedSize(2)]` |  |  |
| `mouse_down` | method | `mouse_down(self, key: int) -> bool` |  |  |
| `mouse_position` | property | `mouse_position(self) -> Annotated[list[float], FixedSize(2)]` |  |  |
| `mouse_wheel_delta` | property | `mouse_wheel_delta(self) -> Annotated[list[float], FixedSize(2)]` |  |  |
| `near` | property | `near(self) -> float` |  |  |
| `ortho_top` | property | `ortho_top(self) -> float` |  |  |
| `physx_gpu_system` | property | `physx_gpu_system(self) -> sapien.physx.PhysxGpuSystem \| None` | Auto-detected or explicitly configured Viewer PhysX GPU source. | One unambiguous initialized system from the resolved scenes is selected automatically. |
| `pose_transport` | property | `pose_transport(self) -> str` | Active Viewer pose transport. |  |
| `pose_transfer_bytes` | property | `pose_transfer_bytes(self) -> int` | Cumulative pose D2H bytes for the active transport. | Staged transfers are 28 bytes per unique rendered GPU pose per submission. |
| `render` | method | `render(self, target_name: str, ui_windows: list[sapien.internal_renderer.UIWidget]=[]) -> None` |  |  |
| `render_config` | property | `render_config(self) -> RenderConfig` | Render config of the current renderer: the config the window was built from, with uniform parameters read back from the live renderer (including `set_camera_property` edits). |  |
| `resize` | method | `resize(self, width: int, height: int) -> None` |  |  |
| `set_camera_orthographic_parameters` | method | `set_camera_orthographic_parameters(self, near: float, far: float, top: float) -> None` |  |  |
| `set_camera_parameters` | method | `set_camera_parameters(self, near: float, far: float, fovy: float) -> None` |  |  |
| `set_camera_pose` | method | `set_camera_pose(self, pose: sapien.Pose) -> None` |  |  |
| `set_camera_position` | method | `set_camera_position(self, position: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None` |  |  |
| `set_camera_property` | method | `set_camera_property(self, key: str, value: float) -> None<br>set_camera_property(self, key: str, value: int) -> None` | Checked against the pack's `pack.json` before the renderer is touched: an unknown name raises "declares no parameter", a variant parameter raises, an out-of-range value raises, and an int passed for a `float` parameter is stored as a float. The value is also recorded in `window.render_config`. Pass `0`/`1` for bool uniforms. |  |
| `set_camera_rotation` | method | `set_camera_rotation(self, quat: np.ndarray[Literal[4], np.dtype[np.float32]] \| list[float] \| tuple) -> None` |  |  |
| `set_camera_texture` | method | `set_camera_texture(self, name: str, texture: RenderTexture2D) -> None` |  |  |
| `set_camera_texture_array` | method | `set_camera_texture_array(self, name: str, textures: list[RenderTexture2D]) -> None` |  |  |
| `set_content_scale` | method | `set_content_scale(self, scale: float) -> None` |  |  |
| `set_drop_callback` | method | `set_drop_callback(self, callback: Callable[[list[str]], None]) -> None` |  |  |
| `set_focus_callback` | method | `set_focus_callback(self, callback: Callable[[int], None]) -> None` |  |  |
| `set_intrinsic_parameters` | method | `set_intrinsic_parameters(self, near: float, far: float, fx: float, fy: float, cx: float, cy: float, skew: float) -> None` |  |  |
| `set_render_config` | method | `set_render_config(self, render_config: RenderConfig) -> None` | Replace the renderer with one built from `render_config`. | Explicit parameter assignments the new pack also declares with a compatible type carry over; everything else takes the new pack's `pack.json` defaults. |
| `set_scene` | method | `set_scene(self, scene: sapien.Scene) -> None` |  | The scene must render on the window's device (the default render device); otherwise `RuntimeError`. |
| `set_scenes` | method | `set_scenes(self, scenes: list[sapien.Scene]) -> None` | Select base scenes plus associated shared scenes once. | No render offsets are applied. Scenes must render on the window's device (the default render device); otherwise `RuntimeError`. |
| `configure_physx_gpu_rendering` | method | `configure_physx_gpu_rendering(self, physx_system: sapien.physx.PhysxGpuSystem, transport: Literal['auto', 'direct', 'staged', 'cpu-debug']='auto') -> None` | Configure Viewer pose transport. | Auto selects same-device direct or cross-device staged raster/RT transport. |
| `shift` | property | `shift(self) -> bool` |  |  |
| `should_close` | property | `should_close(self) -> bool` |  |  |
| `show` | method | `show(self) -> None` |  |  |
| `size` | property | `size(self) -> Annotated[list[int], FixedSize(2)]` |  |  |
| `super` | property | `super(self) -> bool` |  |  |
| `unset_drop_callback` | method | `unset_drop_callback(self) -> None` |  |  |
| `unset_focus_callback` | method | `unset_focus_callback(self) -> None` |  |  |
| `update_render` | method | `update_render(self) -> None` | Submit render-system state and the configured Viewer pose transport. | Call before `render()` after each displayed simulation state. |
| `__init__` | method | `__init__(self, width: int, height: int, render_config: RenderConfig | None = None) -> None` |  |  |
| `_internal_renderer` | property | `_internal_renderer(self) -> sapien.internal_renderer.Renderer` |  |  |
| `_internal_scene` | property | `_internal_scene(self) -> sapien.internal_renderer.Scene` |  |  |

## `sapien.render.SapienRenderer`

- Use: SAPIEN API object.
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `__init__` | method | `__init__(self) -> None` | The process-wide render engine. | Selects no device; pass the device to `RenderSystem(device)`. `RenderSystem()` without one, windows and VR use the default render device. |
| `_internal_context` | property | `_internal_context(self) -> sapien.internal_renderer.Context` |  |  |