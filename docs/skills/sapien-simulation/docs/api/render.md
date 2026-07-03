# Render API (`sapien.render`)

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien.render`
- Source files: `python/py_package/pysapien/render.pyi`
- Notes: Only instantiate RenderSystem for viewer/sensors/offscreen rendering. For GPU PhysX dynamic bodies prefer RenderSystemGroup + CUDA poses.

## Functions

| API | Signature | Use | Notes |
|---|---|---|---|
| `sapien.render.clear_cache` | `clear_cache(models: bool=True, images: bool=True, shaders: bool=False) -> None` |  clear cache |  |
| `sapien.render.enable_vr` | `enable_vr() -> None` | Enable VR via Steam. Must be called before creating RenderSystem or sapien Scene. |  |
| `sapien.render.get_camera_shader_dir` | `get_camera_shader_dir() -> str` |  camera shader dir |  |
| `sapien.render.get_device_summary` | `get_device_summary() -> str` |  device summary |  |
| `sapien.render.get_imgui_ini_filename` | `get_imgui_ini_filename() -> str` |  imgui ini filename |  |
| `sapien.render.get_msaa` | `get_msaa() -> int` |  msaa |  |
| `sapien.render.get_ray_tracing_denoiser` | `get_ray_tracing_denoiser() -> Literal['none', 'oidn', 'optix']` |  ray tracing denoiser |  |
| `sapien.render.get_ray_tracing_dof_aperture` | `get_ray_tracing_dof_aperture() -> float` |  ray tracing dof aperture |  |
| `sapien.render.get_ray_tracing_dof_plane` | `get_ray_tracing_dof_plane() -> float` |  ray tracing dof plane |  |
| `sapien.render.get_ray_tracing_path_depth` | `get_ray_tracing_path_depth() -> int` |  ray tracing path depth |  |
| `sapien.render.get_ray_tracing_samples_per_pixel` | `get_ray_tracing_samples_per_pixel() -> int` |  ray tracing samples per pixel |  |
| `sapien.render.get_viewer_shader_dir` | `get_viewer_shader_dir() -> str` |  viewer shader dir |  |
| `sapien.render.get_vr_action_manifest_filename` | `get_vr_action_manifest_filename() -> str` |  vr action manifest filename |  |
| `sapien.render.get_vr_enabled` | `get_vr_enabled() -> bool` |  vr enabled |  |
| `sapien.render.load_scene` | `load_scene(filename: str, apply_scale: bool=True) -> RenderSceneLoaderNode` |  scene |  |
| `sapien.render.set_camera_shader_dir` | `set_camera_shader_dir(dir: str) -> None` |  camera shader dir |  |
| `sapien.render.set_global_config` | `set_global_config(max_num_materials: int=128, max_num_textures: int=512, default_mipmap_levels: int=1, do_not_load_texture: bool=False) -> None` | Sets global properties for SAPIEN renderer. This function should only be called before creating any renderer-related objects. |  |
| `sapien.render.set_imgui_ini_filename` | `set_imgui_ini_filename(filename: str) -> None` |  imgui ini filename |  |
| `sapien.render.set_log_level` | `set_log_level(level: str) -> None` |  log level |  |
| `sapien.render.set_msaa` | `set_msaa(msaa: int) -> None` |  msaa |  |
| `sapien.render.set_picture_format` | `set_picture_format(name: str, format: str) -> None` |  picture format |  |
| `sapien.render.set_ray_tracing_denoiser` | `set_ray_tracing_denoiser(name: Literal['none', 'oidn', 'optix']) -> None` |  ray tracing denoiser |  |
| `sapien.render.set_ray_tracing_dof_aperture` | `set_ray_tracing_dof_aperture(radius: float) -> None` |  ray tracing dof aperture |  |
| `sapien.render.set_ray_tracing_dof_plane` | `set_ray_tracing_dof_plane(depth: float) -> None` |  ray tracing dof plane |  |
| `sapien.render.set_ray_tracing_path_depth` | `set_ray_tracing_path_depth(depth: int) -> None` |  ray tracing path depth |  |
| `sapien.render.set_ray_tracing_samples_per_pixel` | `set_ray_tracing_samples_per_pixel(spp: int) -> None` |  ray tracing samples per pixel |  |
| `sapien.render.set_viewer_shader_dir` | `set_viewer_shader_dir(dir: str) -> None` |  viewer shader dir |  |
| `sapien.render.set_vr_action_manifest_filename` | `set_vr_action_manifest_filename(filename: str) -> None` |  vr action manifest filename |  |

## Class index

| Class | Bases | Use | Notes |
|---|---|---|---|
| `sapien.render.RenderBodyComponent` | `sapien.Component` |  body RenderShape |  |
| `sapien.render.RenderCameraComponent` | `sapien.Component` | take_picture / CUDA  |  |
| `sapien.render.RenderCameraGroup` |  | batched camera group take/read CUDA |  |
| `sapien.render.RenderCubemap` |  |  cubemap |  |
| `sapien.render.RenderCudaMeshComponent` | `sapien.Component` | SAPIEN  API  |  |
| `sapien.render.RenderDirectionalLightComponent` | `RenderLightComponent` |  |  |
| `sapien.render.RenderLightComponent` | `sapien.Component` |  |  |
| `sapien.render.RenderMaterial` |  | PBR  |  |
| `sapien.render.RenderParallelogramLightComponent` | `RenderLightComponent` |  |  |
| `sapien.render.RenderPointCloudComponent` | `sapien.Component` | SAPIEN  API  |  |
| `sapien.render.RenderPointLightComponent` | `RenderLightComponent` |  |  |
| `sapien.render.RenderSceneLoaderNode` |  | SAPIEN  API  |  |
| `sapien.render.RenderShape` |  |  GPU pose batch index |  |
| `sapien.render.RenderShapeBox` | `RenderShapePrimitive` |  |  |
| `sapien.render.RenderShapeCapsule` | `RenderShapePrimitive` |  |  |
| `sapien.render.RenderShapeCylinder` | `RenderShapePrimitive` |  |  |
| `sapien.render.RenderShapePlane` | `RenderShapePrimitive` |  |  |
| `sapien.render.RenderShapePrimitive` | `RenderShape` |  |  |
| `sapien.render.RenderShapeSphere` | `RenderShapePrimitive` |  |  |
| `sapien.render.RenderShapeTriangleMesh` | `RenderShape` |  |  |
| `sapien.render.RenderShapeTriangleMeshPart` |  |  |  |
| `sapien.render.RenderSpotLightComponent` | `RenderLightComponent` |  |  |
| `sapien.render.RenderSystem` | `sapien.System` |  viewer/sensor/offscreen  | create only when rendering/viewer/sensors needed |
| `sapien.render.RenderSystemGroup` |  |  RenderSystem batched  CUDA poses |  |
| `sapien.render.RenderTexture` |  | SAPIEN  API  |  |
| `sapien.render.RenderTexture2D` |  | 2D  |  |
| `sapien.render.RenderTexturedLightComponent` | `RenderSpotLightComponent` |  |  |
| `sapien.render.RenderVRDisplay` |  | SAPIEN  API  |  |
| `sapien.render.RenderWindow` |  | SAPIEN  API  |  |
| `sapien.render.SapienRenderer` |  | SAPIEN API  |  |

## `sapien.render.RenderBodyComponent`

- Use:  body RenderShape
- Bases: `sapien.Component`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `shading_mode` | `int` | shading mode |  |
| `visibility` | `float` | visibility |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `attach` | method | `attach(self, shape: RenderShape) -> RenderBodyComponent` |  attach |  |
| `clone` | method | `clone(self) -> RenderBodyComponent` |  clone |  |
| `compute_global_aabb_tight` | method | `compute_global_aabb_tight(self) -> np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.float32]]` |  global aabb tight |  |
| `disable_render_id` | method | `disable_render_id(self) -> None` |  render id |  |
| `enable_render_id` | method | `enable_render_id(self) -> None` |  render id |  |
| `get_global_aabb_fast` | method | `get_global_aabb_fast(self) -> np.ndarray[tuple[Literal[2], Literal[3]], np.dtype[np.float32]]` |  global aabb fast |  |
| `is_render_id_disabled` | property | `is_render_id_disabled(self) -> bool` | render id disabled |  |
| `render_shapes` | property | `render_shapes(self) -> list[RenderShape]` | render shapes |  |
| `set_property` | method | `set_property(self, name: str, value: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None<br>set_property(self, name: str, value: float) -> None<br>set_property(self, name: str, value: int) -> None` |  property |  |
| `set_texture` | method | `set_texture(self, name: str, texture: RenderTexture) -> None` |  texture |  |
| `set_texture_array` | method | `set_texture_array(self, name: str, textures: list[RenderTexture]) -> None` |  texture array |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |
| `_internal_node` | property | `_internal_node(self) -> sapien.internal_renderer.Node` |  internal node |  |

## `sapien.render.RenderCameraComponent`

- Use: take_picture / CUDA 
- Bases: `sapien.Component`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `far` | `float` | far |  |
| `local_pose` | `sapien.Pose` | local pose |  |
| `near` | `float` | near |  |
| `skew` | `float` | skew |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `cx` | property | `cx(self) -> float` | cx |  |
| `cy` | property | `cy(self) -> float` | cy |  |
| `fovx` | property | `fovx(self) -> float` | fovx |  |
| `fovy` | property | `fovy(self) -> float` | fovy |  |
| `fx` | property | `fx(self) -> float` | fx |  |
| `fy` | property | `fy(self) -> float` | fy |  |
| `get_extrinsic_matrix` | method | `get_extrinsic_matrix(self) -> np.ndarray[tuple[Literal[3], Literal[4]], np.dtype[np.float32]]` | Get 3x4 extrinsic camera matrix in OpenCV format. |  |
| `get_far` | method | `get_far(self) -> float` |  far |  |
| `get_global_pose` | method | `get_global_pose(self) -> sapien.Pose` |  global pose |  |
| `get_height` | method | `get_height(self) -> int` |  height |  |
| `get_intrinsic_matrix` | method | `get_intrinsic_matrix(self) -> np.ndarray[tuple[Literal[3], Literal[3]], np.dtype[np.float32]]` | Get 3x3 intrinsic camera matrix in OpenCV format. |  |
| `get_local_pose` | method | `get_local_pose(self) -> sapien.Pose` |  local pose |  |
| `get_mode` | method | `get_mode(self) -> Literal['perspective', 'orthographic']` |  mode |  |
| `get_model_matrix` | method | `get_model_matrix(self) -> np.ndarray[tuple[Literal[4], Literal[4]], np.dtype[np.float32]]` | Get model matrix (inverse of extrinsic matrix) used in rendering (Y up, Z back) |  |
| `get_near` | method | `get_near(self) -> float` |  near |  |
| `get_picture` | method | `get_picture(self, name: str) -> np.ndarray[Any, np.dtype[Any]]` |  picture | GPU PhysX  CPU poseoffscreen  CUDA pose path |
| `get_picture_cuda` | method | `get_picture_cuda(self, name: str) -> sapien.CudaArray` | This function transfers the rendered image into a CUDA buffer. Usage: # use torch backend sapien.set_cuda_tensor_backend("torch") # called once per process image: torc... | direct GPU render path sync_poses_gpu_to_cpu |
| `get_picture_names` | method | `get_picture_names(self) -> list[str]` |  picture names |  |
| `get_projection_matrix` | method | `get_projection_matrix(self) -> np.ndarray[tuple[Literal[4], Literal[4]], np.dtype[np.float32]]` | Get projection matrix in used in rendering (right-handed NDC with [-1,1] XY and [0,1] Z) |  |
| `get_skew` | method | `get_skew(self) -> float` |  skew |  |
| `get_width` | method | `get_width(self) -> int` |  width |  |
| `global_pose` | property | `global_pose(self) -> sapien.Pose` | global pose |  |
| `height` | property | `height(self) -> int` | height |  |
| `mode` | property | `mode(self) -> Literal['perspective', 'orthographic']` | mode |  |
| `ortho_bottom` | property | `ortho_bottom(self) -> float` | ortho bottom |  |
| `ortho_left` | property | `ortho_left(self) -> float` | ortho left |  |
| `ortho_right` | property | `ortho_right(self) -> float` | ortho right |  |
| `ortho_top` | property | `ortho_top(self) -> float` | ortho top |  |
| `set_far` | method | `set_far(self, far: float) -> None` |  far |  |
| `set_focal_lengths` | method | `set_focal_lengths(self, fx: float, fy: float) -> None` |  focal lengths |  |
| `set_fovx` | method | `set_fovx(self, fov: float, compute_y: bool=True) -> None` |  fovx |  |
| `set_fovy` | method | `set_fovy(self, fov: float, compute_x: bool=True) -> None` |  fovy |  |
| `set_gpu_pose_batch_index` | method | `set_gpu_pose_batch_index(self, index: int) -> None` |  GPU pose index  batched/direct GPU  | direct GPU render path sync_poses_gpu_to_cpu |
| `set_local_pose` | method | `set_local_pose(self, pose: sapien.Pose) -> None` |  local pose |  |
| `set_near` | method | `set_near(self, near: float) -> None` |  near |  |
| `set_orthographic_parameters` | method | `set_orthographic_parameters(self, near: float, far: float, top: float) -> None<br>set_orthographic_parameters(self, near: float, far: float, left: float, right: float, bottom: float, top: float) -> None` |  orthographic parameters |  |
| `set_perspective_parameters` | method | `set_perspective_parameters(self, near: float, far: float, fx: float, fy: float, cx: float, cy: float, skew: float) -> None` |  perspective parameters |  |
| `set_principal_point` | method | `set_principal_point(self, cx: float, cy: float) -> None` |  principal point |  |
| `set_property` | method | `set_property(self, name: str, value: float) -> None<br>set_property(self, name: str, value: int) -> None` |  property |  |
| `set_skew` | method | `set_skew(self, skew: float) -> None` |  skew |  |
| `set_texture` | method | `set_texture(self, name: str, texture: RenderTexture) -> None` |  texture |  |
| `set_texture_array` | method | `set_texture_array(self, name: str, textures: list[RenderTexture]) -> None` |  texture array |  |
| `take_picture` | method | `take_picture(self) -> None` | / |  |
| `width` | property | `width(self) -> int` | width |  |
| `__init__` | method | `__init__(self, width: int, height: int, shader_dir: str='') -> None` | Python special method |  |
| `_cuda_buffer` | property | `_cuda_buffer(self) -> sapien.CudaArray` | Debug only. Get the CUDA buffer containing GPU data for this camera, including transformaion matrices, sizes, and user-defined shader fields. |  |
| `_internal_renderer` | property | `_internal_renderer(self) -> sapien.internal_renderer.Renderer` |  internal renderer |  |

## `sapien.render.RenderCameraGroup`

- Use: batched camera group take/read CUDA
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_picture_cuda` | method | `get_picture_cuda(self, name: str) -> sapien.CudaArray` |  CUDA  CPU copy | direct GPU render path sync_poses_gpu_to_cpu |
| `take_picture` | method | `take_picture(self) -> None` | / |  |

## `sapien.render.RenderCubemap`

- Use:  cubemap
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `export` | method | `export(self, filename: str) -> None` |  export |  |
| `__init__` | method | `__init__(self, filename: str) -> None<br>__init__(self, px: str, nx: str, py: str, ny: str, pz: str, nz: str) -> None` | Python special method |  |
| `_internal_cubemap` | property | `_internal_cubemap(self) -> sapien.internal_renderer.Cubemap` |  internal cubemap |  |

## `sapien.render.RenderCudaMeshComponent`

- Use: SAPIEN  API 
- Bases: `sapien.Component`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `material` | `RenderMaterial` | material |  |
| `triangle_count` | `int` | triangle count |  |
| `vertex_count` | `int` | vertex count |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `cuda_triangles` | property | `cuda_triangles(self) -> sapien.CudaArray` | CUDA / | gpu_init  view torch/cupy/jax view |
| `cuda_vertices` | property | `cuda_vertices(self) -> sapien.CudaArray` | CUDA / | gpu_init  view torch/cupy/jax view |
| `get_cuda_triangles` | method | `get_cuda_triangles(self) -> sapien.CudaArray` |  cuda triangles |  |
| `get_cuda_vertices` | method | `get_cuda_vertices(self) -> sapien.CudaArray` |  cuda vertices |  |
| `get_material` | method | `get_material(self) -> RenderMaterial` |  material |  |
| `get_triangle_count` | method | `get_triangle_count(self) -> int` |  triangle count |  |
| `get_vertex_count` | method | `get_vertex_count(self) -> int` |  vertex count |  |
| `notify_vertex_updated` | method | `notify_vertex_updated(self, cuda_stream: int=0) -> None` |  notify vertex updated |  |
| `set_material` | method | `set_material(self, material: RenderMaterial) -> None` |  material |  |
| `set_triangle_count` | method | `set_triangle_count(self, count: int) -> None` |  triangle count |  |
| `set_triangles` | method | `set_triangles(self, triangles: np.ndarray[np.uint32[M, 3]]) -> None` |  triangles |  |
| `set_vertex_count` | method | `set_vertex_count(self, count: int) -> None` |  vertex count |  |
| `__init__` | method | `__init__(self, max_vertex_count: int, max_triangle_count: int) -> None` | Python special method |  |

## `sapien.render.RenderDirectionalLightComponent`

- Use: 
- Bases: `RenderLightComponent`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `shadow_half_size` | `float` | shadow half size |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_shadow_half_size` | method | `get_shadow_half_size(self) -> float` |  shadow half size |  |
| `set_shadow_half_size` | method | `set_shadow_half_size(self, size: float) -> None` |  shadow half size |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.render.RenderLightComponent`

- Use: 
- Bases: `sapien.Component`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `color` | `np.ndarray[Literal[3], np.dtype[np.float32]]` | color |  |
| `local_pose` | `sapien.Pose` | local pose |  |
| `shadow` | `bool` | shadow |  |
| `shadow_far` | `float` | shadow far |  |
| `shadow_map_size` | `int` | shadow map size |  |
| `shadow_near` | `float` | shadow near |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `disable_shadow` | method | `disable_shadow(self) -> None` |  shadow |  |
| `enable_shadow` | method | `enable_shadow(self) -> None` |  shadow |  |
| `get_color` | method | `get_color(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  color |  |
| `get_global_pose` | method | `get_global_pose(self) -> sapien.Pose` |  global pose |  |
| `get_local_pose` | method | `get_local_pose(self) -> sapien.Pose` |  local pose |  |
| `get_shadow_far` | method | `get_shadow_far(self) -> float` |  shadow far |  |
| `get_shadow_map_size` | method | `get_shadow_map_size(self) -> int` |  shadow map size |  |
| `get_shadow_near` | method | `get_shadow_near(self) -> float` |  shadow near |  |
| `global_pose` | property | `global_pose(self) -> sapien.Pose` | global pose |  |
| `set_color` | method | `set_color(self, color: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None` |  color |  |
| `set_local_pose` | method | `set_local_pose(self, pose: sapien.Pose) -> None` |  local pose |  |
| `set_shadow_far` | method | `set_shadow_far(self, far: float) -> None` |  shadow far |  |
| `set_shadow_map_size` | method | `set_shadow_map_size(self, size: int) -> None` |  shadow map size |  |
| `set_shadow_near` | method | `set_shadow_near(self, near: float) -> None` |  shadow near |  |

## `sapien.render.RenderMaterial`

- Use: PBR 
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `base_color` | `Annotated[list[float], FixedSize(4)]` | base color |  |
| `base_color_texture` | `RenderTexture2D` | base color texture |  |
| `diffuse_texture` | `` | diffuse texture |  |
| `emission` | `Annotated[list[float], FixedSize(4)]` | emission |  |
| `emission_texture` | `RenderTexture2D` | emission texture |  |
| `ior` | `float` | ior |  |
| `metallic` | `float` | metallic |  |
| `metallic_texture` | `RenderTexture2D` | metallic texture |  |
| `normal_texture` | `RenderTexture2D` | normal texture |  |
| `roughness` | `float` | roughness |  |
| `roughness_texture` | `RenderTexture2D` | roughness texture |  |
| `specular` | `float` | specular |  |
| `transmission` | `float` | transmission |  |
| `transmission_roughness` | `float` | transmission roughness |  |
| `transmission_texture` | `RenderTexture2D` | transmission texture |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_base_color` | method | `get_base_color(self) -> Annotated[list[float], FixedSize(4)]` |  base color |  |
| `get_base_color_texture` | method | `get_base_color_texture(self) -> RenderTexture2D` |  base color texture |  |
| `get_diffuse_texture` | method | `get_diffuse_texture(self)` |  diffuse texture |  |
| `get_emission` | method | `get_emission(self) -> Annotated[list[float], FixedSize(4)]` |  emission |  |
| `get_emission_texture` | method | `get_emission_texture(self) -> RenderTexture2D` |  emission texture |  |
| `get_ior` | method | `get_ior(self) -> float` |  ior |  |
| `get_metallic` | method | `get_metallic(self) -> float` |  metallic |  |
| `get_metallic_texture` | method | `get_metallic_texture(self) -> RenderTexture2D` |  metallic texture |  |
| `get_normal_texture` | method | `get_normal_texture(self) -> RenderTexture2D` |  normal texture |  |
| `get_roughness` | method | `get_roughness(self) -> float` |  roughness |  |
| `get_roughness_texture` | method | `get_roughness_texture(self) -> RenderTexture2D` |  roughness texture |  |
| `get_specular` | method | `get_specular(self) -> float` |  specular |  |
| `get_transmission` | method | `get_transmission(self) -> float` |  transmission |  |
| `get_transmission_roughness` | method | `get_transmission_roughness(self) -> float` |  transmission roughness |  |
| `get_transmission_texture` | method | `get_transmission_texture(self) -> RenderTexture2D` |  transmission texture |  |
| `set_base_color` | method | `set_base_color(self, color: Annotated[list[float], FixedSize(4)]) -> None` |  base color |  |
| `set_base_color_texture` | method | `set_base_color_texture(self, texture: RenderTexture2D) -> None` |  base color texture |  |
| `set_diffuse_texture` | method | `set_diffuse_texture(self, texture)` |  diffuse texture |  |
| `set_emission` | method | `set_emission(self, emission: Annotated[list[float], FixedSize(4)]) -> None` |  emission |  |
| `set_emission_texture` | method | `set_emission_texture(self, texture: RenderTexture2D) -> None` |  emission texture |  |
| `set_ior` | method | `set_ior(self, ior: float) -> None` |  ior |  |
| `set_metallic` | method | `set_metallic(self, metallic: float) -> None` |  metallic |  |
| `set_metallic_texture` | method | `set_metallic_texture(self, texture: RenderTexture2D) -> None` |  metallic texture |  |
| `set_normal_texture` | method | `set_normal_texture(self, texture: RenderTexture2D) -> None` |  normal texture |  |
| `set_roughness` | method | `set_roughness(self, roughness: float) -> None` |  roughness |  |
| `set_roughness_texture` | method | `set_roughness_texture(self, texture: RenderTexture2D) -> None` |  roughness texture |  |
| `set_specular` | method | `set_specular(self, specular: float) -> None` |  specular |  |
| `set_transmission` | method | `set_transmission(self, transmission: float) -> None` |  transmission |  |
| `set_transmission_roughness` | method | `set_transmission_roughness(self, roughness: float) -> None` |  transmission roughness |  |
| `set_transmission_texture` | method | `set_transmission_texture(self, texture: RenderTexture2D) -> None` |  transmission texture |  |
| `__eq__` | method | `__eq__(self, arg0: RenderMaterial) -> bool` | Python special method |  |
| `__init__` | method | `__init__(self, emission: Annotated[list[float], FixedSize(4)]=[0.0, 0.0, 0.0, 0.0], base_color: Annotated[list[float], FixedSize(4)]=[1.0, 1.0, 1.0, 1.0], specular: float=0.0, roughness: float=1.0, metallic: float=0.0, transmission: float=0.0, ior: float=1.4500000476837158, transmission_roughness: float=0.0) -> None` | Python special method |  |

## `sapien.render.RenderParallelogramLightComponent`

- Use: 
- Bases: `RenderLightComponent`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `angle` | property | `angle(self) -> float` | angle |  |
| `get_angle` | method | `get_angle(self) -> float` |  angle |  |
| `get_half_height` | method | `get_half_height(self) -> float` |  half height |  |
| `get_half_width` | method | `get_half_width(self) -> float` |  half width |  |
| `half_height` | property | `half_height(self) -> float` | half height |  |
| `half_width` | property | `half_width(self) -> float` | half width |  |
| `set_shape` | method | `set_shape(self, half_width: float, half_height: float, angle: float=1.5707963705062866) -> None` |  shape |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.render.RenderPointCloudComponent`

- Use: SAPIEN  API 
- Bases: `sapien.Component`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_cuda_aabb` | method | `get_cuda_aabb(self) -> sapien.CudaArray \| None` | this function is a temporary hack to help update the AABBs used for ray tracing BLAS. returns None if ray tracing has not been initialized |  |
| `get_cuda_vertices` | method | `get_cuda_vertices(self) -> sapien.CudaArray` |  cuda vertices |  |
| `get_vertices` | method | `get_vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` | Get previously set vertices. This function does not reflect any changes directly made to the GPU. |  |
| `set_attribute` | method | `set_attribute(self, name: str, attribute: np.ndarray[tuple[M, N], np.dtype[np.float32]] \| list \| tuple) -> RenderPointCloudComponent` |  attribute |  |
| `set_vertices` | method | `set_vertices(self, vertices: np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]] \| list \| tuple) -> RenderPointCloudComponent` |  vertices |  |
| `__init__` | method | `__init__(self, capacity: int=0) -> None` | Python special method |  |

## `sapien.render.RenderPointLightComponent`

- Use: 
- Bases: `RenderLightComponent`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.render.RenderSceneLoaderNode`

- Use: SAPIEN  API 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `children` | property | `children(self) -> list[RenderSceneLoaderNode]` | children |  |
| `flatten` | method | `flatten(self) -> tuple[list[RenderShapeTriangleMesh], list[RenderLightComponent]]` |  flatten |  |
| `light` | property | `light(self) -> RenderLightComponent` | light |  |
| `mesh` | property | `mesh(self) -> RenderShapeTriangleMesh` | mesh |  |
| `name` | property | `name(self) -> str` | name |  |
| `pose` | property | `pose(self) -> sapien.Pose` | pose |  |
| `scale` | property | `scale(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` | scale |  |

## `sapien.render.RenderShape`

- Use:  GPU pose batch index
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `front_face` | `Literal['counterclockwise', 'clockwise']` | front face |  |
| `local_pose` | `sapien.Pose` | local pose |  |
| `name` | `str` | name |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `clone` | method | `clone(self) -> RenderShape` |  clone |  |
| `get_front_face` | method | `get_front_face(self) -> Literal['counterclockwise', 'clockwise']` |  front face |  |
| `get_local_pose` | method | `get_local_pose(self) -> sapien.Pose` |  local pose |  |
| `get_material` | method | `get_material(self) -> RenderMaterial` |  material |  |
| `get_name` | method | `get_name(self) -> str` |  name |  |
| `get_parts` | method | `get_parts(self) -> list[RenderShapeTriangleMeshPart]` |  parts |  |
| `get_per_scene_id` | method | `get_per_scene_id(self) -> int` |  per scene id |  |
| `material` | property | `material(self) -> RenderMaterial` | material |  |
| `parts` | property | `parts(self) -> list[RenderShapeTriangleMeshPart]` | parts |  |
| `per_scene_id` | property | `per_scene_id(self) -> int` | per scene id |  |
| `set_front_face` | method | `set_front_face(self, front_face: Literal['counterclockwise', 'clockwise']) -> None` |  front face |  |
| `set_gpu_pose_batch_index` | method | `set_gpu_pose_batch_index(self, index: int) -> None` |  GPU pose index  batched/direct GPU  | direct GPU render path sync_poses_gpu_to_cpu |
| `set_local_pose` | method | `set_local_pose(self, pose: sapien.Pose) -> None` |  local pose |  |
| `set_name` | method | `set_name(self, name: str) -> None` |  name |  |

## `sapien.render.RenderShapeBox`

- Use: 
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_half_size` | method | `get_half_size(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  half size |  |
| `half_size` | property | `half_size(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` | half size |  |
| `__init__` | method | `__init__(self, half_size: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple, material: RenderMaterial) -> None` | Python special method |  |

## `sapien.render.RenderShapeCapsule`

- Use: 
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_half_length` | method | `get_half_length(self) -> float` |  half length |  |
| `get_radius` | method | `get_radius(self) -> float` |  radius |  |
| `half_length` | property | `half_length(self) -> float` | half length |  |
| `radius` | property | `radius(self) -> float` | radius |  |
| `__init__` | method | `__init__(self, radius: float, half_length: float, material: RenderMaterial) -> None` | Python special method |  |

## `sapien.render.RenderShapeCylinder`

- Use: 
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_half_length` | method | `get_half_length(self) -> float` |  half length |  |
| `get_radius` | method | `get_radius(self) -> float` |  radius |  |
| `half_length` | property | `half_length(self) -> float` | half length |  |
| `radius` | property | `radius(self) -> float` | radius |  |
| `__init__` | method | `__init__(self, radius: float, half_length: float, material: RenderMaterial) -> None` | Python special method |  |

## `sapien.render.RenderShapePlane`

- Use: 
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_scale` | method | `get_scale(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  scale |  |
| `scale` | property | `scale(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` | scale |  |
| `__init__` | method | `__init__(self, scale: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple, material: RenderMaterial) -> None` | Python special method |  |

## `sapien.render.RenderShapePrimitive`

- Use: 
- Bases: `RenderShape`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_triangles` | method | `get_triangles(self) -> np.ndarray[np.uint32[M, 3]]` |  triangles |  |
| `get_vertex_normal` | method | `get_vertex_normal(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  vertex normal |  |
| `get_vertex_uv` | method | `get_vertex_uv(self) -> np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]]` |  vertex uv |  |
| `get_vertices` | method | `get_vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  vertices |  |
| `triangles` | property | `triangles(self) -> np.ndarray[np.uint32[M, 3]]` | triangles |  |
| `vertex_normal` | property | `vertex_normal(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` | vertex normal |  |
| `vertex_uv` | property | `vertex_uv(self) -> np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]]` | vertex uv |  |
| `vertices` | property | `vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` | vertices |  |

## `sapien.render.RenderShapeSphere`

- Use: 
- Bases: `RenderShapePrimitive`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_radius` | method | `get_radius(self) -> float` |  radius |  |
| `radius` | property | `radius(self) -> float` | radius |  |
| `__init__` | method | `__init__(self, radius: float, material: RenderMaterial) -> None` | Python special method |  |

## `sapien.render.RenderShapeTriangleMesh`

- Use: 
- Bases: `RenderShape`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `scale` | `np.ndarray[Literal[3], np.dtype[np.float32]]` | scale |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `filename` | property | `filename(self) -> str` | filename |  |
| `get_filename` | method | `get_filename(self) -> str` |  filename |  |
| `get_scale` | method | `get_scale(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  scale |  |
| `set_scale` | method | `set_scale(self, scale: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None` | Note: this function only works when the shape is not added to scene |  |
| `__init__` | method | `__init__(self, vertices: np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]] \| list \| tuple, triangles: np.ndarray[np.uint32[M, 3]], normals: np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]] \| list \| tuple, uvs: np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]] \| list \| tuple, material: RenderMaterial) -> None<br>__init__(self, filename: str, scale: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple=..., material: RenderMaterial \| None=None) -> None` | Python special method |  |

## `sapien.render.RenderShapeTriangleMeshPart`

- Use: 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `cuda_triangles` | property | `cuda_triangles(self) -> sapien.CudaArray` | CUDA / | gpu_init  view torch/cupy/jax view |
| `cuda_vertices` | property | `cuda_vertices(self) -> sapien.CudaArray` | CUDA / | gpu_init  view torch/cupy/jax view |
| `get_cuda_triangles` | method | `get_cuda_triangles(self) -> sapien.CudaArray` |  cuda triangles |  |
| `get_cuda_vertices` | method | `get_cuda_vertices(self) -> sapien.CudaArray` |  cuda vertices |  |
| `get_material` | method | `get_material(self) -> RenderMaterial` |  material |  |
| `get_triangles` | method | `get_triangles(self) -> np.ndarray[np.uint32[M, 3]]` |  triangles |  |
| `get_vertex_normal` | method | `get_vertex_normal(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  vertex normal |  |
| `get_vertex_uv` | method | `get_vertex_uv(self) -> np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]]` |  vertex uv |  |
| `get_vertices` | method | `get_vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` |  vertices |  |
| `material` | property | `material(self) -> RenderMaterial` | material |  |
| `set_vertex_normal` | method | `set_vertex_normal(self, normal: np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]] \| list \| tuple) -> None` |  vertex normal |  |
| `set_vertex_uv` | method | `set_vertex_uv(self, uv: np.ndarray[tuple[M, Literal[2]], np.dtype[np.float32]] \| list \| tuple) -> None` |  vertex uv |  |
| `triangles` | property | `triangles(self) -> np.ndarray[np.uint32[M, 3]]` | triangles |  |
| `vertices` | property | `vertices(self) -> np.ndarray[tuple[M, Literal[3]], np.dtype[np.float32]]` | vertices |  |
| `__eq__` | method | `__eq__(self, arg0: RenderShapeTriangleMeshPart) -> bool` | Python special method |  |

## `sapien.render.RenderSpotLightComponent`

- Use: 
- Bases: `RenderLightComponent`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `inner_fov` | `float` | inner fov |  |
| `outer_fov` | `float` | outer fov |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_inner_fov` | method | `get_inner_fov(self) -> float` |  inner fov |  |
| `get_outer_fov` | method | `get_outer_fov(self) -> float` |  outer fov |  |
| `set_inner_fov` | method | `set_inner_fov(self, fov: float) -> None` |  inner fov |  |
| `set_outer_fov` | method | `set_outer_fov(self, fov: float) -> None` |  outer fov |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.render.RenderSystem`

- Use:  viewer/sensor/offscreen 
- Bases: `sapien.System`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `ambient_light` | `np.ndarray[Literal[3], np.dtype[np.float32]]` | ambient light |  |
| `cubemap` | `RenderCubemap` | cubemap |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `cameras` | property | `cameras(self) -> list[RenderCameraComponent]` | cameras |  |
| `cuda_object_transforms` | property | `cuda_object_transforms(self) -> sapien.CudaArray` | CUDA / | gpu_init  view torch/cupy/jax view |
| `device` | property | `device(self) -> sapien.Device` | device |  |
| `get_ambient_light` | method | `get_ambient_light(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  ambient light |  |
| `get_cameras` | method | `get_cameras(self) -> list[RenderCameraComponent]` |  cameras |  |
| `get_cubemap` | method | `get_cubemap(self) -> RenderCubemap` |  cubemap |  |
| `get_lights` | method | `get_lights(self) -> list[RenderLightComponent]` |  lights |  |
| `get_point_clouds` | method | `get_point_clouds(self) -> list[RenderPointCloudComponent]` |  point clouds |  |
| `get_render_bodies` | method | `get_render_bodies(self) -> list[RenderBodyComponent]` |  render bodies |  |
| `lights` | property | `lights(self) -> list[RenderLightComponent]` | lights |  |
| `point_clouds` | property | `point_clouds(self) -> list[RenderPointCloudComponent]` | point clouds |  |
| `render_bodies` | property | `render_bodies(self) -> list[RenderBodyComponent]` | render bodies |  |
| `set_ambient_light` | method | `set_ambient_light(self, color: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None` |  ambient light |  |
| `set_cubemap` | method | `set_cubemap(self, cubemap: RenderCubemap) -> None` |  cubemap |  |
| `__init__` | method | `__init__(self, device: sapien.Device \| None=None) -> None<br>__init__(self, device: str) -> None` | Python special method |  |
| `_internal_scene` | property | `_internal_scene(self) -> sapien.internal_renderer.Scene` |  internal scene |  |

## `sapien.render.RenderSystemGroup`

- Use:  RenderSystem batched  CUDA poses
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `create_camera_group` | method | `create_camera_group(self, cameras: list[RenderCameraComponent], picture_names: list[str]) -> RenderCameraGroup` |  batched camera group |  |
| `set_cuda_poses` | method | `set_cuda_poses(self, pose_buffer: sapien.CudaArray) -> None` | RenderSystemGroup  PhysX CUDA pose buffer | direct GPU render path sync_poses_gpu_to_cpu |
| `set_cuda_stream` | method | `set_cuda_stream(self, stream: int) -> None` |  cuda stream |  |
| `update_render` | method | `update_render(self) -> None` | This function performs CUDA operations to transfer poses from the CUDA buffer provided by :func:`set_cuda_poses` into render systems. It updates the transformation mat... | GPU PhysX  CPU poseoffscreen  CUDA pose path |
| `__init__` | method | `__init__(self, systems: list[RenderSystem]) -> None` | Python special method |  |

## `sapien.render.RenderTexture`

- Use: SAPIEN  API 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `address_mode` | property | `address_mode(self) -> Literal['repeat', 'border', 'edge', 'mirror']` | address mode |  |
| `channels` | property | `channels(self) -> int` | channels |  |
| `depth` | property | `depth(self) -> int` | depth |  |
| `download` | method | `download(self) -> np.ndarray[Any, np.dtype[Any]]` |  download |  |
| `filter_mode` | property | `filter_mode(self) -> Literal['nearest', 'linear']` | filter mode |  |
| `format` | property | `format(self) -> str` | format |  |
| `get_address_mode` | method | `get_address_mode(self) -> Literal['repeat', 'border', 'edge', 'mirror']` |  address mode |  |
| `get_channels` | method | `get_channels(self) -> int` |  channels |  |
| `get_depth` | method | `get_depth(self) -> int` |  depth |  |
| `get_filter_mode` | method | `get_filter_mode(self) -> Literal['nearest', 'linear']` |  filter mode |  |
| `get_format` | method | `get_format(self) -> str` |  format |  |
| `get_height` | method | `get_height(self) -> int` |  height |  |
| `get_mipmap_levels` | method | `get_mipmap_levels(self) -> int` |  mipmap levels |  |
| `get_width` | method | `get_width(self) -> int` |  width |  |
| `height` | property | `height(self) -> int` | height |  |
| `is_srgb` | property | `is_srgb(self) -> bool` | srgb |  |
| `mipmap_levels` | property | `mipmap_levels(self) -> int` | mipmap levels |  |
| `upload` | method | `upload(self, data: np.ndarray[Any, np.dtype[Any]] \| list \| tuple) -> None` |  upload |  |
| `width` | property | `width(self) -> int` | width |  |
| `__eq__` | method | `__eq__(self, arg0: RenderTexture) -> bool` | Python special method |  |
| `__init__` | method | `__init__(self, array: np.ndarray[Any, np.dtype[Any]] \| list \| tuple, dim: int, format: str, mipmap_levels: int=1, filter_mode: Literal['nearest', 'linear']='linear', address_mode: Literal['repeat', 'border', 'edge', 'mirror']='repeat', srgb: bool=False) -> None` | Python special method |  |

## `sapien.render.RenderTexture2D`

- Use: 2D 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `address_mode` | property | `address_mode(self) -> Literal['repeat', 'border', 'edge', 'mirror']` | address mode |  |
| `channels` | property | `channels(self) -> int` | channels |  |
| `download` | method | `download(self) -> np.ndarray[Any, np.dtype[Any]]` |  download |  |
| `filename` | property | `filename(self) -> str` | filename |  |
| `filter_mode` | property | `filter_mode(self) -> Literal['nearest', 'linear']` | filter mode |  |
| `format` | property | `format(self) -> str` | format |  |
| `get_address_mode` | method | `get_address_mode(self) -> Literal['repeat', 'border', 'edge', 'mirror']` |  address mode |  |
| `get_channels` | method | `get_channels(self) -> int` |  channels |  |
| `get_filename` | method | `get_filename(self) -> str` |  filename |  |
| `get_filter_mode` | method | `get_filter_mode(self) -> Literal['nearest', 'linear']` |  filter mode |  |
| `get_format` | method | `get_format(self) -> str` |  format |  |
| `get_height` | method | `get_height(self) -> int` |  height |  |
| `get_mipmap_levels` | method | `get_mipmap_levels(self) -> int` |  mipmap levels |  |
| `get_width` | method | `get_width(self) -> int` |  width |  |
| `height` | property | `height(self) -> int` | height |  |
| `is_srgb` | property | `is_srgb(self) -> bool` | srgb |  |
| `mipmap_levels` | property | `mipmap_levels(self) -> int` | mipmap levels |  |
| `upload` | method | `upload(self, data: np.ndarray[Any, np.dtype[Any]] \| list \| tuple) -> None` |  upload |  |
| `width` | property | `width(self) -> int` | width |  |
| `__eq__` | method | `__eq__(self, arg0: RenderTexture2D) -> bool` | Python special method |  |
| `__init__` | method | `__init__(self, array: np.ndarray[Any, np.dtype[Any]] \| list \| tuple, format: str, mipmap_levels: int=1, filter_mode: Literal['nearest', 'linear']='linear', address_mode: Literal['repeat', 'border', 'edge', 'mirror']='repeat', srgb: bool=False) -> None<br>__init__(self, filename: str, mipmap_levels: int=1, filter_mode: Literal['nearest', 'linear']='linear', address_mode: Literal['repeat', 'border', 'edge', 'mirror']='repeat', srgb: bool=True) -> None` | Create texture from file. The srgb parameter only affects files in uint8 format; it should be true for color textures (diffuse, emission) and false for others (normal,... |  |

## `sapien.render.RenderTexturedLightComponent`

- Use: 
- Bases: `RenderSpotLightComponent`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `texture` | `RenderTexture2D` | texture |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_texture` | method | `get_texture(self) -> RenderTexture2D` |  texture |  |
| `set_texture` | method | `set_texture(self, texture: RenderTexture2D) -> None` |  texture |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.render.RenderVRDisplay`

- Use: SAPIEN  API 
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `root_pose` | `sapien.Pose` | root pose |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `fetch_poses` | method | `fetch_poses(self) -> None` | fetches poses of HMD and controllers |  |
| `get_controller_axis_state` | method | `get_controller_axis_state(self, id: int, axis: int) -> Annotated[list[float], FixedSize(2)]` |  controller axis state |  |
| `get_controller_button_pressed` | method | `get_controller_button_pressed(self, id: int) -> int` |  controller button pressed |  |
| `get_controller_button_touched` | method | `get_controller_button_touched(self, id: int) -> int` |  controller button touched |  |
| `get_controller_ids` | method | `get_controller_ids(self) -> list[int]` |  controller ids |  |
| `get_controller_pose` | method | `get_controller_pose(self, id: int) -> sapien.Pose` | Gets the local pose of a controller. It should be called immediately after fetch_poses |  |
| `get_hmd_pose` | method | `get_hmd_pose(self) -> sapien.Pose` | Gets the local pose of the head set. It should be called immediately after fetch_poses |  |
| `get_left_hand_root_pose` | method | `get_left_hand_root_pose(self) -> sapien.Pose` |  left hand root pose |  |
| `get_left_hand_skeletal_poses` | method | `get_left_hand_skeletal_poses(self) -> list[sapien.Pose]` |  left hand skeletal poses |  |
| `get_right_hand_root_pose` | method | `get_right_hand_root_pose(self) -> sapien.Pose` |  right hand root pose |  |
| `get_right_hand_skeletal_poses` | method | `get_right_hand_skeletal_poses(self) -> list[sapien.Pose]` |  right hand skeletal poses |  |
| `get_root_pose` | method | `get_root_pose(self) -> sapien.Pose` |  root pose |  |
| `render` | method | `render(self) -> None` |  render |  |
| `set_camera_parameters` | method | `set_camera_parameters(self, near: float, far: float) -> None` |  camera parameters |  |
| `set_root_pose` | method | `set_root_pose(self, pose: sapien.Pose) -> None` |  root pose |  |
| `set_scene` | method | `set_scene(self, scene: sapien.Scene) -> None` |  scene |  |
| `update_render` | method | `update_render(self) -> None` | update_render implicitly calls fetch_poses to make sure the HMD pose is up-to-date | GPU PhysX  CPU poseoffscreen  CUDA pose path |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |
| `_internal_scene` | property | `_internal_scene(self) -> sapien.internal_renderer.Scene` |  internal scene |  |

## `sapien.render.RenderWindow`

- Use: SAPIEN  API 
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `cursor` | `bool` | cursor |  |
| `denoiser` | `Literal['none', 'oidn', 'optix']` | denoiser |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `alt` | property | `alt(self) -> bool` | alt |  |
| `camera_mode` | property | `camera_mode(self) -> Literal['perspective', 'orthographic']` | camera mode |  |
| `ctrl` | property | `ctrl(self) -> bool` | ctrl |  |
| `display_picture_names` | property | `display_picture_names(self) -> list[str]` | Names for available display targets that can be displayed in the render function |  |
| `far` | property | `far(self) -> float` | far |  |
| `fovy` | property | `fovy(self) -> float` | fovy |  |
| `fps` | property | `fps(self) -> float` | fps |  |
| `get_camera_model_matrix` | method | `get_camera_model_matrix(self) -> np.ndarray[tuple[Literal[4], Literal[4]], np.dtype[np.float32]]` |  camera model matrix |  |
| `get_camera_pose` | method | `get_camera_pose(self) -> sapien.Pose` |  camera pose |  |
| `get_camera_position` | method | `get_camera_position(self) -> np.ndarray[Literal[3], np.dtype[np.float32]]` |  camera position |  |
| `get_camera_projection_matrix` | method | `get_camera_projection_matrix(self) -> np.ndarray[Any, np.dtype[np.float32]]` |  camera projection matrix |  |
| `get_camera_property_float` | method | `get_camera_property_float(self, key: str) -> float` |  camera property float |  |
| `get_camera_property_int` | method | `get_camera_property_int(self, key: str) -> int` |  camera property int |  |
| `get_camera_rotation` | method | `get_camera_rotation(self) -> np.ndarray[Literal[4], np.dtype[np.float32]]` |  camera rotation |  |
| `get_content_scale` | method | `get_content_scale(self) -> float` |  content scale |  |
| `get_picture` | method | `get_picture(self, name: str) -> np.ndarray[Any, np.dtype[Any]]` |  picture | GPU PhysX  CPU poseoffscreen  CUDA pose path |
| `get_picture_pixel` | method | `get_picture_pixel(self, name: str, x: int, y: int) -> np.ndarray[Any, np.dtype[Any]]` |  picture pixel |  |
| `get_picture_size` | method | `get_picture_size(self, name: str) -> Annotated[list[int], FixedSize(2)]` |  picture size |  |
| `hide` | method | `hide(self) -> None` |  hide |  |
| `key_down` | method | `key_down(self, key: str) -> bool` |  key down |  |
| `key_press` | method | `key_press(self, key: str) -> bool` |  key press |  |
| `mouse_click` | method | `mouse_click(self, key: int) -> bool` |  mouse click |  |
| `mouse_delta` | property | `mouse_delta(self) -> Annotated[list[float], FixedSize(2)]` | mouse delta |  |
| `mouse_down` | method | `mouse_down(self, key: int) -> bool` |  mouse down |  |
| `mouse_position` | property | `mouse_position(self) -> Annotated[list[float], FixedSize(2)]` | mouse position |  |
| `mouse_wheel_delta` | property | `mouse_wheel_delta(self) -> Annotated[list[float], FixedSize(2)]` | mouse wheel delta |  |
| `near` | property | `near(self) -> float` | near |  |
| `ortho_top` | property | `ortho_top(self) -> float` | ortho top |  |
| `render` | method | `render(self, target_name: str, ui_windows: list[sapien.internal_renderer.UIWidget]=[]) -> None` |  render |  |
| `resize` | method | `resize(self, width: int, height: int) -> None` |  resize |  |
| `set_camera_orthographic_parameters` | method | `set_camera_orthographic_parameters(self, near: float, far: float, top: float) -> None` |  camera orthographic parameters |  |
| `set_camera_parameters` | method | `set_camera_parameters(self, near: float, far: float, fovy: float) -> None` |  camera parameters |  |
| `set_camera_pose` | method | `set_camera_pose(self, pose: sapien.Pose) -> None` |  camera pose |  |
| `set_camera_position` | method | `set_camera_position(self, position: np.ndarray[Literal[3], np.dtype[np.float32]] \| list[float] \| tuple) -> None` |  camera position |  |
| `set_camera_property` | method | `set_camera_property(self, key: str, value: float) -> None<br>set_camera_property(self, key: str, value: int) -> None` |  camera property |  |
| `set_camera_rotation` | method | `set_camera_rotation(self, quat: np.ndarray[Literal[4], np.dtype[np.float32]] \| list[float] \| tuple) -> None` |  camera rotation |  |
| `set_camera_texture` | method | `set_camera_texture(self, name: str, texture: RenderTexture2D) -> None` |  camera texture |  |
| `set_camera_texture_array` | method | `set_camera_texture_array(self, name: str, textures: list[RenderTexture2D]) -> None` |  camera texture array |  |
| `set_content_scale` | method | `set_content_scale(self, scale: float) -> None` |  content scale |  |
| `set_drop_callback` | method | `set_drop_callback(self, callback: Callable[[list[str]], None]) -> None` |  drop callback |  |
| `set_focus_callback` | method | `set_focus_callback(self, callback: Callable[[int], None]) -> None` |  focus callback |  |
| `set_intrinsic_parameters` | method | `set_intrinsic_parameters(self, near: float, far: float, fx: float, fy: float, cx: float, cy: float, skew: float) -> None` |  intrinsic parameters |  |
| `set_scene` | method | `set_scene(self, scene: sapien.Scene) -> None` |  scene |  |
| `set_scenes` | method | `set_scenes(self, scenes: list[sapien.Scene], offsets: list[np.ndarray[Literal[3], np.dtype[np.float32]]]) -> None` |  scenes |  |
| `set_shader_dir` | method | `set_shader_dir(self, shader_dir: str) -> None` |  shader dir |  |
| `shift` | property | `shift(self) -> bool` | shift |  |
| `should_close` | property | `should_close(self) -> bool` | should close |  |
| `show` | method | `show(self) -> None` |  show |  |
| `size` | property | `size(self) -> Annotated[list[int], FixedSize(2)]` | size |  |
| `super` | property | `super(self) -> bool` | super |  |
| `unset_drop_callback` | method | `unset_drop_callback(self) -> None` |  unset drop callback |  |
| `unset_focus_callback` | method | `unset_focus_callback(self) -> None` |  unset focus callback |  |
| `update_render` | method | `update_render(self) -> None` | Equivalent to calling the update_render function for all added scene | GPU PhysX  CPU poseoffscreen  CUDA pose path |
| `__init__` | method | `__init__(self, width: int, height: int, shader_dir: str) -> None` | Python special method |  |
| `_internal_renderer` | property | `_internal_renderer(self) -> sapien.internal_renderer.Renderer` |  internal renderer |  |
| `_internal_scene` | property | `_internal_scene(self) -> sapien.internal_renderer.Scene` |  internal scene |  |

## `sapien.render.SapienRenderer`

- Use: SAPIEN API 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `__init__` | method | `__init__(self, device: sapien.Device \| None=None) -> None` | Python special method |  |
| `_internal_context` | property | `_internal_context(self) -> sapien.internal_renderer.Context` |  internal context |  |
