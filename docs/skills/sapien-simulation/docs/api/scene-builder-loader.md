# Scene / Builder / Loader API

Agent-facing high-level construction wrappers. Prefer these for ordinary Python code; direct component APIs are in `physx.md` and `render.md`.

Critical GPU-agent rule: assign Scene environment id (`scene.set_environment_id(...)` or `get_or_assign_environment_id()`) before adding bodies. Parse identical URDF once and reuse cached builder via `builder.set_scene(scene)` before each build. Add static terrain/height fields before `PhysxGpuSystem.gpu_init()`.

## Scene wrapper API

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien`
- Source files: `python/py_package/wrapper/scene.py`

## Class index

| Class | Bases | Use | Notes |
|---|---|---|---|
| `sapien.Scene` | `_Scene` | / wrapper  builder |  |
| `sapien.Widget` |  |  |  |

## `sapien.Scene`

- Use: / wrapper  builder
- Bases: `_Scene`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `environment_id` | `` | environment id |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `add_area_light_for_ray_tracing` | method | `add_area_light_for_ray_tracing(self, pose: sapien.Pose, color, half_width: float, half_height: float)` | / area light for ray tracing |  |
| `add_camera` | method | `add_camera(self, name, width: int, height: int, fovy: float, near: float, far: float) -> RenderCameraComponent` |  free camera entity/component |  |
| `add_directional_light` | method | `add_directional_light(self, direction, color, shadow=False, position=[0, 0, 0], shadow_scale=10.0, shadow_near=-10.0, shadow_far=10.0, shadow_map_size=2048)` | / directional light |  |
| `add_ground` | method | `add_ground(self, altitude, render=True, material=None, render_material=None, render_half_size=[10, 10])` |  actor |  |
| `add_heightfield` | method | `add_heightfield(self, height_field, row_scale: float, column_scale: float \| None=None, height_scale: float=1.0, pose=None, render=True, material=None, render_material=None, name='heightfield')` | Add static z-up height-field terrain with optional render mesh. | `height_field` is 2D int16-compatible; public coordinates map rows to +x, columns to +y, samples to +z; add before `gpu_init()` in GPU workflows. |
| `add_mounted_camera` | method | `add_mounted_camera(self, name, mount, pose, width, height, fovy, near, far) -> RenderCameraComponent` |  camera component  entity |  |
| `add_point_light` | method | `add_point_light(self, position, color, shadow=False, shadow_near=0.1, shadow_far=10.0, shadow_map_size=2048)` | / point light |  |
| `add_spot_light` | method | `add_spot_light(self, position, direction, inner_fov: float, outer_fov: float, color, shadow=False, shadow_near=0.1, shadow_far=10.0, shadow_map_size=2048)` | / spot light |  |
| `ambient_light` | property | `ambient_light(self)<br>ambient_light(self, color)` | ambient light |  |
| `create_actor_builder` | method | `create_actor_builder(self)` |  Scene  ActorBuilder |  |
| `create_articulation_builder` | method | `create_articulation_builder(self)` |  Scene  ArticulationBuilder |  |
| `create_connection` | method | `create_connection(self, body0: Optional[Union[sapien.Entity, sapien.physx.PhysxRigidBaseComponent]], pose0: sapien.Pose, body1: Union[sapien.Entity, sapien.physx.PhysxRigidBaseComponent], pose1: sapien.Pose)` |  connection |  |
| `create_drive` | method | `create_drive(self, body0: Optional[Union[sapien.Entity, sapien.physx.PhysxRigidBaseComponent]], pose0: sapien.Pose, body1: Union[sapien.Entity, sapien.physx.PhysxRigidBaseComponent], pose1: sapien.Pose)` |  drive |  |
| `create_gear` | method | `create_gear(self, body0: Optional[Union[sapien.Entity, sapien.physx.PhysxRigidBaseComponent]], pose0: sapien.Pose, body1: Union[sapien.Entity, sapien.physx.PhysxRigidBaseComponent], pose1: sapien.Pose)` |  gear |  |
| `create_physical_material` | method | `create_physical_material(self, static_friction: float, dynamic_friction: float, restitution: float)` |  physical material |  |
| `create_urdf_loader` | method | `create_urdf_loader(self)` |  Scene  URDFLoader |  |
| `create_viewer` | method | `create_viewer(self)` |  viewer |  |
| `get_all_actors` | method | `get_all_actors(self)` |  all actors |  |
| `get_all_articulations` | method | `get_all_articulations(self)` |  all articulations |  |
| `get_cameras` | method | `get_cameras(self)` |  cameras |  |
| `get_contacts` | method | `get_contacts(self)` |  contacts |  |
| `get_environment_id` | method | `get_environment_id(self) -> int \| None` | Return the already assigned PhysX GPU broadphase environment ID. Returns ``None`` if no environment ID has been assigned yet. This method has no side effects; use :met... |  |
| `get_mounted_cameras` | method | `get_mounted_cameras(self)` |  mounted cameras |  |
| `get_or_assign_environment_id` | method | `get_or_assign_environment_id(self) -> int` | Return this scene's environment ID, assigning a unique one if needed. |  |
| `get_timestep` | method | `get_timestep(self)` |  timestep |  |
| `remove_actor` | method | `remove_actor(self, actor)` |  actor |  |
| `remove_articulation` | method | `remove_articulation(self, articulation)` |  articulation |  |
| `remove_camera` | method | `remove_camera(self, camera)` |  camera |  |
| `remove_light` | method | `remove_light(self, light)` |  light |  |
| `render_id_to_visual_name` | property | `render_id_to_visual_name(self)` | render id to visual name |  |
| `set_ambient_light` | method | `set_ambient_light(self, color)` |  ambient light |  |
| `set_environment_id` | method | `set_environment_id(self, env_id: int, allow_duplicate: bool=False)` | Set the PhysX GPU broadphase environment ID for this scene. In GPU mode, all SAPIEN scenes share one PhysX scene. The environment ID is used by the GPU broadphase to a... |  PhysX body -1/0xffffffff  shared |
| `set_environment_map` | method | `set_environment_map(self, cubemap: str \| RenderCubemap)` |  environment map |  |
| `set_environment_map_from_files` | method | `set_environment_map_from_files(self, px: str, nx: str, py: str, ny: str, pz: str, nz: str)` |  environment map from files |  |
| `set_timestep` | method | `set_timestep(self, timestep)` |  |  |
| `step` | method | `step(self)` | / |  |
| `timestep` | property | `timestep(self)<br>timestep(self, timestep)` | timestep |  |
| `update_render` | method | `update_render(self)` |  CPU-pose GPU PhysX  | GPU PhysX  CPU poseoffscreen  CUDA pose path |
| `__init__` | method | `__init__(self, systems=None)` | Python special method |  |

## `sapien.Widget`

- Use: 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `__init__` | method | `__init__(self)` | Python special method |  |

## ActorBuilder API

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien`
- Source files: `python/py_package/wrapper/actor_builder.py`

## Functions

| API | Signature | Use | Notes |
|---|---|---|---|
| `sapien.wrapper.actor_builder.preprocess_mesh_file` | `preprocess_mesh_file(filename: str)` | Process input mesh file to a SAPIEN supported format Args: filename: input mesh file Returns: filename for the generated file or original filename |  |

## Class index

| Class | Bases | Use | Notes |
|---|---|---|---|
| `sapien.ActorBuilder` |  | /Actor  collision/visual  build |  |
| `sapien.wrapper.actor_builder.CollisionShapeRecord` |  | SAPIEN API  |  |
| `sapien.wrapper.actor_builder.VisualShapeRecord` |  | SAPIEN API  |  |

## `sapien.ActorBuilder`

- Use: /Actor  collision/visual  build
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `add_box_collision` | method | `add_box_collision(self, pose: sapien.Pose=sapien.Pose(), half_size: Vec3=(1, 1, 1), material: Union[sapien.physx.PhysxMaterial, None]=None, density: float=1000, patch_radius: float=0, min_patch_radius: float=0, is_trigger: bool=False)` | / box collision |  |
| `add_box_visual` | method | `add_box_visual(self, pose: sapien.Pose=sapien.Pose(), half_size: Vec3=(1, 1, 1), material: Union[sapien.render.RenderMaterial, None, Vec3]=None, name: str='')` | / box visual |  |
| `add_capsule_collision` | method | `add_capsule_collision(self, pose: sapien.Pose=sapien.Pose(), radius: float=1, half_length: float=1, material: Union[sapien.physx.PhysxMaterial, None]=None, density: float=1000, patch_radius: float=0, min_patch_radius: float=0, is_trigger: bool=False)` | / capsule collision |  |
| `add_capsule_visual` | method | `add_capsule_visual(self, pose: sapien.Pose=sapien.Pose(), radius: float=1, half_length: float=1, material: Union[sapien.render.RenderMaterial, None, Vec3]=None, name: str='')` | / capsule visual |  |
| `add_convex_collision_from_file` | method | `add_convex_collision_from_file(self, filename, pose: sapien.Pose=sapien.Pose(), scale: Vec3=(1, 1, 1), material: Union[sapien.physx.PhysxMaterial, None]=None, density: float=1000, patch_radius: float=0, min_patch_radius: float=0, is_trigger: bool=False)` | / convex collision from file |  |
| `add_cylinder_collision` | method | `add_cylinder_collision(self, pose: sapien.Pose=sapien.Pose(), radius: float=1, half_length: float=1, material: Union[sapien.physx.PhysxMaterial, None]=None, density: float=1000, patch_radius: float=0, min_patch_radius: float=0, is_trigger: bool=False)` | / cylinder collision |  |
| `add_cylinder_visual` | method | `add_cylinder_visual(self, pose: sapien.Pose=sapien.Pose(), radius: float=1, half_length: float=1, material: Union[sapien.render.RenderMaterial, None, Vec3]=None, name: str='')` | / cylinder visual |  |
| `add_multiple_convex_collisions_from_file` | method | `add_multiple_convex_collisions_from_file(self, filename, pose: sapien.Pose=sapien.Pose(), scale: Vec3=(1, 1, 1), material: Union[sapien.physx.PhysxMaterial, None]=None, density: float=1000, patch_radius: float=0, min_patch_radius: float=0, is_trigger: bool=False, decomposition: Literal['none', 'coacd']='none', decomposition_params=dict())` | / multiple convex collisions from file |  |
| `add_nonconvex_collision_from_file` | method | `add_nonconvex_collision_from_file(self, filename: str, pose: sapien.Pose=sapien.Pose(), scale: Vec3=(1, 1, 1), material: Union[sapien.physx.PhysxMaterial, None]=None, density: float=1000, patch_radius: float=0, min_patch_radius: float=0, is_trigger: bool=False, sdf_config: Optional[sapien.physx.PhysxSDFConfig]=None)` | / nonconvex collision from file |  |
| `add_plane_collision` | method | `add_plane_collision(self, pose: sapien.Pose=sapien.Pose(), material: Union[sapien.physx.PhysxMaterial, None]=None, patch_radius: float=0, min_patch_radius: float=0, is_trigger: bool=False)` | / plane collision |  |
| `add_plane_visual` | method | `add_plane_visual(self, pose: sapien.Pose=sapien.Pose(), scale: Vec3=(1, 1, 1), material: Union[sapien.render.RenderMaterial, None, Vec3]=None, name: str='')` | / plane visual |  |
| `add_sphere_collision` | method | `add_sphere_collision(self, pose: sapien.Pose=sapien.Pose(), radius: float=1, material: Union[sapien.physx.PhysxMaterial, None]=None, density: float=1000, patch_radius: float=0, min_patch_radius: float=0, is_trigger: bool=False)` | / sphere collision |  |
| `add_sphere_visual` | method | `add_sphere_visual(self, pose: sapien.Pose=sapien.Pose(), radius: float=1, material: Union[sapien.render.RenderMaterial, None, Vec3]=None, name: str='')` | / sphere visual |  |
| `add_visual_from_file` | method | `add_visual_from_file(self, filename: str, pose: sapien.Pose=sapien.Pose(), scale: Vec3=(1, 1, 1), material: Union[sapien.render.RenderMaterial, None, Vec3]=None, name: str='')` | / visual from file |  |
| `build` | method | `build(self, name=None)` |  scene |  |
| `build_entity` | method | `build_entity(self)` |  entity |  |
| `build_kinematic` | method | `build_kinematic(self, name='')` |  kinematic |  |
| `build_physx_component` | method | `build_physx_component(self, link_parent=None)` |  physx component |  |
| `build_render_component` | method | `build_render_component(self)` |  render component |  |
| `build_static` | method | `build_static(self, name='')` |  static |  |
| `set_initial_pose` | method | `set_initial_pose(self, pose)` |  initial pose |  |
| `set_mass_and_inertia` | method | `set_mass_and_inertia(self, mass, cmass_local_pose, inertia)` |  mass and inertia |  |
| `set_name` | method | `set_name(self, name)` |  name |  |
| `set_physx_body_type` | method | `set_physx_body_type(self, type)` |  physx body type |  |
| `set_scene` | method | `set_scene(self, scene: sapien.Scene)` |  scene |  |
| `__init__` | method | `__init__(self)` | Python special method |  |

## `sapien.wrapper.actor_builder.CollisionShapeRecord`

- Use: SAPIEN API 
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `decomposition` | `str` | decomposition |  |
| `decomposition_params` | `Union[Dict[str, Any], None]` | decomposition params |  |
| `density` | `float` | density |  |
| `filename` | `str` | filename |  |
| `is_trigger` | `bool` | trigger |  |
| `length` | `float` | length |  |
| `material` | `Union[sapien.physx.PhysxMaterial, None]` | material |  |
| `min_patch_radius` | `float` | min patch radius |  |
| `patch_radius` | `float` | patch radius |  |
| `pose` | `sapien.Pose` | pose |  |
| `radius` | `float` | radius |  |
| `scale` | `Tuple` | scale |  |
| `sdf_config` | `Optional[sapien.physx.PhysxSDFConfig]` | sdf config |  |
| `type` | `Literal['convex_mesh', 'multiple_convex_meshes', 'nonconvex_mesh', 'plane', 'box', 'capsule', 'sphere', 'cylinder']` | type |  |

## `sapien.wrapper.actor_builder.VisualShapeRecord`

- Use: SAPIEN API 
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `filename` | `str` | filename |  |
| `length` | `float` | length |  |
| `material` | `Union[sapien.render.RenderMaterial, None]` | material |  |
| `name` | `str` | name |  |
| `pose` | `sapien.Pose` | pose |  |
| `radius` | `float` | radius |  |
| `scale` | `tuple` | scale |  |
| `type` | `Literal['file', 'plane', 'box', 'capsule', 'sphere', 'cylinder']` | type |  |

## ArticulationBuilder API

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien.wrapper.articulation_builder`
- Source files: `python/py_package/wrapper/articulation_builder.py`

## Class index

| Class | Bases | Use | Notes |
|---|---|---|---|
| `sapien.ArticulationBuilder` |  |  articulation  LinkBuilder  build |  |
| `sapien.wrapper.articulation_builder.JointRecord` |  | SAPIEN API  |  |
| `sapien.wrapper.articulation_builder.LinkBuilder` | `ActorBuilder` | ArticulationBuilder  link  ActorBuilder |  |
| `sapien.wrapper.articulation_builder.MimicJointRecord` |  | SAPIEN API  |  |

## `sapien.ArticulationBuilder`

- Use:  articulation  LinkBuilder  build
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `build` | method | `build(self, fix_root_link=None, build_mimic_joints=True) -> PhysxArticulation` |  scene |  |
| `build_entities` | method | `build_entities(self, fix_root_link=None) -> List[Entity]` |  entities |  |
| `create_link_builder` | method | `create_link_builder(self, parent: LinkBuilder=None)` |  link builder |  |
| `set_initial_pose` | method | `set_initial_pose(self, pose)` |  initial pose |  |
| `set_scene` | method | `set_scene(self, scene: Scene)` |  scene |  |
| `__init__` | method | `__init__(self)` | Python special method |  |

## `sapien.wrapper.articulation_builder.JointRecord`

- Use: SAPIEN API 
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `armature` | `Union[NDArray[np.float32], float]` | armature |  |
| `damping` | `float` | damping |  |
| `effort_limit` | `Optional[float]` | effort limit |  |
| `friction` | `float` | friction |  |
| `joint_type` | `str` | joint type |  |
| `limits` | `Tuple[float, float]` | limits |  |
| `name` | `str` | name |  |
| `pose_in_child` | `Pose` | pose in child |  |
| `pose_in_parent` | `Pose` | pose in parent |  |

## `sapien.wrapper.articulation_builder.LinkBuilder`

- Use: ArticulationBuilder  link  ActorBuilder
- Bases: `ActorBuilder`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `set_joint_name` | method | `set_joint_name(self, name: str)` |  joint name |  |
| `set_joint_properties` | method | `set_joint_properties(self, type: str, limits: Tuple[float, float], pose_in_parent: Pose, pose_in_child: Pose, friction: float=0, damping: float=0, effort_limit: Optional[float]=None)` |  joint properties |  |
| `__init__` | method | `__init__(self, index: int, parent)` | Python special method |  |
| `_check` | method | `_check(self)` |   check |  |

## `sapien.wrapper.articulation_builder.MimicJointRecord`

- Use: SAPIEN API 
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `joint` | `str` | joint |  |
| `mimic` | `str` | mimic |  |
| `multiplier` | `float` | multiplier |  |
| `offset` | `float` | offset |  |

## URDFLoader API

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien.wrapper.urdf_loader`
- Source files: `python/py_package/wrapper/urdf_loader.py`
- Geometry toggles: set `loader.load_visuals = False` to skip render shapes and render-system requirements; set `loader.load_collisions = False` to skip collision shapes while preserving topology, joints, and inertial data for kinematics-only or IK-only workflows.

## Class index

| Class | Bases | Use | Notes |
|---|---|---|---|
| `sapien.wrapper.urdf_loader.URDFLoader` |  | URDF/SRDF  ArticulationBuilder  |  |

## `sapien.wrapper.urdf_loader.URDFLoader`

- Use: URDF/SRDF  ArticulationBuilder 
- Bases: `-`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `load_visuals` | `bool` | Whether URDF visual records create render shapes. | Default `True`; set `False` for physics/kinematics-only workflows or when no render system exists. |
| `load_collisions` | `bool` | Whether URDF collision records create collision shapes. | Default `True`; set `False` for kinematics-only or IK-only workflows that only need topology, joints, and inertial data. |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `load` | method | `load(self, urdf_file: str, srdf_file=None, package_dir=None) -> PhysxArticulation` | Load the urdf_file to a scene. Scene variable must be set before calling this method. Args: urdf_file: filename for URDL file srdf_file: SRDF for urdf_file. If srdf_fi... |  |
| `load_file_as_articulation_builder` | method | `load_file_as_articulation_builder(self, urdf_file, srdf_file=None, package_dir=None) -> ArticulationBuilder` |  file as articulation builder |  |
| `load_multiple` | method | `load_multiple(self, urdf_file: str, srdf_file=None, package_dir=None)` | Multiple Loading means it can load either Articulation or Actor(Entity) here. When the loaded asset is an Actor, load() just retures empty list. Through this API, you... |  |
| `parse` | method | `parse(self, urdf_file, srdf_file=None, package_dir=None) -> Tuple[List[ArticulationBuilder], List[ActorBuilder], List[dict]]` |  builder/ |  |
| `parse_srdf` | method | `parse_srdf(self, srdf_string: str)` |  parse srdf |  |
| `set_density` | method | `set_density(self, density)` |  density |  |
| `set_link_density` | method | `set_link_density(self, link_name, density)` |  link density |  |
| `set_link_material` | method | `set_link_material(self, link_name, static_friction, dynamic_friction, restitution)` |  link material |  |
| `set_link_min_patch_radius` | method | `set_link_min_patch_radius(self, link_name, min_patch_radius)` |  link min patch radius |  |
| `set_link_patch_radius` | method | `set_link_patch_radius(self, link_name, patch_radius)` |  link patch radius |  |
| `set_material` | method | `set_material(self, static_friction, dynamic_friction, restitution)` |  material |  |
| `set_min_patch_radius` | method | `set_min_patch_radius(self, min_patch_radius)` |  min patch radius |  |
| `set_patch_radius` | method | `set_patch_radius(self, patch_radius)` |  patch radius |  |
| `set_scene` | method | `set_scene(self, scene: Scene)` |  scene |  |
| `__init__` | method | `__init__(self)` | Python special method |  |
| `_config_link_builder` | method | `_config_link_builder(self, link: Link, link_builder: ActorBuilder)` |   config link builder |  |
| `_get_density` | method | `_get_density(self, link_name, index)` |   get density |  |
| `_get_material` | method | `_get_material(self, link_name, index)` |   get material |  |
| `_get_min_patch_radius` | method | `_get_min_patch_radius(self, link_name, index)` |   get min patch radius |  |
| `_get_patch_radius` | method | `_get_patch_radius(self, link_name, index)` |   get patch radius |  |
| `_get_sdf_config` | staticmethod | `_get_sdf_config(collision: Collision)` |   get sdf config |  |
| `_parse_actor` | method | `_parse_actor(self, link_name: str)` |   parse actor |  |
| `_parse_articulation` | method | `_parse_articulation(self, root, fix_base: bool)` |   parse articulation |  |
| `_parse_cameras` | method | `_parse_cameras(self, extra)` |   parse cameras |  |
| `_parse_urdf` | method | `_parse_urdf(self, urdf_string: str) -> Tuple[List[ArticulationBuilder], List[ActorBuilder], List[dict]]` |   parse urdf |  |
| `_pose_from_origin` | staticmethod | `_pose_from_origin(origin, scale)` |   pose from origin |  |

## PinocchioModel API

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien.wrapper.pinocchio_model`
- Source files: `python/py_package/wrapper/pinocchio_model.py`

## Class index

| Class | Bases | Use | Notes |
|---|---|---|---|
| `sapien.PinocchioModel` |  [try] | //IK  | try |

## `sapien.PinocchioModel`

- Use: //IK 
- Bases: `-`
- Context: `try`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `compute_coriolis_matrix` | method | `compute_coriolis_matrix(self, qpos, qvel)` |  coriolis matrix |  |
| `compute_forward_dynamics` | method | `compute_forward_dynamics(self, qpos, qvel, qf)` |  forward dynamics |  |
| `compute_forward_kinematics` | method | `compute_forward_kinematics(self, qpos)` | Compute and cache forward kinematics. After computation, use get_link_pose to retrieve the computed pose for a specific link. |  |
| `compute_full_jacobian` | method | `compute_full_jacobian(self, qpos)` | Compute and cache Jacobian for all links |  |
| `compute_generalized_mass_matrix` | method | `compute_generalized_mass_matrix(self, qpos)` |  generalized mass matrix |  |
| `compute_inverse_dynamics` | method | `compute_inverse_dynamics(self, qpos, qvel, qacc)` |  inverse dynamics |  |
| `compute_inverse_kinematics` | method | `compute_inverse_kinematics(self, link_index, pose, initial_qpos=None, active_qmask=None, eps=0.0001, max_iterations=1000, dt=0.1, damp=1e-06)` | Compute inverse kinematics with CLIK algorithm. Details see https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/master/doxygen-html/md_doc_b-examples_i-inverse-kin... |  |
| `compute_single_link_local_jacobian` | method | `compute_single_link_local_jacobian(self, qpos, index)` | Compute the link(body) Jacobian for a single link. It is faster than compute_full_jacobian followed by get_link_jacobian |  |
| `get_link_jacobian` | method | `get_link_jacobian(self, index, local=False)` | Given link index, get the Jacobian. Must be called after compute_full_jacobian. Args: link_index: index of the link local: True for world(spatial) frame; False for lin... |  |
| `get_link_pose` | method | `get_link_pose(self, index)` | Given link index, get link pose (in articulation base frame) from forward kinematics. Must be called after compute_forward_kinematics. |  |
| `get_random_qpos` | method | `get_random_qpos(self)` |  random qpos |  |
| `q_p2s` | method | `q_p2s(self, qint)` |  q p2s |  |
| `q_s2p` | method | `q_s2p(self, qext)` |  q s2p |  |
| `set_joint_order` | method | `set_joint_order(self, names)` |  joint order |  |
| `set_link_order` | method | `set_link_order(self, names)` |  link order |  |
| `__init__` | method | `__init__(self, urdf_string, gravity)` | Python special method |  |

## Utils re-exports

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien.utils`
- Source files: `python/py_package/utils/__init__.py`

## Viewer API

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien.utils.viewer.viewer`
- Source files: `python/py_package/utils/viewer/viewer.py`

## Class index

| Class | Bases | Use | Notes |
|---|---|---|---|
| `sapien.utils.Viewer` |  |  viewer |  |

## `sapien.utils.Viewer`

- Use:  viewer
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `add_bounding_box` | method | `add_bounding_box(self, pose, half_size, color)` | / bounding box |  |
| `cameras` | property | `cameras(self)` | cameras |  |
| `clear_scene` | method | `clear_scene(self)` |  clear scene |  |
| `close` | method | `close(self)` |  close |  |
| `closed` | property | `closed(self)` | closed |  |
| `control_window` | property | `control_window(self) -> ControlWindow` | control window |  |
| `draw_aabb` | method | `draw_aabb(self, lower, upper, color)` |  draw aabb |  |
| `drop` | method | `drop(self, files)` |  drop |  |
| `focus_camera` | method | `focus_camera(self, camera)` |  focus camera |  |
| `focus_change` | method | `focus_change(self, focused)` |  focus change |  |
| `focus_entity` | method | `focus_entity(self, entity)` |  focus entity |  |
| `get_entity_viewer_pose` | method | `get_entity_viewer_pose(self, entity)` |  entity viewer pose |  |
| `init_plugins` | method | `init_plugins(self, plugins)` |  init plugins |  |
| `loop` | method | `loop(self, physx_steps=0)` | A convenience method for opening a temporary viewer for a scene. Simply call scene.create_viewer().loop() |  |
| `notify_render_update` | method | `notify_render_update(self)` | notify the viewer that the camera is moved |  |
| `register_click_handler` | method | `register_click_handler(self, handler)` |  register click handler |  |
| `remove_bounding_box` | method | `remove_bounding_box(self, box)` |  bounding box |  |
| `render` | method | `render(self)` |  render |  |
| `render_scene` | property | `render_scene(self)` | render scene |  |
| `reset_notifications` | method | `reset_notifications(self)` |  reset notifications |  |
| `resolution` | property | `resolution(self)<br>resolution(self, res)` | resolution |  |
| `scene` | property | `scene(self) -> sapien.Scene` | scene |  |
| `select_entity` | method | `select_entity(self, entity: Entity)` |  select entity |  |
| `selected_entity_visibility` | property | `selected_entity_visibility(self)<br>selected_entity_visibility(self, v)` | selected entity visibility |  |
| `set_camera_pose` | method | `set_camera_pose(self, pose)` |  camera pose |  |
| `set_camera_rpy` | method | `set_camera_rpy(self, r, p, y)` |  camera rpy |  |
| `set_camera_xyz` | method | `set_camera_xyz(self, x, y, z)` |  camera xyz |  |
| `set_scene` | method | `set_scene(self, scene: Scene)` |  scene |  |
| `set_scenes` | method | `set_scenes(self, scenes, offsets=None)` |  scenes |  |
| `update_aabb` | method | `update_aabb(self, aabb, lower, upper)` |  update aabb |  |
| `update_bounding_box` | method | `update_bounding_box(self, box, pose, half_size)` |  update bounding box |  |
| `__init__` | method | `__init__(self, renderer: SapienRenderer=None, shader_dir='', resolutions=(1920, 1080), plugins=[PathWindow(), ContactWindow(), SettingWindow(), TransformWindow(), RenderOptionsWindow(), ControlWindow(), SceneWindow(), EntityWindow(), ArticulationWindow()])` | Python special method |  |


## Compatibility wrappers (`Engine`, `SapienRenderer`)

| API | Signature/member | Use | Notes |
|---|---|---|---|
| `sapien.Engine` | `Engine(**args)` | deprecated compatibility engine wrapper | Prefer `sapien.Scene()` directly. |
| `sapien.Engine.set_renderer` | `set_renderer(renderer)` | stores renderer on wrapper | Deprecated path. |
| `sapien.Engine.create_physical_material` | `create_physical_material(static_friction, dynamic_friction, restitution)` | create `sapien.physx.PhysxMaterial` | Use `sapien.physx.PhysxMaterial` or `scene.create_physical_material`. |
| `sapien.Engine.create_scene` | `create_scene(config=SceneConfig())` | set global scene config then return `sapien.Scene()` | Deprecated path; config must be set before system creation. |
| `sapien.SapienRenderer` | `SapienRenderer(**args)` | deprecated renderer wrapper | Rendering now uses `sapien.render.RenderSystem`/`sapien.render` config. |
| `sapien.SapienRenderer.create_material` | `create_material()` | create `sapien.render.RenderMaterial` | Prefer `sapien.render.RenderMaterial()`. |

## Viewer plugin API

| API | Signature/member | Use | Notes |
|---|---|---|---|
| `sapien.utils.viewer.Plugin` | `init(v)`, `before_render()`, `after_render()`, `close()` | base class for Viewer plugins | Implement hooks when extending viewer UI/debug tools. |
| `sapien.utils.viewer.Plugin.get_ui_windows` | `get_ui_windows()` | return internal_renderer UI windows | Viewer consumes returned widgets. |
| `sapien.utils.viewer.Plugin.notify_scene_change` | `notify_scene_change()` | scene-change hook | no-op default. |
| `sapien.utils.viewer.Plugin.notify_selected_entity_change` | `notify_selected_entity_change()` | selected-entity hook | no-op default. |
| `sapien.utils.viewer.Plugin.notify_window_focus_change` | `notify_window_focus_change(focused)` | window focus hook | no-op default. |
| `sapien.utils.viewer.Plugin.clear_scene` | `clear_scene()` | cleanup hook | no-op default. |
