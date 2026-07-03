# Internal renderer / UI API (`sapien.internal_renderer`)

Agent-facing compact API table. Source of truth is checked-in `.pyi`/wrapper source; verify pybind/C++ when behavior matters.

- Preferred import prefix: `sapien.internal_renderer`
- Source files: `python/py_package/pysapien/internal_renderer.pyi`
- Notes: Low-level renderer and ImGui widgets used by viewer/tools; prefer `sapien.render` for simulation code unless extending viewer/UI.

## Class index

| Class | Bases | Use | Notes |
|---|---|---|---|
| `sapien.internal_renderer.Context` |  | SAPIEN API  |  |
| `sapien.internal_renderer.Cubemap` |  | SAPIEN API  |  |
| `sapien.internal_renderer.LineSet` | `PrimitiveSet` | SAPIEN API  |  |
| `sapien.internal_renderer.LineSetObject` | `Node` | SAPIEN API  |  |
| `sapien.internal_renderer.Material` |  | SAPIEN API  |  |
| `sapien.internal_renderer.Mesh` |  | SAPIEN API  |  |
| `sapien.internal_renderer.Model` |  | SAPIEN API  |  |
| `sapien.internal_renderer.Node` |  | SAPIEN API  |  |
| `sapien.internal_renderer.Object` | `Node` | SAPIEN API  |  |
| `sapien.internal_renderer.PointSet` | `PrimitiveSet` | SAPIEN API  |  |
| `sapien.internal_renderer.PointSetObject` | `Node` | SAPIEN API  |  |
| `sapien.internal_renderer.PrimitiveSet` |  | SAPIEN API  |  |
| `sapien.internal_renderer.Renderer` |  | SAPIEN  API  |  |
| `sapien.internal_renderer.Scene` |  | / wrapper  builder |  |
| `sapien.internal_renderer.Shape` |  | SAPIEN API  |  |
| `sapien.internal_renderer.Texture` |  | SAPIEN API  |  |
| `sapien.internal_renderer.UIButton` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UICheckbox` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIConditional` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIDisplayText` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIDummy` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIDuration` |  | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIFileChooser` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIGizmo` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputFloat` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputFloat2` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputFloat3` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputFloat4` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputInt` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputInt2` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputInt3` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputInt4` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputText` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIInputTextMultiline` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIKeyframe` |  | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIKeyframeEditor` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIOptions` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIPicture` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIPopup` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UISameLine` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UISection` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UISelectable` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UISliderAngle` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UISliderFloat` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UITreeNode` | `UIWidget` | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIWidget` |  | internal_renderer ImGui UI widget |  |
| `sapien.internal_renderer.UIWindow` | `UIWidget` | internal_renderer ImGui UI widget |  |

## `sapien.internal_renderer.Context`

- Use: SAPIEN API 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `create_box_mesh` | method | `create_box_mesh(self) -> Mesh` |  box mesh |  |
| `create_brdf_lut` | method | `create_brdf_lut(self, size: int=128) -> Texture` | Generate BRDF LUT texture, see https://learnopengl.com/PBR/IBL/Specular-IBL |  |
| `create_capsule_mesh` | method | `create_capsule_mesh(self, radius: float, half_length: float, segments: int=32, half_rings: int=8) -> Mesh` |  capsule mesh |  |
| `create_cone_mesh` | method | `create_cone_mesh(self, segments: int=32) -> Mesh` |  cone mesh |  |
| `create_cubemap_from_files` | method | `create_cubemap_from_files(self, filenames: Annotated[list[str], FixedSize(6)], mipmap_levels: int) -> Cubemap` | Load cube map, its mipmaps are generated based on roughness, details see https://learnopengl.com/PBR/IBL/Specular-IBL |  |
| `create_cylinder_mesh` | method | `create_cylinder_mesh(self, segments: int=32) -> Mesh` |  cylinder mesh |  |
| `create_line_set` | method | `create_line_set(self, vertices: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple, colors: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> PointSet` |  line set |  |
| `create_material` | method | `create_material(self, emission: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple, base_color: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple, specular: float, roughness: float, metallic: float, transmission: float=0.0, ior: float=1.0099999904632568) -> Material` |  material |  |
| `create_mesh_from_array` | method | `create_mesh_from_array(self, vertices: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple, indices: np.ndarray[np.uint32], normals: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple=..., uvs: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple=...) -> Mesh` |  mesh from array |  |
| `create_model` | method | `create_model(self, meshes: list[Mesh], materials: list[Material]) -> Model` |  model |  |
| `create_model_from_file` | method | `create_model_from_file(self, filename: str) -> Model` |  model from file |  |
| `create_point_set` | method | `create_point_set(self, vertices: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple, colors: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> LineSet` |  point set |  |
| `create_texture_from_file` | method | `create_texture_from_file(self, filename: str, mipmap_levels: int, filter: str='linear', address_mode: str='repeat') -> Texture` |  texture from file |  |
| `create_uvsphere_mesh` | method | `create_uvsphere_mesh(self, segments: int=32, half_rings: int=16) -> Mesh` |  uvsphere mesh |  |

## `sapien.internal_renderer.Cubemap`

- Use: SAPIEN API 
- Bases: `-`

## `sapien.internal_renderer.LineSet`

- Use: SAPIEN API 
- Bases: `PrimitiveSet`

## `sapien.internal_renderer.LineSetObject`

- Use: SAPIEN API 
- Bases: `Node`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `line_width` | `float` | line width |  |

## `sapien.internal_renderer.Material`

- Use: SAPIEN API 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `set_base_color` | method | `set_base_color(self, rgba: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> None` |  base color |  |
| `set_emission` | method | `set_emission(self, emission: float) -> None` |  emission |  |
| `set_metallic` | method | `set_metallic(self, metallic: float) -> None` |  metallic |  |
| `set_roughness` | method | `set_roughness(self, roughness: float) -> None` |  roughness |  |
| `set_specular` | method | `set_specular(self, specular: float) -> None` |  specular |  |
| `set_textures` | method | `set_textures(self, base_color: Texture \| None=None, roughness: Texture \| None=None, normal: Texture \| None=None, metallic: Texture \| None=None, emission: Texture \| None=None, transmission: Texture \| None=None) -> None` |  textures |  |
| `set_transmission` | method | `set_transmission(self, transmission: float) -> None` |  transmission |  |

## `sapien.internal_renderer.Mesh`

- Use: SAPIEN API 
- Bases: `-`

## `sapien.internal_renderer.Model`

- Use: SAPIEN API 
- Bases: `-`

## `sapien.internal_renderer.Node`

- Use: SAPIEN API 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `children` | property | `children(self) -> list[Node]` | children |  |
| `position` | property | `position(self) -> np.ndarray[Any, np.dtype[np.float32]]` | position |  |
| `rotation` | property | `rotation(self) -> np.ndarray[Any, np.dtype[np.float32]]` | rotation |  |
| `scale` | property | `scale(self) -> np.ndarray[Any, np.dtype[np.float32]]` | scale |  |
| `set_position` | method | `set_position(self, position: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> None` |  position |  |
| `set_rotation` | method | `set_rotation(self, quat: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> None` |  rotation |  |
| `set_scale` | method | `set_scale(self, scale: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> None` |  scale |  |

## `sapien.internal_renderer.Object`

- Use: SAPIEN API 
- Bases: `Node`

### Attributes/properties declared as fields

| Member | Type | Use | Notes |
|---|---|---|---|
| `cast_shadow` | `bool` | cast shadow |  |
| `shading_mode` | `int` | shading mode |  |
| `transparency` | `float` | transparency |  |

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_segmentation` | method | `get_segmentation(self) -> np.ndarray[np.uint32]` |  segmentation |  |
| `model` | property | `model(self) -> Model` | model |  |
| `set_segmentation` | method | `set_segmentation(self, arg0: np.ndarray[np.uint32]) -> None` |  segmentation |  |

## `sapien.internal_renderer.PointSet`

- Use: SAPIEN API 
- Bases: `PrimitiveSet`

## `sapien.internal_renderer.PointSetObject`

- Use: SAPIEN API 
- Bases: `Node`

## `sapien.internal_renderer.PrimitiveSet`

- Use: SAPIEN API 
- Bases: `-`

## `sapien.internal_renderer.Renderer`

- Use: SAPIEN  API 
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `set_custom_cubemap` | method | `set_custom_cubemap(self, name: str, texture: Cubemap) -> None` |  custom cubemap |  |
| `set_custom_property` | method | `set_custom_property(self, name: str, value: float) -> None<br>set_custom_property(self, name: str, value: int) -> None` |  custom property |  |
| `set_custom_texture` | method | `set_custom_texture(self, name: str, texture: Texture) -> None` |  custom texture |  |

## `sapien.internal_renderer.Scene`

- Use: / wrapper  builder
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `add_line_set` | method | `add_line_set(self, line_set: PointSet, parent: Node \| None=None) -> LineSetObject` | / line set |  |
| `add_node` | method | `add_node(self, parent: Node \| None=None) -> Node` | / node |  |
| `add_object` | method | `add_object(self, model: Model, parent: Node \| None=None) -> Object` | / object |  |
| `add_point_set` | method | `add_point_set(self, point_set: LineSet, parent: Node \| None=None) -> PointSetObject` | / point set |  |
| `force_rebuild` | method | `force_rebuild(self) -> None` |  force rebuild |  |
| `force_update` | method | `force_update(self) -> None` |  force update |  |
| `remove_node` | method | `remove_node(self, node: Node) -> None` |  node |  |
| `set_ambient_light` | method | `set_ambient_light(self, arg0: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> None` |  ambient light |  |
| `set_cubemap` | method | `set_cubemap(self, arg0: Cubemap) -> None` |  cubemap |  |

## `sapien.internal_renderer.Shape`

- Use: SAPIEN API 
- Bases: `-`

## `sapien.internal_renderer.Texture`

- Use: SAPIEN API 
- Bases: `-`

## `sapien.internal_renderer.UIButton`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Callback` | method | `Callback(self, func: Callable[[UIButton], None]) -> UIButton` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIButton` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIButton` |  Label |  |
| `Width` | method | `Width(self, width: float) -> UIButton` |  Width |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UICheckbox`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UICheckbox<br>Bind(self, arg0: Any, arg1: int) -> UICheckbox` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UICheckbox], None]) -> UICheckbox` |  Callback |  |
| `Checked` | method | `Checked(self, checked: bool) -> UICheckbox` |  Checked |  |
| `Id` | method | `Id(self, id: str) -> UICheckbox` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UICheckbox` |  Label |  |
| `checked` | property | `checked(self) -> bool` | checked |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIConditional`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIConditional<br>Bind(self, arg0: Callable[[], bool]) -> UIConditional` |  Bind |  |
| `append` | method | `append(self, *args) -> UIConditional` |  append |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIDisplayText`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIDisplayText<br>Bind(self, arg0: Callable[[], str]) -> UIDisplayText` |  Bind |  |
| `Text` | method | `Text(self, text: str) -> UIDisplayText` |  Text |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIDummy`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Height` | method | `Height(self, arg0: float) -> UIDummy` |  Height |  |
| `Width` | method | `Width(self, arg0: float) -> UIDummy` |  Width |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIDuration`

- Use: internal_renderer ImGui UI widget
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `keyframe0` | method | `keyframe0(self) -> UIKeyframe` |  keyframe0 |  |
| `keyframe1` | method | `keyframe1(self) -> UIKeyframe` |  keyframe1 |  |
| `name` | method | `name(self) -> str` |  name |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIFileChooser`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Callback` | method | `Callback(self, func: Callable[[UIFileChooser, str, str], None]) -> UIFileChooser` |  Callback |  |
| `Filter` | method | `Filter(self, filter: str) -> UIFileChooser` |  Filter |  |
| `Id` | method | `Id(self, id: str) -> UIFileChooser` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIFileChooser` |  Label |  |
| `Path` | method | `Path(self, path: str) -> UIFileChooser` |  Path |  |
| `Title` | method | `Title(self, title: str) -> UIFileChooser` |  Title |  |
| `close` | method | `close(self) -> None` |  close |  |
| `open` | method | `open(self) -> None` |  open |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIGizmo`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIGizmo` |  Bind |  |
| `CameraMatrices` | method | `CameraMatrices(self, arg0: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple, arg1: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> None` |  CameraMatrices |  |
| `Matrix` | method | `Matrix(self, matrix: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> UIGizmo` |  Matrix |  |
| `matrix` | property | `matrix(self) -> np.ndarray[Any, np.dtype[np.float32]]` | matrix |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputFloat`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIInputFloat` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UIInputFloat], None]) -> UIInputFloat` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputFloat` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputFloat` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputFloat` |  ReadOnly |  |
| `Value` | method | `Value(self, value: float) -> UIInputFloat` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UIInputFloat` |  WidthRatio |  |
| `value` | property | `value(self) -> float` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputFloat2`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIInputFloat2` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UIInputFloat2], None]) -> UIInputFloat2` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputFloat2` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputFloat2` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputFloat2` |  ReadOnly |  |
| `Value` | method | `Value(self, value: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> UIInputFloat2` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UIInputFloat2` |  WidthRatio |  |
| `value` | property | `value(self) -> np.ndarray[Any, np.dtype[np.float32]]` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputFloat3`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIInputFloat3` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UIInputFloat3], None]) -> UIInputFloat3` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputFloat3` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputFloat3` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputFloat3` |  ReadOnly |  |
| `Value` | method | `Value(self, value: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> UIInputFloat3` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UIInputFloat3` |  WidthRatio |  |
| `value` | property | `value(self) -> np.ndarray[Any, np.dtype[np.float32]]` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputFloat4`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIInputFloat4` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UIInputFloat4], None]) -> UIInputFloat4` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputFloat4` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputFloat4` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputFloat4` |  ReadOnly |  |
| `Value` | method | `Value(self, value: np.ndarray[Any, np.dtype[np.float32]] \| list \| tuple) -> UIInputFloat4` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UIInputFloat4` |  WidthRatio |  |
| `value` | property | `value(self) -> np.ndarray[Any, np.dtype[np.float32]]` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputInt`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIInputInt` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UIInputInt], None]) -> UIInputInt` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputInt` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputInt` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputInt` |  ReadOnly |  |
| `Value` | method | `Value(self, value: int) -> UIInputInt` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UIInputInt` |  WidthRatio |  |
| `value` | property | `value(self) -> int` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputInt2`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIInputInt2` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UIInputInt2], None]) -> UIInputInt2` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputInt2` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputInt2` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputInt2` |  ReadOnly |  |
| `Value` | method | `Value(self, value: np.ndarray[Any, np.dtype[np.int32]] \| list \| tuple) -> UIInputInt2` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UIInputInt2` |  WidthRatio |  |
| `value` | property | `value(self) -> np.ndarray[Any, np.dtype[np.int32]]` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputInt3`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIInputInt3` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UIInputInt3], None]) -> UIInputInt3` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputInt3` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputInt3` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputInt3` |  ReadOnly |  |
| `Value` | method | `Value(self, value: np.ndarray[Any, np.dtype[np.int32]] \| list \| tuple) -> UIInputInt3` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UIInputInt3` |  WidthRatio |  |
| `value` | property | `value(self) -> np.ndarray[Any, np.dtype[np.int32]]` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputInt4`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UIInputInt4` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UIInputInt4], None]) -> UIInputInt4` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputInt4` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputInt4` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputInt4` |  ReadOnly |  |
| `Value` | method | `Value(self, value: np.ndarray[Any, np.dtype[np.int32]] \| list \| tuple) -> UIInputInt4` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UIInputInt4` |  WidthRatio |  |
| `value` | property | `value(self) -> np.ndarray[Any, np.dtype[np.int32]]` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputText`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Callback` | method | `Callback(self, func: Callable[[UIInputText], None]) -> UIInputText` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputText` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputText` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputText` |  ReadOnly |  |
| `Size` | method | `Size(self, size: int) -> UIInputText` |  Size |  |
| `Value` | method | `Value(self, value: str) -> UIInputText` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UIInputText` |  WidthRatio |  |
| `value` | property | `value(self) -> str` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIInputTextMultiline`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Callback` | method | `Callback(self, func: Callable[[UIInputTextMultiline], None]) -> UIInputTextMultiline` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIInputTextMultiline` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIInputTextMultiline` |  Label |  |
| `ReadOnly` | method | `ReadOnly(self, read_only: bool) -> UIInputTextMultiline` |  ReadOnly |  |
| `Size` | method | `Size(self, size: int) -> UIInputTextMultiline` |  Size |  |
| `Value` | method | `Value(self, value: str) -> UIInputTextMultiline` |  Value |  |
| `value` | property | `value(self) -> str` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIKeyframe`

- Use: internal_renderer ImGui UI widget
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `frame` | method | `frame(self) -> int` |  frame |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIKeyframeEditor`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `AddDurationCallback` | method | `AddDurationCallback(self, func: Callable[[UIKeyframe, UIKeyframe], None]) -> UIKeyframeEditor` |  AddDurationCallback |  |
| `AddKeyframeCallback` | method | `AddKeyframeCallback(self, func: Callable[[int], None]) -> UIKeyframeEditor` |  AddKeyframeCallback |  |
| `BindCurrentFrame` | method | `BindCurrentFrame(self, arg0: Any, arg1: str) -> UIKeyframeEditor` |  BindCurrentFrame |  |
| `BindTotalFrames` | method | `BindTotalFrames(self, arg0: Any, arg1: str) -> UIKeyframeEditor` |  BindTotalFrames |  |
| `DoubleClickDurationCallback` | method | `DoubleClickDurationCallback(self, func: Callable[[UIDuration], None]) -> UIKeyframeEditor` |  DoubleClickDurationCallback |  |
| `DoubleClickKeyframeCallback` | method | `DoubleClickKeyframeCallback(self, func: Callable[[UIKeyframe], None]) -> UIKeyframeEditor` |  DoubleClickKeyframeCallback |  |
| `MoveKeyframeCallback` | method | `MoveKeyframeCallback(self, func: Callable[[UIKeyframe, int], None]) -> UIKeyframeEditor` |  MoveKeyframeCallback |  |
| `add_duration` | method | `add_duration(self, duration: UIDuration) -> None` | / duration |  |
| `add_keyframe` | method | `add_keyframe(self, keyframe: UIKeyframe) -> None` | / keyframe |  |
| `append` | method | `append(self, *args) -> UIKeyframeEditor` |  append |  |
| `get_durations` | method | `get_durations(self) -> list[UIDuration]` |  durations |  |
| `get_keyframes` | method | `get_keyframes(self) -> list[UIKeyframe]` |  keyframes |  |
| `remove_duration` | method | `remove_duration(self, duration: UIDuration) -> None` |  duration |  |
| `remove_keyframe` | method | `remove_keyframe(self, keyframe: UIKeyframe) -> None` |  keyframe |  |
| `set_state` | method | `set_state(self, keyframes: list[UIKeyframe], durations: list[UIDuration]) -> None` |  state |  |
| `__init__` | method | `__init__(self, content_scale: float) -> None` | Python special method |  |

## `sapien.internal_renderer.UIOptions`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `BindIndex` | method | `BindIndex(self, arg0: Any, arg1: str) -> UIOptions` |  BindIndex |  |
| `BindItems` | method | `BindItems(self, arg0: Any, arg1: str) -> UIOptions` |  BindItems |  |
| `Callback` | method | `Callback(self, func: Callable[[UIOptions], None]) -> UIOptions` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UIOptions` |  Id |  |
| `Index` | method | `Index(self, index: int) -> UIOptions` |  Index |  |
| `Items` | method | `Items(self, items: list[str]) -> UIOptions` |  Items |  |
| `Label` | method | `Label(self, label: str) -> UIOptions` |  Label |  |
| `Style` | method | `Style(self, style: str) -> UIOptions` |  Style |  |
| `index` | property | `index(self) -> int` | index |  |
| `value` | property | `value(self) -> str` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIPicture`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Clear` | method | `Clear(self) -> UIPicture` |  Clear |  |
| `Picture` | method | `Picture(self, renderer: Renderer, name: str) -> UIPicture` |  Picture |  |
| `Size` | method | `Size(self, x: float, y: float) -> UIPicture` |  Size |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIPopup`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `EscCallback` | method | `EscCallback(self, func: Callable[[], None]) -> UIPopup` |  EscCallback |  |
| `Id` | method | `Id(self, id: str) -> UIPopup` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIPopup` |  Label |  |
| `append` | method | `append(self, *args) -> UIPopup` |  append |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UISameLine`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Offset` | method | `Offset(self, offset: float) -> UISameLine` |  Offset |  |
| `Spacing` | method | `Spacing(self, spacing: float) -> UISameLine` |  Spacing |  |
| `append` | method | `append(self, *args) -> UISameLine` |  append |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UISection`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Expanded` | method | `Expanded(self, expanded: bool) -> UISection` |  Expanded |  |
| `Id` | method | `Id(self, id: str) -> UISection` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UISection` |  Label |  |
| `append` | method | `append(self, *args) -> UISection` |  append |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UISelectable`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Callback` | method | `Callback(self, func: Callable[[UISelectable], None]) -> UISelectable` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UISelectable` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UISelectable` |  Label |  |
| `Selected` | method | `Selected(self, selected: bool) -> UISelectable` |  Selected |  |
| `value` | property | `value(self) -> bool` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UISliderAngle`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UISliderAngle` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UISliderAngle], None]) -> UISliderAngle` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UISliderAngle` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UISliderAngle` |  Label |  |
| `Max` | method | `Max(self, max: float) -> UISliderAngle` |  Max |  |
| `Min` | method | `Min(self, min: float) -> UISliderAngle` |  Min |  |
| `Value` | method | `Value(self, value: float) -> UISliderAngle` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UISliderAngle` |  WidthRatio |  |
| `value` | property | `value(self) -> float` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UISliderFloat`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Bind` | method | `Bind(self, arg0: Any, arg1: str) -> UISliderFloat` |  Bind |  |
| `Callback` | method | `Callback(self, func: Callable[[UISliderFloat], None]) -> UISliderFloat` |  Callback |  |
| `Id` | method | `Id(self, id: str) -> UISliderFloat` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UISliderFloat` |  Label |  |
| `Max` | method | `Max(self, max: float) -> UISliderFloat` |  Max |  |
| `Min` | method | `Min(self, min: float) -> UISliderFloat` |  Min |  |
| `Value` | method | `Value(self, value: float) -> UISliderFloat` |  Value |  |
| `WidthRatio` | method | `WidthRatio(self, width: float) -> UISliderFloat` |  WidthRatio |  |
| `value` | property | `value(self) -> float` | value |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UITreeNode`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Id` | method | `Id(self, id: str) -> UITreeNode` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UITreeNode` |  Label |  |
| `append` | method | `append(self, *args) -> UITreeNode` |  append |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |

## `sapien.internal_renderer.UIWidget`

- Use: internal_renderer ImGui UI widget
- Bases: `-`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `get_children` | method | `get_children(self) -> list[UIWidget]` |  children |  |
| `remove` | method | `remove(self) -> None` |  remove |  |
| `remove_children` | method | `remove_children(self) -> None` |  children |  |

## `sapien.internal_renderer.UIWindow`

- Use: internal_renderer ImGui UI widget
- Bases: `UIWidget`

### Methods/properties

| Member | Kind | Signature | Use | Notes |
|---|---|---|---|---|
| `Id` | method | `Id(self, id: str) -> UIWindow` |  Id |  |
| `Label` | method | `Label(self, label: str) -> UIWindow` |  Label |  |
| `Pos` | method | `Pos(self, x: float, y: float) -> UIWindow` |  Pos |  |
| `Size` | method | `Size(self, x: float, y: float) -> UIWindow` |  Size |  |
| `append` | method | `append(self, *args) -> UIWindow` |  append |  |
| `__init__` | method | `__init__(self) -> None` | Python special method |  |
