# SAPIEN GPU Simulation Workflows

## Core rules

- Install SAPIEN from `https://github.com/yolkarian/SAPIEN/releases` (fork release wheels), not from PyPI.
- Use `sapien.physx.enable_gpu()` before creating `sapien.physx.PhysxGpuSystem`.
- Use `sapien.Device("cuda")` for PhysX; use the same device for `sapien.render.RenderSystem` when rendering exists.
- For many identical URDF robots, call `loader.parse(...)` once, cache the resulting articulation builder, and reuse it across scenes by calling `builder.set_scene(scene)`, restoring its saved `initial_pose`, and then `builder.build()` for each env. For kinematics-only or IK-only workflows, set `loader.load_visuals = False` and `loader.load_collisions = False` before parsing/loading when geometry is unnecessary.
- Prefer PhysX GPU scene environment IDs over collision-group hacks for multi-env isolation. Declare the mode on `PhysxSceneConfig` BEFORE constructing `PhysxGpuSystem` (read once and frozen): managed mode (`num_scenes = N`, a hard cap on ordinary scenes — assigning one more raises) has SAPIEN assign every Scene a unique ID via `Scene.get_or_assign_environment_id()`; manual mode (`num_scenes` unset) has you number scenes by hand with `Scene.set_environment_id(env_id)` before the scene gets any body — duplicates are legal and put several Scenes in one environment. In both modes, `with_shared_scene = True` plus `Scene.set_shared_environment()` on the one shared scene (before it gets a body; reports `environment_id == -1`, costs no `num_scenes` slot) shifts every ID into the band that reaches the shared object. Each method raises in the wrong mode. `Scene.environment_id` is the raw ID; `PhysxGpuSystem.get_broadphase_environment_id(scene)` is the shifted value PhysX receives.
- In GPU runtime, update state through `sapien.physx.PhysxGpuSystem.cuda_*` buffers plus `gpu_apply_*()`. Write a buffer in place on the system's stream (Torch views on the default stream of an unconfigured system qualify), or copy a JAX/Torch/CuPy result into it with `system.cuda_*.copy_from(x)`, which orders the system's stream after the producer and keeps `x` alive until the copy ran. A non-indexed `gpu_apply_*()` returns once its work is enqueued and does not block the host; an indexed overload first synchronizes the system's stream once for its index check while `gpu_index_validation` is on (the default, see below).
- Read state only after the needed `gpu_fetch_*()` calls. Hand buffers to other frameworks through DLPack (`torch.from_dlpack(system.cuda_*)`, `jax.dlpack.from_dlpack(system.cuda_*)`, `.torch()`/`.jax()`/`.cupy()`): the export makes the consumer's current stream wait for the system's stream, so the consumer needs no host synchronization. A cached Torch view used on the system's stream (the default stream when `gpu_set_cuda_stream` was never called) stays ordered without re-export; JAX arrays are immutable, so take a fresh `from_dlpack` view after every fetch. Views alias SAPIEN memory and the next fetch overwrites them: copy what must survive, never donate them to a jitted function, and when no `copy_from`/indexed call/apply already ordered the system's stream after the consumer's reads, fence with `system.gpu_wait_for(any_later_consumer_output)` before the next fetch. Fetch scratch reuse is ordered after earlier configured-stream consumers with CUDA events, not host-wide waits. Do not rely on `CUDA_LAUNCH_BLOCKING=1` to hide missing stream dependencies.
- Contact impulse queries synchronize by default. With `synchronize=False`, consume `query.cuda_impulses` only on the stream configured by `gpu_set_cuda_stream`, or call `gpu_wait_contact_queries()` before host/cross-stream access. `step()` / `step_start()` / PhysX `gpu_init()` wait for outstanding asynchronous queries before PhysX invalidates prior contact pointers. Reinitialization also invalidates the cached contact snapshot, even after component additions cleared the initialized flag.
- `PhysxGpuSystem.sync_poses_gpu_to_cpu()` downloads all GPU poses to CPU SAPIEN entities; use it only for explicit CPU-state debugging or the Viewer `cpu-debug` transport, never for normal Viewer rendering, training, reset, step, sensors, video, or offscreen capture.
- For direct GPU camera/offscreen rendering, use GPU pose batch indices with `sapien.render.RenderSystemGroup.set_cuda_poses(physx_system.cuda_rigid_body_data)` and read images through `get_picture_cuda(...)` instead of syncing poses to CPU. `RenderSystemGroup.update_render()` does not fetch PhysX state: after manually applying articulation root/qpos and calling `gpu_update_articulation_kinematics()`, call `gpu_fetch_articulation_link_pose()` so the public link rows in `cuda_rigid_body_data` are current before rendering.
- `RenderSystemGroup` follows an explicit lifecycle: construct, `set_cuda_poses(...)`, `create_camera_group(...)`, configure each free camera's pose mode via `RenderCameraGroup.set_pose_mode(camera, mode)`, then one `gpu_init()` that resolves output render scenes (including implicitly discovered batched-render-shared scenes), validates their PhysX GPU systems, binds all dynamic bodies, prepares resources, takes the one-time CPU snapshots, seeds cuda-mode camera pose rows, and seals transform ownership. Pose modes: `'static'` (default for free cameras) snapshots the CPU pose once at `gpu_init()`; CPU pose setters raise afterwards and there is no CUDA row. `'cpu'` keeps the CPU pose authoritative; `set_local_pose()`/entity-pose changes upload at the next `update_render()`; no CUDA row — use for host-driven follow/anchor cameras. `'cuda'` allocates a group-owned compact CUDA pose row (`RenderCameraGroup.cuda_poses`) seeded once from the CPU pose; move via GPU writes or `set_cuda_pose`; CPU pose setters raise. Mounted cameras on PhysX GPU bodies are auto-attached (reuse the PhysX parent pose row, no group row) and cannot be configured `'cpu'`/`'static'`. `update_render()` then owns every grouped transform: GPU-sourced objects and mounted/cuda cameras update from their bound CUDA pose buffer, with prior Vulkan reads and CUDA writes ordered both ways on a timeline semaphore. Camera projection/intrinsics stay CPU real-time in every mode; the CUDA kernel writes only view/inverse-view so a projection change never overrides a GPU pose. After `gpu_init()`, camera/light/point-cloud CPU setters that affect sealed snapshots and per-body draw state (`visibility`, `shading_mode`, `cast_shadow`) raise, as do later static entity-pose changes on the next `scene.update_render()`.
- `RenderSystemGroup` supports both raster and `"rt"` camera shader packs: give the cameras a
  `sapien.render.RenderConfig("rt")` (raster cameras copy the `"camera"` default), and set
  `cfg["spp"]`, `cfg["maxDepth"]`, `cfg.denoiser` on that config instead of process-wide setters. RT rigid-pose updates also update the TLAS and reset accumulation. SAPIEN has no deformable-body physics, but it does expose a render-only `RenderCudaMeshComponent`; supporting that component in batched RT additionally requires synchronized BLAS updates or rebuilds, shared-`SceneGroup` aggregation, and accumulation resets after vertex changes. With the `rt_batch` pack (`RenderConfig.kind == "batch_ray_tracing"`) a `RenderCameraGroup` builds one group renderer instead of one per camera: one command buffer per frame refits every environment's TLAS and dispatches over all cameras, submitted once, writing the exported `[camera][height][width][channel]` buffers directly. Configure `rt_batch` via manifest parameters/presets (`shading`, `shadows`, `maxShadowLights`, `spp`, `exposure`, `toneMapper`; presets `visibility`/`lambert`/`pbr`) and optional `picture_formats` (e.g. `{"Color": "r32g32b32a32Sfloat"}`). All cameras of such a group must copy an equal config and have equal width/height (one group per resolution), and `camera.take_picture()`, `camera.get_picture*()`, and `camera.set_property()` raise because there is no per-camera renderer.
- Cache `sapien.CudaArray.torch()` views once after `gpu_init()`; do not recreate them in loops, and release them before job teardown. JAX views are the exception: export a fresh one per fetch (cheap, zero-copy) so JAX gets the stream dependency. Handles and derived DLPack consumers (`from_dlpack(x)`, `.torch()` / `.jax()` / `.cupy()` / `.dlpack()`) from `PhysxGpuSystem`, `RenderSystem.cuda_object_transforms`, and `RenderCameraGroup` image/pose buffers are owner-tracked and block `close()` while alive. Their raw `__cuda_array_interface__` export raises because it cannot carry the guard. Component/shape-owned CUDA buffers without an explicit close owner remain borrowed views. External CUDA-array-interface objects remain valid as indexed API inputs.
- In a reusable Python worker, close one job in dependency order: release owner-tracked CUDA handles/consumers, close Viewers and render groups, close Scenes, close detached render systems, close PhysX systems, then require `sapien.can_shutdown()` before `sapien.shutdown()`. Use `sapien.get_live_resources()` to identify blockers.
- Cache common GPU indices once after `gpu_init()`:
  - `sapien.physx.PhysxArticulation.get_gpu_index()`
  - `sapien.physx.PhysxRigidDynamicComponent.get_gpu_index()`
  - `sapien.physx.PhysxRigidDynamicComponent.get_gpu_pose_index()`
  - `sapien.physx.PhysxArticulationLinkComponent.get_gpu_pose_index()`
- SAPIEN quaternion convention is `wxyz`.
- SAPIEN has no IK solver. It exposes PhysX GPU buffers `cuda_articulation_link_data`, `cuda_articulation_jacobian`, and `cuda_articulation_jacobian_shape`; build target articulations into a `Scene` owned by the `PhysxGpuSystem`, call `gpu_init()` so `articulation.gpu_index` and CUDA buffers are valid, then use those buffers directly.
- Indexed GPU APIs accept these Python argument types for selected-index buffers:
  - `sapien.CudaArray`
  - any CUDA object implementing `__dlpack__`, such as a CUDA `torch.Tensor`, `jax.Array` or `cupy.ndarray`: the system's stream is ordered after the producer's stream through the DLPack handshake (for Torch, call inside the producing stream's context)
  - any CUDA object exposing `__cuda_array_interface__`, such as a Numba CUDA device array; its v3 `stream` entry is waited on, an object without one gets no ordering
  The underlying array must be 1D, contiguous, CUDA `int32`, on the same CUDA device as the PhysX system, and contain SAPIEN `gpu_index` values, not PhysX-internal GPU indices. NumPy arrays, Python lists, CPU tensors, `int64` tensors, non-contiguous views, and cross-device CUDA arrays are not valid. SAPIEN keeps the producer alive until its stream has finished using the buffer.
  Values are range-checked against the rigid-dynamic or articulation `gpu_index` count: an out-of-range or negative entry, or more entries than that count, raises `RuntimeError` before any buffer or PhysX state changes. The value check synchronizes the configured SAPIEN CUDA stream once per indexed call; the non-indexed overloads do not pay it. To remove that synchronization for trusted indices, set `PhysxSceneConfig.gpu_index_validation = False` before creating the `PhysxGpuSystem`; it is frozen at construction, host-side checks (dtype, contiguity, device, entry count) still run, and out-of-range values then become undefined behavior (device out-of-bounds access that can poison the CUDA context).

## OOM validation safety

PhysX `heap_capacity` provisions pinned host memory as well as GPU memory. Do not
probe OOM by repeatedly constructing multi-GiB heaps: affected kernel/driver
page-pinning error paths can retain RAM even after the process exits. This is not
fixed by clearing Docker caches or by Python garbage collection.

The repository `test_gpu_oom` requires `SAPIEN_TEST_GPU_OOM=1`, an isolated idle GPU,
a process timeout, and a host-memory-limited container. It reserves device memory
once, leaves 128 MiB GPU headroom, and attempts a single 256 MiB scene heap. Its
same-process assertions cover the existing system, repeated new systems,
`shutdown()` then `enable_gpu()`/recreation, and an independent Torch allocation.
Keep exhaustion tests separate from builds and other workloads; monitor host RAM
and outstanding page pins as well as VRAM. Passing this test does not certify
oversized allocations or repair an affected kernel/driver.

## Docker Vulkan/EGL setup for SAPIEN rendering

SAPIEN imports run Vulkan/EGL discovery before rendering. In NVIDIA Docker containers, `nvidia-smi` can work while SAPIEN still warns:

```text
Failed to find Vulkan ICD file. This is probably due to an incorrect or partial installation of the NVIDIA driver.
```

This commonly happens because NVIDIA Container Toolkit mounts the driver-provided Vulkan ICD at `/etc/vulkan/icd.d/nvidia_icd.json`, while SAPIEN's fallback check only looks for `/usr/share/vulkan/icd.d/nvidia_icd.json` unless `VK_ICD_FILENAMES` is already set.

For SAPIEN GPU/rendering containers:

- Install Vulkan/EGL loader packages such as `libvulkan1`, `libegl1`, `libgl1`, and project-specific X11/GL dependencies. Do not install host NVIDIA drivers in the image.
- Ensure Docker GPU runs include `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics` or a broader value such as `compute,utility,graphics,display` when viewers are needed.
- Artificially inject minimal NVIDIA ICD JSON files into the image when the base image does not already provide them. These JSON files are not drivers; the referenced `libGLX_nvidia.so.0` and `libEGL_nvidia.so.0` must come from NVIDIA Container Toolkit at runtime:

  `docker/nvidia_icd.json` -> `/etc/vulkan/icd.d/nvidia_icd.json`

  ```json
  {
      "file_format_version": "1.0.0",
      "ICD": {
          "library_path": "libGLX_nvidia.so.0",
          "api_version": "1.1.95"
      }
  }
  ```

  `docker/10_nvidia.json` -> `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`

  ```json
  {
      "file_format_version": "1.0.0",
      "ICD": {
          "library_path": "libEGL_nvidia.so.0"
      }
  }
  ```

- Set `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json` in the Dockerfile and pass the same env var from run/interactive scripts so SAPIEN does not fall back to its bundled ICD path.
- Do not rely on Mesa ICDs (`lvp`, `nouveau`, `radeon`, etc.) for NVIDIA SAPIEN GPU rendering; they can hide an NVIDIA ICD issue or select a CPU/software Vulkan device.
- Verify with a GPU container smoke test and fail if the warning is present:

  ```bash
  docker run --rm --gpus 'device=0' \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    -e VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
    IMAGE \
    python -c 'import os, sapien; print(os.environ.get("VK_ICD_FILENAMES"), sapien.__version__)' 2>&1
  ```

## Pre-bake the PhysX GPU library into Docker images

On first GPU use, `sapien.physx.enable_gpu()` looks for the PhysX GPU shared library under `Path.home() / ".sapien" / "physx" / sapien.physx.version()`. In containers, treat this as `$SAPIEN_HOME/.sapien/physx/<version>` or `$HOME/.sapien/physx/<version>` for the runtime user. SAPIEN accepts either:

- `<parent>/libPhysXGpu_64.so`
- `<parent>/physxgpu-linux-clang/PhysX/bin/linux.x86_64/release/libPhysXGpu_64.so`

If neither exists, SAPIEN prints:

```text
Downloading PhysX GPU library to $HOME/.sapien/physx/107.3-physx-5.6.1 from Github.
This can take several minutes. If it fails to download, please manually download
https://github.com/yolkarian/physx-release/releases/download/107.3-physx-5.6.1-Linux/physxgpu-linux-clang.zip
and unzip at $HOME/.sapien/physx/107.3-physx-5.6.1.
```

Fresh `docker run` containers do not persist the writable `$HOME/.sapien` layer, so relying on this lazy download causes repeated multi-minute startup downloads and can fail offline. Bake the extracted library into the image, or mount a persistent volume at the runtime user's `~/.sapien`.

Do NOT pre-bake by calling `sapien.physx.enable_gpu()` in the Dockerfile: after downloading, `enable_gpu()` also `dlopen`s `libcuda.so` and the PhysX GPU `.so`, then runs `_enable_gpu()`. Build stages usually do not have the NVIDIA driver/GPU that this requires. Instead, after Python dependencies and SAPIEN are installed, download/extract the matching release zip directly. Prefer deriving the version from the installed wheel so the asset tag stays in sync:

```dockerfile
# Pre-bake the PhysX GPU runtime library so sapien.physx.enable_gpu()
# skips the GitHub download at container startup. Do not call enable_gpu()
# during docker build: it loads libcuda.so and needs the runtime GPU driver.
RUN export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
    && physx_version="$(python -c 'import sapien.physx as physx; print(physx.version())')" \
    && sapien_home="${SAPIEN_HOME:-${HOME}}" \
    && parent="${sapien_home}/.sapien/physx/${physx_version}" \
    && url="https://github.com/yolkarian/physx-release/releases/download/${physx_version}-Linux/physxgpu-linux-clang.zip" \
    && mkdir -p "${parent}" \
    && tmp_zip="$(mktemp)" \
    && curl -fsSL "${url}" -o "${tmp_zip}" \
    && python -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "${tmp_zip}" "${parent}" \
    && rm -f "${tmp_zip}" \
    && so="${parent}/physxgpu-linux-clang/PhysX/bin/linux.x86_64/release/libPhysXGpu_64.so" \
    && test -f "${so}" \
    && echo "Pre-populated SAPIEN PhysX GPU library: ${so}"
```

Notes:

- The SAPIEN wheel installed in the image must come from `https://github.com/yolkarian/SAPIEN/releases`, not PyPI.
- Put this `RUN` after the layer that installs the SAPIEN wheel, because it imports `sapien.physx.version()`.
- `SAPIEN_HOME` must match the runtime user's home because SAPIEN uses `Path.home()` and has no path override. If running as a non-root user, set `SAPIEN_HOME`, `HOME`, and ownership consistently.
- If reproducible/pinned layers are preferred, use `ARG PHYSX_VERSION=...` matching `sapien.physx.version()` instead of deriving it dynamically, but still verify the `.so`.
- The release asset uses a suffixed release tag (`<version>-Linux/physxgpu-linux-clang.zip`) and extracts `libPhysXGpu_64.so` into `~/.sapien/physx/<version>/`, which is named by the bare version.

Verify with a GPU container and fail if SAPIEN still tries to download:

```bash
docker run --rm --gpus 'device=0' \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  -e VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
  IMAGE \
  python - <<'PY' 2>&1 | tee sapien-physx.log
import contextlib
import io
import sapien.physx as physx

buf = io.StringIO()
with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
    physx.enable_gpu()
out = buf.getvalue()
print(out, end="")
assert physx.is_gpu_enabled()
assert "Downloading PhysX GPU library" not in out
print("gpu ok", physx.version())
PY
```

## Initialization workflow

1. Enable GPU PhysX:
   - `sapien.physx.enable_gpu()`
2. Configure global PhysX before creating the GPU system:
   - `sapien.physx.set_gpu_memory_config(...)`
   - `sapien.physx.set_scene_config(...)`
   - `sapien.physx.set_shape_config(...)`
   - `sapien.physx.set_body_config(...)`
3. Create device and systems:
   - `device = sapien.Device("cuda")`
   - `physx_system = sapien.physx.PhysxGpuSystem(device)`
   - `physx_system.set_timestep(dt)`
4. Create builders:
   - `sapien.ActorBuilder()`
   - `sapien.ArticulationBuilder()`
   - configure names, poses, body type, collision groups, materials, joints.
5. Create scenes:
   - physics only: `sapien.Scene(systems=[physx_system])`
   - viewer, sensors, or offscreen rendering: `sapien.Scene(systems=[physx_system, sapien.render.RenderSystem(device)])`
6. For multiple scenes sharing one `PhysxGpuSystem`, declare the layout on `PhysxSceneConfig` before creating the system, which reads and freezes it:
   - Managed mode: `num_scenes = N` — how many ordinary environments. SAPIEN then gives each scene a unique env ID (lazily, or on `scene.get_or_assign_environment_id()`) and derives the broadphase bit counts; `N` is a hard cap, so assigning one more raises, and slots are returned when a scene is destroyed or turned shared. `Scene.set_environment_id()` raises in this mode.
   - Manual mode: leave `num_scenes` unset. SAPIEN assigns nothing; an unnumbered scene is environment 0. Number scenes yourself with `scene.set_environment_id(env_id)` before the scene gets any actor/articulation (a body freezes its env ID at `PxScene::addActor`). `env_id` is the raw, unshifted ID — `scene.environment_id` reads back exactly what was passed. Duplicates are legal and meaningful: giving several Scenes the same ID puts them in one environment so they collide with each other, which auto-assignment cannot express. `get_or_assign_environment_id()` raises in this mode.
   - Construction is the only point where either mode applies — PhysX bakes the bit count into the scene at `createScene` and refuses `PxActor::setEnvironmentID` once an actor is in a scene.
   - `scene.environment_id` is read-only: the raw, unshifted ID SAPIEN's filter shader compares (a dense non-negative int, `-1` for a shared scene, `None` until assigned). It is NOT the broadphase effective ID; `physx_system.get_broadphase_environment_id(scene)` is the value `PxActor::setEnvironmentID` receives, with the band offset applied only there — without a shared scene the offset is 0 so the two match, with one they differ.
   - `config.set_gpu_broadphase_env_id_bits(x, y, z)` is the only way to write the bit counts, and is ignored once `num_scenes` is set. Default `(0, 0, 4)`: four matches PhysX's own "snap to grid" shift, so the banding costs no coordinate precision. The axes are not independent — PhysX shifts the same env ID on each, so distinct bands are `2**max(x, y, z)`, never the product — hence one axis is as good as three and cheaper.
   - With `with_shared_scene`, every non-zero count must be equal: a narrower axis keeps fewer of the shifted ID's low bits, so an env inside the widest axis's usable band wraps out of it there and silently loses the shared object. SAPIEN rejects mixed counts like `(12, 8, 0)` at construction and widens `(0, 0, 4)` to `(4, 4, 4)`.
   - PhysX bands each env into `[e << (32 - b), (e + 1) << (32 - b))` but gives shared objects a fixed encoded interval the outermost bands fall outside of, so with a shared scene a bit count that exactly fits is one bit too small: 4096 envs need 13 bits. Read `physx_system.get_broadphase_environment_id(scene)` for the ID PhysX actually receives. Declaring more envs than get private bands is fine — the surplus wraps into the high bits, which PhysX drops when placing the box but compares exactly when filtering. With a shared scene the hard ceiling is 65535 ordinary envs, since SAPIEN keeps the scene ID in a 16-bit collision-group field and reserves `0xffff` for the shared scene.
   - Use `physx_system.set_scene_offset(scene, offset)` when spatial separation is needed for visualization, or as the only isolation when scenes have no environment IDs (manual mode without `set_environment_id()`, where every scene is environment 0). Offsets separate only bounded geometry: an infinite plane (`scene.add_ground()`, plane collision shapes) or terrain wider than the spacing reaches every environment. Without environment IDs, add the ground once for all scenes, not once per scene: each plane then touches every environment's bodies, PhysX overflows its contact buffer every step and drops contacts (1024 environments of five boxes: 2760 of 5120 boxes fell through the ground, and a step took 8.4 ms instead of 0.8–1.6 ms). With environment IDs (`num_scenes`, or distinct `set_environment_id()` values), a ground per scene stays inside its environment; one ground in a shared scene (`with_shared_scene`) works as well.
7. Build all actors, articulations, and static terrain:
   - For identical URDF robots, parse the URDF once. Before each build, call `builder.set_scene(scene)`, restore the cached initial pose, apply any per-env pose/offset, then call `builder.build()`.
   - For kinematics-only or IK-only URDF workflows, set `loader.load_visuals = False` and `loader.load_collisions = False` before parsing/loading when geometry is unnecessary.
   - Positive URDF `<limit velocity="...">` values populate `PhysxArticulationJoint.max_joint_velocity`; non-positive placeholders retain the PhysX default. Set any overrides before `gpu_init()` so PhysX GPU copies the limits into its articulation data.
   - Joint `friction` (scalar/property/batch/builder) and URDF dynamics friction are Coulomb efforts: N for prismatic, N*m for rotational joints, equal static/dynamic values and default 0.05 (unset builder/URDF values keep it). They are no longer load-dependent coefficients; material coefficients are unchanged. Set before GPU initialization, or update between completed steps through the existing joint-property update path. Never mutate during an in-flight step. Clone/reparent retains efforts.
   - Set `PhysxRigidBodyComponent.max_linear_velocity` / `max_angular_velocity` on dynamic bodies and articulation links before `gpu_init()` when overriding defaults. These limit speed magnitudes before solving, not final post-step velocities or joint DOFs; inputs must be finite float32 in inclusive `[0, 1e16f]`. Cloning/reparenting preserves link limits.
   - Configure shared `PhysxMaterial.friction_combine_mode` / `restitution_combine_mode` before `gpu_init()` with `'average'`, `'min'`, `'multiply'`, or `'max'`. Contacts choose the higher-priority mode in that order; friction and restitution are independent. Match both robot and terrain materials for simulator parity. Use explicit material objects: the default-material weak cache does not persist modifications without strong references.
   - For these four properties, post-init GPU mutation is not currently guaranteed (no runtime freeze guard); a CPU getter is not proof of device propagation. Never modify them during an in-flight step, including any scene sharing a material. CPU changes are supported between completed steps.
   - PhysX 5.6.1 has no maximum joint-acceleration constraint API; enforce acceleration bounds in the controller.
   - Do not call `loader.parse(...)` once per env for thousands of identical robots.
   - Add `scene.add_heightfield(...)` terrain before `gpu_init()`; its public coordinates are z-up with rows to +x, columns to +y, and samples to +z.
   - If not using env IDs, set scene/env collision groups on the builder or collision shapes before each build.
8. For every scene with a render system, add lights after scene creation and body build, before GPU initialization:
   - `scene.render_system.set_ambient_light(...)`
   - `sapien.Entity()`
   - `sapien.render.RenderDirectionalLightComponent()` or another SAPIEN light component
   - `entity.add_component(light)`
   - `scene.add_entity(entity)`
9. Initialize GPU PhysX after all bodies are built and lights are added:
   - `physx_system.gpu_init()`
10. Cache CUDA views from `physx_system.cuda_*`, cache required GPU indices with `get_gpu_index()` / `get_gpu_pose_index()`, and create reusable CUDA `int32` index buffers for selected indexed GPU APIs.
11. Fetch initial state, write initial GPU buffers, then apply:
    - `gpu_fetch_rigid_dynamic_data()`
    - `gpu_fetch_articulation_link_pose()` / `gpu_fetch_articulation_link_velocity()`
    - `gpu_fetch_articulation_qpos()` / `gpu_fetch_articulation_qvel()`
    - write `cuda_rigid_body_data`, `cuda_rigid_body_force`, `cuda_rigid_body_torque`
    - write `cuda_articulation_qpos`, `cuda_articulation_qvel`, `cuda_articulation_qf`
    - write `cuda_articulation_target_qpos`, `cuda_articulation_target_qvel`
    - `gpu_apply_rigid_dynamic_data()`
    - `gpu_apply_rigid_dynamic_force()` / `gpu_apply_rigid_dynamic_torque()`
    - `gpu_apply_articulation_qpos()` / `gpu_apply_articulation_qvel()` / `gpu_apply_articulation_qf()`
    - `gpu_apply_articulation_root_pose()` / `gpu_apply_articulation_root_velocity()`
    - `gpu_apply_articulation_target_position()` / `gpu_apply_articulation_target_velocity()`
    - `gpu_update_articulation_kinematics()`
    - `gpu_fetch_articulation_link_pose()` before a Viewer/sensor consumes `cuda_rigid_body_data`
12. When the environment has a viewer, initialize it here:
    - `sapien.utils.viewer.Viewer()`
    - `viewer.set_scene(scene)`
    - `viewer.configure_physx_gpu_rendering(physx_system, transport="auto")`
    - `viewer.update_render()`
    - `viewer.render()`
13. Initialize sensors/rendering after `gpu_init()` and GPU index caching:
    - create `sapien.render.RenderCameraComponent(...)`.
    - set camera pose, near/far, fov or intrinsics.
    - sibling PhysX GPU bodies/links are bound to mounted cameras and dynamic render shapes automatically; use explicit `set_gpu_pose_batch_index(...)` only for custom pose-buffer layouts.
    - direct GPU sensors/offscreen cameras: use `sapien.render.RenderSystemGroup([...])`, `set_cuda_poses(physx_system.cuda_rigid_body_data)`, `create_camera_group(...)`, `update_render()`, `take_picture()`, and `get_picture_cuda(...)`.
    - for one rendered env, still prefer `RenderSystemGroup([scene.get_render_system()])` so dynamic body poses come directly from GPU buffers without `sync_poses_gpu_to_cpu()`.

## GPU articulation link/Jacobian buffers

SAPIEN has no IK solver. It exposes these PhysX GPU buffers and dense articulation Jacobians after `gpu_init()`.

- Required setup:
  1. `sapien.physx.enable_gpu()` before creating the system.
  2. Create `physx_system = sapien.physx.PhysxGpuSystem(...)` and a physics-only scene: `scene = sapien.Scene([physx_system])`.
  3. For URDF robots that only need topology/inertial/joints, set `loader.load_visuals = False` and `loader.load_collisions = False` before parsing/loading.
  4. Build all target articulations into the scene.
  5. Call `physx_system.gpu_init()`; only then are `articulation.gpu_index`, CUDA buffers, link data, and dense Jacobian buffers valid.
  6. Cache CUDA views and create reusable selected-articulation index buffers.
- Index buffers for selected GPU APIs accept only `sapien.CudaArray` or CUDA-array-interface objects such as CUDA `torch.Tensor`, `cupy.ndarray`, or Numba CUDA device arrays. The underlying data must be 1D contiguous CUDA `int32` SAPIEN `articulation.gpu_index` values on the same CUDA device as the PhysX system. NumPy arrays, Python lists, CPU tensors, `int64` tensors, non-contiguous views, and cross-device arrays are invalid. Keep external owners alive until SAPIEN's CUDA stream completes. Out-of-range values raise `RuntimeError` before anything is applied; the range check synchronizes the SAPIEN CUDA stream once per indexed call unless `PhysxSceneConfig.gpu_index_validation` was `False` when the system was created.
- `cuda_articulation_link_data` shape is `(articulation_count, max_links, 13)` and uses `articulation.gpu_index` plus low-level `link.index`. Channels are `0:3` world position, `3:7` quaternion `wxyz`, `7:10` linear velocity, and `10:13` angular velocity.
- `gpu_compute_articulation_jacobian(...)` writes `cuda_articulation_jacobian`, a padded tensor with shape `(articulation_count, max_rows, max_cols)`, where `max_rows = 6 + (max_links - 1) * 6` and `max_cols = 6 + max_dofs`.
- Slice each valid Jacobian with `physx_system.cuda_articulation_jacobian_shape[articulation.gpu_index]` or `articulation.get_jacobian_shape()`. For fixed-base articulations, valid shape is `((link_count - 1) * 6, dof)` and root rows are omitted. For floating-base articulations, valid shape is `(6 + (link_count - 1) * 6, 6 + dof)` and the first six columns are root linear/angular velocity.
- Jacobian row order is `[vx, vy, vz, wx, wy, wz]` per link. PhysX reports the linear component at each link center of mass; shift the linear rows in application code when the task frame is the link origin.

Minimal buffer-access setup:

```python
import sapien

sapien.physx.enable_gpu()
physx_system = sapien.physx.PhysxGpuSystem()
scene = sapien.Scene([physx_system])

# Build articulations into scene here.

physx_system.gpu_init()
link_data = physx_system.cuda_articulation_link_data
jacobian = physx_system.cuda_articulation_jacobian
jacobian_shape = physx_system.cuda_articulation_jacobian_shape

# Create a CUDA int32 index buffer via sapien.CudaArray or a
# CUDA-array-interface owner to select articulations.
physx_system.gpu_compute_articulation_jacobian(index_buffer)
```

## Rendering workflow

- Policy video monitoring during training or evaluation:
  - Do not enable viewer.
  - Pick one env, usually env 0.
  - Create `sapien.render.RenderSystem(device)` only for that env's `sapien.Scene`.
  - Create cameras only in that env.
  - Use the GPU batched-render path below, even for a single rendered scene.
  - Do not create `RenderSystem` or cameras for the other training envs.
- Direct GPU camera/offscreen rendering, including one-scene capture:
  1. After `gpu_init()`, sibling PhysX GPU bodies/links are bound automatically. Use `set_gpu_pose_batch_index(...)` only for custom pose-buffer layouts.
  2. For free cameras created with `scene.add_camera(...)`, set the initial world transform in exactly one place before `gpu_init()`, usually `camera.set_local_pose(sapien.Pose(p=..., q=...))` while the owning entity remains identity. `gpu_init()` seeds a `'cuda'`-mode camera's pose row from this pose; for `'static'` (the free-camera default) and `'cpu'` the CPU pose stays authoritative.
  3. Create one `RenderSystemGroup([scene.get_render_system(), ...])`, call `set_cuda_poses(physx_system.cuda_rigid_body_data)`, create every `RenderCameraGroup`, configure each free camera's pose mode with `camera_group.set_pose_mode(camera, "cuda"|"cpu"|"static")`, then call `render_system_group.gpu_init()` exactly once. Camera groups cannot be created after `gpu_init()`, and `set_pose_mode`/steady-state calls before it raise. Mounted cameras on PhysX GPU bodies are auto-attached and cannot be configured.
  4. For a PhysX-mounted camera or another camera with a GPU pose batch index, after the required `gpu_fetch_*()` calls use `RenderSystemGroup.update_render()`, `RenderCameraGroup.take_picture()`, then `RenderCameraGroup.get_picture_cuda(name)`.
  5. For a fixed or moving free camera (raster or RT), use this order every frame:
     1. If the frame manually restores articulation root/qpos state rather than following a completed simulation step, apply it, call `gpu_update_articulation_kinematics()`, then `gpu_fetch_articulation_link_pose()`. The update invalidates the public link rows and the fetch repopulates the `cuda_rigid_body_data` source bound to the render group. A normal simulation step still needs its usual post-step fetches before rendering.
     2. When a `'cuda'`-mode camera moves, write its world pose row `[px, py, pz, qw, qx, qy, qz]` in `camera_group.cuda_poses` on the GPU, or copy one CPU-authored pose explicitly with `camera_group.set_cuda_pose(camera, pose)`. For a `'cpu'`-mode host-driven camera, call `camera.set_local_pose(...)`; the pose uploads at the next `update_render()`. `'static'` cameras do not move.
     3. Call `render_system_group.update_render()`; it refreshes CPU components (raising on static-pose tampering), uploads dirty CPU camera/scene-light state, then writes the already-fetched PhysX CUDA body poses and grouped camera buffers with bidirectional Vulkan/CUDA semaphore ordering. It does not fetch PhysX state implicitly.
     4. Run `camera_group.take_picture()` and keep `camera_group.get_picture_cuda(name)` (works across raster, `rt`, and `rt_batch`; raster and `rt_batch` groups record all cameras and copies into one command buffer submitted once per frame, while an `rt` group renders each camera in turn because a standalone RT pack traces one camera per submission. Non-batch cameras also support `camera.take_picture()` / `camera.get_picture_cuda(name)`; a member camera's own `take_picture()` makes the group re-record its command buffer on the next frame, so material, opacity, cull-mode and pipeline changes show without another `update_render()`).
  6. Copy only the kept CUDA image to CPU when a video encoder or logger requires it. This path does not call `sync_poses_gpu_to_cpu()`.

  ```python
  # One-time setup: resolve scenes, prepare resources, seed snapshots, seal ownership.
  render_group = sapien.render.RenderSystemGroup([scene.get_render_system()])
  render_group.set_cuda_poses(physx_system.cuda_rigid_body_data)
  camera.set_local_pose(initial_pose)  # seeds the cuda row at gpu_init()
  camera_group = render_group.create_camera_group([camera], ["Color"])
  camera_group.set_pose_mode(camera, "cuda")  # after create, before gpu_init()
  render_group.gpu_init()

  # Each free-camera frame (cuda mode): one pose-row write, one ordered update, one capture.
  camera_group.set_cuda_pose(camera, updated_pose)  # or write camera_group.cuda_poses
  render_group.update_render()   # ordered CUDA body/link + camera update
  camera_group.take_picture()
  color_cuda = camera_group.get_picture_cuda("Color")

  # Alternative for a host-driven follow camera: set_pose_mode(camera, "cpu"), then per
  # frame call camera.set_local_pose(follow_pose); update_render() uploads it.
  ```
- CPU-pose render path:
  - `scene.update_render()` / `RenderSystem.step()` alone leaves GPU PhysX bodies at stale CPU poses unless `PhysxGpuSystem.sync_poses_gpu_to_cpu()` is called.
  - Grouped capture involves no CPU transform participation: GPU-sourced body poses and all grouped camera poses come only from `RenderSystemGroup.update_render()`; `scene.update_render()` serves CPU rendering and the Viewer, not grouped capture.
  - Camera-group membership is frozen by `gpu_init()`. Removing a grouped camera's entity (or closing its Scene) first waits for in-flight GPU work so the group can still close; afterwards `update_render()` and `take_picture()` raise, and re-adding the sealed camera to a scene raises. Close the group and create a new one to capture from that camera again.
- After `gpu_init()`, real-time light properties remain CPU-settable on raster and RT: color, spot inner/outer FOV, parallelogram shape, shadow near/far, directional shadow half-size, and ambient light. `'cpu'`-mode lights also propagate local/entity pose each frame and upload when dirty; `'static'`-mode lights (default) raise on a pose move after `gpu_init()` but still allow color/FOV/shape/shadow-parameter changes. Setup-only fields that raise after `gpu_init()`: light shadow enable/disable, shadow map size, directional `shadow_cascades`, textured-light texture, and body `visibility`, `shading_mode`, `cast_shadow`. Before group sealing, attached-light setup edits reach renderer nodes and rebuild affected resources after waiting for prior GPU use. A textured light must have its texture set before it is added to a scene; otherwise the add raises and the entity stays unadded. Once attached it also rejects `texture=None` without mutation; detached lights still accept None.
- Raster throughput with many environments (`default` pack): GTAO and the 3 directional shadow cascades dominate. Set `config["ambientOcclusionStrength"] = 0.0` on the cameras' `RenderConfig` and `shadow_cascades=1` on the directional light (one map over `shadow_scale`, a third of the passes and memory; coarser near the origin). RTX 3090, 256 shadowed envs at 128×128: 22.2 ms/frame default, 17.9 ms one cascade, 14.7 ms both (fork.16 13.3 ms). Each 2048 cascade is 16 MiB per scene, so 1024 envs at `shadow_map_size=2048` run out of 24 GiB with 3 cascades; use 1 cascade or a smaller map.
- Viewer path:
  1. Call `gpu_init()` before Viewer submission. The Viewer auto-detects one unambiguous initialized `PhysxGpuSystem` in its resolved base plus shared scenes; use `Viewer.configure_physx_gpu_rendering(physx_system, transport="auto")` to choose explicitly.
  2. `"auto"` selects direct CUDA/Vulkan interop on a compatible same physical device and compact pinned-host staging on different devices. Both raster and RT Viewer shader paths are supported.
  3. For physical dragging or queued gizmo teleports, call `Viewer.apply_interactions()` immediately before every PhysX substep. Ctrl + left drag uses a damped point spring.
  4. `Viewer.update_render()` after each displayed simulation state.
  5. `Viewer.render()` to draw without another pose fetch.
  6. Inspect `Viewer.pose_transport` for the active choice and `Viewer.pose_transfer_bytes` for cumulative pose D2H bytes. Staged submission copies 28 bytes per unique rendered body/link pose and does not update CPU entities.
  7. Viewer spring composition preserves the exposed application force/torque buffers. Do not issue a later apply for the same selected body before `step()`, because it would replace the composed spring.
  8. GPU-aware Entity and Articulation windows transfer only the selected pose or articulation row, cache it for the submitted frame, and queue supported edits for `apply_interactions()`. Collapsed windows do not read GPU state. CPU contact reports and CPU Pinocchio IK are explicitly unavailable in these windows under PhysX GPU.
  9. `Viewer.set_scenes(scenes)` and camera `set_scenes(scenes)` select base scenes plus associated shared scenes once. They do not accept render offsets; place entities explicitly when scenes should appear separated.
  10. Viewer plugins may call `begin_gpu_interaction()`, `update_gpu_interaction_target()`, and `end_gpu_interaction()`, or queue teleports with `queue_gpu_rigid_dynamic_pose()` and `queue_gpu_articulation_root_pose()`. All commands remain deferred until `apply_interactions()`.
  11. A Viewer may run beside a sealed `RenderSystemGroup` on the same scene: the controller camera stays CPU-managed, joins no camera group, and allocates no CUDA pose row. Open the Viewer (`set_scene`) before `RenderSystemGroup.gpu_init()` because the group freezes scene topology including the controller camera node, and keep lazily-added helper overlays off on the shared scene (`viewer.control_window.show_camera_linesets = False`; leave joint axes and origin frame off).
- Use `sync_poses_gpu_to_cpu()` only for explicit CPU-state debugging or the Viewer `cpu-debug` transport. SAPIEN documents it as a super-slow helper that downloads all poses from GPU to CPU entities.
- When adding policy-eval or teleoperation keyboard controls on top of the interactive viewer, do not reuse SAPIEN's built-in camera/navigation keys such as `W/A/S/D/Q/E`. Prefer a separate key cluster, for example `I/K` for forward/backward command, `J/L` for lateral command, `U/O` for yaw, `C` to clear commands, and `N` to reset.

## Job-scoped teardown

Long-lived launchers can run another SAPIEN job in the same Python process, but teardown must be explicit and dependency ordered:

1. Stop submitting physics/render work. Release every owner-tracked `CudaArray` handle and every derived Torch/JAX/CuPy tensor or DLPack capsule. An owner cannot close while `outstanding_cuda_view_count` is non-zero.
2. Close each `Viewer`, then close each `RenderSystemGroup`; a render group closes the `RenderCameraGroup` objects it retains. Standalone camera groups may be closed directly.
3. Call `Scene.close()` on every Scene. This is terminal and idempotent: it removes entities, detaches systems, and immediately returns managed environment-ID slots. Use `Scene.clear()` instead only when the same Scene will be reused.
4. Close detached `RenderSystem` objects, then close `PhysxSystem` objects. `PhysxGpuSystem.close()` calls `wait_idle()` and refuses to close while Scenes, registered components, or tracked CUDA views remain.
5. Release any remaining caller-owned materials, textures, meshes, components, and other handles. Check `sapien.can_shutdown()` and inspect `sapien.get_live_resources()` if it is false.
6. Call `sapien.shutdown()`. Its joint preflight is side-effect-free on failure; on success it releases render before PhysX, clears library-owned render/PhysX caches, and allows later engine recreation.

```python
# Lists here stand for references owned by one job.
tracked_cuda_consumers.clear()
tracked_cuda_handles.clear()

if viewer is not None:
    viewer.close()
for render_group in render_groups:
    render_group.close()
for scene in scenes:
    scene.close()
for render_system in render_systems:
    render_system.close()
physx_system.close()

if not sapien.can_shutdown():
    raise RuntimeError(sapien.get_live_resources())
sapien.shutdown()
```

`Scene`, `PhysxSystem`, `RenderSystem`, `RenderSystemGroup`, and `RenderCameraGroup` also support context managers whose exit calls `close()`. No shutdown API calls `cudaDeviceReset()`: the CUDA primary context is shared with Torch/JAX. Jobs requiring process-exit-equivalent CUDA isolation still need separate processes.

## Reset workflow

1. Write rigid poses and velocities to `cuda_rigid_body_data`.
2. Clear `cuda_rigid_body_force` and `cuda_rigid_body_torque`.
3. Write articulation positions and velocities to `cuda_articulation_qpos` and `cuda_articulation_qvel`.
4. Clear `cuda_articulation_qf`.
5. Write drive targets to `cuda_articulation_target_qpos` and `cuda_articulation_target_qvel`.
6. Apply all reset buffers:
   - `gpu_apply_rigid_dynamic_data()`
   - `gpu_apply_rigid_dynamic_force()` / `gpu_apply_rigid_dynamic_torque()`
   - `gpu_apply_articulation_qpos()` / `gpu_apply_articulation_qvel()` / `gpu_apply_articulation_qf()`
   - `gpu_apply_articulation_root_pose()` / `gpu_apply_articulation_root_velocity()`
   - `gpu_apply_articulation_target_position()` / `gpu_apply_articulation_target_velocity()`
7. Call `gpu_update_articulation_kinematics()`.
8. Fetch state with the needed `gpu_fetch_*()` calls. Always include `gpu_fetch_articulation_link_pose()` before rendering or reading articulation-link rows from `cuda_rigid_body_data`; the kinematics update invalidates those public rows.
9. For full reset, call `physx_system.step()` and fetch again; for partial reset, do not advance physics for non-reset scenes.
10. Update rendering only if viewer or sensors exist. Normal Viewer rendering should use direct/staged transport, and direct sensors/offscreen capture should use `RenderSystemGroup` with CUDA pose buffers. Use `sync_poses_gpu_to_cpu()` only for explicit CPU debugging or Viewer `cpu-debug`.

## Step workflow

1. If the environment uses non-persistent rigid-body wrenches, clear stale `cuda_rigid_body_force` / `cuda_rigid_body_torque` rows at the start of step and apply the cleared buffers.
2. Compute action targets from already fetched state.
3. Write only buffers modified by this step; do not write unrelated state buffers. Common action buffers are:
   - `cuda_articulation_target_qpos`
   - `cuda_articulation_target_qvel`
   - `cuda_articulation_qf`
   - `cuda_rigid_body_force`
   - `cuda_rigid_body_torque`
4. Apply exactly the buffers modified by this step:
   - `cuda_articulation_target_qpos` -> `gpu_apply_articulation_target_position()`
   - `cuda_articulation_target_qvel` -> `gpu_apply_articulation_target_velocity()`
   - `cuda_articulation_qf` -> `gpu_apply_articulation_qf()`
   - `cuda_rigid_body_force` -> `gpu_apply_rigid_dynamic_force()` or `gpu_apply_rigid_dynamic_force(index_buffer)`
   - `cuda_rigid_body_torque` -> `gpu_apply_rigid_dynamic_torque()` or `gpu_apply_rigid_dynamic_torque(index_buffer)`
5. Call `physx_system.step()`.
6. If one control step contains multiple physics substeps and uses `cuda_articulation_qf`, reapply `gpu_apply_articulation_qf()` between substeps.
7. Fetch state with the needed `gpu_fetch_*()` calls.
8. Update viewer/render/sensors only if they exist. Normal Viewer rendering should use direct/staged transport, and direct sensors/offscreen capture should use `RenderSystemGroup` with CUDA pose buffers. Use `sync_poses_gpu_to_cpu()` only for explicit CPU debugging or Viewer `cpu-debug`.
9. Read observations, rewards, termination, or diagnostics after fetch/render update.

## Multi-GPU PhysX workflow

One `PhysxGpuSystem` is one PhysX scene on one GPU; PhysX never splits it across devices. A single GPU needs nothing from this section: `PhysxGpuSystem()` without a device uses the only visible GPU, as before. Scale out with one system per GPU, in either layout Isaac Sim / Isaac Lab use. For throughput prefer one process per GPU: every rank's host work (PhysX `simulate`/`fetchResults`, Python glue) then runs in parallel without a shared GIL, which is the layout Isaac Lab's multi-GPU training and JAX's GPU performance guide recommend.

1. **One process per GPU** (torchrun / Isaac Lab `--distributed` / `jax.distributed` style). A rank that sees only its own GPU (`CUDA_VISIBLE_DEVICES` set per rank by the launcher, or a container started with `docker run --gpus device=3`) is an ordinary single-GPU process: keep `PhysxGpuSystem()` without a device and use `"cuda"` tensors. The visible GPU is `cuda:0` there, so a host index such as `"cuda:3"` raises `failed to find device "cuda:3"`. When every rank sees all GPUs, rank `r` passes its device, `PhysxGpuSystem(f"cuda:{local_rank}")`, and calls `torch.cuda.set_device(local_rank)` for its own tensors: the default `"cuda"` is the first CUDA device in SAPIEN's (Vulkan) enumeration order, which can differ from Torch's `cuda:0` even on identical GPUs, and does not follow `torch.cuda.set_device()`. SAPIEN creates no CUDA context on devices a rank does not use. Torch ranks wrap the policy in `DistributedDataParallel`; JAX ranks call `jax.distributed.initialize(coordinator_address, num_processes, process_id, local_device_ids=[0])` when they see only their GPU (`[local_rank]` when they see all) and run one SPMD update over global arrays (example below).
2. **Several systems in one process** (omni.physx `sceneMultiGPUMode` style): create one `PhysxGpuSystem("cuda:k")` per GPU, each with its own scenes, then `gpu_init()` each. Each device gets its own PhysX CUDA context manager on its primary CUDA context (the one Torch and JAX use); closing one system leaves the others running. A device's manager stays alive until `sapien.physx.shutdown()`, so systems created later on that device reuse it. Meshes and materials may be shared: PhysX uploads geometry per scene. Build all scenes and call every `gpu_init()` from one thread.
   - Buffers of system `k` live on `cuda:k` (`torch.from_dlpack(system.cuda_rigid_body_data).device`); consume them there, there are no implicit peer copies. Index buffers, `copy_from` sources and `gpu_set_cuda_stream()` streams must belong to that device; other devices raise `RuntimeError`.
   - Drive each system from its own Python thread: every steady-state call (step, fetch, apply, compute, query, `wait_idle`, `close`) releases the GIL, non-indexed applies do not block the host, and calls into one system from several threads are serialized. JAX may be called from several threads: each thread dispatches its device's single-device jitted step, and one SPMD update over all devices runs after the threads joined (cross-device collectives need one multi-device executable).
   - Or step from one thread: set `PhysxSceneConfig.cpu_workers >= 1` before creating the systems, then `step_start()` every system before any `step_finish()`. With the default `cpu_workers = 0`, `step_start()` runs the whole step on the calling thread, so that loop serializes the GPUs. Fetch/apply calls raise between `step_start()` and `step_finish()`; the per-system fetch/apply glue still runs serially on that thread, so this is the slowest layout.

SAPIEN makes a system's device current only for the duration of each call and then restores the caller's current device, so `torch.cuda.current_device()` is unchanged by SAPIEN calls. With several GPUs in one process, create tensors on each system's device rather than relying on the current device.

JAX + Equinox, one process per GPU (each rank sees one GPU). The SAPIEN calls are the same as on one GPU; the JAX update all-reduces gradients across ranks:

```python
jax.distributed.initialize(coordinator_address, num_processes=world, process_id=rank,
                           local_device_ids=[0])
mesh = jax.make_mesh((world,), ("env",))
env_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("env"))
system = sapien.physx.PhysxGpuSystem()  # build scenes, then system.gpu_init()

for t in range(horizon):
    system.gpu_fetch_articulation_qpos()
    qpos = jax.dlpack.from_dlpack(system.cuda_articulation_qpos)  # fresh zero-copy view
    action, obs = act(model, qpos)            # single-device eqx.filter_jit; copies obs
    system.cuda_articulation_qf.copy_from(action)  # waits for `act` on the device
    system.gpu_apply_articulation_qf()
    system.step()
    buffer.append(obs)
batch = jax.make_array_from_process_local_data(env_sharding, jnp.stack(buffer, axis=1))
model, opt_state = update(model, opt_state, batch)  # eqx.filter_jit over global arrays
```

`copy_from(action)` also fences the next fetch: `action` comes from the program that read `qpos`, so the system's stream waits for that read before overwriting the buffer. When a step has nothing to copy back, call `system.gpu_wait_for(obs)` instead. Never donate arrays imported from SAPIEN (`donate_argnums`): XLA would write into SAPIEN's buffers. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (or `XLA_PYTHON_CLIENT_MEM_FRACTION`) so JAX leaves memory for PhysX, and call `gpu_init()` before the first JAX computation.

## Multi-GPU rendering workflow

One `RenderSystem` renders on one Vulkan device: the device it is created for, or the default render device when none is given. Pair each device's `PhysxGpuSystem` with render systems and one `RenderSystemGroup` on the same device, in the same two layouts as multi-GPU PhysX.

**One process per GPU** (fastest). A rank that sees only its GPU through `CUDA_VISIBLE_DEVICES` keeps the defaults: `PhysxGpuSystem()` and `RenderSystem()` both pick that GPU, although Vulkan still enumerates every GPU. When all GPUs stay visible, pass the same `f"cuda:{local_rank}"` to both: their defaults are chosen differently (`PhysxGpuSystem()` takes the first CUDA GPU in Vulkan order, `RenderSystem()` the CUDA GPU ranked best for rendering, presentation support first), so they can land on different GPUs, and neither follows Torch/JAX `cuda:0`. SAPIEN then creates no CUDA context on any other GPU.

**One thread per GPU in one process.** Build every scene, group and camera group and call every `gpu_init()` on one thread, then drive each device from its own thread:

```python
jobs = []
for k in range(torch.cuda.device_count()):
    device = f"cuda:{k}"
    physx_system = sapien.physx.PhysxGpuSystem(device)
    scenes = [sapien.Scene([physx_system, sapien.render.RenderSystem(device)]) for _ in range(n)]
    # build scenes and cameras, then physx_system.gpu_init()
    group = sapien.render.RenderSystemGroup([scene.render_system for scene in scenes])
    group.set_cuda_poses(physx_system.cuda_rigid_body_data)
    camera_group = group.create_camera_group(cameras, ["Color"])
    group.gpu_init()
    jobs.append((physx_system, group, camera_group))

def run(physx_system, group, camera_group):
    for _ in range(steps):
        physx_system.step()
        physx_system.gpu_fetch_rigid_dynamic_data()   # and gpu_fetch_articulation_link_pose()
        group.update_render()
        camera_group.take_picture()
        obs = jax.dlpack.from_dlpack(camera_group.get_picture_cuda("Color"))  # zero-copy
        action = policy(obs)                          # single-device jit on this GPU
        physx_system.cuda_articulation_target_qpos.copy_from(action)
        physx_system.gpu_apply_articulation_target_position()

threads = [threading.Thread(target=run, args=job) for job in jobs]
```

- `update_render()`, `take_picture()`, `set_cuda_pose()`, `gpu_init()` and `close()` release the GIL, so devices render concurrently; calls into one group (and its camera groups) from several threads are serialized. Groups use separate locks and render concurrently from separate threads: groups on different devices, and groups on one device that share no render system. Drive groups that share a render system from one thread.
- Stream order: the group's CUDA stream (`set_cuda_stream`, default the legacy default stream) must be the PhysX system's stream, so `update_render()` reads the poses the fetches wrote; another device's stream raises. DLPack exports of pictures order the consumer's stream after the group's stream. `take_picture()`'s copy into the picture buffers waits for all work already submitted to the group's stream, so a consumer of the previous pictures must be ordered on that stream before the next `take_picture()`: in the loop above `copy_from(action)` does it, because `action` comes from the program that read `obs` and PhysX and the group share the stream. Otherwise call `camera_group.gpu_wait_for(x)` with an output of that consumer. Writes to `cuda_poses` from another stream need the same fence before `update_render()` (or use `cuda_poses.copy_from(x)`).
- Materials, textures, cubemaps, meshes and loaded models are device-independent. Create them once and use them on every device; each device uploads its copy on first use (several threads may do that at once), and later edits (e.g. `material.base_color = ...`, `texture.upload(...)`) reach every copy. Edits are not ordered with renders in flight: edit shared resources and call `sapien.render.clear_cache()` only while no thread renders, e.g. before starting the render threads.
- A group's camera outputs (`camera_group.get_picture_cuda(...)`) are tensors on the group's device. Groups, windows and VR displays raise `RuntimeError` for render systems of another device; the Viewer and VR always render through the default render device.
- GPU-written render buffers belong to one device: `RenderCudaMeshComponent(..., device=...)` fixes its device at construction and raises when added to a scene of another device; a point cloud's CUDA arrays follow its scene's device; `RenderShapeTriangleMeshPart.get_cuda_vertices/get_cuda_triangles(device=None)` export the copy of the given device (default render device when `None`).

## Native trainers without Python (PufferLib 5.0)

Reference: `examples/pufferlib5` in the SAPIEN repository, 4096 environments each in PufferLib 5.0's native trainer: a continuous CartPole, and PufferLib's `robot_arm` task (Franka Panda pick and place) with SAPIEN replacing its hand-written CUDA physics while the task code (`robot_arm.h`) runs unchanged.

- Build against the C++ SDK (`sapien-sdk-<version>-linux_x86_64.tar.gz` from the release), not the wheel: `-std=c++20 -I<sdk>/include -I<sdk>/include/physx/include`, no `-D` flags; link `-L<sdk>/lib -lsapien -Wl,-rpath,<sdk>/lib`. CMake projects use `find_package(sapien)` with `CMAKE_PREFIX_PATH=<sdk>` and link `sapien::sapien`.
- Enable GPU PhysX with `PhysxDefault::EnableGPU()` before any PhysX object; it finds the runtime the SDK ships next to `libsapien.so`, so neither the build nor the trainer needs Python. Do not `dlopen` libcuda or the runtime yourself.
- Trainers that compile everything as one nvcc C++17 translation unit (PufferLib 5.0) cannot include SAPIEN's C++20/PhysX headers: build the scene in a separate C++20 library with a C interface, and keep only C declarations and CUDA kernels in the environment file.
- Build articulations from components (`PhysxArticulationLinkComponent::Create(parent)`, joint type/anchor poses/limits/friction/drives, link mass/inertia/center of mass); the URDF loader and the actor/articulation builders are Python-only. Configure every joint's type, anchors, limits and drives before adding the link entities to a scene: PhysX ignores joint motion changes on an articulation already in a scene (SAPIEN logs `setMotion() not allowed while the articulation is in a scene`).
- Many environments with contacts: set `PhysxSceneConfig::numScenes` and `withSharedScene` through `PhysxDefault::setSceneConfig` before creating the system, give each environment its own `Scene`, and put shared static geometry (the ground) into one scene marked with `PhysxSystemGpu::markSceneShared` before it gets a body. Collision filtering per shape uses `setCollisionGroups({word0, word1, 0, 0})`: two shapes collide when one's word0 meets the other's word1.
- Contact impulses: create `gpuCreateContactPairImpulseQuery` / `gpuCreateContactBodyImpulseQuery` once after `gpuInit()` (results are in the order of the pairs/bodies passed) and run them each step with `synchronize = false`, so the impulses land on the system's stream for the environment's kernels.
- One `PhysxGpuSystem` holds all environments. In the step, move data between the trainer's GPU buffers and SAPIEN's `gpuGet*CudaHandle()` buffers with kernels on the trainer's stream (`gpuSetCudaStream`), and use whole-buffer `gpuApply*`/`gpuFetch*` calls; indexed applies synchronize the stream for index validation.
- `PhysxSystemGpu::step()` waits for PhysX on the host, so the environment step cannot be recorded into a CUDA graph (PhysX fails with `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`). Graph the policy and training steps around it instead; for PufferLib 5.0 apply the example's `pufferlib-env-capturable.patch` and define `PUF_ENV_CAPTURABLE 0` in the environment.

## Collision and scene isolation

- Prefer PhysX GPU environment IDs when available:
  - Managed mode: declare `PhysxSceneConfig.num_scenes` before creating the system; SAPIEN then assigns each scene a unique env ID, at the latest when its first body is added. `set_environment_id()` raises; duplicates cannot occur. Manual mode (`num_scenes` unset): number scenes yourself with `scene.set_environment_id(env_id)` before the scene gets any body; an unnumbered scene is env 0, and duplicates are legal — several Scenes sharing one ID collide as one environment.
  - Bodies with the same non-negative env ID collide with each other; `environment_id` is the raw ID, `get_broadphase_environment_id(scene)` the shifted value PhysX receives.
  - Declare `with_shared_scene` and call `scene.set_shared_environment()` on the one scene holding bodies every env must collide with, such as a single ground plane. It works in both modes, reports `environment_id == -1`, and costs no `num_scenes` slot.
- `PhysxGpuSystem.set_scene_offset(scene, offset)` offsets bodies in the shared PhysX scene; call it before adding bodies when you need spatial separation or when env IDs are unavailable. It cannot separate infinite planes: without env IDs, add `scene.add_ground()` once for all scenes, not once per scene.
- Use `sapien.physx.PhysxCollisionShape.set_collision_groups([word0, word1, word2, word3])` for shape-level type/affinity or ignore filtering, not as the primary env-isolation mechanism when env IDs exist.
- In SAPIEN GPU collision-group filtering:
  - `word0` and `word1` are contact type and affinity.
  - `word2` is ignore group.
  - `word3` packs a scene ID in the upper 16 bits and an ignore ID in the lower 16 bits.
  - ID `0xffff` is shared: as a scene ID it collides with all scene IDs, and as an ignore ID it does not suppress collisions.
  - Older SAPIEN env-isolation code may use `word3`; prefer PhysX env IDs on current builds.

## Common mistakes

- Calling `gpu_init()` before all bodies, articulations, and static terrain/height fields are built.
- Creating a `RenderSystem` for pure physics environments.
- Creating sensors outside the post-`gpu_init()` sensor/render phase.
- Looking for `sapien.physx.GpuInverseKinematicsSolver` or `sapien.physx.gpu_inverse_kinematics`; SAPIEN has no IK solver and these do not exist.
- Passing CPU, non-contiguous, non-`int32`, cross-device, or PhysX-internal GPU index buffers to indexed GPU APIs.
- Treating the padded `cuda_articulation_jacobian.shape` as the valid matrix shape; use `cuda_articulation_jacobian_shape` or `articulation.get_jacobian_shape()` and account for link-COM linear rows.
- Reading `cuda_*` buffers before fetch.
- Writing `cuda_*` buffers without apply.
- Recreating `sapien.CudaArray.torch()` views repeatedly.
- Caching a JAX view of a SAPIEN buffer across fetches. JAX treats arrays as immutable and gets no stream dependency for later fetches; take `jax.dlpack.from_dlpack(system.cuda_*)` after every fetch.
- Passing arrays imported from SAPIEN to a jitted function with `donate_argnums`; XLA may write the result into SAPIEN's buffer.
- Reading a cached Torch view on a stream other than the system's stream without re-exporting it (`torch.from_dlpack(system.cuda_*)` on the consumer stream) or synchronizing; only the export carries the stream dependency.
- Writing a SAPIEN buffer from a JAX array by building a Torch view of the JAX array and copying on an unrelated stream; use `system.cuda_*.copy_from(jax_array)`, which waits for the producer and keeps it alive.
- Calling `gpu_fetch_*`/`gpu_apply_*` between `step_start()` and `step_finish()`; they raise until the step is finished.
- Forgetting `wxyz` quaternion order.
- Calling all apply functions in the normal step path and overwriting simulated state with stale buffers.
- Calling `gpu_update_articulation_kinematics()` after replay/reset state restoration and rendering immediately without `gpu_fetch_articulation_link_pose()`. Rigid actors written directly into `cuda_rigid_body_data` will move while articulation links remain visually stale because `RenderSystemGroup` performs no implicit fetch.
- Calling `sync_poses_gpu_to_cpu()` for normal Viewer rendering, training, reset, step, eval video, sensors, or offscreen capture; it downloads all poses to CPU and should be reserved for explicit CPU debugging or Viewer `cpu-debug`.
- Using `scene.update_render()` / `RenderSystem.step()` alone for GPU-PhysX camera capture; it reads CPU entity poses and renders stale dynamic bodies.
- Calling `set_local_pose()` on a `'static'` or `'cuda'`-mode camera in a `RenderCameraGroup`; `gpu_init()` seals those camera transforms for GPU ownership and the setter raises. Use `'cpu'` mode for host-driven cameras, or move `'cuda'`-mode cameras through `camera_group.cuda_poses`/`set_cuda_pose`.
- Adding `scene.update_render()`, discarded warm-up captures, or a second `update_render()` to the grouped capture loop. `RenderSystemGroup.update_render()` performs the bidirectional Vulkan/CUDA semaphore handoff and owns every grouped transform, so one pose write, one group update, and one capture per frame is the contract.
- Calling `update_render()` or capturing before `RenderSystemGroup.gpu_init()`, or creating camera groups or calling `set_pose_mode` after it; the lifecycle is configure (including pose mode), `gpu_init()`, then steady state.
- Moving a CPU-owned static body (no CUDA pose source), point cloud, or `'static'`-mode light, or modifying a body's `visibility`, `shading_mode`, or `cast_shadow`, after `gpu_init()`; those snapshots and draw states are sealed and tampering raises (at the setter or at `RenderSystemGroup.update_render()` / `scene.update_render()`).
- Recreating `RenderCameraGroup` every frame to move a free camera. `BatchedRenderSystem::mCameraBatches` retains every created batch, so this accumulates GPU/Vulkan resources; create once and use direct `RenderCameraComponent` capture after the ordered camera/body updates.
- Shipping a SAPIEN GPU container without pre-baking `$HOME/.sapien/physx/<version>/`, so every fresh `docker run` re-downloads `physxgpu-linux-clang.zip`; bake the extracted library into the image (see "Pre-bake the PhysX GPU library into Docker images" above).
- Expecting `step_start()` loops over several GPU systems to overlap their GPUs with the default `cpu_workers = 0`; set `PhysxSceneConfig.cpu_workers >= 1` before creating the systems, or step each system from its own thread (or process, the fastest layout).
- Relying on a SAPIEN call to leave its system's device current (for example creating `torch.zeros(..., device="cuda")` afterwards); SAPIEN restores the caller's current device, so with several visible GPUs create tensors on the system's device. With one visible GPU, `"cuda"` is that GPU.
- Calling `scene.add_ground()` in every scene of a `PhysxGpuSystem` without environment IDs (no `num_scenes`, no `set_environment_id()`). `set_scene_offset()` cannot separate infinite planes, so every plane touches every environment's bodies: PhysX overflows its contact buffer each step, drops contacts, and bodies fall through the ground. Declare `num_scenes`, or add the ground once for all scenes.
