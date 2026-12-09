"""Batched ray tracing: the `rt_batch` pack renders a whole RenderCameraGroup.

Every test below drives a camera group whose cameras use `RenderConfig("rt_batch")`, and
checks the properties the batched path must keep from the per-camera path: agreement with
rasterization on geometry, exact environment isolation, GPU-sourced poses, live light and
material edits, hard shadows, picture formats, misuse errors and point clouds.
"""

import tempfile
import unittest
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import sapien

try:
    import torch
except ImportError:  # pragma: no cover - the batched pictures are CUDA buffers
    torch = None

SIZE = 64


def batch_config(**properties) -> "sapien.render.RenderConfig":
    """A `rt_batch` config with the visibility tier: one primary ray, no lighting."""
    config = sapien.render.RenderConfig("rt_batch", preset="visibility")
    config["spp"] = 1
    for name, value in properties.items():
        config[name] = value
    return config


def make_scene(ambient: float = 0.0) -> "sapien.Scene":
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()])
    scene.set_ambient_light([ambient] * 3)
    return scene


def add_box(scene: "sapien.Scene", pose: "sapien.Pose", color: Sequence[float],
            half_size: float = 0.4) -> None:
    builder = scene.create_actor_builder()
    builder.add_box_visual(half_size=[half_size] * 3,
                           material=sapien.render.RenderMaterial(
                               base_color=[*color, 1.0]))
    builder.set_initial_pose(pose)
    builder.build_kinematic()


def render_group(cameras: List["sapien.render.RenderCameraComponent"],
                 pictures: Sequence[str]) -> Tuple["sapien.render.RenderSystemGroup",
                                                   "sapien.render.RenderCameraGroup"]:
    systems = []
    for camera in cameras:
        system = camera.entity.scene.render_system
        if system not in systems:
            systems.append(system)
    group = sapien.render.RenderSystemGroup(systems)
    camera_group = group.create_camera_group(cameras, list(pictures))
    group.gpu_init()
    return group, camera_group


def picture(camera_group: "sapien.render.RenderCameraGroup", name: str) -> np.ndarray:
    """Host copy of a group picture. The DLPack export orders the copy after the frame on the
    current stream, and the temporary view dies here so the group can close."""
    tensor = torch.from_dlpack(camera_group.get_picture_cuda(name))
    result = tensor.cpu().numpy()
    del tensor
    return result


def setUpModule() -> None:
    if torch is None or not torch.cuda.is_available():
        raise unittest.SkipTest("batched pictures are CUDA buffers: requires CUDA-enabled Torch")


class TestBatchAgreesWithRaster(unittest.TestCase):
    def test_depth_and_segmentation_match_the_raster_pack(self) -> None:
        """Visibility-tier Depth and Segmentation must match the raster default pack's
        Position depth and Segmentation, except on silhouette edges."""
        scene = make_scene(ambient=0.5)
        scene.add_ground(0.0)
        add_box(scene, sapien.Pose([0.0, 0.0, 0.6]), [0.8, 0.2, 0.2])
        add_box(scene, sapien.Pose([0.0, 1.2, 0.2]), [0.2, 0.8, 0.2], half_size=0.2)
        pose = sapien.Pose([-3.0, 0.0, 1.2], [0.9, 0.0, 0.42, 0.0])

        raster_config = sapien.render.RenderConfig("default")
        raster_camera = scene.add_camera("raster", SIZE, SIZE, 1.0, 0.05, 30.0,
                                         render_config=raster_config)
        raster_camera.entity.pose = pose
        batch_camera = scene.add_camera("batch", SIZE, SIZE, 1.0, 0.05, 30.0,
                                        render_config=batch_config())
        batch_camera.entity.pose = pose

        scene.update_render()
        raster_camera.take_picture()
        raster_position = raster_camera.get_picture("Position").copy()
        raster_segmentation = raster_camera.get_picture("Segmentation").copy()

        group, camera_group = render_group([batch_camera], ["Depth", "Segmentation"])
        try:
            group.update_render()
            camera_group.take_picture()
            depth = picture(camera_group, "Depth")[0]
            segmentation = picture(camera_group, "Segmentation")[0].copy()
        finally:
            group.close()
            scene.close()

        # Depth is linear depth in metres, positive in front, 0 where the ray missed
        batch_depth = depth
        raster_depth = raster_position[..., 2]
        valid = raster_depth < -1e-4
        self.assertGreater(np.count_nonzero(valid), SIZE * SIZE // 4)

        scale = 30.0
        error = np.abs(batch_depth - np.abs(raster_depth)) / max(scale, 1e-6)
        differing = np.count_nonzero((error > 0.02) & valid)
        self.assertLessEqual(differing / SIZE / SIZE, 0.01,
                             f"{differing} of {SIZE * SIZE} pixels differ by over 2% of far")

        self.assertEqual(np.count_nonzero(segmentation[..., 0]),
                         np.count_nonzero(raster_segmentation[..., 0]))
        self.assertLessEqual(
            np.count_nonzero(segmentation[..., 0] != raster_segmentation[..., 0]) / SIZE / SIZE,
            0.01)


class TestBatchEnvironments(unittest.TestCase):
    def test_markers_stay_in_their_environment(self) -> None:
        """Three scenes, each with its own camera; a red marker exists only in scene 1."""
        colors = [[0.9, 0.1, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9]]
        scenes = []
        cameras = []
        for index in range(3):
            scene = make_scene(ambient=1.0)
            add_box(scene, sapien.Pose([0.0, 0.0, 0.0]), [0.5, 0.5, 0.5])
            if index == 1:
                add_box(scene, sapien.Pose([0.9, -0.9, 0.0]), colors[0], half_size=0.2)
            camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                      render_config=batch_config())
            camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
            scenes.append(scene)
            cameras.append(camera)

        group, camera_group = render_group(cameras, ["Albedo"])
        try:
            group.update_render()
            camera_group.take_picture()
            albedo = picture(camera_group, "Albedo")
        finally:
            group.close()
            for scene in scenes:
                scene.close()

        # the marker's red is present only in environment 1
        marker = albedo[..., 0] > albedo[..., 1] + 0.25
        self.assertGreater(np.count_nonzero(marker[1]), 20)
        self.assertEqual(np.count_nonzero(marker[0]), 0)
        self.assertEqual(np.count_nonzero(marker[2]), 0)

    def test_two_cameras_of_one_environment_agree(self) -> None:
        """Two cameras on the same scene must see the same colours from the same pose."""
        scene = make_scene(ambient=1.0)
        add_box(scene, sapien.Pose([0.0, 0.0, 0.0]), [0.2, 0.7, 0.3])
        pose = sapien.Pose([-3.0, 0.0, 0.5])
        first = scene.add_camera("first", SIZE, SIZE, 1.0, 0.05, 20.0,
                                 render_config=batch_config())
        first.entity.pose = pose
        second = scene.add_camera("second", SIZE, SIZE, 1.0, 0.05, 20.0,
                                  render_config=batch_config())
        second.entity.pose = pose

        group, camera_group = render_group([first, second], ["Albedo"])
        try:
            group.update_render()
            camera_group.take_picture()
            albedo = picture(camera_group, "Albedo")
        finally:
            group.close()
            scene.close()

        np.testing.assert_allclose(albedo[0], albedo[1], atol=1e-5)

    def test_ambient_changed_after_init_reaches_every_environment(self) -> None:
        """Two output scenes, each the base scene plus a shared one, so both resolve to a scene
        group of several systems. One batched renderer serves every environment: an upload
        between the per-scene ambient refreshes would leave the later environments stale."""
        def base_scene(ambient: float) -> "sapien.Scene":
            scene = make_scene(ambient=ambient)
            add_box(scene, sapien.Pose([0.0, 0.0, 0.0]), [1.0, 1.0, 1.0], half_size=0.5)
            return scene

        shared_render = sapien.render.RenderSystem()
        shared_render.batched_render_shared = True
        shared_scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), shared_render])

        first, second = base_scene(0.5), base_scene(0.5)
        cameras = [scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                    render_config=sapien.render.RenderConfig("rt_batch"))
                   for scene in (first, second)]
        for camera in cameras:
            camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        group = sapien.render.RenderSystemGroup(
            [first.render_system, second.render_system, shared_render])
        camera_group = group.create_camera_group(cameras, ["Color"])
        try:
            group.gpu_init()
            group.update_render()
            camera_group.take_picture()
            before = picture(camera_group, "Color")[..., SIZE // 2, SIZE // 2, 0].copy()
            # both scenes resolve through the same shared system, so both hold several
            self.assertAlmostEqual(float(before[0]), float(before[1]), delta=2.0)

            # every changed environment must reach the one renderer upload
            first.set_ambient_light([0.9, 0.9, 0.9])
            second.set_ambient_light([0.02, 0.02, 0.02])
            group.update_render()
            camera_group.take_picture()
            after = picture(camera_group, "Color")[..., SIZE // 2, SIZE // 2, 0].astype(np.float32)
        finally:
            group.close()
            for scene in (first, second, shared_scene):
                scene.close()

        # gamma 2.2 of 0.9 and 0.02: 243 and 43 of 255, while the stale 0.5 is 186
        self.assertGreater(float(after[0]), 200.0, f"the first environment lit up: {after}")
        self.assertLess(float(after[1]), 80.0, f"the second environment went dark: {after}")


class TestBatchPoses(unittest.TestCase):
    def test_cuda_camera_pose_changes_the_picture(self) -> None:
        scene = make_scene(ambient=1.0)
        add_box(scene, sapien.Pose([0.0, 0.0, 0.0]), [0.9, 0.2, 0.2])
        add_box(scene, sapien.Pose([1.4, -1.4, 0.0]), [0.2, 0.2, 0.9], half_size=0.3)
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                  render_config=batch_config())
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        group = sapien.render.RenderSystemGroup([scene.render_system])
        camera_group = group.create_camera_group([camera], ["Albedo"])
        camera_group.set_pose_mode(camera, "cuda")
        group.gpu_init()
        try:
            group.update_render()
            camera_group.take_picture()
            before = picture(camera_group, "Albedo")[0].copy()

            camera_group.set_cuda_pose(camera, sapien.Pose([-3.0, 1.6, 0.9]))
            group.update_render()
            camera_group.take_picture()
            after = picture(camera_group, "Albedo")[0]
            self.assertGreater(np.abs(after - before).mean(), 1e-3)
        finally:
            group.close()
            scene.close()


    def test_cpu_camera_pose_and_odd_size(self) -> None:
        """A cpu-mode camera uploads its moved pose at update_render(); sizes need not be
        multiples of the 8x8 workgroup."""
        width, height = 37, 29
        scene = make_scene(ambient=1.0)
        add_box(scene, sapien.Pose([0.0, 0.0, 0.0]), [0.9, 0.2, 0.2])
        camera = scene.add_camera("camera", width, height, 1.0, 0.05, 20.0,
                                  render_config=batch_config())
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        group = sapien.render.RenderSystemGroup([scene.render_system])
        camera_group = group.create_camera_group([camera], ["Segmentation"])
        camera_group.set_pose_mode(camera, "cpu")
        group.gpu_init()
        try:
            group.update_render()
            camera_group.take_picture()
            before = picture(camera_group, "Segmentation")[0, ..., 1] > 0
            self.assertEqual(before.shape, (height, width))

            # the camera's left is +y: moving the camera to -y puts the box on the image's left
            camera.entity.pose = sapien.Pose([-3.0, -1.0, 0.0])
            group.update_render()
            camera_group.take_picture()
            after = picture(camera_group, "Segmentation")[0, ..., 1] > 0
        finally:
            group.close()
            scene.close()

        columns = np.arange(width)[None, :]
        self.assertGreater(before.sum(), 10)
        self.assertGreater(after.sum(), 10)
        self.assertLess(float((columns * after).sum() / after.sum()),
                        float((columns * before).sum() / before.sum()) - 3.0)


class TestBatchGpuBodies(unittest.TestCase):
    def test_body_moved_through_the_cuda_pose_buffer_moves_in_the_picture(self) -> None:
        """A PhysX GPU body rendered by a batch group follows its row of the CUDA pose buffer."""
        sapien.physx.enable_gpu()
        device = sapien.Device("cuda")
        physx = sapien.physx.PhysxGpuSystem(device)
        render_system = sapien.render.RenderSystem(device)
        scene = sapien.Scene([physx, render_system])
        scene.set_ambient_light([1.0, 1.0, 1.0])
        builder = scene.create_actor_builder()
        builder.add_box_collision(half_size=[0.3] * 3)
        builder.add_box_visual(half_size=[0.3] * 3,
                               material=sapien.render.RenderMaterial(
                                   base_color=[0.9, 0.1, 0.1, 1.0]))
        builder.initial_pose = sapien.Pose([0.0, 0.0, 0.0])
        actor = builder.build()
        body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                  render_config=batch_config())
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        physx.gpu_init()
        group = sapien.render.RenderSystemGroup([render_system])
        camera_group = group.create_camera_group([camera], ["Segmentation"])
        group.set_cuda_poses(physx.cuda_rigid_body_data)
        group.gpu_init()
        # the pose rows are the buffer's content, not the bodies' initial poses: write them
        poses = torch.from_dlpack(physx.cuda_rigid_body_data)

        def place(y: float) -> None:
            poses[body.gpu_pose_index, :7] = torch.tensor(
                [0.0, y, 0.0, 1.0, 0.0, 0.0, 0.0], device=poses.device)
            torch.cuda.synchronize(poses.device)

        try:
            place(0.0)
            group.update_render()
            camera_group.take_picture()
            before = picture(camera_group, "Segmentation")[0, ..., 1] > 0

            # +y is the camera's left: the box must move towards column 0
            place(1.0)
            group.update_render()
            camera_group.take_picture()
            after = picture(camera_group, "Segmentation")[0, ..., 1] > 0
        finally:
            del poses
            group.close()
            scene.close()

        self.assertGreater(np.count_nonzero(before), 20)
        self.assertGreater(np.count_nonzero(after), 20)
        columns = np.arange(SIZE)[None, :]
        before_column = float((columns * before).sum() / before.sum())
        after_column = float((columns * after).sum() / after.sum())
        self.assertLess(after_column, before_column - 5.0)


class TestBatchLighting(unittest.TestCase):
    def test_light_colour_change_after_gpu_init_changes_color(self) -> None:
        scene = make_scene(ambient=0.0)
        add_box(scene, sapien.Pose([0.0, 0.0, 0.0]), [1.0, 1.0, 1.0])
        light = scene.add_directional_light([0.2, 0.4, -1.0], [0.5, 0.5, 0.5], shadow=False)
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                  render_config=sapien.render.RenderConfig("rt_batch"))
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        group, camera_group = render_group([camera], ["Color"])
        try:
            group.update_render()
            camera_group.take_picture()
            dim = picture(camera_group, "Color")[0, ..., :3].astype(np.float32).copy()

            light.set_color([3.0, 3.0, 3.0])
            group.update_render()
            camera_group.take_picture()
            bright = picture(camera_group, "Color")[0, ..., :3].astype(np.float32)
            # 6x the radiance is about 2.26x after the default gamma-2.2 tone mapping
            self.assertGreater(dim.mean(), 1.0)
            self.assertGreater(bright.mean(), 1.8 * dim.mean())
        finally:
            group.close()
            scene.close()

    def test_material_edits_after_gpu_init_change_color(self) -> None:
        scene = make_scene(ambient=1.0)
        material = sapien.render.RenderMaterial(base_color=[1.0, 0.0, 0.0, 1.0])
        builder = scene.create_actor_builder()
        builder.add_box_visual(half_size=[0.4] * 3, material=material)
        builder.build_kinematic()
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                  render_config=sapien.render.RenderConfig("rt_batch"))
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        group, camera_group = render_group([camera], ["Color"])
        try:
            def centre() -> np.ndarray:
                group.update_render()
                camera_group.take_picture()
                return picture(camera_group, "Color")[0, SIZE // 2, SIZE // 2, :3].astype(np.float32)

            red = centre()
            self.assertGreater(red[0], red[2] + 50.0)
            material.base_color = [0.0, 0.0, 1.0, 1.0]
            blue = centre()
            self.assertGreater(blue[2], blue[0] + 50.0)
            # textures[] is sized at gpu_init(); the group keeps rendering after the error
            white = np.full((2, 2, 4), 255, np.uint8)
            material.base_color_texture = sapien.render.RenderTexture2D(white, "R8G8B8A8Unorm")
            with self.assertRaisesRegex(RuntimeError, "texture"):
                centre()
            material.set_base_color_texture(None)
            again = centre()
            self.assertGreater(again[2], again[0] + 50.0)
        finally:
            group.close()
            scene.close()

    def test_pbr_tier_lights_the_coat(self) -> None:
        """A black base without base specular under a clear coat, lit from the camera: in the
        pbr tier only the coat's lobe reflects the light back."""
        def centre(coat_weight: float) -> np.ndarray:
            scene = make_scene(ambient=0.0)
            material = sapien.render.RenderMaterial(base_color=[0.0, 0.0, 0.0, 1.0],
                                                    specular_weight=0.0)
            material.coat_weight = coat_weight
            material.coat_roughness = 0.3
            builder = scene.create_actor_builder()
            builder.add_box_visual(half_size=[0.4] * 3, material=material)
            builder.build_kinematic()
            scene.add_directional_light([1.0, 0.0, 0.0], [3.0, 3.0, 3.0], shadow=False)
            camera = scene.add_camera(
                "camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                render_config=sapien.render.RenderConfig("rt_batch", preset="pbr"))
            camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
            group, camera_group = render_group([camera], ["Color"])
            try:
                group.update_render()
                camera_group.take_picture()
                return picture(camera_group, "Color")[0, SIZE // 2, SIZE // 2, :3].astype(np.float32)
            finally:
                group.close()
                scene.close()

        self.assertLess(float(centre(0.0).max()), 5.0)
        self.assertGreater(float(centre(1.0).min()), 30.0)

    def test_pbr_ground_stays_lit_toward_the_horizon(self) -> None:
        """A rough ground lit from straight above, seen from 0.5 m at 5 degrees below the
        horizon: its diffuse base gets what the rough specular lobe does not reflect, nearly all
        the light even at grazing, so the far ground is as bright as the near ground."""
        scene = make_scene(ambient=0.0)
        scene.add_ground(0.0, render_material=sapien.render.RenderMaterial(
            base_color=[0.6, 0.6, 0.6, 1.0], roughness=0.9), render_half_size=[200, 200])
        scene.add_directional_light([0.0, 0.0, -1.0], [3.0, 3.0, 3.0], shadow=False)
        pitch = np.radians(5.0)
        camera = scene.add_camera(
            "camera", SIZE, SIZE, 1.0, 0.05, 500.0,
            render_config=sapien.render.RenderConfig("rt_batch", preset="pbr"))
        camera.entity.pose = sapien.Pose([0.0, 0.0, 0.5],
                                         [np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0])
        group, camera_group = render_group([camera], ["Color"])
        try:
            group.update_render()
            camera_group.take_picture()
            color = picture(camera_group, "Color")[0, ..., :3].astype(np.float32).mean(axis=-1)
        finally:
            group.close()
            scene.close()
        # the horizon is at row 27; rows 29 to 31 see the ground 2.5 to 4.5 degrees below it
        far = float(color[29:32].mean())
        near = float(color[-8:].mean())
        self.assertGreater(near, 50.0)
        self.assertGreater(far, 0.9 * near)

    def test_shadows_darken_the_ground_under_an_occluder(self) -> None:
        scene = make_scene(ambient=0.1)
        scene.add_ground(0.0)
        # a box above the ground and a light straight down: its shadow is the square below it
        add_box(scene, sapien.Pose([0.0, 0.0, 0.6]), [0.9, 0.9, 0.9], half_size=0.2)
        scene.add_directional_light([0.0, 0.0, -1.0], [3.0, 3.0, 3.0], shadow=False)
        # looking at the origin from 31 degrees above the horizon
        pose = sapien.Pose([-2.5, 0.0, 1.5], [0.9637, 0.0, 0.2669, 0.0])

        def color(config: "sapien.render.RenderConfig", name: str) -> np.ndarray:
            camera = scene.add_camera(name, SIZE, SIZE, 1.0, 0.05, 20.0, render_config=config)
            camera.entity.pose = pose
            group, camera_group = render_group([camera], ["Color"])
            try:
                group.update_render()
                camera_group.take_picture()
                return picture(camera_group, "Color")[0, ..., :3].astype(np.float32)
            finally:
                group.close()

        try:
            unshadowed = color(sapien.render.RenderConfig("rt_batch"), "unshadowed")
            shadowed_config = sapien.render.RenderConfig("rt_batch")
            shadowed_config["shadows"] = True
            shadowed = color(shadowed_config, "shadowed")
        finally:
            scene.close()

        darker = (unshadowed - shadowed).max(axis=-1) > 30.0
        self.assertGreater(np.count_nonzero(darker), 20, "the shadow must be visible")
        self.assertLessEqual(float((shadowed - unshadowed).max()), 1.0,
                             "a shadow ray only removes light")


class TestBatchNormalMaps(unittest.TestCase):
    """A 30-degree tilt of the shading normal must shade like the same tilt of the geometry: the
    BSDF is evaluated in the (tangent, bitangent, normal) frame, which has to stay orthonormal
    around the mapped normal."""

    TILT = np.radians(30.0)
    # the -x face of the cube, whose tangent is (0, -1, 0): the mapped normal tilts toward -y,
    # as the face's own normal does when the box turns +30 degrees about +z. The camera's centre
    # ray (along +x from y = z = -0.3) lands in that face either way.
    CAMERA = sapien.Pose([-3.0, -0.3, -0.3])
    # travelling 60 degrees off the face normal: the half vector with the camera direction is the
    # tilted normal, so the highlight peaks there
    LIGHT = [np.cos(np.radians(60.0)), np.sin(np.radians(60.0)), 0.0]

    def shade(self, turn_box: bool) -> np.ndarray:
        """Centre pixel of a glossy metal box face. With `turn_box` the box itself is turned 30
        degrees about +z; otherwise it faces the camera and a constant normal map supplies the
        same tilt of the shading normal. The light and the camera stay put, so the centre ray,
        the light and the shading frame agree exactly between the two."""
        angle = self.TILT if turn_box else 0.0
        scene = make_scene(ambient=0.0)
        material = sapien.render.RenderMaterial(base_color=[0.9, 0.9, 0.9, 1], metallic=1.0,
                                                roughness=0.3)
        if not turn_box:
            # the texel (sin, 0, cos) tilts the mapped normal 30 degrees along the tangent (8-bit
            # quantization moves it by under 0.3 degrees)
            normal = [0.5 + 0.5 * np.sin(self.TILT), 0.5, 0.5 * (1.0 + np.cos(self.TILT)), 1.0]
            texel = np.round(np.array([[normal]]) * 255.0).astype(np.uint8)
            material.normal_texture = sapien.render.RenderTexture2D(texel, "R8G8B8A8Unorm",
                                                                    filter_mode="nearest")
        builder = scene.create_actor_builder()
        builder.add_box_visual(half_size=[1.0] * 3, material=material)
        actor = builder.build_kinematic()
        actor.set_pose(
            sapien.Pose([0.0, 0.0, 0.0], [np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]))
        scene.add_directional_light(self.LIGHT, [0.02, 0.02, 0.02], shadow=False)
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                  render_config=sapien.render.RenderConfig("rt_batch",
                                                                           preset="pbr"))
        camera.entity.pose = self.CAMERA
        group, camera_group = render_group([camera], ["Color"])
        try:
            group.update_render()
            camera_group.take_picture()
            return picture(camera_group, "Color")[0, SIZE // 2, SIZE // 2, :3].astype(np.float32)
        finally:
            group.close()
            scene.close()

    def test_a_normal_map_shades_like_the_tilted_geometry(self) -> None:
        """With the frame re-orthogonalized the mapped normal gives the highlight of the turned
        box (8-bit 124 here; the untilted face is 5). Evaluating the tilted BSDF on the untilted
        tangent frame -- the tangent stays half inside the mapped normal's tangent plane -- put
        that highlight about 600 times too dark."""
        mapped = self.shade(turn_box=False)
        turned = self.shade(turn_box=True)
        self.assertGreater(float(turned.mean()), 20.0, str(turned))
        np.testing.assert_allclose(mapped, turned, atol=6.0, err_msg=str((mapped, turned)))


class TestBatchFormats(unittest.TestCase):
    def test_default_color_is_uint8_and_float_is_available(self) -> None:
        scene = make_scene(ambient=1.0)
        add_box(scene, sapien.Pose([0.0, 0.0, 0.0]), [0.8, 0.3, 0.1])

        default_camera = scene.add_camera("default", SIZE, SIZE, 1.0, 0.05, 20.0,
                                         render_config=sapien.render.RenderConfig("rt_batch"))
        default_camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        float_config = sapien.render.RenderConfig("rt_batch")
        float_config.picture_formats = {"Color": "r32g32b32a32Sfloat"}
        float_camera = scene.add_camera("float", SIZE, SIZE, 1.0, 0.05, 20.0,
                                        render_config=float_config)
        float_camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        group = sapien.render.RenderSystemGroup([scene.render_system])
        default_group = group.create_camera_group([default_camera], ["Color"])
        float_group = group.create_camera_group([float_camera], ["Color"])
        group.gpu_init()
        try:
            group.update_render()
            default_group.take_picture()
            float_group.take_picture()
            default_picture = picture(default_group, "Color")
            float_picture = picture(float_group, "Color")
        finally:
            group.close()
            scene.close()

        self.assertGreater(int(default_picture[..., :3].max()), 50, "the box must be lit")
        self.assertEqual(default_picture.dtype, np.uint8)
        self.assertEqual(float_picture.dtype, np.float32)
        self.assertEqual(default_picture.shape, (1, SIZE, SIZE, 4))

        # the same image after quantization
        expected = np.round(np.clip(float_picture, 0.0, 1.0) * 255.0)
        self.assertLessEqual(
            float(np.abs(default_picture.astype(np.float32) - expected).max()), 1.0)


class TestBatchMisuse(unittest.TestCase):
    def test_mismatched_configs_and_sizes_raise(self) -> None:
        scene = make_scene(ambient=1.0)
        first = scene.add_camera("first", SIZE, SIZE, 1.0, 0.05, 20.0,
                                 render_config=batch_config())
        second = scene.add_camera("second", SIZE + 8, SIZE, 1.0, 0.05, 20.0,
                                  render_config=batch_config())
        third = scene.add_camera("third", SIZE, SIZE, 1.0, 0.05, 20.0,
                                 render_config=sapien.render.RenderConfig("rt_batch"))
        with sapien.render.RenderSystemGroup([scene.render_system]) as group:
            with self.assertRaisesRegex(RuntimeError, "same width and height"):
                group.create_camera_group([first, second], ["Color"])
            with self.assertRaisesRegex(RuntimeError, "equal render config"):
                group.create_camera_group([first, third], ["Color"])
        scene.close()

    def test_mixing_kinds_raises(self) -> None:
        scene = make_scene(ambient=1.0)
        batch_camera = scene.add_camera("batch", SIZE, SIZE, 1.0, 0.05, 20.0,
                                        render_config=batch_config())
        raster_camera = scene.add_camera("raster", SIZE, SIZE, 1.0, 0.05, 20.0)
        with sapien.render.RenderSystemGroup([scene.render_system]) as group:
            with self.assertRaisesRegex(RuntimeError, "equal render config"):
                group.create_camera_group([batch_camera, raster_camera], ["Color"])
        scene.close()

    def test_per_camera_paths_and_unknown_property_raise(self) -> None:
        scene = make_scene(ambient=1.0)
        add_box(scene, sapien.Pose([0.0, 0.0, 0.0]), [0.8, 0.2, 0.2])
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                  render_config=batch_config())
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        # a batched pack has no per-camera renderer and no per-camera properties
        with self.assertRaisesRegex(RuntimeError, "batched ray tracing"):
            camera.take_picture()
        with self.assertRaisesRegex(RuntimeError, "batched ray tracing"):
            camera.get_picture("Color")
        with self.assertRaisesRegex(RuntimeError, "batched ray tracing"):
            camera.set_property("exposure", 2.0)

        # an undeclared parameter is rejected when it is assigned, before any group exists
        with self.assertRaisesRegex(RuntimeError, 'rt_batch.*no parameter "not_declared"'):
            batch_config(not_declared=1)

        group, camera_group = render_group([camera], ["Color"])
        try:
            group.update_render()
            camera_group.take_picture()
            self.assertEqual(picture(camera_group, "Color").shape, (1, SIZE, SIZE, 4))
        finally:
            group.close()
            scene.close()


class TestBatchPointCloud(unittest.TestCase):
    def test_point_cloud_renders(self) -> None:
        scene = make_scene(ambient=1.0)
        cloud = sapien.render.RenderPointCloudComponent(1)
        cloud.set_vertices(np.array([[0.0, 0.0, 0.0]], np.float32))
        cloud.set_attribute("color", np.array([[1.0, 0.0, 0.0, 1.0]], np.float32))
        cloud.set_attribute("scale", np.array([0.3], np.float32))
        entity = sapien.Entity()
        entity.add_component(cloud)
        scene.add_entity(entity)

        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                  render_config=batch_config())
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
        group, camera_group = render_group([camera], ["Albedo", "Segmentation"])
        try:
            group.update_render()
            camera_group.take_picture()
            albedo = picture(camera_group, "Albedo")[0]
        finally:
            group.close()
            scene.close()

        center = albedo[SIZE // 2, SIZE // 2]
        self.assertGreater(float(center[0]), float(center[1]) + 0.3)


class TestBatchAlphaShadows(unittest.TestCase):
    """`rt_batch` applies the material alpha mode both to the camera's coverage and to shadow
    rays: a MASK cut-out must not cast a shadow, and a BLEND surface covers its alpha fraction."""

    def _ground_colour(self, occluder: "sapien.render.RenderMaterial | None") -> np.ndarray:
        scene = make_scene(ambient=0.0)
        scene.add_ground(0.0)
        if occluder is not None:
            builder = scene.create_actor_builder()
            builder.add_box_visual(half_size=[0.3, 0.3, 0.05], material=occluder)
            builder.set_initial_pose(sapien.Pose([0.0, 0.0, 0.6]))
            builder.build_kinematic()
        scene.add_directional_light([0.0, 0.0, -1.0], [3.0, 3.0, 3.0], shadow=True)
        config = sapien.render.RenderConfig("rt_batch", preset="lambert")
        config["shadows"] = True
        config["spp"] = 4
        camera = scene.add_camera(
            "camera", SIZE, SIZE, 1.0, 0.05, 20.0, render_config=config)
        camera.entity.pose = sapien.Pose([-2.5, 0.0, 1.5], [0.9637, 0.0, 0.2669, 0.0])
        group, camera_group = render_group([camera], ["Color"])
        try:
            group.update_render()
            camera_group.take_picture()
            colour = picture(camera_group, "Color")[0]
        finally:
            group.close()
            scene.close()
        return colour

    @staticmethod
    def _patch(colour: np.ndarray) -> float:
        return float(colour[SIZE // 2 - 4:SIZE // 2 + 4,
                            SIZE // 2 - 4:SIZE // 2 + 4, :3].mean())

    def test_a_mask_cut_out_does_not_cast_a_shadow(self) -> None:
        # the base colour factor is opaque; the texture's alpha cuts every texel out under MASK
        pixels = np.zeros((2, 2, 4), np.uint8)
        pixels[..., :3] = 255
        mask = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 1.0], roughness=1.0)
        mask.alpha_mode = "mask"
        mask.base_color_texture = sapien.render.RenderTexture2D(pixels, "R8G8B8A8Unorm")
        with_mask = self._patch(self._ground_colour(mask))
        clear = self._patch(self._ground_colour(None))
        self.assertGreater(clear, 30.0)
        self.assertGreater(with_mask, 0.8 * clear,
                           f"a fully cut-out MASK surface must not shadow (clear={clear}, "
                           f"masked={with_mask})")

    def test_a_blend_surface_covers_only_its_alpha_fraction(self) -> None:
        blend = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 0.5], roughness=1.0)
        blend.alpha_mode = "blend"
        half = self._patch(self._ground_colour(blend))
        clear = self._patch(self._ground_colour(None))
        self.assertGreater(clear, 30.0)
        # half the shadow samples pass through: the patch keeps a large part of the light
        self.assertGreater(half, 0.25 * clear,
                           f"a 50% BLEND surface must pass half the shadow rays "
                           f"(clear={clear}, blend={half})")
        self.assertLess(half, 0.95 * clear,
                        f"a 50% BLEND surface must still block some shadow rays "
                        f"(clear={clear}, blend={half})")


# one quad facing -x, in OBJ's 1-based indices
QUAD_VERTICES = """v 0 -1 -1
v 0 1 -1
v 0 1 1
v 0 -1 1
"""


def stacked_quads(count: int) -> tuple[str, str]:
    """`count` coincident quads and their materials. Distinct materials are what makes the importer
    keep one mesh per layer, i.e. several geometries of the model's single BLAS instance, which is
    what a body carrying stacked visuals looks like."""
    obj = "mtllib stacked.mtl\n"
    for layer in range(count):
        base = 1 + 4 * layer
        obj += (f"o layer{layer}\nusemtl layer{layer}\n{QUAD_VERTICES}"
                f"f {base} {base + 2} {base + 1}\nf {base} {base + 3} {base + 2}\n")
    mtl = "".join(f"newmtl layer{layer}\nKd 1 1 1\nKa 0 0 0\nillum 2\n"
                  for layer in range(count))
    return obj, mtl


class TestBatchStackedAlpha(unittest.TestCase):
    """Two coincident BLEND shapes of one body draw their coverage independently: the camera sees
    through, and light reaches a surface behind, only when both draws pass, so a 50% pair keeps a
    quarter. Keying the draw by the TLAS instance, which every shape of a body shares, made the
    two shapes take the same decision and behave like a single one."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self._directory.cleanup()

    def _mesh(self, count: int) -> str:
        obj, mtl = stacked_quads(count)
        (Path(self._directory.name) / "stacked.mtl").write_text(mtl)
        path = Path(self._directory.name) / f"stacked_{count}.obj"
        path.write_text(obj)
        return str(path)

    @staticmethod
    def _blend_material() -> "sapien.render.RenderMaterial":
        material = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 0.5], roughness=1.0)
        material.alpha_mode = "blend"
        # a coincident quad must cover a shadow ray from either side
        material.two_sided = True
        return material

    def test_a_coincident_blend_pair_leaves_a_quarter_of_the_pixels_uncovered(self) -> None:
        scene = make_scene(ambient=0.0)
        builder = scene.create_actor_builder()
        builder.add_visual_from_file(self._mesh(2), material=self._blend_material())
        builder.build_kinematic()
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                  render_config=batch_config())
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        group, camera_group = render_group([camera], ["Segmentation"])
        try:
            group.update_render()
            camera_group.take_picture()
            segmentation = picture(camera_group, "Segmentation")[0]
        finally:
            group.close()
            scene.close()

        covered = segmentation[..., 1] > 0
        # the quad spans +/-1 m at 3 m, i.e. about +/-19 px around the centre; read well inside it
        window = covered[SIZE // 2 - 10:SIZE // 2 + 10, SIZE // 2 - 10:SIZE // 2 + 10]
        # every pixel draws independently: 400 samples put the standard error of the uncovered
        # fraction (0.25) at 0.022, far from the 0.5 one shared draw leaves
        self.assertAlmostEqual(float((~window).mean()), 0.25, delta=0.08,
                               msg="a 50% pair leaves 0.25 uncovered, not 0.5")

    def test_a_coincident_blend_pair_passes_a_quarter_of_the_light(self) -> None:
        def patch(count: int) -> float:
            scene = make_scene(ambient=0.0)
            scene.add_ground(0.0)
            builder = scene.create_actor_builder()
            # laid flat 0.6 m above the ground, 1 m across: a light straight down casts the
            # plate's shadow onto the patch the camera reads through the plate's footprint
            builder.add_visual_from_file(
                self._mesh(count), scale=[0.5, 0.5, 0.5],
                material=self._blend_material())
            builder.set_initial_pose(
                sapien.Pose([0.0, 0.0, 0.6], [0.7071068, 0.0, 0.7071068, 0.0]))
            builder.build_kinematic()
            scene.add_directional_light([0.0, 0.0, -1.0], [3.0, 3.0, 3.0], shadow=True)
            config = sapien.render.RenderConfig("rt_batch", preset="lambert")
            config["shadows"] = True
            # each sample draws both shapes' shadow decisions again, so more samples average the
            # 0.25 pass fraction instead of its per-pixel tone-mapped draws
            config["spp"] = 8
            camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 20.0,
                                      render_config=config)
            camera.entity.pose = sapien.Pose([-2.5, 0.0, 1.5], [0.9637, 0.0, 0.2669, 0.0])
            group, camera_group = render_group([camera], ["Color"])
            try:
                group.update_render()
                camera_group.take_picture()
                colour = picture(camera_group, "Color")[0]
            finally:
                group.close()
                scene.close()
            return float(colour[SIZE // 2 - 4:SIZE // 2 + 4,
                                SIZE // 2 - 4:SIZE // 2 + 4, :3].mean())

        one = patch(1)
        two = patch(2)
        self.assertGreater(one, 30.0, "the ground under one 50% plate must be lit")
        # A 50% plate passes half the light; each pixel averages its 8 samples before the gamma
        # curve, so its patch is E[(k/8)^(1/2.2)] for k ~ Bin(8, 0.5) of a clear one. The coincident
        # pair passes 0.5 * 0.5 (k ~ Bin(8, 0.25)), about 0.68 of the one-plate patch; two shapes
        # that share one draw leave the ratio at 1. 64 pixels of 8 samples put the sampling error
        # near 0.04.
        ratio = two / max(one, 1e-6)
        self.assertLess(ratio, 0.8,
                        f"two stacked 50% shapes pass a quarter of the light "
                        f"(one={one}, two={two})")
        self.assertGreater(ratio, 0.45,
                           f"two stacked 50% shapes still pass some light "
                           f"(one={one}, two={two})")


class TestBatchPointCloudShadows(unittest.TestCase):
    """A point is a sphere inside a bounding box, and its shadow ray must solve the sphere exactly
    as the camera ray does. The box of a point's own visible surface is a candidate on every
    shadow ray that leaves through it, so treating any box candidate as blocking left every lit
    point lit by ambient and emission only."""

    def _centre_colour(self, shadows: bool, name: str) -> np.ndarray:
        scene = make_scene(ambient=0.0)
        cloud = sapien.render.RenderPointCloudComponent(1)
        cloud.set_vertices(np.array([[0.0, 0.0, 0.0]], np.float32))
        cloud.set_attribute("color", np.array([[1.0, 1.0, 1.0, 1.0]], np.float32))
        cloud.set_attribute("scale", np.array([0.4], np.float32))
        entity = sapien.Entity()
        entity.add_component(cloud)
        scene.add_entity(entity)
        # The camera looks slightly down at the point from (-3, 0, 0.5), so the centre pixel hits
        # the sphere at (-0.395, 0, 0.066): 5 mm inside the box's -x face. A light travelling along
        # the surface normal's opposite makes that point's shadow ray leave the box at t = 5.5 mm,
        # past the ray's 1 mm start, so only the sphere test can let it pass.
        scene.add_directional_light([0.9864, 0.0, -0.1644], [3.0, 3.0, 3.0])
        config = sapien.render.RenderConfig("rt_batch")
        config["shadows"] = shadows
        camera = scene.add_camera(name, SIZE, SIZE, 1.0, 0.05, 20.0, render_config=config)
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.5], [0.9966, 0.0, 0.0825, 0.0])
        group, camera_group = render_group([camera], ["Color"])
        try:
            group.update_render()
            camera_group.take_picture()
            return picture(camera_group, "Color")[0, SIZE // 2, SIZE // 2, :3].astype(np.float32)
        finally:
            group.close()
            scene.close()

    def test_a_point_does_not_shadow_itself(self) -> None:
        lit = self._centre_colour(False, "lit")
        shadowed = self._centre_colour(True, "shadowed")
        self.assertGreater(float(lit.max()), 30.0, "the point must be lit without shadows")
        np.testing.assert_allclose(shadowed, lit, atol=2.0,
                                   err_msg="the ray leaving a point's surface must pass")


if __name__ == "__main__":
    unittest.main()
