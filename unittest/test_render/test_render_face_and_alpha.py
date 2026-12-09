"""Regression tests for mirrored instances, raster normals of front and back faces, two-sided
shadow casting, alpha modes, the catcher's geometric AOVs, the CPU ray tracer's motion history,
and the batched renderer's picture sizing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import sapien

try:
    import torch
except ImportError:  # pragma: no cover - grouped rendering needs CUDA-enabled Torch
    torch = None

SIZE = 96

# a closed cube of half size 0.4, wound counter-clockwise when seen from outside
CUBE = """v -0.4 -0.4 -0.4
v 0.4 -0.4 -0.4
v 0.4 0.4 -0.4
v -0.4 0.4 -0.4
v -0.4 -0.4 0.4
v 0.4 -0.4 0.4
v 0.4 0.4 0.4
v -0.4 0.4 0.4
f 1 4 3
f 1 3 2
f 5 6 7
f 5 7 8
f 1 2 6
f 1 6 5
f 2 3 7
f 2 7 6
f 3 4 8
f 3 8 7
f 4 1 5
f 4 5 8
"""

# one open quad facing +z
QUAD = """v -0.5 -0.5 0
v 0.5 -0.5 0
v 0.5 0.5 0
v -0.5 0.5 0
f 1 2 3
f 1 3 4
"""


def write_mesh(directory: str, name: str, content: str) -> Path:
    path = Path(directory) / name
    path.write_text(content)
    return path


def rt_config(pack: str = "rt", spp: int = 16,
              depth: int = 4) -> "sapien.render.RenderConfig":
    config = sapien.render.RenderConfig(pack)
    config["spp"] = spp
    if "maxDepth" in config:
        config["maxDepth"] = depth
    config.denoiser = "none"
    return config


class TestMirroredInstances(unittest.TestCase):
    """A cube is symmetric under x -> -x: a negative x scale must render exactly like the plain one.

    Vulkan decides front/back facing in object space, so a mirroring instance transform does not
    flip the winding; an inside test that XORs a negative determinant renders the cube's interior.
    """

    def _mean_colour(self, pack: str, scale: list[float], path: Path) -> np.ndarray:
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.3, 0.3, 0.3])
            scene.add_directional_light([1.0, 0.5, -1.0], [2.0, 2.0, 2.0])
            if pack == "shadow_catcher":
                scene.add_ground(-0.6)  # the first render shape is the catcher
            builder = scene.create_actor_builder()
            builder.add_visual_from_file(
                str(path),
                scale=scale,
                material=sapien.render.RenderMaterial(
                    base_color=[0.8, 0.3, 0.2, 1.0], roughness=0.6
                ),
            )
            box = builder.build_kinematic()
            box.set_pose(sapien.Pose([0.0, 0.0, 0.0], [0.92388, 0.0, 0.0, 0.38268]))
            camera = scene.add_camera(
                "camera", SIZE, SIZE, 1.0, 0.1, 20.0, render_config=rt_config(pack)
            )
            camera.entity.pose = sapien.Pose([-3.0, 0.0, 1.0], [0.976, 0.0, 0.2164, 0.0])
            scene.update_render()
            camera.take_picture()
            picture = camera.get_picture("HdrColor")
            segmentation = camera.get_picture("Segmentation")[..., 1]
            box_id = box.per_scene_id
        mask = segmentation == box_id
        self.assertGreater(int(mask.sum()), 50, "the cube must be visible")
        return picture[mask, :3].mean(axis=0)

    def test_mirrored_cube_renders_like_the_plain_one_in_ray_tracing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_mesh(directory, "cube.obj", CUBE)
            for pack in ("rt", "shadow_catcher"):
                with self.subTest(pack=pack):
                    plain = self._mean_colour(pack, [1.0, 1.0, 1.0], path)
                    mirrored = self._mean_colour(pack, [-1.0, 1.0, 1.0], path)
                    self.assertGreater(float(plain.max()), 0.05)
                    np.testing.assert_allclose(mirrored, plain, rtol=0.1, atol=0.02)


class TestBatchedMirroredInstances(unittest.TestCase):
    def setUp(self) -> None:
        if torch is None or not torch.cuda.is_available():
            self.skipTest("batched pictures are CUDA buffers: requires CUDA-enabled Torch")

    def test_mirrored_cube_renders_like_the_plain_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_mesh(directory, "cube.obj", CUBE)

            def shade(scale: list[float]) -> np.ndarray:
                scene = sapien.Scene(
                    [sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()]
                )
                scene.set_ambient_light([0.3, 0.3, 0.3])
                scene.add_directional_light([1.0, 0.5, -1.0], [2.0, 2.0, 2.0])
                builder = scene.create_actor_builder()
                builder.add_visual_from_file(
                    str(path),
                    scale=scale,
                    material=sapien.render.RenderMaterial(
                        base_color=[0.8, 0.3, 0.2, 1.0], roughness=0.6
                    ),
                )
                builder.build_kinematic().set_pose(
                    sapien.Pose([0.0, 0.0, 0.0], [0.92388, 0.0, 0.0, 0.38268])
                )
                camera = scene.add_camera(
                    "camera", SIZE, SIZE, 1.0, 0.1, 20.0,
                    render_config=sapien.render.RenderConfig("rt_batch", preset="pbr"),
                )
                camera.entity.pose = sapien.Pose([-3.0, 0.0, 1.0], [0.976, 0.0, 0.2164, 0.0])
                group = sapien.render.RenderSystemGroup([scene.render_system])
                camera_group = group.create_camera_group([camera], ["Color", "Segmentation"])
                group.gpu_init()
                group.update_render()
                camera_group.take_picture()
                color = torch.from_dlpack(camera_group.get_picture_cuda("Color"))
                segmentation = torch.from_dlpack(camera_group.get_picture_cuda("Segmentation"))
                color = color.cpu().numpy()[0][..., :3].astype(np.float32) / 255.0
                mask = segmentation.cpu().numpy()[0][..., 1] > 0
                del segmentation
                group.close()
                scene.close()
                self.assertGreater(int(mask.sum()), 50, "the cube must be visible")
                return color[mask].mean(axis=0)

            plain = shade([1.0, 1.0, 1.0])
            mirrored = shade([-1.0, 1.0, 1.0])
        self.assertGreater(float(plain.max()), 0.05)
        np.testing.assert_allclose(mirrored, plain, rtol=0.1, atol=0.03)


def tilted_patch(scene: sapien.Scene, x0: float, normal: list[float],
                 two_sided: bool = False) -> sapien.Entity:
    """A flat 1 m square at z = 0 from x = x0, wound to face +z, whose vertex normals are all
    `normal`: a smoothed mesh's normals tilt like this next to a crease, as at a step's nosing."""
    vertices = np.array([[x0, -0.5, 0], [x0 + 1, -0.5, 0], [x0 + 1, 0.5, 0], [x0, 0.5, 0]],
                        np.float32)
    normals = np.tile(np.asarray(normal, np.float32) / np.linalg.norm(normal), (4, 1))
    material = sapien.render.RenderMaterial(base_color=[0.8, 0.8, 0.8, 1], roughness=1.0,
                                            specular_weight=0.0)
    material.two_sided = two_sided
    body = sapien.render.RenderBodyComponent()
    body.attach(sapien.render.RenderShapeTriangleMesh(
        vertices, np.array([[0, 1, 2], [0, 2, 3]], np.uint32), normals,
        np.zeros((4, 2), np.float32), material))
    entity = sapien.Entity()
    entity.add_component(body)
    scene.add_entity(entity)
    return entity


class TestRasterFaceNormals(unittest.TestCase):
    """The deferred raster pack shades a front face with its own normal even where the
    interpolated normal points away from the camera, and a back face with the other side's."""

    @staticmethod
    def _brightness(light_direction: list[float], camera_pose: sapien.Pose,
                    patches: list[tuple[float, list[float], bool]]) -> list[float]:
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.add_directional_light(light_direction, [2.0, 2.0, 2.0], shadow=False)
            entities = [tilted_patch(scene, *patch) for patch in patches]
            config = sapien.render.RenderConfig("default")
            config["ambientOcclusionStrength"] = 0.0
            camera = scene.add_camera("camera", SIZE, SIZE, 0.9, 0.05, 50.0,
                                      render_config=config)
            camera.entity.pose = camera_pose
            scene.update_render()
            camera.take_picture()
            color = camera.get_picture("Color")[..., :3].mean(axis=-1)
            segmentation = camera.get_picture("Segmentation")[..., 1]
            return [float(color[segmentation == entity.per_scene_id].mean())
                    for entity in entities]

    def test_normals_tilted_away_from_the_camera_stay_lit(self) -> None:
        """Two patches lit from straight above, seen from above at a low angle: one's normals tilt
        60 degrees toward the camera, the other's away from it. Lambert shading under light from
        above is the same for both."""
        pitch = np.arctan2(0.8, 3.3)  # from (-1.5, 0, 0.8) toward (1.8, 0, 0)
        toward, away = self._brightness(
            [0.0, 0.0, -1.0],
            sapien.Pose([-1.5, 0.0, 0.8], [np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]),
            [(0.0, [-0.866, 0.0, 0.5], False), (1.2, [0.866, 0.0, 0.5], False)])
        self.assertGreater(toward, 0.3)
        self.assertAlmostEqual(away, toward, delta=0.02 * toward)

    def test_a_back_face_takes_the_other_sides_normal(self) -> None:
        """A two-sided patch seen from below is lit by light from below, not from above."""
        pitch = -np.arctan2(0.8, 2.0)  # from (-1.5, 0, -0.8) toward (0.5, 0, 0)
        pose = sapien.Pose([-1.5, 0.0, -0.8], [np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0])
        patch = [(0.0, [0.0, 0.0, 1.0], True)]
        (from_below,) = self._brightness([0.0, 0.0, 1.0], pose, patch)
        (from_above,) = self._brightness([0.0, 0.0, -1.0], pose, patch)
        self.assertGreater(from_below, 0.3)
        self.assertLess(from_above, 0.05 * from_below)


class TestOpenSheetShadows(unittest.TestCase):
    """A two-sided open sheet occludes what lies behind it in `rt` and `shadow_catcher`; a
    one-sided face is invisible from behind to path and shadow rays alike, at any coverage."""

    def _floor_patch(
        self,
        pack: str,
        path: Path,
        two_sided: bool | None,
        sheet_alpha: float = 1.0,
        visibility: float = 1.0,
    ) -> tuple[float, float]:
        """Radiance and alpha of a floor patch below a sheet at the origin. The quad's front
        faces +z while the light points down, so a shadow ray meets the sheet's back face."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.add_directional_light([0.0, 0.0, -1.0], [3.0, 3.0, 3.0], shadow=True)
            floor_builder = scene.create_actor_builder()
            floor_builder.add_box_visual(
                half_size=[3.0, 3.0, 0.05],
                material=sapien.render.RenderMaterial(
                    base_color=[1, 1, 1, 1], roughness=1.0, specular_weight=0.0
                ),
            )
            # the first render shape is the catcher of that pack
            floor_builder.build_kinematic().set_pose(sapien.Pose([0.0, 0.0, -0.05]))
            if two_sided is not None:
                sheet_builder = scene.create_actor_builder()
                material = sapien.render.RenderMaterial(base_color=[0.5, 0.5, 0.5, sheet_alpha])
                material.two_sided = two_sided
                sheet_builder.add_visual_from_file(str(path), material=material)
                sheet = sheet_builder.build_kinematic()
                sheet.set_pose(sapien.Pose([0.0, 0.0, 0.5]))
                sheet.find_component_by_type(
                    sapien.render.RenderBodyComponent
                ).visibility = visibility
            camera = scene.add_camera(
                "camera", SIZE, SIZE, 1.2, 0.05, 20.0, render_config=rt_config(pack)
            )
            camera.entity.pose = sapien.Pose([-1.5, 0.0, 0.25], [0.9961947, 0.0, 0.0871557, 0.0])
            scene.update_render()
            camera.take_picture()
            picture = camera.get_picture("HdrColor")
        patch = picture[SIZE // 2 - 4 : SIZE // 2 + 4, SIZE // 2 - 6 : SIZE // 2 + 6]
        # the catcher paints no radiance of its own: its alpha is the shadowness it measured
        return float(patch[..., :3].mean()), float(patch[..., 3].mean())

    def test_a_two_sided_open_sheet_shadows_the_floor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_mesh(directory, "quad.obj", QUAD)
            for pack in ("rt", "shadow_catcher"):
                with self.subTest(pack=pack):
                    unshadowed, unshadowed_alpha = self._floor_patch(pack, path, None)
                    shadowed, shadowed_alpha = self._floor_patch(pack, path, True)
                    if pack == "rt":
                        self.assertGreater(unshadowed, 0.3)
                        self.assertLess(shadowed, 0.6 * unshadowed)
                    else:
                        self.assertLess(unshadowed_alpha, 0.05)
                        self.assertGreater(shadowed_alpha, 0.6)

    def test_a_one_sided_open_sheet_is_invisible_from_its_back_face(self) -> None:
        """A one-sided sheet lit from behind neither darkens the floor nor shadows it, exactly
        like the path rays that look through it. Blocking only the covered part of that back
        face made lights and camera disagree: at 25% coverage the floor lost a quarter of its
        light, and an almost invisible sheet (1% coverage) cast a 99% shadow."""
        with tempfile.TemporaryDirectory() as directory:
            path = write_mesh(directory, "quad.obj", QUAD)
            for pack in ("rt", "shadow_catcher"):
                with self.subTest(pack=pack):
                    unshadowed, unshadowed_alpha = self._floor_patch(pack, path, None)
                    for sheet in ({"sheet_alpha": 1.0}, {"sheet_alpha": 0.75},
                                  {"visibility": 0.25}):
                        lit, alpha = self._floor_patch(pack, path, False, **sheet)
                        if pack == "rt":
                            self.assertAlmostEqual(lit, unshadowed, delta=0.03 * unshadowed)
                        else:
                            self.assertAlmostEqual(alpha, unshadowed_alpha, delta=0.05)


class TestAlphaModes(unittest.TestCase):
    """base_color.a follows the material's alpha mode, and a texture's alpha cannot re-open an
    OPAQUE surface."""

    def _coverage(self, alpha_mode: str, base_alpha: float, texture_alpha: float) -> float:
        with sapien.Scene() as scene:
            scene.set_ambient_light([1.0, 1.0, 1.0])
            material = sapien.render.RenderMaterial(base_color=[0.8, 0.3, 0.2, base_alpha])
            material.alpha_mode = alpha_mode
            if texture_alpha < 1.0:
                pixels = np.zeros((4, 4, 4), np.uint8)
                pixels[..., :3] = 200
                pixels[..., 3] = int(round(texture_alpha * 255))
                material.base_color_texture = sapien.render.RenderTexture2D(
                    pixels, "R8G8B8A8Unorm"
                )
            builder = scene.create_actor_builder()
            builder.add_box_visual(half_size=[0.4] * 3, material=material)
            builder.build_kinematic()
            camera = scene.add_camera(
                "camera", SIZE, SIZE, 1.0, 0.1, 20.0, render_config=rt_config("rt", spp=4)
            )
            camera.entity.pose = sapien.Pose([-1.2, 0.0, 0.0])
            scene.update_render()
            camera.take_picture()
            segmentation = camera.get_picture("Segmentation")[..., 1]
        visible = int((segmentation > 0).sum())
        return visible / float(SIZE * SIZE)

    def test_opaque_ignores_the_base_colour_alpha(self) -> None:
        opaque = self._coverage("opaque", 1.0, 1.0)
        self.assertGreater(opaque, 0.1)
        self.assertAlmostEqual(self._coverage("opaque", 0.2, 1.0), opaque, delta=0.01)

    def test_opaque_ignores_the_base_colour_texture_alpha(self) -> None:
        opaque = self._coverage("opaque", 1.0, 1.0)
        self.assertAlmostEqual(self._coverage("opaque", 1.0, 0.0), opaque, delta=0.01)

    def test_mask_cuts_out_below_the_cutoff(self) -> None:
        self.assertGreater(self._coverage("mask", 1.0, 1.0), 0.1)
        self.assertLess(self._coverage("mask", 0.2, 1.0), 0.01)
        self.assertLess(self._coverage("mask", 1.0, 0.0), 0.01)

    def test_blend_keeps_the_alpha_as_coverage(self) -> None:
        self.assertGreater(self._coverage("blend", 1.0, 1.0), 0.1)
        self.assertLess(self._coverage("blend", 0.0, 1.0), 0.01)


class TestRayTracingConsistency(unittest.TestCase):
    def test_one_sided_sheet_does_not_bias_light_sampling(self) -> None:
        """A single-sided back face is ignored by both path and shadow rays: NEE, BSDF and MIS
        must estimate the same environment-lit floor instead of giving it three different values."""
        results = []
        for mode in ("nee", "bsdf", "mis"):
            with tempfile.TemporaryDirectory() as directory:
                path = write_mesh(directory, "quad.obj", QUAD)
                with sapien.Scene() as scene:
                    scene.set_ambient_light([0, 0, 0])
                    floor = scene.create_actor_builder()
                    floor.add_box_visual(
                        half_size=[3, 3, 0.05],
                        material=sapien.render.RenderMaterial(
                            base_color=[1, 1, 1, 1], specular_weight=0, roughness=1
                        ),
                    )
                    floor.build_kinematic().set_pose(sapien.Pose([0, 0, -0.05]))
                    sheet = scene.create_actor_builder()
                    sheet.add_visual_from_file(str(path), material=[0.5, 0.5, 0.5, 1])
                    sheet.build_kinematic().set_pose(sapien.Pose([0, 0, 0.5]))
                    emitter = scene.create_actor_builder()
                    emitter.add_box_visual(
                        half_size=[0.5] * 3,
                        material=sapien.render.RenderMaterial(
                            emission=[1, 1, 1, 4], base_color=[0, 0, 0, 1]
                        ),
                    )
                    emitter.build_kinematic().set_pose(sapien.Pose([0, 0, 2]))
                    # the three estimators agree only up to Monte Carlo noise: 128 spp brings
                    # their spread under 1% (32 spp leaves about 10%)
                    cfg = rt_config("rt", spp=128)
                    cfg["lightSampling"] = mode
                    camera = scene.add_camera(
                        "camera", SIZE, SIZE, 1.2, 0.05, 20, render_config=cfg
                    )
                    camera.entity.pose = sapien.Pose(
                        [-1.5, 0, 0.25], [0.9961947, 0, 0.0871557, 0]
                    )
                    scene.update_render()
                    camera.take_picture()
                    image = camera.get_picture("HdrColor")
                    results.append(float(image[SIZE // 2 - 4:SIZE // 2 + 4,
                                                  SIZE // 2 - 6:SIZE // 2 + 6, :3].mean()))
        self.assertGreater(min(results), 0.0)
        self.assertAlmostEqual(results[0], results[1], delta=max(results) * 0.08)
        self.assertAlmostEqual(results[2], results[0], delta=max(results) * 0.08)

    def test_transparent_pass_through_does_not_consume_max_depth(self) -> None:
        """A two-sided fully uncovered box must not hide a wall behind it just because the
        camera path has to cross two surfaces before reaching the wall."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.2] * 3)
            wall = scene.create_actor_builder()
            wall.add_box_visual(half_size=[0.05, 2, 2], material=[0.8, 0.8, 0.8, 1])
            wall_actor = wall.build_kinematic()
            wall_actor.set_pose(sapien.Pose([2, 0, 0]))
            wall_id = wall_actor.per_scene_id
            transparent = sapien.render.RenderMaterial(base_color=[1, 1, 1, 0])
            transparent.alpha_mode = "blend"
            transparent.two_sided = True
            sheet = scene.create_actor_builder()
            sheet.add_box_visual(half_size=[0.4] * 3, material=transparent)
            sheet.build_kinematic()
            cfg = rt_config("rt", spp=1, depth=1)
            camera = scene.add_camera("camera", SIZE, SIZE, 1, 0.1, 20, render_config=cfg)
            camera.entity.pose = sapien.Pose([-3, 0, 0])
            scene.update_render()
            camera.take_picture()
            depth = camera.get_picture("Depth")
            segmentation = camera.get_picture("Segmentation")
        self.assertAlmostEqual(float(depth[SIZE // 2, SIZE // 2]), 4.95, delta=0.02)
        self.assertEqual(int(segmentation[SIZE // 2, SIZE // 2, 1]), wall_id)


class TestShadowCatcherGeometricAovs(unittest.TestCase):
    def test_unshadowed_catcher_pixels_report_the_geometry(self) -> None:
        """The catcher writes zero alpha where nothing shadows it; the geometric AOVs must still
        describe its surface instead of staying zero."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.3, 0.3, 0.3])
            scene.add_directional_light([0.3, 0.2, -1.0], [2.0, 2.0, 2.0])
            ground = scene.add_ground(0.0)
            builder = scene.create_actor_builder()
            builder.add_box_visual(half_size=[0.2] * 3)
            box = builder.build_kinematic()
            box.set_pose(sapien.Pose([0.0, 0.0, 0.2]))
            camera = scene.add_camera(
                "camera", SIZE, SIZE, 1.0, 0.1, 20.0, render_config=rt_config("shadow_catcher")
            )
            camera.entity.pose = sapien.Pose([0.0, 0.0, 3.0], [0.7071068, 0.0, 0.7071068, 0.0])
            scene.update_render()
            camera.take_picture()
            segmentation = camera.get_picture("Segmentation")[..., 1]
            position = camera.get_picture("Position")
            ground_id = ground.per_scene_id
        ground_pixels = segmentation == ground_id
        # the camera sees only the ground and the box: most pixels are ground, and a catcher pixel
        # outside a shadow must report the ground too (it used to report the empty id 0)
        self.assertGreater(int(ground_pixels.sum()), 0.7 * SIZE * SIZE)
        self.assertGreater(float(np.abs(position[ground_pixels, 2]).min()), 0.5)


class TestCpuRayTracingMotionHistory(unittest.TestCase):
    def test_an_unrendered_move_does_not_report_motion_after_an_idle_frame(self) -> None:
        """MotionVector is measured per scene render version: after a move that was not rendered
        and an idle update_render(), the box reports no motion."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.3, 0.3, 0.3])
            builder = scene.create_actor_builder()
            builder.add_box_visual(half_size=[0.4] * 3)
            box = builder.build_kinematic()
            box.set_pose(sapien.Pose([0.0, 0.0, 0.0]))
            camera = scene.add_camera(
                "camera", SIZE, SIZE, 1.0, 0.1, 20.0, render_config=rt_config("rt", spp=1)
            )
            camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
            scene.update_render()
            camera.take_picture()

            box.set_pose(sapien.Pose([0.0, -0.3, -0.2]))
            scene.update_render()  # the move, no picture
            scene.update_render()  # idle
            camera.take_picture()
            motion = camera.get_picture("MotionVector")
            segmentation = camera.get_picture("Segmentation")[..., 1]
        mask = segmentation > 0
        self.assertGreater(int(mask.sum()), 50)
        np.testing.assert_allclose(motion[mask], 0.0, atol=1e-3)


class TestBatchedPictureSizing(unittest.TestCase):
    def setUp(self) -> None:
        if torch is None or not torch.cuda.is_available():
            self.skipTest("batched pictures are CUDA buffers: requires CUDA-enabled Torch")

    def test_an_eight_bit_picture_does_not_shrink_the_float_pictures(self) -> None:
        """Every picture of a group used to get the byte size of the last one, so
        ["Albedo", "Color"] allocated a quarter of the float32 Albedo."""
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()])
        scene.set_ambient_light([0.5, 0.5, 0.5])
        builder = scene.create_actor_builder()
        builder.add_box_visual(
            half_size=[3.0, 3.0, 3.0],
            material=sapien.render.RenderMaterial(base_color=[0.7, 0.3, 0.2, 1.0]),
        )
        builder.build_kinematic().set_pose(sapien.Pose([5.0, 0.0, 0.0]))
        camera = scene.add_camera(
            "camera", SIZE, SIZE, 1.0, 0.1, 20.0,
            render_config=sapien.render.RenderConfig("rt_batch"),
        )
        group = sapien.render.RenderSystemGroup([scene.render_system])
        camera_group = group.create_camera_group([camera], ["Albedo", "Color"])
        try:
            group.gpu_init()
            group.update_render()
            camera_group.take_picture()
            albedo = torch.from_dlpack(camera_group.get_picture_cuda("Albedo"))
            values = albedo.cpu().numpy()[0][..., :3]
            del albedo
        finally:
            group.close()
            scene.close()
        # the base colour of the 3 m box, at full precision: the copy itself fails with a CUDA
        # "Copy is larger than memobj size" when the buffer is under-allocated
        self.assertAlmostEqual(float(values[..., 0].mean()), 0.7, delta=0.02)
        self.assertAlmostEqual(float(values[..., 1].mean()), 0.3, delta=0.02)
        self.assertAlmostEqual(float(values[..., 2].mean()), 0.2, delta=0.02)


class TestCastShadowAssignment(unittest.TestCase):
    def setUp(self) -> None:
        if torch is None or not torch.cuda.is_available():
            self.skipTest("grouped rendering requires a CUDA device and CUDA-enabled Torch")

    def test_assigning_the_current_value_keeps_the_group_usable(self) -> None:
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()])
        scene.set_ambient_light([0.3, 0.3, 0.3])
        builder = scene.create_actor_builder()
        builder.add_box_visual(half_size=[0.4] * 3)
        body_actor = builder.build_kinematic()
        body = body_actor.find_component_by_type(sapien.render.RenderBodyComponent)
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.1, 20.0,
                                  render_config=sapien.render.RenderConfig("rt_batch"))
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
        group = sapien.render.RenderSystemGroup([scene.render_system])
        camera_group = group.create_camera_group([camera], ["Color"])
        try:
            group.gpu_init()
            body.cast_shadow = body.cast_shadow
            group.update_render()
            camera_group.take_picture()
        finally:
            group.close()
            scene.close()

    def test_changing_it_after_gpu_init_raises_without_breaking_the_group(self) -> None:
        """The group records shadow draws and TLAS masks at gpu_init(), so a real change is
        setup-only: it must raise at the assignment, not leave the scene version changed and
        make every later update_render() raise an unrelated scene-modification error."""
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()])
        scene.set_ambient_light([0.3, 0.3, 0.3])
        builder = scene.create_actor_builder()
        builder.add_box_visual(half_size=[0.4] * 3)
        body = builder.build_kinematic().find_component_by_type(
            sapien.render.RenderBodyComponent
        )
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.1, 20.0,
                                  render_config=sapien.render.RenderConfig("rt_batch"))
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
        group = sapien.render.RenderSystemGroup([scene.render_system])
        camera_group = group.create_camera_group([camera], ["Color"])
        try:
            group.gpu_init()
            with self.assertRaisesRegex(RuntimeError, r"cast_shadow.*gpu_init"):
                body.cast_shadow = False
            self.assertTrue(body.cast_shadow)
            group.update_render()
            camera_group.take_picture()
        finally:
            group.close()
            scene.close()

    def _raster_shadow_centre(self, cast_shadow: bool) -> float:
        """Mean lighting of the floor under a 45-degree box shadow, or of the lit floor when
        the body casts no shadow."""
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()])
        scene.set_ambient_light([0.0, 0.0, 0.0])
        scene.add_ground(
            0.0,
            render_material=sapien.render.RenderMaterial(
                base_color=[1.0, 1.0, 1.0, 1.0], specular_weight=0.0, roughness=1.0
            ),
        )
        light = scene.add_directional_light([0.7071068, 0.0, -0.7071068], [2.0, 2.0, 2.0],
                                            shadow=True)
        light.shadow_half_size = 2.0
        builder = scene.create_actor_builder()
        builder.add_box_visual(
            half_size=[0.4, 0.4, 0.05],
            material=sapien.render.RenderMaterial(
                base_color=[1.0, 0.0, 0.0, 1.0], specular_weight=0.0, roughness=1.0
            ),
        )
        occluder = builder.build_kinematic()
        occluder.set_pose(sapien.Pose([-0.5, 0.0, 0.5]))
        body = occluder.find_component_by_type(sapien.render.RenderBodyComponent)
        body.cast_shadow = cast_shadow
        camera = scene.add_camera("camera", SIZE, SIZE, 0.3, 0.1, 20.0,
                                  render_config=sapien.render.RenderConfig("default"))
        camera.entity.pose = sapien.Pose([0.0, 0.0, 2.0], [0.7071068, 0.0, 0.7071068, 0.0])
        group = sapien.render.RenderSystemGroup([scene.render_system])
        camera_group = group.create_camera_group([camera], ["Lighting"])
        try:
            group.gpu_init()
            group.update_render()
            camera_group.take_picture()
            picture = torch.from_dlpack(
                camera_group.get_picture_cuda("Lighting")
            ).cpu().numpy()
        finally:
            group.close()
            scene.close()
        centre = picture[0, SIZE // 2 - 3:SIZE // 2 + 3, SIZE // 2 - 3:SIZE // 2 + 3, :3]
        return float(centre.mean())

    def test_setting_it_before_gpu_init_applies_to_raster_shadows(self) -> None:
        shadowed = self._raster_shadow_centre(True)
        unshadowed = self._raster_shadow_centre(False)
        self.assertGreater(unshadowed, 0.3)
        self.assertLess(shadowed, 0.05 * unshadowed, str((shadowed, unshadowed)))


class TestSealedBodyDrawState(unittest.TestCase):
    """Per-body visibility and shading_mode are baked into recorded passes and object tables at
    gpu_init(), so real changes after sealing must raise without poisoning the group, while
    standalone RT cameras still pick up mid-range (0, 1) visibility edits immediately."""

    def test_sealed_visibility_and_shading_mode_raise_without_breaking_group(self) -> None:
        if torch is None or not torch.cuda.is_available():
            self.skipTest("grouped rendering requires a CUDA device and CUDA-enabled Torch")
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()])
        scene.set_ambient_light([0.3, 0.3, 0.3])
        builder = scene.create_actor_builder()
        builder.add_box_visual(half_size=[0.4] * 3)
        body = builder.build_kinematic().find_component_by_type(
            sapien.render.RenderBodyComponent
        )
        body.visibility = 0.5
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.1, 20.0,
                                  render_config=sapien.render.RenderConfig("rt_batch"))
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
        group = sapien.render.RenderSystemGroup([scene.render_system])
        camera_group = group.create_camera_group([camera], ["Color"])
        try:
            group.gpu_init()
            # No-op assignments keep the group usable
            body.visibility = 0.5
            body.shading_mode = 0
            # Crossing 0/1 boundaries or staying strictly inside (0, 1) both raise without
            # mutating the value or bumping the scene version
            for target in (0.0, 1.0, 0.2):
                with self.subTest(visibility=target):
                    with self.assertRaisesRegex(RuntimeError, r"visibility.*gpu_init"):
                        body.visibility = target
                    self.assertAlmostEqual(body.visibility, 0.5, places=6)
            with self.assertRaisesRegex(RuntimeError, r"shading_mode.*gpu_init"):
                body.shading_mode = 1
            self.assertEqual(body.shading_mode, 0)
            # Group remains intact and renders cleanly
            group.update_render()
            camera_group.take_picture()
        finally:
            group.close()
        # Closing the group releases the draw-state seal
        body.visibility = 0.2
        body.shading_mode = 1
        self.assertAlmostEqual(body.visibility, 0.2, places=6)
        self.assertEqual(body.shading_mode, 1)
        scene.close()

    def test_standalone_rt_applies_midrange_visibility_edit_without_pose_change(self) -> None:
        """Editing visibility strictly inside (0, 1) on a static standalone RT scene must bump
        the render version so Objects[].transparency refreshes and accumulation restarts."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            wall = scene.create_actor_builder()
            wall.add_box_visual(
                half_size=[0.05, 2.0, 2.0],
                material=sapien.render.RenderMaterial(
                    base_color=[0.0, 0.0, 0.0, 1.0],
                    emission=[1.0, 1.0, 1.0, 1.0],
                    specular_weight=0.0,
                ),
            )
            wall.build_kinematic().set_pose(sapien.Pose([2.0, 0.0, 0.0]))

            pane = scene.create_actor_builder()
            pane.add_box_visual(
                half_size=[0.05, 1.0, 1.0],
                material=sapien.render.RenderMaterial(
                    base_color=[0.0, 0.0, 0.0, 1.0], specular_weight=0.0, roughness=1.0
                ),
            )
            actor = pane.build_kinematic()
            actor.set_pose(sapien.Pose([0.0, 0.0, 0.0]))
            body = actor.find_component_by_type(sapien.render.RenderBodyComponent)
            body.visibility = 0.8

            cfg = sapien.render.RenderConfig("rt")
            cfg["spp"] = 32
            cfg["maxDepth"] = 4
            cfg["lightSampling"] = "bsdf"
            cfg["russianRoulette"] = False
            cfg.denoiser = "none"
            camera = scene.add_camera("camera", 48, 48, 1.0, 0.1, 20.0, render_config=cfg)
            camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
            centre = np.s_[16:32, 16:32, :3]

            scene.update_render()
            for _ in range(2):
                camera.take_picture()
            dim = float(camera.get_picture("HdrColor")[centre].mean())

            # Mid-range edit inside (0, 1) with no scene.update_render() or pose change
            body.visibility = 0.2
            camera.take_picture()
            bright = float(camera.get_picture("HdrColor")[centre].mean())

        # Single-sided box ignores its back face, so coverage is 0.8 -> passes 0.2, then 0.2 -> 0.8
        self.assertAlmostEqual(dim, 0.2, delta=0.05, msg=str(dim))
        self.assertAlmostEqual(bright, 0.8, delta=0.05, msg=str((dim, bright)))


if __name__ == "__main__":
    unittest.main()
