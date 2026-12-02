"""Regression tests for the scene-wide raster descriptor set (common/scene.glsl)."""

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

import numpy as np
import sapien

try:
    import torch
except ImportError:  # pragma: no cover - depends on the test environment
    torch = None

SIZE = 48
# Columns of bodies at y = +0.4 / -0.4 seen from the camera below (1.0 rad fovy, 3 m away).
LEFT, RIGHT = SIZE // 2 - 6, SIZE // 2 + 6


def _scene_with_camera(
    render_config: sapien.render.RenderConfig | None = None,
) -> tuple[sapien.Scene, sapien.render.RenderCameraComponent]:
    """A camera at x = -3 looking along +x at the origin."""
    scene = sapien.Scene()
    scene.set_ambient_light([0.5, 0.5, 0.5])
    camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 10, render_config=render_config)
    camera.entity.pose = sapien.Pose([-3, 0, 0])
    return scene, camera


def _box(
    scene: sapien.Scene,
    half_size: float,
    material: sapien.render.RenderMaterial | Sequence[float],
    position: Sequence[float] = (0.0, 0.0, 0.0),
) -> sapien.render.RenderBodyComponent:
    """A kinematic box visual; returns its render body."""
    builder = scene.create_actor_builder()
    builder.add_box_visual(half_size=[half_size] * 3, material=material)
    actor = builder.build_kinematic()
    actor.set_pose(sapien.Pose(position))
    return actor.find_component_by_type(sapien.render.RenderBodyComponent)


def _solid_texture(rgba: Sequence[int]) -> sapien.render.RenderTexture:
    """A 2x2 single-colour 2D texture."""
    pixels = np.empty((2, 2, 4), np.uint8)
    pixels[:] = rgba
    return sapien.render.RenderTexture(pixels, 2, "R8G8B8A8Unorm")


def _render(scene: sapien.Scene, camera: sapien.render.RenderCameraComponent) -> np.ndarray:
    scene.update_render()
    camera.take_picture()
    return camera.get_picture("Color")[..., :3]


class TestGpuScene(unittest.TestCase):
    def _custom_pack(self, struct: str, shading: str) -> sapien.render.RenderConfig:
        """A private copy of the `trivial` pack that declares CustomObjectData as `struct` and
        computes its colour with `shading` (GLSL statements assigning outColor)."""
        root = Path(sapien.__file__).parent / "vulkan_shader"
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        pack = Path(directory.name) / "pack"
        shutil.copytree(root / "trivial", pack)
        shutil.copytree(root / "common", Path(directory.name) / "common")
        for name in ("gbuffer.vert", "gbuffer.frag"):
            lines = (pack / name).read_text().splitlines(keepends=True)
            lines.insert(1, f"#define SAPIEN_CUSTOM_OBJECT_DATA {struct}\n")
            (pack / name).write_text("".join(lines))
        frag = pack / "gbuffer.frag"
        marker = "outColor = material.baseColor;"
        self.assertIn(marker, frag.read_text())
        frag.write_text(frag.read_text().replace(marker, shading))
        return sapien.render.RenderConfig(str(pack))

    def test_material_edit_after_first_frame(self) -> None:
        scene, camera = _scene_with_camera()
        self.addCleanup(scene.close)
        material = sapien.render.RenderMaterial(base_color=[1, 0, 0, 1])
        _box(scene, 0.8, material)
        self.assertGreater(float(_render(scene, camera)[SIZE // 2, SIZE // 2, 0]), 0.3)
        material.base_color = [0, 0, 1, 1]
        color = _render(scene, camera)[SIZE // 2, SIZE // 2]
        self.assertGreater(float(color[2]), float(color[0]) + 0.2)

    def test_more_materials_than_max_num_materials(self) -> None:
        # materials[] starts with max_num_materials (128) entries and grows with the scene.
        scene, camera = _scene_with_camera()
        self.addCleanup(scene.close)
        for i in range(150):
            _box(scene, 0.01, [i / 150, 0, 0, 1], (0, 0, 20))  # out of view
        _box(scene, 0.8, [0, 0, 1, 1])
        color = _render(scene, camera)[SIZE // 2, SIZE // 2]
        self.assertGreater(float(color[2]), float(color[0]) + 0.2)

    def test_many_distinct_textures(self) -> None:
        scene, camera = _scene_with_camera()
        self.addCleanup(scene.close)
        for i in range(24):
            pixels = np.zeros((2, 2, 4), np.uint8)
            pixels[:] = [(i * 10) % 256, (i * 37) % 256, (i * 71) % 256, 255]
            material = sapien.render.RenderMaterial(base_color=[1, 1, 1, 1])
            material.base_color_texture = sapien.render.RenderTexture2D(pixels, "R8G8B8A8Unorm")
            _box(scene, 0.2, material, (0, -1.0 + 0.3 * (i % 8), -0.5 + 0.3 * (i // 8)))
        self.assertGreater(float(np.std(_render(scene, camera))), 0.02)

    def test_custom_object_property_reaches_shader(self) -> None:
        config = self._custom_pack(
            "struct CustomObjectData { float gain; };",
            "outColor = vec4(customObjectData[instance.customDataIndex].gain, 0, 0, 1);",
        )
        scene, camera = _scene_with_camera(config)
        self.addCleanup(scene.close)
        _box(scene, 0.8, [1, 1, 1, 1]).set_property("gain", 0.75)
        self.assertAlmostEqual(float(_render(scene, camera)[SIZE // 2, SIZE // 2, 0]), 0.75,
                               delta=0.02)

    def test_custom_object_texture_reaches_shader(self) -> None:
        config = self._custom_pack(
            "struct CustomObjectData { int decal; };",
            "outColor = texture(textures[nonuniformEXT("
            "customObjectData[instance.customDataIndex].decal)], inUV);",
        )
        scene, camera = _scene_with_camera(config)
        self.addCleanup(scene.close)
        body = _box(scene, 0.8, [1, 1, 1, 1])
        # an unset texture field is slot 0, the white default texture
        np.testing.assert_allclose(_render(scene, camera)[SIZE // 2, SIZE // 2], [1, 1, 1],
                                   atol=0.01)
        body.set_texture("decal", _solid_texture([0, 255, 0, 255]))  # after the first frame
        np.testing.assert_allclose(_render(scene, camera)[SIZE // 2, SIZE // 2], [0, 1, 0],
                                   atol=0.01)

    def test_custom_texture_array_and_padded_stride(self) -> None:
        # 28 bytes are declared, but customObjectData[] elements are 32 bytes apart: the second
        # body reads its own fields only when the upload uses the padded stride.
        config = self._custom_pack(
            "struct CustomObjectData { int decals[2]; vec3 tint; };",
            "CustomObjectData data = customObjectData[instance.customDataIndex];\n"
            "  outColor = vec4(data.tint, 1) * texture(textures[nonuniformEXT(data.decals[1])], inUV);",
        )
        scene, camera = _scene_with_camera(config)
        self.addCleanup(scene.close)
        white, green = _solid_texture([255] * 4), _solid_texture([0, 255, 0, 255])
        left = _box(scene, 0.3, [1, 1, 1, 1], (0, 0.4, 0))
        left.set_property("tint", [1, 1, 0])
        left.set_texture_array("decals", [white, green])
        right = _box(scene, 0.3, [1, 1, 1, 1], (0, -0.4, 0))
        right.set_property("tint", [0, 0, 1])
        right.set_texture_array("decals", [green, white])
        color = _render(scene, camera)
        np.testing.assert_allclose(color[SIZE // 2, LEFT], [0, 1, 0], atol=0.01)
        np.testing.assert_allclose(color[SIZE // 2, RIGHT], [0, 0, 1], atol=0.01)

    def test_vertex_color_pack_renders_vertex_colors(self) -> None:
        # A quad at x = 0 spanning y, z in [-1, 1]: red at (-1, -1), blue at (1, 1). 10 pixels
        # from the centre is (y, z) = -+0.68, where the nearer corner weighs 0.68.
        scene, camera = _scene_with_camera(sapien.render.RenderConfig("vertex_color"))
        self.addCleanup(scene.close)
        builder = scene.create_actor_builder()
        builder.add_visual_from_file("../assets/models/vertex_color.obj")
        builder.build_kinematic()
        color = _render(scene, camera)
        np.testing.assert_allclose(color[SIZE // 2 + 10, SIZE // 2 + 10], [0.84, 0.32, 0], atol=0.05)
        np.testing.assert_allclose(color[SIZE // 2 - 10, SIZE // 2 - 10], [0.16, 0.32, 0.68], atol=0.05)

    def test_custom_property_edit_after_group_gpu_init_reaches_shader(self) -> None:
        if torch is None or not torch.cuda.is_available():
            self.skipTest("grouped pictures require CUDA-enabled Torch")
        config = self._custom_pack(
            "struct CustomObjectData { float gain; };",
            "outColor = vec4(customObjectData[instance.customDataIndex].gain, 0, 0, 1);",
        )
        scene, camera = _scene_with_camera(config)
        body = _box(scene, 0.8, [1, 1, 1, 1])
        body.set_property("gain", 0.25)
        group = sapien.render.RenderSystemGroup([scene.render_system])
        camera_group = group.create_camera_group([camera], ["Color"])
        try:
            group.gpu_init()
            group.update_render()
            camera_group.take_picture()
            before = torch.from_dlpack(camera_group.get_picture_cuda("Color")).cpu().numpy()[0]
            body.set_property("gain", 0.75)
            group.update_render()
            camera_group.take_picture()
            after = torch.from_dlpack(camera_group.get_picture_cuda("Color")).cpu().numpy()[0]
        finally:
            group.close()
            scene.close()
        self.assertAlmostEqual(float(before[SIZE // 2, SIZE // 2, 0]), 0.25, delta=0.01)
        self.assertAlmostEqual(float(after[SIZE // 2, SIZE // 2, 0]), 0.75, delta=0.01)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),
                         "requires a CUDA device and CUDA-enabled Torch")
    def test_material_edit_after_gpu_init(self) -> None:
        # Grouped cameras get no per-frame CPU upload; material edits must still reach them.
        scene, camera = _scene_with_camera()
        self.addCleanup(scene.close)
        material = sapien.render.RenderMaterial(base_color=[1, 0, 0, 1])
        _box(scene, 0.8, material)
        group = sapien.render.RenderSystemGroup([scene.render_system])
        self.addCleanup(group.close)
        cameras = group.create_camera_group([camera], ["Color"])
        group.gpu_init()

        def center() -> "torch.Tensor":
            group.update_render()
            cameras.take_picture()
            picture = torch.from_dlpack(cameras.get_picture_cuda("Color"))
            torch.cuda.synchronize(picture.device)
            return picture[0, SIZE // 2, SIZE // 2, :3].float().cpu()

        before = center()
        self.assertGreater(float(before[0]), float(before[2]))
        material.base_color = [0, 0, 1, 1]
        after = center()
        self.assertGreater(float(after[2]), float(after[0]))


def _viewer_rt_config() -> sapien.render.RenderConfig:
    config = sapien.render.RenderConfig("rt")
    config["spp"] = 1
    config["maxDepth"] = 1
    config["russianRoulette"] = False
    config.denoiser = "none"
    return config


def _open_viewer(test: unittest.TestCase, **kwargs):
    """A Viewer, or a clean skip when the host cannot open a window (no display, no Xvfb).
    Any other failure to create the window is a failure of the code under test."""
    from sapien.utils import Viewer

    try:
        return Viewer(**kwargs)
    except RuntimeError as error:
        if "does not support display" not in str(error):
            raise
        test.skipTest(f"the Viewer needs a display or Xvfb: {error}")


def _enable_physx_gpu() -> None:
    if not sapien.physx.is_gpu_enabled():
        sapien.physx.enable_gpu()


class TestViewerGpuMotionHistory(unittest.TestCase):
    """MotionVector of GPU-posed bodies must be measured from the previous rendered frame for both
    Viewer pose transports, and must settle once the bodies stop moving.

    The Viewer transports only exist through a real window: `staged` writes the TLAS instance rows
    with a compute shader into a non-external buffer, and `direct` has CUDA overwrite an external
    one. A windowed test is the only way to reach either.
    """

    SIZE = 64
    # The box front face sits 2.6 m from the camera (3 m minus its 0.4 m half size).
    FRONT_Z = 2.6

    def _run_transport(self, transport: str) -> None:
        if torch is None or not torch.cuda.is_available():
            self.skipTest("the PhysX GPU Viewer transport requires CUDA-enabled Torch")
        _enable_physx_gpu()
        device = sapien.Device("cuda")
        physx = sapien.physx.PhysxGpuSystem(device)
        scene = sapien.Scene([physx, sapien.render.RenderSystem(device)])
        scene.set_ambient_light([0.3, 0.3, 0.3])
        builder = scene.create_actor_builder()
        builder.add_box_collision(half_size=[0.4] * 3)
        builder.add_box_visual(
            half_size=[0.4] * 3,
            material=sapien.render.RenderMaterial(base_color=[0.7, 0.3, 0.3, 1.0]),
        )
        actor = builder.build()
        body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        # No gravity, no contacts: only the Viewer transport moves the body.
        body.disable_gravity = True
        physx.gpu_init()

        viewer = _open_viewer(self, resolutions=(self.SIZE, self.SIZE),
                              render_config=_viewer_rt_config())
        try:
            viewer.configure_physx_gpu_rendering(physx, transport)
            viewer.set_scene(scene)
            viewer.set_camera_xyz(-3.0, 0.0, 0.0)
            # a narrow fov so a 0.2 m move is many pixels on a 64 px image
            viewer.window.set_camera_parameters(0.1, 1000.0, 0.5)
            self.assertEqual(viewer.pose_transport, transport)

            # The GPU pose is authoritative: teleport through the Viewer's PhysX GPU path and let
            # the transport write the instance rows the ray tracer sees.
            def place(y: float) -> None:
                viewer.queue_gpu_rigid_dynamic_pose(
                    body, sapien.Pose([0.0, y, 0.0]), zero_velocity=True)
                viewer.apply_interactions()
                physx.step()
                viewer.update_render()
                viewer.render()

            def box_motion() -> np.ndarray:
                motion = np.asarray(viewer.window.get_picture("MotionVector"))
                segmentation = np.asarray(viewer.window.get_picture("Segmentation"))
                box = segmentation[..., 1] > 0
                self.assertGreater(int(box.sum()), 20)
                return motion[box].mean(axis=0)

            # Frame 0: nothing has moved since the first frame, so it reports no motion.
            place(0.0)
            np.testing.assert_allclose(box_motion(), 0.0, atol=1e-3)

            # the projection's x scale times half the image width is the focal length in pixels;
            # the window has pictures only once it rendered a frame
            fx = (viewer.window.get_camera_projection_matrix()[0, 0]
                  * np.asarray(viewer.window.get_picture("MotionVector")).shape[1] / 2)

            # Frame 1: the box moves toward -y (the camera's right), so it appears at +x. It must
            # report that one displacement, not the displacement since the first frame.
            dy = -0.2
            place(dy)
            moved = box_motion()
            np.testing.assert_allclose(moved[0], -dy * fx / self.FRONT_Z, rtol=0.4)

            # Frame 2: the box holds still; the motion since frame 1 is zero. This is what the
            # stale snapshot breaks: it would repeat the move of frame 1 or of the first frame.
            place(dy)
            np.testing.assert_allclose(box_motion(), 0.0, atol=1e-3)

            # Frame 3: moving back is its own displacement, not a replay of frame 1.
            place(0.0)
            np.testing.assert_allclose(box_motion(), -moved, rtol=0.4, atol=1e-3)
        finally:
            viewer.close()
            scene.close()

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),
                         "the PhysX GPU Viewer transport requires CUDA-enabled Torch")
    def test_staged_transport_reports_motion_since_the_previous_frame(self) -> None:
        self._run_transport("staged")

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),
                         "the PhysX GPU Viewer transport requires CUDA-enabled Torch")
    def test_direct_transport_reports_motion_since_the_previous_frame(self) -> None:
        self._run_transport("direct")


class TestViewerPausedSettling(unittest.TestCase):
    """A paused Viewer keeps rendering without update_render(). A helper node moved once must
    report its motion on the paused frame that shows the move and settle to zero after it,
    instead of never settling or replaying the motion on every paused frame."""

    SIZE = 64
    HALF = 0.1

    def test_a_moved_helper_reports_its_motion_and_settles_in_a_paused_loop(self) -> None:
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()])
        scene.set_ambient_light([0.3, 0.3, 0.3])

        viewer = _open_viewer(self, resolutions=(self.SIZE, self.SIZE),
                              render_config=_viewer_rt_config())
        try:
            viewer.set_scene(scene)
            viewer.set_camera_xyz(-3.0, 0.0, 0.0)
            viewer.window.set_camera_parameters(0.1, 1000.0, 0.4)
            # A helper of the Viewer's own render scene, the way the axes and gizmos live there.
            # It is centred on the camera axis at depth 3 m and covers the middle of the image.
            render_scene = viewer.render_scene
            material = viewer.renderer_context.create_material(
                [0, 0, 0, 1], [1, 1, 1, 1], 0.0, 1.0, 0.0)
            model = viewer.renderer_context.create_model(
                [viewer.renderer_context.create_box_mesh()], [material])
            helper = render_scene.add_object(model)
            helper.set_scale([self.HALF] * 3)
            helper.set_position([0.0, 0.0, 0.0])

            # settle the opening frames: the helper is created and posed after the scene started
            for _ in range(2):
                viewer.render()
            np.testing.assert_allclose(self._helper_motion(viewer), 0.0, atol=1e-3)

            # A move rendered without update_render(): the paused frame that shows it must report
            # it, and the next paused frame, which shows the same pose, must not repeat it.
            helper.set_position([0.0, 0.0, 0.1])
            viewer.render()
            motion = self._helper_motion(viewer)
            viewer.render()
            settled = self._helper_motion(viewer)
        finally:
            viewer.close()
            scene.close()

        # The helper moved up in the image; MotionVector is +y down, so its row decreases. Its
        # front face sits 2.9 m away and the camera's fovy is 0.4 rad.
        focal = self.SIZE / 2 / np.tan(0.4 / 2)
        self.assertLess(float(motion[1]), -0.05 * focal / 2.9)
        np.testing.assert_allclose(settled, 0.0, atol=1e-3)

    def _helper_motion(self, viewer) -> np.ndarray:
        """Mean MotionVector over the helper, the only thing of these frames that is not sky."""
        motion = np.asarray(viewer.window.get_picture("MotionVector"))
        depth = np.asarray(viewer.window.get_picture("Depth"))
        helper = depth > 0
        self.assertGreater(int(helper.sum()), 20, "the helper must be drawn")
        return motion[helper].mean(axis=0)


class TestViewerSteppingLoopMotion(unittest.TestCase):
    """In a stepping loop, each update_render() runs the matrices' settling pass itself. A Viewer
    frame drawn after another camera already pictured the same step must still report that
    step's motion: the window settles only when nothing stepped the scene since its last frame,
    since settling here would erase the motion of the frame it is about to draw."""

    SIZE = 64
    # The box front face sits 2.6 m from the camera (3 m minus its 0.4 m half size).
    FRONT_Z = 2.6

    def test_a_viewer_frame_after_a_camera_reports_the_step_motion(self) -> None:
        scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()])
        scene.set_ambient_light([0.3, 0.3, 0.3])
        builder = scene.create_actor_builder()
        builder.add_box_visual(half_size=[0.4] * 3)
        box = builder.build_kinematic()
        camera = scene.add_camera("camera", self.SIZE, self.SIZE, 0.5, 0.1, 100.0,
                                  render_config=_viewer_rt_config())
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

        viewer = _open_viewer(self, resolutions=(self.SIZE, self.SIZE),
                              render_config=_viewer_rt_config())
        try:
            viewer.set_scene(scene)
            viewer.set_camera_xyz(-3.0, 0.0, 0.0)
            viewer.window.set_camera_parameters(0.1, 1000.0, 0.5)
            box_id = box.per_scene_id

            def step(y: float) -> np.ndarray:
                """One step of a training-style loop, then the Viewer's mean box motion."""
                box.set_pose(sapien.Pose([0.0, y, 0.0]))
                scene.update_render()
                camera.take_picture()
                camera.get_picture("MotionVector")
                viewer.render()
                motion = np.asarray(viewer.window.get_picture("MotionVector"))
                segmentation = np.asarray(viewer.window.get_picture("Segmentation"))
                mask = segmentation[..., 1] == box_id
                self.assertGreater(int(mask.sum()), 20)
                return motion[mask].mean(axis=0)

            step(0.0)
            np.testing.assert_allclose(step(0.0), 0.0, atol=1e-3)
            # the box moves toward -y, the camera's right, so it appears at +x
            dy = -0.2
            moved = step(dy)
            fx = (viewer.window.get_camera_projection_matrix()[0, 0] * self.SIZE / 2)
            np.testing.assert_allclose(moved[0], -dy * fx / self.FRONT_Z, rtol=0.4)
            np.testing.assert_allclose(step(dy), 0.0, atol=1e-3)
        finally:
            viewer.close()
            scene.close()


if __name__ == "__main__":
    unittest.main()
