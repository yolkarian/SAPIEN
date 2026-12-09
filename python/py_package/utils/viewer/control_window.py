import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import sapien
from sapien import internal_renderer as R
from transforms3d.quaternions import mat2quat
from transforms3d.euler import quat2euler

from .camera_control import ArcRotateCameraController, FPSCameraController
from .plugin import Plugin, copy_to_clipboard


class ControlWindow(Plugin):
    focused_entity: Optional[sapien.Entity]

    def __init__(self):
        self.reset()

    def init(self, viewer):
        super().init(viewer)
        self.viewer.focus_entity = self.focus_entity
        self.viewer.focus_camera = self.focus_camera
        self.viewer.register_click_handler = self.register_click_handler
        self.register_click_handler(self._handle_gpu_pick)

        self._create_visual_models()

    @property
    def selected_entity(self):
        return self.viewer.selected_entity

    @property
    def window(self):
        return self.viewer.window

    @property
    def renderer_context(self):
        return self.viewer.renderer_context

    @property
    def show_camera_linesets(self):
        return self._show_camera_linesets

    @show_camera_linesets.setter
    def show_camera_linesets(self, v):
        self._show_camera_linesets = v
        if not v:
            self._clear_camera_linesets()

    def toggle_joint_axes(self, show):
        self.show_joint_axes = show

    def toggle_origin_frame(self, show):
        self.show_origin_frame = show

    def toggle_camera_lines(self, show):
        self.show_camera_linesets = show

    @property
    def show_joint_axes(self):
        return self._show_joint_axes

    @show_joint_axes.setter
    def show_joint_axes(self, v):
        self._show_joint_axes = v
        if not v:
            self._clear_joint_axes()

    @property
    def show_origin_frame(self):
        return self._show_origin_frame

    @show_origin_frame.setter
    def show_origin_frame(self, v):
        self._show_origin_frame = v
        if not v:
            self._clear_coordinate_axes()

    def _update_joint_axes(self):
        if not self.show_joint_axes:
            return

        if self.joint_axes is None:
            self._create_joint_axes()

        if not self.selected_entity:
            self.joint_axes[0].transparency = 1
            self.joint_axes[1].transparency = 1
            return

        for c in self.selected_entity.components:
            if isinstance(c, sapien.physx.PhysxArticulationLinkComponent):
                c: sapien.physx.PhysxArticulationLinkComponent
                j = c.joint
                if j.type not in ["revolute", "revolute_unwrapped", "prismatic"]:
                    for x in self.joint_axes:
                        x.transparency = 1

                j2c = j.pose_in_child
                c2w = self.viewer.get_entity_viewer_pose(self.selected_entity)
                j2v = c2w * j2c

                if j.type == "prismatic":
                    j2v.set_p(c2w.p)
                    self.joint_axes[1].set_position(j2v.p)
                    self.joint_axes[1].set_rotation(j2v.q)
                    self.joint_axes[1].transparency = 0 if self.show_joint_axes else 1
                    self.joint_axes[0].transparency = 1
                elif j.type in ["revolute", "revolute_unwrapped"]:
                    self.joint_axes[0].set_position(j2v.p)
                    self.joint_axes[0].set_rotation(j2v.q)
                    self.joint_axes[0].transparency = 0 if self.show_joint_axes else 1
                    self.joint_axes[1].transparency = 1
                break
        else:
            self.joint_axes[0].transparency = 1
            self.joint_axes[1].transparency = 1

    def take_screenshot(self, _):
        picture = self.window.get_picture(self.viewer.render_target)

        for i in range(100000000):
            n = f"sapien_screenshot_{i}.png"
            if os.path.exists(n):
                continue

            from PIL import Image

            if picture.dtype == np.uint8:
                Image.fromarray(picture).save(n)
            else:
                Image.fromarray((picture.clip(0, 1) * 255).astype(np.uint8)).save(n)
            break

    def _sync_fps_camera_controller(self):
        cam_pose = self.window.get_camera_pose()
        self.fps_camera_controller.setXYZ(*cam_pose.p)
        r, p, y = quat2euler(cam_pose.q.astype(np.float64))
        self.fps_camera_controller.setRPY(r, -p, -y)

    def focus_entity(self, entity: sapien.Entity):
        if entity == self.focused_entity:
            return

        self.focused_entity = entity

        cam_pose = self.window.get_camera_pose()
        if self.focused_entity is not None:
            # initialize arc camera
            _, pitch, yaw = quat2euler(cam_pose.q.astype(np.float64))
            self.arc_camera_controller.set_yaw_pitch(yaw, pitch)

            pose = self.viewer.get_entity_viewer_pose(entity)

            self.arc_camera_controller.set_center(pose.p)
            self.arc_camera_controller.set_zoom(np.linalg.norm(pose.p - cam_pose.p))
            self.viewer.set_camera_pose(self.arc_camera_controller.pose)
        else:
            # switch to fps camera
            self.fps_camera_controller.setXYZ(*cam_pose.p)
            r, p, y = quat2euler(cam_pose.q.astype(np.float64))
            self.fps_camera_controller.setRPY(r, -p, -y)
            self.viewer.set_camera_pose(self.fps_camera_controller.pose)

    def focus_camera(self, camera):
        if self.focused_camera == camera:
            return

        self.focused_camera = camera
        if self.focused_camera is not None:
            self.focus_entity(None)

    def notify_scene_change(self):
        if not self.viewer.scenes:
            self.reset()
        else:
            self._sync_fps_camera_controller()

    @property
    def camera_items(self):
        return ["None"] + [c.name for c in self.viewer.cameras]

    @property
    def camera_index(self):
        return self._camera_index

    @camera_index.setter
    def camera_index(self, i):
        self._camera_index = i
        if i == 0:
            self.focus_camera(None)
        else:
            self.focus_camera(self.viewer.cameras[i - 1])

    def single_step(self, _):
        self._single_step = True

    def copy_camera_settings(self, _=None):
        if self.orthographic:
            print('copying from orthographic camera is not supported yet')
            return

        p = self.window.get_camera_position()
        q = self.window.get_camera_rotation()
        width, height = self.window.size
        fovy = self.window.fovy
        near = self.window.near
        far = self.window.far

        copy_to_clipboard(
            f'camera = scene.add_camera(name="", width={width}, height={height}, fovy={fovy:.3g}, near={near:.3g}, far={far:.3g})\n'
            f"camera.set_local_pose({sapien.Pose(p, q).__repr__()})"
        )

    def build(self):
        if not self.viewer.scenes:
            self.ui_window = None
            return

        if (
            self.focused_camera
            and self.ui_camera_image
            and not self.focused_camera.render_config.is_batch_ray_tracing
        ):
            self.focused_camera.take_picture()
            self.ui_camera_image.Size(0, 0)
            self.ui_camera_image.Picture(
                self.focused_camera._internal_renderer, "Color"
            )
        elif self.ui_camera_image:
            self.ui_camera_image.Clear()

        if self.ui_window is None:
            self.ui_camera = (
                R.UIOptions()
                .Style("select")
                .Label("Name")
                .Id("camera")
                .BindItems(self, "camera_items")
                .BindIndex(self, "camera_index")
            )

            self.ui_camera_image = R.UIPicture()

            self.ui_pause_checkbox = (
                R.UICheckbox().Label("Pause").Bind(self.viewer, "paused")
            )

            self.ui_window = R.UIWindow().Label("Control").Pos(10, 10).Size(400, 400)

            self.ui_window.append(
                R.UISameLine().append(
                    self.ui_pause_checkbox,
                    R.UIButton().Label("Single Step").Callback(self.single_step),
                ),
                R.UISection()
                .Label("Movement Speed")
                .Expanded(True)
                .append(
                    R.UISliderFloat()
                    .Label("Move")
                    .Min(0.01)
                    .Max(1)
                    .Bind(self, "move_speed"),
                    R.UISliderFloat()
                    .Label("Rotate")
                    .Min(0.001)
                    .Max(0.01)
                    .Bind(self, "rotate_speed"),
                    R.UISliderFloat()
                    .Label("Scroll")
                    .Min(0.1)
                    .Max(1)
                    .Bind(self, "scroll_speed"),
                ),
                R.UISection()
                .Label("Camera")
                .Expanded(True)
                .append(
                    self.ui_camera,
                    self.ui_camera_image,
                    R.UICheckbox().Label("Orthographic").Bind(self, "orthographic"),
                    R.UIConditional()
                    .Bind(self, "orthographic")
                    .append(
                        R.UISliderFloat()
                        .Label("Ortho Scale")
                        .Min(0.1)
                        .Max(10)
                        .Bind(self, "ortho_scale"),
                    ),
                    R.UIConditional().Bind(self, "_perspective").append(
                        R.UISliderAngle().Label("FOV Y").Min(1).Max(179).Bind(self, "fovy"),
                    ),
                    R.UIButton()
                    .Label("Copy Camera Settings")
                    .Callback(self.copy_camera_settings),
                ),
                R.UISection()
                .Label("Display")
                .Expanded(True)
                .append(
                    R.UIInputInt2().Label("Resolution").Bind(self.viewer, "resolution"),
                    R.UIOptions()
                    .Label("Target")
                    .Style("select")
                    .BindItems(self.window, "display_picture_names")
                    .BindIndex(self, "display_target_index"),
                    R.UICheckbox()
                    .Label("Show Cameras in Viewport")
                    .Bind(self, "show_camera_linesets"),
                ),
                R.UISection()
                .Label("Selection")
                .Expanded(True)
                .append(
                    R.UICheckbox()
                    .Label("Show Joint Axes")
                    .Bind(self, "show_joint_axes"),
                    R.UICheckbox()
                    .Label("Show Coordinate Frame")
                    .Bind(self, "show_origin_frame"),
                    R.UICheckbox().Label("Use CM Pose").Bind(self, "_use_cm_frame"),
                    R.UISliderFloat()
                    .Label("Frame Size")
                    .Min(0)
                    .Max(1)
                    .Bind(self, "coordinate_axes_scale"),
                    R.UISliderFloat()
                    .Label("Opacity")
                    .Min(0)
                    .Max(1)
                    .Bind(self.viewer, "selected_entity_visibility"),
                    R.UIDisplayText().Bind(
                        lambda: "Selected: "
                        + (
                            self.selected_entity.name
                            if self.selected_entity
                            else "(none)"
                        )
                    ),
                    R.UIDisplayText().Bind(
                        lambda: "Focused: "
                        + (
                            self.focused_entity.name
                            if self.focused_entity
                            else "(none)"
                        )
                    ),
                ),
                R.UISection()
                .Label("GPU Interaction")
                .append(
                    R.UIDisplayText().Bind(
                        lambda: f"Pose transport: {self.viewer.pose_transport}"
                    ),
                    R.UIDisplayText().Bind(
                        lambda: f"Pose D2H: {self.viewer.pose_transfer_bytes} bytes"
                    ),
                    R.UIDisplayText().Text("Ctrl + left drag: physical point spring"),
                    R.UIInputFloat()
                    .Label("Stiffness")
                    .Bind(self.viewer, "interaction_stiffness"),
                    R.UIInputFloat()
                    .Label("Damping")
                    .Bind(self.viewer, "interaction_damping"),
                    R.UIInputFloat()
                    .Label("Max Acceleration")
                    .Bind(self.viewer, "interaction_max_acceleration"),
                ),
                R.UIButton().Label("Screenshot").Callback(self.take_screenshot),
                R.UIDisplayText().Bind(lambda: "FPS: {:.2f}".format(self.window.fps)),
            )

    def _activate_free_camera(self):
        self.focused_entity = None
        self.focused_camera = None
        self._camera_index = 0

    def set_camera_xyz(self, x, y, z):
        self._activate_free_camera()
        self._sync_fps_camera_controller()
        self.fps_camera_controller.setXYZ(x, y, z)
        self.viewer.set_camera_pose(self.fps_camera_controller.pose)

    def set_camera_rpy(self, r, p, y):
        self._activate_free_camera()
        self._sync_fps_camera_controller()
        self.fps_camera_controller.setRPY(r, p, y)
        self.viewer.set_camera_pose(self.fps_camera_controller.pose)

    # override
    def before_render(self):
        pass

    # override
    def after_render(self):
        if self._single_step and self.viewer.paused:
            self.viewer.paused = False
        elif self._single_step and not self.viewer.paused:
            self._single_step = False
            self.viewer.paused = True

        self._sync_fps_camera_controller()

        # self._handle_focused_camera()
        self._handle_focused_entity()

        self._handle_click()
        self._handle_gpu_drag()

        self._handle_input_wasd()
        self._handle_input_mouse()
        self._handle_input_f()
        self._handle_input_esc()

        if self.show_camera_linesets:
            self._update_camera_linesets()

        if self.show_joint_axes:
            self._update_joint_axes()
        if self.show_origin_frame:
            self._update_coordinate_axes()

    def register_click_handler(self, func):
        self.click_handlers.append(func)

    def _handle_gpu_pick(self, viewer, x: int, y: int) -> bool:
        if not self.window.ctrl:
            return False
        # "Segmentation" is a uvec4 target, so display_picture_names does not list it
        try:
            segmentation = self.window.get_picture_pixel("Segmentation", x, y)
            camera_position = self.window.get_picture_pixel("Position", x, y)
        except (RuntimeError, IndexError):
            # a pack that renders no segmentation or position target cannot be picked
            return False
        entity = self.find_entity_by_id(segmentation[1], segmentation[2])
        if entity is None:
            return False
        if not np.all(np.isfinite(camera_position)) or camera_position[3] >= 1:
            return False
        camera_point = np.append(camera_position[:3], 1.0)
        world_point = self.window.get_camera_model_matrix() @ camera_point
        if not viewer.begin_gpu_interaction(entity, world_point[:3]):
            return False
        viewer.select_entity(entity)
        self._gpu_drag_depth = float(camera_position[3])
        return True

    def _handle_gpu_drag(self) -> None:
        if not self.viewer.gpu_interaction_active:
            return
        if not self.window.mouse_down(0):
            self.viewer.end_gpu_interaction()
            return

        mouse_x, mouse_y = self.window.mouse_position
        width, height = self.window.size
        if width <= 0 or height <= 0:
            return
        clip = np.array(
            [
                2.0 * mouse_x / width - 1.0,
                2.0 * mouse_y / height - 1.0,
                self._gpu_drag_depth,
                1.0,
            ],
            dtype=np.float32,
        )
        camera_point = np.linalg.inv(self.window.get_camera_projection_matrix()) @ clip
        camera_point /= camera_point[3]
        world_point = self.window.get_camera_model_matrix() @ camera_point
        self.viewer.update_gpu_interaction_target(world_point[:3])

    def _handle_click(self):
        if self.window.mouse_click(0):
            mx, my = self.window.mouse_position
            ww, wh = self.window.size
            if mx < 0 or my < 0 or mx >= ww or my >= wh:
                return
            # "Segmentation" is a uvec4 target, so display_picture_names does not list it
            try:
                tw, th = self.window.get_picture_size("Segmentation")
            except (RuntimeError, IndexError):
                # a pack that renders no segmentation target cannot be picked
                return
            mx = mx * tw / ww
            my = my * th / wh

            for handler in self.click_handlers:
                if handler(self.viewer, int(mx), int(my)):
                    return

            pixel = self.window.get_picture_pixel("Segmentation", int(mx), int(my))
            entity_id = pixel[1]
            scene_id = pixel[2]
            entity = self.find_entity_by_id(entity_id, scene_id)
            self.viewer.select_entity(entity)

    def find_entity_by_id(self, entity_id, scene_id):
        for scene in self.viewer.scenes:
            if scene.id == scene_id:
                break
        else:
            return None

        for entity in scene.entities:
            if entity.per_scene_id == entity_id:
                return entity

        return None

    def _handle_focused_camera(self):
        """
        make camera follow focused camera
        """
        if self.focused_camera is None:
            return
        self.viewer.set_camera_pose(self.focused_camera.global_pose)

    def _handle_focused_entity(self):
        if self.focused_entity is None:
            return
        pose = self.viewer.get_entity_viewer_pose(self.focused_entity)

        self.arc_camera_controller.set_center(pose.p)

    def _handle_input_wasd(self):
        """
        camera movement from keyboard
        """
        speed_mod = 1
        if self.window.shift:
            speed_mod = 0.1

        forward = 0
        left = 0
        if self.window.key_down("w"):
            forward += self.move_speed * speed_mod
        if self.window.key_down("s"):
            forward += -self.move_speed * speed_mod
        if self.window.key_down("a"):
            left += self.move_speed * speed_mod
        if self.window.key_down("d"):
            left += -self.move_speed * speed_mod

        moved = forward != 0 or left != 0
        if moved:
            self.focus_entity(None)
            self.fps_camera_controller.move(forward, left, 0)
            self.viewer.set_camera_pose(self.fps_camera_controller.pose)

    def _handle_input_f(self):
        if self.window.key_down("f"):
            self.focus_entity(self.selected_entity)

    def _handle_input_esc(self):
        if self.window.key_down("esc"):
            self.viewer.select_entity(None)

    def _handle_input_mouse(self):
        """
        camera movement from mouse actions
        """
        speed_mod = 1
        if self.window.shift:
            speed_mod = 0.1

        # right click -> rotate
        if self.window.mouse_down(1):
            x, y = self.window.mouse_delta
            if x != 0 or y != 0:
                if self.focused_entity:
                    self.arc_camera_controller.rotate_yaw_pitch(
                        -self.rotate_speed * speed_mod * x,
                        self.rotate_speed * speed_mod * y,
                    )
                    self.viewer.set_camera_pose(self.arc_camera_controller.pose)
                else:
                    self.fps_camera_controller.rotate(
                        0,
                        -self.rotate_speed * speed_mod * y,
                        self.rotate_speed * speed_mod * x,
                    )
                    self.viewer.set_camera_pose(self.fps_camera_controller.pose)

        # middle click -> drag
        if self.window.mouse_down(2):
            x, y = self.window.mouse_delta
            if x != 0 or y != 0:
                self.focus_entity(None)
                self.fps_camera_controller.move(
                    0,
                    self.rotate_speed * speed_mod * x,
                    self.rotate_speed * speed_mod * y,
                )
                self.viewer.set_camera_pose(self.fps_camera_controller.pose)

        # wheel
        wx, wy = self.window.mouse_wheel_delta
        if wx != 0:
            if self.focused_entity:
                self.arc_camera_controller.zoom(self.scroll_speed * speed_mod * wx)
                self.viewer.set_camera_pose(self.arc_camera_controller.pose)
            else:
                self.fps_camera_controller.move(
                    self.scroll_speed * speed_mod * wx, 0, 0
                )
                self.viewer.set_camera_pose(self.fps_camera_controller.pose)

    def reset(self):
        self.fps_camera_controller = FPSCameraController()
        self.arc_camera_controller = ArcRotateCameraController()

        self.ui_window = None
        self.focused_camera: sapien.CameraEntity = None
        self.focused_entity = None

        self.ui_camera = None
        self.ui_camera_image = None
        self.ui_pause_checkbox = None

        self.move_speed = 0.05
        self.rotate_speed = 0.005
        self.scroll_speed = 0.5

        self._single_step = False
        self.fps = "FPS: 0"

        self._camera_index = 0

        # display objects
        self.camera_linesets = []
        self.coordinate_axes = None
        self.coordinate_axes_scale = 0.1
        self.joint_axes = None

        self._show_camera_linesets = True
        self._show_joint_axes = False
        self._show_origin_frame = False
        self._use_cm_frame = False

        self.click_handlers = []
        self._gpu_drag_depth = 1.0

    def get_ui_windows(self):
        self.build()
        if self.ui_window:
            return [self.ui_window]
        return []

    def close(self):
        self.reset()
        self._clear_visual_models()

    # helper visuals
    def _create_visual_models(self):
        self.cone = self.renderer_context.create_cone_mesh(16)
        self.capsule = self.renderer_context.create_capsule_mesh(0.1, 0.5, 16, 4)
        self.mat_red = self.renderer_context.create_material(
            [1, 0, 0, 1], [0, 0, 0, 1], 0, 1, 0
        )
        self.mat_green = self.renderer_context.create_material(
            [0, 1, 0, 1], [0, 0, 0, 1], 0, 1, 0
        )
        self.mat_blue = self.renderer_context.create_material(
            [0, 0, 1, 1], [0, 0, 0, 1], 0, 1, 0
        )
        self.mat_cyan = self.renderer_context.create_material(
            [0, 1, 1, 1], [0, 0, 0, 1], 0, 1, 0
        )
        self.mat_magenta = self.renderer_context.create_material(
            [1, 0, 1, 1], [0, 0, 0, 1], 0, 1, 0
        )
        self.red_cone = self.renderer_context.create_model([self.cone], [self.mat_red])
        self.green_cone = self.renderer_context.create_model(
            [self.cone], [self.mat_green]
        )
        self.blue_cone = self.renderer_context.create_model(
            [self.cone], [self.mat_blue]
        )
        self.red_capsule = self.renderer_context.create_model(
            [self.capsule], [self.mat_red]
        )
        self.green_capsule = self.renderer_context.create_model(
            [self.capsule], [self.mat_green]
        )
        self.blue_capsule = self.renderer_context.create_model(
            [self.capsule], [self.mat_blue]
        )
        self.cyan_capsule = self.renderer_context.create_model(
            [self.capsule], [self.mat_cyan]
        )
        self.magenta_capsule = self.renderer_context.create_model(
            [self.capsule], [self.mat_magenta]
        )

        self.camera_lineset = self.renderer_context.create_line_set(
            # fmt: off
            [0, 0, 0, 1, 1, -1, 0, 0, 0, -1, 1, -1, 0, 0, 0, 1, -1, -1, 0, 0, 0, -1, -1, -1, 1, 1, -1, 1, -1, -1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1.2, -1, 0, 2, -1, 0, 2, -1, -1, 1.2, -1, -1, 1.2, -1, 1, 1.2, -1,],
            [0.9254901960784314, 0.5764705882352941, 0.18823529411764706, 1] * 22,
            # fmt: on
        )

    def _clear_visual_models(self):
        self.cone = None
        self.capsule = None
        self.mat_red = None
        self.mat_green = None
        self.mat_blue = None
        self.mat_cyan = None
        self.mat_magenta = None
        self.red_cone = None
        self.green_cone = None
        self.blue_cone = None
        self.red_capsule = None
        self.green_capsule = None
        self.blue_capsule = None
        self.cyan_capsule = None
        self.magenta_capsule = None
        self.camera_lineset = None

    def _create_joint_axes(self):
        assert self.viewer.render_scene is not None
        render_scene: R.Scene = self.viewer.render_scene
        joint_axes = [
            render_scene.add_object(self.magenta_capsule),
            render_scene.add_object(self.cyan_capsule),
        ]
        for obj in joint_axes:
            obj.set_position([0, 0, 0])
            obj.set_scale([5, 0.05, 0.05])
            obj.shading_mode = 0
            obj.cast_shadow = False
            obj.transparency = 1
        self.joint_axes = joint_axes

    def _clear_joint_axes(self):
        if self.joint_axes is None:
            return

        assert self.viewer.render_scene is not None
        render_scene: R.Scene = self.viewer.render_scene

        for x in self.joint_axes:
            render_scene.remove_node(x)

        self.joint_axes = None

    def _create_coordinate_axes(self):
        assert self.viewer.render_scene is not None
        render_scene: R.Scene = self.viewer.render_scene

        node = render_scene.add_node()
        obj = render_scene.add_object(self.red_cone, node)
        obj.set_scale([0.5, 0.2, 0.2])
        obj.set_position([1, 0, 0])
        obj.shading_mode = 0
        obj.cast_shadow = False
        obj.transparency = 1

        obj = render_scene.add_object(self.red_capsule, node)
        obj.set_position([0.5, 0, 0])
        obj.shading_mode = 0
        obj.cast_shadow = False
        obj.transparency = 1

        obj = render_scene.add_object(self.green_cone, node)
        obj.set_scale([0.5, 0.2, 0.2])
        obj.set_position([0, 1, 0])
        obj.set_rotation([0.7071068, 0, 0, 0.7071068])
        obj.shading_mode = 0
        obj.cast_shadow = False
        obj.transparency = 1

        obj = render_scene.add_object(self.green_capsule, node)
        obj.set_position([0, 0.5, 0])
        obj.set_rotation([0.7071068, 0, 0, 0.7071068])
        obj.shading_mode = 0
        obj.cast_shadow = False
        obj.transparency = 1

        obj = render_scene.add_object(self.blue_cone, node)
        obj.set_scale([0.5, 0.2, 0.2])
        obj.set_position([0, 0, 1])
        obj.set_rotation([0, 0.7071068, 0, 0.7071068])
        obj.shading_mode = 0
        obj.cast_shadow = False
        obj.transparency = 1

        obj = render_scene.add_object(self.blue_capsule, node)
        obj.set_position([0, 0, 0.5])
        obj.set_rotation([0, 0.7071068, 0, 0.7071068])
        obj.shading_mode = 0
        obj.cast_shadow = False
        obj.transparency = 1

        self.coordinate_axes = node

    def _clear_coordinate_axes(self):
        if self.coordinate_axes is None:
            return

        assert self.viewer.render_scene is not None
        render_scene: R.Scene = self.viewer.render_scene
        render_scene.remove_node(self.coordinate_axes)
        self.coordinate_axes = None

    def _update_coordinate_axes(self):
        if not self.show_origin_frame:
            return

        if not self.coordinate_axes:
            self._create_coordinate_axes()

        if self.selected_entity:
            for c in self.coordinate_axes.children:
                c.transparency = 0
            self.coordinate_axes.set_scale([self.coordinate_axes_scale] * 3)

            pose = self.viewer.get_entity_viewer_pose(self.selected_entity)
            if self._use_cm_frame and (
                comp := self.selected_entity.find_component_by_type(
                    sapien.physx.PhysxRigidBodyComponent
                )
            ):
                pose = pose * comp.cmass_local_pose

            self.coordinate_axes.set_position(pose.p)
            self.coordinate_axes.set_rotation(pose.q)

        else:
            for c in self.coordinate_axes.children:
                c.transparency = 1

    def _update_camera_linesets(self):
        if self.viewer.render_scene is None:
            return
        render_scene: R.Scene = self.viewer.render_scene

        cameras = self.viewer.cameras
        if len(self.camera_linesets) != len(cameras):
            self._clear_camera_linesets()
            for c in cameras:
                self.camera_linesets.append(
                    render_scene.add_line_set(self.camera_lineset)
                )
        for lineset, camera in zip(self.camera_linesets, cameras):
            lineset: R.LineSetObject
            camera_pose = (
                self.viewer.get_entity_viewer_pose(camera.entity)
                * camera.local_pose
                * sapien.Pose([0, 0, 0], [-0.5, -0.5, 0.5, 0.5])
            )
            mat = camera_pose.to_transformation_matrix()
            lineset.set_position(mat[:3, 3])
            lineset.set_rotation(mat2quat(mat[:3, :3]))

            scaley = np.tan(camera.fovy / 2)
            scalex = np.tan(camera.fovx / 2)
            lineset.set_scale(np.array([scalex, scaley, 1]) * 0.3)

    def _clear_camera_linesets(self):
        if self.viewer.render_scene is None:
            return

        render_scene: R.Scene = self.viewer.render_scene
        for n in self.camera_linesets:
            render_scene.remove_node(n)
        self.camera_linesets = []

    @property
    def orthographic(self):
        return self.window.camera_mode == "orthographic"

    @orthographic.setter
    def orthographic(self, v):
        if v:
            self.window.set_camera_orthographic_parameters(
                self.window.near, self.window.far, 1
            )
        else:
            self.window.set_camera_parameters(
                self.window.near, self.window.far, np.pi / 3
            )

    @property
    def _perspective(self):
        return not self.orthographic

    @property
    def ortho_scale(self):
        return self.window.ortho_top

    @ortho_scale.setter
    def ortho_scale(self, v):
        self.window.set_camera_orthographic_parameters(
            self.window.near, self.window.far, v
        )

    @property
    def fovy(self):
        return self.window.fovy

    @fovy.setter
    def fovy(self, v):
        self.window.set_camera_parameters(self.window.near, self.window.far, v)

    @property
    def display_target_index(self):
        try:
            return self.window.display_picture_names.index(self.viewer.render_target)
        except ValueError:
            return 0

    @display_target_index.setter
    def display_target_index(self, index):
        self.viewer.render_target = self.window.display_picture_names[index]
