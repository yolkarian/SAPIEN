"""Rasterization shadow upgrades: cascaded directional shadows, receiver slope bias,
PCSS soft shadows (directional, spot, point), point-light cube PCF, and scene-owned
shadow maps shared across cameras."""

import unittest

import numpy as np
import sapien

try:
    import torch
except ImportError:
    torch = None


def add_box(
    scene: sapien.Scene,
    half_size,
    pose: sapien.Pose,
    color=(0.8, 0.8, 0.8, 1.0),
) -> sapien.Entity:
    builder = scene.create_actor_builder()
    builder.add_box_visual(
        half_size=half_size,
        material=sapien.render.RenderMaterial(
            base_color=list(color), specular_weight=0.0, roughness=1.0
        ),
    )
    actor = builder.build_kinematic()
    actor.set_pose(pose)
    return actor


def make_default_config(pack: str = "default") -> sapien.render.RenderConfig:
    cfg = sapien.render.RenderConfig(pack)
    if "ambientOcclusionStrength" in cfg.parameters:
        cfg["ambientOcclusionStrength"] = 0.0
    if "toneMapper" in cfg.parameters:
        cfg["toneMapper"] = 1
    return cfg


def build_cascade_scene(
    scene: sapien.Scene,
) -> tuple[
    sapien.render.RenderDirectionalLightComponent,
    sapien.render.RenderCameraComponent,
    sapien.render.RenderCameraComponent,
]:
    """A 10 m directional shadow extent at 256 px over a 4 cm bar near the origin and a wide
    occluder 6 m away, with an overhead camera over each shadow."""
    scene.set_ambient_light([0.0, 0.0, 0.0])
    scene.add_ground(
        0.0,
        render_material=sapien.render.RenderMaterial(
            base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
        ),
    )
    light = scene.add_directional_light(
        [0.7071068, 0.0, -0.7071068],
        [2.0, 2.0, 2.0],
        shadow=True,
        shadow_scale=10.0,
        shadow_near=-10.0,
        shadow_far=10.0,
        shadow_map_size=256,
    )

    # Thin 4 cm bar (2 cm tall) inside cascade 0 ([-1.5, 1.5]): at 256 px, single-map
    # texel would be 7.8 cm (2x wider than the bar); cascade 0 texel is 1.17 cm.
    # Light shines along (+X, 0, -Z) so the ~6 cm shadow falls at (0.3, 0, 0), running
    # horizontally along Y across the overhead camera's image.
    add_box(scene, [0.02, 0.4, 0.01], sapien.Pose([0.0, 0.0, 0.3]))
    # Wide occluder inside cascade 2 (outside cascades 0 and 1, which end at 4.0 m);
    # box spans x in [5.6, 6.4] at z=1.0, so its 45-deg shadow falls at x in [6.6, 7.4]
    add_box(scene, [0.4, 0.4, 0.05], sapien.Pose([6.0, 0.0, 1.0]))

    cfg = make_default_config("default")
    near_cam = scene.add_camera("near", 128, 128, 0.4, 0.05, 20.0, render_config=cfg)
    near_cam.entity.pose = sapien.Pose([0.3, 0.0, 0.8], [0.7071068, 0.0, 0.7071068, 0.0])

    far_cam = scene.add_camera("far", 64, 64, 0.4, 0.1, 20.0, render_config=cfg)
    # Centered on the shadow at (7.0, 0, 0), clear of the occluder box itself
    far_cam.entity.pose = sapien.Pose([7.0, 0.0, 1.5], [0.7071068, 0.0, 0.7071068, 0.0])
    return light, near_cam, far_cam


def capture_cascade_scene(
    scene: sapien.Scene,
    near_cam: sapien.render.RenderCameraComponent,
    far_cam: sapien.render.RenderCameraComponent,
) -> tuple[np.ndarray, float]:
    """Return the near camera's luminance profile across the bar's shadow and the far
    camera's luminance at the centre of the distant occluder's shadow."""
    scene.update_render()
    near_cam.take_picture()
    far_cam.take_picture()
    near_lum = near_cam.get_picture("Lighting")[..., :3].mean(axis=-1)
    # Overhead camera rows run along -X, sweeping perpendicular to the 4 cm shadow bar
    profile = near_lum[:, 60:68].mean(axis=1)
    far_lum = far_cam.get_picture("Lighting")[..., :3].mean(axis=-1)
    return profile, float(far_lum[28:36, 28:36].mean())


class TestRasterShadows(unittest.TestCase):
    def test_directional_cascades_near_detail_and_full_coverage(self) -> None:
        """With a large shadow_half_size (10 m) and coarse 256 px map, cascade 0 (0.15x)
        still resolves a 4 cm thin bar near the origin, while cascade 2 (1.0x) still
        shadows an occluder 6 m away."""
        with sapien.Scene() as scene:
            light, near_cam, far_cam = build_cascade_scene(scene)
            self.assertEqual(light.softness, 0.0)
            self.assertEqual(light.shadow_cascades, 3)

            profile, far_centre = capture_cascade_scene(scene, near_cam, far_cam)
            lit_near = float(np.percentile(profile, 90))
            dark_near = float(profile.min())
            self.assertGreater(lit_near, 0.3)
            self.assertLess(
                dark_near,
                0.25 * lit_near,
                f"cascade 0 should sharply resolve a 4 cm bar (dark={dark_near}, lit={lit_near})",
            )
            # Shadow should be narrow (not smeared across the entire view)
            shadow_fraction = float((profile < 0.5 * lit_near).mean())
            self.assertLess(shadow_fraction, 0.35)

            self.assertLess(
                far_centre,
                0.2 * lit_near,
                f"cascade 2 must still cover occluders at 6 m (centre={far_centre}, lit={lit_near})",
            )

    def test_fewer_directional_cascades_keep_the_outer_extent(self) -> None:
        """shadow_cascades drops the finest cascades: a single cascade still shadows the
        occluder 6 m away but no longer resolves the 4 cm bar. Changing the count after a
        capture reallocates the light's shadow map in either direction."""
        with sapien.Scene() as scene:
            light, near_cam, far_cam = build_cascade_scene(scene)
            for cascades in (3, 1, 2):
                light.shadow_cascades = cascades
                profile, far_centre = capture_cascade_scene(scene, near_cam, far_cam)
                lit_near = float(np.percentile(profile, 90))
                dark_near = float(profile.min())
                self.assertLess(
                    far_centre,
                    0.2 * lit_near,
                    f"{cascades} cascades must cover occluders at 6 m "
                    f"(centre={far_centre}, lit={lit_near})",
                )
                if cascades == 3:
                    self.assertGreater(lit_near, 0.3)
                    self.assertLess(dark_near, 0.25 * lit_near)
                if cascades == 1:
                    # one 256 px map over 20 m has 7.8 cm texels, wider than the bar; PCF smears
                    # its shadow across the whole near view instead
                    self.assertGreater(
                        dark_near,
                        0.5 * lit_near,
                        f"one cascade cannot resolve a 4 cm bar (dark={dark_near}, "
                        f"lit={lit_near})",
                    )

            for invalid in (0, 4):
                with self.assertRaises(RuntimeError):
                    light.shadow_cascades = invalid
            self.assertEqual(light.shadow_cascades, 2)

    def test_directional_pcss_penumbra_widens_with_softness_and_height(self) -> None:
        """PCSS produces hard shadows at softness=0 and height-dependent soft penumbras at
        softness>0 (contact hardening: higher occluder casts a wider penumbra)."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.add_ground(
                0.0,
                render_material=sapien.render.RenderMaterial(
                    base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
                ),
            )
            light = scene.add_directional_light(
                [0.5, 0.0, -0.8660254],
                [2.0, 2.0, 2.0],
                shadow=True,
                shadow_scale=4.0,
                shadow_near=-10.0,
                shadow_far=10.0,
                shadow_map_size=1024,
            )
            # Low plate at z=0.06 casts shadow around x = 0.0, y = -0.5;
            # High plate at z=1.40 casts shadow around x = 0.0, y = +0.5.
            # Both shadows' +x edges fall at x ~= 0.26, beyond the low plate's own +x edge
            # (0.215), so both cameras see that edge's lit side.
            low_box = add_box(scene, [0.25, 0.25, 0.02], sapien.Pose([-0.035, -0.5, 0.06]))
            high_box = add_box(scene, [0.25, 0.25, 0.02], sapien.Pose([-0.81, 0.5, 1.40]))
            occluder_ids = {low_box.per_scene_id, high_box.per_scene_id}

            cfg = make_default_config("default")
            # Two overhead cameras centered on the low and high shadow patches; image rows run
            # toward +x as the row index decreases
            low_cam = scene.add_camera("low", 128, 128, 0.8, 0.1, 20.0, render_config=cfg)
            low_cam.entity.pose = sapien.Pose(
                [0.0, -0.5, 1.6], [0.7071068, 0.0, 0.7071068, 0.0]
            )
            high_cam = scene.add_camera("high", 128, 128, 0.8, 0.1, 20.0, render_config=cfg)
            high_cam.entity.pose = sapien.Pose(
                [0.0, 0.5, 1.6], [0.7071068, 0.0, 0.7071068, 0.0]
            )

            def floor_luminance(cam: sapien.render.RenderCameraComponent):
                lum = cam.get_picture("Lighting")[..., :3].mean(axis=-1)
                seg = cam.get_picture("Segmentation")[..., 1]
                floor_mask = ~np.isin(seg, list(occluder_ids))
                lit = float(np.percentile(lum[floor_mask], 95))
                self.assertGreater(lit, 0.3)
                return lum / lit, floor_mask

            def penumbra_pixels(cam: sapien.render.RenderCameraComponent) -> int:
                norm, floor_mask = floor_luminance(cam)
                floor = norm[floor_mask]
                return int(((floor > 0.15) & (floor < 0.85)).sum())

            def outer_penumbra_rows(cam: sapien.render.RenderCameraComponent) -> int:
                """Rows from the half-lit point of the shadow's +x edge out to 85% lit, along the
                image centre columns: the outer half of that edge's penumbra, which neither
                plate hides from its camera."""
                norm, floor_mask = floor_luminance(cam)
                columns = slice(56, 72)  # inside both shadows' y extent
                rows = [r for r in range(63, -1, -1) if floor_mask[r, columns].all()]
                profile = {r: float(norm[r, columns].mean()) for r in rows}
                self.assertLess(profile[rows[0]], 0.2, "the profile must start in the shadow")
                half = next(r for r in rows if profile[r] >= 0.5)
                lit = next(r for r in rows if r <= half and profile[r] >= 0.85)
                return half - lit

            # Hard shadow baseline (softness = 0)
            light.softness = 0.0
            scene.update_render()
            low_cam.take_picture()
            high_cam.take_picture()
            hard_high = penumbra_pixels(high_cam)

            # Soft shadow (softness = 0.10): high occluder penumbra widens significantly,
            # while low contact occluder stays much sharper than high occluder
            light.softness = 0.10
            scene.update_render()
            low_cam.take_picture()
            high_cam.take_picture()
            soft_high = penumbra_pixels(high_cam)

            self.assertGreater(
                soft_high,
                hard_high * 2 + 50,
                f"PCSS softness=0.10 should widen high-occluder penumbra "
                f"(hard={hard_high}, soft={soft_high})",
            )
            # The same edge of both shadows: a constant-width (non contact-hardening) penumbra
            # makes these equal; PCSS scales them with the occluder's height, 0.06 m vs 1.4 m.
            low_edge = outer_penumbra_rows(low_cam)
            high_edge = outer_penumbra_rows(high_cam)
            self.assertGreaterEqual(high_edge, 5, f"high-occluder edge rows={high_edge}")
            self.assertGreater(
                high_edge,
                3 * low_edge + 2,
                f"PCSS must harden near contact (low edge={low_edge}, high edge={high_edge})",
            )

    def test_sloped_receiver_has_no_shadow_acne(self) -> None:
        """A steep 60-degree sloped receiver lit at a grazing angle shows no shadow acne
        under directional (hard and soft), spot, and point lights."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            # Large tilted plane: normal tilted 60 deg from +Z toward +X. Shadow maps cull front
            # faces, so they hold the plane's back face: the plane is 4 mm thick so that, without
            # the receiver slope bias, the depth error across the filter footprint exceeds it.
            angle = np.deg2rad(60.0)
            q = [float(np.cos(angle / 2)), 0.0, float(np.sin(angle / 2)), 0.0]
            add_box(scene, [2.0, 2.0, 0.002], sapien.Pose([0.0, 0.0, 0.0], q))

            dir_light = scene.add_directional_light(
                [0.0, 0.0, -1.0],
                [2.0, 2.0, 2.0],
                shadow=True,
                shadow_scale=5.0,
                shadow_near=-10.0,
                shadow_far=10.0,
                shadow_map_size=512,
            )
            pt_light = scene.add_point_light(
                [0.0, 0.0, 2.5],
                [0.0, 0.0, 0.0],
                shadow=True,
                shadow_near=0.1,
                shadow_far=10.0,
                shadow_map_size=512,
            )
            spot_light = scene.add_spot_light(
                [0.0, 0.0, 2.5],
                [0.0, 0.0, -1.0],
                inner_fov=0.9,
                outer_fov=1.2,
                color=[0.0, 0.0, 0.0],
                shadow=True,
                shadow_near=0.1,
                shadow_far=10.0,
                shadow_map_size=512,
            )

            cam = scene.add_camera(
                "cam", 96, 96, 0.5, 0.1, 20.0, render_config=make_default_config("default")
            )
            # Look perpendicular to the tilted plane from its lit side
            cam.entity.pose = sapien.Pose([1.732, 0.0, 1.0], [0.8660254, 0.0, 0.5, 0.0])
            # Rotate camera so its +X looks toward origin (-1.732, 0, -1.0)
            cam.entity.pose = sapien.Pose(
                [1.732, 0.0, 1.0],
                sapien.math.shortest_rotation([1, 0, 0], [-1.732, 0.0, -1.0]),
            )

            def check_no_acne(light_comp, label: str) -> None:
                light_comp.shadow = False
                scene.update_render()
                cam.take_picture()
                ref = cam.get_picture("Lighting")[24:72, 24:72, :3].mean(axis=-1)

                light_comp.shadow = True
                scene.update_render()
                cam.take_picture()
                lum = cam.get_picture("Lighting")[24:72, 24:72, :3].mean(axis=-1)

                self.assertGreater(float(np.median(ref)), 0.05, f"{label}: plane should be lit")
                ratio = float((lum / np.maximum(ref, 1e-6)).min())
                self.assertGreater(
                    ratio,
                    0.98,
                    f"{label}: shadow acne detected on 60 deg slope (min ratio={ratio:.4f})",
                )

            # 1. Directional hard & soft
            check_no_acne(dir_light, "directional hard")
            dir_light.softness = 0.06
            check_no_acne(dir_light, "directional PCSS")

            # 2. Point light hard & soft
            dir_light.color = [0.0, 0.0, 0.0]
            pt_light.color = [15.0, 15.0, 15.0]
            check_no_acne(pt_light, "point PCF")
            pt_light.radius = 0.15
            check_no_acne(pt_light, "point PCSS")

            # 3. Spot light hard & soft
            pt_light.color = [0.0, 0.0, 0.0]
            spot_light.color = [15.0, 15.0, 15.0]
            check_no_acne(spot_light, "spot PCF")
            spot_light.radius = 0.15
            check_no_acne(spot_light, "spot PCSS")

    def test_point_and_spot_light_pcf_and_pcss(self) -> None:
        """Point-light cube PCF+PCSS and spot-light PCSS cast dark core shadows, clean lit
        surroundings, and visibly softer edges when radius > 0."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.add_ground(
                0.0,
                render_material=sapien.render.RenderMaterial(
                    base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
                ),
            )
            # Occluder floating at (0, 0, 1.0)
            add_box(scene, [0.3, 0.3, 0.03], sapien.Pose([0.0, 0.0, 1.0]))

            pt = scene.add_point_light(
                [-0.6, 0.0, 2.0],
                [15.0, 15.0, 15.0],
                shadow=True,
                shadow_near=0.1,
                shadow_far=10.0,
                shadow_map_size=512,
            )
            spot = scene.add_spot_light(
                [-0.6, 0.0, 2.0],
                [0.6, 0.0, -2.0],
                inner_fov=1.0,
                outer_fov=1.4,
                color=[0.0, 0.0, 0.0],
                shadow=True,
                shadow_near=0.1,
                shadow_far=10.0,
                shadow_map_size=512,
            )

            # Overhead camera looking at shadow centered at (+0.6, 0, 0)
            cam = scene.add_camera(
                "cam", 128, 128, 1.0, 0.1, 20.0, render_config=make_default_config("default")
            )
            cam.entity.pose = sapien.Pose([0.6, 0.0, 1.8], [0.7071068, 0.0, 0.7071068, 0.0])

            def analyze():
                scene.update_render()
                cam.take_picture()
                lum = cam.get_picture("Lighting")[..., :3].mean(axis=-1)
                lit = float(np.percentile(lum, 95))
                centre = float(lum[60:68, 60:68].mean())
                norm = lum / max(lit, 1e-6)
                penumbra = int(((norm > 0.15) & (norm < 0.85)).sum())
                return lit, centre, penumbra

            # Point light: hard PCF vs soft PCSS
            lit_p0, dark_p0, pen_p0 = analyze()
            self.assertGreater(lit_p0, 0.2)
            self.assertLess(dark_p0, 0.1 * lit_p0)

            pt.radius = 0.25
            lit_p1, dark_p1, pen_p1 = analyze()
            self.assertLess(dark_p1, 0.2 * lit_p1)
            self.assertGreater(
                pen_p1,
                pen_p0 + 80,
                f"point light radius=0.25 should widen penumbra (hard={pen_p0}, soft={pen_p1})",
            )

            # Spot light: hard PCF vs soft PCSS
            pt.color = [0.0, 0.0, 0.0]
            spot.color = [15.0, 15.0, 15.0]
            lit_s0, dark_s0, pen_s0 = analyze()
            self.assertGreater(lit_s0, 0.2)
            self.assertLess(dark_s0, 0.1 * lit_s0)

            spot.radius = 0.25
            lit_s1, dark_s1, pen_s1 = analyze()
            self.assertLess(dark_s1, 0.2 * lit_s1)
            self.assertGreater(
                pen_s1,
                pen_s0 + 80,
                f"spot light radius=0.25 should widen penumbra (hard={pen_s0}, soft={pen_s1})",
            )

    def test_scene_owned_shadow_maps_shared_across_cameras(self) -> None:
        """Multiple cameras viewing the same scene share one set of scene-owned shadow maps:
        all cameras see dynamic occluder updates regardless of render order, and extra cameras
        do not duplicate the shadow map VRAM."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.add_ground(
                0.0,
                render_material=sapien.render.RenderMaterial(
                    base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
                ),
            )
            # 2048^2 directional (3 cascades = 48 MiB) + 2048^2 point (6 faces = 96 MiB) = 144 MiB
            scene.add_directional_light(
                [0.7071068, 0.0, -0.7071068],
                [2.0, 2.0, 2.0],
                shadow=True,
                shadow_scale=4.0,
                shadow_map_size=2048,
            )
            scene.add_point_light(
                [0.0, 2.0, 2.0],
                [0.0, 0.0, 0.0],
                shadow=True,
                shadow_map_size=2048,
            )
            occluder = add_box(scene, [0.35, 0.35, 0.05], sapien.Pose([-0.5, 0.0, 0.5]))

            cam_pose = sapien.Pose([0.0, 0.0, 1.5], [0.7071068, 0.0, 0.7071068, 0.0])
            cam1 = scene.add_camera(
                "cam1", 64, 64, 0.8, 0.1, 20.0, render_config=make_default_config("default")
            )
            cam1.entity.pose = cam_pose

            scene.update_render()
            cam1.take_picture()

            free_after_one = None
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                free_after_one = torch.cuda.mem_get_info()[0]

            # Add 4 more cameras sharing the same scene (mixing default and minimal packs)
            extra_cams = []
            for idx, pack in enumerate(["default", "default", "minimal", "default"]):
                c = scene.add_camera(
                    f"extra_{idx}",
                    64,
                    64,
                    0.8,
                    0.1,
                    20.0,
                    render_config=make_default_config(pack),
                )
                c.entity.pose = cam_pose
                extra_cams.append(c)

            for c in extra_cams:
                c.take_picture()

            if free_after_one is not None:
                torch.cuda.synchronize()
                free_after_five = torch.cuda.mem_get_info()[0]
                delta_mib = (free_after_one - free_after_five) / (1024 * 1024)
                # Per-camera shadow maps would cost 4 * 144 MiB = 576 MiB; shared maps only
                # allocate tiny 64x64 camera render targets (< 10 MiB total).
                self.assertLess(
                    delta_mib,
                    80.0,
                    f"4 extra cameras on the same scene consumed {delta_mib:.1f} MiB "
                    "(expected shared scene shadow maps, not 576 MiB of duplicates)",
                )

            def centre_brightness(cam: sapien.render.RenderCameraComponent, pack: str) -> float:
                pic = "Color" if pack == "minimal" else "Lighting"
                return float(cam.get_picture(pic)[28:36, 28:36, :3].mean())

            # Frame 1: occluder at (-0.5, 0, 0.5) shadows origin for every camera
            self.assertLess(centre_brightness(cam1, "default"), 0.05)
            for idx, (c, pack) in enumerate(
                zip(extra_cams, ["default", "default", "minimal", "default"])
            ):
                self.assertLess(
                    centre_brightness(c, pack),
                    0.05,
                    f"extra camera {idx} ({pack}) should see initial shadow",
                )

            # Frame 2: move occluder away, render an extra camera FIRST, then cam1 and minimal
            occluder.set_pose(sapien.Pose([-3.0, 0.0, 0.5]))
            scene.update_render()
            extra_cams[0].take_picture()
            cam1.take_picture()
            extra_cams[2].take_picture()

            self.assertGreater(centre_brightness(extra_cams[0], "default"), 0.3)
            self.assertGreater(centre_brightness(cam1, "default"), 0.3)
            self.assertGreater(centre_brightness(extra_cams[2], "minimal"), 0.3)

    def test_point_cloud_shadows_do_not_depend_on_render_order(self) -> None:
        """Only the point pack draws point clouds into the scene's shared shadow maps. A default
        camera used to reuse maps a point camera had just rendered, so whether it showed the
        point cloud's shadow depended on which camera rendered first."""

        def centres(point_first: bool) -> tuple[float, float]:
            with sapien.Scene() as scene:
                scene.set_ambient_light([0.0, 0.0, 0.0])
                scene.add_ground(
                    0.0,
                    render_material=sapien.render.RenderMaterial(
                        base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
                    ),
                )
                scene.add_directional_light(
                    [0.7071068, 0.0, -0.7071068],
                    [2.0, 2.0, 2.0],
                    shadow=True,
                    shadow_scale=4.0,
                    shadow_map_size=1024,
                )
                # a 0.3 m point above and beside the view: its shadow falls on the origin
                points = sapien.render.RenderPointCloudComponent(1)
                points.set_vertices(np.array([[-0.5, 0.0, 0.5]], np.float32))
                points.set_attribute("color", np.array([[1.0, 1.0, 1.0, 1.0]], np.float32))
                points.set_attribute("scale", np.array([0.3], np.float32))
                cloud = sapien.Entity()
                cloud.add_component(points)
                scene.add_entity(cloud)

                cameras = {}
                for pack in ("default", "point"):
                    cameras[pack] = scene.add_camera(
                        pack, 64, 64, 0.8, 0.1, 20.0, render_config=make_default_config(pack)
                    )
                    cameras[pack].entity.pose = sapien.Pose(
                        [0.0, 0.0, 1.5], [0.7071068, 0.0, 0.7071068, 0.0]
                    )
                scene.update_render()
                for pack in ("point", "default") if point_first else ("default", "point"):
                    cameras[pack].take_picture()
                return tuple(
                    float(cameras[pack].get_picture("Lighting")[28:36, 28:36, :3].mean())
                    for pack in ("default", "point")
                )

        default_after_point, point_shadowed = centres(point_first=True)
        default_first, _ = centres(point_first=False)
        self.assertGreater(default_first, 0.2)
        self.assertLess(point_shadowed, 0.2 * default_first)
        self.assertAlmostEqual(default_after_point, default_first, delta=1e-3)

    def test_a_light_change_waits_for_another_cameras_shadow_pass(self) -> None:
        """Camera B's frame draws the scene's shared shadow maps from a 2-million-triangle
        occluder. While that frame runs, the light turns and camera A uploads the new light
        matrices into the scene's shared light buffers. B's picture must equal the same frame
        rendered alone: an upload that does not wait rasterises B's maps with A's light."""
        first, turned = [1.0, 0.0, -1.0], [0.0, 1.0, -1.0]

        def build(direction):
            scene = sapien.Scene()
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.add_ground(
                0.0,
                render_material=sapien.render.RenderMaterial(
                    base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
                ),
            )
            light = scene.add_directional_light(
                direction, [2.0, 2.0, 2.0], shadow=True, shadow_scale=3.0
            )
            # a grid of tiny triangles over a 0.3 m square 0.5 m up, both windings: slow to
            # rasterise, and its shadow falls 0.5 m beside it along the light
            xs = np.linspace(-0.15, 0.15, 708, dtype=np.float32)
            gx, gy = np.meshgrid(xs, xs, indexing="ij")
            vertices = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.5, np.float32)], -1)
            index = np.arange(gx.size).reshape(gx.shape)
            a, b, c, d = index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]
            triangles = np.concatenate(
                [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
            ).astype(np.uint32)
            triangles = np.ascontiguousarray(np.concatenate([triangles, triangles[:, ::-1]]))
            body = sapien.render.RenderBodyComponent()
            body.attach(
                sapien.render.RenderShapeTriangleMesh(
                    vertices,
                    triangles,
                    np.zeros((0, 3), np.float32),
                    np.zeros((0, 2), np.float32),
                    sapien.render.RenderMaterial(base_color=[1, 1, 1, 1]),
                )
            )
            occluder = sapien.Entity()
            occluder.add_component(body)
            scene.add_entity(occluder)
            # far outside every shadow map: moving it starts a new shadow epoch
            marker = add_box(scene, [0.1] * 3, sapien.Pose([50.0, 0.0, 0.0]))
            cameras = []
            for name in ("B", "A"):
                camera = scene.add_camera(
                    name, 128, 128, 1.2, 0.1, 20.0, render_config=make_default_config()
                )
                camera.entity.pose = sapien.Pose(
                    [0.0, 0.0, 2.5], [0.7071068, 0.0, 0.7071068, 0.0]
                )
                cameras.append(camera)
            return scene, light, marker, cameras

        def alone(direction) -> np.ndarray:
            scene, _, _, (camera, _) = build(direction)
            with scene:
                scene.update_render()
                camera.take_picture()
                return camera.get_picture("Lighting")[..., :3].copy()

        reference = alone(first)
        # the scene is meaningful only if turning the light moves the shadow
        self.assertGreater(float(np.abs(alone(turned) - reference).max()), 0.3)

        scene, light, marker, (camera_b, camera_a) = build(first)
        with scene:
            scene.update_render()
            for camera in (camera_b, camera_a):
                camera.take_picture()
                camera.get_picture("Lighting")
            marker.set_pose(sapien.Pose([50.0, 1.0, 0.0]))
            scene.update_render()
            camera_b.take_picture()  # B draws the shared maps in this frame
            light.entity.set_pose(
                sapien.Pose([0, 0, 0], sapien.math.shortest_rotation([1, 0, 0], turned))
            )
            scene.update_render()
            camera_a.take_picture()
            picture = camera_b.get_picture("Lighting")[..., :3]
            np.testing.assert_allclose(picture, reference, atol=0.02)

    def test_off_axis_point_and_spot_receivers_have_no_shadow_acne(self) -> None:
        """An unoccluded flat floor illuminated obliquely (~56 deg off-axis) by a point light or
        wide spotlight must show no self-shadowing acne under PCF or PCSS."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            # A 2 mm thin floor, not add_ground: the one-sided ground faces the light, so the
            # front-face-culled shadow maps would hold nothing and any bias would pass. The box's
            # back face lands just behind the receiver, where only a correct bias keeps it lit.
            add_box(
                scene,
                [3.0, 3.0, 0.001],
                sapien.Pose([0.0, 0.0, -0.001]),
                color=(1.0, 1.0, 1.0, 1.0),
            )
            pt_light = scene.add_point_light(
                [-1.5, 0.0, 1.0],
                [15.0, 15.0, 15.0],
                shadow=True,
                shadow_near=0.1,
                shadow_far=10.0,
                shadow_map_size=512,
            )
            spot_light = scene.add_spot_light(
                [-1.5, 0.0, 1.0],
                [1.5, 0.0, -1.0],
                inner_fov=1.0,
                outer_fov=1.4,
                color=[0.0, 0.0, 0.0],
                shadow=True,
                shadow_near=0.1,
                shadow_far=10.0,
                shadow_map_size=512,
            )
            cam = scene.add_camera(
                "cam", 96, 96, 0.8, 0.1, 20.0, render_config=make_default_config("default")
            )
            cam.entity.pose = sapien.Pose([0.0, 0.0, 2.0], [0.7071068, 0.0, 0.7071068, 0.0])

            def check_no_acne(light_comp, label: str) -> None:
                light_comp.shadow = False
                scene.update_render()
                cam.take_picture()
                ref = cam.get_picture("Lighting")[16:80, 16:80, :3].mean(axis=-1)

                light_comp.shadow = True
                scene.update_render()
                cam.take_picture()
                lum = cam.get_picture("Lighting")[16:80, 16:80, :3].mean(axis=-1)

                self.assertGreater(float(np.median(ref)), 0.05, f"{label}: floor should be lit")
                ratio = float((lum / np.maximum(ref, 1e-6)).min())
                self.assertGreater(
                    ratio,
                    0.98,
                    f"{label}: off-axis shadow acne detected (min ratio={ratio:.4f})",
                )

            check_no_acne(pt_light, "off-axis point PCF")
            pt_light.radius = 0.25
            check_no_acne(pt_light, "off-axis point PCSS")

            pt_light.color = [0.0, 0.0, 0.0]
            spot_light.color = [15.0, 15.0, 15.0]
            check_no_acne(spot_light, "off-axis spot PCF")
            spot_light.radius = 0.25
            check_no_acne(spot_light, "off-axis spot PCSS")

    def test_exceeding_shadow_limit_raises_and_recovers(self) -> None:
        """Exceeding the shader pack's directional shadow count must raise cleanly before
        writing descriptors, and disabling the excess shadow light must recover cleanly."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.add_ground(
                0.0,
                render_material=sapien.render.RenderMaterial(
                    base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
                ),
            )
            scene.add_directional_light([0.0, 0.0, -1.0], [2.0, 2.0, 2.0], shadow=True)
            extra = scene.add_directional_light([0.5, 0.0, -1.0], [1.0, 1.0, 1.0], shadow=True)
            cam = scene.add_camera(
                "cam", 32, 32, 0.8, 0.1, 20.0, render_config=make_default_config("default")
            )
            cam.entity.pose = sapien.Pose([0.0, 0.0, 2.0], [0.7071068, 0.0, 0.7071068, 0.0])

            scene.update_render()
            with self.assertRaisesRegex(RuntimeError, "too many directional"):
                cam.take_picture()

            extra.shadow = False
            scene.update_render()
            cam.take_picture()
            lit = float(cam.get_picture("Lighting")[..., :3].mean())
            self.assertGreater(lit, 0.2)

    def _grazing_floor(self, pack: str, occluder) -> tuple[np.ndarray, float]:
        """A near-horizontal view over a large floor, lit from straight above. `occluder` is
        `(material, half_size)` or None. Returns the tone-mapped picture and the floor patch
        beside the occluder."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.add_directional_light([0.0, 0.0, -1.0], [3.0, 3.0, 3.0], shadow=True)
            floor = scene.create_actor_builder()
            floor.add_box_visual(
                half_size=[3.0, 3.0, 0.05],
                material=sapien.render.RenderMaterial(
                    base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
                ),
            )
            floor.build_kinematic().set_pose(sapien.Pose([0.0, 0.0, -0.05]))
            if occluder is not None:
                material, half = occluder
                builder = scene.create_actor_builder()
                builder.add_box_visual(half_size=half, material=material)
                builder.build_kinematic().set_pose(sapien.Pose([0.0, 0.0, 0.5]))
            config = None if pack == "default" else make_default_config(pack)
            camera = scene.add_camera(
                "camera", 96, 96, 1.2, 0.05, 20.0, render_config=config
            )
            camera.entity.pose = sapien.Pose([-1.5, 0.0, 0.25], [0.9961947, 0.0, 0.0871557, 0.0])
            scene.update_render()
            camera.take_picture()
            picture = camera.get_picture("Color" if pack == "minimal" else "Lighting")
        return picture[..., :3]

    @staticmethod
    def _shadow_patch(picture: np.ndarray) -> float:
        """The floor directly under the occluder: dark only when a caster shades it."""
        return float(picture[44:52, 42:54].mean())

    def test_opaque_alpha_zero_still_casts_a_shadow(self) -> None:
        """OPAQUE ignores base_color.a: an alpha-0 occluder must still shade the floor, in every
        raster pack with a mesh shadow pass."""
        for pack in ("default", "minimal", "vr_default"):
            with self.subTest(pack=pack):
                clear = self._shadow_patch(self._grazing_floor(pack, None))
                material = sapien.render.RenderMaterial(
                    base_color=[1.0, 1.0, 1.0, 0.0], specular_weight=0.0, roughness=1.0
                )
                material.alpha_mode = "opaque"
                opaque = self._shadow_patch(
                    self._grazing_floor(pack, (material, [0.5, 0.5, 0.02]))
                )
                self.assertGreater(clear, 0.3)
                self.assertLess(opaque, 0.05,
                                f"{pack}: an OPAQUE alpha-0 occluder must shadow the floor "
                                f"(clear={clear}, opaque={opaque})")

    def test_mask_holes_do_not_cast_shadows(self) -> None:
        """A base colour texture whose alpha is 0 under MASK must pass the light: neither the
        surface nor its shadow may appear."""
        for pack in ("default", "minimal", "vr_default"):
            with self.subTest(pack=pack):
                clear = self._shadow_patch(self._grazing_floor(pack, None))
                pixels = np.zeros((2, 2, 4), np.uint8)
                pixels[..., :3] = 255
                material = sapien.render.RenderMaterial(
                    base_color=[1.0, 1.0, 1.0, 1.0], specular_weight=0.0, roughness=1.0
                )
                material.alpha_mode = "mask"
                material.base_color_texture = sapien.render.RenderTexture2D(
                    pixels, "R8G8B8A8Unorm"
                )
                masked = self._shadow_patch(
                    self._grazing_floor(pack, (material, [0.5, 0.5, 0.02]))
                )
                self.assertGreater(clear, 0.3)
                self.assertGreater(masked, 0.9 * clear,
                                   f"{pack}: MASK holes must not shadow "
                                   f"(clear={clear}, masked={masked})")

    def test_material_coverage_edits_invalidate_shared_shadow_maps(self) -> None:
        """A shadow map stores each caster's silhouette, which the shadow pass reads from the
        base colour alpha, its texture, and the alpha mode and cutoff. Editing them must
        redraw the scene's shared maps even without a scene.update_render()."""
        for pack in ("default", "minimal", "vr_default"):
            with self.subTest(pack=pack):
                with sapien.Scene() as scene:
                    scene.set_ambient_light([0.0, 0.0, 0.0])
                    scene.add_directional_light([0.0, 0.0, -1.0], [3.0, 3.0, 3.0], shadow=True)
                    floor = scene.create_actor_builder()
                    floor.add_box_visual(
                        half_size=[3.0, 3.0, 0.05],
                        material=sapien.render.RenderMaterial(
                            base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
                        ),
                    )
                    floor.build_kinematic().set_pose(sapien.Pose([0.0, 0.0, -0.05]))
                    material = sapien.render.RenderMaterial(
                        base_color=[1.0, 1.0, 1.0, 1.0], specular_weight=0.0, roughness=1.0
                    )
                    occluder = scene.create_actor_builder()
                    occluder.add_box_visual(half_size=[0.5, 0.5, 0.02], material=material)
                    occluder.build_kinematic().set_pose(sapien.Pose([0.0, 0.0, 0.5]))
                    config = None if pack == "default" else make_default_config(pack)
                    camera = scene.add_camera(
                        "camera", 96, 96, 1.2, 0.05, 20.0, render_config=config
                    )
                    camera.entity.pose = sapien.Pose(
                        [-1.5, 0.0, 0.25], [0.9961947, 0.0, 0.0871557, 0.0]
                    )
                    picture = "Color" if pack == "minimal" else "Lighting"

                    def shadow_patch() -> float:
                        return self._shadow_patch(camera.get_picture(picture)[..., :3])

                    scene.update_render()
                    camera.take_picture()
                    self.assertLess(shadow_patch(), 0.05)

                    # MASK with an alpha below the cutoff cuts the caster out entirely
                    material.alpha_mode = "mask"
                    material.alpha_cutoff = 0.9
                    material.base_color = [1.0, 1.0, 1.0, 0.5]
                    camera.take_picture()
                    self.assertGreater(shadow_patch(), 0.3)

                    # OPAQUE ignores base_color.a: an alpha-0 caster still blocks the light
                    material.alpha_mode = "opaque"
                    material.base_color = [1.0, 1.0, 1.0, 0.0]
                    camera.take_picture()
                    self.assertLess(shadow_patch(), 0.05)

                    # a base colour texture whose alpha is 0 under MASK opens the caster again
                    pixels = np.zeros((2, 2, 4), np.uint8)
                    pixels[..., :3] = 255
                    material.alpha_mode = "mask"
                    material.base_color = [1.0, 1.0, 1.0, 1.0]
                    material.base_color_texture = sapien.render.RenderTexture2D(
                        pixels, "R8G8B8A8Unorm"
                    )
                    camera.take_picture()
                    self.assertGreater(shadow_patch(), 0.3)

                    # clearing the texture restores the caster's shadow
                    material.base_color_texture = None
                    camera.take_picture()
                    self.assertLess(shadow_patch(), 0.05)

                    # a different texture at the same textures[] slot must invalidate too
                    opaque_pixels = np.full((2, 2, 4), 255, np.uint8)
                    material.base_color_texture = sapien.render.RenderTexture2D(
                        opaque_pixels, "R8G8B8A8Unorm"
                    )
                    camera.take_picture()
                    self.assertLess(shadow_patch(), 0.05)
                    material.base_color_texture = sapien.render.RenderTexture2D(
                        pixels, "R8G8B8A8Unorm"
                    )
                    camera.take_picture()
                    self.assertGreater(shadow_patch(), 0.3)

    def test_trimmed_group_ignores_shadow_light_capacity(self) -> None:
        """An Albedo-only group does not draw the shadow pass, even if the scene has more
        shadow-casting directional lights than the full pack supports."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.3] * 3)
            add_box(scene, [0.4] * 3, sapien.Pose())
            for i in range(2):
                scene.add_directional_light([0.1 * i, 0.0, -1.0], [1, 1, 1], shadow=True)
            cam = scene.add_camera("cam", 32, 32, 0.8, 0.1, 20,
                                   render_config=make_default_config())
            cam.entity.pose = sapien.Pose([-3, 0, 0])
            group = sapien.render.RenderSystemGroup([scene.render_system])
            camera_group = group.create_camera_group([cam], ["Albedo"])
            try:
                group.gpu_init()
                group.update_render()
                camera_group.take_picture()
                # an exported CUDA view outlives this scope unless it is released
                view = camera_group.get_picture_cuda("Albedo")
                self.assertEqual(view.shape, [1, 32, 32, 4])
                del view
            finally:
                group.close()


if __name__ == "__main__":
    unittest.main()
