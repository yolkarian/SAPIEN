"""The OpenPBR material in the rasterization packs (common/raster_material.glsl): the coat and the
fuzz layered over the packs' base BRDF, the specular colour and the occlusion texture, in a
deferred pack (`default`, which carries them in the `Material` G-buffer target), a forward pack
(`minimal`) and `point` (deferred, with its own image-based light). The deferred packs are read
before tone mapping (`Lighting`); `minimal` only has its gamma-encoded `Color`."""

import unittest
from typing import Sequence

import numpy as np
import sapien

SIZE = 32
PICTURE = {"default": "Lighting", "minimal": "Color", "point": "Lighting"}
PACKS = tuple(PICTURE)


def centre(pack: str, material: sapien.render.RenderMaterial,
           light_direction: Sequence[float] | None = (1.0, 0.0, 0.0),
           ambient: float = 0.0) -> np.ndarray:
    """Colour of the picture centre: a box face seen straight on from x = -3, lit by a
    directional light (by default from behind the camera) and the ambient light."""
    with sapien.Scene() as scene:
        scene.set_ambient_light([ambient] * 3)
        builder = scene.create_actor_builder()
        builder.add_box_visual(half_size=[0.5] * 3, material=material)
        builder.build_kinematic()
        if light_direction is not None:
            scene.add_directional_light(list(light_direction), [6.0, 6.0, 6.0], shadow=False)
        camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 10.0,
                                  render_config=sapien.render.RenderConfig(pack))
        camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
        scene.update_render()
        camera.take_picture()
        return camera.get_picture(PICTURE[pack])[SIZE // 2, SIZE // 2, :3].astype(np.float64)


def black(**fields) -> sapien.render.RenderMaterial:
    """A black base without base specular, so only the layers can reflect."""
    material = sapien.render.RenderMaterial(base_color=[0.0, 0.0, 0.0, 1.0], specular_weight=0.0)
    for name, value in fields.items():
        setattr(material, name, value)
    return material


class TestRasterLayers(unittest.TestCase):
    def test_the_coat_reflects_over_a_black_base(self) -> None:
        for pack in PACKS:
            with self.subTest(pack=pack):
                bare = centre(pack, black())
                coated = centre(pack, black(coat_weight=1.0, coat_roughness=0.3))
                self.assertGreater(float((coated - bare).min()), 0.2, str((bare, coated)))

    def test_the_fuzz_reflects_over_a_black_base(self) -> None:
        # the sheen lobe vanishes where the half vector is the normal: light at 45 degrees
        grazing = (0.7071068, 0.0, -0.7071068)
        for pack in PACKS:
            with self.subTest(pack=pack):
                bare = centre(pack, black(), grazing)
                fuzzy = centre(pack, black(fuzz_weight=1.0, fuzz_color=[1.0, 1.0, 1.0],
                                           fuzz_roughness=0.5), grazing)
                self.assertGreater(float((fuzzy - bare).min()), 0.05, str((bare, fuzzy)))

    def test_specular_colour_tints_the_dielectric_highlight(self) -> None:
        for pack in PACKS:
            with self.subTest(pack=pack):
                bare = centre(pack, black(specular_weight=1.0, roughness=0.3,
                                          specular_color=[0.0, 0.0, 0.0]))
                tinted = centre(pack, black(specular_weight=1.0, roughness=0.3,
                                            specular_color=[1.0, 0.0, 0.0])) - bare
                self.assertGreater(float(tinted[0]), 0.1, str(tinted))
                self.assertLess(float(abs(tinted[1:]).max()), 0.05 * float(tinted[0]), str(tinted))

    def test_direct_fuzz_is_not_dimmed_by_a_second_cosine(self) -> None:
        """The fuzz lobe already returns f * cos(wi), so a directional light must see it as is. For
        fuzz roughness 0.5 with the camera on the face normal, the lobe at 85 degrees is 0.37 of
        the one at 60 degrees; a second cosine makes that 0.065, and 0.29 instead of 0.64 in the
        `minimal` pack's gamma-encoded `Color`."""
        oblique = (0.5, 0.0, -0.8660254)  # light 60 degrees off the face normal
        grazing = (0.0871557, 0.0, -0.9961947)  # and 85 degrees
        fuzz = dict(fuzz_weight=1.0, fuzz_color=[1.0, 1.0, 1.0], fuzz_roughness=0.5)
        for pack in PACKS:
            with self.subTest(pack=pack):
                near = float(centre(pack, black(**fuzz), oblique).mean())
                far = float(centre(pack, black(**fuzz), grazing).mean())
                self.assertGreater(near, 0.02, str(near))
                ratio = far / near
                if PICTURE[pack] == "Color":  # only `minimal` is gamma encoded
                    ratio = ratio ** 2.2
                self.assertAlmostEqual(ratio, 0.37, delta=0.12, msg=str((near, far)))

    def test_metal_specular_weight_above_one_is_clamped(self) -> None:
        """A metal's F0 is `base_color * specular_weight`, and the spec's range for that weight is
        [0, 1]: the documented `specular_weight = 2 * specular` migration gave 2, which forward
        raster used to scale a metal's reflectance by 1.8 where the deferred pack clamped it at
        pack time. A rough metal with the light behind the camera puts the lobe's peak on the
        centre pixel (0.43 of the light's radiance at 8-bit 173; unclamped 0.86 and 238)."""
        for pack in PACKS:
            with self.subTest(pack=pack):
                def metal(weight: float) -> np.ndarray:
                    return centre(pack, sapien.render.RenderMaterial(
                        base_color=[0.9, 0.9, 0.9, 1], metallic=1.0, specular_weight=weight,
                        roughness=1.0))
                one = metal(1.0)
                self.assertGreater(float(one.min()), 0.05, str(one))
                np.testing.assert_allclose(metal(2.0), one, atol=1e-3, err_msg=str(one))

    def test_the_occlusion_texture_darkens_ambient_light_only(self) -> None:
        pixels = np.full((2, 2, 4), 64, np.uint8)
        pixels[..., 3] = 255
        occlusion = sapien.render.RenderTexture2D(pixels, "R8G8B8A8Unorm")
        for pack in PACKS:
            with self.subTest(pack=pack):
                plain = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 1.0])
                occluded = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 1.0])
                occluded.occlusion_texture = occlusion
                ambient = centre(pack, plain, None, ambient=0.5)
                self.assertGreater(float(ambient.min()), 0.1)
                self.assertLess(float(centre(pack, occluded, None, ambient=0.5).max()),
                                0.8 * float(ambient.min()))
                # direct light is not occluded
                np.testing.assert_allclose(centre(pack, occluded), centre(pack, plain), atol=1e-3)

    def test_zero_coat_ior_renders_finite(self) -> None:
        """coat_ior = 0 must not divide by zero in G-buffer/forward material evaluation: it
        clamps to 1 like everywhere else, so the base specular under the coat (which a black
        base and specular_weight 1 isolate) equals that of coat_ior = 1. Dividing the base IOR
        by the coat IOR made its Fresnel NaN, which clamping hid as a missing highlight."""
        fields = dict(coat_weight=1.0, coat_roughness=0.2, specular_weight=1.0)
        for pack in PACKS:
            with self.subTest(pack=pack):
                unit = centre(pack, black(coat_ior=1.0, **fields))
                self.assertGreater(float(unit.min()), 0.01, f"{pack}: no base highlight {unit}")
                zero = centre(pack, black(coat_ior=0.0, **fields))
                self.assertTrue(np.all(np.isfinite(zero)), f"{pack}: {zero}")
                np.testing.assert_allclose(zero, unit, atol=1e-3, err_msg=pack)

    def test_inplace_alpha_transition_updates_raster_visibility(self) -> None:
        """Mutating a material's base_color alpha across opaque/translucent/invisible thresholds
        must re-record raster draw lists without rebuilding scene topology."""
        for pack in ("default", "minimal"):
            with self.subTest(pack=pack), sapien.Scene() as scene:
                scene.set_ambient_light([0.8, 0.8, 0.8])
                wall_builder = scene.create_actor_builder()
                wall_builder.add_box_visual(
                    half_size=[0.05, 2.0, 2.0],
                    material=sapien.render.RenderMaterial(
                        base_color=[1.0, 1.0, 1.0, 1.0], specular_weight=0.0, roughness=1.0
                    ),
                )
                wall_builder.build_kinematic().set_pose(sapien.Pose([2.0, 0.0, 0.0]))

                box_mat = sapien.render.RenderMaterial(
                    base_color=[1.0, 0.0, 0.0, 1.0], specular_weight=0.0, roughness=1.0
                )
                box_builder = scene.create_actor_builder()
                box_builder.add_box_visual(half_size=[0.4, 0.4, 0.4], material=box_mat)
                box_builder.build_kinematic().set_pose(sapien.Pose([0.0, 0.0, 0.0]))

                camera = scene.add_camera(
                    "camera",
                    SIZE,
                    SIZE,
                    1.0,
                    0.05,
                    10.0,
                    render_config=sapien.render.RenderConfig(pack),
                )
                camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])

                def sample() -> np.ndarray:
                    scene.update_render()
                    camera.take_picture()
                    return camera.get_picture(PICTURE[pack])[SIZE // 2, SIZE // 2, :3].astype(
                        np.float64
                    )

                opaque = sample()
                self.assertGreater(float(opaque[0]), 0.1)
                self.assertLess(float(opaque[1]), 0.05 * float(opaque[0]))

                box_mat.base_color = [1.0, 0.0, 0.0, 0.0]
                invisible = sample()
                self.assertGreater(float(invisible[1]), 0.1, str(invisible))
                self.assertAlmostEqual(
                    float(invisible[0]), float(invisible[1]), delta=0.05 * float(invisible[1])
                )

                box_mat.base_color = [1.0, 0.0, 0.0, 0.5]
                translucent = sample()
                self.assertGreater(float(translucent[1]), 0.05, str(translucent))
                self.assertGreater(float(translucent[0]), float(translucent[1]) * 1.2)

                box_mat.base_color = [1.0, 0.0, 0.0, 1.0]
                restored = sample()
                np.testing.assert_allclose(restored, opaque, atol=1e-3)


def alpha_texture(alpha: float) -> sapien.render.RenderTexture2D:
    """A white base colour texture of uniform alpha."""
    pixels = np.full((2, 2, 4), 255, np.uint8)
    pixels[..., 3] = round(alpha * 255)
    return sapien.render.RenderTexture2D(pixels, "R8G8B8A8Unorm")


class TestRasterAlphaCoverage(unittest.TestCase):
    """Base colour texture alpha under each alpha mode in the rasterization packs. A BLEND
    material whose base colour factor alpha is 1 is drawn by the opaque pass, which cannot blend:
    it alpha-tests at one half like the shadow map does, so a surface is drawn exactly where it
    casts a shadow. The deferred passes used to draw such a texel solid at any alpha above 0
    while the shadow map dropped it below one half."""

    def plate(self, pack: str, alpha: float) -> tuple[bool, float]:
        """Whether the plate is seen straight from above, and the floor's brightness at the
        centre of where its shadow falls relative to the open floor."""
        with sapien.Scene() as scene:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.add_ground(
                0.0,
                render_material=sapien.render.RenderMaterial(
                    base_color=[1, 1, 1, 1], specular_weight=0.0, roughness=1.0
                ),
            )
            material = sapien.render.RenderMaterial(
                base_color=[1.0, 0.2, 0.2, 1.0], specular_weight=0.0, roughness=1.0
            )
            material.alpha_mode = "blend"
            material.base_color_texture = alpha_texture(alpha)
            builder = scene.create_actor_builder()
            builder.add_box_visual(half_size=[0.3, 0.3, 0.01], material=material)
            plate = builder.build_kinematic()
            plate.set_pose(sapien.Pose([0.0, 0.0, 0.5]))
            # 45 degrees down toward +x: the plate's shadow is centred 0.5 m beside it
            scene.add_directional_light(
                [0.7071068, 0.0, -0.7071068], [2.0, 2.0, 2.0], shadow=True,
                shadow_scale=2.0, shadow_near=-5.0, shadow_far=5.0, shadow_map_size=1024,
            )
            config = sapien.render.RenderConfig(pack)
            if "ambientOcclusionStrength" in config.parameters:
                config["ambientOcclusionStrength"] = 0.0
            down = [0.7071068, 0.0, 0.7071068, 0.0]
            above = scene.add_camera("above", SIZE, SIZE, 0.5, 0.1, 10.0, render_config=config)
            above.entity.pose = sapien.Pose([0.0, 0.0, 2.0], down)
            # looks down at the shadow; the plate covers only the bottom rows of its view, away
            # from the pixels read here
            shadow = scene.add_camera("shadow", SIZE, SIZE, 0.5, 0.1, 10.0,
                                      render_config=config)
            shadow.entity.pose = sapien.Pose([0.5, 0.0, 2.0], down)
            scene.update_render()
            above.take_picture()
            shadow.take_picture()
            seen = int(above.get_picture("Segmentation")[SIZE // 2, SIZE // 2, 1])
            lum = shadow.get_picture("Lighting")[..., :3].mean(axis=-1)
            # the corner looks at open floor (x = 1.0, y = 0.5), outside the shadow
            open_floor = float(lum[0, 0])
            self.assertGreater(open_floor, 0.3, f"{pack}: the open floor must be lit")
            return seen == plate.per_scene_id, float(lum[SIZE // 2, SIZE // 2]) / open_floor

    def test_blend_texture_alpha_is_an_alpha_test_in_the_opaque_pass(self) -> None:
        for pack in ("default", "vr_default", "point"):
            with self.subTest(pack=pack):
                seen, shadowed = self.plate(pack, 0.3)
                self.assertFalse(seen, f"{pack}: an alpha 0.3 texel must not be drawn solid")
                self.assertGreater(shadowed, 0.9, f"{pack}: and casts no shadow")
                seen, shadowed = self.plate(pack, 0.7)
                self.assertTrue(seen, f"{pack}: an alpha 0.7 texel is drawn")
                self.assertLess(shadowed, 0.2, f"{pack}: and casts a shadow")

    def test_trivial_pack_cuts_mask_holes(self) -> None:
        """The unlit `trivial` pack honours the alpha mode: a MASK texel below the cutoff is not
        drawn (it was blended at its alpha while still writing depth), an OPAQUE one is drawn
        fully covering whatever its texture alpha."""
        def centre_of(alpha_mode: str) -> tuple[int, float]:
            with sapien.Scene() as scene:
                material = sapien.render.RenderMaterial(base_color=[1.0, 0.0, 0.0, 1.0])
                material.alpha_mode = alpha_mode
                material.base_color_texture = alpha_texture(0.2)
                builder = scene.create_actor_builder()
                builder.add_box_visual(half_size=[0.5] * 3, material=material)
                box = builder.build_kinematic()
                camera = scene.add_camera("camera", SIZE, SIZE, 1.0, 0.05, 10.0,
                                          render_config=sapien.render.RenderConfig("trivial"))
                camera.entity.pose = sapien.Pose([-3.0, 0.0, 0.0])
                scene.update_render()
                camera.take_picture()
                seen = int(camera.get_picture("Segmentation")[SIZE // 2, SIZE // 2, 1])
                alpha = float(camera.get_picture("Color")[SIZE // 2, SIZE // 2, 3])
                return seen == box.per_scene_id, alpha

        seen, _ = centre_of("mask")
        self.assertFalse(seen, "a MASK texel below the cutoff is cut out")
        seen, alpha = centre_of("opaque")
        self.assertTrue(seen)
        self.assertAlmostEqual(alpha, 1.0, delta=1e-3, msg="OPAQUE ignores the texture alpha")


if __name__ == "__main__":
    unittest.main()
