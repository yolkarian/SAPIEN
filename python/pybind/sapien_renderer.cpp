#include "sapien/sapien_renderer/sapien_renderer.h"
#include "array.hpp"
#include "format.hpp"
#include "sapien/physx/physx_system.h"
#include "sapien_type_caster.h"
#include <pybind11/eigen.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/smart_holder.h>
#include <pybind11/stl.h>
#include <svulkan2/core/instance.h>
#include <svulkan2/resource/manager.h>

namespace py = pybind11;

using namespace pybind11::literals;
using namespace sapien;
using namespace sapien::sapien_renderer;

namespace pybind11::detail {

template <> struct type_caster<CameraMode> {
  PYBIND11_TYPE_CASTER(CameraMode, _("typing.Literal['perspective', 'orthographic']"));

  bool load(py::handle src, bool convert) {
    std::string name = py::cast<std::string>(src);
    if (name == "perspective" || name == "pers") {
      value = CameraMode::ePerspective;
      return true;
    } else if (name == "orthographic" || name == "ortho") {
      value = CameraMode::eOrthographic;
      return true;
    }
    return false;
  }

  static py::handle cast(CameraMode const &src, py::return_value_policy policy,
                         py::handle parent) {
    switch (src) {
    case CameraMode::ePerspective:
      return py::str("perspective").release();
    case CameraMode::eOrthographic:
      return py::str("orthographic").release();
    default:
      return py::str("none").release();
    }
  }
};

template <> struct type_caster<CameraPoseMode> {
  PYBIND11_TYPE_CASTER(CameraPoseMode, _("typing.Literal['static', 'cpu', 'cuda']"));

  bool load(py::handle src, bool convert) {
    std::string name = py::cast<std::string>(src);
    if (name == "static") {
      value = CameraPoseMode::eStatic;
      return true;
    } else if (name == "cpu") {
      value = CameraPoseMode::eCpu;
      return true;
    } else if (name == "cuda") {
      value = CameraPoseMode::eCuda;
      return true;
    }
    return false;
  }

  static py::handle cast(CameraPoseMode const &src, py::return_value_policy policy,
                         py::handle parent) {
    switch (src) {
    case CameraPoseMode::eCpu:
      return py::str("cpu").release();
    case CameraPoseMode::eCuda:
      return py::str("cuda").release();
    case CameraPoseMode::eStatic:
    default:
      return py::str("static").release();
    }
  }
};

template <> struct type_caster<LightPoseMode> {
  PYBIND11_TYPE_CASTER(LightPoseMode, _("typing.Literal['static', 'cpu']"));

  bool load(py::handle src, bool convert) {
    std::string name = py::cast<std::string>(src);
    if (name == "static") {
      value = LightPoseMode::eStatic;
      return true;
    } else if (name == "cpu") {
      value = LightPoseMode::eCpu;
      return true;
    }
    return false;
  }

  static py::handle cast(LightPoseMode const &src, py::return_value_policy policy,
                         py::handle parent) {
    switch (src) {
    case LightPoseMode::eCpu:
      return py::str("cpu").release();
    case LightPoseMode::eStatic:
    default:
      return py::str("static").release();
    }
  }
};

template <> struct type_caster<svulkan2::renderer::RTRenderer::DenoiserType> {
  PYBIND11_TYPE_CASTER(svulkan2::renderer::RTRenderer::DenoiserType,
                       _("typing.Literal['none', 'oidn', 'optix']"));

  bool load(py::handle src, bool convert) {
    std::string name = py::cast<std::string>(src);
    if (name == "none") {
      value = svulkan2::renderer::RTRenderer::DenoiserType::eNONE;
      return true;
    } else if (name == "oidn") {
      value = svulkan2::renderer::RTRenderer::DenoiserType::eOIDN;
      return true;
    } else if (name == "optix") {
      value = svulkan2::renderer::RTRenderer::DenoiserType::eOPTIX;
      return true;
    }
    return false;
  }

  static py::handle cast(svulkan2::renderer::RTRenderer::DenoiserType const &src,
                         py::return_value_policy policy, py::handle parent) {
    switch (src) {
    case svulkan2::renderer::RTRenderer::DenoiserType::eOPTIX:
      return py::str("optix").release();
    case svulkan2::renderer::RTRenderer::DenoiserType::eOIDN:
      return py::str("oidn").release();
    case svulkan2::renderer::RTRenderer::DenoiserType::eNONE:
    default:
      return py::str("none").release();
    }
  }
};
} // namespace pybind11::detail

py::array downloadSapienTexture(SapienRenderTexture &texture) {
  vk::Format format = texture.getFormat();
  int channels = getFormatChannels(format);
  int dim = texture.getDim();

  std::vector<py::ssize_t> shape;
  if (dim == 1) {
    shape.push_back(texture.getWidth());
  } else if (dim == 2) {
    shape.push_back(texture.getHeight());
    shape.push_back(texture.getWidth());
  } else if (dim == 3) {
    shape.push_back(texture.getDepth());
    shape.push_back(texture.getHeight());
    shape.push_back(texture.getWidth());
  }
  shape.push_back(channels);

  size_t size = texture.getWidth() * texture.getHeight() * texture.getDepth() *
                svulkan2::getFormatSize(format);
  std::vector<char> data(size);

  texture.download(data.data());
  return py::array(py::dtype(getFormatTypestr(format)), shape, data.data());
}

py::array downloadSapienTexture2D(SapienRenderTexture2D &texture) {
  return downloadSapienTexture(texture);
}

void uploadSapienTexture(SapienRenderTexture &texture, py::array array) {
  if (!(array.flags() & py::array::c_style)) {
    throw std::runtime_error("array is not contiguous.");
  }

  vk::Format format = texture.getFormat();
  int channels = getFormatChannels(format);
  int dim = texture.getDim();

  std::vector<py::ssize_t> shape;
  if (dim == 1) {
    shape.push_back(texture.getWidth());
  } else if (dim == 2) {
    shape.push_back(texture.getHeight());
    shape.push_back(texture.getWidth());
  } else if (dim == 3) {
    shape.push_back(texture.getDepth());
    shape.push_back(texture.getHeight());
    shape.push_back(texture.getWidth());
  }
  shape.push_back(channels);

  // check array matches texture
  if (!array.dtype().is(py::dtype(getFormatTypestr(format)))) {
    throw std::runtime_error("array format does not match texture format");
  }
  if (array.ndim() != static_cast<int>(shape.size())) {
    throw std::runtime_error("array dim does not match texture");
  }
  for (int i = 0; i < array.ndim(); ++i) {
    if (array.shape(0) != shape.at(0)) {
      throw std::runtime_error("array shape does not match texture");
    }
  }

  texture.upload(array.request().ptr);
}

void uploadSapienTexture2D(SapienRenderTexture2D &texture, py::array array) {
  uploadSapienTexture(texture, array);
}

static std::shared_ptr<SapienRenderTexture>
CreateSapienTexture(py::array array, int dim, vk::Format format, uint32_t mipLevels,
                    SapienRenderTexture::FilterMode filterMode,
                    SapienRenderTexture::AddressMode addressMode, bool srgb) {

  if (array.ndim() < 1 || array.ndim() > 4) {
    throw std::runtime_error("invalid numpy array dimension");
  }

  py::dtype dtype(getFormatTypestr(format));
  int channels = getFormatChannels(format);

  std::vector<int> shape;
  for (int i = 0; i < array.ndim(); ++i) {
    shape.push_back(array.shape(i));
  }

  if (channels == 1 && array.ndim() == dim) {
    shape.push_back(1);
  }
  if (static_cast<int>(shape.size()) != dim + 1) {
    throw std::runtime_error("numpy array dimension does not match provided dim");
  }

  if (shape.at(shape.size() - 1) != channels) {
    throw std::runtime_error("numpy array is incompatible with the provided format");
  }

  uint32_t width = 1;
  uint32_t height = 1;
  uint32_t depth = 1;
  if (shape.size() == 2) {
    width = shape[0];
  }
  if (shape.size() == 3) {
    height = shape[0];
    width = shape[1];
  }
  if (shape.size() == 4) {
    depth = shape[0];
    height = shape[1];
    width = shape[2];
  }

  if (shape.size() > 4) {
    // unreachable
    throw std::runtime_error("corrupted shape");
  }

  if (!(array.flags() & py::array::c_style)) {
    throw std::runtime_error("array is not contiguous.");
  }

  if (!array.dtype().is(dtype)) {
    throw std::runtime_error("array dtype [" + std::string(py::str(array.dtype())) +
                             "] is incompatible with texture format [" +
                             FormatToString.at(format) + "]. You may use [" +
                             std::string(py::str(dtype)) + "] instead.");
    // FIXME: figure out how to properly cast the array

    // printf("casting array!\n");
    // auto newArray = py::detail::npy_api::get().PyArray_FromAny_(
    //     array.release().ptr(), dtype.release().ptr(), 0, 0,
    //     py::detail::npy_api::NPY_ARRAY_ENSUREARRAY_ |
    //         py::detail::npy_api::NPY_ARRAY_C_CONTIGUOUS_ |
    //         py::detail::npy_api::NPY_ARRAY_FORCECAST_,
    //     nullptr);
    // array = py::reinterpret_steal<py::array>(newArray);
  }

  char *data = reinterpret_cast<char *>(array.request().ptr);
  std::vector<char> rawData = {data, data + array.nbytes()};

  return std::make_shared<SapienRenderTexture>(width, height, depth, format, rawData, dim,
                                               mipLevels, filterMode, addressMode, srgb);
}

// TODO: merge with previous function
static std::shared_ptr<SapienRenderTexture2D>
CreateSapienTexture2D(py::array array, vk::Format format, uint32_t mipLevels,
                      SapienRenderTexture::FilterMode filterMode,
                      SapienRenderTexture::AddressMode addressMode, bool srgb) {

  if (array.ndim() != 2 && array.ndim() != 3) {
    throw std::runtime_error("invalid numpy array dimension");
  }

  py::dtype dtype(getFormatTypestr(format));
  int channels = getFormatChannels(format);

  if (array.ndim() == 2 && channels != 1) {
    throw std::runtime_error("numpy array dimension is not compatible");
  }
  if (array.ndim() == 3 && channels != array.shape(2)) {
    throw std::runtime_error("numpy array dimension is not compatible");
  }

  uint32_t width = array.shape(1);
  uint32_t height = array.shape(0);

  if (!(array.flags() & py::array::c_style)) {
    throw std::runtime_error("array is not contiguous.");
  }

  if (!array.dtype().is(dtype)) {
    throw std::runtime_error("array dtype [" + std::string(py::str(array.dtype())) +
                             "] is incompatible with texture format [" +
                             FormatToString.at(format) + "]. You may use [" +
                             std::string(py::str(dtype)) + "] instead.");
  }

  char *data = reinterpret_cast<char *>(array.request().ptr);
  std::vector<char> rawData = {data, data + array.nbytes()};

  return std::make_shared<SapienRenderTexture2D>(width, height, format, rawData, mipLevels,
                                                 filterMode, addressMode, srgb);
}

namespace pybind11::detail {

template <> struct type_caster<vk::Format> {
  PYBIND11_TYPE_CASTER(vk::Format, _("str"));

  bool load(py::handle src, bool convert) {
    std::string name = py::cast<std::string>(src);
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (!StringToFormat.contains(name)) {
      return false;
    }
    value = StringToFormat.at(name);
    return true;
  }

  static py::handle cast(vk::Format const &src, py::return_value_policy policy,
                         py::handle parent) {
    if (!FormatToString.contains(src)) {
      throw std::runtime_error("unsupported image format");
    }
    return py::str(FormatToString.at(src)).release();
  }
};

template <> struct type_caster<vk::CullModeFlagBits> {
  PYBIND11_TYPE_CASTER(vk::CullModeFlagBits, _("typing.Literal['back', 'front', 'none', 'both']"));

  bool load(py::handle src, bool convert) {
    std::string name = py::cast<std::string>(src);
    if (name == "back") {
      value = vk::CullModeFlagBits::eBack;
      return true;
    } else if (name == "front") {
      value = vk::CullModeFlagBits::eFront;
      return true;
    } else if (name == "none") {
      value = vk::CullModeFlagBits::eNone;
      return true;
    } else if (name == "both" || name == "front_and_back") {
      value = vk::CullModeFlagBits::eFrontAndBack;
      return true;
    }
    return false;
  }

  static py::handle cast(vk::CullModeFlagBits const &src, py::return_value_policy policy,
                         py::handle parent) {
    switch (src) {
    case vk::CullModeFlagBits::eBack:
      return py::str("back").release();
    case vk::CullModeFlagBits::eFront:
      return py::str("front").release();
    case vk::CullModeFlagBits::eFrontAndBack:
      return py::str("both").release();
    case vk::CullModeFlagBits::eNone:
      return py::str("none").release();
    }
    throw std::runtime_error("invalid culling");
  }
};

template <> struct type_caster<vk::FrontFace> {
  PYBIND11_TYPE_CASTER(vk::FrontFace, _("typing.Literal['counterclockwise', 'clockwise']"));

  bool load(py::handle src, bool convert) {
    std::string name = py::cast<std::string>(src);
    if (name == "clockwise") {
      value = vk::FrontFace::eClockwise;
      return true;
    } else if (name == "counterclockwise") {
      value = vk::FrontFace::eCounterClockwise;
      return true;
    }
    return false;
  }

  static py::handle cast(vk::FrontFace const &src, py::return_value_policy policy,
                         py::handle parent) {
    switch (src) {
    case vk::FrontFace::eClockwise:
      return py::str("clockwise").release();
    case vk::FrontFace::eCounterClockwise:
      return py::str("counterclockwise").release();
    }
    throw std::runtime_error("invalid front face");
  }
};

template <> struct type_caster<SapienRenderTexture::FilterMode> {
  PYBIND11_TYPE_CASTER(SapienRenderTexture::FilterMode, _("typing.Literal['nearest', 'linear']"));

  bool load(py::handle src, bool convert) {
    std::string name = py::cast<std::string>(src);
    if (name == "nearest") {
      value = SapienRenderTexture::FilterMode::eNEAREST;
      return true;
    } else if (name == "linear") {
      value = SapienRenderTexture::FilterMode::eLINEAR;
      return true;
    }
    return false;
  }

  static py::handle cast(SapienRenderTexture::FilterMode const &src,
                         py::return_value_policy policy, py::handle parent) {
    switch (src) {
    case SapienRenderTexture::FilterMode::eNEAREST:
      return py::str("nearest").release();
    case SapienRenderTexture::FilterMode::eLINEAR:
      return py::str("linear").release();
    }
    throw std::runtime_error("invalid filter mode");
  }
};

template <> struct type_caster<SapienRenderTexture::AddressMode> {
  PYBIND11_TYPE_CASTER(SapienRenderTexture::AddressMode,
                       _("typing.Literal['repeat', 'border', 'edge', 'mirror']"));

  bool load(py::handle src, bool convert) {
    std::string name = py::cast<std::string>(src);
    if (name == "repeat") {
      value = SapienRenderTexture::AddressMode::eREPEAT;
      return true;
    } else if (name == "border") {
      value = SapienRenderTexture::AddressMode::eBORDER;
      return true;
    } else if (name == "edge") {
      value = SapienRenderTexture::AddressMode::eEDGE;
      return true;
    } else if (name == "mirror") {
      value = SapienRenderTexture::AddressMode::eMIRROR;
      return true;
    }
    return false;
  }

  static py::handle cast(SapienRenderTexture::AddressMode const &src,
                         py::return_value_policy policy, py::handle parent) {
    switch (src) {
    case SapienRenderTexture::AddressMode::eREPEAT:
      return py::str("repeat").release();
    case SapienRenderTexture::AddressMode::eBORDER:
      return py::str("border").release();
    case SapienRenderTexture::AddressMode::eEDGE:
      return py::str("edge").release();
    case SapienRenderTexture::AddressMode::eMIRROR:
      return py::str("mirror").release();
    }
    throw std::runtime_error("invalid address mode");
  }
};

} // namespace pybind11::detail

namespace {

/** a Python bool/int/float/str as a pack.json value; ints stay ints so a float parameter can
 *  convert them, and anything else is a type error naming the parameter */
PackValue packValueOf(std::string const &name, py::object const &value) {
  if (py::isinstance<py::bool_>(value)) {
    return value.cast<bool>();
  }
  if (py::isinstance<py::int_>(value)) {
    return value.cast<int>();
  }
  if (py::isinstance<py::float_>(value)) {
    return value.cast<float>();
  }
  if (py::isinstance<py::str>(value)) {
    return value.cast<std::string>();
  }
  throw std::runtime_error("render config parameter \"" + name +
                           "\" must be a bool, int, float or str, not " +
                           std::string(py::str(value.get_type())));
}

py::object packValueToPython(PackValue const &value) {
  if (std::holds_alternative<bool>(value)) {
    return py::bool_(std::get<bool>(value));
  }
  if (std::holds_alternative<int>(value)) {
    return py::int_(std::get<int>(value));
  }
  if (std::holds_alternative<float>(value)) {
    return py::float_(std::get<float>(value));
  }
  return py::str(std::get<std::string>(value));
}

} // namespace

void init_sapien_renderer(py::module &sapien) {
  auto m = sapien.def_submodule("render");

  auto PyRenderSceneLoaderNode = py::class_<RenderSceneLoaderNode>(m, "RenderSceneLoaderNode");

  ////////// global //////////

  m.def("_internal_set_shader_search_path", &SapienRendererDefault::internalSetShaderSearchPath,
        py::arg("path"))
      .def("set_imgui_ini_filename", &SapienRendererDefault::setImguiIniFilename,
           py::arg("filename"))
      .def("set_vr_action_manifest_filename", &SapienRendererDefault::setVRActionManifestFilename,
           py::arg("filename"))
      .def("enable_vr", &SapienRendererDefault::enableVR,
           "Enable VR via Steam. Must be called before creating RenderSystem or sapien Scene.")
      .def("get_vr_enabled", &SapienRendererDefault::getVREnabled)
      .def(
          "_force_vr_shutdown",
          []() {
            // VR is process-wide: it belongs to the shared Vulkan instance.
            svulkan2::core::Instance::Get()->shutdownVR();
          },
          "SteamVR will be permanently broken (even across processes) when the process is killed "
          "without shutting down VR. This function is used to force shutting down VR when you "
          "know SAPIEN will be killed without a clean shutdown.")

      .def("set_default_render_config",
           [](std::string const &target, RenderConfig const &config) {
             SapienRendererDefault::setDefaultRenderConfig(target, config);
           },
           py::arg("target"), py::arg("render_config"),
           R"doc(
Set the process-wide default render config copied by cameras ('camera') or windows and VR
('viewer') created without an explicit config. Consumers created earlier keep the config they
copied.)doc")
      .def("get_default_render_config", &SapienRendererDefault::getDefaultRenderConfig,
           py::arg("target"),
           "Copy of the process-wide default render config of 'camera' or 'viewer'.")

      .def("get_imgui_ini_filename", &SapienRendererDefault::getImguiIniFilename)
      .def("get_vr_action_manifest_filename", &SapienRendererDefault::getVRActionManifestFilename)

      .def("set_log_level", &svulkan2::logger::setLogLevel, py::arg("level"))
      .def(
          "clear_cache",
          [](bool models, bool images, bool shaders) {
            SapienRenderEngine::Get()->getResourceManager()->clearCachedResources(models, images,
                                                                                  shaders);
            if (shaders) {
              // parsed pack.json manifests are cached per pack directory: drop them with the
              // compiled shaders so an edited pack.json is picked up
              clearPackManifestCache();
            }
          },
          py::arg("models") = true, py::arg("images") = true, py::arg("shaders") = false,
          R"doc(Drop cached models, images and compiled shaders. `shaders=True` also drops the
parsed pack.json manifests, so an edited pack.json is read again by the next RenderConfig.)doc")

      .def(
          "load_scene",
          [](std::string const &filename, bool applyScale) {
            return LoadScene(filename, applyScale);
          },
          py::arg("filename"), py::arg("apply_scale") = true)
      .def("get_device_summary", []() { return SapienRenderEngine::Get()->getSummary(); })

      .def("set_global_config", &SapienRendererDefault::setGlobalConfig,
           py::arg("max_num_materials") = 128, py::arg("max_num_textures") = 512,
           py::arg("default_mipmap_levels") = 1, py::arg("do_not_load_texture") = false,
           "Sets global properties for SAPIEN renderer. This function should only be called "
           "before creating any renderer-related objects.")

      .def("set_light_poses", &batchSetLightPoses, py::arg("lights"), py::arg("poses"),
           R"doc(
Batch-set the local pose of lights, primarily for per-environment lighting randomization.
Each row of poses is [x, y, z, qw, qx, qy, qz] (the world pose when the owning entity pose is
identity); quaternions are normalized before being applied.

The whole batch is validated first and a failed call never leaves it partially applied.
Lights sealed by a RenderSystemGroup must use pose mode 'cpu'; the poses take effect at the
next update_render().

Args:
    lights: list of RenderLightComponent
    poses: [N, 7] array of poses, one [x, y, z, qw, qx, qy, qz] row per light)doc")
      .def("set_light_directions", &batchSetLightDirections, py::arg("lights"),
           py::arg("directions"),
           R"doc(
Batch-point directional lights along directions, primarily for per-environment lighting
randomization. SAPIEN lights shine along +x of their pose; each light's local position is
kept. Every other light type is rejected.

The whole batch is validated first and a failed call never leaves it partially applied.
Lights sealed by a RenderSystemGroup must use pose mode 'cpu'; the directions take effect at
the next update_render().

Args:
    lights: list of RenderDirectionalLightComponent
    directions: [N, 3] array of finite non-zero directions, one row per light)doc")
      .def("set_light_colors", &batchSetLightColors, py::arg("lights"), py::arg("colors"),
           R"doc(
Batch-set light colors, primarily for per-environment lighting randomization. Colors are
finite non-negative [r, g, b] rows; values above 1 are valid HDR intensities.

The whole batch is validated first and a failed call never leaves it partially applied.
Colors stay CPU real-time in every pose mode; they take effect at the next update_render()
(or immediately for ordinary CPU rendering).

Args:
    lights: list of RenderLightComponent
    colors: [N, 3] array of colors, one row per light)doc");

  ////////// end global //////////

  auto PySapienRenderer = py::class_<SapienRenderEngine>(m, "SapienRenderer");
  auto PyRenderTexture = py::class_<SapienRenderTexture>(m, "RenderTexture");
  auto PyRenderTexture2D = py::class_<SapienRenderTexture2D>(m, "RenderTexture2D");

  // auto PyRenderTargetCuda = py::class_<SapienRenderImageCuda>(m, "RenderImageCuda");

  auto PyRenderCubemap = py::class_<SapienRenderCubemap>(m, "RenderCubemap");
  auto PyRenderMaterial = py::class_<SapienRenderMaterial>(m, "RenderMaterial");
  auto PyRenderShapeTriangleMeshPart =
      py::class_<RenderShapeTriangleMeshPart>(m, "RenderShapeTriangleMeshPart");

  auto PyRenderShape = py::class_<RenderShape>(m, "RenderShape");
  auto PyRenderShapePrimitive =
      py::class_<RenderShapePrimitive, RenderShape>(m, "RenderShapePrimitive");
  auto PyRenderShapePlane =
      py::class_<RenderShapePlane, RenderShapePrimitive>(m, "RenderShapePlane");
  auto PyRenderShapeBox = py::class_<RenderShapeBox, RenderShapePrimitive>(m, "RenderShapeBox");
  auto PyRenderShapeSphere =
      py::class_<RenderShapeSphere, RenderShapePrimitive>(m, "RenderShapeSphere");
  auto PyRenderShapeCapsule =
      py::class_<RenderShapeCapsule, RenderShapePrimitive>(m, "RenderShapeCapsule");
  auto PyRenderShapeCylinder =
      py::class_<RenderShapeCylinder, RenderShapePrimitive>(m, "RenderShapeCylinder");
  auto PyRenderShapeTriangleMesh =
      py::class_<RenderShapeTriangleMesh, RenderShape>(m, "RenderShapeTriangleMesh");

  auto PyRenderConfig = py::class_<RenderConfig>(m, "RenderConfig");

  auto PyRenderSystem = py::class_<SapienRendererSystem, System>(m, "RenderSystem");

  auto PyRenderSystemGroup = py::class_<BatchedRenderSystem>(m, "RenderSystemGroup");
  auto PyCameraGroup = py::class_<BatchedCamera>(m, "RenderCameraGroup");

  auto PyRenderBodyComponent =
      py::class_<SapienRenderBodyComponent, Component>(m, "RenderBodyComponent");
  auto PyRenderPointCloudComponent =
      py::class_<PointCloudComponent, Component>(m, "RenderPointCloudComponent");
  auto PyRenderCameraComponent =
      py::class_<SapienRenderCameraComponent, Component>(m, "RenderCameraComponent");
  auto PyRenderLightComponent =
      py::class_<SapienRenderLightComponent, Component>(m, "RenderLightComponent");
  auto PyRenderPointLightComponent =
      py::class_<SapienRenderPointLightComponent, SapienRenderLightComponent>(
          m, "RenderPointLightComponent");
  auto PyRenderDirectionalLightComponent =
      py::class_<SapienRenderDirectionalLightComponent, SapienRenderLightComponent>(
          m, "RenderDirectionalLightComponent");
  auto PyRenderSpotLightComponent =
      py::class_<SapienRenderSpotLightComponent, SapienRenderLightComponent>(
          m, "RenderSpotLightComponent");
  auto PyRenderTexturedLightComponent =
      py::class_<SapienRenderTexturedLightComponent, SapienRenderSpotLightComponent>(
          m, "RenderTexturedLightComponent");
  auto PyRenderParallelogramLightComponent =
      py::class_<SapienRenderParallelogramLightComponent, SapienRenderLightComponent>(
          m, "RenderParallelogramLightComponent");
  auto PyRenderCudaMeshComponent =
      py::class_<CudaDeformableMeshComponent, Component>(m, "RenderCudaMeshComponent");

  auto PyRenderWindow = py::class_<SapienRendererWindow>(m, "RenderWindow");
  auto PyRenderVRDisplay = py::class_<SapienVRDisplay>(m, "RenderVRDisplay");

  PySapienRenderer
      .def(py::init([]() { return SapienRenderEngine::Get(); }),
           R"doc(
The process-wide render engine. It selects no render device: pass the device to
RenderSystem(device); RenderSystem() without one, windows and VR use the default render device.
)doc")
      .def_property_readonly("_internal_context",
                             [](SapienRenderEngine &engine) { return engine.getContext(); });

  m.def("get_live_resources", []() {
     auto r = renderLiveResources();
     return py::dict("renderer_systems"_a = r.rendererSystems,
                     "external_engine_owners"_a = r.externalEngineOwners,
                     "engine_exists"_a = r.engineExists);
   })
      .def("can_shutdown", &renderCanShutdown)
      .def("shutdown", &renderShutdown,
           R"doc(Job-scope terminal shutdown of SAPIEN rendering. Waits for Vulkan work and
destroys RenderEngine/context after every viewer, camera/system group, renderer system and
render object is released. Idempotent; raises without mutation while resources remain.)doc");

  auto releaseGil = py::call_guard<py::gil_scoped_release>();

  PyRenderSystemGroup
      .def(py::init<std::vector<std::shared_ptr<SapienRendererSystem>>>(), py::arg("systems"))
      .def("close", &BatchedRenderSystem::close, releaseGil)
      .def_property_readonly("is_closed", &BatchedRenderSystem::isClosed)
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__",
           [](BatchedRenderSystem &s, py::object const &, py::object const &, py::object const &) {
             py::gil_scoped_release release;
             s.close();
           })
      .def("create_camera_group", &BatchedRenderSystem::createCameraBatch, py::arg("cameras"),
           py::arg("picture_names"))
      .def("set_cuda_stream", &BatchedRenderSystem::setCudaStream, py::arg("stream"),
           R"doc(
CUDA stream for the CUDA work of this group and its camera groups: pose transfer kernels and
the hand-off of pictures. Use the stream of the PhysX system that writes the pose buffer, so
update_render() reads the poses its fetches wrote. The stream must belong to the group's
device; a stream of another device raises RuntimeError. Its camera groups switch with it, and
the new stream then waits for work already submitted to the previous one.)doc")
      .def("set_cuda_poses", &BatchedRenderSystem::setPoseSource, py::arg("pose_buffer"))
      .def("gpu_init", &BatchedRenderSystem::gpuInit, releaseGil,
           R"doc(
One-time initialization and seal. Resolves final output selections including shared scenes,
validates their PhysX GPU systems, binds dynamic bodies and mounted cameras, parses camera and
light pose modes, prepares resources, snapshots static state, seals pose ownership, and freezes
topology. Configure create_camera_group(), pose modes, and, when GPU objects or mounted cameras
exist, set_cuda_poses() before calling; afterwards the steady state is update_render() plus
capture only.)doc")
      .def("update_render", &BatchedRenderSystem::update, releaseGil,
           R"doc(
Per-frame grouped update. It refreshes CPU components (raising if a sealed static pose was
tampered with), uploads dirty CPU camera state (projection/intrinsics and cpu-mode poses) and
dirty scene/light state (colors, FOVs, shapes, shadow parameters, ambient, cpu-mode light
poses), then performs CUDA operations to transfer poses from the buffer provided by
:func:`set_cuda_poses` into render systems: object transforms plus the view matrices of mounted
and cuda-mode cameras. With a ray-tracing shader pack, it also updates rigid TLAS instances and
resets accumulation. When nothing changed on the CPU, no CPU upload is performed.

The transfer runs after the work already submitted to the stream provided by
:func:`set_cuda_stream`, without blocking the host. When CPU camera or light state changed
since the previous call, it first waits on the host until the group's in-flight take_picture()
finished. Releases the GIL; calls into this group and its camera groups from several threads are
serialized.
)doc");

  PyCameraGroup.def("close", &BatchedCamera::close, releaseGil)
      .def_property_readonly("is_closed", &BatchedCamera::isClosed)
      .def_property_readonly("outstanding_cuda_view_count",
                             &BatchedCamera::outstandingCudaViewCount)
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__",
           [](BatchedCamera &s, py::object const &, py::object const &, py::object const &) {
             py::gil_scoped_release release;
             s.close();
           })
      .def("take_picture", &BatchedCamera::takePicture, releaseGil, R"doc(
Render every camera of the group and copy the pictures into the group's CUDA buffers. Returns
once submitted; it blocks the host only until this group's previous take_picture() finished.

The copy overwrites the buffers returned by get_picture_cuda(). It first waits for all work
submitted to the group's CUDA stream so far, so consumers of the previous pictures on that stream,
or on other streams fenced with gpu_wait_for(), finish reading them first. Releases the GIL.)doc")
      .def("get_picture_cuda", &BatchedCamera::getPictureCuda, py::arg("name"), R"doc(
CUDA view of the named picture of every camera, valid after take_picture(). DLPack consumers
(torch.from_dlpack, jax.dlpack.from_dlpack, ...) on another stream wait for the group's stream
through the export handshake. The next take_picture() overwrites the buffer: copy what must
outlive it, and fence consumers on other streams with gpu_wait_for().)doc")
      .def("set_pose_mode", &BatchedCamera::setPoseMode, py::arg("camera"), py::arg("mode"),
           R"doc(
Configure a member camera's pose source before RenderSystemGroup.gpu_init():
'static' (default): the pose is a one-time snapshot at gpu_init(); CPU pose setters raise.
'cpu': the CPU pose stays authoritative; set_local_pose()/entity pose changes upload at the
next update_render().
'cuda': the camera receives a group-owned CUDA pose row [px, py, pz, qw, qx, qy, qz]
(cuda_poses / set_cuda_pose); CPU pose setters raise.
Cameras mounted on PhysX GPU bodies are automatically CUDA-attached (they follow the parent
pose row without a group row) and cannot be configured 'cpu' or 'static'.
Projection/intrinsics stay CPU real-time in every mode.)doc")
      .def_property_readonly("cuda_poses", &BatchedCamera::getCudaPoseHandle,
                             R"doc(
CUDA buffer of world pose rows [px, py, pz, qw, qx, qy, qz] for the cameras configured with
pose mode 'cuda'. Rows are seeded once from the CPU pose at gpu_init(); write rows on the GPU
(or copy explicitly) before update_render(). The buffer only exists when at least one camera
uses pose mode 'cuda'.)doc")
      .def("get_cuda_pose_index", &BatchedCamera::getCudaPoseIndex, py::arg("camera"),
           R"doc(
Row index of a cuda-mode camera in cuda_poses. Raises for mounted cameras (their pose derives
from the GPU parent) and for cameras with pose mode 'static' or 'cpu'.)doc")
      .def("set_cuda_pose", &BatchedCamera::setCudaPose, py::arg("camera"), py::arg("pose"),
           releaseGil,
           R"doc(
Copy one CPU-authored world pose into a cuda-mode camera's CUDA pose row on the camera group's
configured CUDA stream. This synchronous convenience call is ordered with transform updates on
that stream; the pose takes effect at the next update_render(). Releases the GIL.)doc");

#ifdef SAPIEN_CUDA
  PyCameraGroup.def(
      "gpu_wait_for",
      [](BatchedCamera &camera, py::object array) {
        int cudaId = camera.getCudaDeviceId();
        uintptr_t stream = camera.getCudaStreamHandle();
        // The handshake enqueues the wait; nothing reads the array, so nothing is kept alive.
        BorrowCudaArray(array, cudaId, stream);
        py::gil_scoped_release release;
        auto lock = camera.lockGpuApi();
        FollowStream(cudaId, stream, camera.getCudaStreamHandle());
      },
      py::arg("array"),
      R"doc(Make the group's CUDA stream wait until ``array`` is ready, without blocking the
host.

``array`` is any ``__dlpack__`` producer on the group's device (JAX array, torch tensor, CuPy
array), a ``__cuda_array_interface__`` object with a ``stream`` entry, or a ``sapien.CudaArray``.
Pass the output of a consumer that read the pictures (or wrote ``cuda_poses``) on another stream:
the next take_picture() then overwrites the pictures, and update_render() reads the poses, only
after that consumer finished.)doc");
#endif

  PyRenderConfig
      .def(py::init<std::string const &, std::optional<std::string> const &>(),
           py::arg("shader_pack") = "default", py::arg("preset") = py::none(),
           R"doc(
Per-camera render configuration replacing the process-wide render setters.

`shader_pack` is a built-in pack name resolved under the shader search path (for example
"default", "rt", "rt_batch") or a directory path. It is resolved and validated immediately: it
must contain gbuffer.vert (rasterization), camera.rgen (ray tracing) or batch.comp (batched ray
tracing) next to the pack.json that declares the pack's parameters. A pack without pack.json, or
with a malformed one, raises.

`preset` expands a preset of that pack.json into assignments, for example
``RenderConfig("rt_batch", preset="pbr")``.

Consumers copy the config: editing it afterwards does not affect cameras or windows that
already exist.

``cfg[name] = value`` is checked immediately against pack.json (unknown name, wrong type or out
of range raise naming the key and the pack) and ``cfg[name]`` returns the effective value: the
assignment, else the parameter's default. Use ``cfg.parameters`` to inspect the pack's
parameters and ``cfg.presets`` the preset names.
)doc")
      .def_property("shader_pack", &RenderConfig::getShaderPack, &RenderConfig::setShaderPack,
                    R"doc(Canonical shader pack directory. Assigning re-validates every explicit
assignment against the new pack.json and raises without changing anything if one is invalid.)doc")
      .def_property_readonly("kind", &RenderConfig::getKindName, R"doc(
What the pack renders: "raster" (gbuffer.vert), "ray_tracing" (camera.rgen, one renderer per
camera) or "batch_ray_tracing" (batch.comp, one renderer per RenderCameraGroup). A batch pack has
no per-camera renderer: add its cameras to one RenderCameraGroup.)doc")
      .def_property_readonly("is_ray_tracing", &RenderConfig::isRayTracing,
                             "True for both ray tracing kinds, including batch_ray_tracing.")
      .def_property_readonly("is_batch_ray_tracing", &RenderConfig::isBatchRayTracing,
                             "True when the pack renders only through a RenderCameraGroup.")
      .def(
          "__getitem__",
          [](RenderConfig const &config, std::string const &name) {
            // an unassigned parameter reports its pack.json default; an unknown one raises
            return packValueToPython(config.getParameter(name));
          },
          py::arg("name"), "Effective value of a parameter: the assignment, else the default.")
      .def("__setitem__",
           [](RenderConfig &config, std::string const &name, py::object const &value) {
             config.setParameter(name, packValueOf(name, value));
           },
           py::arg("name"), py::arg("value"),
           "Assign a parameter, checked against pack.json: name, type and range.")
      .def("__contains__",
           [](RenderConfig const &config, std::string const &name) {
             return config.hasParameter(name);
           },
           py::arg("name"), "True when the parameter is explicitly assigned.")
      .def("__delitem__", &RenderConfig::removeParameter, py::arg("name"),
           "Revert a parameter to its pack.json default.")
      .def_property_readonly("properties", &RenderConfig::getProperties,
                             "Copy of the explicitly assigned parameters as a dict.")
      .def_property_readonly(
          "parameters",
          [](RenderConfig const &config) {
            // a dict keeps insertion order, which is the file order of pack.json
            py::dict result;
            for (auto const &parameter : config.describeParameters()) {
              py::dict described;
              described["kind"] = parameter.kind;
              described["type"] = parameter.type;
              described["default"] = packValueToPython(parameter.defaultValue);
              if (parameter.minimum) {
                described["minimum"] = *parameter.minimum;
              }
              if (parameter.maximum) {
                described["maximum"] = *parameter.maximum;
              }
              if (!parameter.values.empty()) {
                described["values"] = parameter.values;
              }
              described["description"] = parameter.description;
              result[py::str(parameter.name)] = described;
            }
            return result;
          },
          R"doc(Copy of the pack.json parameters, in file order: name -> dict with "kind"
("uniform" or "variant"), "type" ("bool", "int", "float" or "enum"), "default", the inclusive
"minimum"/"maximum" of numeric parameters, the "values" of enum parameters and a
"description".)doc")
      .def_property_readonly("presets", &RenderConfig::getPresets,
                             "Preset names the pack.json declares, in file order.")
      .def_property("denoiser", &RenderConfig::getDenoiser, &RenderConfig::setDenoiser,
                    "Ray tracing denoiser; a rasterization pack rejects a denoiser other than "
                    "'none' when the renderer is created.")
      .def_property("msaa", &RenderConfig::getMSAA, &RenderConfig::setMSAA,
                    "MSAA sample count, one of 1, 2, 4, 8.")
      .def_property(
          "picture_formats",
          [](RenderConfig const &config) {
            std::map<std::string, vk::Format> formats = config.getPictureFormats();
            py::dict result;
            for (auto const &[name, format] : formats) {
              result[py::str(name)] = py::cast(format);
            }
            return result;
          },
          [](RenderConfig &config, py::dict const &formats) {
            std::map<std::string, vk::Format> parsed;
            for (auto const &[name, format] : formats) {
              parsed[py::cast<std::string>(name)] = py::cast<vk::Format>(format);
            }
            config.setPictureFormats(parsed);
          },
          "Render target name -> image format string, e.g. {'Color': 'r8g8b8a8unorm'}. Supported "
          "by rasterization and rt_batch packs; standalone ray tracing packs reject non-empty "
          "maps.")
      .def("copy", [](RenderConfig const &config) { return RenderConfig(config); })
      .def("__eq__",
           [](RenderConfig const &config, py::object const &other) {
             if (!py::isinstance<RenderConfig>(other)) {
               return false;
             }
             return config == other.cast<RenderConfig const &>();
           })
      .def("__ne__",
           [](RenderConfig const &config, py::object const &other) {
             if (!py::isinstance<RenderConfig>(other)) {
               return true;
             }
             return config != other.cast<RenderConfig const &>();
           })
      .def("__repr__", &RenderConfig::toString);

  PyRenderSystem
      .def(py::init([](std::shared_ptr<Device> device) {
             return std::make_shared<SapienRendererSystem>(device);
           }),
           py::arg("device") = nullptr)
      .def(py::init([](std::string const &device) {
             return std::make_shared<SapienRendererSystem>(findDevice(device));
           }),
           py::arg("device"))
      .def("close", &SapienRendererSystem::close)
      .def_property_readonly("is_closed", &SapienRendererSystem::isClosed)
      .def_property_readonly("outstanding_cuda_view_count",
                             &SapienRendererSystem::outstandingCudaViewCount)
      .def("__enter__", [](py::object self) { return self; })
      .def("__exit__", [](SapienRendererSystem &s, py::object const &, py::object const &,
                           py::object const &) { s.close(); })
      .def_property_readonly("device", &SapienRendererSystem::getDevice)
      .def_property("ambient_light", &SapienRendererSystem::getAmbientLight,
                    &SapienRendererSystem::setAmbientLight)
      .def("get_ambient_light", &SapienRendererSystem::getAmbientLight)
      .def("set_ambient_light", &SapienRendererSystem::setAmbientLight, py::arg("color"))
      .def_property_readonly("scene_light_state_version",
                             &SapienRendererSystem::getLightStateVersion,
                             R"doc(
Coarse dirty version of the CPU scene/light state (light properties, cpu-mode light poses,
ambient light). RenderSystemGroup.update_render() re-uploads light state only when this
version moved; an unchanged version means zero per-frame light uploads.)doc")

      .def_property_readonly("cameras", &SapienRendererSystem::getCameraComponents)
      .def("get_cameras", &SapienRendererSystem::getCameraComponents)

      .def_property_readonly("render_bodies", &SapienRendererSystem::getRenderBodyComponents)
      .def("get_render_bodies", &SapienRendererSystem::getRenderBodyComponents)

      .def_property_readonly("point_clouds", &SapienRendererSystem::getPointCloudComponents)
      .def("get_point_clouds", &SapienRendererSystem::getPointCloudComponents)

      .def_property_readonly("lights", &SapienRendererSystem::getLightComponents)
      .def("get_lights", &SapienRendererSystem::getLightComponents)

      .def_property("cubemap", &SapienRendererSystem::getCubemap,
                    &SapienRendererSystem::setCubemap)
      .def("get_cubemap", &SapienRendererSystem::getCubemap)
      .def("set_cubemap", &SapienRendererSystem::setCubemap, py::arg("cubemap"))

      .def_property("batched_render_shared", &SapienRendererSystem::isBatchedRenderShared,
                    &SapienRendererSystem::setBatchedRenderShared)
      .def("get_batched_render_shared", &SapienRendererSystem::isBatchedRenderShared)
      .def("set_batched_render_shared", &SapienRendererSystem::setBatchedRenderShared,
           py::arg("shared"))

      // .def("disable_auto_upload", &SapienRendererSystem::disableAutoUpload)

      .def_property_readonly("cuda_object_transforms",
                             &SapienRendererSystem::getTransformCudaArray)

      .def_property_readonly("_internal_scene", &SapienRendererSystem::getScene);

  PyRenderTexture
      .def(py::init(&CreateSapienTexture), py::arg("array"), py::arg("dim"), py::arg("format"),
           py::arg("mipmap_levels") = 1,
           py::arg("filter_mode") = SapienRenderTexture::FilterMode::eLINEAR,
           py::arg("address_mode") = SapienRenderTexture::AddressMode::eREPEAT,
           py::arg("srgb") = false)
      .def_property_readonly("width", &SapienRenderTexture::getWidth)
      .def("get_width", &SapienRenderTexture::getWidth)
      .def_property_readonly("height", &SapienRenderTexture::getHeight)
      .def("get_height", &SapienRenderTexture::getHeight)
      .def_property_readonly("depth", &SapienRenderTexture::getDepth)
      .def("get_depth", &SapienRenderTexture::getDepth)
      .def_property_readonly("channels", &SapienRenderTexture::getChannels)
      .def("get_channels", &SapienRenderTexture::getChannels)
      .def_property_readonly("mipmap_levels", &SapienRenderTexture::getMipmapLevels)
      .def("get_mipmap_levels", &SapienRenderTexture::getMipmapLevels)
      .def_property_readonly("address_mode", &SapienRenderTexture::getAddressMode)
      .def("get_address_mode", &SapienRenderTexture::getAddressMode)
      .def_property_readonly("filter_mode", &SapienRenderTexture::getFilterMode)
      .def("get_filter_mode", &SapienRenderTexture::getFilterMode)
      .def_property_readonly("format", &SapienRenderTexture::getFormat)
      .def("get_format", &SapienRenderTexture::getFormat)
      .def_property_readonly("is_srgb", &SapienRenderTexture::getIsSrgb)
      .def("download", &downloadSapienTexture)
      .def("upload", &uploadSapienTexture, py::arg("data"))
      .def("__eq__", [](SapienRenderTexture const &self, SapienRenderTexture const &other) {
        return self.getTexture() == other.getTexture();
      });

  PyRenderTexture2D
      .def(py::init(&CreateSapienTexture2D), py::arg("array"), py::arg("format"),
           py::arg("mipmap_levels") = 1,
           py::arg("filter_mode") = SapienRenderTexture::FilterMode::eLINEAR,
           py::arg("address_mode") = SapienRenderTexture::AddressMode::eREPEAT,
           py::arg("srgb") = false)
      .def(py::init<std::string, uint32_t, SapienRenderTexture::FilterMode,
                    SapienRenderTexture::AddressMode, bool>(),
           py::arg("filename"), py::arg("mipmap_levels") = 1,
           py::arg("filter_mode") = SapienRenderTexture::FilterMode::eLINEAR,
           py::arg("address_mode") = SapienRenderTexture::AddressMode::eREPEAT,
           py::arg("srgb") = true,
           "Create texture from file. The srgb parameter only affects files in uint8 format; it "
           "should be true for color textures (diffuse, emission) and false for others (normal, "
           "roughness)")
      .def_property_readonly("width", &SapienRenderTexture2D::getWidth)
      .def("get_width", &SapienRenderTexture2D::getWidth)
      .def_property_readonly("height", &SapienRenderTexture2D::getHeight)
      .def("get_height", &SapienRenderTexture2D::getHeight)
      .def_property_readonly("channels", &SapienRenderTexture2D::getChannels)
      .def("get_channels", &SapienRenderTexture2D::getChannels)
      .def_property_readonly("mipmap_levels", &SapienRenderTexture2D::getMipmapLevels)
      .def("get_mipmap_levels", &SapienRenderTexture2D::getMipmapLevels)
      .def_property_readonly("is_srgb", &SapienRenderTexture2D::getIsSrgb)

      .def_property_readonly("address_mode", &SapienRenderTexture2D::getAddressMode)
      .def("get_address_mode", &SapienRenderTexture2D::getAddressMode)
      .def_property_readonly("filter_mode", &SapienRenderTexture2D::getFilterMode)
      .def("get_filter_mode", &SapienRenderTexture2D::getFilterMode)
      .def_property_readonly("filename", &SapienRenderTexture2D::getFilename)
      .def("get_filename", &SapienRenderTexture2D::getFilename)
      .def_property_readonly("format", &SapienRenderTexture2D::getFormat)
      .def("get_format", &SapienRenderTexture2D::getFormat)
      .def("download", &downloadSapienTexture2D)
      .def("upload", &uploadSapienTexture2D, py::arg("data"))
      .def("__eq__", [](SapienRenderTexture2D const &self, SapienRenderTexture2D const &other) {
        return self.getTexture() == other.getTexture();
      });

  PyRenderCubemap.def(py::init<std::string const &>(), py::arg("filename"))
      .def(py::init<std::string const &, std::string const &, std::string const &,
                    std::string const &, std::string const &, std::string const &>(),
           py::arg("px"), py::arg("nx"), py::arg("py"), py::arg("ny"), py::arg("pz"),
           py::arg("nz"))
      .def("export", &SapienRenderCubemap::exportKtx, py::arg("filename"))
      .def_property_readonly("_internal_cubemap", &SapienRenderCubemap::getCubemap);

  PyRenderMaterial
      .def(py::init<std::array<float, 4>, std::array<float, 4>, float, float, float, float,
                    float>(),
           py::arg("emission") = std::array<float, 4>{0.f, 0.f, 0.f, 0.f},
           py::arg("base_color") = std::array<float, 4>{1.f, 1.f, 1.f, 1.f},
           py::arg("specular_weight") = 1.f, py::arg("roughness") = 0.45f,
           py::arg("metallic") = 0.f, py::arg("transmission") = 0.f, py::arg("ior") = 1.5f)

      // property
      .def_property("base_color", &SapienRenderMaterial::getBaseColor,
                    &SapienRenderMaterial::setBaseColor,
                    "RGBA base colour; the alpha channel is the geometry coverage (cut-out), "
                    "not transparency.")
      .def("get_base_color", &SapienRenderMaterial::getBaseColor)
      .def("set_base_color", &SapienRenderMaterial::setBaseColor, py::arg("color"))
      .def_property("emission", &SapienRenderMaterial::getEmission,
                    &SapienRenderMaterial::setEmission,
                    "RGB emitted colour and, in alpha, the emission strength: "
                    "OpenPBR emission_luminance as a plain radiance multiplier.")
      .def("get_emission", &SapienRenderMaterial::getEmission)
      .def("set_emission", &SapienRenderMaterial::setEmission, py::arg("emission"))
      .def_property("base_weight", &SapienRenderMaterial::getBaseWeight,
                    &SapienRenderMaterial::setBaseWeight, "OpenPBR base_weight.")
      .def("get_base_weight", &SapienRenderMaterial::getBaseWeight)
      .def("set_base_weight", &SapienRenderMaterial::setBaseWeight, py::arg("weight"))
      .def_property("specular_weight", &SapienRenderMaterial::getSpecularWeight,
                    &SapienRenderMaterial::setSpecularWeight,
                    "OpenPBR specular_weight: scales the normal-incidence reflectance of `ior`. "
                    "A previous specular value s maps to specular_weight 2*s at ior 1.5 for "
                    "dielectrics; metals keep 1, since their reflectance is base_color scaled "
                    "by specular_weight (at most 1).")
      .def("get_specular_weight", &SapienRenderMaterial::getSpecularWeight)
      .def("set_specular_weight", &SapienRenderMaterial::setSpecularWeight, py::arg("weight"))
      .def_property("specular_color", &SapienRenderMaterial::getSpecularColor,
                    &SapienRenderMaterial::setSpecularColor,
                    "OpenPBR specular_color: RGB tint of the specular reflection.")
      .def("get_specular_color", &SapienRenderMaterial::getSpecularColor)
      .def("set_specular_color", &SapienRenderMaterial::setSpecularColor, py::arg("color"))
      .def_property("specular_roughness_anisotropy",
                    &SapienRenderMaterial::getSpecularAnisotropy,
                    &SapienRenderMaterial::setSpecularAnisotropy,
                    "OpenPBR specular_roughness_anisotropy.")
      .def("get_specular_roughness_anisotropy", &SapienRenderMaterial::getSpecularAnisotropy)
      .def("set_specular_roughness_anisotropy", &SapienRenderMaterial::setSpecularAnisotropy,
           py::arg("anisotropy"))
      .def_property("metallic", &SapienRenderMaterial::getMetallic,
                    &SapienRenderMaterial::setMetallic, "OpenPBR base_metalness.")
      .def("get_metallic", &SapienRenderMaterial::getMetallic)
      .def("set_metallic", &SapienRenderMaterial::setMetallic, py::arg("metallic"))
      .def_property("roughness", &SapienRenderMaterial::getRoughness,
                    &SapienRenderMaterial::setRoughness, "OpenPBR specular_roughness.")
      .def("get_roughness", &SapienRenderMaterial::getRoughness)
      .def("set_roughness", &SapienRenderMaterial::setRoughness, py::arg("roughness"))
      .def_property("transmission", &SapienRenderMaterial::getTransmission,
                    &SapienRenderMaterial::setTransmission, "OpenPBR transmission_weight.")
      .def("get_transmission", &SapienRenderMaterial::getTransmission)
      .def("set_transmission", &SapienRenderMaterial::setTransmission, py::arg("transmission"))
      .def_property("transmission_color", &SapienRenderMaterial::getTransmissionColor,
                    &SapienRenderMaterial::setTransmissionColor,
                    "OpenPBR transmission_color: RGB tint of light passing through.")
      .def("get_transmission_color", &SapienRenderMaterial::getTransmissionColor)
      .def("set_transmission_color", &SapienRenderMaterial::setTransmissionColor,
           py::arg("color"))
      .def_property("transmission_depth", &SapienRenderMaterial::getTransmissionDepth,
                    &SapienRenderMaterial::setTransmissionDepth,
                    "OpenPBR transmission_depth in scene units (metres): the distance over "
                    "which the transmitted colour reaches full saturation.")
      .def("get_transmission_depth", &SapienRenderMaterial::getTransmissionDepth)
      .def("set_transmission_depth", &SapienRenderMaterial::setTransmissionDepth,
           py::arg("depth"))
      .def_property("ior", &SapienRenderMaterial::getIOR, &SapienRenderMaterial::setIOR,
                    "OpenPBR specular_ior: index of refraction of the base dielectric.")
      .def("get_ior", &SapienRenderMaterial::getIOR)
      .def("set_ior", &SapienRenderMaterial::setIOR, py::arg("ior"))
      .def_property("coat_weight", &SapienRenderMaterial::getCoatWeight,
                    &SapienRenderMaterial::setCoatWeight, "OpenPBR coat_weight.")
      .def("get_coat_weight", &SapienRenderMaterial::getCoatWeight)
      .def("set_coat_weight", &SapienRenderMaterial::setCoatWeight, py::arg("weight"))
      .def_property("coat_color", &SapienRenderMaterial::getCoatColor,
                    &SapienRenderMaterial::setCoatColor,
                    "OpenPBR coat_color: RGB tint of the clear-coat layer.")
      .def("get_coat_color", &SapienRenderMaterial::getCoatColor)
      .def("set_coat_color", &SapienRenderMaterial::setCoatColor, py::arg("color"))
      .def_property("coat_roughness", &SapienRenderMaterial::getCoatRoughness,
                    &SapienRenderMaterial::setCoatRoughness, "OpenPBR coat_roughness.")
      .def("get_coat_roughness", &SapienRenderMaterial::getCoatRoughness)
      .def("set_coat_roughness", &SapienRenderMaterial::setCoatRoughness,
           py::arg("roughness"))
      .def_property("coat_ior", &SapienRenderMaterial::getCoatIor,
                    &SapienRenderMaterial::setCoatIor, "OpenPBR coat_ior.")
      .def("get_coat_ior", &SapienRenderMaterial::getCoatIor)
      .def("set_coat_ior", &SapienRenderMaterial::setCoatIor, py::arg("ior"))
      .def_property("fuzz_weight", &SapienRenderMaterial::getFuzzWeight,
                    &SapienRenderMaterial::setFuzzWeight, "OpenPBR fuzz_weight.")
      .def("get_fuzz_weight", &SapienRenderMaterial::getFuzzWeight)
      .def("set_fuzz_weight", &SapienRenderMaterial::setFuzzWeight, py::arg("weight"))
      .def_property("fuzz_color", &SapienRenderMaterial::getFuzzColor,
                    &SapienRenderMaterial::setFuzzColor,
                    "OpenPBR fuzz_color: RGB tint of the fuzz (sheen) layer.")
      .def("get_fuzz_color", &SapienRenderMaterial::getFuzzColor)
      .def("set_fuzz_color", &SapienRenderMaterial::setFuzzColor, py::arg("color"))
      .def_property("fuzz_roughness", &SapienRenderMaterial::getFuzzRoughness,
                    &SapienRenderMaterial::setFuzzRoughness, "OpenPBR fuzz_roughness.")
      .def("get_fuzz_roughness", &SapienRenderMaterial::getFuzzRoughness)
      .def("set_fuzz_roughness", &SapienRenderMaterial::setFuzzRoughness,
           py::arg("roughness"))
      .def_property("thin_walled", &SapienRenderMaterial::getThinWalled,
                    &SapienRenderMaterial::setThinWalled,
                    "OpenPBR geometry_thin_walled: a closed thin shell rather than a solid.")
      .def("get_thin_walled", &SapienRenderMaterial::getThinWalled)
      .def("set_thin_walled", &SapienRenderMaterial::setThinWalled, py::arg("thin_walled"))

      .def_property("emission_texture", &SapienRenderMaterial::getEmissionTexture,
                    &SapienRenderMaterial::setEmissionTexture)
      .def("get_emission_texture", &SapienRenderMaterial::getEmissionTexture)
      .def("set_emission_texture", &SapienRenderMaterial::setEmissionTexture, py::arg("texture"))

      .def_property("base_color_texture", &SapienRenderMaterial::getBaseColorTexture,
                    &SapienRenderMaterial::setBaseColorTexture)
      .def("get_base_color_texture", &SapienRenderMaterial::getBaseColorTexture)
      .def("set_base_color_texture", &SapienRenderMaterial::setBaseColorTexture,
           py::arg("texture"))

      .def_property("metallic_texture", &SapienRenderMaterial::getMetallicTexture,
                    &SapienRenderMaterial::setMetallicTexture)
      .def("get_metallic_texture", &SapienRenderMaterial::getMetallicTexture)
      .def("set_metallic_texture", &SapienRenderMaterial::setMetallicTexture, py::arg("texture"))
      .def_property("roughness_texture", &SapienRenderMaterial::getRoughnessTexture,
                    &SapienRenderMaterial::setRoughnessTexture)
      .def("get_roughness_texture", &SapienRenderMaterial::getRoughnessTexture)
      .def("set_roughness_texture", &SapienRenderMaterial::setRoughnessTexture, py::arg("texture"))
      .def_property("normal_texture", &SapienRenderMaterial::getNormalTexture,
                    &SapienRenderMaterial::setNormalTexture)
      .def("get_normal_texture", &SapienRenderMaterial::getNormalTexture)
      .def("set_normal_texture", &SapienRenderMaterial::setNormalTexture, py::arg("texture"))
      .def_property("transmission_texture", &SapienRenderMaterial::getTransmissionTexture,
                    &SapienRenderMaterial::setTransmissionTexture)
      .def("get_transmission_texture", &SapienRenderMaterial::getTransmissionTexture)
      .def("set_transmission_texture", &SapienRenderMaterial::setTransmissionTexture,
           py::arg("texture"))
      .def_property("occlusion_texture", &SapienRenderMaterial::getOcclusionTexture,
                    &SapienRenderMaterial::setOcclusionTexture)
      .def("get_occlusion_texture", &SapienRenderMaterial::getOcclusionTexture)
      .def("set_occlusion_texture", &SapienRenderMaterial::setOcclusionTexture,
           py::arg("texture"))
      .def_property("occlusion_strength", &SapienRenderMaterial::getOcclusionStrength,
                    &SapienRenderMaterial::setOcclusionStrength,
                    "How much the occlusion texture darkens ambient and image-based light: "
                    "occlusion = mix(1, texel, strength), glTF's occlusionTexture.strength.")
      .def("get_occlusion_strength", &SapienRenderMaterial::getOcclusionStrength)
      .def("set_occlusion_strength", &SapienRenderMaterial::setOcclusionStrength,
           py::arg("strength"))
      .def_property("alpha_mode", &SapienRenderMaterial::getAlphaMode,
                    &SapienRenderMaterial::setAlphaMode,
                    "glTF alphaMode of base_color.a and of the base colour texture's alpha: "
                    "\"blend\" (the default for a new material) keeps it as geometry coverage "
                    "(drawn per ray by the ray tracers; alpha-tested at 0.5 by rasterization's "
                    "opaque and shadow passes, blended by its transparent passes), \"opaque\" "
                    "ignores the alpha (including imported glTF OPAQUE materials), \"mask\" cuts "
                    "out below alpha_cutoff.")
      .def("get_alpha_mode", &SapienRenderMaterial::getAlphaMode)
      .def("set_alpha_mode", &SapienRenderMaterial::setAlphaMode, py::arg("mode"))
      .def_property("alpha_cutoff", &SapienRenderMaterial::getAlphaCutoff,
                    &SapienRenderMaterial::setAlphaCutoff,
                    "The alpha threshold of \"mask\" (glTF alphaCutoff, 0.5 by default).")
      .def("get_alpha_cutoff", &SapienRenderMaterial::getAlphaCutoff)
      .def("set_alpha_cutoff", &SapienRenderMaterial::setAlphaCutoff, py::arg("cutoff"))
      .def_property("two_sided", &SapienRenderMaterial::getTwoSided,
                    &SapienRenderMaterial::setTwoSided,
                    "Whether both faces of the mesh are visible (glTF doubleSided): the ray "
                    "tracers then show its back faces and let them cast shadows too.")
      .def("get_two_sided", &SapienRenderMaterial::getTwoSided)
      .def("set_two_sided", &SapienRenderMaterial::setTwoSided, py::arg("two_sided"))
      .def("__eq__", [](SapienRenderMaterial &self, SapienRenderMaterial &other) {
        return self.getMaterial() == other.getMaterial();
      });

  PyRenderShape.def_property("local_pose", &RenderShape::getLocalPose, &RenderShape::setLocalPose)
      .def("get_local_pose", &RenderShape::getLocalPose)
      .def("set_local_pose", &RenderShape::setLocalPose, py::arg("pose"))

      .def_property("front_face", &RenderShape::getFrontFace, &RenderShape::setFrontFace)
      .def("get_front_face", &RenderShape::getFrontFace)
      .def("set_front_face", &RenderShape::setFrontFace, py::arg("front_face"))

      .def_property_readonly("per_scene_id", &RenderShape::getRenderId)
      .def("get_per_scene_id", &RenderShape::getRenderId)
      .def_property("name", &RenderShape::getName, &RenderShape::setName)
      .def("get_name", &RenderShape::getName)
      .def("set_name", &RenderShape::setName, py::arg("name"))

      // TODO: set material
      .def_property_readonly("material", &RenderShape::getMaterial)
      .def("get_material", &RenderShape::getMaterial)

      .def("set_gpu_pose_batch_index", &RenderShape::setGpuBatchedPoseIndex, py::arg("index"))

      .def_property_readonly("parts", &RenderShape::getParts)
      .def("get_parts", &RenderShape::getParts)
      .def("clone", &RenderShape::clone);

  PyRenderShapePrimitive.def_property_readonly("vertices", &RenderShapePrimitive::getVertices)
      .def("get_vertices", &RenderShapePrimitive::getVertices)
      .def_property_readonly("triangles", &RenderShapePrimitive::getTriangles)
      .def("get_triangles", &RenderShapePrimitive::getTriangles)
      .def_property_readonly("vertex_normal", &RenderShapePrimitive::getNormal)
      .def("get_vertex_normal", &RenderShapePrimitive::getNormal)
      .def_property_readonly("vertex_uv", &RenderShapePrimitive::getUV)
      .def("get_vertex_uv", &RenderShapePrimitive::getUV);

  PyRenderShapePlane
      .def(py::init<Vec3, std::shared_ptr<SapienRenderMaterial>>(), py::arg("scale"),
           py::arg("material"))
      .def_property_readonly("scale", &RenderShapePlane::getScale)
      .def("get_scale", &RenderShapePlane::getScale);

  PyRenderShapeBox
      .def(py::init<Vec3, std::shared_ptr<SapienRenderMaterial>>(), py::arg("half_size"),
           py::arg("material"))
      .def_property_readonly("half_size", &RenderShapeBox::getHalfLengths)
      .def("get_half_size", &RenderShapeBox::getHalfLengths);

  PyRenderShapeSphere
      .def(py::init<float, std::shared_ptr<SapienRenderMaterial>>(), py::arg("radius"),
           py::arg("material"))
      .def_property_readonly("radius", &RenderShapeSphere::getRadius)
      .def("get_radius", &RenderShapeSphere::getRadius);

  PyRenderShapeCapsule
      .def(py::init<float, float, std::shared_ptr<SapienRenderMaterial>>(), py::arg("radius"),
           py::arg("half_length"), py::arg("material"))
      .def_property_readonly("half_length", &RenderShapeCapsule::getHalfLength)
      .def("get_half_length", &RenderShapeCapsule::getHalfLength)
      .def_property_readonly("radius", &RenderShapeCapsule::getRadius)
      .def("get_radius", &RenderShapeCapsule::getRadius);

  PyRenderShapeCylinder
      .def(py::init<float, float, std::shared_ptr<SapienRenderMaterial>>(), py::arg("radius"),
           py::arg("half_length"), py::arg("material"))
      .def_property_readonly("half_length", &RenderShapeCylinder::getHalfLength)
      .def("get_half_length", &RenderShapeCylinder::getHalfLength)
      .def_property_readonly("radius", &RenderShapeCylinder::getRadius)
      .def("get_radius", &RenderShapeCylinder::getRadius);

  PyRenderShapeTriangleMeshPart
      .def_property_readonly("vertices", &RenderShapeTriangleMeshPart::getVertices)
      .def("get_vertices", &RenderShapeTriangleMeshPart::getVertices)
      .def_property_readonly("triangles", &RenderShapeTriangleMeshPart::getTriangles)
      .def("get_triangles", &RenderShapeTriangleMeshPart::getTriangles)
      .def("get_cuda_vertices", &RenderShapeTriangleMeshPart::getVertexBufferCudaArray,
           py::arg("device") = nullptr)
      .def(
          "get_cuda_triangles",
          [](RenderShapeTriangleMeshPart const &part, std::shared_ptr<Device> device) {
            return part.getIndexBufferCudaArray(device);
          },
          py::arg("device") = nullptr)
      .def_property_readonly(
          "cuda_vertices",
          [](RenderShapeTriangleMeshPart const &part) { return part.getVertexBufferCudaArray(); })
      .def_property_readonly(
          "cuda_triangles",
          [](RenderShapeTriangleMeshPart const &part) { return part.getIndexBufferCudaArray(); })
      .def("get_vertex_normal", &RenderShapeTriangleMeshPart::getNormal)
      .def("set_vertex_normal", &RenderShapeTriangleMeshPart::setNormal, py::arg("normal"))
      .def("get_vertex_uv", &RenderShapeTriangleMeshPart::getUV)
      .def("set_vertex_uv", &RenderShapeTriangleMeshPart::setUV, py::arg("uv"))

      .def_property_readonly("material", &RenderShapeTriangleMeshPart::getMaterial)
      .def("get_material", &RenderShapeTriangleMeshPart::getMaterial)
      .def("__eq__", [](RenderShapeTriangleMeshPart &self, RenderShapeTriangleMeshPart &other) {
        return self.getShape() == other.getShape();
      });

  PyRenderShapeTriangleMesh
      .def(py::init<Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor> const &,
                    Eigen::Matrix<uint32_t, Eigen::Dynamic, 3, Eigen::RowMajor> const &,
                    Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor> const &,
                    Eigen::Matrix<float, Eigen::Dynamic, 2, Eigen::RowMajor> const &,
                    std::shared_ptr<SapienRenderMaterial>>(),
           py::arg("vertices"), py::arg("triangles"), py::arg("normals"), py::arg("uvs"),
           py::arg("material"))
      .def(py::init<std::string const &, Vec3, std::shared_ptr<SapienRenderMaterial>>(),
           py::arg("filename"), py::arg("scale") = Vec3(1.f), py::arg("material") = nullptr)
      .def_property_readonly("filename", &RenderShapeTriangleMesh::getFilename)
      .def("get_filename", &RenderShapeTriangleMesh::getFilename)

      .def_property("scale", &RenderShapeTriangleMesh::getScale,
                    &RenderShapeTriangleMesh::setScale)
      .def("get_scale", &RenderShapeTriangleMesh::getScale)
      .def("set_scale", &RenderShapeTriangleMesh::setScale, py::arg("scale"),
           "Note: this function only works when the shape is not added to scene");

  PyRenderBodyComponent.def(py::init<>())
      .def("attach", &SapienRenderBodyComponent::attachRenderShape, py::arg("shape"))
      .def_property_readonly("render_shapes", &SapienRenderBodyComponent::getRenderShapes)
      .def_property_readonly("_internal_node", &SapienRenderBodyComponent::internalGetNode)
      .def_property("visibility", &SapienRenderBodyComponent::getVisibility,
                    &SapienRenderBodyComponent::setVisibility)
      .def("set_property",
           py::overload_cast<const std::string &, Vec3 const &>(
               &SapienRenderBodyComponent::setProperty),
           py::arg("name"), py::arg("value"))
      .def("set_property",
           py::overload_cast<const std::string &, float>(&SapienRenderBodyComponent::setProperty),
           py::arg("name"), py::arg("value"))
      .def("set_property",
           py::overload_cast<const std::string &, int>(&SapienRenderBodyComponent::setProperty),
           py::arg("name"), py::arg("value"))
      .def("set_texture", &SapienRenderBodyComponent::setTexture, py::arg("name"),
           py::arg("texture"))
      .def("set_texture_array", &SapienRenderBodyComponent::setTextureArray, py::arg("name"),
           py::arg("textures"))

      .def_property("shading_mode", &SapienRenderBodyComponent::getShadingMode,
                    &SapienRenderBodyComponent::setShadingMode)
      .def_property("cast_shadow", &SapienRenderBodyComponent::getCastShadow,
                    &SapienRenderBodyComponent::setCastShadow)

      .def("compute_global_aabb_tight", &SapienRenderBodyComponent::computeGlobalAABBTight)
      .def("get_global_aabb_fast", &SapienRenderBodyComponent::getGlobalAABBFast)

      .def_property_readonly("is_render_id_disabled",
                             &SapienRenderBodyComponent::getRenderIdDisabled)
      .def("disable_render_id", &SapienRenderBodyComponent::disableRenderId)
      .def("enable_render_id", &SapienRenderBodyComponent::enableRenderId)
      .def("clone", &SapienRenderBodyComponent::clone);

  PyRenderPointCloudComponent.def(py::init<uint32_t>(), py::arg("capacity") = 0)
      .def("set_vertices", &PointCloudComponent::setVertices, py::arg("vertices"))
      .def("get_vertices", &PointCloudComponent::getVertices,
           "Get previously set vertices. This function does not reflect any changes directly made "
           "to the GPU.")
      .def("set_attribute", &PointCloudComponent::setAttribute, py::arg("name"),
           py::arg("attribute"))
      .def("get_cuda_vertices", &PointCloudComponent::getCudaArray)
      .def("get_cuda_aabb", &PointCloudComponent::getCudaAABBArray,
           "this function is a temporary hack to help update the AABBs used for ray tracing BLAS. "
           "returns None if ray tracing has not been initialized");

  PyRenderCameraComponent
      .def(py::init([](uint32_t width, uint32_t height, py::object const &renderConfig) {
             if (renderConfig.is_none()) {
               return std::make_shared<SapienRenderCameraComponent>(width, height, std::nullopt);
             }
             return std::make_shared<SapienRenderCameraComponent>(
                 width, height, renderConfig.cast<RenderConfig>());
           }),
           py::arg("width"), py::arg("height"), py::arg("render_config") = py::none(),
           R"doc(
Create a camera. `render_config` null copies the process-wide camera default at construction;
the camera keeps the config it copied.)doc")

      .def_property_readonly("render_config", &SapienRenderCameraComponent::getRenderConfig,
                             "Copy of the render config this camera copied at construction.")

      .def_property("local_pose", &SapienRenderCameraComponent::getLocalPose,
                    &SapienRenderCameraComponent::setLocalPose)
      .def("get_local_pose", &SapienRenderCameraComponent::getLocalPose)
      .def("set_local_pose", &SapienRenderCameraComponent::setLocalPose, py::arg("pose"))

      .def_property_readonly("global_pose", &SapienRenderCameraComponent::getGlobalPose)
      .def("get_global_pose", &SapienRenderCameraComponent::getGlobalPose)

      .def_property_readonly("width", &SapienRenderCameraComponent::getWidth)
      .def("get_width", &SapienRenderCameraComponent::getWidth)

      .def_property_readonly("height", &SapienRenderCameraComponent::getHeight)
      .def("get_height", &SapienRenderCameraComponent::getHeight)

      .def_property("near", &SapienRenderCameraComponent::getNear,
                    &SapienRenderCameraComponent::setNear)
      .def("get_near", &SapienRenderCameraComponent::getNear)
      .def("set_near", &SapienRenderCameraComponent::setNear, py::arg("near"))
      .def_property("far", &SapienRenderCameraComponent::getFar,
                    &SapienRenderCameraComponent::setFar)
      .def("get_far", &SapienRenderCameraComponent::getFar)
      .def("set_far", &SapienRenderCameraComponent::setFar, py::arg("far"))

      .def_property_readonly("fovx", &SapienRenderCameraComponent::getFovX)
      .def_property_readonly("fovy", &SapienRenderCameraComponent::getFovY)
      .def("set_fovx", &SapienRenderCameraComponent::setFovX, py::arg("fov"),
           py::arg("compute_y") = true)
      .def("set_fovy", &SapienRenderCameraComponent::setFovY, py::arg("fov"),
           py::arg("compute_x") = true)

      .def_property_readonly("fx", &SapienRenderCameraComponent::getFocalLengthX)
      .def_property_readonly("fy", &SapienRenderCameraComponent::getFocalLengthY)
      .def("set_focal_lengths", &SapienRenderCameraComponent::setFocalLengths, py::arg("fx"),
           py::arg("fy"))

      .def_property_readonly("cx", &SapienRenderCameraComponent::getPrincipalPointX)
      .def_property_readonly("cy", &SapienRenderCameraComponent::getPrincipalPointY)
      .def("set_principal_point", &SapienRenderCameraComponent::setPrincipalPoint, py::arg("cx"),
           py::arg("cy"))

      .def_property("skew", &SapienRenderCameraComponent::getSkew,
                    &SapienRenderCameraComponent::setSkew)
      .def("get_skew", &SapienRenderCameraComponent::getSkew)
      .def("set_skew", &SapienRenderCameraComponent::setSkew, py::arg("skew"))

      .def_property_readonly("mode", &SapienRenderCameraComponent::getMode)
      .def("get_mode", &SapienRenderCameraComponent::getMode)
      .def("set_perspective_parameters", &SapienRenderCameraComponent::setPerspectiveParameters,
           py::arg("near"), py::arg("far"), py::arg("fx"), py::arg("fy"), py::arg("cx"),
           py::arg("cy"), py::arg("skew"))

      .def("set_orthographic_parameters",
           py::overload_cast<float, float, float>(
               &SapienRenderCameraComponent::setOrthographicParameters),
           py::arg("near"), py::arg("far"), py::arg("top"))
      .def("set_orthographic_parameters",
           py::overload_cast<float, float, float, float, float, float>(
               &SapienRenderCameraComponent::setOrthographicParameters),
           py::arg("near"), py::arg("far"), py::arg("left"), py::arg("right"), py::arg("bottom"),
           py::arg("top"))
      .def_property_readonly("ortho_left", &SapienRenderCameraComponent::getOrthoLeft)
      .def_property_readonly("ortho_right", &SapienRenderCameraComponent::getOrthoRight)
      .def_property_readonly("ortho_bottom", &SapienRenderCameraComponent::getOrthoBottom)
      .def_property_readonly("ortho_top", &SapienRenderCameraComponent::getOrthoTop)

      .def("get_intrinsic_matrix", &SapienRenderCameraComponent::getIntrinsicMatrix,
           "Get 3x3 intrinsic camera matrix in OpenCV format.")
      .def("get_extrinsic_matrix", &SapienRenderCameraComponent::getExtrinsicMatrix,
           "Get 3x4 extrinsic camera matrix in OpenCV format.")
      .def("get_model_matrix", &SapienRenderCameraComponent::getModelMatrix,
           "Get model matrix (inverse of extrinsic matrix) used in rendering (Y up, Z back)")
      .def("get_projection_matrix", &SapienRenderCameraComponent::getProjectionMatrix,
           "Get projection matrix in used in rendering (right-handed NDC with [-1,1] XY and "
           "[0,1] "
           "Z)")

      .def(
          "set_property",
          [](SapienRenderCameraComponent &camera, std::string const &name,
             py::object const &value) {
            // bool is a separate Python type but travels as an int specialization constant
            camera.setParameter(name, packValueOf(name, value));
          },
          py::arg("name"), py::arg("value"),
          R"doc(Runtime per-camera override of one uniform parameter of this camera's pack.

A variant parameter raises (it selects shader source: set it on the RenderConfig before creating
the camera), as do an unknown name, a wrong type and an out-of-range value. All three are
checked against the pack's pack.json, before the renderer sees the value.)doc")
      .def("get_property", &SapienRenderCameraComponent::getProperty, py::arg("name"),
           R"doc(Runtime override of a property, else the config's effective value. A bool
parameter reads as 0 or 1.)doc")
      .def("set_texture", &SapienRenderCameraComponent::setTexture, py::arg("name"),
           py::arg("texture"))
      .def("set_texture_array", &SapienRenderCameraComponent::setTextureArray, py::arg("name"),
           py::arg("textures"))

      .def("take_picture", &SapienRenderCameraComponent::takePicture)
      .def("set_scenes", &SapienRenderCameraComponent::setScenes, py::arg("scenes"),
           "Select base render scenes for this camera. Shared scenes are included once and no "
           "render offsets are applied.")
      .def("get_picture_names", &SapienRenderCameraComponent::getImageNames)

      .def(
          "get_picture",
          [](SapienRenderCameraComponent &c, std::string const &name) {
            return CpuArrayHandle(c.getImage(name));
          },
          py::arg("name"))

      // .def("gpu_init", &SapienRenderCameraComponent::gpuInit,
      //      "Do rendering once to ensure all GPU resources for this camera is initialized")
      .def_property_readonly(
          "_cuda_buffer", &SapienRenderCameraComponent::getCudaBuffer,
          "Debug only. Get the CUDA buffer containing GPU data for this camera, including "
          "transformaion matrices, sizes, and user-defined shader fields.")
      .def("set_gpu_pose_batch_index", &SapienRenderCameraComponent::setGpuBatchedPoseIndex,
           py::arg("index"))
      .def_property_readonly("camera_state_version",
                             &SapienRenderCameraComponent::getCameraStateVersion,
                             R"doc(
Coarse dirty version of the CPU camera state (projection/intrinsics in every pose mode, plus
the pose in 'cpu' mode). RenderSystemGroup.update_render() re-uploads camera state only when
this version moved; an unchanged version means zero per-frame camera uploads.)doc")
      .def_property_readonly("pose_mode", &SapienRenderCameraComponent::getPoseMode,
                             R"doc(
Effective grouped pose source. Normally the mode configured through
RenderCameraGroup.set_pose_mode() ('static' by default), but a camera bound to a GPU pose row
(a PhysX-mounted camera auto-attached at gpu_init(), or an explicit set_gpu_pose_batch_index())
reports 'cuda' because its transform is driven by that row.)doc")

      .def(
          "get_picture_cuda",
          [](SapienRenderCameraComponent &c, std::string const &name) {
            return CudaArrayHandle(c.getImageCuda(name));
          },
          py::arg("name"),
          R"doc(
This function transfers the rendered image into a CUDA buffer.

Usage:

image = camera.get_picture_cuda("Color")
torch_tensor = torch.as_tensor(image, device="cuda")

Warning: The camera must not be destroyed when the GPU tensor is in use by the
consumer library. Make a copy if needed.
)doc")

      .def_property_readonly(
          "_internal_renderer",
          [](SapienRenderCameraComponent &cam) { return &cam.getInternalRenderer(); },
          py::return_value_policy::reference);

  PyRenderLightComponent
      .def_property("local_pose", &SapienRenderLightComponent::getLocalPose,
                    &SapienRenderLightComponent::setLocalPose)
      .def("get_local_pose", &SapienRenderLightComponent::getLocalPose)
      .def("set_local_pose", &SapienRenderLightComponent::setLocalPose, py::arg("pose"))

      .def_property_readonly("global_pose", &SapienRenderLightComponent::getGlobalPose)
      .def("get_global_pose", &SapienRenderLightComponent::getGlobalPose)

      .def_property("color", &SapienRenderLightComponent::getColor,
                    &SapienRenderLightComponent::setColor)
      .def("get_color", &SapienRenderLightComponent::getColor)
      .def("set_color", &SapienRenderLightComponent::setColor, py::arg("color"))

      .def_property("shadow", &SapienRenderLightComponent::getShadowEnabled,
                    &SapienRenderLightComponent::setShadowEnabled)
      .def("enable_shadow", &SapienRenderLightComponent::enableShadow)
      .def("disable_shadow", &SapienRenderLightComponent::disableShadow)

      .def_property("shadow_near", &SapienRenderLightComponent::getShadowNear,
                    &SapienRenderLightComponent::setShadowNear)
      .def("get_shadow_near", &SapienRenderLightComponent::getShadowNear)
      .def("set_shadow_near", &SapienRenderLightComponent::setShadowNear, py::arg("near"))

      .def_property("shadow_far", &SapienRenderLightComponent::getShadowFar,
                    &SapienRenderLightComponent::setShadowFar)
      .def("get_shadow_far", &SapienRenderLightComponent::getShadowFar)
      .def("set_shadow_far", &SapienRenderLightComponent::setShadowFar, py::arg("far"))

      .def_property("shadow_map_size", &SapienRenderLightComponent::getShadowMapSize,
                    &SapienRenderLightComponent::setShadowMapSize)
      .def("get_shadow_map_size", &SapienRenderLightComponent::getShadowMapSize)
      .def("set_shadow_map_size", &SapienRenderLightComponent::setShadowMapSize, py::arg("size"))

      .def_property("pose_mode", &SapienRenderLightComponent::getPoseMode,
                    &SapienRenderLightComponent::setPoseMode)
      .def("get_pose_mode", &SapienRenderLightComponent::getPoseMode)
      .def("set_pose_mode", &SapienRenderLightComponent::setPoseMode, py::arg("mode"),
           R"doc(
Configure the light's grouped pose source before RenderSystemGroup.gpu_init():
'static' (default): the pose is a one-time snapshot at gpu_init(); changing it raises.
'cpu': the CPU pose stays authoritative; entity/local pose changes upload at the next
update_render(). A cpu-mode light must not share its entity with a PhysX GPU body.
Color, FOV, shape, and shadow near/far/half-size stay CPU real-time in both modes.)doc");

  PyRenderPointLightComponent.def(py::init<>())
      .def_property("radius", &SapienRenderPointLightComponent::getRadius,
                    &SapienRenderPointLightComponent::setRadius)
      .def("get_radius", &SapienRenderPointLightComponent::getRadius)
      .def("set_radius", &SapienRenderPointLightComponent::setRadius, py::arg("radius"));
  PyRenderDirectionalLightComponent.def(py::init<>())
      .def_property("shadow_half_size", &SapienRenderDirectionalLightComponent::getShadowHalfSize,
                    &SapienRenderDirectionalLightComponent::setShadowHalfSize)
      .def("get_shadow_half_size", &SapienRenderDirectionalLightComponent::getShadowHalfSize)
      .def("set_shadow_half_size", &SapienRenderDirectionalLightComponent::setShadowHalfSize,
           py::arg("size"))
      .def_property("shadow_cascades", &SapienRenderDirectionalLightComponent::getShadowCascades,
                    &SapienRenderDirectionalLightComponent::setShadowCascades)
      .def("get_shadow_cascades", &SapienRenderDirectionalLightComponent::getShadowCascades)
      .def("set_shadow_cascades", &SapienRenderDirectionalLightComponent::setShadowCascades,
           py::arg("count"), R"doc(
Number of rasterization shadow map cascades, 1 to 3 (default 3). Cascade extents are 0.15,
0.40 and 1.0 times shadow_half_size; fewer cascades keep the outermost ones, so the light
renders fewer shadow passes into less GPU memory at coarser detail near its origin. Setup-only
for render system groups; ray-tracing packs ignore it.)doc")
      .def_property("softness", &SapienRenderDirectionalLightComponent::getSoftness,
                    &SapienRenderDirectionalLightComponent::setSoftness)
      .def("get_softness", &SapienRenderDirectionalLightComponent::getSoftness)
      .def("set_softness", &SapienRenderDirectionalLightComponent::setSoftness,
           py::arg("softness"));

  PyRenderSpotLightComponent.def(py::init<>())
      .def_property("inner_fov", &SapienRenderSpotLightComponent::getFovInner,
                    &SapienRenderSpotLightComponent::setFovInner)
      .def("get_inner_fov", &SapienRenderSpotLightComponent::getFovInner)
      .def("set_inner_fov", &SapienRenderSpotLightComponent::setFovInner, py::arg("fov"))

      .def_property("outer_fov", &SapienRenderSpotLightComponent::getFovOuter,
                    &SapienRenderSpotLightComponent::setFovOuter)
      .def("get_outer_fov", &SapienRenderSpotLightComponent::getFovOuter)
      .def("set_outer_fov", &SapienRenderSpotLightComponent::setFovOuter, py::arg("fov"))

      .def_property("radius", &SapienRenderSpotLightComponent::getRadius,
                    &SapienRenderSpotLightComponent::setRadius)
      .def("get_radius", &SapienRenderSpotLightComponent::getRadius)
      .def("set_radius", &SapienRenderSpotLightComponent::setRadius, py::arg("radius"));

  PyRenderTexturedLightComponent.def(py::init<>())
      .def_property("texture", &SapienRenderTexturedLightComponent::getTexture,
                    &SapienRenderTexturedLightComponent::setTexture)
      .def("get_texture", &SapienRenderTexturedLightComponent::getTexture)
      .def("set_texture", &SapienRenderTexturedLightComponent::setTexture, py::arg("texture"));

  PyRenderParallelogramLightComponent.def(py::init<>())
      .def("set_shape", &SapienRenderParallelogramLightComponent::setShape, py::arg("half_width"),
           py::arg("half_height"), py::arg("angle") = std::numbers::pi_v<float> / 2.f)

      .def_property_readonly("half_width", &SapienRenderParallelogramLightComponent::getHalfWidth)
      .def("get_half_width", &SapienRenderParallelogramLightComponent::getHalfWidth)
      .def_property_readonly("half_height",
                             &SapienRenderParallelogramLightComponent::getHalfHeight)
      .def("get_half_height", &SapienRenderParallelogramLightComponent::getHalfHeight)
      .def_property_readonly("angle", &SapienRenderParallelogramLightComponent::getAngle)
      .def("get_angle", &SapienRenderParallelogramLightComponent::getAngle);

  PyRenderCudaMeshComponent
      .def(py::init<uint32_t, uint32_t, std::shared_ptr<Device>>(), py::arg("max_vertex_count"),
           py::arg("max_triangle_count"), py::arg("device") = nullptr)
      .def_property("vertex_count", &CudaDeformableMeshComponent::getVertexCount,
                    &CudaDeformableMeshComponent::setVertexCount)
      .def("get_vertex_count", &CudaDeformableMeshComponent::getVertexCount)
      .def("set_vertex_count", &CudaDeformableMeshComponent::setVertexCount, py::arg("count"))
      .def("set_triangles", &CudaDeformableMeshComponent::setTriangles, py::arg("triangles"))

      .def_property("triangle_count", &CudaDeformableMeshComponent::getTriangleCount,
                    &CudaDeformableMeshComponent::setTriangleCount)
      .def("get_triangle_count", &CudaDeformableMeshComponent::getTriangleCount)
      .def("set_triangle_count", &CudaDeformableMeshComponent::setTriangleCount, py::arg("count"))

      .def_property_readonly("cuda_vertices",
                             &CudaDeformableMeshComponent::getVertexBufferCudaArray)
      .def("get_cuda_vertices", &CudaDeformableMeshComponent::getVertexBufferCudaArray)

      .def_property_readonly("cuda_triangles",
                             &CudaDeformableMeshComponent::getIndexBufferCudaArray)
      .def("get_cuda_triangles", &CudaDeformableMeshComponent::getIndexBufferCudaArray)

      .def_property("material", &CudaDeformableMeshComponent::getMaterial,
                    &CudaDeformableMeshComponent::setMaterial)
      .def("get_material", &CudaDeformableMeshComponent::getMaterial)
      .def("set_material", &CudaDeformableMeshComponent::setMaterial, py::arg("material"))
      .def("notify_vertex_updated", &CudaDeformableMeshComponent::notifyVertexUpdated,
           py::arg("cuda_stream") = 0);

  PyRenderWindow
      .def(py::init([](int width, int height, py::object const &renderConfig) {
             if (renderConfig.is_none()) {
               return std::make_unique<SapienRendererWindow>(width, height, std::nullopt);
             }
             return std::make_unique<SapienRendererWindow>(width, height,
                                                           renderConfig.cast<RenderConfig>());
           }),
           py::arg("width"), py::arg("height"), py::arg("render_config") = py::none(),
           R"doc(
Create an onscreen render window. `render_config` null copies the process-wide viewer default
at construction.)doc")
      .def("show", &SapienRendererWindow::show)
      .def("hide", &SapienRendererWindow::hide)
      .def_property_readonly("should_close", &SapienRendererWindow::windowCloseRequested)
      .def("set_camera_parameters", &SapienRendererWindow::setCameraParameters, py::arg("near"),
           py::arg("far"), py::arg("fovy"))
      .def("set_intrinsic_parameters", &SapienRendererWindow::setCameraIntrinsicParameters,
           py::arg("near"), py::arg("far"), py::arg("fx"), py::arg("fy"), py::arg("cx"),
           py::arg("cy"), py::arg("skew"))

      .def("set_camera_orthographic_parameters", &SapienRendererWindow::setCameraOrthoParameters,
           py::arg("near"), py::arg("far"), py::arg("top"))
      .def_property_readonly("camera_mode", &SapienRendererWindow::getCameraMode)
      .def_property_readonly("ortho_top", &SapienRendererWindow::getCameraOrthoTop)

      .def("set_camera_pose", &SapienRendererWindow::setCameraPose, py::arg("pose"))
      .def("set_camera_position", &SapienRendererWindow::setCameraPosition, py::arg("position"))
      .def("set_camera_rotation", &SapienRendererWindow::setCameraRotation, py::arg("quat"))

      .def("get_camera_property_int", &SapienRendererWindow::getCameraPropertyInt, py::arg("key"))
      .def("get_camera_property_float", &SapienRendererWindow::getCameraPropertyFloat,
           py::arg("key"))
      .def("set_camera_property",
           py::overload_cast<const std::string &, float>(&SapienRendererWindow::setCameraProperty),
           py::arg("key"), py::arg("value"))
      .def("set_camera_property",
           py::overload_cast<const std::string &, int>(&SapienRendererWindow::setCameraProperty),
           py::arg("key"), py::arg("value"))

      .def("set_camera_texture", &SapienRendererWindow::setCameraTexture, py::arg("name"),
           py::arg("texture"))
      .def("set_camera_texture_array", &SapienRendererWindow::setCameraTextureArray,
           py::arg("name"), py::arg("textures"))

      .def("set_render_config", &SapienRendererWindow::setRenderConfig, py::arg("render_config"),
           R"doc(
Replace the renderer with one built from `render_config`. Explicit parameter assignments the
new pack also declares with a compatible type carry over (an int for a float parameter
included); everything else takes the new pack's pack.json defaults, so the viewer's pack
switcher keeps its spp, depth and exposure.)doc")
      .def_property_readonly("render_config", &SapienRendererWindow::getRenderConfig,
                             "Render config of the current renderer.")
      .def("get_content_scale", &SapienRendererWindow::getContentScale)
      .def("set_content_scale", &SapienRendererWindow::setContentScale, py::arg("scale"))
      .def("get_camera_position", &SapienRendererWindow::getCameraPosition)
      .def("get_camera_rotation", &SapienRendererWindow::getCameraRotation)
      .def("get_camera_pose", &SapienRendererWindow::getCameraPose)
      .def("get_camera_projection_matrix",
           [](SapienRendererWindow &window) {
             glm::mat4 proj = glm::transpose(window.getCameraProjectionMatrix());
             return py::array_t<float>({4, 4}, &proj[0][0]);
           })
      .def("get_camera_model_matrix", &SapienRendererWindow::getCameraModelMatrix)

      .def("update_render", &SapienRendererWindow::updateRender,
           "Equivalent to calling the update_render function for all added scene")
      .def_property_readonly(
          "_internal_renderer",
          [](SapienRendererWindow &window) { return window.getInternalRenderer(); },
          py::return_value_policy::reference)
      .def_property_readonly("_internal_scene", &SapienRendererWindow::getInternalScene,
                             py::return_value_policy::reference)

      .def("set_scene", &SapienRendererWindow::setScene, py::arg("scene"))
      .def("set_scenes", &SapienRendererWindow::setScenes, py::arg("scenes"))
      .def("configure_physx_gpu_rendering", &SapienRendererWindow::configurePhysxGpuRendering,
           py::arg("physx_system"), py::arg("transport") = "auto")
      .def_property_readonly("pose_transport", &SapienRendererWindow::getPoseTransport)
      .def_property_readonly("physx_gpu_system", &SapienRendererWindow::getPhysxGpuSystem)
      .def_property_readonly("pose_transfer_bytes",
                             &SapienRendererWindow::getPoseTransferBytes)
      .def("get_physx_gpu_pose", &SapienRendererWindow::getPhysxGpuPose,
           py::arg("pose_index"))
      .def_property_readonly("display_picture_names", &SapienRendererWindow::getDisplayTargetNames,
                             "Names for available display targets that can be displayed "
                             "in the render function")
      .def("get_picture_size", &SapienRendererWindow::getRenderTargetSize, py::arg("name"))
      .def("render", &SapienRendererWindow::render, py::arg("target_name"),
           py::arg("ui_windows") = std::vector<std::shared_ptr<svulkan2::ui::Widget>>())
      .def("resize", &SapienRendererWindow::resize, py::arg("width"), py::arg("height"))
      .def_property_readonly("fps", &SapienRendererWindow::getFPS)
      .def_property_readonly("size", &SapienRendererWindow::getWindowSize)
      .def_property_readonly("fovy", &SapienRendererWindow::getCameraFovy)
      .def_property_readonly("near", &SapienRendererWindow::getCameraNear)
      .def_property_readonly("far", &SapienRendererWindow::getCameraFar)
      .def_property("cursor", &SapienRendererWindow::getCursorEnabled,
                    &SapienRendererWindow::setCursorEnabled)

      .def_property("denoiser", &SapienRendererWindow::getDenoiserType,
                    &SapienRendererWindow::setDenoiserType)

      .def(
          "get_picture",
          [](SapienRendererWindow &w, std::string const &name) {
            return CpuArrayHandle(w.getImage(name));
          },
          py::arg("name"))
      .def("get_picture_pixel", &SapienRendererWindow::getImagePixel, py::arg("name"),
           py::arg("x"), py::arg("y"))

      .def_property_readonly("shift", &SapienRendererWindow::isShiftDown)
      .def_property_readonly("alt", &SapienRendererWindow::isAltDown)
      .def_property_readonly("ctrl", &SapienRendererWindow::isCtrlDown)
      .def_property_readonly("super", &SapienRendererWindow::isSuperDown)

      .def("key_down", &SapienRendererWindow::isKeyDown, py::arg("key"))
      .def("key_press", &SapienRendererWindow::isKeyPressed, py::arg("key"))
      .def("mouse_down", &SapienRendererWindow::isMouseKeyDown, py::arg("key"))
      .def("mouse_click", &SapienRendererWindow::isMouseKeyClicked, py::arg("key"))
      .def_property_readonly("mouse_position", &SapienRendererWindow::getMousePosition)
      .def_property_readonly("mouse_delta", &SapienRendererWindow::getMouseDelta)
      .def_property_readonly("mouse_wheel_delta", &SapienRendererWindow::getMouseWheelDelta)
      .def("set_drop_callback", &SapienRendererWindow::setDropCallback, py::arg("callback"))
      .def("unset_drop_callback", &SapienRendererWindow::unsetDropCallback)
      .def("set_focus_callback", &SapienRendererWindow::setFocusCallback, py::arg("callback"))
      .def("unset_focus_callback", &SapienRendererWindow::unsetFocusCallback);

  PyRenderVRDisplay.def(py::init<>())
      .def("set_scene", &SapienVRDisplay::setScene, py::arg("scene"))
      .def("set_camera_parameters", &SapienVRDisplay::setCameraParameters, py::arg("near"),
           py::arg("far"))

      .def_property("root_pose", &SapienVRDisplay::getRootPose, &SapienVRDisplay::setRootPose)
      .def("get_root_pose", &SapienVRDisplay::getRootPose)
      .def("set_root_pose", &SapienVRDisplay::setRootPose, py::arg("pose"))

      .def("get_controller_ids", &SapienVRDisplay::getControllerIds)
      .def("fetch_poses", &SapienVRDisplay::fetchPoses, "fetches poses of HMD and controllers")
      .def(
          "get_hmd_pose", &SapienVRDisplay::getHMDPose,
          "Gets the local pose of the head set. It should be called immediately after fetch_poses")
      .def(
          "get_controller_pose", &SapienVRDisplay::getControllerPose, py::arg("id"),
          "Gets the local pose of a controller. It should be called immediately after fetch_poses")
      .def("get_left_hand_root_pose", &SapienVRDisplay::getLeftHandRootPose)
      .def("get_right_hand_root_pose", &SapienVRDisplay::getRightHandRootPose)
      .def("get_left_hand_skeletal_poses", &SapienVRDisplay::getLeftHandSkeletalPoses)
      .def("get_right_hand_skeletal_poses", &SapienVRDisplay::getRightHandSkeletalPoses)

      .def("update_render", &SapienVRDisplay::updateRender,
           "update_render implicitly calls fetch_poses to make sure the HMD pose is up-to-date")
      .def("render", &SapienVRDisplay::render)
      .def_property_readonly("_internal_scene", &SapienVRDisplay::getInternalScene,
                             py::return_value_policy::reference)

      .def("get_controller_button_pressed", &SapienVRDisplay::getControllerButtonPressed,
           py::arg("id"))
      .def("get_controller_button_touched", &SapienVRDisplay::getControllerButtonTouched,
           py::arg("id"))
      .def("get_controller_axis_state", &SapienVRDisplay::getControllerAxisState, py::arg("id"),
           py::arg("axis"));

  PyRenderSceneLoaderNode.def_readonly("name", &RenderSceneLoaderNode::name)
      .def_readonly("pose", &RenderSceneLoaderNode::pose)
      .def_readonly("mesh", &RenderSceneLoaderNode::mesh)
      .def_readonly("light", &RenderSceneLoaderNode::light)
      .def_readonly("scale", &RenderSceneLoaderNode::scale)
      .def_readonly("children", &RenderSceneLoaderNode::children)
      .def("flatten", &RenderSceneLoaderNode::flatten);
}
