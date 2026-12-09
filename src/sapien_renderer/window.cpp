#include "sapien/sapien_renderer/window.h"
#include "render_scene_resolver.h"
#include "staged_render_system.h"
#include "sapien/entity.h"
#include "sapien/math/conversion.h"
#include "sapien/physx/articulation_link_component.h"
#include "sapien/physx/rigid_component.h"
#include "sapien/profiler.h"
#include "sapien/sapien_renderer/batched_render_system.h"
#include "sapien/sapien_renderer/render_body_component.h"
#include "sapien/sapien_renderer/sapien_renderer_default.h"
#include "sapien/sapien_renderer/sapien_renderer_system.h"
#include <algorithm>
#include <svulkan2/renderer/rt_renderer.h>
#include <svulkan2/scene/scene_group.h>

#ifdef SAPIEN_CUDA
#include "sapien/utils/cuda.h"
#include <cuda_runtime.h>
#endif

namespace sapien {
namespace sapien_renderer {

class ViewerPoseTransport {
public:
  virtual ~ViewerPoseTransport() = default;
  virtual void prepare() {}
  virtual void submit() {}
  virtual bool ownsGpuTransforms() const { return false; }
  virtual std::optional<Pose> getPose(int poseIndex) { return std::nullopt; }
  virtual std::string getName() const = 0;
  virtual uint64_t getTransferredBytes() const { return 0; }
};

#ifdef SAPIEN_CUDA
class CpuDebugViewerPoseTransport final : public ViewerPoseTransport {
public:
  explicit CpuDebugViewerPoseTransport(std::shared_ptr<physx::PhysxSystemGpu> system)
      : mSystem(std::move(system)) {}

  void prepare() override {
    mSystem->syncPosesGpuToCpu();
    mTransferredBytes += mSystem->gpuGetRigidBodyCudaHandle().bytes();
  }
  std::string getName() const override { return "cpu-debug"; }
  uint64_t getTransferredBytes() const override { return mTransferredBytes; }

private:
  std::shared_ptr<physx::PhysxSystemGpu> mSystem;
  uint64_t mTransferredBytes{};
};

class DirectViewerPoseTransport final : public ViewerPoseTransport {
public:
  DirectViewerPoseTransport(std::shared_ptr<physx::PhysxSystemGpu> system,
                            std::unique_ptr<BatchedRenderSystem> renderSystem)
      : mSystem(std::move(system)), mRenderSystem(std::move(renderSystem)),
        mSelectedPose({7}, "f4") {}

  void submit() override {
    mSystem->gpuFetchRigidDynamicDataIfNeeded();
    mSystem->gpuFetchArticulationLinkPoseIfNeeded();
    mRenderSystem->update();
  }
  bool ownsGpuTransforms() const override { return true; }
  std::optional<Pose> getPose(int poseIndex) override {
    auto poses = mSystem->gpuGetRigidBodyCudaHandle();
    if (poseIndex < 0 || poseIndex >= poses.shape[0]) {
      return std::nullopt;
    }
    CudaDeviceScope deviceScope(poses.cudaId);
    auto stream = reinterpret_cast<cudaStream_t>(mSystem->gpuGetCudaStream());
    auto const *source = static_cast<char const *>(poses.ptr) + poseIndex * poses.strides[0];
    checkCudaErrors(cudaMemcpyAsync(mSelectedPose.ptr, source, 7 * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
    mSelectedPoseReady.record(stream);
    mSelectedPoseReady.synchronize();
    mTransferredBytes += 7 * sizeof(float);
    auto const *pose = static_cast<float const *>(mSelectedPose.ptr);
    return Pose({pose[0], pose[1], pose[2]}, {pose[3], pose[4], pose[5], pose[6]});
  }
  std::string getName() const override { return "direct"; }
  uint64_t getTransferredBytes() const override { return mTransferredBytes; }

private:
  std::shared_ptr<physx::PhysxSystemGpu> mSystem;
  std::unique_ptr<BatchedRenderSystem> mRenderSystem;
  CudaHostArray mSelectedPose;
  CudaEvent mSelectedPoseReady;
  uint64_t mTransferredBytes{};
};

class StagedViewerPoseTransport final : public ViewerPoseTransport {
public:
  StagedViewerPoseTransport(std::shared_ptr<physx::PhysxSystemGpu> system,
                            std::unique_ptr<StagedRenderSystem> renderSystem)
      : mSystem(std::move(system)), mRenderSystem(std::move(renderSystem)) {}

  void submit() override {
    mSystem->gpuFetchRigidDynamicDataIfNeeded();
    mSystem->gpuFetchArticulationLinkPoseIfNeeded();
    mRenderSystem->update();
  }
  bool ownsGpuTransforms() const override { return true; }
  std::optional<Pose> getPose(int poseIndex) override {
    return mRenderSystem->getPose(poseIndex);
  }
  std::string getName() const override { return "staged"; }
  uint64_t getTransferredBytes() const override {
    return mRenderSystem->getTransferredBytes();
  }

private:
  std::shared_ptr<physx::PhysxSystemGpu> mSystem;
  std::unique_ptr<StagedRenderSystem> mRenderSystem;
};
#endif

#ifdef _DEBUG_VIEWER
FPSCameraControllerDebug::FPSCameraControllerDebug(svulkan2::scene::Node &node,
                                                   glm::vec3 const &forward, glm::vec3 const &up)
    : pCamera(&node), mForward(glm::normalize(forward)), mUp(glm::normalize(up)),
      mLeft(glm::cross(mUp, mForward)) {
  mInitialRotation = glm::mat3(-mLeft, mUp, -mForward);
}

void FPSCameraControllerDebug::setRPY(float roll, float pitch, float yaw) {
  mRPY = {roll, pitch, yaw};
  update();
}

void FPSCameraControllerDebug::setXYZ(float x, float y, float z) {
  mXYZ = {x, y, z};
  update();
}

void FPSCameraControllerDebug::move(float forward, float left, float up) {
  auto pose = glm::angleAxis(mRPY.z, mUp) * glm::angleAxis(-mRPY.y, mLeft) *
              glm::angleAxis(mRPY.x, mForward);
  mXYZ += pose * mForward * forward + pose * mLeft * left + pose * mUp * up;
  update();
}

void FPSCameraControllerDebug::rotate(float roll, float pitch, float yaw) {
  mRPY += glm::vec3{roll, pitch, yaw};
  update();
}

void FPSCameraControllerDebug::update() {
  mRPY.y = std::clamp(mRPY.y, -1.57f, 1.57f);
  if (mRPY.z >= 3.15) {
    mRPY.z -= 2 * glm::pi<float>();
  } else if (mRPY.z <= -3.15) {
    mRPY.z += 2 * glm::pi<float>();
  }

  auto rotation = glm::angleAxis(mRPY.z, mUp) * glm::angleAxis(-mRPY.y, mLeft) *
                  glm::angleAxis(mRPY.x, mForward) * mInitialRotation;
  pCamera->setTransform({.position = mXYZ, .rotation = rotation});
}
#endif

SapienRendererWindow::SapienRendererWindow(int width, int height,
                                           std::optional<RenderConfig> const &renderConfig)
    : mRenderConfig(renderConfig ? *renderConfig
                                : SapienRendererDefault::getDefaultRenderConfig("viewer")) {
  mEngine = SapienRenderEngine::Get();
  mDevice = mEngine->getDefaultDevice();
  mContext = mEngine->getContext(mDevice);

  mSVulkanRenderer = createRenderer(mContext, mRenderConfig);

  mWindow = mContext->createWindow(width, height);
  mWindow->initImgui();
  mContext->waitIdle();

  mViewportWidth = width;
  mViewportHeight = height;
}

void SapienRendererWindow::setRenderConfig(RenderConfig const &renderConfig) {
  mRequiresRebuild = true;
  mContext->waitIdle();

  // The Viewer's render panel switches packs at runtime: keep the explicit values of the
  // parameters the new pack also declares with a compatible type, unless the new config assigns
  // them itself. Every other parameter takes the new pack.json's default.
  RenderConfig config = renderConfig;
  for (auto const &[name, value] : mRenderConfig.getProperties()) {
    if (config.hasParameter(name) || !config.declaresParameter(name)) {
      continue;
    }
    try {
      config.setParameter(name, value);
    } catch (std::runtime_error const &) {
      // the new pack declares the same name with another type or range: keep its default
    }
  }
  auto renderer = createRenderer(mContext, config);

  mSVulkanRenderer = std::move(renderer);
  mRenderConfig = config;
  if (mRenderScene) {
    mSVulkanRenderer->setScene(mRenderScene);
    getCamera();
  }
  mSVulkanRenderer->resize(mViewportWidth, mViewportHeight);
  rebuildPoseTransport();
}

RenderConfig SapienRendererWindow::getRenderConfig() const {
  RenderConfig config = mRenderConfig;
  auto const parameters = config.describeParameters();
  for (auto const &[name, value] : mRenderConfig.getProperties()) {
    auto const it = std::find_if(parameters.begin(), parameters.end(),
                                 [&](RenderConfigParameter const &p) { return p.name == name; });
    if (it == parameters.end() || it->kind != "uniform") {
      continue;
    }
    if (it->type == "float") {
      config.setParameter(name, mSVulkanRenderer->getCustomPropertyFloat(name));
    } else {
      int const integer = mSVulkanRenderer->getCustomPropertyInt(name);
      if (it->type == "bool") {
        config.setParameter(name, integer != 0);
      } else {
        config.setParameter(name, integer);
      }
    }
  }
  return config;
}

void SapienRendererWindow::setDropCallback(
    std::function<void(std::vector<std::string>)> callback) {
  mWindow->setDropCallback(callback);
}

void SapienRendererWindow::unsetDropCallback() { mWindow->unsetDropCallback(); }

void SapienRendererWindow::setFocusCallback(std::function<void(int)> callback) {
  mWindow->setFocusCallback(callback);
}

void SapienRendererWindow::unsetFocusCallback() { mWindow->unsetFocusCallback(); }

SapienRendererWindow::~SapienRendererWindow() {
  if (!mClosed) {
    close();
  }
}

void SapienRendererWindow::close() {
  mClosed = true;
  mContext->waitIdle();
  mWindow->close();
  mContext->waitIdle();
}

void SapienRendererWindow::hide() { mWindow->hide(); }

void SapienRendererWindow::show() { mWindow->show(); }

void SapienRendererWindow::setScene(std::shared_ptr<Scene> scene) {
  setScenes(scene ? std::vector<std::shared_ptr<Scene>>{scene}
                  : std::vector<std::shared_ptr<Scene>>{});
}

void SapienRendererWindow::setScenes(std::vector<std::shared_ptr<Scene>> const &scenes) {
  // validate every scene before replacing the current ones
  std::vector<std::shared_ptr<SapienRendererSystem>> systems;
  for (auto const &scene : scenes) {
    if (!scene) {
      throw std::runtime_error("failed to set scenes: a scene is null");
    }
    auto system = scene->getSapienRendererSystem();
    if (system->getContext() != mContext) {
      throw std::runtime_error("failed to set window scenes: the scene renders on device \"" +
                               system->getDevice()->getAlias() +
                               "\" but the window renders on device \"" + mDevice->getAlias() +
                               "\"");
    }
    systems.push_back(system);
  }
  mBaseRenderSystems = std::move(systems);
  rebuildRenderScene();
}

uint64_t SapienRendererWindow::getPoseTransferBytes() const {
  return mPoseTransportImpl ? mPoseTransportImpl->getTransferredBytes() : 0;
}

std::optional<Pose> SapienRendererWindow::getPhysxGpuPose(int poseIndex) {
  return mPoseTransportImpl ? mPoseTransportImpl->getPose(poseIndex) : std::nullopt;
}

void SapienRendererWindow::configurePhysxGpuRendering(
    std::shared_ptr<physx::PhysxSystemGpu> system, std::string const &transport) {
  if (transport != "auto" && transport != "direct" && transport != "staged" &&
      transport != "cpu-debug") {
    throw std::runtime_error("pose transport must be one of: auto, direct, staged, cpu-debug");
  }
  mPhysxGpuSystem = system;
  mAutoDetectedPhysxGpuSystem = false;
  mRequestedPoseTransport = transport;
  rebuildPoseTransport();
}

void SapienRendererWindow::setRendererExternalTransformUpdates(bool enable, bool cudaInterop) {
  if (auto renderer = dynamic_cast<svulkan2::renderer::Renderer *>(mSVulkanRenderer.get())) {
    renderer->setExternalTransformUpdatesEnabled(enable);
  } else if (auto renderer =
                 dynamic_cast<svulkan2::renderer::RTRenderer *>(mSVulkanRenderer.get())) {
    renderer->setExternalTransformUpdatesEnabled(enable, cudaInterop);
    mExternalTransformResourcesDirty = true;
  }
}

void SapienRendererWindow::rebuildRenderScene() {
  mPoseTransportImpl.reset();
  if (mAutoDetectedPhysxGpuSystem) {
    mPhysxGpuSystem.reset();
    mAutoDetectedPhysxGpuSystem = false;
  }
  mRenderSystems = RenderSceneResolver::resolve(mContext, mBaseRenderSystems,
                                                mEngine->getRenderSystems(mContext));
  mRenderScene = RenderSceneResolver::build(mRenderSystems);
  mRenderSceneVersions.clear();
  mDrawnRenderVersions.clear();
  for (auto const &system : mRenderSystems) {
    mRenderSceneVersions.push_back(system->getScene()->getVersion());
  }
  if (mRenderScene) {
    mSVulkanRenderer->setScene(mRenderScene);
    // The controller camera is part of the aggregate scene topology. Create it before recording
    // transform indices so the first submission does not immediately invalidate its transport.
    getCamera();
  }
  rebuildPoseTransport();
}

void SapienRendererWindow::rebuildPoseTransport() {
  mPoseTransportImpl.reset();
  setRendererExternalTransformUpdates(false);
  mPoseTransport = "cpu";
  if (!mRenderScene || mRenderSystems.empty()) {
    return;
  }
#ifndef SAPIEN_CUDA
  if (!mPhysxGpuSystem) {
    return;
  }
  throw std::runtime_error("PhysX GPU rendering requires a CUDA-enabled SAPIEN build");
#else
  if (!mPhysxGpuSystem) {
    std::shared_ptr<physx::PhysxSystemGpu> detectedSystem;
    auto detectEntitySystem = [&](std::shared_ptr<Entity> const &entity) {
      std::shared_ptr<physx::PhysxSystemGpu> candidate;
      try {
        candidate = std::dynamic_pointer_cast<physx::PhysxSystemGpu>(
            entity->getScene()->getPhysxSystem());
      } catch (std::runtime_error const &) {
        return true;
      }
      if (!candidate) {
        return true;
      }
      if (detectedSystem && detectedSystem != candidate) {
        return false;
      }
      detectedSystem = candidate;
      return true;
    };
    for (auto const &renderSystem : mRenderSystems) {
      for (auto const &renderBody : renderSystem->getRenderBodyComponents()) {
        if (!detectEntitySystem(renderBody->getEntity())) {
          return;
        }
      }
      for (auto const &camera : renderSystem->getCameraComponents()) {
        if (!detectEntitySystem(camera->getEntity())) {
          return;
        }
      }
    }
    if (!detectedSystem || !detectedSystem->isInitialized()) {
      return;
    }
    mPhysxGpuSystem = std::move(detectedSystem);
    mAutoDetectedPhysxGpuSystem = true;
  }
  if (mRequestedPoseTransport == "cpu-debug") {
    mPoseTransportImpl = std::make_unique<CpuDebugViewerPoseTransport>(mPhysxGpuSystem);
    mPoseTransport = mPoseTransportImpl->getName();
    return;
  }
  if (!mPhysxGpuSystem->isInitialized()) {
    throw std::runtime_error(
        "PhysX GPU must be initialized with gpu_init() before configuring Viewer rendering");
  }

  auto computeDevice = mPhysxGpuSystem->getDevice();
  auto renderDevice = mDevice;
  bool directCompatible = computeDevice->cudaId == renderDevice->cudaId &&
                          renderDevice->canDirectCudaVulkanInterop();
  bool useDirect = mRequestedPoseTransport == "direct" ||
                   (mRequestedPoseTransport == "auto" && directCompatible);
  if (mRequestedPoseTransport == "direct" && !directCompatible) {
    throw std::runtime_error(
        "direct PhysX GPU rendering requires one CUDA/Vulkan device with external-memory and "
        "external-semaphore support; use transport='staged' or 'auto'");
  }
  std::vector<std::shared_ptr<SapienRenderBodyComponent>> gpuSourcedBodies;
  for (auto const &renderSystem : mRenderSystems) {
    for (auto const &renderBody : renderSystem->getRenderBodyComponents()) {
      auto entity = renderBody->getEntity();
      try {
        if (entity->getScene()->getPhysxSystem() != mPhysxGpuSystem) {
          continue;
        }
      } catch (std::runtime_error const &) {
        continue;
      }
      int poseIndex = -1;
      if (auto body = entity->getComponent<physx::PhysxRigidDynamicComponent>()) {
        poseIndex = body->getGpuPoseIndex();
      } else if (auto link = entity->getComponent<physx::PhysxArticulationLinkComponent>()) {
        poseIndex = link->getGpuPoseIndex();
      }
      if (poseIndex < 0) {
        continue;
      }
      for (auto const &shape : renderBody->getRenderShapes()) {
        shape->setGpuBatchedPoseIndex(poseIndex);
      }
      gpuSourcedBodies.push_back(renderBody);
    }
  }

  setRendererExternalTransformUpdates(true, useDirect);
  if (useDirect) {
    auto renderSystem = std::make_unique<BatchedRenderSystem>(mRenderSystems, mRenderScene,
                                                              gpuSourcedBodies);
    renderSystem->setCudaStream(mPhysxGpuSystem->gpuGetCudaStream());
    renderSystem->setPoseSource(mPhysxGpuSystem->gpuGetRigidBodyCudaHandle());
    // The Viewer's fixed-scene group is CPU-managed for its helper visuals; explicit
    // initialization still freezes topology and prepares the transport.
    renderSystem->gpuInit();
    mPoseTransportImpl = std::make_unique<DirectViewerPoseTransport>(mPhysxGpuSystem,
                                                                     std::move(renderSystem));
  } else {
    auto renderSystem = std::make_unique<StagedRenderSystem>(
        mRenderSystems, mRenderScene, gpuSourcedBodies,
        mPhysxGpuSystem->gpuGetRigidBodyCudaHandle(),
        reinterpret_cast<CUstream_st *>(mPhysxGpuSystem->gpuGetCudaStream()));
    mPoseTransportImpl = std::make_unique<StagedViewerPoseTransport>(mPhysxGpuSystem,
                                                                     std::move(renderSystem));
  }
  for (uint32_t i = 0; i < mRenderSystems.size(); ++i) {
    mRenderSceneVersions[i] = mRenderSystems[i]->getScene()->getVersion();
  }
  mAggregateRenderSceneVersion = mRenderScene->getVersion();
  mPoseTransport = mPoseTransportImpl->getName();
#endif
}

void SapienRendererWindow::updateRender() {
  SAPIEN_PROFILE_FUNCTION;
  auto currentSystems = RenderSceneResolver::resolve(mContext, mBaseRenderSystems,
                                                     mEngine->getRenderSystems(mContext));
  bool rebuildScene = currentSystems != mRenderSystems;
  if (!rebuildScene && currentSystems.size() == mRenderSceneVersions.size()) {
    for (uint32_t i = 0; i < currentSystems.size(); ++i) {
      rebuildScene |= currentSystems[i]->getScene()->getVersion() != mRenderSceneVersions[i];
    }
  }
  if (rebuildScene) {
    rebuildRenderScene();
  }

#ifdef SAPIEN_CUDA
  if (mPoseTransportImpl && mPoseTransportImpl->ownsGpuTransforms() &&
      mRenderScene->getVersion() != mAggregateRenderSceneVersion) {
    rebuildPoseTransport();
  }
  if (mPoseTransportImpl) {
    mPoseTransportImpl->prepare();
  }
#endif

  for (auto const &system : mRenderSystems) {
    system->step();
  }

  if (!mRenderScene) {
    return;
  }
  if (dynamic_cast<svulkan2::scene::SceneGroup *>(mRenderScene.get())) {
    mRenderScene->updateModelMatrices();
  }

#ifdef SAPIEN_CUDA
  if (mPoseTransportImpl) {
    if (mPoseTransportImpl->ownsGpuTransforms()) {
      // RT instance storage is created lazily. Initialize it before the transport's first write so
      // the first displayed GPU state does not use stale CPU instance transforms.
      if (auto renderer = dynamic_cast<svulkan2::renderer::RTRenderer *>(mSVulkanRenderer.get());
          renderer && (mRequiresRebuild || mExternalTransformResourcesDirty ||
                       !mRenderScene->getTLAS())) {
        if (mRequiresRebuild) {
          rebuild();
        }
        renderer->initializeExternalTransformResources(*getCamera());
        mExternalTransformResourcesDirty = false;
      }

      // CPU-owned transforms are uploaded first; the transport is the final writer for GPU-bound
      // shapes. Draw still refreshes camera, light, segmentation, and material metadata.
      mRenderScene->uploadObjectTransforms();
    }
    mPoseTransportImpl->submit();
  }
#endif
}

void SapienRendererWindow::setCameraParameters(float near, float far, float fovy) {
  uint32_t width = std::max(mWindow->getWidth(), 1u);
  uint32_t height = std::max(mWindow->getHeight(), 1u);
  getCamera()->setPerspectiveParameters(near, far, fovy, width, height);
}

void SapienRendererWindow::setCameraIntrinsicParameters(float near, float far, float fx, float fy,
                                                        float cx, float cy, float skew) {
  uint32_t width = std::max(mWindow->getWidth(), 1u);
  uint32_t height = std::max(mWindow->getHeight(), 1u);
  getCamera()->setPerspectiveParameters(near, far, fx, fy, cx, cy, width, height, skew);
}

void SapienRendererWindow::setCameraOrthoParameters(float near, float far, float top) {
  uint32_t width = std::max(mWindow->getWidth(), 1u);
  uint32_t height = std::max(mWindow->getHeight(), 1u);
  getCamera()->setOrthographicParameters(near, far, top, width, height);
}

CameraMode SapienRendererWindow::getCameraMode() {
  switch (getCamera()->getCameraType()) {
  case svulkan2::scene::Camera::Type::eOrthographic:
    return CameraMode::eOrthographic;
  case svulkan2::scene::Camera::Type::ePerspective:
    return CameraMode::ePerspective;
  default:
    throw std::runtime_error("unsupported camera mode");
  }
}

void SapienRendererWindow::setCameraPose(Pose const &pose) {
  auto glpose = pose * POSE_GL_TO_ROS;
  auto cam = getCamera();
  cam->setTransform({.position = {glpose.p.x, glpose.p.y, glpose.p.z},
                     .rotation = {glpose.q.w, glpose.q.x, glpose.q.y, glpose.q.z},
                     .scale = cam->getScale()});
  cam->updateGlobalModelMatrixRecursive();
}

Pose SapienRendererWindow::getCameraPose() {
  auto cam = getCamera();
  auto p = cam->getPosition();
  auto q = cam->getRotation();
  auto glpose = Pose({p.x, p.y, p.z}, {q.w, q.x, q.y, q.z});
  return glpose * POSE_GL_TO_ROS.getInverse();
}

void SapienRendererWindow::setCameraPosition(Vec3 const &pos) {
  auto pose = getCameraPose();
  pose.p = {pos.x, pos.y, pos.z};
  setCameraPose(pose);
}
void SapienRendererWindow::setCameraRotation(Quat const &rot) {
  auto pose = getCameraPose();
  pose.q = {rot.w, rot.x, rot.y, rot.z};
  setCameraPose(pose);
}

Vec3 SapienRendererWindow::getCameraPosition() {
  auto pose = getCameraPose();
  return {pose.p.x, pose.p.y, pose.p.z};
}
Quat SapienRendererWindow::getCameraRotation() {
  auto pose = getCameraPose();
  return {pose.q.w, pose.q.x, pose.q.y, pose.q.z};
}

int SapienRendererWindow::getCameraPropertyInt(std::string const &name) const {
  return mSVulkanRenderer->getCustomPropertyInt(name);
}
float SapienRendererWindow::getCameraPropertyFloat(std::string const &name) const {
  return mSVulkanRenderer->getCustomPropertyFloat(name);
}

void SapienRendererWindow::setCameraProperty(std::string const &name, float property) {
  setCameraParameter(name, property);
}
void SapienRendererWindow::setCameraProperty(std::string const &name, int property) {
  // a bool uniform travels as an int; pack.json declares it a bool, which takes no int
  auto const parameters = mRenderConfig.describeParameters();
  auto const it = std::find_if(parameters.begin(), parameters.end(),
                               [&](RenderConfigParameter const &p) { return p.name == name; });
  setCameraParameter(name, it != parameters.end() && it->type == "bool" ? PackValue(property != 0)
                                                                        : PackValue(property));
}

void SapienRendererWindow::setCameraParameter(std::string const &name, PackValue property) {
  // pack.json owns the parameter set, the types and the ranges, as for camera properties:
  // validate first, so an unknown name or a rejected value reaches neither the renderer nor the
  // config. An int for a float parameter comes back as a float.
  PackValue value = mRenderConfig.checkParameter(name, std::move(property));
  if (mRenderConfig.isVariantParameter(name)) {
    throw std::runtime_error("window property \"" + name +
                             "\" is a variant parameter of shader pack \"" +
                             mRenderConfig.getShaderPack() +
                             "\": it selects shader source, so set it on a RenderConfig and "
                             "pass that to set_render_config");
  }
  if (std::holds_alternative<float>(value)) {
    mSVulkanRenderer->setCustomProperty(name, std::get<float>(value));
  } else if (std::holds_alternative<bool>(value)) {
    mSVulkanRenderer->setCustomProperty(name, std::get<bool>(value) ? 1 : 0);
  } else {
    mSVulkanRenderer->setCustomProperty(name, std::get<int>(value));
  }
  mRenderConfig.setParameter(name, std::move(value));
}

void SapienRendererWindow::setCameraTexture(std::string const &name,
                                            std::shared_ptr<SapienRenderTexture2D> texture) {
  mSVulkanRenderer->setCustomTexture(name, texture->getTexture());
}

void SapienRendererWindow::setCameraTextureArray(
    std::string const &name, std::vector<std::shared_ptr<SapienRenderTexture2D>> textures) {
  std::vector<std::shared_ptr<svulkan2::resource::SVTexture>> sts;
  for (auto tex : textures) {
    sts.push_back(tex->getTexture());
  }
  mSVulkanRenderer->setCustomTextureArray(name, sts);
}
float SapienRendererWindow::getContentScale() { return mWindow->getContentScale(); }
void SapienRendererWindow::setContentScale(float scale) { return mWindow->setContentScale(scale); }

glm::mat4 SapienRendererWindow::getCameraProjectionMatrix() {
  return getCamera()->getProjectionMatrix();
}

Mat4 SapienRendererWindow::getCameraModelMatrix() {
  return PoseToEigenMat4(getCameraPose() * POSE_GL_TO_ROS);
}

float SapienRendererWindow::getCameraNear() { return getCamera()->getNear(); }
float SapienRendererWindow::getCameraFar() { return getCamera()->getFar(); }
float SapienRendererWindow::getCameraFovy() { return getCamera()->getFovy(); }
float SapienRendererWindow::getCameraOrthoTop() { return getCamera()->getOrthographicTop(); }

std::vector<std::string> SapienRendererWindow::getDisplayTargetNames() const {
  return mSVulkanRenderer->getDisplayTargetNames();
}

void SapienRendererWindow::rebuild() {
  mContext->waitIdle();
  do {
    auto [vw, vh] = mWindow->getWindowFramebufferSize();
    mViewportWidth = vw;
    mViewportHeight = vh;
  } while (!mWindow->updateSize(mViewportWidth, mViewportHeight));
  mSceneRenderSemaphore = mContext->getDevice().createSemaphoreUnique({});
  mSceneRenderFence =
      mContext->getDevice().createFenceUnique({vk::FenceCreateFlagBits::eSignaled});
  mSVulkanRenderer->resize(mViewportWidth, mViewportHeight);
  mContext->waitIdle();
  mRequiresRebuild = false;

  if (mRenderScene) {
    auto cam = getCamera();
    uint32_t width = std::max(mWindow->getWidth(), 1u);
    uint32_t height = std::max(mWindow->getHeight(), 1u);
    cam->setPerspectiveParameters(cam->getNear(), cam->getFar(), cam->getFovy(), width, height);
  }
}

void SapienRendererWindow::resize(int width, int height) {
  mWindow->setWindowSize(width, height);
  mRequiresRebuild = true;
}

void SapienRendererWindow::render(std::string const &targetName,
                                  std::vector<std::shared_ptr<svulkan2::ui::Widget>> uiWindows) {
  SAPIEN_PROFILE_FUNCTION;

  if (!mRenderScene) {
    return;
  }
  // The viewer's paused loop renders without updateRender(), while the Python setters of the helper
  // nodes (axes, gizmos, the transform window's preview) only mark their transforms dirty: bring
  // the world matrices up to date here, or those helpers render at their old pose until the
  // simulation runs again. A SceneGroup's own root holds none of its member scenes' nodes, so each
  // member scene updates its own tree.
  //
  // A change takes two passes: one computes the new pose, one more after a frame showed it lets
  // the previous matrices catch up, so later frames report no motion. A stepping loop runs that
  // second pass in its next updateRender(). Only a paused loop, where nothing advanced the scene
  // since this window drew it, needs it here; running it in a stepping loop would erase the motion
  // of the frame the step's cameras have yet to draw.
  auto updateModelMatrices = [&](svulkan2::scene::Scene &scene) {
    auto drawn = mDrawnRenderVersions.find(&scene);
    bool paused = drawn != mDrawnRenderVersions.end() && drawn->second == scene.getRenderVersion();
    if (scene.isModelMatrixUpdatePending() || (paused && scene.isModelMatrixSettling())) {
      scene.updateModelMatrices();
    }
  };
  for (auto const &system : mRenderSystems) {
    if (auto scene = system->getScene()) {
      updateModelMatrices(*scene);
    }
  }
  updateModelMatrices(*mRenderScene);
  if (mRequiresRebuild) {
    rebuild();
  }

  svulkan2::scene::Camera *camera = getCamera();

  try {
    mWindow->newFrame();
  } catch (vk::OutOfDateKHRError &e) {
    mRequiresRebuild = true;
    return;
  }

  mWindow->imguiBeginFrame();

  for (auto w : uiWindows) {
    if (!w) {
      throw std::runtime_error("failed to render UI windows: a windows is null");
    }
    w->build();
  }

  mWindow->imguiRender();
  mWindow->imguiEndFrame();

  if (mContext->getDevice().waitForFences(mSceneRenderFence.get(), VK_TRUE, UINT64_MAX) !=
      vk::Result::eSuccess) {
    throw std::runtime_error("failed on wait for fence.");
  }
  mContext->getDevice().resetFences(mSceneRenderFence.get());

  {
    // draw
    mSVulkanRenderer->render(*camera, {}, {}, {}, {});
    auto imageAcquiredSemaphore = mWindow->getImageAcquiredSemaphore();
    mSVulkanRenderer->display(targetName, mWindow->getBackbuffer(), mWindow->getBackBufferFormat(),
                              mWindow->getWidth(), mWindow->getHeight(), {imageAcquiredSemaphore},
                              {vk::PipelineStageFlagBits::eColorAttachmentOutput},
                              {mSceneRenderSemaphore.get()}, {});
  }
  for (auto const &system : mRenderSystems) {
    if (auto scene = system->getScene()) {
      mDrawnRenderVersions[scene.get()] = scene->getRenderVersion();
    }
  }
  mDrawnRenderVersions[mRenderScene.get()] = mRenderScene->getRenderVersion();

  try {
    mWindow->presentFrameWithImgui(mSceneRenderSemaphore.get(), mSceneRenderFence.get());
  } catch (vk::OutOfDateKHRError &e) {
    mRequiresRebuild = true;
    return;
  }

#ifdef _DEBUG_VIEWER
  if (!mCameraController) {
    mCameraController = std::make_unique<FPSCameraControllerDebug>(*camera, glm::vec3{1, 0, 0},
                                                                   glm::vec3{0, 0, 1});
    mCameraController->move(0, 0, 0);
  }
  float r = 1e-1;
  if (mWindow->isMouseKeyDown(1)) {
    auto [x, y] = mWindow->getMouseDelta();
    mCameraController->rotate(0, -0.01 * y, -0.01 * x);
  }
  if (mWindow->isKeyDown("w")) {
    mCameraController->move(r, 0, 0);
  }
  if (mWindow->isKeyDown("s")) {
    mCameraController->move(-r, 0, 0);
  }
  if (mWindow->isKeyDown("a")) {
    mCameraController->move(0, r, 0);
  }
  if (mWindow->isKeyDown("d")) {
    mCameraController->move(0, -r, 0);
  }
#endif
}

bool SapienRendererWindow::windowCloseRequested() { return mWindow->isCloseRequested(); }

svulkan2::scene::Camera *SapienRendererWindow::getCamera() {
  if (!mRenderScene) {
    throw std::runtime_error(
        "failed to operate camera, did you forget to call viewer.set_scene ?");
  }
  auto cams = mRenderScene->getCameras();
  // auto cams = mScene->getSapienRendererSystem()->getScene()->getCameras();
  for (auto cam : cams) {
    if (cam->getName() == "_controller") {
      return cam;
    }
  }
  auto camera = &mRenderScene->addCamera();
  // auto camera = &mScene->getSapienRendererSystem()->getScene()->addCamera();

  uint32_t width = std::max(mWindow->getWidth(), 1u);
  uint32_t height = std::max(mWindow->getHeight(), 1u);

  camera->setPerspectiveParameters(0.1, 10, 1, width, height);
  camera->setName("_controller");
  camera->setTransform({.position = {0, 0, 0}, .rotation = {1, 0, 0, 0}, .scale = {1, 1, 1}});
  camera->updateGlobalModelMatrixRecursive();
  return camera;
}

SapienRenderImageCpu SapienRendererWindow::getImage(std::string const &name) {
  auto &image = mSVulkanRenderer->getRenderImage(name);
  vk::Format format = image.getFormat();
  uint32_t formatSize = svulkan2::getFormatSize(format);
  uint32_t width = image.getExtent().width;
  uint32_t height = image.getExtent().height;
  size_t size = image.getExtent().width * image.getExtent().height * formatSize;
  mImageBuffers[name].resize(size);
  image.download(mImageBuffers[name].data(), size);
  return SapienRenderImageCpu(width, height, format, mImageBuffers[name].data());
}

CpuArray SapienRendererWindow::getImagePixel(std::string const &name, uint32_t x, uint32_t y) {
  auto &image = mSVulkanRenderer->getRenderImage(name);
  uint32_t width = image.getExtent().width;
  uint32_t height = image.getExtent().height;
  if (x >= width || y >= height) {
    throw std::runtime_error("failed to get pixel: location out of bounds");
  }
  vk::Format format = image.getFormat();
  uint32_t formatSize = svulkan2::getFormatSize(format);
  std::vector<char> buffer(formatSize);
  image.downloadPixel(buffer.data(), formatSize, vk::Offset3D(x, y, 0));

  int channels = svulkan2::getFormatChannels(format);
  int itemsize = getFormatChannelSize(format);
  std::string type = getFormatTypestr(format);

  assert(static_cast<int>(buffer.size()) == channels * itemsize);

  return CpuArray{.shape = {channels}, .type = type, .data = buffer};
}

std::array<uint32_t, 2> SapienRendererWindow::getRenderTargetSize(std::string const &name) const {
  auto &image = mSVulkanRenderer->getRenderImage(name);
  return {image.getExtent().width, image.getExtent().height};
}

bool SapienRendererWindow::isShiftDown() { return mWindow->isShiftDown(); }
bool SapienRendererWindow::isCtrlDown() { return mWindow->isCtrlDown(); }
bool SapienRendererWindow::isAltDown() { return mWindow->isAltDown(); }
bool SapienRendererWindow::isSuperDown() { return mWindow->isSuperDown(); }

bool SapienRendererWindow::isKeyDown(std::string const &key) { return mWindow->isKeyDown(key); }
bool SapienRendererWindow::isKeyPressed(std::string const &key) {
  return mWindow->isKeyPressed(key);
}
bool SapienRendererWindow::isMouseKeyDown(int key) { return mWindow->isMouseKeyDown(key); }
bool SapienRendererWindow::isMouseKeyClicked(int key) { return mWindow->isMouseKeyClicked(key); }

std::array<float, 2> SapienRendererWindow::getMousePosition() {
  auto [x, y] = mWindow->getMousePosition();
  return {x, y};
}
std::array<float, 2> SapienRendererWindow::getMouseDelta() {
  auto [x, y] = mWindow->getMouseDelta();
  return {x, y};
}
std::array<float, 2> SapienRendererWindow::getMouseWheelDelta() {
  auto [x, y] = mWindow->getMouseWheelDelta();
  return {x, y};
}

std::array<int, 2> SapienRendererWindow::getWindowSize() { return mWindow->getWindowSize(); }

float SapienRendererWindow::getFPS() { return mWindow->imguiGetFramerate(); }

void SapienRendererWindow::setCursorEnabled(bool enabled) { mWindow->setCursorEnabled(enabled); }

bool SapienRendererWindow::getCursorEnabled() const { return mWindow->getCursorEnabled(); }

svulkan2::renderer::RTRenderer::DenoiserType SapienRendererWindow::getDenoiserType() const {
  if (auto r = dynamic_cast<svulkan2::renderer::RTRenderer *>(mSVulkanRenderer.get())) {
    return r->getDenoiserType();
  }
  return svulkan2::renderer::RTRenderer::DenoiserType::eNONE;
}

void SapienRendererWindow::setDenoiserType(svulkan2::renderer::RTRenderer::DenoiserType type) {
  if (auto r = dynamic_cast<svulkan2::renderer::RTRenderer *>(mSVulkanRenderer.get())) {
    r->enableDenoiser(type, "HdrColor", "Albedo", "Normal");
    mRenderConfig.setDenoiser(type);
  }
}

} // namespace sapien_renderer
} // namespace sapien
