#include "sapien/sapien_renderer/batched_render_system.h"
#include "../logger.h"
#include "./batched_render_system.cuh"
#include "render_scene_resolver.h"
#include "sapien/entity.h"
#include "sapien/physx/articulation_link_component.h"
#include "sapien/physx/physx_system.h"
#include "sapien/physx/rigid_component.h"
#include "sapien/profiler.h"
#include "sapien/sapien_renderer/camera_component.h"
#include "sapien/sapien_renderer/light_component.h"
#include "sapien/sapien_renderer/point_cloud_component.h"
#include "sapien/sapien_renderer/render_body_component.h"
#include "sapien/scene.h"
#include "sapien/utils/typestr.h"
#include <algorithm>
#include <svulkan2/renderer/renderer.h>
#include <svulkan2/renderer/renderer_base.h>
#include <svulkan2/renderer/rt_renderer.h>
#include <svulkan2/renderer/batch_rt_renderer.h>
#include <svulkan2/scene/scene_group.h>
#include <unordered_map>
#include <unordered_set>

#ifdef SAPIEN_CUDA
#include "sapien/utils/cuda.h"
#include <cuda_runtime.h>
#endif

namespace sapien {
namespace sapien_renderer {

namespace {

CudaArrayHandle getTransformCudaArray(std::shared_ptr<svulkan2::scene::Scene> const &scene) {
  scene->prepareObjectTransformBuffer();
  int offset = scene->getGpuTransformBufferSize();

  auto buffer = scene->getObjectTransformBuffer();
#ifdef SAPIEN_CUDA
  return CudaArrayHandle{.shape = {static_cast<int>(buffer->getSize() / offset), 4, 4},
                         .strides = {offset, 16, 4},
                         .type = "f4",
                         .cudaId = buffer->getCudaDeviceId(),
                         .ptr = buffer->getCudaPtr()};
#else
  return CudaArrayHandle{.shape = {static_cast<int>(buffer->getSize() / offset), 4, 4},
                         .strides = {offset, 16, 4},
                         .type = "f4"};
#endif
}

/** Create a timeline semaphore that Vulkan and CUDA both signal and wait on to order their work
 *  on one device; `cudaSemaphore` is its CUDA import (left unset without CUDA). */
void createCudaTimelineSemaphore(svulkan2::core::Context &context, vk::UniqueSemaphore &semaphore,
                                 cudaExternalSemaphore_t &cudaSemaphore) {
  vk::SemaphoreTypeCreateInfo timelineCreateInfo(vk::SemaphoreType::eTimeline, 0);
  vk::ExportSemaphoreCreateInfo exportCreateInfo(
      vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueFd);
  exportCreateInfo.setPNext(&timelineCreateInfo);
  vk::SemaphoreCreateInfo createInfo{};
  createInfo.setPNext(&exportCreateInfo);
  semaphore = context.getDevice().createSemaphoreUnique(createInfo);
  int fd = context.getDevice().getSemaphoreFdKHR(
      {semaphore.get(), vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueFd});
#ifdef SAPIEN_CUDA
  cudaExternalSemaphoreHandleDesc desc = {};
  desc.handle.fd = fd;
  desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
  checkCudaErrors(cudaImportExternalSemaphore(&cudaSemaphore, &desc));
#endif
}

} // namespace

namespace detail {

/** Group renderer of a batched-ray-tracing camera group: one BatchRTRenderer renders every
 *  member camera in a single command buffer and a single queue submit. */
class BatchCameraRenderer {
public:
  BatchCameraRenderer(std::shared_ptr<svulkan2::core::Context> context,
                      std::vector<std::shared_ptr<SapienRenderCameraComponent>> const &cameras,
                      std::vector<std::string> const &renderTargets)
      : mContext(std::move(context)), mCameras(cameras), mRenderTargets(renderTargets) {
    auto const &config = mCameras.front()->getRenderConfig();
    mRenderer = std::make_unique<svulkan2::renderer::BatchRTRenderer>(
        mContext, config.getShaderPack(), config.getShaderDefinitions(),
        static_cast<int>(mCameras.front()->getWidth()),
        static_cast<int>(mCameras.front()->getHeight()), mRenderTargets,
        config.getPictureFormats());
    applyRenderConfig(config, *mRenderer);

    // one environment per distinct output render scene, numbered in order of first use
    std::vector<std::shared_ptr<svulkan2::scene::Scene>> environments;
    std::vector<int> cameraEnvironments;
    for (auto const &camera : mCameras) {
      auto scene = camera->getInternalRenderScene();
      auto it = std::find(environments.begin(), environments.end(), scene);
      if (it == environments.end()) {
        environments.push_back(scene);
        cameraEnvironments.push_back(static_cast<int>(environments.size()) - 1);
      } else {
        cameraEnvironments.push_back(static_cast<int>(std::distance(environments.begin(), it)));
      }
      mCameraScenes.push_back(scene);
    }

    mRenderer->initialize(environments, static_cast<int>(mCameras.size()), cameraEnvironments);

    // the renderer sorts its camera rows by environment: find each camera's row again
    mCameraRows.resize(mCameras.size(), -1);
    for (int row = 0; row < mRenderer->getCameraCount(); ++row) {
      int camera = mRenderer->getCameraOfRow(row);
      mCameraRows.at(camera) = row;
    }
    for (size_t camera = 0; camera < mCameras.size(); ++camera) {
      if (mCameraRows.at(camera) < 0) {
        throw std::runtime_error("failed to resolve the batched camera row of a camera");
      }
    }
  }

  int getCameraRow(SapienRenderCameraComponent const &camera) const {
    for (size_t i = 0; i < mCameras.size(); ++i) {
      if (mCameras.at(i).get() == &camera) {
        return mCameraRows.at(i);
      }
    }
    throw std::runtime_error("the camera is not a member of this camera group");
  }

  void uploadCpuCameraState(SapienRenderCameraComponent &camera) {
    auto &internal = camera.getInternalCamera();
    int row = getCameraRow(camera);
    mRenderer->uploadCamera(row, glm::affineInverse(internal.getTransform().worldModelMatrix),
                            internal.getProjectionMatrix());
  }

  void takePicture(vk::Semaphore wait, uint64_t waitValue, vk::Semaphore signal,
                   uint64_t signalValue) {
    mRenderer->render(wait, waitValue, signal, signalValue);
  }

  CudaArrayHandle getPicture(std::string const &name) {
    svulkan2::core::Buffer &buffer = mRenderer->getPictureBuffer(name);
    vk::Format format = mRenderer->getPictureFormat(name);
    CudaArrayHandle array;
    int channels = getFormatChannels(format);
    int itemsize = getFormatChannelSize(format);
    int width = mRenderer->getWidth();
    int height = mRenderer->getHeight();
    array.shape = std::vector<int>{static_cast<int>(mCameras.size()), height, width};
    // row stride: one camera's picture; the buffers hold every camera back to back
    array.strides = std::vector<int>{static_cast<int>(mRenderer->getPictureBytes(name)),
                                     itemsize * channels * width, itemsize * channels};
    if (channels != 1) {
      array.shape.push_back(channels);
      array.strides.push_back(itemsize);
    }
    array.type = getFormatTypestr(format);
#ifdef SAPIEN_CUDA
    array.ptr = buffer.getCudaPtr();
    array.cudaId = buffer.getCudaDeviceId();
#else
    (void)buffer;
#endif
    return array;
  }

  std::vector<std::string> getPictureNames() const { return mRenderer->getPictureNames(); }
  svulkan2::renderer::BatchRTRenderer &getRenderer() { return *mRenderer; }
  void uploadSceneLightState() { mRenderer->uploadSceneLightState(); }
  void uploadMaterials() { mRenderer->uploadMaterials(); }
  bool hasPicture(std::string const &name) const {
    auto const &names = mRenderer->getPictureNames();
    return std::find(names.begin(), names.end(), name) != names.end();
  }

private:
  std::shared_ptr<svulkan2::core::Context> mContext;
  std::vector<std::shared_ptr<SapienRenderCameraComponent>> mCameras;
  std::vector<std::string> mRenderTargets;
  std::vector<std::shared_ptr<svulkan2::scene::Scene>> mCameraScenes;
  std::vector<int> mCameraRows;
  std::unique_ptr<svulkan2::renderer::BatchRTRenderer> mRenderer;
};

} // namespace detail

namespace {

} // namespace

BatchedCamera::BatchedCamera(std::vector<std::shared_ptr<SapienRenderCameraComponent>> cameras,
                             std::vector<std::string> renderTargets)
    : mEngine(SapienRenderEngine::Get()), mCameras(cameras) {
  if (cameras.empty()) {
    throw std::runtime_error("failed to create BatchedCamera: empty cameras");
  }
  uint32_t width = cameras.at(0)->getWidth();
  uint32_t height = cameras.at(0)->getHeight();

  for (auto &cam : cameras) {
    if (!cam->getScene()) {
      throw std::runtime_error(
          "failed to create BatchedCamera: some camera is not added to scene");
    }
    if (cam->getWidth() != width || cam->getHeight() != height) {
      throw std::runtime_error(
          "failed to create BatchedCamera: the cameras must have the same width and height");
    }
  }

  mRenderTargets = renderTargets;

  // One group renderer must serve every member camera, so the cameras must agree on what they
  // render. Check the config and the resolution here, before any camera is registered.
  auto const &baseConfig = cameras.front()->getRenderConfig();
  for (auto const &cam : cameras) {
    if (!(cam->getRenderConfig() == baseConfig)) {
      throw std::runtime_error(
          "failed to create camera group: camera \"" + cam->getName() + "\" uses render config " +
          cam->getRenderConfig().toString() + " but camera \"" + cameras.front()->getName() +
          "\" uses " + baseConfig.toString() +
          "; every camera of one camera group must use an equal render config");
    }
    if (cam->isBatchRayTracing() != baseConfig.isBatchRayTracing()) {
      throw std::runtime_error(
          "failed to create camera group: camera \"" + cam->getName() +
          "\" mixes a batched ray tracing pack with another renderer kind; every camera of one "
          "camera group must use the same kind of pack");
    }
  }

  size_t registeredCount = 0;
  try {
    for (auto &cam : mCameras) {
      cam->internalRegisterGpuOwnership(this);
      ++registeredCount;
    }
  } catch (...) {
    for (size_t i = 0; i < registeredCount; ++i) {
      mCameras[i]->internalReleaseGpuOwnership(this);
    }
    throw;
  }
}

void BatchedCamera::checkGpuInitialized() const {
  if (mClosed) {
    throw std::runtime_error("the camera group is closed");
  }
  if (!mGpuInitialized) {
    throw std::runtime_error(
        "the camera group is not initialized: call RenderSystemGroup.gpu_init() first");
  }
}

void BatchedCamera::setPoseMode(std::shared_ptr<SapienRenderCameraComponent> const &camera,
                                CameraPoseMode mode) {
  auto lock = lockGpuApi();
  if (mGpuInitialized) {
    throw std::runtime_error("failed to set camera pose mode: the camera group is already "
                             "initialized; configure pose modes before gpu_init()");
  }
  if (std::find(mCameras.begin(), mCameras.end(), camera) == mCameras.end()) {
    throw std::runtime_error(
        "failed to set camera pose mode: the camera is not a member of this camera group");
  }
  camera->internalSetPoseMode(this, mode);
}

void BatchedCamera::internalGpuInit() {
  auto lock = lockGpuApi();
  if (mGpuInitialized) {
    return;
  }

  // Mounted cameras (GPU pose batch index) are automatically CUDA-attached: they reuse
  // the PhysX pose row without allocating a group row. Reject contradictory modes
  // before touching any renderer state.
  for (auto &cam : mCameras) {
    if (cam->getGpuBatchedPoseIndex() >= 0 && cam->isPoseModeConfigured() &&
        cam->getConfiguredPoseMode() != CameraPoseMode::eCuda) {
      throw std::runtime_error(
          "failed to initialize camera group: a camera with a GPU pose batch index is "
          "CUDA-attached to its parent body/link and cannot use pose mode 'cpu' or 'static'");
    }
  }

  if (!mContext) {
    throw std::runtime_error("failed to initialize camera group: no render device was assigned");
  }
  auto context = mContext;
  mCommandPool = context->createCommandPool();
  mCommandBuffer = mCommandPool->allocateCommandBuffer();

  uint32_t width = mCameras.at(0)->getWidth();
  uint32_t height = mCameras.at(0)->getHeight();

#ifdef SAPIEN_CUDA
  if (mOwnedRenderScenes.empty()) {
    std::unordered_set<svulkan2::scene::Scene *> acquiredScenes;
    for (auto const &camera : mCameras) {
      auto scene = camera->getInternalRenderScene();
      if (acquiredScenes.insert(scene.get()).second) {
        scene->acquireExternalTransformOwnership(this);
        mOwnedRenderScenes.push_back(std::move(scene));
      }
    }
  }
#endif

  if (mCameras.front()->getRenderConfig().isBatchRayTracing()) {
    // A batched ray tracing pack renders the whole group with one renderer instead of one per
    // camera; there are no per-camera renderers, images or copy commands.
    for (auto const &cam : mCameras) {
      cam->internalRequireNoRenderer();
    }
    mBatchRenderer =
        std::make_shared<detail::BatchCameraRenderer>(mContext, mCameras, mRenderTargets);
    // one-time CPU snapshot of every camera row; the pose kernels overwrite the view matrices
    // of CUDA-driven rows at every update_render()
    for (auto &cam : mCameras) {
      mBatchRenderer->uploadCpuCameraState(*cam);
      cam->gpuInit();
    }
  } else {
    mAllRaster = !mCameras.empty() &&
                 std::all_of(mCameras.begin(), mCameras.end(), [](auto const &cam) {
                   return dynamic_cast<svulkan2::renderer::Renderer *>(
                              &cam->getInternalRenderer()) != nullptr;
                 });
    if (mAllRaster) {
      for (auto &cam : mCameras) {
        auto &raster = static_cast<svulkan2::renderer::Renderer &>(cam->getInternalRenderer());
        raster.setGroupedSingleSubmit(true);
        if (!mRenderTargets.empty()) {
          raster.setRequestedTargets(mRenderTargets);
        }
      }
    }
    mGroupCommandBufferRecorded = false;

#ifdef SAPIEN_CUDA
    // Enter grouped ownership before resource preparation. prepareResources() must
    // never perform an implicit CPU transform upload; gpuInit() takes the one explicit
    // CPU snapshot after resources exist. RT camera buffers become CUDA-writable only
    // for CUDA-driven cameras; static/cpu cameras keep host-uploadable camera buffers.
    for (auto &cam : mCameras) {
      bool cudaDriven =
          cam->getGpuBatchedPoseIndex() >= 0 || cam->getPoseMode() == CameraPoseMode::eCuda;
      auto &renderer = cam->getInternalRenderer();
      renderer.setExecutionMode(svulkan2::renderer::RenderExecutionMode::eGroupedGpu);
      if (auto raster = dynamic_cast<svulkan2::renderer::Renderer *>(&renderer)) {
        raster->setExternalTransformUpdatesEnabled(true);
      } else if (auto rt = dynamic_cast<svulkan2::renderer::RTRenderer *>(&renderer)) {
        rt->setExternalTransformUpdatesEnabled(true);
        rt->setExternalCameraUpdatesEnabled(cudaDriven);
      }
    }
#endif

    // prepare pipelines/targets/records and take the one-time CPU snapshot per camera
    for (auto &cam : mCameras) {
      cam->gpuInit();
    }

    for (auto &name : mRenderTargets) {
      auto &image = mCameras.front()->getInternalImage(name);
      auto extent = image.getExtent();
      vk::Format format = image.getFormat();
      vk::DeviceSize imageSize =
          extent.width * extent.height * extent.depth * svulkan2::getFormatSize(format);
      mCudaImageBuffers[name] = svulkan2::core::Buffer::Create(
          *context, imageSize * mCameras.size(),
          vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
          VMA_MEMORY_USAGE_GPU_ONLY, VmaAllocationCreateFlags{}, true);
      CudaArrayHandle array;
      int channels = getFormatChannels(format);
      int itemsize = getFormatChannelSize(format);
      array.shape = {static_cast<int>(mCameras.size()), static_cast<int>(extent.height),
                     static_cast<int>(extent.width)};
      array.strides = {static_cast<int>(itemsize * channels * extent.width * extent.height),
                       static_cast<int>(itemsize * channels * extent.width),
                       static_cast<int>(itemsize * channels)};
      if (channels != 1) {
        array.shape.push_back(channels);
        array.strides.push_back(itemsize);
      }
      array.type = getFormatTypestr(format);
#ifdef SAPIEN_CUDA
      array.ptr = mCudaImageBuffers[name]->getCudaPtr();
      array.cudaId = mCudaImageBuffers[name]->getCudaDeviceId();
#endif
      mCudaImageHandles[name] = array;
    }
  }

#ifdef SAPIEN_CUDA
  // Only cameras configured with pose mode 'cuda' (and no GPU pose batch index) receive
  // a compact group-owned CUDA row [px, py, pz, qw, qx, qy, qz], seeded once from the
  // current CPU global pose; update_render() derives their view matrices from that row.
  // Static cameras keep their snapshot and cpu cameras upload their CPU pose when dirty.
  CudaDeviceScope deviceScope(mDevice->cudaId);
  std::vector<float> seedPoses;
  std::vector<CameraData> rowCameraData;
  for (auto &cam : mCameras) {
    if (cam->getGpuBatchedPoseIndex() >= 0 || cam->getPoseMode() != CameraPoseMode::eCuda) {
      continue;
    }
    Pose pose = cam->getGlobalPose();
    seedPoses.insert(seedPoses.end(),
                     {pose.p.x, pose.p.y, pose.p.z, pose.q.w, pose.q.x, pose.q.y, pose.q.z});
    CameraData data;
    data.buffer = internalGetCameraCudaBuffer(*cam);
    data.localPose = POSE_GL_TO_ROS;
    data.poseIndex = static_cast<int>(mCudaRowCameras.size());
    auto [prevView, prevViewInverse] = internalGetCameraPrevViewOffsets(*cam);
    data.prevViewOffset = prevView;
    data.prevViewInverseOffset = prevViewInverse;
    rowCameraData.push_back(data);
    mCudaRowCameras.push_back(cam);
  }
  if (!mCudaRowCameras.empty()) {
    mCudaRowPoseBuffer = CudaArray({static_cast<int>(mCudaRowCameras.size()), 7}, "f4");
    checkCudaErrors(cudaMemcpy(mCudaRowPoseBuffer.ptr, seedPoses.data(),
                               seedPoses.size() * sizeof(float), cudaMemcpyHostToDevice));
    mCudaRowCameraDataBuffer = CudaArray::FromData(rowCameraData);
  }
#endif

  // Timelines shared with CUDA: copies done (Vulkan -> CUDA) and stream work done before a
  // copy may overwrite the exported images (CUDA -> Vulkan).
  mFrameCounter = 0;
  mConsumerValue = 0;
  createCudaTimelineSemaphore(*context, mSemaphore, mCudaSem);
  createCudaTimelineSemaphore(*context, mConsumerSemaphore, mCudaConsumerSem);

  // Seal pose ownership per configured mode: mounted cameras follow their parent CUDA
  // pose row, cuda cameras their group-owned row, static cameras their snapshot, and
  // cpu cameras keep a CPU-authoritative pose with dirty uploads at update_render().
  for (auto &cam : mCameras) {
    cam->internalSealGpuOwnership(this);
  }
  // gpu_init() uploaded the full CPU frame state; record the covered versions.
  mUploadedStateVersions.clear();
  for (auto &cam : mCameras) {
    mUploadedStateVersions.push_back(cam->getCameraStateVersion());
  }
  // No frame has rendered the gpu_init() snapshot, so it must never be a frame's predecessor. The
  // first matrix update after this takes the pose it computes as this node's previous pose too, so
  // the settle upload at the next update_render() (internalUploadDirtyCameraState) writes
  // prev = view even for a camera that moved since gpu_init(). Cameras without prev slots (raster
  // buffers, batched rows) have no history, and GPU-posed cameras have no CPU-uploaded view: the
  // pose kernel seeds those on its first run after gpu_init() and rolls prev from then on.
  for (auto &cam : mCameras) {
    bool gpuDriven =
        cam->getGpuBatchedPoseIndex() >= 0 || cam->getPoseMode() == CameraPoseMode::eCuda;
    if (!gpuDriven && internalGetCameraPrevViewOffsets(*cam).first >= 0) {
      cam->getInternalCamera().initializeWorldModelMatrixOnNextUpdate();
    }
  }
  // Cameras whose matrices come from the CPU upload once more at the next update_render(), so
  // their first rendered frame is at rest.
  mPendingMotionSettle.clear();
  for (auto &cam : mCameras) {
    mPendingMotionSettle.push_back(cam->getPoseMode() != CameraPoseMode::eCuda &&
                                   internalGetCameraPrevViewOffsets(*cam).first >= 0);
  }
  mGpuInitialized = true;
}

void BatchedCamera::recordCopyCommands() {
  mRecordedCopyImages.clear();
  mCommandBuffer->reset();
  mCommandBuffer->begin(vk::CommandBufferBeginInfo());
  for (uint32_t i = 0; i < mCameras.size(); ++i) {
    auto &cam = mCameras[i];
    for (auto &name : mRenderTargets) {
      auto &image = cam->getInternalImage(name);
      auto extent = image.getExtent();
      vk::DeviceSize imageSize = extent.width * extent.height * extent.depth *
                                 svulkan2::getFormatSize(image.getFormat());
      image.recordCopyToBuffer(mCommandBuffer.get(),
                               cam->getInternalRenderer().getRenderTargetImageLayout(name),
                               mCudaImageBuffers.at(name)->getVulkanBuffer(), i * imageSize,
                               imageSize, {0, 0, 0}, extent, 0);
      mRecordedCopyImages.push_back(image.getVulkanImage());
    }
  }
  mCommandBuffer->end();
}

void BatchedCamera::recordGroupedRasterCommands() {
  mRecordedCopyImages.clear();
  mGroupedShadowScenes.clear();
  mCommandBuffer->reset();
  mCommandBuffer->begin(vk::CommandBufferBeginInfo());
  auto cb = mCommandBuffer.get();

  // 1. Shadow passes: record once per unique scene-owned shadow-map set across the group.
  // If any camera sharing a shadow-map set wants point-cloud shadows, record from such a camera
  // so point shadows are not dropped when a non-point camera appears first in the group.
  std::unordered_map<svulkan2::scene::RasterShadowMaps *, SapienRenderCameraComponent *> shadowOwners;
  std::vector<svulkan2::scene::RasterShadowMaps *> shadowOrder;
  for (auto &cam : mCameras) {
    auto &raster = static_cast<svulkan2::renderer::Renderer &>(cam->getInternalRenderer());
    if (!raster.hasActiveShadows()) {
      continue;
    }
    auto *key = raster.getShadowMaps().get();
    auto [it, inserted] = shadowOwners.try_emplace(key, cam.get());
    if (inserted) {
      shadowOrder.push_back(key);
    } else if (raster.wantsPointShadowPass()) {
      auto &prevRaster = static_cast<svulkan2::renderer::Renderer &>(it->second->getInternalRenderer());
      if (!prevRaster.wantsPointShadowPass()) {
        it->second = cam.get();
      }
    }
  }
  // One barrier before and one after all scenes' shadow passes: the passes carry no dependencies
  // of their own, so the GPU overlaps the passes of different scenes and cascades.
  std::vector<svulkan2::scene::RasterShadowMaps const *> shadowMapsBatch(shadowOrder.begin(),
                                                                         shadowOrder.end());
  svulkan2::renderer::Renderer::RecordShadowMapBarrier(cb, shadowMapsBatch, true);
  for (auto *key : shadowOrder) {
    auto *cam = shadowOwners.at(key);
    auto &raster = static_cast<svulkan2::renderer::Renderer &>(cam->getInternalRenderer());
    auto shadowMaps = raster.getShadowMaps();
    raster.recordShadowsInto(cb);
    mGroupedShadowScenes.push_back(
        {cam->getInternalRenderScene(), std::move(shadowMaps), raster.wantsPointShadowPass()});
  }
  svulkan2::renderer::Renderer::RecordShadowMapBarrier(cb, shadowMapsBatch, false);

  // 2. Per-camera raster passes (and optional post-processing chain).
  for (auto &cam : mCameras) {
    auto &raster = static_cast<svulkan2::renderer::Renderer &>(cam->getInternalRenderer());
    raster.recordRenderPassesInto(cb);
  }

  // 3. Copy only the requested targets into the group's exported CUDA buffers.
  for (uint32_t i = 0; i < mCameras.size(); ++i) {
    auto &cam = mCameras[i];
    for (auto &name : mRenderTargets) {
      auto &image = cam->getInternalImage(name);
      auto extent = image.getExtent();
      vk::DeviceSize imageSize = extent.width * extent.height * extent.depth *
                                 svulkan2::getFormatSize(image.getFormat());
      image.recordCopyToBuffer(cb, cam->getInternalRenderer().getRenderTargetImageLayout(name),
                               mCudaImageBuffers.at(name)->getVulkanBuffer(), i * imageSize,
                               imageSize, {0, 0, 0}, extent, 0);
      mRecordedCopyImages.push_back(image.getVulkanImage());
    }
  }

  mCommandBuffer->end();
  mGroupCommandBufferRecorded = true;
}

void BatchedCamera::internalWaitForRendersIdle() {
  if (!mSemaphore) {
    return;
  }
  auto result = mContext->getDevice().waitSemaphores(
      vk::SemaphoreWaitInfo({}, mSemaphore.get(), mFrameCounter), UINT64_MAX);
  if (result != vk::Result::eSuccess) {
    throw std::runtime_error("failed to wait for camera group renders");
  }
}

bool BatchedCamera::internalHasDirtyCameraState() const {
  for (size_t i = 0; i < mCameras.size(); ++i) {
    if (mPendingMotionSettle.at(i) ||
        mCameras[i]->getCameraStateVersion() != mUploadedStateVersions.at(i)) {
      return true;
    }
  }
  return false;
}

void BatchedCamera::internalUploadDirtyCameraState() {
  for (size_t i = 0; i < mCameras.size(); ++i) {
    auto &cam = mCameras[i];
    uint64_t version = cam->getCameraStateVersion();
    bool dirty = version != mUploadedStateVersions.at(i);
    // A cpu-mode camera's upload sets prev = the pose of the frame before it, so a camera that
    // then stops moving would keep reporting its last motion. Upload once more after the frame
    // that consumed the move: the node's prev has caught up and this upload settles it.
    bool settle = mPendingMotionSettle.at(i);
    if (!dirty && !settle) {
      continue;
    }
    // For GPU-posed RT cameras ('cuda' or 'entity'), upload only projection matrices and size so
    // the GPU-owned viewMatrix / prevViewMatrix used by MotionVector are not overwritten with the
    // stale CPU pose from gpu_init(). Static cameras need the full one-time settling upload:
    // their pose is sealed, and projection-only would leave prevViewMatrix stale forever.
    if (mBatchRenderer) {
      mBatchRenderer->uploadCpuCameraState(*cam);
    } else if (cam->getPoseMode() == CameraPoseMode::eCuda || cam->getGpuBatchedPoseIndex() >= 0) {
      if (auto *rt = dynamic_cast<svulkan2::renderer::RTRenderer *>(&cam->getInternalRenderer())) {
        rt->uploadCpuCameraProjection(cam->getInternalCamera());
      } else {
        cam->getInternalRenderer().uploadCpuCameraState(cam->getInternalCamera());
      }
    } else {
      cam->getInternalRenderer().uploadCpuCameraState(cam->getInternalCamera());
    }
    mUploadedStateVersions.at(i) = version;
    // Only cpu-mode cameras rely on CPU uploads to settle prevViewMatrix; 'cuda' and 'entity'
    // cameras roll prevViewMatrix on the GPU inside update_camera_transforms_kernel().
    mPendingMotionSettle.at(i) =
        dirty && cam->getPoseMode() == CameraPoseMode::eCpu &&
        internalGetCameraPrevViewOffsets(*cam).first >= 0;
  }
}

void *BatchedCamera::internalGetCameraCudaBuffer(SapienRenderCameraComponent &camera) {
  if (mBatchRenderer) {
#ifdef SAPIEN_CUDA
    return mBatchRenderer->getRenderer().getCameraRowCudaPtr(mBatchRenderer->getCameraRow(camera));
#else
    throw std::runtime_error("CUDA-driven camera poses require a CUDA build of SAPIEN");
#endif
  }
  return camera.getCudaBuffer().ptr;
}

std::pair<int, int>
BatchedCamera::internalGetCameraPrevViewOffsets(SapienRenderCameraComponent &camera) {
  // a batched camera row holds only the four matrices a pose kernel rewrites
  if (mBatchRenderer) {
    return {-1, -1};
  }
  if (auto *rt = dynamic_cast<svulkan2::renderer::RTRenderer *>(&camera.getInternalRenderer())) {
    return rt->getCameraPrevViewOffsets();
  }
  // raster camera buffers have no prev slots: float 64 is the camera width
  return {-1, -1};
}

void BatchedCamera::takePicture() {
  auto lock = lockGpuApi();
  checkGpuInitialized();
#ifdef SAPIEN_CUDA
  // The semaphore wait below targets the renderer's device, not the caller's current one.
  CudaDeviceScope deviceScope(mDevice->cudaId);
#endif
  auto context = mContext;

  // make sure previous takePicture has finished
  internalWaitForRendersIdle();

  if (mBatchRenderer) {
    // before the frame counters advance: a throw here leaves no frame unsignalled
    mBatchRenderer->uploadMaterials();
    // One frame for the whole group: refit every environment's acceleration structure and
    // dispatch over every camera in one command buffer, submitted once. The pictures are the
    // exported buffers themselves, so nothing is copied and no per-camera record commands exist.
#ifdef SAPIEN_CUDA
    cudaExternalSemaphoreSignalParams streamDone{};
    streamDone.params.fence.value = ++mConsumerValue;
    checkCudaErrors(
        cudaSignalExternalSemaphoresAsync(&mCudaConsumerSem, &streamDone, 1, mCudaStream));
#endif
    uint64_t nextFrame = mFrameCounter + 1;
    mBatchRenderer->takePicture(mConsumerSemaphore.get(), mConsumerValue, mSemaphore.get(),
                                nextFrame);
    mFrameCounter = nextFrame;
#ifdef SAPIEN_CUDA
    cudaExternalSemaphoreWaitParams copied{};
    copied.params.fence.value = mFrameCounter;
    checkCudaErrors(cudaWaitExternalSemaphoresAsync(&mCudaSem, &copied, 1, mCudaStream));
#endif
    return;
  }

  if (mAllRaster) {
    // Record every scene's shadow pass once, every camera's trimmed raster passes, and the
    // copies into the exported CUDA buffers in one command buffer, submitted once per frame.
    bool needsReRecord = !mGroupCommandBufferRecorded;
    for (auto &cam : mCameras) {
      auto &raster = static_cast<svulkan2::renderer::Renderer &>(cam->getInternalRenderer());
      needsReRecord |= raster.prepareGroupedFrame(cam->getInternalCamera());
    }
    std::vector<vk::Image> currentImages;
    currentImages.reserve(mCameras.size() * mRenderTargets.size());
    for (auto &cam : mCameras) {
      for (auto &name : mRenderTargets) {
        currentImages.push_back(cam->getInternalImage(name).getVulkanImage());
      }
    }
    if (needsReRecord || currentImages != mRecordedCopyImages) {
      recordGroupedRasterCommands();
    }
    // The command buffer stays recorded, but its per-draw instance/custom-data buffers are CPU
    // memory. The previous frame has drained above, so refresh legal metadata edits without
    // touching CUDA-owned transforms or camera buffers.
    for (auto &cam : mCameras) {
      static_cast<svulkan2::renderer::Renderer &>(cam->getInternalRenderer())
          .uploadGroupedInstanceData();
    }
    uint64_t nextFrame = mFrameCounter + 1;
#ifdef SAPIEN_CUDA
    // Waiting on mConsumerSemaphore at eTransfer lets all graphics/compute render passes run
    // immediately while holding the final copies until prior CUDA consumers finish reading.
    cudaExternalSemaphoreSignalParams streamDone{};
    streamDone.params.fence.value = ++mConsumerValue;
    checkCudaErrors(
        cudaSignalExternalSemaphoresAsync(&mCudaConsumerSem, &streamDone, 1, mCudaStream));
    vk::PipelineStageFlags copyStage = vk::PipelineStageFlagBits::eTransfer;
    context->getQueue().submit(mCommandBuffer.get(), mConsumerSemaphore.get(), copyStage,
                               mConsumerValue, mSemaphore.get(), nextFrame, {});
    mFrameCounter = nextFrame;
    cudaExternalSemaphoreWaitParams copied{};
    copied.params.fence.value = mFrameCounter;
    checkCudaErrors(cudaWaitExternalSemaphoresAsync(&mCudaSem, &copied, 1, mCudaStream));
#else
    context->getQueue().submit(mCommandBuffer.get(), {}, {}, {}, mSemaphore.get(), nextFrame,
                               {});
    mFrameCounter = nextFrame;
#endif
    for (auto &entry : mGroupedShadowScenes) {
      entry.shadowMaps->renderedShadowEpoch = entry.scene->getShadowEpoch();
      entry.shadowMaps->renderedWithPointShadow = entry.wantsPointShadow;
      entry.scene->noteRasterShadowsRendered();
    }
    return;
  }

  for (auto &cam : mCameras) {
    cam->getInternalRenderer().render(cam->getInternalCamera(), {}, {}, {}, {});
  }
  // Re-record the copies only when a renderer rebuild replaced the render target images;
  // recorded copy commands against destroyed vk::Image handles silently read reused images.
  std::vector<vk::Image> currentImages;
  for (auto &cam : mCameras) {
    for (auto &name : mRenderTargets) {
      currentImages.push_back(cam->getInternalImage(name).getVulkanImage());
    }
  }
  if (currentImages != mRecordedCopyImages) {
    recordCopyCommands();
  }
  uint64_t nextFrame = mFrameCounter + 1;
#ifdef SAPIEN_CUDA
  // The copy overwrites the exported image buffers. It waits for everything submitted to the
  // group's CUDA stream so far: consumers of the previous frame on that stream and waits added
  // by gpu_wait_for(). Consumers on other streams must be ordered before it that way.
  cudaExternalSemaphoreSignalParams streamDone{};
  streamDone.params.fence.value = ++mConsumerValue;
  checkCudaErrors(
      cudaSignalExternalSemaphoresAsync(&mCudaConsumerSem, &streamDone, 1, mCudaStream));
  vk::PipelineStageFlags copyStage = vk::PipelineStageFlagBits::eTransfer;
  context->getQueue().submit(mCommandBuffer.get(), mConsumerSemaphore.get(), copyStage,
                             mConsumerValue, mSemaphore.get(), nextFrame, {});
  mFrameCounter = nextFrame;
  cudaExternalSemaphoreWaitParams copied{};
  copied.params.fence.value = mFrameCounter;
  checkCudaErrors(cudaWaitExternalSemaphoresAsync(&mCudaSem, &copied, 1, mCudaStream));
#else
  context->getQueue().submit(mCommandBuffer.get(), {}, {}, {}, mSemaphore.get(), nextFrame,
                             {});
  mFrameCounter = nextFrame;
#endif
}

uintptr_t BatchedCamera::getCudaStreamHandle() const {
  return mViewLifecycle->stream.load(std::memory_order_acquire);
}

int BatchedCamera::getCudaDeviceId() const {
  auto lock = lockGpuApi();
  if (mClosed || !mDevice) {
    throw std::runtime_error("the camera group is closed");
  }
  return mDevice->cudaId;
}

CudaArrayHandle BatchedCamera::getCudaPoseHandle() const {
  auto lock = lockGpuApi();
  checkGpuInitialized();
#ifdef SAPIEN_CUDA
  if (mCudaRowCameras.empty()) {
    throw std::runtime_error(
        "this camera group has no cameras with pose mode 'cuda'; configure "
        "RenderCameraGroup.set_pose_mode(camera, 'cuda') before gpu_init()");
  }
  return trackView(CudaArrayHandle{
      .shape = {static_cast<int>(mCudaRowCameras.size()), 7},
      .strides = {28, 4},
      .type = "f4",
      .cudaId = mCudaRowPoseBuffer.cudaId,
      .ptr = mCudaRowPoseBuffer.ptr});
#else
  throw std::runtime_error("sapien is not compiled with CUDA support");
#endif
}

int BatchedCamera::getCudaPoseIndex(
    std::shared_ptr<SapienRenderCameraComponent> const &camera) const {
  auto lock = lockGpuApi();
  checkGpuInitialized();
  for (size_t i = 0; i < mCudaRowCameras.size(); ++i) {
    if (mCudaRowCameras[i] == camera) {
      return static_cast<int>(i);
    }
  }
  if (std::find(mCameras.begin(), mCameras.end(), camera) != mCameras.end()) {
    if (camera->getGpuBatchedPoseIndex() >= 0) {
      throw std::runtime_error("this camera derives its pose from its mounted GPU parent "
                               "body/link; it has no CUDA pose row");
    }
    throw std::runtime_error(
        "this camera has no CUDA pose row: its pose mode is not 'cuda'; configure "
        "RenderCameraGroup.set_pose_mode(camera, 'cuda') before gpu_init()");
  }
  throw std::runtime_error("the camera is not a member of this camera group");
}

void BatchedCamera::setCudaPose(std::shared_ptr<SapienRenderCameraComponent> const &camera,
                                Pose const &pose) {
#ifdef SAPIEN_CUDA
  auto lock = lockGpuApi();
  int row = getCudaPoseIndex(camera);
  CudaDeviceScope deviceScope(mDevice->cudaId);
  float data[7] = {pose.p.x, pose.p.y, pose.p.z, pose.q.w, pose.q.x, pose.q.y, pose.q.z};
  // Keep this synchronous convenience API ordered with prior and subsequent
  // transform kernels on the configured stream. The synchronization also keeps
  // the stack-backed host data alive until the asynchronous copy completes.
  checkCudaErrors(cudaMemcpyAsync(static_cast<float *>(mCudaRowPoseBuffer.ptr) +
                                      static_cast<size_t>(row) * 7,
                                  data, sizeof(data), cudaMemcpyHostToDevice, mCudaStream));
  checkCudaErrors(cudaStreamSynchronize(mCudaStream));
#else
  throw std::runtime_error("sapien is not compiled with CUDA support");
#endif
}

CudaArrayHandle BatchedCamera::getPictureCuda(std::string const &name) {
  auto lock = lockGpuApi();
  checkGpuInitialized();
  if (mBatchRenderer) {
    if (!mBatchRenderer->hasPicture(name)) {
      throw std::runtime_error("Failed to get image with name :" + name +
                               ". Did you forget to specify it in create_camera_group?");
    }
    return trackView(mBatchRenderer->getPicture(name));
  }
  if (!mCudaImageHandles.contains(name)) {
    throw std::runtime_error("Failed to get image with name :" + name +
                             ". Did you forget to specify it in create_camera_group?");
  }
  return trackView(mCudaImageHandles.at(name));
}

CudaArrayHandle BatchedCamera::trackView(CudaArrayHandle handle) const {
  // close() holds the same lock from its view check through the release.
  auto lock = lockGpuApi();
  if (mClosed) {
    throw std::runtime_error("failed to export CUDA view: the camera group is closed");
  }
  handle.viewGuard = std::make_shared<CudaArrayViewGuard>(mViewLifecycle);
  return handle;
}

void BatchedCamera::setCudaStream(CUstream_st *stream) {
  auto lock = lockGpuApi();
  mCudaStream = stream;
  // The group's device, not the engine's default one: groups on other GPUs switch here too.
  mViewLifecycle->switchStream(mDevice ? mDevice->cudaId : -1,
                               reinterpret_cast<uintptr_t>(stream));
}

void BatchedCamera::close() {
  auto lock = lockGpuApi();
  if (mClosed) {
    return;
  }
  if (int64_t views = mViewLifecycle->viewCount(); views != 0) {
    throw std::runtime_error("failed to close RenderCameraGroup: " +
                             std::to_string(views) +
                             " exported CUDA image/pose views are still alive");
  }
  closeImpl();
}

void BatchedCamera::closeImpl() {
  auto lock = lockGpuApi();
  if (mClosed) {
    return;
  }
  if (mGpuInitialized) {
    internalWaitForRendersIdle();
  }
  if (mContext) {
    mContext->waitIdle();
  }
#ifdef SAPIEN_CUDA
  if (mDevice) {
    CudaDeviceScope deviceScope(mDevice->cudaId);
    checkCudaErrors(cudaStreamSynchronize(mCudaStream));
    checkCudaErrors(cudaDeviceSynchronize());
    for (auto *semaphore : {&mCudaSem, &mCudaConsumerSem}) {
      if (*semaphore) {
        cudaDestroyExternalSemaphore(*semaphore);
        *semaphore = nullptr;
      }
    }
  }
#endif
  for (auto &camera : mCameras) {
    camera->internalReleaseGpuOwnership(this);
  }
  for (auto const &scene : mOwnedRenderScenes) {
    scene->releaseExternalTransformOwnership(this);
  }
  // Follow C++ member destruction order: command/synchronization objects may retain
  // references to render images and CUDA row buffers, so destroy them first.
  mSemaphore.reset();
  mConsumerSemaphore.reset();
  mCommandBuffer.reset();
  mCommandPool.reset();
  mRecordedCopyImages.clear();
  mGroupedShadowScenes.clear();
  mGroupCommandBufferRecorded = false;
  mAllRaster = false;
  mUploadedStateVersions.clear();
  mCudaRowCameraDataBuffer = CudaArray{};
  mCudaRowPoseBuffer = CudaArray{};
  mOwnedRenderScenes.clear();
  mCudaRowCameras.clear();
  mCameras.clear();
  mCudaImageHandles.clear();
  mCudaImageBuffers.clear();
  mGpuInitialized = false;
  mClosed = true;
  mContext.reset();
  mDevice.reset();
  mEngine.reset();
}

void BatchedCamera::closeNoThrow() {
  try {
    close();
    return;
  } catch (std::exception const &e) {
    logger::error("failed to close RenderCameraGroup during destruction: {}", e.what());
  } catch (...) {
    logger::error("failed to close RenderCameraGroup during destruction");
  }
  try {
    closeImpl();
  } catch (...) {
    logger::error("RenderCameraGroup forced destructor cleanup failed");
  }
}

BatchedCamera::~BatchedCamera() { closeNoThrow(); }

void BatchedRenderSystem::resolveDevice(
    std::vector<std::shared_ptr<SapienRendererSystem>> const &systems) {
  mDevice.reset();
  mContext.reset();
  for (auto const &system : systems) {
    if (!system) {
      continue;
    }
    if (system->isClosed()) {
      throw std::runtime_error(
          "failed to create render system group: a render system is already closed");
    }
    if (!mContext) {
      mContext = system->getContext();
      mDevice = system->getDevice();
      continue;
    }
    if (system->getContext() != mContext) {
      throw std::runtime_error(
          "failed to create render system group: every render system must share one device, got "
          "\"" +
          mDevice->getAlias() + "\" and \"" + system->getDevice()->getAlias() + "\"");
    }
  }
  if (!mContext) {
    throw std::runtime_error("systems must not be empty");
  }
}

BatchedRenderSystem::BatchedRenderSystem(
    std::vector<std::shared_ptr<SapienRendererSystem>> systems)
    : mEngine(SapienRenderEngine::Get()) {
  resolveDevice(systems);
  mSystems = RenderSceneResolver::resolve(mContext, systems, {});
}

BatchedRenderSystem::BatchedRenderSystem(
    std::vector<std::shared_ptr<SapienRendererSystem>> systems,
    std::shared_ptr<svulkan2::scene::Scene> renderScene,
    std::vector<std::shared_ptr<SapienRenderBodyComponent>> gpuSourcedBodies)
    : mEngine(SapienRenderEngine::Get()), mFixedRenderScene(renderScene),
      mAutoBindPhysxGpuPoses(false), mFixedGpuSourcedBodies(gpuSourcedBodies) {
  if (!mFixedRenderScene) {
    throw std::runtime_error("render scene must not be null");
  }
  resolveDevice(systems);
  if (mFixedRenderScene->getContext() != mContext) {
    throw std::runtime_error(
        "failed to create render system group: the output render scene belongs to another device "
        "than its render systems");
  }
  mSystems = RenderSceneResolver::resolve(mContext, systems, {});
}

void BatchedRenderSystem::init() {
  checkNotClosed();
  for (auto const &body : mGpuSourcedBodies) {
    body->internalReleaseGpuPoseSource();
  }
  mGpuSourcedBodies.clear();

  std::vector<RenderShapeData> allShapeData;
  std::vector<void *> sceneTransformRefs;

  mTrackedSystems = {};
  mSceneVersions = {};
  mRenderScenes = {};
  mRenderSceneVersions = {};
  mRenderSceneSystems = {};
  mTransformBufferElementByteOffset = 0;
  mMaximumPoseIndex = -1;

  // Camera-selected shared systems need current model matrices and topology tracking just like
  // constructor-provided systems. Keep one ordered list so version checks cover the final output.
  std::unordered_set<SapienRendererSystem *> steppedSystems;
  auto stepAndTrack = [&](std::shared_ptr<SapienRendererSystem> const &system) {
    if (!steppedSystems.insert(system.get()).second) {
      return;
    }
    system->step();
    mTrackedSystems.push_back(system);
    mSceneVersions.push_back(system->getScene()->getVersion());
  };
  for (auto const &system : mSystems) {
    stepAndTrack(system);
  }
  for (auto const &selection : mAdditionalRenderSelections) {
    for (auto const &system : selection) {
      stepAndTrack(system);
    }
  }

  if (mFixedRenderScene) {
    mRenderScenes.push_back(mFixedRenderScene);
    mRenderSceneSystems.push_back(mSystems);
  } else {
    for (auto const &system : mSystems) {
      auto resolvedSystems = RenderSceneResolver::resolve(mContext, {system}, mSystems);
      auto renderScene = RenderSceneResolver::build(resolvedSystems);
      mRenderScenes.push_back(renderScene);
      mRenderSceneSystems.push_back(resolvedSystems);
    }
    for (auto const &resolvedSystems : mAdditionalRenderSelections) {
      mRenderScenes.push_back(RenderSceneResolver::build(resolvedSystems));
      mRenderSceneSystems.push_back(resolvedSystems);
    }
  }

  // PhysX GPU assigns sibling body/link pose indices during gpu_init(). Bind every system in
  // the final output selections, including batched-render-shared systems discovered from cameras.
  // Explicit indices for custom pose sources remain unchanged. The Viewer performs a stricter
  // binding against its configured PhysX system before using a fixed output.
  if (mAutoBindPhysxGpuPoses) {
    std::unordered_set<SapienRendererSystem *> boundSystems;
    for (auto const &selection : mRenderSceneSystems) {
      for (auto const &system : selection) {
        if (!boundSystems.insert(system.get()).second) {
          continue;
        }
        for (auto const &body : system->getRenderBodyComponents()) {
          auto entity = body->getEntity();
          int poseIndex = -1;
          if (auto rigid = entity->getComponent<physx::PhysxRigidDynamicComponent>();
              rigid && rigid->isUsingDirectGPUAPI()) {
            poseIndex = rigid->getGpuPoseIndex();
          } else if (auto link = entity->getComponent<physx::PhysxArticulationLinkComponent>();
                     link && link->isUsingDirectGPUAPI()) {
            poseIndex = link->getGpuPoseIndex();
          }
          if (poseIndex < 0) {
            continue;
          }
          for (auto const &shape : body->getRenderShapes()) {
            if (shape->getGpuBatchedPoseIndex() < 0) {
              shape->setGpuBatchedPoseIndex(poseIndex);
            }
          }
        }
      }
    }
  }

  std::unordered_set<SapienRenderBodyComponent *> fixedGpuSourcedBodySet;
  for (auto const &body : mFixedGpuSourcedBodies) {
    fixedGpuSourcedBodySet.insert(body.get());
  }
  std::unordered_set<SapienRenderBodyComponent *> gpuSourcedBodySet;
  auto appendSystemShapeData = [&](std::shared_ptr<SapienRendererSystem> const &shapeSystem,
                                   uint32_t renderSceneIndex,
                                   std::shared_ptr<svulkan2::scene::Scene> const &renderScene) {
    renderScene->prepareObjectTransformBuffer();
    for (auto &body : shapeSystem->getRenderBodyComponents()) {
      if (mFixedRenderScene && !fixedGpuSourcedBodySet.contains(body.get())) {
        continue;
      }
      for (auto &shape : body->getRenderShapes()) {
        int poseIndex = shape->getGpuBatchedPoseIndex();

        if (poseIndex < 0) {
          continue;
        }

        mMaximumPoseIndex = std::max(mMaximumPoseIndex, poseIndex);
        if (gpuSourcedBodySet.insert(body.get()).second) {
          body->internalAcquireGpuPoseSource();
          mGpuSourcedBodies.push_back(body);
        }
        Pose localPose = shape->getLocalPose();
        Vec3 scale = shape->getGpuScale();
        int transformIndex = shape->getInternalGpuTransformIndex(*renderScene);

        static_assert(sizeof(RenderShapeData) == 4 * 13);
        RenderShapeData data;
        data.localPose = localPose;
        data.scale = scale;

        data.poseIndex = poseIndex;
        data.sceneIndex = renderSceneIndex;
        data.transformIndex = transformIndex;

        allShapeData.push_back(data);
      }
    }
  };

  for (uint32_t sceneIndex = 0; sceneIndex < mRenderScenes.size(); ++sceneIndex) {
    auto renderScene = mRenderScenes[sceneIndex];
    auto transformArray = getTransformCudaArray(renderScene);
    sceneTransformRefs.push_back(transformArray.ptr);

    // Seed every CPU-owned transform (static bodies, ground planes) once per render scene.
    // A scene already leased by another camera group retains its existing static seed and
    // CUDA-authored rows; initializing an additional group must not overwrite either.
    if (!renderScene->hasExternalTransformOwnership()) {
      renderScene->uploadObjectTransforms();
    }

    if (mTransformBufferElementByteOffset == 0) {
      mTransformBufferElementByteOffset = transformArray.strides.at(0);
      if (mTransformBufferElementByteOffset % 4 != 0) {
        throw std::runtime_error("corrupted transform array buffer");
      }
    } else if (mTransformBufferElementByteOffset != transformArray.strides.at(0)) {
      throw std::runtime_error("corrupted transform array buffer");
    }

    for (auto const &system : mRenderSceneSystems[sceneIndex]) {
      appendSystemShapeData(system, sceneIndex, renderScene);
    }
  }
  mShapeCount = allShapeData.size();

#ifdef SAPIEN_CUDA
  mCudaShapeDataBuffer = CudaArray::FromData(allShapeData);
  mCudaSceneTransformRefBuffer = CudaArray::FromData(sceneTransformRefs);
  mCudaRTInstanceRefBuffer =
      CudaArray::FromData(std::vector<void *>(mRenderScenes.size(), nullptr));
  mRTSceneEnabled.assign(mRenderScenes.size(), false);
  for (auto const &scene : mRenderScenes) {
    mRenderSceneVersions.push_back(scene->getVersion());
  }
#endif

  if (!mSem) {
    createCudaTimelineSemaphore(*mContext, mSem, mCudaSem);
  }
}

void BatchedRenderSystem::setPoseSource(CudaArrayHandle const &poses) {
  std::lock_guard lock(*mApiMutex);
  checkNotClosed();
  if (mGpuInitialized) {
    throw std::runtime_error(
        "failed to set CUDA poses: the render system group is already initialized");
  }
  poses.checkShape({-1, -1});
  if (typestrCode(poses.type) != 'f' || typestrBytes(poses.type) != sizeof(float)) {
    throw std::runtime_error("pose buffer must be a CUDA float32 array");
  }
  if (poses.shape.at(1) < 7) {
    throw std::runtime_error("pose buffer must have at least 7 channels per row");
  }
  poses.checkCongiguous();
  poses.checkStride({-1, sizeof(float)});
  if (mMaximumPoseIndex >= poses.shape.at(0)) {
    throw std::runtime_error("GPU pose batch index is outside the pose buffer");
  }

  mCudaPoseHandle = poses;
}

bool BatchedRenderSystem::collectCameraRenderSelections() {
  bool rebuildRenderScenes = false;
  for (auto const &batch : mCameraBatches) {
    for (auto const &camera : batch->getCameras()) {
      // Resolve against every live render system so batched-render-shared scenes
      // (for example shared ground/terrain) join the camera's output render scene.
      auto resolvedSystems = camera->internalResolveRenderSystems(
          SapienRenderEngine::Get()->getRenderSystems(mContext));
      bool exists = std::find(mRenderSceneSystems.begin(), mRenderSceneSystems.end(),
                              resolvedSystems) != mRenderSceneSystems.end();
      exists |= std::find(mAdditionalRenderSelections.begin(), mAdditionalRenderSelections.end(),
                          resolvedSystems) != mAdditionalRenderSelections.end();
      if (!exists) {
        mAdditionalRenderSelections.push_back(resolvedSystems);
        rebuildRenderScenes = true;
      }
    }
  }
  return rebuildRenderScenes;
}

void BatchedRenderSystem::assignCameraRenderScenes() {
  for (auto const &batch : mCameraBatches) {
    for (auto const &camera : batch->getCameras()) {
      auto resolvedSystems = camera->internalResolveRenderSystems(
          SapienRenderEngine::Get()->getRenderSystems(mContext));
      auto it = std::find(mRenderSceneSystems.begin(), mRenderSceneSystems.end(), resolvedSystems);
      if (it == mRenderSceneSystems.end()) {
        throw std::runtime_error("failed to resolve camera output render scene");
      }
      camera->internalSetRenderScene(
          mRenderScenes.at(std::distance(mRenderSceneSystems.begin(), it)), resolvedSystems);
    }
  }
}

std::shared_ptr<BatchedCamera> BatchedRenderSystem::createCameraBatch(
    std::vector<std::shared_ptr<SapienRenderCameraComponent>> cameras,
    std::vector<std::string> renderTargets) {
  std::lock_guard lock(*mApiMutex);
  checkNotClosed();
  if (mGpuInitialized) {
    throw std::runtime_error(
        "failed to create camera group: the render system group is already initialized; create "
        "all camera groups before calling gpu_init()");
  }
  // Camera ownership is reserved here, but mounted PhysX bindings are resolved at
  // gpu_init() after all referenced PhysX GPU systems have final pose indices.
  // The camera group copies images and writes pose buffers on the group's device.
  for (auto const &camera : cameras) {
    if (!camera || !camera->getScene()) {
      throw std::runtime_error(
          "failed to create BatchedCamera: some camera is not added to scene");
    }
    auto cameraSystem = camera->getScene()->getSapienRendererSystem();
    if (cameraSystem->getContext() != mContext) {
      throw std::runtime_error("failed to create camera group: a camera renders on device \"" +
                               cameraSystem->getDevice()->getAlias() +
                               "\" but the group renders on device \"" + mDevice->getAlias() +
                               "\"");
    }
  }
  auto cameraBatch = std::make_shared<BatchedCamera>(cameras, renderTargets);
  cameraBatch->mApiMutex = mApiMutex;
  cameraBatch->mDevice = mDevice;
  cameraBatch->mContext = mContext;
  cameraBatch->setCudaStream(mCudaStream);
  mCameraBatches.push_back(cameraBatch);
  return cameraBatch;
}

void BatchedRenderSystem::gpuInit() {
  std::lock_guard lock(*mApiMutex);
  checkNotClosed();
  if (mGpuInitialized) {
    throw std::runtime_error("the render system group is already initialized");
  }

#ifdef SAPIEN_CUDA
  // Covers every upload and camera-batch CUDA op of this initialization.
  CudaDeviceScope deviceScope(mDevice->cudaId);

  // PhysX GPU owns the authoritative body/link pose indices. Every referenced
  // system must be initialized before mounted cameras and render shapes are bound.
  std::unordered_set<physx::PhysxSystemGpu *> validatedSystems;
  auto validatePhysxGpu = [&](std::shared_ptr<Scene> const &scene) {
    auto physxSystem =
        std::dynamic_pointer_cast<physx::PhysxSystemGpu>(scene->getPhysxSystem());
    if (!physxSystem || !validatedSystems.insert(physxSystem.get()).second) {
      return;
    }
    if (!physxSystem->isInitialized()) {
      throw std::runtime_error(
          "failed to initialize render system group: every referenced PhysxGpuSystem must "
          "complete gpu_init() first");
    }
  };
  auto validateRenderSystem = [&](std::shared_ptr<SapienRendererSystem> const &system) {
    for (auto const &body : system->getRenderBodyComponents()) {
      validatePhysxGpu(body->getEntity()->getScene());
    }
  };
  for (auto const &system : mSystems) {
    validateRenderSystem(system);
  }
  // A previous failed attempt may already have discovered camera-selected shared systems.
  for (auto const &selection : mAdditionalRenderSelections) {
    for (auto const &system : selection) {
      validateRenderSystem(system);
    }
  }
  for (auto const &batch : mCameraBatches) {
    for (auto const &camera : batch->getCameras()) {
      validatePhysxGpu(camera->getEntity()->getScene());
    }
  }

  // Resolve mounted-camera bindings only after PhysX assigned final pose indices.
  for (auto const &batch : mCameraBatches) {
    for (auto const &camera : batch->getCameras()) {
      if (camera->getGpuBatchedPoseIndex() >= 0) {
        continue;
      }
      auto entity = camera->getEntity();
      auto gpuSystem = std::dynamic_pointer_cast<physx::PhysxSystemGpu>(
          entity->getScene()->getPhysxSystem());
      if (!gpuSystem) {
        continue;
      }
      int poseIndex = -1;
      bool hasDynamicParent = false;
      if (auto rigid = entity->getComponent<physx::PhysxRigidDynamicComponent>()) {
        poseIndex = rigid->getGpuPoseIndex();
        hasDynamicParent = true;
      } else if (auto link = entity->getComponent<physx::PhysxArticulationLinkComponent>()) {
        poseIndex = link->getGpuPoseIndex();
        hasDynamicParent = true;
      }
      if (hasDynamicParent && poseIndex < 0) {
        throw std::runtime_error(
            "failed to initialize mounted camera: its PhysX GPU parent has no pose index");
      }
      if (poseIndex >= 0) {
        camera->setGpuBatchedPoseIndex(poseIndex);
      }
    }
  }
#endif

  // Resolve the base outputs first, then collect every camera-selected shared system. Newly
  // discovered systems are validated before the final init binds poses or snapshots transforms.
  init();
  bool rebuildRenderScenes = collectCameraRenderSelections();
#ifdef SAPIEN_CUDA
  for (auto const &selection : mAdditionalRenderSelections) {
    for (auto const &system : selection) {
      validateRenderSystem(system);
    }
  }
#endif
  if (rebuildRenderScenes) {
    mContext->waitIdle();
    init();
  }
  assignCameraRenderScenes();

  // Finish deterministic source validation before preparing or sealing any camera.
  for (auto const &batch : mCameraBatches) {
    for (auto const &camera : batch->getCameras()) {
      mMaximumPoseIndex = std::max(mMaximumPoseIndex, camera->getGpuBatchedPoseIndex());
    }
  }
  mRequiresPrimaryPoseSource = mShapeCount > 0 || mMaximumPoseIndex >= 0;
  if (mRequiresPrimaryPoseSource && !mCudaPoseHandle.ptr) {
    throw std::runtime_error(
        "failed to initialize render system group: GPU objects or mounted cameras require "
        "set_cuda_poses() before gpu_init()");
  }
  if (mCudaPoseHandle.ptr) {
    if (mMaximumPoseIndex >= mCudaPoseHandle.shape.at(0)) {
      throw std::runtime_error("GPU pose batch index is outside the pose buffer");
    }
    if (mCudaSceneTransformRefBuffer.cudaId != mCudaPoseHandle.cudaId) {
      throw std::runtime_error(
          "failed to initialize render system group: CUDA pose buffer and renderer are on "
          "different CUDA devices");
    }
  }

#ifdef SAPIEN_CUDA
  // A cpu-mode light's CPU pose is not authoritative when its entity is driven by a
  // PhysX GPU body: reject the configuration instead of rendering a stale light pose.
  // Put such a light on a separate entity and set its pose from downloaded state.
  if (!mFixedRenderScene) {
    for (auto const &selection : mRenderSceneSystems) {
      for (auto const &system : selection) {
        for (auto const &light : system->getLightComponents()) {
          if (light->getPoseMode() != LightPoseMode::eCpu) {
            continue;
          }
          auto entity = light->getEntity();
          if (!entity) {
            continue;
          }
          bool gpuDriven = false;
          if (auto rigid = entity->getComponent<physx::PhysxRigidDynamicComponent>();
              rigid && rigid->isUsingDirectGPUAPI()) {
            gpuDriven = true;
          } else if (auto link = entity->getComponent<physx::PhysxArticulationLinkComponent>();
                     link && link->isUsingDirectGPUAPI()) {
            gpuDriven = true;
          }
          if (gpuDriven) {
            throw std::runtime_error(
                "failed to initialize render system group: a cpu-mode light shares its entity "
                "with a PhysX GPU body, so its CPU pose is not authoritative. Attach the light "
                "to a separate entity and set its pose from downloaded state each frame.");
          }
        }
      }
    }
  }
#endif

  // Prepare per-camera resources, take the CPU snapshots, create image and
  // free-camera pose buffers, and seal camera ownership.
  for (auto &batch : mCameraBatches) {
    batch->internalGpuInit();
  }

  // Consolidated update descriptors for cameras with GPU pose batch indices; free
  // cameras use their per-group registered pose source instead.
  std::vector<CameraData> allCamData;
  mCameraCount = 0;
  for (auto &cb : mCameraBatches) {
    for (auto &cam : cb->getCameras()) {
      int index = cam->getGpuBatchedPoseIndex();
      if (index < 0) {
        continue;
      }
      mMaximumPoseIndex = std::max(mMaximumPoseIndex, index);
      CameraData data;
      data.buffer = cb->internalGetCameraCudaBuffer(*cam);
      auto pose = cam->getLocalPose() * POSE_GL_TO_ROS;
      data.localPose = pose;

      data.poseIndex = index;
      auto [prevView, prevViewInverse] = cb->internalGetCameraPrevViewOffsets(*cam);
      data.prevViewOffset = prevView;
      data.prevViewInverseOffset = prevViewInverse;

      allCamData.push_back(data);
      mCameraCount++;
    }
  }
  mCudaCameraDataBuffer = CudaArray::FromData(allCamData);

  // RT instance buffers exist now if camera resource preparation built a TLAS.
  static_assert(sizeof(vk::AccelerationStructureInstanceKHR) == sizeof(float) * 16);
  std::vector<void *> rtInstanceRefs(mRenderScenes.size(), nullptr);
  mRTSceneEnabled.assign(mRenderScenes.size(), false);
  for (uint32_t i = 0; i < mRenderScenes.size(); ++i) {
    auto tlas = mRenderScenes[i]->getTLAS();
    if (!tlas) {
      continue;
    }
#ifdef SAPIEN_CUDA
    rtInstanceRefs[i] = tlas->getInstanceBuffer().getCudaPtr();
    mRTSceneEnabled[i] = true;
#endif
  }
  mCudaRTInstanceRefBuffer = CudaArray::FromData(rtInstanceRefs);

  // Seed CPU-owned RT instance transforms once. Sealed groups never repeat this per
  // frame; the Viewer's fixed-scene group stays CPU-managed and re-uploads per update.
  for (uint32_t i = 0; i < mRenderScenes.size(); ++i) {
#ifdef SAPIEN_CUDA
    if (mRTSceneEnabled[i]) {
      mRenderScenes[i]->updateRTResources(false);
    }
#endif
  }

  // Seal every shape's pose-source binding. The update descriptors now own the
  // selected row indices until the group is destroyed.
  if (!mFixedRenderScene) {
    std::unordered_set<RenderShape *> sealedShapes;
    for (auto const &selection : mRenderSceneSystems) {
      for (auto const &system : selection) {
        for (auto const &body : system->getRenderBodyComponents()) {
          for (auto const &shape : body->getRenderShapes()) {
            if (sealedShapes.insert(shape.get()).second) {
              shape->internalSealGpuBatchedPoseIndex();
              mSealedShapes.push_back(shape);
            }
          }
        }
      }
    }
  }

  // Seal grouped state: bodies without a CUDA pose source and point clouds become
  // one-time snapshots, every body's draw state (visibility, shading_mode, cast_shadow) is
  // frozen (it is baked into recorded passes, object tables, and acceleration structures),
  // and lights seal their setup-only fields and, in static pose mode, their pose.
  // Color/FOV/shape/shadow-parameter setters stay CPU real-time. The Viewer's fixed-scene
  // group is CPU-managed by design and does not seal.
  if (!mFixedRenderScene) {
    std::unordered_set<SapienRenderBodyComponent *> gpuSourced;
    for (auto const &body : mGpuSourcedBodies) {
      gpuSourced.insert(body.get());
    }
    std::unordered_set<SapienRenderBodyComponent *> sealedBodies;
    std::unordered_set<SapienRenderBodyComponent *> sealedDrawStateBodies;
    std::unordered_set<PointCloudComponent *> sealedPointClouds;
    std::unordered_set<SapienRenderLightComponent *> sealedLights;
    for (auto const &selection : mRenderSceneSystems) {
      for (auto const &system : selection) {
        for (auto const &body : system->getRenderBodyComponents()) {
          if (sealedDrawStateBodies.insert(body.get()).second) {
            body->internalSealGroupState();
            mSealedGroupStateBodies.push_back(body);
          }
          if (!gpuSourced.contains(body.get()) && sealedBodies.insert(body.get()).second) {
            body->internalSealStaticPose();
            mSealedStaticBodies.push_back(body);
          }
        }
        for (auto const &pointCloud : system->getPointCloudComponents()) {
          if (sealedPointClouds.insert(pointCloud.get()).second) {
            pointCloud->internalSealStaticPose();
            mSealedPointClouds.push_back(pointCloud);
          }
        }
        for (auto const &light : system->getLightComponents()) {
          if (sealedLights.insert(light.get()).second) {
            light->internalSealGroupState();
            mSealedLights.push_back(light);
          }
        }
      }
    }
  }

  // gpu_init() uploaded the full CPU frame state; record the covered scene light
  // state versions for dirty tracking at update_render().
  mLightStateVersions.clear();
  for (auto const &selection : mRenderSceneSystems) {
    std::vector<uint64_t> versions;
    versions.reserve(selection.size());
    for (auto const &system : selection) {
      versions.push_back(system->getLightStateVersion());
    }
    mLightStateVersions.push_back(std::move(versions));
  }

  // No frame has rendered yet: whatever the camera buffers hold now (the gpu_init() snapshots)
  // is not a previous frame, so the first pose kernel run seeds both view slots instead of
  // rolling them.
  mSeedCameraPrevView = true;
  mGpuInitialized = true;
}

void BatchedRenderSystem::update() {
  std::lock_guard lock(*mApiMutex);
  checkNotClosed();
  SAPIEN_PROFILE_FUNCTION;
#ifdef SAPIEN_CUDA
  // Allocations, kernels and semaphore operations below (including notifyUpdate) target the
  // renderer's device, not the caller's current one.
  CudaDeviceScope deviceScope(mDevice->cudaId);
#endif
  if (!mGpuInitialized) {
    throw std::runtime_error(
        "failed to update render system group: call gpu_init() after configuring pose sources "
        "and camera groups");
  }
  if (mRequiresPrimaryPoseSource && !mCudaPoseHandle.ptr) {
    throw std::runtime_error("the primary CUDA pose source has not been set");
  }

  // check scene versions
  for (uint32_t i = 0; i < mTrackedSystems.size(); ++i) {
    if (mTrackedSystems.at(i)->getScene()->getVersion() != mSceneVersions.at(i)) {
      throw std::runtime_error("Modifying a scene (add/remove object/camera) is not allowed after "
                               "creating the batched render system.");
    }
  }

  for (uint32_t i = 0; i < mRenderScenes.size(); ++i) {
    if (mRenderScenes[i]->getVersion() != mRenderSceneVersions[i]) {
      throw std::runtime_error(
          "Modifying an output render scene is not allowed after creating the render system "
          "group.");
    }
  }

  if (mCudaPoseHandle.ptr) {
    if (mMaximumPoseIndex >= mCudaPoseHandle.shape.at(0)) {
      throw std::runtime_error("GPU pose batch index is outside the pose buffer");
    }
    if (mCudaSceneTransformRefBuffer.cudaId != mCudaPoseHandle.cudaId) {
      throw std::runtime_error("failed to update render system group: cuda pose buffer (cuda:" +
                               std::to_string(mCudaPoseHandle.cudaId) +
                               ") and the renderer (cuda:" +
                               std::to_string(mCudaSceneTransformRefBuffer.cudaId) +
                               ") are on different cuda devices.");
    }
  }

  // Sealed groups own the per-frame schedule: refresh CPU components (raising on
  // static-pose tampering), then upload any dirty CPU camera or scene/light state
  // before the Vulkan->CUDA handoff below. Steady state performs zero CPU uploads.
  if (!mFixedRenderScene) {
    refreshAndUploadCpuState();
  }

  // An RT renderer may create its TLAS after this transport was initialized (notably the Viewer
  // on its first draw). Bind newly available instance buffers before the next transform update.
  bool refreshRTReferences = false;
  for (uint32_t i = 0; i < mRenderScenes.size(); ++i) {
    refreshRTReferences |= !mRTSceneEnabled[i] && mRenderScenes[i]->getTLAS() != nullptr;
  }
  if (refreshRTReferences) {
    std::vector<void *> rtInstanceRefs(mRenderScenes.size(), nullptr);
    for (uint32_t i = 0; i < mRenderScenes.size(); ++i) {
      auto tlas = mRenderScenes[i]->getTLAS();
      if (!tlas) {
        continue;
      }
#ifdef SAPIEN_CUDA
      rtInstanceRefs[i] = tlas->getInstanceBuffer().getCudaPtr();
      mRTSceneEnabled[i] = true;
#endif
    }
    mCudaRTInstanceRefBuffer = CudaArray::FromData(rtInstanceRefs);
    // seed CPU-owned instance transforms for buffers that just appeared
    for (uint32_t i = 0; i < mRenderScenes.size(); ++i) {
      if (mRTSceneEnabled[i]) {
        mRenderScenes[i]->updateRTResources(false);
      }
    }
  }

  // The Viewer's fixed-scene group is CPU-managed: its CPU-moved helpers (gizmos,
  // axes) re-upload RT instance transforms every update, and the CUDA kernel below
  // remains the final writer for GPU-bound instances. Sealed groups seeded CPU
  // instances once at gpu_init() and never repeat this per frame.
#ifdef SAPIEN_CUDA
  if (mFixedRenderScene && std::any_of(mRTSceneEnabled.begin(), mRTSceneEnabled.end(),
                                       [](bool value) { return value; })) {
    SAPIEN_PROFILE_BLOCK_BEGIN("CPU-owned RT transform update");
    for (uint32_t i = 0; i < mRenderScenes.size(); ++i) {
      if (mRTSceneEnabled[i]) {
        mRenderScenes[i]->updateRTResources(false);
      }
    }
    SAPIEN_PROFILE_BLOCK_END;
  }

  // Order all prior Vulkan queue work (raster and RT renders that may still read the shared
  // object transform, camera, and RT instance buffers, plus the RT resource upload above)
  // before CUDA rewrites those buffers on mCudaStream. Together with notifyUpdate() this forms
  // the bidirectional handoff
  //   prior Vulkan read -> semaphore -> CUDA write -> semaphore -> next Vulkan read.
  // Restricting the first direction to RT scenes let raster renders race the CUDA transform
  // writes and observe torn or stale link poses.
  ++mSemValue;
  mContext->getQueue().submit({}, {}, {}, {}, mSem.get(), mSemValue, {});
  cudaExternalSemaphoreWaitParams waitParams{};
  waitParams.flags = 0;
  waitParams.params.fence.value = mSemValue;
  checkCudaErrors(cudaWaitExternalSemaphoresAsync(&mCudaSem, &waitParams, 1, mCudaStream));

  SAPIEN_PROFILE_BLOCK_BEGIN("render object and camera transform update");
  int const seedCameraPrevView = mSeedCameraPrevView ? 1 : 0;
  if (mShapeCount > 0) {
    update_object_transforms(
        (float **)mCudaSceneTransformRefBuffer.ptr, (float **)mCudaRTInstanceRefBuffer.ptr,
        mTransformBufferElementByteOffset / 4, (RenderShapeData *)mCudaShapeDataBuffer.ptr,
        (float *)mCudaPoseHandle.ptr, mCudaPoseHandle.shape.at(1), mShapeCount, mCudaStream);
  }

  if (mCameraCount > 0) {
    update_camera_transforms((CameraData *)mCudaCameraDataBuffer.ptr,
                             (float *)mCudaPoseHandle.ptr, mCudaPoseHandle.shape.at(1),
                             mCameraCount, seedCameraPrevView, mCudaStream);
  }

  // cuda-mode cameras read their group-owned world-pose rows
  for (auto &batch : mCameraBatches) {
    if (int rowCameraCount = batch->getCudaRowCameraCount()) {
      update_camera_transforms((CameraData *)batch->getCudaRowCameraDataPtr(),
                               (float *)batch->getCudaRowPosePtr(), 7, rowCameraCount,
                               seedCameraPrevView, mCudaStream);
    }
  }
  // after the first update no buffer holds an unrendered snapshot any more: later kernels roll
  // the view written by the previous frame
  mSeedCameraPrevView = false;
  SAPIEN_PROFILE_BLOCK_END;
#endif

  SAPIEN_PROFILE_BLOCK_BEGIN("RT and shadow render version update");
  for (uint32_t i = 0; i < mRenderScenes.size(); ++i) {
    if (mRTSceneEnabled[i]) {
      mRenderScenes[i]->updateRenderVersion();
    } else if (mShapeCount > 0) {
      mRenderScenes[i]->markShadowsDirty();
    }
  }
  SAPIEN_PROFILE_BLOCK_END;

  // sync with renderer
  SAPIEN_PROFILE_BLOCK_BEGIN("CUDA Vulkan synchronization");
  notifyUpdate();
  // Snapshot PrevTlasInstances in lockstep with update_camera_transforms_kernel() so repeated
  // update_render() calls keep object and camera MotionVector histories on the same step.
  for (uint32_t i = 0; i < mRenderScenes.size(); ++i) {
    if (mRTSceneEnabled[i]) {
      mRenderScenes[i]->submitPrevTLASSnapshot();
    }
  }
  SAPIEN_PROFILE_BLOCK_END;
}

void BatchedRenderSystem::refreshAndUploadCpuState() {
  // 1. CPU component refresh: propagates cpu-mode camera/light poses into the render
  //    scene nodes, raises on static-pose tampering, and folds every change into the
  //    coarse dirty versions consumed below.
  SAPIEN_PROFILE_BLOCK_BEGIN("CPU component refresh");
  for (auto const &system : mTrackedSystems) {
    system->step();
  }
  SAPIEN_PROFILE_BLOCK_END;

  // 2. Dirty CPU uploads. Renders still in flight read the same buffers, so wait for
  //    every camera group's submitted work once before the first host write.
  bool anyCameraDirty = false;
  for (auto const &batch : mCameraBatches) {
    anyCameraDirty |= batch->internalHasDirtyCameraState();
  }
  std::vector<uint32_t> dirtyLightScenes;
  for (uint32_t i = 0; i < mRenderSceneSystems.size(); ++i) {
    auto const &selection = mRenderSceneSystems[i];
    auto &versions = mLightStateVersions.at(i);
    bool dirty = false;
    for (uint32_t j = 0; j < selection.size(); ++j) {
      dirty |= selection[j]->getLightStateVersion() != versions[j];
    }
    if (dirty) {
      dirtyLightScenes.push_back(i);
    }
  }
  if (!anyCameraDirty && dirtyLightScenes.empty()) {
    return;
  }

  for (auto const &batch : mCameraBatches) {
    batch->internalWaitForRendersIdle();
  }

  SAPIEN_PROFILE_BLOCK_BEGIN("dirty CPU state upload");
  if (anyCameraDirty) {
    for (auto const &batch : mCameraBatches) {
      batch->internalUploadDirtyCameraState();
    }
  }

  // Every changed environment's ambient must be in place before any rt_batch renderer uploads:
  // one batched renderer serves every environment of the group and reads the ambient of all
  // render scenes in one upload, so a later scene refreshed after it would keep its old ambient.
  for (uint32_t i : dirtyLightScenes) {
    auto const &selection = mRenderSceneSystems[i];
    auto const &renderScene = mRenderScenes[i];
    renderScene->markShadowsDirty();

    // Multi-system scene groups copy the base system's ambient light at resolution
    // time; refresh it here so post-init ambient changes propagate. The alpha channel
    // encodes the environment-map fallback flag and is setup-only.
    if (selection.size() > 1 && !selection.empty()) {
      auto base = selection.front()->getScene()->getAmbientLight();
      auto current = renderScene->getAmbientLight();
      renderScene->setAmbientLight({base.r, base.g, base.b, current.a});
    }
  }

  std::unordered_set<BatchedCamera *> uploadedBatchRTRenderers;
  for (uint32_t i : dirtyLightScenes) {
    auto const &renderScene = mRenderScenes[i];
    for (auto const &batch : mCameraBatches) {
      if (batch->mBatchRenderer) {
        bool usesScene = false;
        for (auto const &camera : batch->getCameras()) {
          if (camera->getInternalRenderScene() == renderScene) {
            usesScene = true;
            break;
          }
        }
        if (usesScene && uploadedBatchRTRenderers.insert(batch.get()).second) {
          batch->mBatchRenderer->uploadSceneLightState();
        }
        continue;
      }
      for (auto const &camera : batch->getCameras()) {
        if (camera->getInternalRenderScene() != renderScene) {
          continue;
        }
        camera->getInternalRenderer().uploadCpuSceneLightState();
      }
    }

    auto &versions = mLightStateVersions.at(i);
    auto const &selection = mRenderSceneSystems[i];
    for (uint32_t j = 0; j < selection.size(); ++j) {
      versions[j] = selection[j]->getLightStateVersion();
    }
  }
  SAPIEN_PROFILE_BLOCK_END;
}

void BatchedRenderSystem::notifyUpdate() {
#ifdef SAPIEN_CUDA
  cudaExternalSemaphoreSignalParams sigParams{};
  sigParams.flags = 0;
  sigParams.params.fence.value = ++mSemValue;
  checkCudaErrors(
      cudaSignalExternalSemaphoresAsync(&mCudaSem, &sigParams, 1, (cudaStream_t)mCudaStream));
#endif
  vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands;
  mContext->getQueue().submit({}, mSem.get(), stage, mSemValue, {}, {}, {});
}

void BatchedRenderSystem::setCudaStream(uintptr_t stream) {
  std::lock_guard lock(*mApiMutex);
  checkNotClosed();
#ifdef SAPIEN_CUDA
  if (mDevice->cudaId >= 0) {
    checkCudaStreamDevice(mDevice->cudaId, stream, "RenderSystemGroup");
  }
#endif
  mCudaStream = (cudaStream_t)stream;
  for (auto &c : mCameraBatches) {
    c->setCudaStream(mCudaStream);
  }
}

void BatchedRenderSystem::checkNotClosed() const {
  if (mClosed) {
    throw std::runtime_error("failed to use RenderSystemGroup: the group is closed");
  }
}

void BatchedRenderSystem::close() {
  std::lock_guard lock(*mApiMutex);
  if (mClosed) {
    return;
  }
  // Camera groups own image/pose views and external semaphores. Closing them first
  // prevents renderer resources from outliving the group they were created from.
  for (auto const &batch : mCameraBatches) {
    batch->close();
  }
  closeImpl();
}

void BatchedRenderSystem::closeImpl() {
  std::lock_guard lock(*mApiMutex);
  if (mClosed) {
    return;
  }
  if (mContext) {
    mContext->waitIdle();
  }
#ifdef SAPIEN_CUDA
  // A renderer CUDA cannot see (e.g. hidden by CUDA_VISIBLE_DEVICES) never ran CUDA work for
  // this group, since gpu_init() needs a CUDA render device, so there is nothing to wait for.
  if (int cudaId = mDevice->cudaId; cudaId >= 0) {
    CudaDeviceScope deviceScope(cudaId);
    checkCudaErrors(cudaStreamSynchronize(mCudaStream));
    checkCudaErrors(cudaDeviceSynchronize());
    // inside the scope: on the caller's current device it would create a context there
    if (mCudaSem) {
      cudaDestroyExternalSemaphore(mCudaSem);
      mCudaSem = nullptr;
    }
  }
#endif
  for (auto const &body : mGpuSourcedBodies) {
    body->internalReleaseGpuPoseSource();
  }
  for (auto const &shape : mSealedShapes) {
    shape->internalReleaseGpuBatchedPoseIndexSeal();
  }
  for (auto const &body : mSealedStaticBodies) {
    body->internalReleaseStaticPoseSeal();
  }
  for (auto const &body : mSealedGroupStateBodies) {
    body->internalReleaseGroupStateSeal();
  }
  for (auto const &pointCloud : mSealedPointClouds) {
    pointCloud->internalReleaseStaticPoseSeal();
  }
  for (auto const &light : mSealedLights) {
    light->internalReleaseGroupStateSeal();
  }
  mCameraBatches.clear();
  mGpuSourcedBodies.clear();
  mSealedShapes.clear();
  mSealedStaticBodies.clear();
  mSealedGroupStateBodies.clear();
  mSealedPointClouds.clear();
  mSealedLights.clear();
  mSystems.clear();
  mTrackedSystems.clear();
  mRenderScenes.clear();
  mRenderSceneSystems.clear();
  mAdditionalRenderSelections.clear();
  mFixedGpuSourcedBodies.clear();
  mFixedRenderScene.reset();
  mCudaPoseHandle = {};
  mCudaSceneTransformRefBuffer = CudaArray{};
  mCudaRTInstanceRefBuffer = CudaArray{};
  mCudaShapeDataBuffer = CudaArray{};
  mCudaCameraDataBuffer = CudaArray{};
  mSem.reset();
  mGpuInitialized = false;
  mClosed = true;
  mContext.reset();
  mDevice.reset();
  mEngine.reset();
}

void BatchedRenderSystem::closeNoThrow() {
  try {
    close();
    return;
  } catch (std::exception const &e) {
    logger::error("failed to close RenderSystemGroup during destruction: {}", e.what());
  } catch (...) {
    logger::error("failed to close RenderSystemGroup during destruction");
  }
  for (auto const &batch : mCameraBatches) {
    batch->closeNoThrow();
  }
  try {
    closeImpl();
  } catch (...) {
    logger::error("RenderSystemGroup forced destructor cleanup failed");
  }
}

BatchedRenderSystem::~BatchedRenderSystem() { closeNoThrow(); }

} // namespace sapien_renderer
} // namespace sapien
