#include "sapien/sapien_renderer/light_component.h"
#include "sapien/sapien_renderer/sapien_renderer_system.h"
#include "sapien/scene.h"
#include <svulkan2/scene/light.h>
#include <svulkan2/scene/scene.h>
#include <cmath>

namespace sapien {
namespace sapien_renderer {

void SapienRenderPointLightComponent::onAddToScene(Scene &scene) {
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  mPointLight = &s->addPointLight();
  mPointLight->setColor({mColor.x, mColor.y, mColor.z});
  mPointLight->setRadius(mRadius);
  mPointLight->enableShadow(mShadowEnabled);
  mPointLight->setShadowParameters(mShadowNear, mShadowFar, mShadowMapSize);
  system->registerComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderPointLightComponent::onRemoveFromScene(Scene &scene) {
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  s->removeNode(*mPointLight);
  // The node is destroyed at the next forceRemove(); drop the back-pointer so the
  // real-time color/shadow setters cannot dereference it after removal.
  mPointLight = nullptr;
  system->unregisterComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderDirectionalLightComponent::onAddToScene(Scene &scene) {
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  mDirectionalLight = &s->addDirectionalLight();
  mDirectionalLight->setColor({mColor.x, mColor.y, mColor.z});
  mDirectionalLight->setSoftness(mSoftness);
  mDirectionalLight->enableShadow(mShadowEnabled);
  mDirectionalLight->setShadowParameters(mShadowNear, mShadowFar, mShadowHalfSize, mShadowMapSize);
  mDirectionalLight->setShadowCascadeCount(mShadowCascades);
  system->registerComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderDirectionalLightComponent::onRemoveFromScene(Scene &scene) {
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  s->removeNode(*mDirectionalLight);
  mDirectionalLight = nullptr;
  system->unregisterComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderSpotLightComponent::onAddToScene(Scene &scene) {
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  mSpotLight = &s->addSpotLight();
  mSpotLight->setColor({mColor.x, mColor.y, mColor.z});
  mSpotLight->setRadius(mRadius);
  mSpotLight->enableShadow(mShadowEnabled);
  mSpotLight->setShadowParameters(mShadowNear, mShadowFar, mShadowMapSize);
  mSpotLight->setFovSmall(mFovInner);
  mSpotLight->setFov(mFovOuter);
  system->registerComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderSpotLightComponent::onRemoveFromScene(Scene &scene) {
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  s->removeNode(*mSpotLight);
  mSpotLight = nullptr;
  system->unregisterComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderTexturedLightComponent::onAddToScene(Scene &scene) {
  // Validate before creating the svulkan2 node so a rejected add leaves no scene state.
  if (!mTexture) {
    throw std::runtime_error(
        "failed to add textured light to scene: set its texture before adding it to a scene");
  }
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  mSpotLight = &s->addTexturedLight();
  mSpotLight->setColor({mColor.x, mColor.y, mColor.z});
  mSpotLight->setRadius(mRadius);
  mSpotLight->enableShadow(mShadowEnabled);
  mSpotLight->setShadowParameters(mShadowNear, mShadowFar, mShadowMapSize);
  mSpotLight->setFovSmall(mFovInner);
  mSpotLight->setFov(mFovOuter);
  getLight()->setTexture(mTexture->getTexture());
  system->registerComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderTexturedLightComponent::onRemoveFromScene(Scene &scene) {
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  s->removeNode(*mSpotLight);
  mSpotLight = nullptr;
  system->unregisterComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderParallelogramLightComponent::onAddToScene(Scene &scene) {
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  mParallelogramLight = &s->addParallelogramLight();
  mParallelogramLight->setColor({mColor.x, mColor.y, mColor.z});
  mParallelogramLight->setShape({mHalfWidth, mHalfHeight}, mAngle);
  system->registerComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderParallelogramLightComponent::onRemoveFromScene(Scene &scene) {
  auto system = scene.getSapienRendererSystem();
  auto s = system->getScene();
  s->removeNode(*mParallelogramLight);
  mParallelogramLight = nullptr;
  system->unregisterComponent(
      std::static_pointer_cast<SapienRenderLightComponent>(shared_from_this()));
}

void SapienRenderParallelogramLightComponent::setShape(float halfWidth, float halfHeight,
                                                       float angle) {
  mHalfWidth = halfWidth;
  mHalfHeight = halfHeight;
  mAngle = angle;
  if (mParallelogramLight) {
    mParallelogramLight->setShape({mHalfWidth, mHalfHeight}, mAngle);
  }
  markLightStateDirty();
}

void SapienRenderPointLightComponent::internalUpdate() {
  Pose globalPose = getGlobalPose();
  internalNotePoseUpdate(globalPose);
  if (!mPointLight) {
    return;
  }
  auto pose = globalPose * POSE_GL_TO_ROS;
  mPointLight->setTransform({.position = {pose.p.x, pose.p.y, pose.p.z},
                             .rotation = {pose.q.w, pose.q.x, pose.q.y, pose.q.z}});
}
void SapienRenderDirectionalLightComponent::internalUpdate() {
  Pose globalPose = getGlobalPose();
  internalNotePoseUpdate(globalPose);
  if (!mDirectionalLight) {
    return;
  }
  auto pose = globalPose * POSE_GL_TO_ROS;
  mDirectionalLight->setTransform({.position = {pose.p.x, pose.p.y, pose.p.z},
                                   .rotation = {pose.q.w, pose.q.x, pose.q.y, pose.q.z}});
}
void SapienRenderSpotLightComponent::internalUpdate() {
  Pose globalPose = getGlobalPose();
  internalNotePoseUpdate(globalPose);
  if (!mSpotLight) {
    return;
  }
  auto pose = globalPose * POSE_GL_TO_ROS;
  mSpotLight->setTransform({.position = {pose.p.x, pose.p.y, pose.p.z},
                            .rotation = {pose.q.w, pose.q.x, pose.q.y, pose.q.z}});
}
void SapienRenderTexturedLightComponent::internalUpdate() {
  Pose globalPose = getGlobalPose();
  internalNotePoseUpdate(globalPose);
  if (!mSpotLight) {
    return;
  }
  auto pose = globalPose * POSE_GL_TO_ROS;
  mSpotLight->setTransform({.position = {pose.p.x, pose.p.y, pose.p.z},
                            .rotation = {pose.q.w, pose.q.x, pose.q.y, pose.q.z}});
}
void SapienRenderParallelogramLightComponent::internalUpdate() {
  Pose globalPose = getGlobalPose();
  internalNotePoseUpdate(globalPose);
  if (!mParallelogramLight) {
    return;
  }
  auto pose = globalPose * POSE_GL_TO_ROS;
  mParallelogramLight->setTransform({.position = {pose.p.x, pose.p.y, pose.p.z},
                                     .rotation = {pose.q.w, pose.q.x, pose.q.y, pose.q.z}});
}

void SapienRenderLightComponent::setLocalPose(Pose const &pose) {
  if (mGroupSealCount > 0 && mPoseMode == LightPoseMode::eStatic) {
    throw std::runtime_error(
        "failed to set light local pose: the light pose mode is 'static' (default) and its pose "
        "is a snapshot sealed by a render system group; set pose mode 'cpu' before "
        "RenderSystemGroup.gpu_init() to move it");
  }
  mLocalPose = pose;
  if (auto scene = getScene()) {
    scene->internalMarkPoseChanged(); // the next step must update this component again
  }
}
Pose SapienRenderLightComponent::getLocalPose() const { return mLocalPose; }
Pose SapienRenderLightComponent::getGlobalPose() const { return getPose() * mLocalPose; }

void SapienRenderLightComponent::setPoseMode(LightPoseMode mode) {
  if (mGroupSealCount > 0) {
    throw std::runtime_error(
        "failed to set light pose mode: the mode is sealed by a render system group; configure "
        "it before RenderSystemGroup.gpu_init()");
  }
  mPoseMode = mode;
}

void SapienRenderLightComponent::prepareLightResourceUpdate() {
  if (auto scene = getScene()) {
    // Textures and shadow targets may still be referenced by an earlier capture.
    scene->getSapienRendererSystem()->getContext()->waitIdle();
    scene->getSapienRendererSystem()->getScene()->updateVersion();
  }
}

void SapienRenderLightComponent::setShadowEnabled(bool enabled) {
  checkSetupMutable("set light shadow state");
  if (mShadowEnabled == enabled) {
    return;
  }
  prepareLightResourceUpdate();
  mShadowEnabled = enabled;
  internalApplyShadowEnabled();
  markLightStateDirty();
}

void SapienRenderLightComponent::setShadowMapSize(uint32_t size) {
  checkSetupMutable("set light shadow map size");
  if (mShadowMapSize == size) {
    return;
  }
  prepareLightResourceUpdate();
  mShadowMapSize = size;
  internalApplyShadowParameters();
  markLightStateDirty();
}

void SapienRenderDirectionalLightComponent::setShadowCascades(uint32_t count) {
  checkSetupMutable("set directional light shadow cascades");
  constexpr uint32_t kMaxCascades = svulkan2::scene::DirectionalLight::kMaxShadowCascadeCount;
  if (count < 1 || count > kMaxCascades) {
    throw std::runtime_error("directional light shadow cascades must be from 1 to " +
                             std::to_string(kMaxCascades));
  }
  if (mShadowCascades == count) {
    return;
  }
  prepareLightResourceUpdate();
  mShadowCascades = count;
  internalApplyShadowParameters();
  markLightStateDirty();
}

void SapienRenderTexturedLightComponent::setTexture(
    std::shared_ptr<SapienRenderTexture2D> texture) {
  checkSetupMutable("set textured-light texture");
  if (mSpotLight && !texture) {
    throw std::runtime_error("a textured light in a scene requires a non-null texture");
  }
  if (mTexture == texture) {
    return;
  }
  prepareLightResourceUpdate();
  if (mSpotLight) {
    getLight()->setTexture(texture->getTexture());
  }
  mTexture = std::move(texture);
  markLightStateDirty();
}

void SapienRenderLightComponent::checkSetupMutable(char const *operation) const {
  if (mGroupSealCount > 0) {
    throw std::runtime_error(std::string("failed to ") + operation +
                             ": this is a setup-only light property sealed by a render system "
                             "group; destroy the group before changing it");
  }
}

void SapienRenderLightComponent::internalNotePoseUpdate(Pose const &globalPose) {
  if (mGroupSealCount == 0) {
    return;
  }
  bool poseChanged =
      globalPose.p.x != mLastCpuStatePose.p.x || globalPose.p.y != mLastCpuStatePose.p.y ||
      globalPose.p.z != mLastCpuStatePose.p.z || globalPose.q.w != mLastCpuStatePose.q.w ||
      globalPose.q.x != mLastCpuStatePose.q.x || globalPose.q.y != mLastCpuStatePose.q.y ||
      globalPose.q.z != mLastCpuStatePose.q.z;
  if (!poseChanged) {
    return;
  }
  if (mPoseMode == LightPoseMode::eStatic) {
    throw std::runtime_error(
        "failed to update light: its pose changed after RenderSystemGroup.gpu_init() but the "
        "light pose mode is 'static' (default); set pose mode 'cpu' before gpu_init() to move "
        "it");
  }
  // CPU pose stays authoritative: propagate and mark the scene light state dirty so the
  // owning group re-uploads light state at its next update_render().
  mLastCpuStatePose = globalPose;
  markLightStateDirty();
}

void SapienRenderLightComponent::internalSealGroupState() {
  if (mGroupSealCount++ == 0) {
    mSealedGlobalPose = getGlobalPose();
    mLastCpuStatePose = mSealedGlobalPose;
  }
}

void SapienRenderLightComponent::internalReleaseGroupStateSeal() {
  if (mGroupSealCount == 0) {
    throw std::runtime_error("light group state seal count is already zero");
  }
  --mGroupSealCount;
  if (auto scene = getScene()) {
    scene->internalMarkPoseChanged(); // the next step must update this component again
  }
}

void SapienRenderLightComponent::markLightStateDirty() {
  if (auto scene = getScene()) {
    scene->getSapienRendererSystem()->internalNotifyLightStateChanged();
  }
}

void SapienRenderLightComponent::setColor(Vec3 color) {
  mColor = color;
  markLightStateDirty();
}
void SapienRenderPointLightComponent::setColor(Vec3 color) {
  mColor = color;
  if (mPointLight) {
    mPointLight->setColor({color.x, color.y, color.z});
  }
  markLightStateDirty();
}
void SapienRenderDirectionalLightComponent::setColor(Vec3 color) {
  mColor = color;
  if (mDirectionalLight) {
    mDirectionalLight->setColor({color.x, color.y, color.z});
  }
  markLightStateDirty();
}
void SapienRenderSpotLightComponent::setColor(Vec3 color) {
  mColor = color;
  if (mSpotLight) {
    mSpotLight->setColor({color.x, color.y, color.z});
  }
  markLightStateDirty();
}
void SapienRenderParallelogramLightComponent::setColor(Vec3 color) {
  mColor = color;
  if (mParallelogramLight) {
    mParallelogramLight->setColor({color.x, color.y, color.z});
  }
  markLightStateDirty();
}

void SapienRenderPointLightComponent::internalApplyShadowEnabled() {
  if (mPointLight) {
    mPointLight->enableShadow(mShadowEnabled);
  }
}
void SapienRenderDirectionalLightComponent::internalApplyShadowEnabled() {
  if (mDirectionalLight) {
    mDirectionalLight->enableShadow(mShadowEnabled);
  }
}
void SapienRenderSpotLightComponent::internalApplyShadowEnabled() {
  if (mSpotLight) {
    mSpotLight->enableShadow(mShadowEnabled);
  }
}

void SapienRenderPointLightComponent::setRadius(float radius) {
  // a NaN or infinite radius would turn every `rt` shadow ray toward this light into NaN
  if (!std::isfinite(radius) || radius < 0.f) {
    throw std::runtime_error("point light radius must be finite and non-negative");
  }
  mRadius = radius;
  if (mPointLight) {
    mPointLight->setRadius(radius);
  }
  markLightStateDirty();
}

void SapienRenderDirectionalLightComponent::setSoftness(float softness) {
  if (!std::isfinite(softness) || softness < 0.f) {
    throw std::runtime_error("directional light softness must be finite and non-negative");
  }
  mSoftness = softness;
  if (mDirectionalLight) {
    mDirectionalLight->setSoftness(softness);
  }
  markLightStateDirty();
}

void SapienRenderSpotLightComponent::setRadius(float radius) {
  if (!std::isfinite(radius) || radius < 0.f) {
    throw std::runtime_error("spot light radius must be finite and non-negative");
  }
  mRadius = radius;
  if (mSpotLight) {
    mSpotLight->setRadius(radius);
  }
  markLightStateDirty();
}

void SapienRenderPointLightComponent::internalApplyShadowParameters() {
  if (mPointLight) {
    mPointLight->setShadowParameters(mShadowNear, mShadowFar, mShadowMapSize);
  }
}
void SapienRenderDirectionalLightComponent::internalApplyShadowParameters() {
  if (mDirectionalLight) {
    mDirectionalLight->setShadowParameters(mShadowNear, mShadowFar, mShadowHalfSize,
                                           mShadowMapSize);
    mDirectionalLight->setShadowCascadeCount(mShadowCascades);
  }
}
void SapienRenderSpotLightComponent::internalApplyShadowParameters() {
  if (mSpotLight) {
    mSpotLight->setShadowParameters(mShadowNear, mShadowFar, mShadowMapSize);
  }
}

} // namespace sapien_renderer
} // namespace sapien
