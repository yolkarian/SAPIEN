#pragma once

#include "../component.h"
#include "render_shape.h"
#include "sapien/math/bounding_box.h"
#include "sapien/math/pose.h"
#include <memory>
#include <string>
#include <svulkan2/scene/node.h>
#include <svulkan2/scene/object.h>
#include <svulkan2/scene/scene.h>
#include <vector>

namespace sapien {
class Entity;
namespace sapien_renderer {

class SapienRenderBodyComponent : public Component {
public:
  SapienRenderBodyComponent();

  std::shared_ptr<SapienRenderBodyComponent> attachRenderShape(std::shared_ptr<RenderShape> shape);
  std::vector<std::shared_ptr<RenderShape>> getRenderShapes() const { return mRenderShapes; };

  AABB getGlobalAABBFast() const;
  AABB computeGlobalAABBTight() const;

  void onAddToScene(Scene &scene) override;
  void onRemoveFromScene(Scene &scene) override;

  // called by system to sync pose
  void internalUpdate();
  void internalAcquireGpuPoseSource();
  void internalReleaseGpuPoseSource();

  // Static-snapshot seal: a RenderSystemGroup copied this body's CPU pose into
  // the GPU transform buffer once at gpu_init(); later CPU pose changes would
  // silently diverge from the rendered image and are therefore errors.
  void internalSealStaticPose();
  void internalReleaseStaticPoseSeal();

  // Draw-state seal: a RenderSystemGroup bakes per-body visibility, shading_mode, and
  // cast_shadow into its recorded draws, object tables, and acceleration structures at
  // gpu_init(); changing them afterwards would either be stale or invalidate the group's
  // recorded commands, so the setters raise instead.
  void internalSealGroupState();
  void internalReleaseGroupStateSeal();

  svulkan2::scene::Node *internalGetNode() const { return mNode; }

  void setVisibility(float v);
  float getVisibility() const;

  void setShadingMode(int mode);
  int getShadingMode() const;

  void setCastShadow(bool castShadow);
  bool getCastShadow() const;

  void setProperty(std::string const &name, int value);
  void setProperty(std::string const &name, float value);
  void setProperty(std::string const &name, Vec3 const &value);
  void setTexture(std::string const &name, std::shared_ptr<SapienRenderTexture> texture);
  void setTextureArray(std::string const &name,
                       std::vector<std::shared_ptr<SapienRenderTexture>> textures);

  ~SapienRenderBodyComponent();
  SapienRenderBodyComponent(SapienRenderBodyComponent const &) = delete;
  SapienRenderBodyComponent &operator=(SapienRenderBodyComponent const &) = delete;
  SapienRenderBodyComponent(SapienRenderBodyComponent const &&) = delete;
  SapienRenderBodyComponent &operator=(SapienRenderBodyComponent const &&) = delete;

  void disableRenderId();
  void enableRenderId();
  bool getRenderIdDisabled() const { return mRenderIdDisabled; }

  std::shared_ptr<SapienRenderBodyComponent> clone() const;

private:
  std::vector<std::shared_ptr<RenderShape>> mRenderShapes{};
  svulkan2::scene::Node *mNode{};

  float mVisibility{1.f};
  int mShadingMode{0};
  bool mCastShadow{true};

  bool mRenderIdDisabled{false};
  uint32_t mGpuPoseSourceRefCount{0};
  uint32_t mStaticPoseSealCount{0};
  uint32_t mGroupSealCount{0};
  Pose mSealedStaticPose;
};

} // namespace sapien_renderer
} // namespace sapien
