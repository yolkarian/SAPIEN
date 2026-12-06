#pragma once
#include "node.h"
#include "svulkan2/common/config.h"
#include <vector>

namespace svulkan2 {
namespace scene {

class DirectionalLight : public Node {
  glm::vec3 mColor{0, 0, 0};
  float mSoftness{0};
  bool mCastShadow{};
  float mShadowNear{0};
  float mShadowFar{10};
  float mShadowScaling{10};
  uint32_t mShadowMapSize{2048};
  uint32_t mShadowCascadeCount{kMaxShadowCascadeCount};

public:
  // Concentric shadow map cascades centered on the light frame so multiple cameras sharing a
  // scene share one cascaded shadow map array. The outermost cascade covers [-mShadowScaling,
  // +mShadowScaling], matching the single-map extent. A light with fewer cascades keeps the
  // outermost ones: one cascade is a single map over the whole extent.
  static constexpr uint32_t kMaxShadowCascadeCount = 3;
  static constexpr std::array<float, kMaxShadowCascadeCount> kShadowCascadeScales = {
      0.15f, 0.40f, 1.0f};

  DirectionalLight(std::string const &name = "");
  inline void setColor(glm::vec3 const &color) { mColor = color; }
  inline glm::vec3 getColor() const { return mColor; }
  inline void setSoftness(float softness) { mSoftness = softness; }
  inline float getSoftness() const { return mSoftness; }
  void enableShadow(bool enable);
  inline bool isShadowEnabled() const { return mCastShadow; }
  void setShadowParameters(float near, float far, float scaling, uint32_t size);
  glm::vec3 getDirection() const;
  void setDirection(glm::vec3 const &dir);

  inline float getShadowNear() const { return mShadowNear; }
  inline float getShadowFar() const { return mShadowFar; }
  inline float getShadowScaling() const { return mShadowScaling; }
  inline uint32_t getShadowMapSize() const { return mShadowMapSize; }
  /** Set the number of shadow map cascades, from 1 to kMaxShadowCascadeCount. */
  void setShadowCascadeCount(uint32_t count);
  inline uint32_t getShadowCascadeCount() const { return mShadowCascadeCount; }

  glm::mat4 getShadowProjectionMatrix() const;
  /** Projections of the light's cascades from finest to coarsest; the first
   *  getShadowCascadeCount() entries are valid. */
  std::array<glm::mat4, kMaxShadowCascadeCount> getShadowProjectionMatrices() const;
};

class PointLight : public Node {
  glm::vec3 mColor{0, 0, 0};
  float mRadius{0};
  bool mCastShadow{};
  float mShadowNear{0};
  float mShadowFar{10};
  uint32_t mShadowMapSize{2048};

public:
  static std::array<glm::mat4, 6> getModelMatrices(glm::vec3 const &center);

  PointLight(std::string const &name = "");
  inline void setColor(glm::vec3 const &color) { mColor = color; }
  inline glm::vec3 getColor() const { return mColor; }
  inline void setRadius(float radius) { mRadius = radius; }
  inline float getRadius() const { return mRadius; }
  void enableShadow(bool enable);
  inline bool isShadowEnabled() const { return mCastShadow; }
  void setShadowParameters(float near, float far, uint32_t size);
  glm::mat4 getShadowProjectionMatrix() const;

  inline float getShadowNear() const { return mShadowNear; }
  inline float getShadowFar() const { return mShadowFar; }
  inline uint32_t getShadowMapSize() const { return mShadowMapSize; }
};

class SpotLight : public Node {
  glm::vec3 mColor{0, 0, 0};
  float mRadius{0};
  bool mCastShadow{};
  float mShadowNear{0};
  float mShadowFar{10};
  float mFovSmall = 1.5708;
  float mFov = 1.5708;
  uint32_t mShadowMapSize{2048};

public:
  SpotLight(std::string const &name = "");
  inline void setColor(glm::vec3 const &color) { mColor = color; }
  inline glm::vec3 getColor() const { return mColor; }
  inline void setRadius(float radius) { mRadius = radius; }
  inline float getRadius() const { return mRadius; }
  void enableShadow(bool enable);
  inline bool isShadowEnabled() const { return mCastShadow; }
  void setShadowParameters(float near, float far, uint32_t size);
  void setDirection(glm::vec3 const &dir);
  glm::vec3 getDirection() const;
  void setFov(float fov);
  float getFov() const;

  void setFovSmall(float fov);
  float getFovSmall() const;

  inline float getShadowNear() const { return mShadowNear; }
  inline float getShadowFar() const { return mShadowFar; }
  inline uint32_t getShadowMapSize() const { return mShadowMapSize; }

  glm::mat4 getShadowProjectionMatrix() const;
};

class TexturedLight : public SpotLight {
  std::shared_ptr<resource::SVTexture> mTexture{};

public:
  using SpotLight::SpotLight;
  void setTexture(std::shared_ptr<resource::SVTexture> texture);
  inline std::shared_ptr<resource::SVTexture> getTexture() const { return mTexture; };
};

class ParallelogramLight : public Node {
public:
  ParallelogramLight(std::string const &name = "");
  inline void setColor(glm::vec3 const &color) { mColor = color; }
  inline glm::vec3 getColor() const { return mColor; }

  void setShape(glm::vec2 halfSize, float theta = glm::pi<float>() / 2.f);
  glm::vec2 getHalfSize() const { return mHalfSize; }
  float getAngle() const { return mAngle; }

  // get parallelogram parameters in world space
  glm::vec3 getOrigin() const;
  glm::vec3 getEdgeX() const;
  glm::vec3 getEdgeY() const;

private:
  glm::vec3 mColor{0, 0, 0};

  glm::vec2 mHalfSize = {1.f, 1.f};
  float mAngle = glm::pi<float>() / 2.f;
};

} // namespace scene
} // namespace svulkan2
