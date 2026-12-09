#version 450
#extension GL_EXT_nonuniform_qualifier : enable

layout(set = 0, binding = 0) uniform CameraBuffer {
  mat4 viewMatrix;
  mat4 projectionMatrix;
  mat4 viewMatrixInverse;
  mat4 projectionMatrixInverse;
  float width;
  float height;
} cameraBuffer;

#define SET_NUM 1
#include "../common/scene.glsl"
#undef SET_NUM

// declared for the renderer, unused by this unlit pack
layout(set = 2, binding = 0) uniform SceneBuffer {
  vec4 ambientLight;
} sceneBuffer;

layout(location = 0) in vec4 inPosition;
layout(location = 1) in vec2 inUV;
layout(location = 2) in flat uvec4 inSeg;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outPosition;
layout(location = 2) out uvec4 outSegmentation;

void main() {
  outPosition = inPosition;
  outSegmentation = inSeg;
  outColor = material.baseColor;
  float texelAlpha = 1.0;
  if (material.baseColorTexture >= 0) {
    vec4 texel = texture(textures[nonuniformEXT(material.baseColorTexture)],
                         materialUV(material.textureTransforms[0], inUV));
    outColor *= texel;
    texelAlpha = texel.a;
  }
  // this pack's only pass blends: alpha is the material's coverage (OPAQUE 1, MASK 0 or 1, BLEND
  // its alpha), and a fragment that covers nothing must not write depth over what is behind it
  float coverage = materialCoverage(material, texelAlpha);
  if (coverage <= 0.0) {
    discard;
  }
  outColor.a = coverage;
}
