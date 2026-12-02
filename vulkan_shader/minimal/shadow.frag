#version 450
#extension GL_EXT_nonuniform_qualifier : enable

#define SET_NUM 1
#include "../common/scene.glsl"
#undef SET_NUM

layout(location = 0) in vec2 inUV;

void main() {
  // The shadow map stores only depth, so this stage can only cut a fragment out, not vary its
  // depth: it alpha-tests coverage, the usual approximation of a translucent shadow.
  float texelAlpha = 1.0;
  if (material.baseColorTexture >= 0) {
    texelAlpha = texture(textures[nonuniformEXT(material.baseColorTexture)],
                         materialUV(material.textureTransforms[0], inUV)).a;
  }
  if (!materialCoversOpaquePass(material, texelAlpha)) {
    discard;
  }
}
