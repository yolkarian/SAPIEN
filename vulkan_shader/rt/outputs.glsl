#ifndef SAPIEN_RT_OUTPUTS_GLSL
#define SAPIEN_RT_OUTPUTS_GLSL

// The camera's output images and camera buffer, shared by the ray generation, closest-hit and
// miss shaders: the shader that finds the surface a camera sample sees writes its geometric
// AOVs, so they never travel through the path ray's payload.

layout(set = 0, binding = 0, rgba32f) uniform image2D outHdrColor;
layout(set = 0, binding = 1, rgba32f) uniform image2D outAlbedo;
layout(set = 0, binding = 2, rgba32f) uniform image2D outNormal;
layout(set = 0, binding = 3, rgba32ui) uniform uimage2D outSegmentation;
layout(set = 0, binding = 4, rgba32f) uniform image2D outRadiance;
layout(set = 0, binding = 5, rgba32f) uniform image2D outPosition;
layout(set = 0, binding = 6, r32f) uniform image2D outDepth;
layout(set = 0, binding = 7, rg32f) uniform image2D outMotionVector;
layout(set = 0, binding = 8, rgba32f) uniform image2D outEmission;
layout(set = 0, binding = 9, rgba32f) uniform image2D outDiffuseDirect;
layout(set = 0, binding = 10, rgba32f) uniform image2D outSpecularDirect;
layout(set = 0, binding = 11, rgba32f) uniform image2D outDiffuseIndirect;
layout(set = 0, binding = 12, rgba32f) uniform image2D outSpecularIndirect;

layout(set = 2, binding = 0) uniform CameraBuffer {
  mat4 viewMatrix;
  mat4 projectionMatrix;
  mat4 viewMatrixInverse;
  mat4 projectionMatrixInverse;
  mat4 prevViewMatrix;
  mat4 prevViewMatrixInverse;
  float width;
  float height;
} cameraBuffer;

// Write the geometric AOVs (normal, albedo, segmentation, position, depth, motion) of this
// pixel's first sample: a visible surface at world position `position` (`surface`), or else the
// sky along `direction` (the miss, or a path that ended before reaching a visible surface).
// `prevWorldPos` is the surface point's world position in the previous frame.
void writeGeometricAovs(bool surface, vec3 position, vec3 direction, vec3 normal, vec3 albedo,
                        uvec4 segmentation, vec3 prevWorldPos) {
  ivec2 px = ivec2(gl_LaunchIDEXT.xy);
  imageStore(outNormal, px,
             vec4(surface ? mat3(cameraBuffer.viewMatrix) * normal : vec3(0.0), 1.0));
  imageStore(outAlbedo, px, vec4(albedo, 1.0));
  imageStore(outSegmentation, px, surface ? segmentation : uvec4(0));

  vec4 camPosition = vec4(0.0, 0.0, 0.0, 1.0);
  vec4 ndc = vec4(0.0);
  if (surface) {
    vec4 camPos = cameraBuffer.viewMatrix * vec4(position, 1.0);
    ndc = cameraBuffer.projectionMatrix * camPos;
    camPosition = vec4(camPos.xyz, abs(ndc.w) > 1e-6 ? ndc.z / ndc.w : 1.0);
  }
  imageStore(outPosition, px, camPosition);
  imageStore(outDepth, px, vec4(surface ? max(-camPosition.z, 0.0) : 0.0, 0.0, 0.0, 0.0));

  vec2 motion = vec2(0.0);
  vec4 currClip, prevClip;
  if (surface) {
    currClip = ndc;
    prevClip = cameraBuffer.projectionMatrix *
               (cameraBuffer.prevViewMatrix * vec4(prevWorldPos, 1.0));
  } else {
    currClip = cameraBuffer.projectionMatrix *
               vec4(mat3(cameraBuffer.viewMatrix) * direction, 0.0);
    prevClip = cameraBuffer.projectionMatrix *
               vec4(mat3(cameraBuffer.prevViewMatrix) * direction, 0.0);
  }
  if (currClip.w > 1e-6 && prevClip.w > 1e-6) {
    vec2 currUv = currClip.xy / currClip.w * 0.5 + 0.5;
    vec2 prevUv = prevClip.xy / prevClip.w * 0.5 + 0.5;
    motion = (currUv - prevUv) * vec2(gl_LaunchSizeEXT.xy);
  }
  imageStore(outMotionVector, px, vec4(motion, 0.0, 0.0));
}

#endif
