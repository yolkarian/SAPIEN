#version 460
#extension GL_EXT_ray_tracing : require

#include "ray.glsl"
#include "push_constant.glsl"

layout(location=0) rayPayloadInEXT Ray ray;

layout(set = 1, binding = 10) uniform samplerCube samplerEnvironment;  // TODO: check this

void main() {
  // `scattered` describes one trace, and the ray generator clears it before every trace, so a
  // miss cannot tell from it whether the path scattered. `depth` is the number of scatters
  // before the trace: the environment is light found after a scatter, never the camera ray's
  // background.
  if (ray.depth > 0) {
    ray.radiance = envmap != 0
                       ? clamp(texture(samplerEnvironment, ray.direction.xzy).rgb, vec3(0.0), vec3(100.0))
                       : ambientLight;
  } else {
    ray.radiance = vec3(0.0);
  }
  ray.albedo = ray.radiance;
  ray.normal = vec3(0.0);
  ray.segmentation = uvec4(0);
  ray.attenuation = vec3(0.0);
  ray.origin = vec3(0.0);
  ray.alpha = 0.0;
  ray.hit = 0;
}
