// The payload of path rays. Shadow rays are ray queries traced from the closest-hit shader
// (common/rt_shadow.glsl) and carry no payload.
struct Ray {
  vec3 origin;
  vec3 direction;
  vec3 albedo;
  vec3 normal;
  vec3 radiance;
  float alpha;
  vec3 attenuation;
  uvec4 segmentation;
  // Scattering events on this path before the current trace, so a pass-through of the uncovered
  // part of a surface leaves it unchanged. The ray generator sets it before every trace; the
  // closest hit shader uses 0 to recognise the path's first scattering vertex.
  uint depth;
  uint seed;
  // 1 when the closest hit scattered light, 0 for a miss or for the pass-through of the
  // uncovered part of a surface. The ray generator clears it before every trace, so a hit that
  // did not scatter is a pass-through whatever the path did before it.
  int scattered;
  // 1 when the closest hit was a surface, whatever its alpha: the catcher reports 0 alpha on an
  // unshadowed pixel, so the alpha alone cannot say whether the camera ray hit it
  int hit;
};
