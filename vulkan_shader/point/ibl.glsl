#ifndef SAPIEN_POINT_IBL_GLSL
#define SAPIEN_POINT_IBL_GLSL

// The point pack samples the environment without the procedural fallback of
// common/environment.glsl, so its deferred and transparent passes share these two helpers.
// The including shader declares the scene set of `scene_set.glsl` (samplerEnvironment,
// samplerBRDFLUT) and `sceneBuffer`.
vec3 diffuseIBL(vec3 albedo, vec3 N) {
  N = N.xzy;
  vec3 color = textureLod(samplerEnvironment, N, 5).rgb;
  return color * albedo;
}

vec3 specularIBL(vec3 fresnel, float roughness, vec3 N, vec3 V) {
  float dotNV = max(dot(N, V), 0);
  vec3 R = 2 * dot(N, V) * N - V;
  R = R.xzy;
  vec3 color = textureLod(samplerEnvironment, R, roughness * 5).rgb;
  vec2 envBRDF = texture(samplerBRDFLUT, vec2(roughness, dotNV)).xy;
  return color * (fresnel * envBRDF.x + envBRDF.y);
}

#endif
