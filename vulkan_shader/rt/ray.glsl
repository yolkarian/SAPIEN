// The payload of path rays (camera and BSDF continuation). Shadow rays are ray queries traced
// from the closest-hit shaders (common/rt_shadow.glsl) and carry no payload. The payload goes
// through the ray tracing stack on every bounce, so it carries only what the ray generation
// shader needs: the shader that finds a camera sample's visible surface writes the geometric
// AOVs itself (outputs.glsl).
struct Ray {
  vec3 origin;
  vec3 direction;
  vec3 emission;           // self-emission or environment radiance found at this vertex
  vec3 directDiffuse;      // direct lighting at this vertex through the base diffuse lobe
  vec3 directSpecular;     // direct lighting at this vertex through specular, coat and fuzz lobes
  float alpha;
  vec3 attenuation;        // BSDF weight (f cos / pdf) carried into the next segment
  vec3 diffuseAttenuation; // diffuse lobe's share of attenuation
  // 1 when this is the first sample's ray toward its visible surface: the closest-hit or miss
  // shader that ends there writes the geometric AOVs (a pass-through of an uncovered surface
  // leaves that to the next one)
  uint recordAovs;
  uint seed;

  // multiple importance sampling of the next vertex: the solid-angle pdf of the BSDF
  // direction that leads there (negative when light sampling cannot produce that direction),
  // the environment's light-sampling pdf of that direction, and the scattering vertex it left
  // (a pass-through of a transparent object keeps it)
  float bsdfPdf;
  float envLightPdf;
  vec3 scatterOrigin;

  // 1 when the closest hit scattered light, 0 for a miss or for the pass-through of the
  // uncovered part of a surface (geometry_opacity / object transparency). AOV classification
  // counts scattering events, not raw bounces, so that such a pass-through neither advances nor
  // changes the class.
  int scattered;
};
