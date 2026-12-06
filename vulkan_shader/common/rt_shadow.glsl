#ifndef SAPIEN_RT_SHADOW_GLSL
#define SAPIEN_RT_SHADOW_GLSL

// Shadow rays of the ray tracing pipeline packs (rt, shadow_catcher), traced inline with a ray
// query from the closest-hit shader.
//
// A ray query keeps the caller's state in registers. A pipeline trace from the closest-hit shader
// suspends it instead: the surface being shaded (its OpenPBR material) and the payload go to the
// ray tracing stack and come back for every shadow ray, which cost most of the frame.
//
// The including shader enables GL_EXT_ray_query and declares the ray tracing scene set: tlas,
// objects, geometryInstances, materials, textures, vertices and indices. Defining
// RT_SHADOW_POINT_SETS before the include lets point sets (pointInstances, points) cast shadows;
// without it their candidates are skipped.

vec2 shadowCandidateUV(uint geometryIndex, int primitive, vec2 attribs) {
  uint v0 = indices[nonuniformEXT(geometryIndex)].i[3 * primitive + 0];
  uint v1 = indices[nonuniformEXT(geometryIndex)].i[3 * primitive + 1];
  uint v2 = indices[nonuniformEXT(geometryIndex)].i[3 * primitive + 2];
  Vertex a = vertices[nonuniformEXT(geometryIndex)].v[v0];
  Vertex b = vertices[nonuniformEXT(geometryIndex)].v[v1];
  Vertex c = vertices[nonuniformEXT(geometryIndex)].v[v2];
  float b0 = 1.0 - attribs.x - attribs.y;
  return vec2(a.u, a.v) * b0 + vec2(b.u, b.v) * attribs.x + vec2(c.u, c.v) * attribs.y;
}

/** The light that gets from `origin` along `L` within [tMin, tMax]: 0 behind an opaque
 *  occluder, otherwise the product of what each occluder lets through.
 *
 *  A shadow ray passes the uncovered part of a surface (geometry_opacity, object transparency)
 *  and the covered part's transmission. Light entering a body takes the transmission tint. A
 *  one-sided material is invisible from its back face, as it is to path rays (camera.rahit).
 *  Point sets have no any-hit shader, so a point's sphere blocks. Mesh geometries are built with
 *  NO_DUPLICATE_ANY_HIT_INVOCATION, which also makes a ray query report each candidate once, so
 *  the product is exact. */
vec3 traceShadowTransmittance(vec3 origin, vec3 L, float tMin, float tMax, uint mask) {
  vec3 transmittance = vec3(1.0);
  rayQueryEXT query;
  rayQueryInitializeEXT(query, tlas, gl_RayFlagsTerminateOnFirstHitEXT, mask, origin, tMin, L,
                        tMax);
  while (rayQueryProceedEXT(query)) {
    if (rayQueryGetIntersectionTypeEXT(query, false) ==
        gl_RayQueryCandidateIntersectionAABBEXT) {
#ifdef RT_SHADOW_POINT_SETS
      // point.rint's sphere test, in the object space that shares the world ray's parameter
      int pointSetId = pointInstances[rayQueryGetIntersectionInstanceCustomIndexEXT(query, false)];
      Point point =
          points[nonuniformEXT(pointSetId)].p[rayQueryGetIntersectionPrimitiveIndexEXT(query, false)];
      vec3 oc = rayQueryGetIntersectionObjectRayOriginEXT(query, false) - point.position;
      vec3 direction = rayQueryGetIntersectionObjectRayDirectionEXT(query, false);
      float a = dot(direction, direction);
      float b = 2.0 * dot(oc, direction);
      float c = dot(oc, oc) - point.scale * point.scale;
      float discriminant = b * b - 4.0 * a * c;
      if (discriminant >= 0.0) {
        float t = (-b - sqrt(discriminant)) / (2.0 * a);
        if (t > 0.0 && t >= tMin && t <= tMax) {
          return vec3(0.0);
        }
      }
#endif
      continue;
    }

    Object obj = objects.o[rayQueryGetIntersectionInstanceIdEXT(query, false)];
    if (obj.transparency > 0.99) {
      continue;
    }
    int instanceId = rayQueryGetIntersectionInstanceCustomIndexEXT(query, false) +
                     rayQueryGetIntersectionGeometryIndexEXT(query, false);
    uint geometryIndex = geometryInstances.i[instanceId].geometryIndex;
    Material mat = materials.m[geometryInstances.i[instanceId].materialIndex];
    // Vulkan decides front/back facing in object space, so a negative-determinant instance
    // transform does not flip the winding: the facing alone tells inside from outside.
    bool isInside = !rayQueryGetIntersectionFrontFaceEXT(query, false);
    // a two-sided surface shows both faces, like a thin-walled one
    bool backFaceVisible = mat.thinWalled != 0 || mat.twoSided != 0;

    float texelAlpha = 1.0;
    vec3 baseTint = clamp(mat.baseColor.rgb, 0.0, 1.0);
    float transmissionWeight = mat.transmissionWeight;
    float metallic = mat.metallic;
    if (mat.baseColorTexture >= 0 || mat.transmissionTexture >= 0 || mat.metallicTexture >= 0) {
      vec2 uv = shadowCandidateUV(geometryIndex,
                                  rayQueryGetIntersectionPrimitiveIndexEXT(query, false),
                                  rayQueryGetIntersectionBarycentricsEXT(query, false));
      if (mat.baseColorTexture >= 0) {
        vec4 texel = textureLod(textures[nonuniformEXT(mat.baseColorTexture)],
                                materialUV(mat.textureTransforms[0], uv), 0.0);
        texelAlpha = texel.a;
        baseTint *= clamp(texel.rgb, 0.0, 1.0);
      }
      if (mat.transmissionTexture >= 0) {
        transmissionWeight = textureLod(textures[nonuniformEXT(mat.transmissionTexture)],
                                        materialUV(mat.textureTransforms[5], uv), 0.0).x;
      }
      if (mat.metallicTexture >= 0) {
        metallic = textureLod(textures[nonuniformEXT(mat.metallicTexture)],
                              materialUV(mat.textureTransforms[3], uv), 0.0).x;
      }
    }
    // A one-sided material is invisible from its back face for shadow and path rays alike,
    // whatever the face's coverage: the path ray skips the same face, so a partly covered one
    // must not block light either. Opaque two-sided/thin-walled sheets block from both sides.
    if (isInside && !backFaceVisible && transmissionWeight < 1e-4) {
      continue;
    }
    float coverage =
        materialCoverage(mat, texelAlpha) * (1.0 - clamp(obj.transparency, 0.0, 1.0));
    float transmission = clamp(transmissionWeight, 0.0, 1.0) * (1.0 - clamp(metallic, 0.0, 1.0));
    // Light takes the transmission tint where it enters a body or crosses a thin wall. A
    // two-sided transmissive body is still a body, so leaving it adds no tint: openpbrSurface
    // treats a hit inside a body as interior whatever twoSided says.
    bool tintHere = !isInside || mat.thinWalled != 0;
    vec3 tint = tintHere ? clamp(mat.transmissionColor, 0.0, 1.0) : vec3(1.0);
    if (mat.transmissionTintByBaseColor != 0) {
      tint = tintHere ? baseTint : vec3(1.0);
    }
    transmittance *= mix(vec3(1.0), transmission * tint, coverage);
    if (max(transmittance.x, max(transmittance.y, transmittance.z)) <= 0.0) {
      return vec3(0.0);
    }
  }
  // an opaque geometry is committed without a candidate and ends the query
  if (rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
    return vec3(0.0);
  }
  return transmittance;
}

#endif
