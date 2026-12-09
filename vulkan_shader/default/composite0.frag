#version 450

layout (constant_id = 0) const float exposure = 1.0;
// 0: gamma 2.2, 1: sRGB OETF, 2: ACES filmic (default)
layout (constant_id = 1) const int toneMapper = 2;

layout(set = 0, binding = 0) uniform sampler2D samplerLighting;
layout(set = 0, binding = 1) uniform usampler2D samplerSegmentation;
layout(set = 0, binding = 2) uniform sampler2D samplerPositionRaw;

layout(set = 0, binding = 3) uniform sampler2D samplerLineDepth;
layout(set = 0, binding = 4) uniform sampler2D samplerLine;
layout(set = 0, binding = 5) uniform sampler2D samplerPointDepth;
layout(set = 0, binding = 6) uniform sampler2D samplerPoint;
layout(set = 0, binding = 7) uniform sampler2D samplerGbufferDepth;


layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDepthLinear;
layout(location = 2) out vec4 outSegmentationView0;
layout(location = 3) out vec4 outSegmentationView1;
layout(location = 4) out vec4 outPosition;

#define SET_NUM 1
#include "./camera_set.glsl"

#include "../common/tonemapping.glsl"

#include "./segmentation_colors.glsl"


void main() {
  outColor = texture(samplerLighting, inUV);
  outColor.rgb = sapienToneMap(outColor.rgb, exposure, toneMapper);
  outColor = clamp(outColor, vec4(0), vec4(1));

  vec3 position = texture(samplerPositionRaw, inUV).xyz;

  outDepthLinear.x = position.z;

  uvec2 seg = texture(samplerSegmentation, inUV).xy;
  outSegmentationView0 = mix(vec4(0,0,0,1), colors[seg.x % 60], sign(seg.x));
  outSegmentationView1 = mix(vec4(0,0,0,1), colors[seg.y % 60], sign(seg.y));

  float surfaceDepth = texture(samplerGbufferDepth, inUV).x;
  float visibleDepth = surfaceDepth;

  vec4 lineColor = texture(samplerLine, inUV);
  float lineDepth = texture(samplerLineDepth, inUV).x;
  if (lineDepth < visibleDepth) {
    outColor = vec4(mix(outColor.rgb, lineColor.rgb, lineColor.a), 1);
    visibleDepth = lineDepth;
  }

  vec4 pointColor = texture(samplerPoint, inUV);
  float pointDepth = texture(samplerPointDepth, inUV).x;
  if (pointDepth < visibleDepth) {
    outColor = vec4(mix(outColor.rgb, pointColor.rgb, pointColor.a), 1);
  }

  outPosition = vec4(position, surfaceDepth);
}
