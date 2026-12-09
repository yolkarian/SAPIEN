#version 450
// transparent surfaces stay unshadowed in this pack
#define SAPIEN_NO_TRANSPARENT_SHADOWS 1
#include "../default/gbuffer1_body.glsl"
