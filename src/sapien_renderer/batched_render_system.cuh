#include "sapien/math/pose.h"

struct CUstream_st;

namespace sapien {
namespace sapien_renderer {

struct RenderShapeData {
  Pose localPose;
  Vec3 scale;
  int poseIndex;
  int sceneIndex;
  int transformIndex;
};

struct CameraData {
  void *buffer;
  Pose localPose;
  int poseIndex;
  // float offsets in `buffer` of the prev view matrix and its inverse: the kernel copies the
  // current view matrices there before overwriting them, so MotionVector sees the previous
  // frame. -1 when the camera buffer layout has no such slots (the raster camera buffer puts
  // width at float 64, so the offset must never be assumed).
  int prevViewOffset;
  int prevViewInverseOffset;
};

/**
 * Update render object transforms from  GPU poses in SAPIEN convention
 * scene_transform_buffers: 2D mat4 arrays representing model matrices of each object
 * rt_instance_buffers: optional VkAccelerationStructureInstanceKHR arrays for ray tracing
 * render_shapes: render shape data corresponding to each RenderShape
 * poses: sapien poses in the format of p(xyz) q(wxyz)
 * pose_stride: number of floats (not bytes!) between consecutive poses
 * count: size of the render_shapes array
 * stream: cuda stream
 * */
void update_object_transforms(float **scene_transform_buffers, float **rt_instance_buffers,
                              int transform_stride, RenderShapeData *render_shapes, float *poses,
                              int pose_stride, int count, CUstream_st *stream);

/** Camera buffer stores the view matrix at float 0 and inverse view matrix at float 32. When
 *  CameraData names prev-slot offsets, the kernel copies the current view matrices into them so
 *  the shader's MotionVector sees the transforms of the previous frame. `seed_prev` (the first
 *  update after gpu_init()) writes the matrices computed by this call into both slots instead,
 *  so the first rendered frame reports no camera motion. */
void update_camera_transforms(CameraData *cameras, float *poses, int pose_stride, int count,
                              int seed_prev, CUstream_st *stream);

} // namespace sapien_renderer
} // namespace sapien
