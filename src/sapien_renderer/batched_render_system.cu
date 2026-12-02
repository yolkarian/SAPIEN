#include "./batched_render_system.cuh"
#include "sapien/math/pose.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cstdio>

namespace sapien {
namespace sapien_renderer {

namespace {
inline CUDA_CALLABLE void PoseToMatrix(float *result, Pose const &pose, Vec3 const &scale) {
  Vec3 c0 = pose.q.rotate(Vec3(1, 0, 0));
  Vec3 c1 = pose.q.rotate(Vec3(0, 1, 0));
  Vec3 c2 = pose.q.rotate(Vec3(0, 0, 1));

  result[0] = c0.x * scale.x;
  result[1] = c0.y * scale.x;
  result[2] = c0.z * scale.x;
  result[3] = 0.f;

  result[4] = c1.x * scale.y;
  result[5] = c1.y * scale.y;
  result[6] = c1.z * scale.y;
  result[7] = 0.f;

  result[8] = c2.x * scale.z;
  result[9] = c2.y * scale.z;
  result[10] = c2.z * scale.z;
  result[11] = 0.f;

  result[12] = pose.p.x;
  result[13] = pose.p.y;
  result[14] = pose.p.z;
  result[15] = 1.f;
}

inline CUDA_CALLABLE void PoseToRTInstance(float *result, Pose const &pose, Vec3 const &scale) {
  Vec3 c0 = pose.q.rotate(Vec3(1, 0, 0));
  Vec3 c1 = pose.q.rotate(Vec3(0, 1, 0));
  Vec3 c2 = pose.q.rotate(Vec3(0, 0, 1));

  // VkTransformMatrixKHR is a row-major 3x4 affine transform.
  result[0] = c0.x * scale.x;
  result[1] = c1.x * scale.y;
  result[2] = c2.x * scale.z;
  result[3] = pose.p.x;

  result[4] = c0.y * scale.x;
  result[5] = c1.y * scale.y;
  result[6] = c2.y * scale.z;
  result[7] = pose.p.y;

  result[8] = c0.z * scale.x;
  result[9] = c1.z * scale.y;
  result[10] = c2.z * scale.z;
  result[11] = pose.p.z;
}
} // namespace

__global__ void update_object_transforms_kernel(
    float *__restrict__ *__restrict__ scene_transform_buffers, // output buffers
    float *__restrict__ *__restrict__ rt_instance_buffers, int transform_stride,
    RenderShapeData *__restrict__ shapes,
    float *__restrict__ poses, // parent pose array
    int pose_stride, int count) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= count) {
    return;
  }

  RenderShapeData shape = shapes[g];

  Vec3 scale = shape.scale;
  Pose pose_s2b = shape.localPose;

  int pose_index = shape.poseIndex;
  Pose pose_b2w =
      Pose(Vec3(poses[pose_stride * pose_index], poses[pose_stride * pose_index + 1],
                poses[pose_stride * pose_index + 2]),
           Quat(poses[pose_stride * pose_index + 3], poses[pose_stride * pose_index + 4],
                poses[pose_stride * pose_index + 5], poses[pose_stride * pose_index + 6]));
  Pose p = pose_b2w * pose_s2b;

  int scene_index = shape.sceneIndex;
  int transform_index = shape.transformIndex;

  PoseToMatrix(scene_transform_buffers[scene_index] + transform_index * transform_stride, p, scale);

  float *rt_instances = rt_instance_buffers[scene_index];
  if (rt_instances) {
    constexpr int RT_INSTANCE_STRIDE = 16;
    PoseToRTInstance(rt_instances + transform_index * RT_INSTANCE_STRIDE, p, scale);
  }
}

__global__ void update_camera_transforms_kernel(CameraData *cameras, float *poses, int pose_stride,
                                                int count, int seedPrev) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= count) {
    return;
  }
  CameraData camera = cameras[g];
  int pose_index = camera.poseIndex;
  float *buffer = (float *)camera.buffer;

  Pose pose_b2w =
      Pose(Vec3(poses[pose_stride * pose_index], poses[pose_stride * pose_index + 1],
                poses[pose_stride * pose_index + 2]),
           Quat(poses[pose_stride * pose_index + 3], poses[pose_stride * pose_index + 4],
                poses[pose_stride * pose_index + 5], poses[pose_stride * pose_index + 6]));
  Pose pose_c2b = camera.localPose;

  Pose viewInverse = pose_b2w * pose_c2b;

  float view[16];
  float viewInverseMatrix[16];
  PoseToMatrix(view, viewInverse.getInverse(), Vec3(1.f));
  PoseToMatrix(viewInverseMatrix, viewInverse, Vec3(1.f));

  // The shader's MotionVector compares against the transforms of the previous frame, so the
  // slots it reads must hold the view matrices this kernel is about to replace. Raster camera
  // buffers have no such slots: their offset is -1 and these copies are skipped. On the first
  // update after gpu_init() no frame has rendered yet, so the seeding pass writes the matrices
  // computed here into both: the first frame reports no camera motion, later frames the move.
  if (camera.prevViewOffset >= 0) {
    for (int i = 0; i < 16; ++i) {
      buffer[camera.prevViewOffset + i] = seedPrev ? view[i] : buffer[i];
    }
  }
  if (camera.prevViewInverseOffset >= 0) {
    for (int i = 0; i < 16; ++i) {
      buffer[camera.prevViewInverseOffset + i] = seedPrev ? viewInverseMatrix[i] : buffer[32 + i];
    }
  }

  // viewInverse: 32-48, view: 0-16
  for (int i = 0; i < 16; ++i) {
    buffer[32 + i] = viewInverseMatrix[i];
    buffer[i] = view[i];
  }
}

constexpr int BLOCK_SIZE = 128;

void update_object_transforms(float **scene_transform_buffers, float **rt_instance_buffers,
                              int transform_stride, RenderShapeData *render_shapes, float *poses,
                              int pose_stride, int count, CUstream_st *stream) {
  update_object_transforms_kernel<<<(count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0,
                                    (cudaStream_t)stream>>>(
      scene_transform_buffers, rt_instance_buffers, transform_stride, render_shapes, poses,
      pose_stride, count);
}

void update_camera_transforms(CameraData *cameras, float *poses, int pose_stride, int count,
                              int seed_prev, CUstream_st *stream) {
  update_camera_transforms_kernel<<<(count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0,
                                    (cudaStream_t)stream>>>(cameras, poses, pose_stride, count,
                                                            seed_prev);
}

} // namespace sapien_renderer
} // namespace sapien
