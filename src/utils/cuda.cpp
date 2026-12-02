#ifdef SAPIEN_CUDA
#include "sapien/utils/cuda.h"

#include "./cuda_lib.h"
#include <cuda.h>
#include <cuda_runtime.h>

namespace sapien {

CudaDeviceScope::CudaDeviceScope(int cudaId) {
  auto &lib = CudaLib::Get();
  CUcontext target = cudaPrimaryContext(cudaId);
  CUcontext current{};
  checkCudaDriverErrors(lib.cuCtxGetCurrent(&current));
  if (current == target) {
    return;
  }
  checkCudaDriverErrors(lib.cuCtxPushCurrent(target));
  mPushed = true;
}

CudaDeviceScope::~CudaDeviceScope() {
  if (mPushed) {
    CUcontext popped{};
    CudaLib::Get().cuCtxPopCurrent(&popped);
  }
}

void CudaEvent::init() {
  checkCudaErrors(cudaGetDevice(&cudaId));
  // Events only order streams; skipping timestamps makes record/wait/query cheapest.
  checkCudaDriverErrors(CudaLib::Get().cuEventCreate(&event, CU_EVENT_DISABLE_TIMING));
}

CudaEvent::CudaEvent(CudaEvent &&other) {
  // copy
  cudaId = other.cudaId;
  event = other.event;

  // destory other
  other.cudaId = -1;
  other.event = nullptr;
}

CudaEvent &CudaEvent::operator=(CudaEvent &&other) {
  // destroy self
  if (event) {
    CudaDeviceScope scope(cudaId);
    checkCudaDriverErrors(CudaLib::Get().cuEventDestroy(event));
  }

  // copy
  cudaId = other.cudaId;
  event = other.event;

  // destroy other
  other.event = nullptr;

  return *this;
}

/** record cuda event on the current cuda runtime device
 *  @param stream cuda stream, must be created from the same cuda runtime device */
void CudaEvent::record(cudaStream_t stream) {
  if (!event) {
    init();
  }
  checkCudaDriverErrors(CudaLib::Get().cuEventRecord(event, stream));
}

void CudaEvent::wait(cudaStream_t stream) const {
  if (!event) {
    // no need to wait if no one records to this event
    return;
  }
  checkCudaDriverErrors(CudaLib::Get().cuStreamWaitEvent(stream, event, 0));
}

void CudaEvent::synchronize() const {
  if (!event) {
    // no need to wait if no one records to this event
    return;
  }
  checkCudaDriverErrors(CudaLib::Get().cuEventSynchronize(event));
}

bool CudaEvent::query() const {
  if (!event) {
    return true;
  }
  CUresult result = CudaLib::Get().cuEventQuery(event);
  if (result == CUDA_ERROR_NOT_READY) {
    return false;
  }
  checkCudaDriverErrors(result);
  return true;
}

CudaEvent::~CudaEvent() {
  if (event) {
    try {
      CudaDeviceScope scope(cudaId);
      CudaLib::Get().cuEventDestroy(event);
    } catch (...) {
    }
  }
}

int getCudaCurrentDevice() {
  int device;
  checkCudaErrors(cudaGetDevice(&device));
  return device;
}

int getCudaPtrDevice(void *ptr) {
  // The driver reads the owning device from the unified address space without a current context.
  // cudaPointerGetAttributes needs one: on a thread that only entered SAPIEN's driver-API scopes
  // it called every pointer unregistered, and entering the current device's primary context for
  // it created and retained cuda:0's context in processes that use another device.
  int device = -1;
  CUresult result = CudaLib::Get().cuPointerGetAttribute(
      &device, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, reinterpret_cast<CUdeviceptr>(ptr));
  if (result == CUDA_ERROR_INVALID_VALUE) {
    throw std::runtime_error("invalid cuda pointer");
  }
  checkCudaDriverErrors(result);
  return device;
}

void cudaStreamWaitStream(int cudaId, uintptr_t consumer, uintptr_t producer) {
  auto legacyAsOne = [](uintptr_t stream) { return stream == 0 ? uintptr_t(1) : stream; };
  if (legacyAsOne(consumer) == legacyAsOne(producer)) {
    return;
  }
  CudaDeviceScope scope(cudaId);
  // A recorded event may be destroyed right away: the driver frees it once it completes.
  CudaEvent produced;
  produced.record(reinterpret_cast<cudaStream_t>(producer));
  produced.wait(reinterpret_cast<cudaStream_t>(consumer));
}

void checkCudaStreamDevice(int cudaId, uintptr_t stream, char const *owner) {
  // SAPIEN kernels and Vulkan/PhysX event waits run in the device's primary context. A stream of
  // another device or context would fault or order work on the wrong GPU. Special handles (0,
  // legacy, per-thread) resolve to the current context, which the scope makes this device's.
  CudaDeviceScope deviceScope(cudaId);
  CUcontext streamContext{};
  checkCudaDriverErrors(
      CudaLib::Get().cuStreamGetCtx(reinterpret_cast<CUstream>(stream), &streamContext));
  if (streamContext != cudaPrimaryContext(cudaId)) {
    std::string device = "cuda:" + std::to_string(cudaId);
    throw std::runtime_error("failed to set CUDA stream: the stream does not belong to " + device +
                             ", the device of this " + owner +
                             ". Create the stream on that device, e.g. "
                             "torch.cuda.Stream(device=\"" +
                             device + "\").");
  }
}

} // namespace sapien
#endif
