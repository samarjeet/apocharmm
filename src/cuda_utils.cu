// BEGINLICENSE
//
// This file is part of apoCHARMM, which is distributed under the BSD 3-clause
// license, as described in the LICENSE file in the top level directory of this
// project.
//
// Author: Antti-Pekka Hynninen, Samarjeet Prasad, James E. Gonzales II
//
// ENDLICENSE

#ifndef NOCUDAC

#include "cuda_utils.h"

#include "ApoCharmmError.h"
#include "gpu_utils.h"

#include <cuda.h>
#include <sstream>
#include <vector>

[[noreturn]]
void ThrowCudaError(const cudaError_t error, const std::string_view failureKind,
                    const std::string_view expression,
                    const std::string_view sourceFile,
                    const std::string_view sourceFunction,
                    const int sourceLine) {
  std::ostringstream diagnostic;
  diagnostic << failureKind << '\n'
             << "  expression: " << expression << '\n'
             << "  CUDA error name: " << cudaGetErrorName(error) << '\n'
             << "  CUDA error description: " << cudaGetErrorString(error);

  throw ApoCharmmError(ApoCharmmErrorCode::Cuda, diagnostic.str(), sourceFile,
                       sourceFunction, sourceLine);
}

//----------------------------------------------------------------------------------------
//
// Deallocate page-locked host memory
// pp = memory pointer
//
void deallocate_host_T(void **pp) {
  if (*pp != NULL) {
    void *const pointer = *pp;
    *pp = NULL;
    cudaCheck(cudaFreeHost(pointer));
  }
}

void deallocate_host_noexcept_T(void **pp) noexcept {
  if ((pp == NULL) || (*pp == NULL))
    return;

  void *const pointer = *pp;
  *pp = NULL;
  (void)cudaFreeHost(pointer);
}

//----------------------------------------------------------------------------------------
//
// Allocate page-locked host memory
// pp = memory pointer
// len = length of the array
//
void allocate_host_T(void **pp, const int len, const size_t sizeofT) {
  cudaCheck(cudaMallocHost(pp, sizeofT * len));
}

//----------------------------------------------------------------------------------------
//
// Allocate & re-allocate page-locked host memory
// pp = memory pointer
// curlen = current length of the array
// newlen = new required length of the array
// fac = extra space allocation factor: in case of re-allocation new length will
// be fac*newlen
//
void reallocate_host_T(void **pp, int *curlen, const int newlen,
                       const float fac, const size_t sizeofT) {
  if (*pp != NULL && *curlen < newlen) {
    cudaCheck(cudaFreeHost((void *)(*pp)));
    *pp = NULL;
  }

  if (*pp == NULL) {
    if (fac > 1.0f) {
      *curlen = (int)(((double)(newlen)) * (double)fac);
    } else {
      *curlen = newlen;
    }
    allocate_host_T(pp, *curlen, sizeofT);
  }
}

//----------------------------------------------------------------------------------------
//
// Allocate & re-allocate page-locked host memory, preserves content
//
void resize_host_T(void **pp, int *curlen, const int cur_size,
                   const int new_size, const float fac, const size_t sizeofT) {
  char *old = NULL;

  if (*pp != NULL && *curlen < new_size) {
    old = new char[cur_size * sizeofT];
    memcpy(old, *pp, cur_size * sizeofT);
    cudaCheck(cudaFreeHost((void *)(*pp)));
    *pp = NULL;
  }

  if (*pp == NULL) {
    if (fac > 1.0f) {
      *curlen = (int)(((double)(new_size)) * (double)fac);
    } else {
      *curlen = new_size;
    }
    allocate_host_T(pp, *curlen, sizeofT);
    if (old != NULL) {
      memcpy(*pp, old, cur_size * sizeofT);
      delete[] old;
    }
  }
}

//----------------------------------------------------------------------------------------
//
// Deallocate gpu memory
// pp = memory pointer
//
void deallocate_T(void **pp) {
  if (*pp != NULL) {
    void *const pointer = *pp;
    *pp = NULL;
    cudaCheck(cudaFree(pointer));
  }
}

void deallocate_noexcept_T(void **pp) noexcept {
  if ((pp == NULL) || (*pp == NULL))
    return;

  void *const pointer = *pp;
  *pp = NULL;
  (void)cudaFree(pointer);
}

void destroy_cuda_stream_noexcept(cudaStream_t *stream) noexcept {
  if ((stream == nullptr) || (*stream == nullptr))
    return;

  const cudaStream_t stream_to_destroy = *stream;
  *stream = nullptr;
  (void)cudaStreamDestroy(stream_to_destroy);
}

void destroy_cuda_event_noexcept(cudaEvent_t *event) noexcept {
  if ((event == nullptr) || (*event == nullptr))
    return;

  const cudaEvent_t event_to_destroy = *event;
  *event = nullptr;
  (void)cudaEventDestroy(event_to_destroy);
}

void destroy_cuda_texture_object_noexcept(
    cudaTextureObject_t *texture_object) noexcept {
  if ((texture_object == nullptr) || (*texture_object == 0))
    return;

  const cudaTextureObject_t texture_object_to_destroy = *texture_object;
  *texture_object = 0;
  (void)cudaDestroyTextureObject(texture_object_to_destroy);
}

//----------------------------------------------------------------------------------------
//
// Allocate gpu memory
// pp = memory pointer
// len = length of the array
//
void allocate_T(void **pp, const int len, const size_t sizeofT) {
  cudaCheck(cudaMalloc(pp, sizeofT * len));
}

//----------------------------------------------------------------------------------------
//
// Allocate & re-allocate gpu memory
// pp = memory pointer
// curlen = current length of the array
// newlen = new required length of the array
// fac = extra space allocation factor: in case of re-allocation new length will
// be fac*newlen
//
void reallocate_T(void **pp, int *curlen, const int newlen, const float fac,
                  const size_t sizeofT) {
  if (*pp != NULL && *curlen < newlen) {
    cudaCheck(cudaFree((void *)(*pp)));
    *pp = NULL;
  }

  if (*pp == NULL) {
    if (fac > 1.0f) {
      *curlen = (int)(((double)(newlen)) * (double)fac);
    } else {
      *curlen = newlen;
    }
    allocate_T(pp, *curlen, sizeofT);
  }
}

//----------------------------------------------------------------------------------------
//
// Allocate & re-allocate page-locked host memory, preserves content
//
void resize_T(void **pp, int *curlen, const int cur_size, const int new_size,
              const float fac, const size_t sizeofT) {
  void *old = NULL;

  if (*pp != NULL && *curlen < new_size) {
    allocate_T(&old, cur_size, sizeofT);
    copy_DtoD_T(*pp, old, cur_size, sizeofT);
    cudaCheck(cudaDeviceSynchronize()); // Make sure D-D copy is done
    cudaCheck(cudaFree((void *)(*pp)));
    *pp = NULL;
  }

  if (*pp == NULL) {
    if (fac > 1.0f) {
      *curlen = (int)(((double)(new_size)) * (double)fac);
    } else {
      *curlen = new_size;
    }
    allocate_T(pp, *curlen, sizeofT);
    if (old != NULL) {
      copy_DtoD_T(old, *pp, cur_size, sizeofT);
      cudaCheck(cudaDeviceSynchronize()); // Make sure D-D copy is done
      deallocate_T(&old);
    }
  }
}

//----------------------------------------------------------------------------------------
//
// Copies memory Host -> Device
//
void copy_HtoD_async_T(const void *h_array, void *d_array,
                       const std::size_t array_len, cudaStream_t stream,
                       const size_t sizeofT) {
  cudaCheck(cudaMemcpyAsync(d_array, h_array, sizeofT * array_len,
                            cudaMemcpyHostToDevice, stream));
}

void copy_HtoD_T(const void *h_array, void *d_array,
                 const std::size_t array_len, const size_t sizeofT) {
  cudaCheck(cudaMemcpy(d_array, h_array, sizeofT * array_len,
                       cudaMemcpyHostToDevice));
}

//----------------------------------------------------------------------------------------
//
// Copies memory Device -> Host
//
void copy_DtoH_async_T(const void *d_array, void *h_array,
                       const std::size_t array_len, cudaStream_t stream,
                       const size_t sizeofT) {
  cudaCheck(cudaMemcpyAsync(h_array, d_array, sizeofT * array_len,
                            cudaMemcpyDeviceToHost, stream));
}

void copy_DtoH_T(const void *d_array, void *h_array,
                 const std::size_t array_len, const size_t sizeofT) {
  cudaCheck(cudaMemcpy(h_array, d_array, sizeofT * array_len,
                       cudaMemcpyDeviceToHost));
}

//----------------------------------------------------------------------------------------
//
// Copies memory Device -> Device
//
void copy_DtoD_async_T(const void *d_src, void *d_dst,
                       const std::size_t array_len, cudaStream_t stream,
                       const size_t sizeofT) {
  cudaCheck(cudaMemcpyAsync(d_dst, d_src, sizeofT * array_len,
                            cudaMemcpyDeviceToDevice, stream));
}

void copy_DtoD_T(const void *d_src, void *d_dst, const std::size_t array_len,
                 const size_t sizeofT) {
  cudaCheck(
      cudaMemcpy(d_dst, d_src, sizeofT * array_len, cudaMemcpyDeviceToDevice));
}

//----------------------------------------------------------------------------------------

void clear_gpu_array_async_T(void *data, const std::size_t ndata,
                             cudaStream_t stream, const size_t sizeofT) {
  cudaCheck(cudaMemsetAsync(data, 0, sizeofT * ndata, stream));
}

void clear_gpu_array_T(void *data, const std::size_t ndata,
                       const size_t sizeofT) {
  cudaCheck(cudaMemset(data, 0, sizeofT * ndata));
}

//----------------------------------------------------------------------------------------

void set_gpu_array_async_T(void *data, const std::size_t ndata, const int value,
                           cudaStream_t stream, const size_t sizeofT) {
  cudaCheck(cudaMemsetAsync(data, value, sizeofT * ndata, stream));
}

void set_gpu_array_T(void *data, const std::size_t ndata, const int value,
                     const size_t sizeofT) {
  cudaCheck(cudaMemset(data, value, sizeofT * ndata));
}

//----------------------------------------------------------------------------------------

/* *
void copy3D_HtoD_T(void *src_data, void *dst_data, int src_x0, int src_y0,
                   int src_z0, size_t src_xsize, size_t src_ysize, int dst_x0,
                   int dst_y0, int dst_z0, size_t width, size_t height,
                   size_t depth, size_t dst_xsize, size_t dst_ysize,
                   size_t sizeofT) {
  cudaMemcpy3DParms parms = {0};

  parms.srcPos = make_cudaPos(sizeofT * src_x0, src_y0, src_z0);
  parms.srcPtr =
      make_cudaPitchedPtr(src_data, sizeofT * src_xsize, src_xsize, src_ysize);

  parms.dstPos = make_cudaPos(sizeofT * dst_x0, dst_y0, dst_z0);
  parms.dstPtr =
      make_cudaPitchedPtr(dst_data, sizeofT * dst_xsize, dst_xsize, dst_ysize);

  parms.extent = make_cudaExtent(sizeofT * width, height, depth);
  parms.kind = cudaMemcpyHostToDevice;

  //  cudaCheck(cudaMemcpy3D(&parms));

  if (cudaMemcpy3D(&parms) != cudaSuccess) {
    std::cerr << "copy3D_HtoD_T" << std::endl;
    std::cerr << "source: " << std::endl;
    std::cerr << parms.srcPos.x << " " << parms.srcPos.y << " "
              << parms.srcPos.z << std::endl;
    std::cerr << parms.srcPtr.pitch << " " << parms.srcPtr.xsize << " "
              << parms.srcPtr.ysize << std::endl;
    std::cerr << "destination: " << std::endl;
    std::cerr << parms.dstPos.x << " " << parms.dstPos.y << " "
              << parms.dstPos.z << std::endl;
    std::cerr << parms.dstPtr.pitch << " " << parms.dstPtr.xsize << " "
              << parms.dstPtr.ysize << std::endl;
    std::cerr << "extent: " << std::endl;
    std::cerr << parms.extent.width << " " << parms.extent.height << " "
              << parms.extent.depth << std::endl;
    exit(1);
  }
}
* */

//------------------------------------------------------------------------------

/* *
void copy3D_DtoH_T(void *src_data, void *dst_data, int src_x0, int src_y0,
                   int src_z0, size_t src_xsize, size_t src_ysize, int dst_x0,
                   int dst_y0, int dst_z0, size_t width, size_t height,
                   size_t depth, size_t dst_xsize, size_t dst_ysize,
                   size_t sizeofT) {
  cudaMemcpy3DParms parms = {0};

  parms.srcPos = make_cudaPos(sizeofT * src_x0, src_y0, src_z0);
  parms.srcPtr =
      make_cudaPitchedPtr(src_data, sizeofT * src_xsize, src_xsize, src_ysize);

  parms.dstPos = make_cudaPos(sizeofT * dst_x0, dst_y0, dst_z0);
  parms.dstPtr =
      make_cudaPitchedPtr(dst_data, sizeofT * dst_xsize, dst_xsize, dst_ysize);

  parms.extent = make_cudaExtent(sizeofT * width, height, depth);
  parms.kind = cudaMemcpyDeviceToHost;

  //  cudaCheck(cudaMemcpy3D(&parms));
  if (cudaMemcpy3D(&parms) != cudaSuccess) {
    std::cerr << "copy3D_DtoH_T" << std::endl;
    std::cerr << "source: " << std::endl;
    std::cerr << parms.srcPos.x << " " << parms.srcPos.y << " "
              << parms.srcPos.z << std::endl;
    std::cerr << parms.srcPtr.pitch << " " << parms.srcPtr.xsize << " "
              << parms.srcPtr.ysize << std::endl;
    std::cerr << "destination: " << std::endl;
    std::cerr << parms.dstPos.x << " " << parms.dstPos.y << " "
              << parms.dstPos.z << std::endl;
    std::cerr << parms.dstPtr.pitch << " " << parms.dstPtr.xsize << " "
              << parms.dstPtr.ysize << std::endl;
    std::cerr << "extent: " << std::endl;
    std::cerr << parms.extent.width << " " << parms.extent.height << " "
              << parms.extent.depth << std::endl;
    exit(1);
  }
}
* */

//------------------------------------------------------------------------------

void gpu_range_start(const char *range_name) {
  static int color_id = 0;
  nvtxEventAttributes_t att = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  att.version = NVTX_VERSION;
  att.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  att.colorType = NVTX_COLOR_ARGB;
  if (color_id == 0) {
    att.color = 0xFFFF0000;
  } else if (color_id == 1) {
    att.color = 0xFF00FF00;
  } else if (color_id == 2) {
    att.color = 0xFF0000FF;
  } else if (color_id == 3) {
    att.color = 0xFFFF00FF;
  }
  color_id++;
  if (color_id > 3)
    color_id = 0;
  att.messageType = NVTX_MESSAGE_TYPE_ASCII;
  att.message.ascii = range_name;
  nvtxRangePushEx(&att);
}

void gpu_range_stop() { nvtxRangePop(); }

//----------------------------------------------------------------------------------------

//
// Returns the properties of the calling thread's current device. The first call
// reads the properties of every visible device into a table. C++ initializes
// the function-local static once, even if several threads make the first call
// at the same time.
//
static const cudaDeviceProp &current_device_properties(void) {
  static const std::vector<cudaDeviceProp> properties = [](void) {
    int numDevices = 0;
    cudaCheck(cudaGetDeviceCount(&numDevices));
    std::vector<cudaDeviceProp> table(numDevices);
    for (int device = 0; device < numDevices; device++)
      cudaCheck(cudaGetDeviceProperties(&table[device], device));
    return table;
  }();

  int device = 0;
  cudaCheck(cudaGetDevice(&device));
  return properties[device];
}

int3 get_max_nblock(void) {
  const cudaDeviceProp &properties = current_device_properties();
  int3 max_nblock;
  max_nblock.x = properties.maxGridSize[0];
  max_nblock.y = properties.maxGridSize[1];
  max_nblock.z = properties.maxGridSize[2];
  if (get_cuda_arch() <= 200) {
    max_nblock.x = min(65535, max_nblock.x);
    max_nblock.y = min(65535, max_nblock.y);
    max_nblock.z = min(65535, max_nblock.z);
  }
  return max_nblock;
}

int get_max_nthread(void) {
  return current_device_properties().maxThreadsPerBlock;
}

int get_max_shmem_size(void) {
  return current_device_properties().sharedMemPerBlock;
}

int get_cuda_arch(void) {
  const cudaDeviceProp &properties = current_device_properties();
  return 100 * properties.major + 10 * properties.minor;
}

#endif // NOCUDAC
