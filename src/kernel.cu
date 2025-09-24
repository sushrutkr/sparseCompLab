#include <iostream>
#include <cuda_runtime.h>
#include <cstdio>
#include "definition.cuh"
#include "kernel.cuh"

template<typename idxType>
__device__ __forceinline__ int find_row(const idxType* rowPtr, int nRows, int nzIdx) {
  int left = 0, right = nRows;
  while (left < right) {
    int mid = (left + right) / 2;
    if (rowPtr[mid + 1] <= nzIdx)
      left = mid + 1;
    else
      right = mid;
  }
  return left;
}

//fma is separate for double and float on CUDA so need partial (only vecType) template specialization
//however partial specialization not allowed for function (only function overloading- define same function with multiple input time, if done in class a type of static polymorphism)
//But struct allow this and operator helps make it act like function, this is recommended for CUDA
//const in operator is used if we want function to not modify members of struct but here it is not needed.
template<typename T_v, typename T_m>
struct device_fma{
  __device__ T_v operator()(T_m a, T_v b, T_v c) const {
    return (a) * (b) + (c);
  }
};
template<typename T_m>
struct device_fma<float, T_m>{
  __device__ float operator()(T_m a, float b, float c) const {
    return __fmaf_rn(a,b,c);
  }
};
template<typename T_m>
struct device_fma<double, T_m>{
  __device__ double operator()(T_m a, double b, double c) const {
    return __fma_rn(a,b,c);
  }
};

template<typename idxType, typename vecType, typename matType, class T_config>
__global__ void SpMV_CSR_subwarp(
  matrix_device<idxType, matType>* mat,
  vecType* x,
  vecType* y
){
  constexpr int sw_size = T_config::subwarp;

  int tid = blockDim.x*blockIdx.x + threadIdx.x;
  int row = tid/sw_size;
  int laneIdx = threadIdx.x%sw_size;
  if(row >= mat->nRows) return;

  device_fma<vecType, matType> fma_op;

  int rowStart = mat->rowIdx[row];
  int rowEnd = mat->rowIdx[row+1];

  vecType acc = 0;

  for(int idx = rowStart + laneIdx; idx < rowEnd; idx+=sw_size){
    int col = mat->colIdx[idx];
    acc = fma_op(mat->vals[idx], x[col], acc);
  }

  unsigned mask = __activemask();
  for(int offset = sw_size/2; offset > 0; offset /= 2){
    acc += __shfl_down_sync(mask, acc, offset);
  }

  if (laneIdx == 0) y[row] = acc;
}

template<typename idxType, typename vecType, typename matType, class T_config>
__global__ void SpMV_CSR_warp_multirow(
    matrix_device<idxType, matType>* mat, 
    vecType* x, 
    vecType* y
){
  constexpr int warp_size = T_config::warp_size;
  constexpr int rows_per_warp = T_config::rows_per_warp;
  constexpr int warps_per_block = T_config::warps_per_block;

  __shared__ vecType row_sums[rows_per_warp * warps_per_block];
  unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int warpIdx = tid / warp_size;
  unsigned int laneIdx = threadIdx.x % warp_size;

  vecType* warp_row_sums = row_sums + (threadIdx.x / warp_size) * rows_per_warp; //local warp id = (threadIdx.x / warp_size)

  //#pragma unroll
  for (int i = laneIdx; i < rows_per_warp; i += warp_size) {
    warp_row_sums[i] = static_cast<vecType>(0);
  }
  __syncthreads();

  int startRow = rows_per_warp * warpIdx;
  if (startRow >= mat->nRows) return;  // no later __syncthreads, so safe
  int endRow = min(startRow + rows_per_warp, mat->nRows);

  int rowPtr_tile[rows_per_warp + 1];
  //#pragma unroll
  for (int i = 0; i <= rows_per_warp; ++i) {
    int idx = startRow + i;
    rowPtr_tile[i] = (idx <= mat->nRows) ? mat->rowIdx[idx] : mat->rowIdx[mat->nRows];
  }

  int rowStart = rowPtr_tile[0];
  int rowEnd   = rowPtr_tile[endRow - startRow];
  int rowPtr_rel[rows_per_warp + 1];

  //normalizing row by subtracting zero
  #pragma unroll
  for (int i = 0; i <= rows_per_warp; ++i) {
    rowPtr_rel[i] = rowPtr_tile[i] - rowStart;
  }

  const int nnz   = rowEnd - rowStart;
  const int iters = (nnz + warp_size - 1) / warp_size;

  for (int it = 0; it < iters; ++it) {
    int nz = rowStart + it * warp_size + laneIdx;
    bool active = (nz < rowEnd);

    unsigned mask = __ballot_sync(0xffffffffu, active); //return a 32 bit integer where each bit is 1 if active else 0

    vecType prod = static_cast<vecType>(0);
    int local_row = -1;

    if (active) {
      idxType col = mat->colIdx[nz];
      matType val = mat->vals[nz];
      prod = static_cast<vecType>(val * x[col]);
      
      /*
        It finds which local row in the tile the current nonzero belongs to by checking which interval in rowPtr_rel contains its relative index.
        rows_per_warp = 3
        rowPtr_rel = {0, 2, 5, 7}
        3>= 2 and < 5 so local_row = 1
      */
      int rel_nz = nz - rowStart;
      #pragma unroll
      for (int i = 0; i < rows_per_warp; ++i) {
        if (rel_nz >= rowPtr_rel[i] && rel_nz < rowPtr_rel[i+1]) {  // FIX 1
          local_row = i;
          break;
        }
      }
    }

    //#pragma unroll
    for (int offset = 1; offset < warp_size; offset *= 2) {
      int other_row   = __shfl_up_sync(mask, local_row, offset);
      vecType other_v = __shfl_up_sync(mask, prod,      offset);
      //This line checks if the thread at (laneIdx - offset) is active and within bounds, so its value can be used for reduction with the current thread.
      //(mask >> (laneIdx - offset)) & 1u - This line moves the mask (), checks if the thread at position (laneIdx - offset) in the warp is active. & extract bit 1u last one or 0xffff the last 4 
      //local_row == other_row - checks 
      bool prev_active = (laneIdx >= offset) && ((mask >> (laneIdx - offset)) & 1u);
      if (prev_active && local_row == other_row) {
        prod += other_v;
      }
    }

    bool has_next = ((mask >> (laneIdx + 1)) & 1u); //Check if the next thread is active:
    int next_row = __shfl_down_sync(mask, local_row, 1); //Get the row index of the next thread:
    bool is_last = (!has_next) || (local_row != next_row); //Determine if this is the last thread for its row, no next active thread, or the next thread is working on a different row.
    if (active && is_last) {
      warp_row_sums[local_row] += prod;
    }
  }

  //#pragma unroll
  for (int i = startRow + laneIdx; i < endRow; i += warp_size) {
    y[i] = warp_row_sums[i - startRow];
  }
}

template<typename idxType, typename vecType, typename matType, class T_config>
__global__ void SpMV_CSR_warp(
  matrix_device<idxType, matType>* mat, 
  vecType* x, 
  vecType* y
){
  constexpr int warp_size = T_config::warp_size;
  unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int warpIdx = tid/warp_size;
  unsigned int laneIdx = tid%warp_size;
  int mask = 0xffffffff;
  
  if(warpIdx >= mat->nRows) return;

  idxType rowStart = mat->rowIdx[warpIdx];
  idxType rowEnd = mat->rowIdx[warpIdx + 1];

  vecType p_sum = 0;

  for(int idx = rowStart + laneIdx; idx < rowEnd; idx+=warp_size){
    idxType col = mat->colIdx[idx];
    matType val = mat->vals[idx];

    p_sum += static_cast<vecType>(val * x[col]);
  }

  for(int stride = warp_size/2; stride > 0; stride /= 2){
    p_sum += __shfl_down_sync(mask, p_sum, stride);
  }

  if(laneIdx == 0) y[warpIdx] = p_sum;

}

template<typename idxType, typename vecType, typename matType, class T_config>
__global__ void SpMV_CSR(
  matrix_device<idxType, matType>* mat, 
  vecType* x, 
  vecType* y
){
  unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  
  if(idx < mat->nRows){
    vecType fma;
    for(unsigned int i = mat->rowIdx[idx]; i < mat->rowIdx[idx+1]; ++i){
      fma += mat->vals[i]*x[mat->colIdx[i]];
    }
    y[idx] = fma;
  }
}

template __global__ void SpMV_CSR_warp_multirow<int, float, double, defaultConfig>(matrix_device<int, double>*, float*, float*);
template __global__ void SpMV_CSR_warp_multirow<int, float, float, defaultConfig>(matrix_device<int, float>*, float*, float*);

template __global__ void SpMV_CSR_warp<int, float, double, defaultConfig>(matrix_device<int, double>*, float*, float*);
template __global__ void SpMV_CSR_warp<int, float, float, defaultConfig>(matrix_device<int, float>*, float*, float*);

template __global__ void SpMV_CSR_subwarp<int, float, double, defaultConfig>(matrix_device<int, double>*, float*, float*);
template __global__ void SpMV_CSR_subwarp<int, float, float, defaultConfig>(matrix_device<int, float>*, float*, float*);

template __global__ void SpMV_CSR<int, float, double, defaultConfig>(matrix_device<int, double>*, float*, float*);
template __global__ void SpMV_CSR<int, float, float, defaultConfig>(matrix_device<int, float>*, float*, float*);
// template __global__ SpMV_CSR_Merge<int, float, double>(matrix_host<int, double>*, vector_host<int, float>*, vector_host<int, float>*);