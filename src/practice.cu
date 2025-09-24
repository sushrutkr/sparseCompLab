#include<cuda_runtime.h>

#define warp_size 32
#define row_threshold 64

template<typename T_m, typename T_v>
struct fma_device{
  __device__ T_v operator()(T_m a, T_v b, T_v c) const {
    return a * b + c;
  }
};

template<typename T_m>
struct fma_device<T_m, float>{
  __device__ float operator()(T_m a, float b, float c) const {
    return __fmaf_rn(static_cast<float>(a),b,c);
  }
};

template<typename idxType, typename vecType, typename matType, class T_config>
__global__ void SpMV_CSR_subwarp(
  matrix_device<idxType, matType>* mat,
  vecType* x,
  vecType* y
){
  constexpr int sw_size = T_config::subwarp;
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int laneIdx = tid % warp_size;
  int slaneIdx = tid % sw_size;
  int swIdx = tid / sw_size;
  int row = swIdx;

  if(row >= mat->nRows) return;

  int rowStart = mat->rowIdx[row];
  int rowEnd = mat->rowEnd[row+1];
  int rowSize = rowEnd - rowStart;

  bool long_row = (rowSize > row_threshold) && (slaneIdx == 0);
  unsigned warp_mask = __activemask();
  unsigned long_mask = __ballot_sync(warp_mask, long_row);

  fma_device<matType, vecType> fma_op;
  while(long_mask){
    int o_lane = __ffs(long_mask) - 1;
    int o_rowStart = __shfl_sync(warp_mask, rowStart, o_lane);
    int o_rowEnd = __shfl_sync(warp_mask, rowEnd, o_lane);
    int o_row = __shfl_sync(warp_mask, row, o_lane);

    vecType acc = vecType(0);

    for(int idx = laneIdx + rowStart; idx < rowEnd; idx+=warp_size){
      int col = mat->colIdx[idx];
      int val = mat->vals[idx];

      acc += x[col] * val;
    }

    for(int offset = warp_size/2; offset > 0; offset /= 2){
      acc += __shfl_down_sync(warp_mask, acc, offset);
    }

    if(laneIdx == 0) y[row] = acc;

    long_mask &= long_mask - 1;
  }

  if()

}