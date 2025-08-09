#include <iostream>
#include <cuda_runtime.h>
#include "definition.cuh"

template<typename idxType, typename vecType, typename matType, class T_config = defaultConfig>
__global__ void SpMV_CSR(
  matrix_device<idxType, matType>* d_mat, 
  vector_device<idxType, vecType>* d_vec_in, 
  vector_device<idxType, vecType>* d_vec_out
){
  unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  
  if(idx < d_mat->nRows + 1){
    for(unsigned int i = d_mat->rowPtrs[idx]; i < d_mat->rowPtrs[idx]; ++i){
      ;
    }
  }
}