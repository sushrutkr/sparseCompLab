#include <iostream>
#include <cuda_runtime.h>
#include "definition.cuh"

template<typename idxType, typename vecType, typename matType, class T_config = defaultConfig>
__global__ void SpMV_CSR(
  matrix_device<idxType, matType>* mat, 
  vector_device<idxType, vecType>* x, 
  vector_device<idxType, vecType>* y
){
  unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  
  if(idx < mat->nRows){
    vecType fma;
    for(unsigned int i = mat->rowPtrs[idx]; i < mat->rowPtrs[idx+1]; ++i){
      fma += mat->vals[i]*x->vec[mat->colIdx[i]];
    }
    y->vec[idx] = fma;
  }
}

template<typename idxType, typename vecType, typename matType, class T_config = defaultConfig>
__global__ void SpMV_CSR(
  matrix_device<idxType, matType>* mat, 
  vector_device<idxType, vecType>* x, 
  vector_device<idxType, vecType>* y
){
  unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  
  if(idx < mat->nRows){
    vecType fma;
    for(unsigned int i = mat->rowPtrs[idx]; i < mat->rowPtrs[idx+1]; ++i){
      fma += mat->vals[i]*x->vec[mat->colIdx[i]];
    }
    y->vec[idx] = fma;
  }
}


template void SpMV_CSR<int, float, double>(matrix_host<idxType, matType>*, vector_host<idxType, vecType>*, vector_host<idxType, vecType>*);