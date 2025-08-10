#include "definition.cuh"

#pragma once

template<typename idxType, typename vecType, typename matType, class T_config = defaultConfig>
__global__ void SpMV_CSR(matrix_device<idxType, matType>* mat, vector_device<idxType, vecType>* x, vector_device<idxType, vecType>* y);

template<typename idxType, typename vecType, typename matType, class T_config = defaultConfig>
void SpMV_CSR(
  matrix_host<idxType, matType>* mat, 
  vector_host<idxType, vecType>* x, 
  vector_host<idxType, vecType>* y);
