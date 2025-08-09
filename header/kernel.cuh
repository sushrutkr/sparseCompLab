#include "definition.cuh"

#pragma once

template<typename idxType, typename vecType, typename matType, class T_config = defaultConfig>
__global__ void SpMV_CSR(matrix_device<idxType, matType>* d_mat, vector_device<idxType, vecType>* d_x, vector_device<idxType, vecType>* d_y);