#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions

#include "definition.cuh"
#include "kernel.cuh"

#pragma once

template<typename Idx, typename Val>
void vector_device<Idx, Val>::copy_to_host(vector_host<Idx, Val>* host_vec) const {
    cudaMemcpy(host_vec->values, this->d_values, sizeof(Val) * this->size, cudaMemcpyDeviceToHost);
}

template<typename Idx, typename Val>
void matrix_device<Idx, Val>::copy_to_host(matrix_host<Idx, Val>* host_mat) const {
    cudaMemcpy(host_mat->values, this->d_values, sizeof(Val) * this->rows * this->cols, cudaMemcpyDeviceToHost);
}

template<valPrecision M, valPrecision V, idxPrecision I>
void SpMV_Main(
  int matRows,
  int matCols,
  void* mat, //void is generic could assume anything
  void* x,
  void* y);