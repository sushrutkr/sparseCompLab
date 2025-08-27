#include <string>
#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions

#include "definition.cuh"
#include "kernel.cuh"

#pragma once

template <typename T>
inline void print_list(const std::string& label, const std::vector<T>& vec) {
  std::cout << label;
  for (size_t i = 0; i < vec.size(); ++i) {
    std::cout << vec[i] << " ";
  }
  std::cout << std::endl;
}

template<typename Idx, typename Val>
void vector_device<Idx, Val>::copy_to_host(vector_host<Idx, Val>* host_vec) const {
    cudaMemcpy(host_vec->vec.data(), this->vec, sizeof(Val) * this->nVec, cudaMemcpyDeviceToHost);
}

template<typename Idx, typename Val>
void matrix_device<Idx, Val>::copy_to_host(matrix_host<Idx, Val>* host_mat) const {
    cudaMemcpy(host_mat->vals.data(), this->vals, sizeof(Val) * this->nnz, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_mat->rowIdx.data(), this->rowIdx, sizeof(Idx) * (this->nRows + 1), cudaMemcpyDeviceToHost);
    cudaMemcpy(host_mat->colIdx.data(), this->colIdx, sizeof(Idx) * this->nnz, cudaMemcpyDeviceToHost);
}