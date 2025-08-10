#include <string>
#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions

#include "definition.cuh"
#include "kernel.cuh"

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

//Here I am using non-type template which means code is instantiated for all types in enum at compile
template<valPrecision M, valPrecision V, idxPrecision I>
void SpMV_Main(
  int matRows,
  int matCols,
  void* mat, //void is generic could assume anything
  void* x,
  void* y
){
  using matType = typename PrecisionTrait<M>::datatype;
  using vecType = typename PrecisionTrait<V>::datatype;
  using idxType = typename IdxTrait<I>::datatype;

  // Print raw mat data as a flat array
  std::cout << "mat (raw): ";
  matType* mat_ptr = static_cast<matType*>(mat);
  for (int i = 0; i < matRows * matCols; ++i) {
      std::cout << mat_ptr[i] << " ";
  }
  std::cout << std::endl;

  
  vector_host<idxType, vecType> h_x(matCols, static_cast<vecType*>(x)); //vec_in comes in as void so casting to type
  vector_host<idxType, vecType> h_y(matRows, static_cast<vecType*>(y));
  vector_device<idxType, vecType> d_x(&h_x);
  vector_device<idxType, vecType> d_y(&h_y);

  matrix_host<idxType, matType> h_mat(static_cast<matType*>(mat), matRows, matCols);
  matrix_device<idxType, matType> d_mat(matRows, matCols, &h_mat);

  d_x.copy_to_host(&h_x);
  d_y.copy_to_host(&h_y);
  d_mat.copy_to_host(&h_mat);

  print_list("h_x (from device): ", h_x.vec);
  print_list("h_y (from device): ", h_y.vec);
  print_list("h_mat.vals: ", h_mat.vals);
  print_list("h_mat.colIdx: ", h_mat.colIdx);
  print_list("h_mat.rowIdx: ", h_mat.rowIdx);
}

//non type instantiation
template void SpMV_Main<valPrecision::Float, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*);
template void SpMV_Main<valPrecision::Double, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*);

//type instantiation
template void matrix_device<int, double>::copy_to_host(matrix_host<int, double>*) const;
template void vector_device<int, float>::copy_to_host(vector_host<int, float>*) const;