#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions

#include "definition.cuh"
#include "kernel.cuh"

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

  vector_host<idxType, vecType> h_x(matCols, static_cast<vecType*>(x)); //vec_in comes in as void so casting to type
  vector_host<idxType, vecType> h_y(matRows, static_cast<vecType*>(y));
  vector_device<idxType, vecType> d_x(&h_x);
  vector_device<idxType, vecType> d_y(&h_y);

  matrix_host<idxType, matType> h_mat(static_cast<matType*>(mat), matRows, matCols);
  matrix_device<idxType, matType> d_mat(matRows, matCols, &h_mat);

  // Print vector_host h_x
  std::cout << "h_x: ";
  for (int i = 0; i < matCols; ++i) {
      std::cout << h_x.vec[i] << " ";
  }
  std::cout << std::endl;

  // Print vector_host h_y
  std::cout << "h_y: ";
  for (int i = 0; i < matRows; ++i) {
      std::cout << h_y.vec[i] << " ";
  }
  std::cout << std::endl;

  // Print matrix_host h_mat
  std::cout << "h_mat:" << std::endl;
  for (int i = 0; i < matRows; ++i) {
      for (int j = 0; j < matCols; ++j) {
          std::cout << h_mat.vals[i * matCols + j] << " ";
      }
      std::cout << std::endl;
  }

  d_x.copy_to_host(&h_x);
  d_y.copy_to_host(&h_y);
  d_mat.copy_to_host(&h_mat);

  // Print copied-back vector_host h_x
  std::cout << "h_x (from device): ";
  for (int i = 0; i < matCols; ++i) {
    std::cout << h_x.values[i] << " ";
  }
  std::cout << std::endl;

  // Print copied-back vector_host h_y
  std::cout << "h_y (from device): ";
  for (int i = 0; i < matRows; ++i) {
    std::cout << h_y.values[i] << " ";
  }
  std::cout << std::endl;

  // Print copied-back matrix_host h_mat
  std::cout << "h_mat (from device):" << std::endl;
  for (int i = 0; i < matRows; ++i) {
    for (int j = 0; j < matCols; ++j) {
      std::cout << h_mat.values[i * matCols + j] << " ";
    }
    std::cout << std::endl;
  }  

}

template void SpMV_Main<valPrecision::Float, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*);
template void SpMV_Main<valPrecision::Double, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*);