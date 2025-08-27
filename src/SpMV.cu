#include <string>
#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions
#include <cstring>

#include "definition.cuh"
#include "kernel.cuh"
#include "utils.cuh"

#define threads_per_block 64
#define blocks_per_grid 64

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
  // std::cout << "mat (raw): ";
  // matType* mat_ptr = static_cast<matType*>(mat);
  // for (int i = 0; i < matRows * matCols; ++i) {
  //     std::cout << mat_ptr[i] << " ";
  // }
  // std::cout << std::endl;

  
  vector_host<idxType, vecType> h_x(matCols, static_cast<vecType*>(x)); //vec_in comes in as void so casting to type
  vector_host<idxType, vecType> h_y(matRows, static_cast<vecType*>(y));
  vector_device<idxType, vecType> d_x(&h_x);
  vector_device<idxType, vecType> d_y(&h_y);

  matrix_host<idxType, matType> h_mat(static_cast<matType*>(mat), matRows, matCols);
  
  // auto d_mat = std::make_unique<matrix_device<idxType, matType>>(matRows, matCols, &h_mat);
  matrix_device<idxType, matType>* d_mat = new matrix_device<idxType, matType>(matRows, matCols, &h_mat);

  //Important to create device pointer for structs
  matrix_device<idxType, matType>* d_mat_dev;
  cudaMalloc(&d_mat_dev, sizeof(matrix_device<idxType, matType>));
  cudaMemcpy(d_mat_dev, d_mat, sizeof(matrix_device<idxType, matType>), cudaMemcpyHostToDevice);

  dim3 threadsPerBlock(threads_per_block, 1, 1);
  dim3 blocksPerGrid((h_y.nVec + threadsPerBlock.x - 1)/threadsPerBlock.x, 1, 1);

  SpMV_CSR<idxType, vecType, matType><<<blocksPerGrid, threadsPerBlock>>>(d_mat_dev, d_x.vec, d_y.vec);

  d_x.copy_to_host(&h_x);
  d_y.copy_to_host(&h_y);
  d_mat->copy_to_host(&h_mat);

  // print_list("h_x (from device): ", h_x.vec);
  // print_list("h_y (from device): ", h_y.vec);
  // print_list("h_mat.vals: ", h_mat.vals);
  // print_list("h_mat.colIdx: ", h_mat.colIdx);
  // print_list("h_mat.rowIdx: ", h_mat.rowIdx);

  memcpy(y, h_y.vec.data(), sizeof(vecType) * h_y.vec.size());
}

//non type instantiation
template void SpMV_Main<valPrecision::Float, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*);
template void SpMV_Main<valPrecision::Double, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*);
// See example of type instantiation in utils