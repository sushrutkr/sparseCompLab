#include <string>
#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions
#include <cstring>

#include "definition.cuh"
#include "kernel.cuh"
#include "utils.cuh"

template<typename matType, typename vecType, typename idxType, class T_config=defaultConfig>
void calc_CSR(
  int matRows,
  int matCols,
  void* mat, //void is generic could assume anything
  void* x,
  void* y
){  
  vector_host<idxType, vecType> h_x(matCols, static_cast<vecType*>(x)); //vec_in comes in as void so casting to type
  vector_host<idxType, vecType> h_y(matRows, static_cast<vecType*>(y));
  vector_device<idxType, vecType> d_x(&h_x);
  vector_device<idxType, vecType> d_y(&h_y);

  matrix_host<idxType, matType> h_mat(static_cast<matType*>(mat), matRows, matCols,false);
  
  // auto d_mat = std::make_unique<matrix_device<idxType, matType>>(matRows, matCols, &h_mat);
  matrix_device<idxType, matType>* d_mat = new matrix_device<idxType, matType>(matRows, matCols, &h_mat);

  //Important to create device pointer for structs
  matrix_device<idxType, matType>* d_mat_dev;
  cudaMalloc(&d_mat_dev, sizeof(matrix_device<idxType, matType>));
  cudaMemcpy(d_mat_dev, d_mat, sizeof(matrix_device<idxType, matType>), cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  {
    //warmup
    cudaEventRecord(start);
    dim3 threadsPerBlock(T_config::threads_per_block, 1, 1);
    dim3 blocksPerGrid((h_y.nVec + threadsPerBlock.x - 1)/threadsPerBlock.x, 1, 1);
    SpMV_CSR<idxType, vecType, matType><<<blocksPerGrid, threadsPerBlock>>>(d_mat_dev, d_x.vec, d_y.vec);
    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Warmup time: " << milliseconds << " ms" << std::endl;
  }
  
  {
    //CSR Naive
    cudaEventRecord(start);
    std::cout<<"Computing using Naive CSR"<<std::endl;
    dim3 threadsPerBlock(T_config::threads_per_block, 1, 1);
    dim3 blocksPerGrid((h_y.nVec + threadsPerBlock.x - 1)/threadsPerBlock.x, 1, 1);
    SpMV_CSR<idxType, vecType, matType><<<blocksPerGrid, threadsPerBlock>>>(d_mat_dev, d_x.vec, d_y.vec);
    cudaDeviceSynchronize();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Kernel time: " << milliseconds << " ms" << std::endl;
  }

  {
    //CSR Warp per row
    cudaEventRecord(start);
    std::cout<<"Computing using Warp CSR"<<std::endl;
    int blocks = (h_y.nVec + T_config::warp_size - 1) / T_config::warp_size;
    SpMV_CSR_warp<idxType, vecType, matType><<<blocks, T_config::warp_size>>>(d_mat_dev, d_x.vec, d_y.vec);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Kernel time: " << milliseconds << " ms" << std::endl;
  }

  {
    //CSR Subwarp per row
    cudaEventRecord(start);
    std::cout<<"Computing using subwarp CSR"<<std::endl;
    int blocks = (h_y.nVec + T_config::warp_size - 1) / T_config::warp_size;
    SpMV_CSR_subwarp<idxType, vecType, matType><<<blocks, T_config::warp_size>>>(d_mat_dev, d_x.vec, d_y.vec);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Kernel time: " << milliseconds << " ms" << std::endl;
  }

  // {
  //   //CSR Warp per multiple rows
  //   cudaEventRecord(start);
  //   std::cout<<"Computing using multirow Warp CSR"<<std::endl;
  //   constexpr int rows_per_warp = T_config::rows_per_warp;
  //   constexpr int warps_per_block = T_config::warps_per_block;
  //   int total_warps = (h_y.nVec + rows_per_warp - 1) / rows_per_warp;
  //   int blocks = (total_warps + warps_per_block - 1) / warps_per_block;
  //   SpMV_CSR_warp_multirow<idxType, vecType, matType><<<blocks, T_config::threads_per_block>>>(d_mat_dev, d_x.vec, d_y.vec);
  //   cudaDeviceSynchronize();
  //   cudaEventRecord(stop);
  //   cudaEventSynchronize(stop);
  //   float milliseconds = 0;
  //   cudaEventElapsedTime(&milliseconds, start, stop);
  //   std::cout << "Kernel time: " << milliseconds << " ms" << std::endl;
  // }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  d_x.copy_to_host(&h_x);
  d_y.copy_to_host(&h_y);
  d_mat->copy_to_host(&h_mat);

  memcpy(y, h_y.vec.data(), sizeof(vecType) * h_y.vec.size());
  cudaFree(d_mat_dev);
  delete d_mat;
}


template<typename matType, typename vecType, typename idxType>
void calc_CSC(
  int matRows,
  int matCols,
  void* mat, //void is generic could assume anything
  void* x,
  void* y
){  
  std::cout<<"Computing using Naive CSC"<<std::endl;
  
  vector_host<idxType, vecType> h_x(matCols, static_cast<vecType*>(x)); //vec_in comes in as void so casting to type
  vector_host<idxType, vecType> h_y(matRows, static_cast<vecType*>(y));
  vector_device<idxType, vecType> d_x(&h_x);
  vector_device<idxType, vecType> d_y(&h_y);

  matrix_host<idxType, matType> h_mat(static_cast<matType*>(mat), matRows, matCols, true);
  
  // auto d_mat = std::make_unique<matrix_device<idxType, matType>>(matRows, matCols, &h_mat);
  matrix_device<idxType, matType>* d_mat = new matrix_device<idxType, matType>(matRows, matCols, &h_mat);

  //Important to create device pointer for structs
  matrix_device<idxType, matType>* d_mat_dev;
  cudaMalloc(&d_mat_dev, sizeof(matrix_device<idxType, matType>));
  cudaMemcpy(d_mat_dev, d_mat, sizeof(matrix_device<idxType, matType>), cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  // dim3 threadsPerBlock(threads_per_block, 1, 1);
  // dim3 blocksPerGrid((h_y.nVec + threadsPerBlock.x - 1)/threadsPerBlock.x, 1, 1);
  // SpMV_CSC<idxType, vecType, matType><<<blocksPerGrid, threadsPerBlock>>>(d_mat_dev, d_x.vec, d_y.vec);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float milliseconds = 0;
  cudaEventElapsedTime(&milliseconds, start, stop);

  std::cout << "Kernel time: " << milliseconds << " ms" << std::endl;

  d_x.copy_to_host(&h_x);
  d_y.copy_to_host(&h_y);
  d_mat->copy_to_host(&h_mat);

  memcpy(y, h_y.vec.data(), sizeof(vecType) * h_y.vec.size());
  cudaFree(d_mat_dev);
  delete d_mat;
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

  //Print raw mat data as a flat array
  // std::cout << "mat (raw): ";
  // matType* mat_ptr = static_cast<matType*>(mat);
  // for (int i = 0; i < matRows * matCols; ++i) {
  //     std::cout << mat_ptr[i] << " ";
  // }
  // std::cout << std::endl;

  calc_CSR<matType, vecType, idxType>(matRows, matCols, mat, x, y);

  // print_list("h_x (from device): ", x);
  // print_list("h_y (from device): ", y);
  // print_list("h_mat.vals: ", h_mat.vals);
  // print_list("h_mat.colIdx: ", h_mat.colIdx);
  // print_list("h_mat.rowIdx: ", h_mat.rowIdx);

}

//non type instantiation
template void SpMV_Main<valPrecision::Float, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*);
template void SpMV_Main<valPrecision::Double, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*);
// See example of type instantiation in utils