#include <iostream>
#include <cuda_runtime.h>
#include "definition.cuh"
#include "kernel.cuh"

// thread per output vector index, 
template<typename idxType, typename vecType, typename matType, class T_config>
__global__ void SpMV_CSR(
  matrix_device<idxType, matType>* mat, 
  vecType* x, 
  vecType* y
){
  unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
  
  if(idx < mat->nRows){
    vecType fma;
    for(unsigned int i = mat->rowIdx[idx]; i < mat->rowIdx[idx+1]; ++i){
      fma += mat->vals[i]*x[mat->colIdx[i]];
    }
    y[idx] = fma;
  }
}

template __global__ void SpMV_CSR<int, float, double, defaultConfig>(matrix_device<int, double>*, float*, float*);
template __global__ void SpMV_CSR<int, float, float, defaultConfig>(matrix_device<int, float>*, float*, float*);
// template __global__ SpMV_CSR_Merge<int, float, double>(matrix_host<int, double>*, vector_host<int, float>*, vector_host<int, float>*);

// // thread managing equal amount of work 
// // to find idx(left) when rowPtrs[idx] <= nnzStart < rowPtrs[idx+1]
// template<typename idxType>
// __device__ int binary_search_thread(const int nnzStart, const int nRows, int* rowPtrs){
//   int left = 0;
//   int right = nRows;
//   int mid;

//   // search space is [left, right)
//   while (left < right){ // to ensure loop stops when left == right, 
//     mid = (left + right)/2;

//     if(rowPtrs[mid + 1] <= nnzStart){ //+
//       left = mid + 1;
//     } else {
//       right = mid; //rowPtrs[mid+1] > nnzStart, we know the answer is at or before mid
//     }
//   }

//   return left;
// }

// template<typename idxType>
// __device__ int binary_search_thread(const int nnzStart, const int nRows, int* rowPtrs){
//   int left  = 0;
//   int right = nRows;
//   int mid;

//   while(left < right){
//     mid = (left + right)/2;

//     if(rowPtrs[mid+1]<=nnzStart){
//       left = mid + 1;
//     } else{
//       right = mid;
//     }
//   }

//   return left;
// }

// template<typename idxType, typename vecType, typename matType, class T_config = defaultConfig>
// __global__ void SpMV_CSR_Merge(
//   matrix_device<idxType, matType>* mat, 
//   vector_device<idxType, vecType>* x, 
//   vector_device<idxType, vecType>* y
// ){
//   unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

//   unsigned int totThreads = blockDim.x * gridDim.x;
//   unsigned int partitions = (mat->nnz + totThreads - 1)/totThreads;

//   unsigned int nnzStart = idx * partitions;  
//   unsigned int nnzEnd = (idx < mat->nnz) ? nnzStart + partitions : mat->nnz;

//   vecType fma = static_cast<vecType>(0);

//   int rowIdx = binary_search_thread<idxType>(nnzStart, mat->nRows, mat->rowPtrs);

//   for(unsigned int i = nnzStart; i < nnzEnd; ++i){
//     if(i == mat->rowPtrs[rowIdx+1]){
//       atomicAdd(&y->vec[rowIdx],fma);
//       fma = static_cast<vecType>(0);
//       rowIdx++;
//     }
//     fma += mat->vals[i]*x->vec[mat->colIdx[i]];
//   }
//   atomicAdd(&y->vec[rowIdx],fma);
// }

// template<typename idxType, typename vecType, typename matType, class T_config = defaultConfig>
// __global__ void SpMV_CSR_Merge(
//   matrix_device<idxType, matType>* mat, 
//   vector_device<idxType, vecType>* x, 
//   vector_device<idxType, vecType>* y
// ){

//   int idx = blockDim.x*blockIdx.x + threadIdx.x;
  
//   int partitions = (mat->nnz + blockDim.x - 1)/blockDim.x;

//   int nnz_start = idx*partitions;
//   int nnz_end = (idx < mat->nnz) ? (idx+1)*partitions : mat->nnz;

//   if (idx < mat->nnz){
//     vecType fma = static_cast<vecType>(0);
//     rowIdx = binary_search_thread<int>(nnz_start, mat->nRows, mat->rowPtrs);
//     for(int i =  nnz_start; i < nnz_end; i++){
//       if(i == mat->rowPtrs[rowIdx+1]){
//         atomicAdd(&y->vec[rowIdx],fma);
//         fma = static_cast<vecType>(0);
//         rowIdx++;
//       }

//       fma += mat->vals[i]*x[mat->vals[i]];
//     }

//     atomicAdd(&y->vec[rowIdx],fma);
//   }
// }