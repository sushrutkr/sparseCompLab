#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions

#include "definition.cuh"
#include "kernel.cuh"
#include "SpMV.cuh"


extern "C" void SpMV(
  int mat_type,
  int mat_m,
  int mat_n,
  void* mat, //void is generic could assume anything
  int vec_type,
  void* vec_in,
  void* vec_out
){

  if(mat_type == 1 && vec_type == 0){
    SpMV_Main<valPrecision::Double, valPrecision::Float, idxPrecision::Int32>(mat_m, mat_n, mat, vec_in, vec_out);
  } else {
    throw std::invalid_argument("Invalid vector type");
  }

}