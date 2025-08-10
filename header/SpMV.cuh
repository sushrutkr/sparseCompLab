#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions

#include "definition.cuh"
#include "kernel.cuh"

#pragma once

template<valPrecision M, valPrecision V, idxPrecision I>
void SpMV_Main(
  int matRows,
  int matCols,
  void* mat, //void is generic could assume anything
  void* x,
  void* y);