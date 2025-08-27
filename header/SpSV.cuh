#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions

#include "definition.cuh"
#include "kernel.cuh"

#pragma once

template<valPrecision M, valPrecision V, idxPrecision I>
void SpSV_Main(
  int,
  int,
  void*, //void is generic could assume anything
  void*,
  void*,
  int);