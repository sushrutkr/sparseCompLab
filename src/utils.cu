#include <string>
#include <vector>
#include <iostream>
#include <cuda_runtime.h>
#include <stdexcept>  // for standard exceptions

#include "definition.cuh"
#include "kernel.cuh"


//type instantiation
template void matrix_device<int, double>::copy_to_host(matrix_host<int, double>*) const;
template void vector_device<int, float>::copy_to_host(vector_host<int, float>*) const;

template inline void print_list(const std::string& label, const std::vector<float>& vec)
template inline void print_list(const std::string& label, const std::vector<int>& vec)
template inline void print_list(const std::string& label, const std::vector<double>& vec)