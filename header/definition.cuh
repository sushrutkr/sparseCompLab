#include <vector>
#include <iostream>

#pragma once

// call is the function here
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

//define enum class for precision
enum class valPrecision{Float = 0, Double = 1};
enum class idxPrecision{Int32 = 0, Int64 = 1};
enum class backend{CPU = 0, GPU = 1};

struct defaultConfig{

};

//define traits
//define base structs for data
template<valPrecision T> //confusion - I was using typename
struct PrecisionTrait;
template<>
struct PrecisionTrait<valPrecision::Float>{ using datatype = float; };
template<>
struct PrecisionTrait<valPrecision::Double>{ using datatype = double; };

//specialized data
template<idxPrecision T>
struct IdxTrait;
template<>
struct IdxTrait<idxPrecision::Int32>{ using datatype = int; };
template<>
struct IdxTrait<idxPrecision::Int64>{ using datatype = long long; };

//define data
template<typename idxType, typename valType>
struct matrix_base{
  idxType nRows;
  idxType nnz;
  idxType nCols;

  matrix_base(idxType nnz, idxType nRows, idxType nCols) : nnz(nnz), nRows(nRows), nCols(nCols) {}
};

template<typename idxType, typename valType>
struct matrix_host : public matrix_base<idxType, valType> {
    std::vector<idxType> rowPtrs;
    std::vector<idxType> colIdx;
    std::vector<valType> vals;

    //3 type of constructor and automatically gets activated with type of data input.
    // New constructor: build CSR from dense matrix
    matrix_host(const std::vector<std::vector<valType>>& dense)
        : matrix_base<idxType, valType>(0, dense.size(), dense.empty() ? 0 : dense[0].size()) 
    {
        idxType nRows = dense.size();
        idxType nCols = nRows ? dense[0].size() : 0;
        rowPtrs.resize(nRows + 1, 0);

        for (idxType i = 0; i < nRows; ++i) {
            for (idxType j = 0; j < nCols; ++j) {
                if (dense[i][j] != valType(0)) {
                    colIdx.push_back(j);
                    vals.push_back(dense[i][j]);
                    ++this->nnz;
                }
            }
            rowPtrs[i + 1] = colIdx.size();
        }
    }

    // Constructor from raw pointer
    matrix_host(const valType* dense, idxType nRows, idxType nCols)
        : matrix_base<idxType, valType>(0, nRows, nCols)
    {
        rowPtrs.resize(nRows + 1, 0);
        for (idxType i = 0; i < nRows; ++i) {
            for (idxType j = 0; j < nCols; ++j) {
                valType v = dense[i * nCols + j];
                if (v != valType(0)) {
                    colIdx.push_back(j);
                    vals.push_back(v);
                    ++this->nnz; //because we are inheriting from base class, you can do nnz++ but this is better with temokate
                }
            }
            rowPtrs[i + 1] = colIdx.size();
        }
    }

    ~matrix_host() = default;
};

template<typename idxType, typename valType>
struct matrix_device : public matrix_base<idxType, valType>{
  idxType* rowPtrs=nullptr;
  idxType* colIdx=nullptr;
  valType* vals=nullptr;
  size_t size_val = sizeof(valType);
  size_t size_id = sizeof(idxType);

  void copy_to_host(matrix_host<idxType, valType>* host_mat) const; //const means it doesn't modify member variable

  matrix_device(idxType nRows, idxType nCols, const matrix_host<idxType, valType>* h_mat) : 
    matrix_base<idxType, valType>(0,nRows,nCols) {
      this->nnz = h_mat->nnz;
      CUDA_CHECK(cudaMalloc(&rowPtrs, (this->nRows + 1) * sizeof(idxType)));
      CUDA_CHECK(cudaMalloc(&colIdx, (this->nnz) * sizeof(idxType)));
      CUDA_CHECK(cudaMalloc(&vals, (this->nnz) * sizeof(valType)));

      CUDA_CHECK(cudaMemcpy(rowPtrs, h_mat->rowPtrs.data(), (this->nRows + 1)*size_id, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(colIdx, h_mat->colIdx.data(), (this->nnz)*size_id, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(vals, h_mat->vals.data(), (this->nnz)*size_val, cudaMemcpyHostToDevice));
    }

  ~matrix_device()  {
      if(rowPtrs) CUDA_CHECK(cudaFree(rowPtrs));
      if(colIdx) CUDA_CHECK(cudaFree(colIdx));
      if(vals) CUDA_CHECK(cudaFree(vals));
    }
};

template<typename idxType, typename valType>
struct vector_base{
  idxType nVec;

  vector_base(idxType n) : nVec(n){}
};

template<typename idxType, typename valType>
struct vector_host : public vector_base<idxType, valType> {
  std::vector<valType> vec;

  vector_host(idxType n, valType* vec_pointer) : 
    vector_base<idxType, valType>(n), vec(vec_pointer, vec_pointer+n) {}
  ~vector_host() = default;
};

template<typename idxType, typename valType>
struct vector_device : public vector_base<idxType, valType>{
  valType* vec=nullptr;
  size_t size_val = sizeof(valType);

  void copy_to_host(vector_host<idxType, valType>* host_vec) const;

  vector_device(vector_host<idxType, valType>* h_Vec) : 
    vector_base<idxType, valType>(0) {
      this->nVec = h_Vec->nVec;
      CUDA_CHECK(cudaMalloc(&vec, this->nVec * sizeof(valType)));
      CUDA_CHECK(cudaMemcpy(vec, h_Vec->vec.data(), (h_Vec->nVec)*size_val, cudaMemcpyHostToDevice));
    }

  ~vector_device() {
    if(vec) CUDA_CHECK(cudaFree(vec));
  }
};
