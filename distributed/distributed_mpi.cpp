#include <iostream>
#include <mpi.h>
#include <vector>
#include <algorithm>

using namespace std;

int binary_search_thread(const int nnzStart, const int nRows, const int* rowPtrs){
    int left  = 0;
    int right = nRows;
    int mid;
    while(left < right){
        mid = (left + right)/2;
        if(rowPtrs[mid+1] <= nnzStart){
            left = mid + 1;
        } else{
            right = mid;
        }
    }
    return left;
}

class matrixCompression{
public:
  int nRows, nCols;
  vector<int> rowIdx;
  vector<int> colIdx;
  vector<double> values;

  void csr(vector<vector<double>> mat){
    nRows = mat.size();
    nCols = mat.size();
    rowIdx.push_back(values.size());

    for(int row = 0; row < nRows; ++row){
      for(int col = 0; col < nCols; ++col){
        if(mat[row][col] != 0){
          colIdx.push_back(col);
          values.push_back(mat[row][col]);
        }
      } 
      rowIdx.push_back(values.size());
    }
  }
};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    matrixCompression A;
    std::vector<double> x;
    int nRows = 6;

    // Only rank 0 initializes the matrix and vector
    if(rank == 0){
      std::vector<std::vector<double>> mat = {
          { 1, 0,  0,  2,  0,  0},
          { 3, 2,  0,  1,  0,  0},
          { 0, 4,  3,  0,  0,  5},
          { 0, 0,  6,  4,  0,  0},
          { 0, 0,  0,  7,  5,  0},
          { 8, 0,  0,  0,  9,  6}
      };

      x = {1, 1, 1, 1, 1, 1};
      A.csr(mat);

      std::cout << "CSR values: ";
      for (auto v : A.values) std::cout << v << " ";
      std::cout << std::endl;
    }

    // Broadcast matrix dimensions to all ranks
    MPI_Bcast(&A.nRows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&A.nCols, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Broadcast CSR structure sizes
    int values_size, colIdx_size, rowIdx_size;
    if(rank == 0){
        values_size = A.values.size();
        colIdx_size = A.colIdx.size();
        rowIdx_size = A.rowIdx.size();
    }
    MPI_Bcast(&values_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&colIdx_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&rowIdx_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Resize and broadcast CSR arrays and x
    if(rank != 0){
        A.values.resize(values_size);
        A.colIdx.resize(colIdx_size);
        A.rowIdx.resize(rowIdx_size);
        x.resize(A.nCols);
    }
    MPI_Bcast(A.values.data(), values_size, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(A.colIdx.data(), colIdx_size, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(A.rowIdx.data(), rowIdx_size, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(x.data(), A.nCols, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Partition nnz among ranks
    int global_nnz = values_size;
    int nnz_per_rank = (global_nnz + world_size - 1) / world_size;
    int nnz_start = rank * nnz_per_rank;
    int nnz_end = std::min(global_nnz, (rank + 1) * nnz_per_rank);

    std::vector<double> y_local(A.nRows, 0.0);

    int row = binary_search_thread(nnz_start, A.nRows, A.rowIdx.data());

    for (int i = nnz_start; i < nnz_end; ++i) {
        while (i >= A.rowIdx[row + 1]) ++row;
        y_local[row] += A.values[i] * x[A.colIdx[i]];
    }

    // Reduce partial results into y_global
    std::vector<double> y_global(A.nRows, 0.0);
    MPI_Allreduce(MPI_IN_PLACE, y_local.data(), A.nRows, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    if(rank == 0){
        std::cout << "Output y: ";
        for (auto v : y_local) std::cout << v << " ";
        std::cout << std::endl;
    }

    MPI_Finalize();
    return 0;
}