// #include <string>
// #include <vector>
// #include <iostream>
// #include <cuda_runtime.h>
// #include <stdexcept>  // for standard exceptions

// #include "definition.cuh"
// #include "kernel.cuh"
// #include "utils.cuh"

// //For Ay = x (A can be upper or lower triangular matrix)
// template<valPrecision M, valPrecision V, idxPrecision I>
// void SpSV_Main(
//   int matRows,
//   int matCols,
//   void* mat, //void is generic could assume anything
//   void* x,
//   void* y,
//   int L_or_U
// ){

//   int L = 0;
//   int U = 1;
//   using matType = typename PrecisionTrait<M>::datatype;
//   using vecType = typename PrecisionTrait<V>::datatype;
//   using idxType = typename IdxTrait<I>::datatype;

//   // Print raw mat data as a flat array
//   std::cout << "mat (raw): ";
//   matType* mat_ptr = static_cast<matType*>(mat);
//   for (int i = 0; i < matRows * matCols; ++i) {
//       std::cout << mat_ptr[i] << " ";
//   }
//   std::cout << std::endl;

  
//   vector_host<idxType, vecType> h_x(matCols, static_cast<vecType*>(x)); //vec_in comes in as void so casting to type
//   vector_host<idxType, vecType> h_y(matRows, static_cast<vecType*>(y));
//   vector_device<idxType, vecType> d_x(&h_x);
//   vector_device<idxType, vecType> d_y(&h_y);

//   matrix_host<idxType, matType> h_mat(static_cast<matType*>(mat), matRows, matCols);
//   matrix_device<idxType, matType> d_mat(matRows, matCols, &h_mat);

//   //Code to convert CSR to ELL
//   int max_nnz_per_row = 0;
//   for (int row = 0; row < h_mat.nRows; ++row){
//     max_nnz_per_row = std::max(max_nnz_per_row, h_mat.rowIdx[row+1] - h_mat.rowIdx[row]);
//   }

//   std::vector<vecType> ell_val(h_mat.nRow*max_nnz_per_row, 0);
//   std::vector<idxType> ell_col(h_mat.nRow*max_nnz_per_row, 0);

//   for (int row = 0; row < h_mat.nRows; ++row){
//     //gives the idx of col and val to obtain data
//     int rowStart = h_mat.rowIdx[row];
//     int rowEnd = h_mat.rowIdx[row+1];

//     int nnz_filled = 0;
//     for (int col = rowStart; col < rowEnd; col++){
//       int idx = row*max_nnz_per_row + col
//       if (nnz_filled < max_nnz_per_row){
//         ell_val[idx] = h_mat.vals[col];
//         ell_col[idx] = h_mat.colIdx[col];
//       } else {
//         ell_val[idx] = 0;
//         ell_col[idx] = 0;
//       }
//       nnz_filled++;
//     }
//   }
  
//   print_list("ell_col : ", ell_col);
//   print_list("ell_val : ", ell_val);

//   if (L_or_U == L){
//     // Forward Implementation
//     h_y[0] = h_x[0]/h_mat.vals[h_mat.rowIdx[0]]; 

//     for(int row = 1; row < h_mat.nRows; ++row){
//       vecType fma = static_cast<vecType>(0);
//       vecType divisor = static_cast<vecType>(0);
//       for (int j = h_mat.rowIdx[row]; j < h_mat.rowIdx[row+1]; ++j ){
//         if (row == h_mat.colIdx[j]) divisor = h_mat.vals[j];
        
//         if (h_mat.colIdx[j] < row){
//           fma += h_x[h_mat.colIdx[j]] * h_mat.vals[j];
//         }  
//       }
//       h_y[row] = (h_x[row] - fma)/divisor;
//     }

//   } else {
//     //backward Implementation
//   }

//   d_x.copy_to_host(&h_x);
//   d_y.copy_to_host(&h_y);
//   d_mat.copy_to_host(&h_mat);

//   print_list("h_x (from device): ", h_x.vec);
//   print_list("h_y (from device): ", h_y.vec);
//   print_list("h_mat.vals: ", h_mat.vals);
//   print_list("h_mat.colIdx: ", h_mat.colIdx);
//   print_list("h_mat.rowIdx: ", h_mat.rowIdx);
// }

// //non type instantiation
// template void SpSV_Main<valPrecision::Float, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*, int);
// template void SpSV_Main<valPrecision::Double, valPrecision::Float, idxPrecision::Int32>(int, int, void*, void*, void*, int);
// // See example of type instantiation in utils