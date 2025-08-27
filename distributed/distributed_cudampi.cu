#include <mpi.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>
#include <algorithm>

#define N 8

// CUDA kernel: each thread computes one row in [row_start, row_end)
__global__ void spmv_csr_rowrange(
    int row_start, int row_end,
    const int* rowPtr, const int* colIdx, const float* vals,
    const float* x, float* y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x + row_start;
    if (row < row_end) {
        float sum = 0.0f;
        for (int j = rowPtr[row]; j < rowPtr[row+1]; ++j)
            sum += vals[j] * x[colIdx[j]];
        y[row] = sum;
    }
}

// Helper: binary search to find row for a given nnz index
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // 1. Get local rank for GPU assignment
    MPI_Comm local_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
    int local_rank;
    MPI_Comm_rank(local_comm, &local_rank);

    // 2. Assign GPU based on local_rank
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    cudaSetDevice(local_rank % device_count);

    std::cout << "MPI world_rank " << world_rank << " is using GPU " << local_rank % device_count << std::endl;

    // 3. Create Cartesian communicator for domain topology
    int dims[1] = {world_size};
    int periods[1] = {1}; // periodic boundary (ring)
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, 0, &cart_comm);

    int cart_rank, cart_coords;
    MPI_Comm_rank(cart_comm, &cart_rank);
    MPI_Cart_coords(cart_comm, cart_rank, 1, &cart_coords);

    // Get neighbors in the Cartesian topology
    int left, right;
    MPI_Cart_shift(cart_comm, 0, 1, &left, &right);

    // Allocate device memory for ring exchange (demo)
    float* d_data;
    cudaMalloc(&d_data, N * sizeof(float));

    // Initialize device array with rank ID
    float h_data[N];
    for (int i = 0; i < N; ++i) h_data[i] = static_cast<float>(cart_rank);
    cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    MPI_Barrier(cart_comm);

    // Prepare for non-blocking send/recv with neighbors
    float* d_recv;
    cudaMalloc(&d_recv, N * sizeof(float));
    MPI_Request send_req, recv_req;

    MPI_Irecv(d_recv, N, MPI_FLOAT, left, 0, cart_comm, &recv_req);
    MPI_Isend(d_data, N, MPI_FLOAT, right, 0, cart_comm, &send_req);

    MPI_Wait(&recv_req, MPI_STATUS_IGNORE);
    MPI_Wait(&send_req, MPI_STATUS_IGNORE);

    // Copy received data to host and print
    float h_recv[N];
    cudaMemcpy(h_recv, d_recv, N * sizeof(float), cudaMemcpyDeviceToHost);
    std::cout << "Cart rank " << cart_rank << " received from " << left << ": ";
    for (int i = 0; i < N; ++i) std::cout << h_recv[i] << " ";
    std::cout << std::endl;

    // --- SpMV Section (assume all ranks have full CSR and x) ---

    // Example CSR matrix and vector (for demonstration)
    // In practice, broadcast or distribute these as in your CPU code
    int nRows = 6, nCols = 6;
    int h_rowPtr[7] = {0, 2, 5, 9, 13, 16, 19};
    int h_colIdx[19] = {0,3,0,1,3,1,2,5,5,2,3,5,2,3,4,0,4,4,5};
    float h_vals[19] = {1,2,3,2,1,4,3,5,5,6,4,0,7,5,0,8,9,6,6};
    float h_x[6] = {1,1,1,1,1,1};

    int global_nnz = 19;

    // Partition rows among ranks (row-wise partitioning)
    int rows_per_rank = (nRows + world_size - 1) / world_size;
    int row_start = world_rank * rows_per_rank;
    int row_end = std::min(nRows, (world_rank + 1) * rows_per_rank);

    // Copy CSR arrays and x to device
    int *d_rowPtr, *d_colIdx;
    float *d_vals, *d_x, *d_y;
    cudaMalloc(&d_rowPtr, (nRows+1)*sizeof(int));
    cudaMalloc(&d_colIdx, global_nnz*sizeof(int));
    cudaMalloc(&d_vals, global_nnz*sizeof(float));
    cudaMalloc(&d_x, nCols*sizeof(float));
    cudaMalloc(&d_y, nRows*sizeof(float));
    cudaMemcpy(d_rowPtr, h_rowPtr, (nRows+1)*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, h_colIdx, global_nnz*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vals, h_vals, global_nnz*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, nCols*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0, nRows*sizeof(float));

    // Launch kernel: each thread computes one row in [row_start, row_end)
    int rows_to_compute = row_end - row_start;
    int threads = 128;
    int blocks = (rows_to_compute + threads - 1) / threads;
    spmv_csr_rowrange<<<blocks, threads>>>(
        row_start, row_end, d_rowPtr, d_colIdx, d_vals, d_x, d_y);

    // Copy y back to host
    float* h_y = new float[nRows];
    cudaMemcpy(h_y, d_y, nRows*sizeof(float), cudaMemcpyDeviceToHost);

    // Allreduce to sum partial y vectors across ranks
    MPI_Allreduce(MPI_IN_PLACE, h_y, nRows, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);

    if (world_rank == 0) {
        std::cout << "Output y: ";
        for (int i = 0; i < nRows; ++i) std::cout << h_y[i] << " ";
        std::cout << std::endl;
    }

    // Cleanup
    cudaFree(d_data);
    cudaFree(d_recv);
    cudaFree(d_rowPtr); cudaFree(d_colIdx); cudaFree(d_vals);
    cudaFree(d_x); cudaFree(d_y);
    delete[] h_y;
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}