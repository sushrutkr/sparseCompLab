import numpy as np
import ctypes

nx = 300
ny = 400
nz = 200

spgemm = ctypes.CDLL('./libspgemm.so')
spgemm.spgemm_dense.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
]

# Create dense matrices (not CSR)
A = np.random.rand(nx, ny).astype(np.float32)
B = np.random.rand(ny, nz).astype(np.float32)

# Prepare output matrix C (shape nx x nz)
C = np.zeros((nx, nz), dtype=np.float32)

# Call your C++/CUDA dense matrix multiplication function
spgemm.spgemm_dense(
    nx, ny, nz,
    A.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    B.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    C.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
)

# Reference result using NumPy
C_ref = A @ B

# Compare your C++/CUDA result with NumPy
print("Max abs diff:", np.max(np.abs(C - C_ref)))
print("C shape:", C.shape)
print("Reference shape:", C_ref.shape)