# Activate env - source ../Desktop/myenv/bin/activate
# Run - python3 test_spmv.py
# nsys profile -o spmv_nsys_report python3 test_spmv.py
# ncu --set full --target-processes all -o spmv_ncu_report python3 test_spmv.py

import numpy as np
import ctypes
from scipy.sparse import random as sparse_random

np.random.seed(42)  # Set NumPy random seed
rng = np.random.default_rng(42)  # Create a reproducible random generator for SciPy

sparseLib = ctypes.CDLL('./libsparse.so')
sparseLib.SpMV.argtypes = [
    ctypes.c_int,                        
    ctypes.c_int,  
    ctypes.c_int,                        
    ctypes.POINTER(ctypes.c_double),      
    ctypes.c_int,       
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),      
]

nx = 121
ny = 7123

density = 0.2
A_sparse = sparse_random(nx, ny, density=density, format='csr', dtype=np.float64, random_state=rng)

A = A_sparse.toarray()

x = np.ones(ny, dtype=np.float32)
y = np.zeros(nx, dtype=np.float32)
y_ref = A @ x

sparseLib.SpMV(
    1,
    nx,
    ny,
    A.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    0,
    x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    y.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
)

# print("A:")
# print(A)
# print("y:")
# print(y)
# print("y_ref:")
# print(y_ref)
if np.allclose(y, y_ref, atol=1e-5):
    print("Validation PASSED!")
else:
    print("Validation FAILED!")
