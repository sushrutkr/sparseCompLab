import numpy as np
import ctypes
from scipy.sparse import random as sparse_random


nx = 5000
ny = 5000

density = 0.2
A_sparse = sparse_random(nx, ny, density=density, format='csr', dtype=np.float64)
A = A_sparse.toarray()

# Ensure matrix is square and non-singular for triangular solve
A_tri = np.tril(A)
# Add diagonal dominance to avoid singular matrix
A_tri += np.eye(nx) * 1

b = np.ones(nx, dtype=np.float32)
x = np.zeros(nx, dtype=np.float32)
x_ref = np.linalg.solve(A_tri, b)

sptrsv = ctypes.CDLL('./libsparse.so')
sptrsv.SpSV.argtypes = [
    ctypes.c_int,  # matrix type (e.g., 1 for double)
    ctypes.c_int,  # nrows
    ctypes.c_int,  # ncols
    ctypes.POINTER(ctypes.c_double),  # matrix data
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),  # rhs vector (b)
    ctypes.POINTER(ctypes.c_float),  # solution vector (x)
    ctypes.c_int,  # upper (1) or lower (0)
]
sptrsv.SpSV(
    1, 
    nx,
    ny,
    A_tri.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    0,
    b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    1  # 1 for upper, 0 for lower
)

print("A:\n", A)
print("A_tri (upper triangular):\n", A_tri)
print("Reference solution x_ref:\n", x_ref)
print("Library solution x:\n", b)

if np.allclose(x, x_ref, atol=1e-5):
    print("Validation PASSED!")
else:
    print("Validation FAILED!")