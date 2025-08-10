# sparseCompLab

A CUDA-based library for experimenting with sparse matrix computations, including custom implementations of Sparse Matrix-Vector Multiplication (SpMV) and support for multiple sparse matrix formats. This is mostly a concept revision platform to practice kernel, formats and basic C++ library management techniques.

## Directory Structure

```
sparseCompLab/
│
├── header/           # CUDA/C++ header files (definitions, templates)
├── src/              # CUDA/C++ source files (kernels, main logic)
├── tests/            # Python test scripts
├── readme.md         # This file
```

## Getting Started

### Prerequisites

- CUDA NVHPC Compiler

### Build

From the project root:

```bash
make default
```
Or, for a simple compile:
```bash
nvcc -shared -o libsparse.so src/*.cu -Iheader
```

### Usage

#### From C++

Include the headers and link against `libsparse.so` in your project.

#### From Python

Example (using ctypes):

```python
import ctypes
import numpy as np

sparse = ctypes.CDLL('./libsparse.so')
# Prepare your matrix/vector data as numpy arrays
# Call the exported SpMV function via ctypes
```

See `tests/test_spmv.py` for a full example.

## Supported Sparse Formats

- **CSR (Compressed Sparse Row)**
- (Planned) COO, ELL, HYB

## Contributing

Pull requests and issues are welcome! Please open an issue to discuss major changes.

## License

MIT License

## References