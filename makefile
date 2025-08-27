# sparseLib

NVCC = nvcc
SRC = main.cu src/kernel.cu src/matrix_format_conversion.cu src/SpMV.cu src/SpSV.cu
INCLUDES = -Iheader # this helped me to void using #include "header/..."
TARGET = libsparse.so

default:
	$(NVCC) $(INCLUDES) -Xcompiler -fPIC -shared -o $(TARGET) $(SRC)

clean:
	rm -f $(TARGET)