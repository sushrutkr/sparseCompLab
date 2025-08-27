# Compiler and flags
MPICXX = mpic++
CXXFLAGS = -O2 -std=c++11

# Target
TARGET = distributed_mpi

# Source files
SRCS = distributed_mpi.cpp

all: $(TARGET)

$(TARGET): $(SRCS)
		$(MPICXX) $(CXXFLAGS) -o $(TARGET) $(SRCS)

run: all
	mpirun -np 3 ./$(TARGET)

clean:
		rm -f $(TARGET)