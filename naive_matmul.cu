#include "helper.h"

template<typename T>
__global__ void GPU_matmul_kernel( T* matrixA, T* matrixB, T* matrixSol, size_t rowsA, size_t colsA, size_t rowsB, size_t colsB ){

    auto idx = threadIdx.x + blockDim.x*blockIdx.x;
    auto jdx = threadIdx.y + blockDim.y*blockIdx.y;

    if(jdx < rowsA && idx < colsB){
        T sum{};
        for(int k{}; k < colsA; ++k){
            sum += matrixA[jdx*colsA + k] * matrixB[k*colsB + idx];
        };
        matrixSol[jdx*colsB + idx] = sum;

    };
};


template<typename T>
__host__ float GPU_matmul( T* matrixA, T* matrixB, T* matrixSol, size_t rowsA, size_t colsA, size_t rowsB, size_t colsB ){
   
    if (colsA != rowsB) {
        std::cerr << "Error, dimentions dont match" << std::endl; 
        exit(EXIT_FAILURE);
    };

    if constexpr (N_WARMUP < 2) {
        std::cerr << "Error, N_WARMUP too small" << std::endl;
        exit(EXIT_FAILURE);
    };

    dim3 threadsPerBlock{ 32, 32, 1 };
    dim3 blocksPerGrid{ 
        static_cast<unsigned int>( (rowsA + threadsPerBlock.x -1) / threadsPerBlock.x ), 
        static_cast<unsigned int>( (colsB + threadsPerBlock.y -1) / threadsPerBlock.y ), 
        1 
    };

    std::vector<float> time(N_WARMUP, N_WARMUP);
    for(unsigned short i{}; i < N_WARMUP; ++i){
        time[i] = CUDA_TIMER( [&]() -> void { 
                GPU_matmul_kernel<<<blocksPerGrid, threadsPerBlock>>>( 
                    matrixA, 
                    matrixB, 
                    matrixSol, 
                    rowsA, 
                    colsA, 
                    rowsB, 
                    colsB 
                ); //GPU_matmul_kernel<<<blocksPerGrid, threadsPerBlock>>>
            }, "Launching GPU kernel" 
        ); //CUDA_TIMER
    }; //for(unsigned short i{}; i < 10; ++i)

    std::sort(time.begin(), time.end());

    return time[static_cast<unsigned int>(N_WARMUP / 2)]; //mean
};
