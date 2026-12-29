#include "helper.h"

template<typename T>
__global__ void GPU_matmul_kernel_tiled(
    const T* __restrict__ matrixA, 
    const T* __restrict__ matrixB, 
    T* __restrict__ matrixSol, 
    size_t rowsA, 
    size_t colsA, 
    size_t rowsB,
    size_t colsB 
){

    //On each tile, the elements are given by the local thread id
    auto itdx = threadIdx.x; //El que más rápido cambia, hilos dentro de un wrap
    auto jtdx = threadIdx.y;

    auto colIdxB = blockIdx.x*TILE + itdx;
    auto rowIdxA = blockIdx.y*TILE + jtdx;

    //We prepare the sub matrices
    __shared__ T A[TILE][TILE];
    __shared__ T B[TILE][TILE];

    T sum{};

    for(size_t k{}; k < (colsA + TILE -1)/TILE; ++k){
        //We load each matrix into shared memory

        auto colIdxA = k         *TILE + itdx;
      //auto colIdxB = blockIdx.x*TILE + itdx;

        auto rowIdxB = k         *TILE + jtdx;
      //auto rowIdxA = blockIdx.y*TILE + jtdx;

        A[jtdx][itdx] = (colIdxA < colsA && rowIdxA < rowsA) ? matrixA[rowIdxA*colsA + colIdxA] : static_cast<T>(0);
        B[jtdx][itdx] = (colIdxB < colsB && rowIdxB < rowsB) ? matrixB[rowIdxB*colsB + colIdxB] : static_cast<T>(0);
        __syncthreads();

        //We calculate each element
        #pragma unroll
        for(unsigned short h{}; h < TILE; ++h){
            sum += A[jtdx][h] * B[h][itdx];
        };
        __syncthreads();

    };

    if(rowIdxA < rowsA && colIdxB < colsB) matrixSol[rowIdxA*colsB + colIdxB] = sum;

};


template<typename T>
__host__ float GPU_matmul_tiled( 
    T* matrixA, 
    T* matrixB, 
    T* matrixSol, 
    size_t rowsA, 
    size_t colsA, 
    size_t rowsB, 
    size_t colsB 
){
   
    if (colsA != rowsB) {
        std::cerr << "Error, dimentions dont match" << std::endl; 
        exit(EXIT_FAILURE);
    };

    if constexpr (TILE > 32 || TILE < 0) {
        std::cerr << "Error, TILE too big or too small" << std::endl;
        exit(EXIT_FAILURE);
    };

    if constexpr (N_WARMUP < 2) {
        std::cerr << "Error, N_WARMUP too small" << std::endl;
        exit(EXIT_FAILURE);
    };

    dim3 threadsPerBlock{ TILE, TILE, 1 };
    dim3 blocksPerGrid{ 
        static_cast<unsigned int>( (rowsA + threadsPerBlock.x -1) / threadsPerBlock.x ), 
        static_cast<unsigned int>( (colsB + threadsPerBlock.y -1) / threadsPerBlock.y ), 
        1 
    };

    std::vector<float> time(N_WARMUP, N_WARMUP);
    for(unsigned short i{}; i < N_WARMUP; ++i){
        time[i] = CUDA_TIMER( [&]() -> void { 
                GPU_matmul_kernel_tiled<<<blocksPerGrid, threadsPerBlock>>>( 
                    matrixA, 
                    matrixB, 
                    matrixSol, 
                    rowsA, 
                    colsA, 
                    rowsB, 
                    colsB 
                ); //GPU_matmul_kernel_tiled<<<blocksPerGrid, threadsPerBlock>>>
            }, "Launching GPU tiled kernel" 
        ); //CUDA_TIMER
    }; //for(unsigned short i{}; i < 10; ++i)

    std::sort(time.begin(), time.end());

    return time[static_cast<unsigned int>(N_WARMUP / 2)]; //mean
};
