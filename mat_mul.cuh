#pragma once
/*******************************HEADERS*******************************/

#include "helper.h"

#include "CPU_matmul.cu"
#include "naive_matmul.cu"
#include "tiled_matmul.cu"
#include "tiled_f4_matmul.cu"
#include "tensor_cores_matmul.cu"
//#include "tiled_f4_async_matmul.cu"
#include "cuBLAS_matmul.cu"
#include "tensor_cores_async.cu"


/*******************************HELPERS*******************************/

__host__ void title(std::string msg){
    std::cout << "\n-------------------------" << msg << "-------------------------\n\n" << std::endl;
};


//Returns the elapsed time in miliseconds
template<typename Fn>
__host__ float TIMER( Fn fn ){

    auto start = std::chrono::high_resolution_clock::now();

    fn();

    auto end   = std::chrono::high_resolution_clock::now();

    std::chrono::duration<float> seconds = end - start;

    return 1000 * seconds.count();
};


template<typename T>
__host__ std::tuple<T*, T*, T*> create_device_matrices( T* matrix_A, T* matrix_B, T* matrix_C, int rowsA, int colsA, int colsB ){

    T *d_matrixA, *d_matrixB, *d_matrixC;

    CUDA_CHECK( cudaMalloc( reinterpret_cast<void**>(&d_matrixA), rowsA*colsA*sizeof(T) ), "Allocating matrix A in device" );
    CUDA_CHECK( cudaMalloc( reinterpret_cast<void**>(&d_matrixB), colsB*colsA*sizeof(T) ), "Allocating matrix B in device" );
    CUDA_CHECK( cudaMalloc( reinterpret_cast<void**>(&d_matrixC), rowsA*colsB*sizeof(T) ), "Allocating matrix_test in device" );

    CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>(d_matrixA), reinterpret_cast<void*>(matrix_A), rowsA*colsA*sizeof(T), cudaMemcpyHostToDevice ), "Copying memory of matrix A" );
    CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>(d_matrixB), reinterpret_cast<void*>(matrix_B), colsB*colsA*sizeof(T), cudaMemcpyHostToDevice ), "Copying memory of matrix B" );

    return std::tuple<T*, T*, T*>( d_matrixA, d_matrixB, d_matrixC );
};


/*******************************KERNELS*******************************/

//Tester for matrix multiplication
template<typename T>
__host__ void check_matmul( T* matrixToTest, T* solutionMatrix, size_t size ){

    for(size_t i{}; i < size; ++i){
        if(abs(matrixToTest[i] - solutionMatrix[i]) > TOLERANCE){
            std::cout << "\nERROR, SOLUTIONS DONT MATCH AT INDEX " << i
            <<"\nReal value -> " << solutionMatrix[i]
            <<"\nCompute value -> " << matrixToTest[i]
            << std::endl;
            return;
        };
    };

    std::cout << "\nSOLUTION CHECKED" << std::endl;
};


/*******************************MAIN*******************************/
__host__ int main();