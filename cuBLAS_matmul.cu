#include "helper.h"
#include <cublas_v2.h>

//Helper for checking the cuda functions
__host__ void _cublas_check(cublasStatus_t err, std::string msg, std::string call, std::string file, int line){

    if(err != CUBLAS_STATUS_SUCCESS){
        std::cerr 
        << "\nError        -> " << msg
        << "\nCUBLAS Error -> " << cublasGetStatusString(err)
        << "\nCall         -> " << call
        << "\nFile         -> " << file
        << "\nLine         -> " << line 
        << std::endl;

        //Cleaning the device
        cudaDeviceReset();

        exit(EXIT_FAILURE);
    };
};

#define CUBLAS_CHECK(call, msg) _cublas_check(call, msg, #call, __FILE__, __LINE__)

template <typename Fn>
__host__ float CUBLAS_TIMER( Fn fn, std::string msg ){

    cudaEvent_t start, end;

    CUDA_CHECK( cudaEventCreate(&start), "Creating start event" );
    CUDA_CHECK( cudaEventCreate(&end  ), "Creating end   event" );

    CUDA_CHECK( cudaEventRecord(start), "Recording start event" );

    //Launching the kernel
    CUBLAS_CHECK( fn(), "Launching cublas kernel");

    CUDA_CHECK( cudaGetLastError(), msg );

    CUDA_CHECK( cudaEventRecord(end), "Recording end event" );
    CUDA_CHECK( cudaEventSynchronize(end), "Syncronizing end event" );

    float ms{};

    CUDA_CHECK( cudaEventElapsedTime(&ms, start, end), "Recording elapsed time" );

    return ms;
};


__host__ std::tuple<float, float> cuBLAS_matmul( 
    float* matrixA, 
    float* matrixB, 
    float* matrixSol, 
    size_t rowsA, 
    size_t colsA, 
    size_t rowsB, 
    size_t colsB 
){
    cudaEvent_t start, end;

    float ms_whole;
    std::vector<float> ms_compute(N_WARMUP, N_WARMUP);

    CUDA_CHECK(cudaEventCreate(&start), "Creating event");
    CUDA_CHECK(cudaEventCreate(&end), "Creating event");

    CUDA_CHECK(cudaEventRecord(start), "Recording event");

    cublasHandle_t handle;

    CUBLAS_CHECK(cublasCreate_v2(&handle), "Crating handle");

    float a{1.0};
    float b{0.0};

    for(int i{}; i < N_WARMUP; ++i){
        ms_compute[i] = CUBLAS_TIMER( [&]() -> cublasStatus_t { return cublasSgemm(
                    handle,
                    CUBLAS_OP_N, CUBLAS_OP_N,
                    colsB, rowsA, colsA,
                    &a, matrixB, colsB,
                    matrixA, colsA,
                    &b, matrixSol, colsB 
                );
            }, //lambda
        "Launching kernel of gemm"); //CUBLAS_TIMER
    }; //for(int i{}; i < N_WARMUP; ++i)

    CUBLAS_CHECK(cublasDestroy_v2(handle), "Destroying handle");

    CUDA_CHECK(cudaEventRecord(end), "Recording event");
    CUDA_CHECK(cudaEventSynchronize(end), "Syncronizing device");

    CUDA_CHECK(cudaEventElapsedTime(&ms_whole, start, end), "Calculating elapsed time");

    CUDA_CHECK(cudaEventDestroy(start), "Destroying event");
    CUDA_CHECK(cudaEventDestroy(end), "Destroying event");

    return std::tuple<float, float>( ms_whole, ms_compute[N_WARMUP/2] );
};
