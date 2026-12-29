#pragma once

#include <iostream>
#include <cuda_runtime.h>
#include <chrono>
#include <algorithm>
#include <tuple>
#include <vector>
#include <cmath>
#include <cuda_fp16.h>
#include <mma.h>

#ifndef TILE
    #define TILE 32
#endif

#ifndef N_WARMUP
    #define N_WARMUP 11
#endif

template<typename T>
struct alignas(4 * sizeof(T)) T_4 { T x, y, z, w; };

#ifndef TOLERANCE
    #define TOLERANCE 0.1
#endif

//Helper for checking the cuda functions
__host__ void _cuda_check(cudaError_t err, std::string msg, std::string call, std::string file, int line){

    if(err != cudaSuccess){
        std::cerr 
        << "\nError      -> " << msg
        << "\nCUDA Error -> " << cudaGetErrorString(err)
        << "\nCall       -> " << call
        << "\nFile       -> " << file
        << "\nLine       -> " << line 
        << std::endl;

        //Cleaning the device
        cudaDeviceReset();

        exit(EXIT_FAILURE);
    };
};

#define CUDA_CHECK(call, msg) _cuda_check(call, msg, #call, __FILE__, __LINE__)


//Returns the elapsed time in miliseconds, syncronizes and checks the kernel
template <typename Fn>
__host__ float CUDA_TIMER( Fn fn, std::string msg ){

    cudaEvent_t start, end;

    CUDA_CHECK( cudaEventCreate(&start), "Creating start event" );
    CUDA_CHECK( cudaEventCreate(&end  ), "Creating end   event" );

    CUDA_CHECK( cudaEventRecord(start), "Recording start event" );

    //Launching the kernel
    fn();

    CUDA_CHECK( cudaGetLastError(), msg );

    CUDA_CHECK( cudaEventRecord(end), "Recording end event" );
    CUDA_CHECK( cudaEventSynchronize(end), "Syncronizing end event" );

    float ms{};

    CUDA_CHECK( cudaEventElapsedTime(&ms, start, end), "Recording elapsed time" );

    return ms;
};