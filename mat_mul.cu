/*
On this program will be performed a matrix multiplication, first with a CPU approach, then
with a naive CUDA kernel and finally a tiled optimized kernel (I hope so)

For simplicity, all matrices will be expected to be square
*/


#include "mat_mul.cuh"

#ifndef N
    #define N 500 // not perfect numbers
#endif

using element_matrix = float;


__host__ int main(){

    size_t size = N*N;

    title("");
    title("");
    title("STARTING NEW PROGRAM");
    title("");
    title("");

    //We create the matrices
    title("Creating matrices");

    std::cout 
    <<  "Number of rows and columns ----> " << N
    <<"\nNumber of elements ------------> " << size
    <<"\nSize (Mb) ---------------------> " << size*sizeof(element_matrix) / 1024 / 1024
    <<"\nSize of all three matrix (Mb) -> " << 3*size*sizeof(element_matrix) / 1024 / 1024 
    <<"\nNumber of warmup passes -------> " << N_WARMUP
    <<"\nTolerance ---------------------> " << TOLERANCE
    <<"\nTile size ---------------------> " << TILE
    << std::endl;

    element_matrix* matrixA         = new element_matrix[size];
    element_matrix* matrixB         = new element_matrix[size];

    element_matrix* matrix_test     = new element_matrix[size];
    element_matrix* solution_matrix = new element_matrix[size];

    for(size_t i{}; i < N*N; ++i) matrixA[i] = i%7 + 5;
    for(size_t i{}; i < N*N; ++i) matrixB[i] = i%8 + 6;

    auto [d_matrixA, d_matrixB, d_matrix_test] = create_device_matrices(matrixA, matrixB, matrix_test, N, N, N);

    /*******************************CPU*******************************/
    title("Computing CPU solution");
    auto ms_CPU = TIMER( [&]() -> void {CPU_matmul(matrixA, matrixB, solution_matrix, N, N, N, N);} );
    std::cout 
    <<"\nTiempo en cálculo CPU (ms) ----> " << ms_CPU 
    << std::endl;

    /*******************************GPU NAIVE*******************************/
    title("Computing naive GPU solution");
    CUDA_CHECK( cudaMemset( reinterpret_cast<void*>(d_matrix_test), 0, N*N*sizeof(element_matrix) ), "Setting the matrix test to 0" );
    auto ms_GPU_naive = GPU_matmul(d_matrixA, d_matrixB, d_matrix_test, N, N, N, N);
    CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>(matrix_test), reinterpret_cast<void*>(d_matrix_test), N*N*sizeof(element_matrix), cudaMemcpyDeviceToHost ), "Copying memory of matrix test" );
    
    std::cout 
    <<"\nTiempo en cálculo GPU (ms) ----> " << ms_GPU_naive 
    <<"\nSpeedup -----------------------> " << 100 * (ms_CPU - ms_GPU_naive) / ms_CPU << "%" 
    << std::endl;

    title("Checking GPU solution");
    check_matmul(matrix_test, solution_matrix, size);


    /*******************************GPU TILED*******************************/
    title("Computing tiled GPU solution");
    CUDA_CHECK( cudaMemset( reinterpret_cast<void*>(d_matrix_test), 0, N*N*sizeof(element_matrix) ), "Resetting the matrix test to 0" );
    auto ms_GPU_tiled = GPU_matmul_tiled(d_matrixA, d_matrixB, d_matrix_test, N, N, N, N); //warmup
    CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>(matrix_test), reinterpret_cast<void*>(d_matrix_test), N*N*sizeof(element_matrix), cudaMemcpyDeviceToHost ), "Copying memory of matrix test" );
    
    std::cout 
    <<"\nTiempo GPU tiled (ms) ---------> " << ms_GPU_tiled 
    <<"\nSpeedup -----------------------> " << 100 * (ms_CPU - ms_GPU_tiled) / ms_CPU << "%" 
    <<"\nSpeedup from naive cuda -------> " << 100 * (ms_GPU_naive - ms_GPU_tiled) / ms_GPU_naive << "%" 
    << std::endl;

    title("Checking GPU solution");
    check_matmul(matrix_test, solution_matrix, size);

    /*******************************GPU wmma async*******************************/
    title("Computing wmma solution");
    CUDA_CHECK( cudaMemset( reinterpret_cast<void*>(d_matrix_test), 0, N*N*sizeof(element_matrix) ), "Resetting the matrix test to 0" );
    
    auto ms_wmma = GPU_wmma(d_matrixA, d_matrixB, d_matrix_test, N, N, N, N); //warmup
    CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>(matrix_test), reinterpret_cast<void*>(d_matrix_test), N*N*sizeof(element_matrix), cudaMemcpyDeviceToHost ), "Copying memory of matrix test" );
    
    std::cout 
    <<"\nTiempo GPU wmma (ms) ----------> " << ms_wmma
    <<"\nSpeedup -----------------------> " << 100 * (ms_CPU - ms_wmma) / ms_CPU << "%" 
    <<"\nSpeedup from naive cuda -------> " << 100 * (ms_GPU_naive - ms_wmma) / ms_GPU_naive << "%" 
    <<"\nSpeedup from tiled cuda -------> " << 100 * (ms_GPU_tiled - ms_wmma) / ms_GPU_tiled << "%" 
    << std::endl;

    title("Checking GPU solution");
    check_matmul(matrix_test, solution_matrix, size);

    /*******************************GPU f4 tiled*******************************/
    title("Computing tiled f4 GPU solution");
    CUDA_CHECK( cudaMemset( reinterpret_cast<void*>(d_matrix_test), 0, N*N*sizeof(element_matrix) ), "Resetting the matrix test to 0" );
    
    auto ms_GPU_tiled_f4 = GPU_matmul_tiled_f4(d_matrixA, d_matrixB, d_matrix_test, N, N, N, N); //warmup
    CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>(matrix_test), reinterpret_cast<void*>(d_matrix_test), N*N*sizeof(element_matrix), cudaMemcpyDeviceToHost ), "Copying memory of matrix test" );
    
    std::cout 
    <<"\nTiempo GPU tiled_f4 (ms) ------> " << ms_GPU_tiled_f4 
    <<"\nSpeedup -----------------------> " << 100 * (ms_CPU - ms_GPU_tiled_f4) / ms_CPU << "%" 
    <<"\nSpeedup from naive cuda -------> " << 100 * (ms_GPU_naive - ms_GPU_tiled_f4) / ms_GPU_naive << "%" 
    <<"\nSpeedup from tiled cuda -------> " << 100 * (ms_GPU_tiled - ms_GPU_tiled_f4) / ms_GPU_tiled << "%" 
    <<"\nSpeedup from wmma ----- -------> " << 100 * (ms_wmma - ms_GPU_tiled_f4) / ms_wmma << "%" 
    << std::endl;

    title("Checking GPU solution");
    check_matmul(matrix_test, solution_matrix, size);


    /*******************************GPU wmma async*******************************/
    title("Computing wmma async solution");
    CUDA_CHECK( cudaMemset( reinterpret_cast<void*>(d_matrix_test), 0, N*N*sizeof(element_matrix) ), "Resetting the matrix test to 0" );
    
    auto ms_wmma_async = GPU_wmma_async(d_matrixA, d_matrixB, d_matrix_test, N, N, N, N); //warmup
    CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>(matrix_test), reinterpret_cast<void*>(d_matrix_test), N*N*sizeof(element_matrix), cudaMemcpyDeviceToHost ), "Copying memory of matrix test" );
    
    std::cout 
    <<"\nTiempo GPU wmma (ms) ----------> " << ms_wmma_async
    <<"\nSpeedup -----------------------> " << 100 * (ms_CPU - ms_wmma_async) / ms_CPU << "%" 
    <<"\nSpeedup from naive cuda -------> " << 100 * (ms_GPU_naive - ms_wmma_async) / ms_GPU_naive << "%" 
    <<"\nSpeedup from tiled cuda -------> " << 100 * (ms_GPU_tiled - ms_wmma_async) / ms_GPU_tiled << "%"
    <<"\nSpeedup from wmma -------------> " << 100 * (ms_wmma - ms_wmma_async) / ms_wmma << "%"
    <<"\nSpeedup from tiled f4 ---------> " << 100 * (ms_GPU_tiled_f4 - ms_wmma_async) / ms_GPU_tiled_f4 << "%" 
    << std::endl;

    title("Checking GPU solution");
    check_matmul(matrix_test, solution_matrix, size);


    /*******************************GPU TILED f4 async*******************************/
    // title("Computing tiled f4 async GPU solution");
    // CUDA_CHECK( cudaMemset( reinterpret_cast<void*>(d_matrix_test), 0, N*N*sizeof(element_matrix) ), "Resetting the matrix test to 0" );
    
    // auto ms_GPU_tiled_f4_async = GPU_matmul_tiled_f4_async(d_matrixA, d_matrixB, d_matrix_test, N, N, N, N); //warmup
    // CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>(matrix_test), reinterpret_cast<void*>(d_matrix_test), N*N*sizeof(element_matrix), cudaMemcpyDeviceToHost ), "Copying memory of matrix test" );
    
    // std::cout << "\nTiempo en cálculo GPU tiled_f4 (ms) -> " << ms_GPU_tiled_f4_async 
    // << "\nSpeedup -> " << 100 * (ms_CPU - ms_GPU_tiled_f4_async) / ms_CPU << "%" 
    // << "\nSpeedup from naive cuda -> " << 100 * (ms_GPU_naive - ms_GPU_tiled_f4_async) / ms_GPU_naive << "%" 
    // << "\nSpeedup from tiled cuda -> " << 100 * (ms_GPU_tiled - ms_GPU_tiled_f4_async) / ms_GPU_tiled << "%"
    // << "\nSpeedup from tiled f4 cuda -> " << 100 * (ms_GPU_tiled_f4 - ms_GPU_tiled_f4_async) / ms_GPU_tiled_f4 << "%"  
    // << std::endl;

    // title("Checking GPU solution");
    // check_matmul(matrix_test, solution_matrix, size);


    /*******************************GPU cuBLAS*******************************/
    title("Computing cuBLAS solution");
    CUDA_CHECK( cudaMemset( reinterpret_cast<void*>(d_matrix_test), 0, N*N*sizeof(element_matrix) ), "Resetting the matrix test to 0" );
    
    auto [ms_cuBLAS, ms_cuBLAS_compute] = cuBLAS_matmul(d_matrixA, d_matrixB, d_matrix_test, N, N, N, N); //warmup
    CUDA_CHECK( cudaMemcpy( reinterpret_cast<void*>(matrix_test), reinterpret_cast<void*>(d_matrix_test), N*N*sizeof(element_matrix), cudaMemcpyDeviceToHost ), "Copying memory of matrix test" );
    
    std::cout << "\n\nWHOLE OPERATION" << std::endl;

    std::cout 
    <<"\nTiempo en cálculo cuBLAS (ms) -> " << ms_cuBLAS 
    <<"\nSpeedup -----------------------> " << 100 * (ms_CPU - ms_cuBLAS ) / ms_CPU << "%" 
    <<"\nSpeedup from naive cuda -------> " << 100 * (ms_GPU_naive - ms_cuBLAS ) / ms_GPU_naive << "%" 
    <<"\nSpeedup from wmma -------------> " << 100 * (ms_wmma - ms_cuBLAS) / ms_wmma << "%"
    <<"\nSpeedup from tiled cuda -------> " << 100 * (ms_GPU_tiled - ms_cuBLAS ) / ms_GPU_tiled << "%"
    <<"\nSpeedup from wmma async -------> " << 100 * (ms_wmma_async - ms_cuBLAS) / ms_wmma_async << "%"
    <<"\nSpeedup from tiled f4 cuda ----> " << 100 * (ms_GPU_tiled_f4 - ms_cuBLAS ) / ms_GPU_tiled_f4 << "%"  
    //<< "\nSpeedup from tiled f4 async cuda -> " << 100 * (ms_GPU_tiled_f4_async - ms_cuBLAS ) / ms_GPU_tiled_f4_async << "%"  
    << std::endl;

    std::cout << "\n\nJUST COMPUTE TIME" << std::endl;

    std::cout 
    <<"\nTiempo en cálculo cuBLAS (ms) -> " << ms_cuBLAS_compute 
    <<"\nSpeedup -----------------------> " << 100 * (ms_CPU - ms_cuBLAS_compute ) / ms_CPU << "%" 
    <<"\nSpeedup from naive cuda -------> " << 100 * (ms_GPU_naive - ms_cuBLAS_compute ) / ms_GPU_naive << "%"
    <<"\nSpeedup from wmma -------------> " << 100 * (ms_wmma - ms_cuBLAS_compute) / ms_wmma << "%" 
    <<"\nSpeedup from tiled cuda -------> " << 100 * (ms_GPU_tiled - ms_cuBLAS_compute ) / ms_GPU_tiled << "%"
    <<"\nSpeedup from wmma async -------> " << 100 * (ms_wmma_async - ms_cuBLAS_compute) / ms_wmma_async << "%"
    <<"\nSpeedup from tiled f4 cuda ----> " << 100 * (ms_GPU_tiled_f4 - ms_cuBLAS_compute ) / ms_GPU_tiled_f4 << "%"  
    //<< "\nSpeedup from tiled f4 async cuda -> " << 100 * (ms_GPU_tiled_f4_async - ms_cuBLAS_compute ) / ms_GPU_tiled_f4_async << "%"  
    << std::endl;

    title("Checking GPU solution");
    check_matmul(matrix_test, solution_matrix, size);

    /*******************************DELETING RESOURCES*******************************/
    title("Deleting resources");
    delete[] matrixA;
    delete[] matrixB;

    delete[] matrix_test;
    delete[] solution_matrix;

    CUDA_CHECK( cudaFree(d_matrixA), "Freeing resources" );
    CUDA_CHECK( cudaFree(d_matrixB), "Freeing resources" );
    CUDA_CHECK( cudaFree(d_matrix_test), "Freeing resources" );

    cudaDeviceReset();

    return 0;
};