#include "helper.h"

using f16   = __half;
using f32   = float;
using cui32 = const unsigned int;
using ui16  = unsigned short;

constexpr ui16 SUBTILE_A_M = 16;
constexpr ui16 SUBTILE_A_K = 16;
constexpr ui16 SUBTILE_B_N = 16;

constexpr ui16 PADDING = 8;

using tensor_a      = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,    SUBTILE_A_M, SUBTILE_B_N, SUBTILE_A_K, f16, nvcuda::wmma::row_major>;
using tensor_b      = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,    SUBTILE_A_M, SUBTILE_B_N, SUBTILE_A_K, f16, nvcuda::wmma::row_major>;
using accumulator   = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, SUBTILE_A_M, SUBTILE_B_N, SUBTILE_A_K, f32                         >;

//Must be launched with threadsPerBlock = (32, 4)
//4 whole coaleced wraps
__global__ void GPU_wmma_(
    const f32* __restrict__ matrixA, 
    const f32* __restrict__ matrixB, 
          f32* __restrict__ matrixSol, 
    size_t rowsA, 
    size_t colsA, 
    size_t rowsB,
    size_t colsB 
){

    //Simple case, each wrap calculates a subtile of 16x16
    //With 2 "x" wraps and 2 "y" wraps, we compute a tile of 32x32 (4 wraps, 128 threads)

    alignas(32) __shared__ f16 A_smem[TILE][TILE + PADDING];
    alignas(32) __shared__ f16 B_smem[TILE][TILE + PADDING];

    alignas(32) __shared__ f32 C_smem[TILE][TILE + PADDING];

    //preparing fragments
    tensor_a      tensor_matrix_A;
    tensor_b      tensor_matrix_B;
    accumulator   tensor_matrix_C;

    //I guess filling the accumulator for not having garbage
    nvcuda::wmma::fill_fragment( tensor_matrix_C, f32{0.0f} );

    cui32 a_stride = TILE + PADDING;
    cui32 b_stride = TILE + PADDING;

    cui32 itdx = threadIdx.x; // 0..31
    cui32 jtdx = threadIdx.y; // wrap id

    cui32 witdx = jtdx / 2; //Just a way to differetiate wraps on a block
    cui32 wjtdx = jtdx % 2;

    cui32 a_row_tensor = wjtdx * SUBTILE_A_M;
    cui32 b_col_tensor = witdx * SUBTILE_B_N;

    cui32 n_iterations = static_cast<cui32>( (colsA + TILE - 1)/TILE );
    cui32 n_iterations_load = static_cast<cui32>( (TILE + blockDim.y -1) / blockDim.y );

    for(unsigned int k{}; k < n_iterations; ++k){

        //Load each tile into each block
        #pragma unroll
        for(ui16 p{}; p < n_iterations_load; ++p){
            cui32 pjtdx = jtdx + p*blockDim.y;

            cui32 a_row = blockIdx.y * TILE + pjtdx; //The number of row
            cui32 b_col = blockIdx.x * TILE + itdx;

            cui32 a_col = k * TILE + itdx;
            cui32 b_row = k * TILE + pjtdx; //The number of row

            A_smem[pjtdx][itdx] = ( (a_row < rowsA) && (a_col < colsA) ) ? __float2half( matrixA[ a_row*colsA + a_col ] ) : __float2half(0.0f) ;
            B_smem[pjtdx][itdx] = ( (b_row < rowsB) && (b_col < colsB) ) ? __float2half( matrixB[ b_row*colsB + b_col ] ) : __float2half(0.0f) ;
        }; // for(ui16 p{}; p < n_iterations_load; ++p)
        __syncthreads();
        

        //Inside each tile we iterate through each subtile
        //Given that the tile has 32 og with and each subtile has 16x16 
        //We iterate only 2 times through the common dimension

        //We compute the result with wmma
        #pragma unroll
        for( ui16 h{}; h < TILE/SUBTILE_A_K; ++h){

            cui32 a_col_tensor = h * SUBTILE_A_K;
            cui32 b_row_tensor = h * SUBTILE_A_K; 

            nvcuda::wmma::load_matrix_sync( tensor_matrix_A, &A_smem[a_row_tensor][a_col_tensor], a_stride );
            nvcuda::wmma::load_matrix_sync( tensor_matrix_B, &B_smem[b_row_tensor][b_col_tensor], b_stride );

            nvcuda::wmma::mma_sync( tensor_matrix_C, tensor_matrix_A, tensor_matrix_B, tensor_matrix_C );
        }; // for( ui16 h{}; h < TILE/SUBTILE_A; ++h)

        __syncthreads();

    }; // for(int k{}; k < n_iterations; ++k)

    //load back the results to global memory
    cui32 c_row = blockIdx.y * TILE + wjtdx * SUBTILE_A_M;
    cui32 c_col = blockIdx.x * TILE + witdx * SUBTILE_B_N;

    if(
        ((blockIdx.y+1) * TILE <= rowsA) && //To assure we are not in the halo in terms of tiles
        ((blockIdx.x+1) * TILE <= colsB) &&
        (colsB % 4 == 0)                       //In order to use store_matrix_sync, all the matrix has to be aligned
    ){

        nvcuda::wmma::store_matrix_sync( 
            &matrixSol[c_row*colsB + c_col], 
            tensor_matrix_C, 
            static_cast<unsigned int>(colsB), 
            nvcuda::wmma::mem_row_major 
        );
    }else{

        cui32 c_row_smem = wjtdx * SUBTILE_A_M;
        cui32 c_col_smem = witdx * SUBTILE_B_N;

        //The C_smem can be filled completley by each wrap
        nvcuda::wmma::store_matrix_sync(
            &C_smem[c_row_smem][c_col_smem],
            tensor_matrix_C,
            static_cast<unsigned int>(TILE + PADDING),
            nvcuda::wmma::mem_row_major
        );

        __syncthreads();

        //Now we load the tile into global memory without going out of bounds
        #pragma unroll
        for(ui16 l{}; l < n_iterations_load; ++l){

            cui32 pjtdx = jtdx + l*blockDim.y;

            cui32 c_row = blockIdx.y * TILE + pjtdx;
            cui32 c_col = blockIdx.x * TILE + itdx;

            if(c_row < rowsA && c_col < colsB) matrixSol[c_row*colsB + c_col] = C_smem[pjtdx][itdx];
        }; // for(ui16 l{}; l < n_iterations_load; ++l)

    }; //if( (blockIdx.y * (TILE+1) <= rowsA) && (blockIdx.x * (TILE+1) <= colsB) &&  (colsB % 4 == 0) )

}; // __global__ void GPU_matmul_kernel_tiled_f4


__host__ float GPU_wmma( 
    f32* matrixA, 
    f32* matrixB, 
    f32* matrixSol, 
    size_t rowsA, 
    size_t colsA, 
    size_t rowsB, 
    size_t colsB 
){
   
    if (colsA != rowsB)                     CUDA_CHECK(cudaError::cudaErrorAssert, "Error, dimentions dont match");

    if constexpr (TILE > 32 || TILE < 0)    CUDA_CHECK(cudaError::cudaErrorAssert, "Error, TILE too big or too small");

    if constexpr (TILE % 4)                 CUDA_CHECK(cudaError::cudaErrorAssert, "Error, tile no divisible entre 4 para cargas vectorizadas");

    if constexpr (N_WARMUP < 2)             CUDA_CHECK(cudaError::cudaErrorAssert, "Error, N_WARMUP too small");

    dim3 threadsPerBlock{ 32, 4, 1 };
    dim3 blocksPerGrid{
        (unsigned)((colsB + TILE - 1) / TILE),
        (unsigned)((rowsA + TILE - 1) / TILE),
        1
    };

    std::vector<float> time(N_WARMUP, N_WARMUP);
    for(ui16 i{}; i < N_WARMUP; ++i){
        time[i] = CUDA_TIMER( [&]() -> void { 
                GPU_wmma_<<<blocksPerGrid, threadsPerBlock>>>( 
                    matrixA, 
                    matrixB, 
                    matrixSol, 
                    rowsA, 
                    colsA, 
                    rowsB, 
                    colsB 
                ); //GPU_matmul_kernel_tiled<<<blocksPerGrid, threadsPerBlock>>>
            }, "Launching WMMA kernel" 
        ); //CUDA_TIMER
    }; //for(ui16 i{}; i < 10; ++i)

    std::sort(time.begin(), time.end());

    return time[static_cast<unsigned int>(N_WARMUP / 2)]; //mean
};
