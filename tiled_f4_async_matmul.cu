#include "helper.h"

template<typename T>
__device__ __forceinline__ void load_data(
    T* matrixA,
    T_4<T>* B4,

    T_4<T> (&A)[TILE][TILE],
    T_4<T> (&B)[TILE][TILE], 

    unsigned int &rowIdxA,
    size_t       &colIdxA,
    size_t       &rowIdxB,
    unsigned int &colIdxB,

    size_t &rowsA,
    size_t &colsA,
    size_t &rowsB,
    size_t &colsB4,

    unsigned int &itdx,
    unsigned int &jtdx
){

    T_4<T> auxA{};   // todo a 0
    T_4<T> auxB{};

    if (colIdxA < colsA) {
        if (rowIdxA + 0*TILE < rowsA) auxA.x = matrixA[(rowIdxA + 0*TILE)*colsA + colIdxA];
        if (rowIdxA + 1*TILE < rowsA) auxA.y = matrixA[(rowIdxA + 1*TILE)*colsA + colIdxA];
        if (rowIdxA + 2*TILE < rowsA) auxA.z = matrixA[(rowIdxA + 2*TILE)*colsA + colIdxA];
        if (rowIdxA + 3*TILE < rowsA) auxA.w = matrixA[(rowIdxA + 3*TILE)*colsA + colIdxA];
    }

    auxB = (colIdxB < colsB4 && rowIdxB < rowsB) ? B4[rowIdxB*colsB4 + colIdxB] : T_4<T>{};

    A[itdx][jtdx] = auxA; //elements that do not fit are (0,0,0,0)
    B[jtdx][itdx] = auxB; 
    
    __syncthreads();

};


template<typename T>
__device__ __forceinline__ void calculate_data(
    T_4<T> (&A)[TILE][TILE],
    T_4<T> (&B)[TILE][TILE],

    T      (&sum)[4][4],

    unsigned int itdx,
    unsigned int jtdx
){

    #pragma unroll
    for(unsigned short h{}; h < TILE; ++h){

        T_4<T> a = A[h][jtdx];
        T_4<T> b = B[h][itdx];
        
        //Unrolled bc im insufferable and i hate miself
        sum[0][0] += a.x * b.x;
        sum[0][1] += a.x * b.y;
        sum[0][2] += a.x * b.z;
        sum[0][3] += a.x * b.w;

        sum[1][0] += a.y * b.x;
        sum[1][1] += a.y * b.y;
        sum[1][2] += a.y * b.z;
        sum[1][3] += a.y * b.w;

        sum[2][0] += a.z * b.x;
        sum[2][1] += a.z * b.y;
        sum[2][2] += a.z * b.z;
        sum[2][3] += a.z * b.w;

        sum[3][0] += a.w * b.x;
        sum[3][1] += a.w * b.y;
        sum[3][2] += a.w * b.z;
        sum[3][3] += a.w * b.w;
    };

    __syncthreads();

};


template<typename T>
__global__ void GPU_matmul_kernel_tiled_f4_async(
    const T* __restrict__ matrixA, 
    const T* __restrict__ matrixB, 
    T* __restrict__ matrixSol, 
    size_t rowsA, 
    size_t colsA, 
    size_t rowsB,
    size_t colsB 
){

    //On each tile, the elements are given by the local thread id
    auto itdx = threadIdx.x; //threads "inside a wrap"
    auto jtdx = threadIdx.y;

    //itdx = [0, 31]
    //jtdx = [0, 31]
    auto colIdxB = blockIdx.x*TILE //each block loads 1 element on each column (that has 4 subelements)
                   + itdx; //the count of each individual column on B - coalesced

    auto rowIdxA = blockIdx.y*TILE*4  //each block loads tiles of 4 elements on each row
                   + jtdx; //the count of each individual row on A

    //transforming the elements into float4, int4, ...
    const T_4<T>* B4 = reinterpret_cast< const T_4<T>* >(matrixB);
          T_4<T>* C4 = reinterpret_cast<       T_4<T>* >(matrixSol);
    auto colsB4 = colsB / 4;

    //We prepare the sub matrices
    __shared__ alignas(16) T_4<T> A[TILE][TILE]; //Each column element has 4 subelements
    __shared__ alignas(16) T_4<T> B[TILE][TILE];

    T sum[4][4] = {};

    for(size_t k{}; k < (colsA + TILE -1)/TILE; ++k){

        auto colIdxA = k*TILE   //Each iteration we move a tile forward
                       + itdx;  //the count of each individual column on A - coalesced

        auto rowIdxB = k*TILE   //Each iteration we move a tile downwards
                       + jtdx;  //the count of each individual row on B
        
        load_data(matrixA, B4, A, B, rowIdxA, colIdxA, rowIdxB, colIdxB, rowsA, colsA, rowsB, colsB4, itdx, jtdx);

        //We calculate the submatrix of each thread
        calculate_data(A, B, sum, itdx, jtdx);

    };

    //rowIdxA = rowIdxC
    //colIdxB = colIdxB
    if((rowIdxA+0*TILE) < rowsA && colIdxB < colsB4) C4[(rowIdxA + 0*TILE)*colsB4 + colIdxB] = T_4<T>{sum[0][0], sum[0][1], sum[0][2], sum[0][3]};
    if((rowIdxA+1*TILE) < rowsA && colIdxB < colsB4) C4[(rowIdxA + 1*TILE)*colsB4 + colIdxB] = T_4<T>{sum[1][0], sum[1][1], sum[1][2], sum[1][3]};
    if((rowIdxA+2*TILE) < rowsA && colIdxB < colsB4) C4[(rowIdxA + 2*TILE)*colsB4 + colIdxB] = T_4<T>{sum[2][0], sum[2][1], sum[2][2], sum[2][3]};
    if((rowIdxA+3*TILE) < rowsA && colIdxB < colsB4) C4[(rowIdxA + 3*TILE)*colsB4 + colIdxB] = T_4<T>{sum[3][0], sum[3][1], sum[3][2], sum[3][3]};

};


template<typename T>
__host__ float GPU_matmul_tiled_f4_async( 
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

    if constexpr (TILE % 4){
        std::cerr << "Error, tile no divisible entre 4 para cargas vectorizadas" << std::endl;
        exit(EXIT_FAILURE);
    }

    if constexpr (N_WARMUP < 2) {
        std::cerr << "Error, N_WARMUP too small" << std::endl;
        exit(EXIT_FAILURE);
    };

    dim3 threadsPerBlock{ TILE, TILE, 1 };
    dim3 blocksPerGrid{
        static_cast<unsigned>((colsB / 4 + TILE - 1) / TILE),   // columnas de elementos de 4
        static_cast<unsigned>((rowsA / 4 + TILE - 1) / TILE),   // filas que se van a leer cada 4
        1
    };

    std::vector<float> time(N_WARMUP, N_WARMUP);
    for(unsigned short i{}; i < N_WARMUP; ++i){
        time[i] = CUDA_TIMER( [&]() -> void { 
                GPU_matmul_kernel_tiled_f4<<<blocksPerGrid, threadsPerBlock>>>( 
                    matrixA, 
                    matrixB, 
                    matrixSol, 
                    rowsA, 
                    colsA, 
                    rowsB, 
                    colsB 
                ); //GPU_matmul_kernel_tiled<<<blocksPerGrid, threadsPerBlock>>>
            }, "Launching GPU tiled f4 kernel" 
        ); //CUDA_TIMER
    }; //for(unsigned short i{}; i < 10; ++i)

    std::sort(time.begin(), time.end());

    return time[static_cast<unsigned int>(N_WARMUP / 2)]; //mean
};
