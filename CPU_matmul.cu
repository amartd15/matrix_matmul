//CPU Matrix multiplication
template<typename T>
__host__ void CPU_matmul( T* matrixA, T* matrixB, T* matrixSol, size_t rowsA, size_t colsA, size_t rowsB, size_t colsB ){

    if (colsA != rowsB) {
        std::cout << "Error, dimentions dont match" << std::endl; 
        exit(EXIT_FAILURE);
    };

    T sum{};

    for(int i{}; i < rowsA; ++i){

        for(int j{}; j < colsB; ++j){

            sum = 0;
            for(int k{}; k < colsA; ++k){

                sum += matrixA[i * colsA + k] * matrixB[k * colsB + j];
            };
            matrixSol[i * colsA + j] = sum;
        };
    };
};