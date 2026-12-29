echo "PRIMERA PASADA"
nvcc mat_mul.cu -o mat_mul.exe -lcuda -lcublas -lineinfo -D N=500  -O3 -arch=sm_86 && ./mat_mul.exe >  output.log

echo "SEGUNDA PASADA"
nvcc mat_mul.cu -o mat_mul.exe -lcuda -lcublas -lineinfo -D N=999  -O3 -arch=sm_86 && ./mat_mul.exe >> output.log

echo "TERCERA PASADA"
nvcc mat_mul.cu -o mat_mul.exe -lcuda -lcublas -lineinfo -D N=1024 -O3 -arch=sm_86 && ./mat_mul.exe >> output.log

echo "CUARTA PASADA"
nvcc mat_mul.cu -o mat_mul.exe -lcuda -lcublas -lineinfo -D N=2044 -O3 -arch=sm_86 && ./mat_mul.exe >> output.log

echo "PREPARING EXECUTABLE WITH N=999"
nvcc mat_mul.cu -o mat_mul.exe -lcuda -lcublas -lineinfo -D N=999  -O3 -arch=sm_86 