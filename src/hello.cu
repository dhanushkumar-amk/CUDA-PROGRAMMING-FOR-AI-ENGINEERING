
#include <cstdio>

// __global__ means it runs on the GPU and is called from the CPU
__global__ void hello() {
    printf("Hello world from GPU %d!\n", threadIdx.x);
}

int main() {
    printf("Hello World from CPU!\n");

    hello<<<1, 4>>>();        // 1 block, 4 threads
    cudaDeviceSynchronize();  // wait for the GPU to finish

    return 0;
}