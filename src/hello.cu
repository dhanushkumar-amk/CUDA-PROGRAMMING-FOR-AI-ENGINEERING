
#include <cstdio>

// __global__ na indha function GPU-la run aagum, CPU-la irundhu call pannuvom
__global__ void hello() {
    // threadIdx.x = intha block-la irukkura ovvoru thread-oda number (0, 1, 2, 3)
    printf("Hello world from GPU %d!\n", threadIdx.x);
}

int main() {
    // CPU-la irundhu print pannudhu
    printf("Hello World from CPU!\n");

    // GPU kernel launch: 1 block, 4 threads
    hello<<<1, 4>>>();

    // GPU threads ellaam print mudikkura varaikkum CPU wait pannum
    cudaDeviceSynchronize();

    return 0;
}