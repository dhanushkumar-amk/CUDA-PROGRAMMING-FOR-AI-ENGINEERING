#include <cstdio>

// Parallel sum reduction kernel: array-la irukkura ella N numbers-oda total kandupidikkum.
// Ovvoru block-um fast shared memory-la 256 elements add panni,
// kadasiya global result-oda atomicAdd moolama serkkum.
__global__ void sumKernel(const float *x, float *result, int n) {
    // Oru block-la irukkura 256 threads-um share panna fast shared memory
    __shared__ float temp[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x; // Whole array-la global index
    int t = threadIdx.x;                           // Intha block-la local thread index

    // Global memory-la irundhu oru element shared memory-ku load pannum
    // i >= n irundha (extra threads), safely 0.0f podum
    temp[t] = (i < n) ? x[i] : 0.0f;
    // Block-la irukkura ella threads-um load mudikkura varaikkum wait pannum
    __syncthreads();

    // Tree reduction: half-half-aa serthu add pannum (256 -> 128 -> 64 -> ... -> 1)
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (t < s) temp[t] += temp[t + s];
        // Ovvoru step-um ella threads-um mudicha apram next step pogum
        __syncthreads();
    }

    // Thread 0-la indha block-oda partial total irukkum; global result-oda safe-aa add pannum
    if (t == 0) atomicAdd(result, temp[0]);
}

int main() {
    const int N = 1000;
    float h_x[N], h_sum = 0;

    // CPU array-la 1, 2, ..., 1000 fill pannudhu (expected sum = 1000 * 1001 / 2 = 500500)
    for (int i = 0; i < N; i++) h_x[i] = i + 1;

    // GPU-la input array-kum single output sum-kum memory allocate pannudhu
    float *d_x, *d_sum;
    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_sum, sizeof(float));

    // Input-ah GPU-ku copy panni, atomicAdd munnadi d_sum-ah 0-aa set pannudhu
    cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_sum, 0, sizeof(float));

    // Ella N elements-um cover panna 256-thread blocks launch pannudhu (N=1000 -> 4 blocks)
    sumKernel<<<(N + 255) / 256, 256>>>(d_x, d_sum, N);

    // Final sum-ah GPU-la irundhu CPU-ku copy panni print pannudhu
    cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Sum = %.0f\n", h_sum);

    // GPU memory free pannudhu
    cudaFree(d_x);
    cudaFree(d_sum);
    return 0;
}