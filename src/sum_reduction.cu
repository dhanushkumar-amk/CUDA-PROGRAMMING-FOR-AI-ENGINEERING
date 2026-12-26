#include <cstdio>

// Parallel sum reduction kernel: computes the sum of n floats.
// Each block reduces up to 256 elements in fast shared memory, then
// adds its partial sum to the global result atomically.
__global__ void sumKernel(const float *x, float *result, int n) {
    // Shared memory buffer visible to all threads within the same block
    __shared__ float temp[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x; // Global element index
    int t = threadIdx.x;                           // Local thread index inside the block

    // Load one element from global memory into shared memory (pad with 0 if out of range)
    temp[t] = (i < n) ? x[i] : 0.0f;
    // Wait until every thread in the block finishes loading into temp[]
    __syncthreads();

    // Tree reduction: repeatedly halve the active threads and add the upper half into the lower half
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (t < s) temp[t] += temp[t + s];
        // Wait so all additions at this step complete before the next halving step
        __syncthreads();
    }

    // Thread 0 holds this block's partial sum; safely accumulate it into global *result
    if (t == 0) atomicAdd(result, temp[0]);
}

int main() {
    const int N = 1000;
    float h_x[N], h_sum = 0;

    // Fill host array with 1, 2, ..., 1000 (expected sum = 1000 * 1001 / 2 = 500500)
    for (int i = 0; i < N; i++) h_x[i] = i + 1;

    // Allocate device memory for the input array and the single output sum
    float *d_x, *d_sum;
    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_sum, sizeof(float));

    // Copy input data to GPU and initialize device sum to 0 before atomicAdd
    cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_sum, 0, sizeof(float));

    // Launch enough 256-thread blocks to cover all N elements (4 blocks for N=1000)
    sumKernel<<<(N + 255) / 256, 256>>>(d_x, d_sum, N);

    // Copy the final reduced sum back from GPU to CPU
    cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Sum = %.0f\n", h_sum);

    // Free allocated GPU memory
    cudaFree(d_x);
    cudaFree(d_sum);
    return 0;
}