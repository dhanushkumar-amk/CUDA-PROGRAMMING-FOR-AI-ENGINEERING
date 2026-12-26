#include <cstdio>

// Dot product kernel: rendo arrays (a, b) ah element-by-element multiply panni,
// ella values-um add panni oru single total (result) kudukkum.
__global__ void dotKernel(const float *a, const float *b, float *result, int n) {
    // Shared memory: oru block-la irukkura 256 threads-um fast-aa share panna use aagum
    __shared__ float temp[256];
    int i = blockIdx.x * blockDim.x + threadIdx.x; // Whole array-la global index
    int t = threadIdx.x;                           // Intha block-la local thread index

    // Step 1: Oru thread oru pair (a[i] * b[i]) multiply panni shared memory-la store pannum
    // i >= n irundha (extra threads), safely 0.0f podum
    temp[t] = (i < n) ? a[i] * b[i] : 0.0f;
    // Block-la irukkura ella threads-um multiply mudikkura varaikkum wait pannum
    __syncthreads();

    // Step 2: Tree reduction - array-ah half-half-aa serthu add pannum (sum_reduction maari)
    // Example: 256 -> 128 -> 64 -> ... -> 1
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (t < s) temp[t] += temp[t + s];
        // Ovvoru step-um ella threads-um mudicha apram next step pogum
        __syncthreads();
    }

    // Step 3: Intha block-oda total temp[0]-la irukkum.
    // Thread 0 mattum safe-aa (atomicAdd use panni) global result-oda add pannum
    if (t == 0) atomicAdd(result, temp[0]);
}

int main() {
    const int N = 1000;
    size_t bytes = N * sizeof(float);

    // Host (CPU) arrays: h_a ella values = 1, h_b ella values = 2
    // Expected dot product = (1 * 2) * 1000 = 2000
    float h_a[N], h_b[N], h_dot = 0;
    for (int i = 0; i < N; i++) {
        h_a[i] = 1;
        h_b[i] = 2;
    }

    // Device (GPU) memory pointers
    float *d_a, *d_b, *d_dot;

    // GPU-la memory allocate pannudhu
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_dot, sizeof(float));

    // CPU-la irundhu input arrays-ah GPU-ku copy pannudhu
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    // atomicAdd pannuradhukku munnadi GPU result-ah 0-aa set pannudhu
    cudaMemset(d_dot, 0, sizeof(float));

    // 1000 elements cover panna (1000 + 255) / 256 = 4 blocks x 256 threads launch pannudhu
    dotKernel<<<(N + 255) / 256, 256>>>(d_a, d_b, d_dot, N);

    // Final dot product result-ah GPU-la irundhu CPU-ku copy pannudhu
    cudaMemcpy(&h_dot, d_dot, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Dot product = %.0f\n", h_dot);

    // GPU memory free pannudhu
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_dot);
    return 0;
}