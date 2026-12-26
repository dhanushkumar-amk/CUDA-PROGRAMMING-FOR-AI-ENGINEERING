#include <cstdio>
#include <cmath>

// ReLU activation kernel: f(x) = max(0, x)
// Negative values become 0; positive values stay unchanged.
__global__ void reluKernel(const float *x, float *y, int n) {
    // Compute the unique global thread index for this element
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Bounds check so extra threads in the last block don't access out-of-range memory
    if (i < n) y[i] = fmaxf(0.0f, x[i]);
}

// Sigmoid activation kernel: f(x) = 1 / (1 + e^(-x))
// Squashes any real number into the range (0, 1).
__global__ void sigmoidKernel(const float *x, float *y, int n) {
    // Compute the unique global thread index for this element
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Bounds check so extra threads in the last block don't access out-of-range memory
    if (i < n) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

int main() {
    const int N = 5;
    size_t bytes = N * sizeof(float);

    // Host (CPU) input and output arrays
    float h_x[N] = {-2, -1, 0, 1, 2};
    float h_relu[N], h_sig[N];

    // Device (GPU) pointers
    float *d_x, *d_relu, *d_sig;

    // Allocate memory on the GPU for input and both activation outputs
    cudaMalloc(&d_x, bytes);
    cudaMalloc(&d_relu, bytes);
    cudaMalloc(&d_sig, bytes);

    // Copy input data from CPU (host) to GPU (device)
    cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice);

    // Configure grid dimensions: round up blocks to cover all N elements
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    // Launch both activation kernels on the GPU
    reluKernel<<<blocks, threads>>>(d_x, d_relu, N);
    sigmoidKernel<<<blocks, threads>>>(d_x, d_sig, N);

    // Copy results back from GPU (device) to CPU (host)
    // (cudaMemcpy waits for prior kernels on the default stream to finish)
    cudaMemcpy(h_relu, d_relu, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sig, d_sig, bytes, cudaMemcpyDeviceToHost);

    // Print input alongside ReLU and Sigmoid outputs
    for (int i = 0; i < N; i++) {
        printf("x=%.0f  relu=%.0f  sigmoid=%.4f\n", h_x[i], h_relu[i], h_sig[i]);
    }

    // Free allocated GPU memory
    cudaFree(d_x);
    cudaFree(d_relu);
    cudaFree(d_sig);
    return 0;
}