#include <cstdio>
#include <cmath>

// ReLU: negative becomes 0, positive stays
__global__ void reluKernel(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(0.0f, x[i]);
}

// Sigmoid: squashes any number into 0 to 1
__global__ void sigmoidKernel(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

int main() {
    const int N = 5;
    size_t bytes = N * sizeof(float);
    float h_x[N] = {-2, -1, 0, 1, 2};
    float h_relu[N], h_sig[N];

    float *d_x, *d_relu, *d_sig;
    cudaMalloc(&d_x, bytes);
    cudaMalloc(&d_relu, bytes);
    cudaMalloc(&d_sig, bytes);

    cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    reluKernel<<<blocks, threads>>>(d_x, d_relu, N);
    sigmoidKernel<<<blocks, threads>>>(d_x, d_sig, N);

    cudaMemcpy(h_relu, d_relu, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sig, d_sig, bytes, cudaMemcpyDeviceToHost);

    for (int i = 0; i < N; i++) {
        printf("x=%.0f  relu=%.0f  sigmoid=%.4f\n", h_x[i], h_relu[i], h_sig[i]);
    }

    cudaFree(d_x);
    cudaFree(d_relu);
    cudaFree(d_sig);
    return 0;
}