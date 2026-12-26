#include <cstdio>

// Each thread adds one pair of elements
__global__ void vectorAdd(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // unique index
    if (i < n) {                                    // stay inside the array
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int N = 1000;
    size_t bytes = N * sizeof(float);

    // 1. CPU memory
    float h_a[N], h_b[N], h_c[N];
    for (int i = 0; i < N; i++) {
        h_a[i] = i;
        h_b[i] = 2 * i;
    }

    // 2. GPU memory
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    // 3. Copy CPU -> GPU
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    // 4. Run the kernel
    int threads = 256;
    int blocks = (N + threads - 1) / threads;       // round up
    vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, N);

    // 5. Copy GPU -> CPU (this also waits for the kernel)
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    for (int i = 0; i < 5; i++) {
        printf("%.0f + %.0f = %.0f\n", h_a[i], h_b[i], h_c[i]);
    }

    // 6. Free GPU memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return 0;
}