#include <cstdio>
#include <cmath>

// ReLU activation kernel: f(x) = max(0, x)
// Negative value irundha 0 aagum, positive value apdiye irukkum
__global__ void reluKernel(const float *x, float *y, int n) {
    // Indha thread-oda unique global index
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Extra threads array size thandi pogama irukka bounds check
    if (i < n) y[i] = fmaxf(0.0f, x[i]);
}

// Sigmoid activation kernel: f(x) = 1 / (1 + e^(-x))
// Endha number-ah irundhalum 0-la irundhu 1 kulla kondu varum
__global__ void sigmoidKernel(const float *x, float *y, int n) {
    // Indha thread-oda unique global index
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Extra threads array size thandi pogama irukka bounds check
    if (i < n) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

int main() {
    const int N = 5;
    size_t bytes = N * sizeof(float);

    // CPU (host) input and output arrays
    float h_x[N] = {-2, -1, 0, 1, 2};
    float h_relu[N], h_sig[N];

    // GPU (device) pointers
    float *d_x, *d_relu, *d_sig;

    // Input-kum rendu activation outputs-kum GPU-la memory allocate pannudhu
    cudaMalloc(&d_x, bytes);
    cudaMalloc(&d_relu, bytes);
    cudaMalloc(&d_sig, bytes);

    // Input array-ah CPU-la irundhu GPU-ku copy pannudhu
    cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice);

    // N elements cover panna grid size calculate pannudhu (round up)
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    // Rendu activation kernels-um GPU-la launch pannudhu
    reluKernel<<<blocks, threads>>>(d_x, d_relu, N);
    sigmoidKernel<<<blocks, threads>>>(d_x, d_sig, N);

    // Results-ah GPU-la irundhu CPU-ku copy pannudhu
    // (cudaMemcpy munnadi launch panna kernels mudiyura varaikkum wait pannum)
    cudaMemcpy(h_relu, d_relu, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sig, d_sig, bytes, cudaMemcpyDeviceToHost);

    // Input kooda ReLU and Sigmoid outputs print pannudhu
    for (int i = 0; i < N; i++) {
        printf("x=%.0f  relu=%.0f  sigmoid=%.4f\n", h_x[i], h_relu[i], h_sig[i]);
    }

    // GPU memory free pannudhu
    cudaFree(d_x);
    cudaFree(d_relu);
    cudaFree(d_sig);
    return 0;
}