#include <cstdio>

// Vector add kernel: ovvoru thread-um oru pair (a[i] + b[i]) add pannum
__global__ void vectorAdd(const float *a, const float *b, float *c, int n) {
    // Whole array-la indha thread-oda unique global index
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Array size (n) thandi pogama irukka bounds check
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int N = 1000;
    size_t bytes = N * sizeof(float);

    // 1. CPU (host) memory setup panni input values fill pannudhu
    float h_a[N], h_b[N], h_c[N];
    for (int i = 0; i < N; i++) {
        h_a[i] = i;
        h_b[i] = 2 * i;
    }

    // 2. GPU (device) memory allocate pannudhu
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    // 3. Input arrays-ah CPU-la irundhu GPU-ku copy pannudhu
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    // 4. Grid size calculate panni kernel launch pannudhu
    // Round up formula: ella N elements-um cover panna (1000 -> 4 blocks)
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, N);

    // 5. Output-ah GPU-la irundhu CPU-ku copy pannudhu
    // (cudaMemcpy kernel mudiyura varaikkum automatic-aa wait pannum)
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    // Mudhal 5 results verify panna print pannudhu
    for (int i = 0; i < 5; i++) {
        printf("%.0f + %.0f = %.0f\n", h_a[i], h_b[i], h_c[i]);
    }

    // 6. GPU memory free pannudhu
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return 0;
}