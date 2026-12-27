#include <cstdio>
#include <vector>

// Tile size = 16x16 (oru block-la 256 threads)
#define TILE 16

// Tiled Matrix Multiplication kernel: C = A x B
// Normal matMul-ah vida fast, yenna global memory-ah adikkadi read pannama
// oru 16x16 chinnatha piece (tile) fast shared memory-la load panni reuse pannum.
__global__ void tiledMatMul(const float *A, const float *B, float *C,
                            int M, int K, int N) {
    // Block kulla irukkura ella threads-um share panna fast 2D shared memory tiles
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y; // Block kulla local (col, row)
    int row = blockIdx.y * TILE + ty;       // Output matrix C-oda global row
    int col = blockIdx.x * TILE + tx;       // Output matrix C-oda global col
    float sum = 0.0f;                       // Indha thread-oda running dot-product total

    // K dimension-ah TILE (16) size chunks-aa step panni loop pannudhu
    for (int s = 0; s < K; s += TILE) {
        // 1. Ovvoru thread-um A matrum B-la irundhu 1 element shared memory tile-ku load pannum
        // Boundary thandi pona safely 0.0f podum
        As[ty][tx] = (row < M && s + tx < K) ? A[row * K + s + tx] : 0.0f;
        Bs[ty][tx] = (s + ty < K && col < N) ? B[(s + ty) * N + col] : 0.0f;
        // Ella threads-um tile load mudikkura varaikkum wait pannum
        __syncthreads();

        // 2. Fast shared memory-la irundhu Indha tile-oda partial multiply + add pannum
        for (int k = 0; k < TILE; k++) sum += As[ty][k] * Bs[k][tx];
        // Next tile load pannuradhukku munnadi ella threads-um intha tile multiply mudikkanum
        __syncthreads();
    }

    // Matrix size (M x N) kulla irundha final sum-ah C[row, col]-la store pannum
    if (row < M && col < N) C[row * N + col] = sum;
}

int main() {
    // Matrix dimensions: A(64x64) x B(64x64) = C(64x64)
    const int M = 64, K = 64, N = 64;
    // a ella values = 1, b ella values = 2 -> expected C[i] = 64 * (1 * 2) = 128
    std::vector<float> a(M * K, 1.0f), b(K * N, 2.0f), c(M * N);

    // GPU memory allocate pannudhu
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));

    // Input matrices A, B-ah CPU-la irundhu GPU-ku copy pannudhu
    cudaMemcpy(d_A, a.data(), M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, b.data(), K * N * sizeof(float), cudaMemcpyHostToDevice);

    // Grid = 4x4 blocks, ovvoru block = 16x16 threads (total 64x64 threads)
    dim3 blocks((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    dim3 threads(TILE, TILE);
    tiledMatMul<<<blocks, threads>>>(d_A, d_B, d_C, M, K, N);

    // Result matrix C-ah GPU-la irundhu CPU-ku copy panni C[0] verify pannudhu
    cudaMemcpy(c.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    printf("C[0] = %.0f\n", c[0]);

    // GPU memory free pannudhu
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}