#include <cstdio>

// Matrix multiplication kernel: C = A x B
// A size = M x K, B size = K x N, C size = M x N
// Ovvoru thread-um output matrix C-la oru cell (row, col) calculate pannum
__global__ void matMul(const float *A, const float *B, float *C,
                       int M, int K, int N) {
    // 2D grid-la indha thread-oda row and column index
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Matrix size (M x N) kulla irukka nu bounds check
    if (row < M && col < N) {
        float sum = 0.0f;
        // A-oda row elements-um B-oda col elements-um multiply panni add pannudhu
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        // Final value-ah C matrix-la (row, col) place-la store pannudhu
        C[row * N + col] = sum;
    }
}

int main() {
    // Matrix dimensions: A(2x3) x B(3x2) = C(2x2)
    const int M = 2, K = 3, N = 2;
    // 2D matrices-ah 1D row-major array-aa CPU-la store pannirukkom
    float h_A[M * K] = {1, 2, 3, 4, 5, 6};
    float h_B[K * N] = {7, 8, 9, 10, 11, 12};
    float h_C[M * N];

    // GPU-la A, B, C matrices-ku memory allocate pannudhu
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, sizeof(h_A));
    cudaMalloc(&d_B, sizeof(h_B));
    cudaMalloc(&d_C, sizeof(h_C));

    // Input matrices A, B-ah CPU-la irundhu GPU-ku copy pannudhu
    cudaMemcpy(d_A, h_A, sizeof(h_A), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeof(h_B), cudaMemcpyHostToDevice);

    // 2D thread block (16x16 = 256 threads) and grid size calculate pannudhu (round up)
    // x = columns (N), y = rows (M)
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (M + 15) / 16);
    matMul<<<blocks, threads>>>(d_A, d_B, d_C, M, K, N);

    // Output matrix C-ah GPU-la irundhu CPU-ku copy pannudhu
    cudaMemcpy(h_C, d_C, sizeof(h_C), cudaMemcpyDeviceToHost);

    // Output matrix C-ah row by row print pannudhu
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) printf("%.0f ", h_C[i * N + j]);
        printf("\n");
    }

    // GPU memory free pannudhu
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}