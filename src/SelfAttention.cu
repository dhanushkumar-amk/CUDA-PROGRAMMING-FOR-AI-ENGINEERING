#include <cstdio>
#include <cmath>

// Scaled Dot-Product Self-Attention kernel (simplified: Q = K = V = X)
// Formula: out = softmax((X * X^T) / sqrt(D)) * X
// Oru block = oru token (N <= 256)
__global__ void selfAttention(const float *X, float *out, int N, int D) {
    // Oru block-la irukkura 256 threads-um share panna fast shared memory
    __shared__ float temp[256];
    int i = blockIdx.x;  // Current token index (row)
    int j = threadIdx.x; // Compare panra token index (col)

    // Step 1: Scaled Dot-Product score = (X[i] . X[j]) / sqrt(D)
    // Extra threads (j >= N) max-ah affect pannama irukka -INFINITY set pannudhu
    float score = -INFINITY;
    if (j < N) {
        score = 0.0f;
        for (int d = 0; d < D; d++) score += X[i * D + d] * X[j * D + d];
        score /= sqrtf((float)D);
    }

    // Step 2a: Softmax - row-oda maximum score (mx) kandupidikkudhu (overflow prevent panna)
    temp[j] = score;
    __syncthreads();
    for (int s = 128; s > 0; s /= 2) {
        if (j < s) temp[j] = fmaxf(temp[j], temp[j + s]);
        __syncthreads();
    }
    float mx = temp[0]; // Max score ella threads-um save pannikkum
    // temp[] overwrite pannuradhukku munnadi ella threads-um mx padikkattum
    __syncthreads();

    // Step 2b: Softmax - exp(score - max) calculate panni total sum kandupidikkudhu
    float e = (j < N) ? expf(score - mx) : 0.0f;
    temp[j] = e;
    __syncthreads();
    for (int s = 128; s > 0; s /= 2) {
        if (j < s) temp[j] += temp[j + s];
        __syncthreads();
    }

    // Step 3: Weighted sum -> ovvoru token j-oda attention weight (w = e / sum) * X[j]
    // Ella threads-um ore out[i, d]-la add pannura naala atomicAdd use pandrom
    if (j < N) {
        float w = e / temp[0];
        for (int d = 0; d < D; d++) atomicAdd(&out[i * D + d], w * X[j * D + d]);
    }
}

int main() {
    // 3 tokens, each of embedding dimension D = 2
    // Token 0 = [1, 0], Token 1 = [0, 1], Token 2 = [1, 1]
    const int N = 3, D = 2;
    float h_X[N * D] = {1, 0,  0, 1,  1, 1};
    float h_out[N * D];

    // GPU-la input & output memory allocate pannudhu
    float *d_X, *d_out;
    cudaMalloc(&d_X, sizeof(h_X));
    cudaMalloc(&d_out, sizeof(h_out));

    // Input X-ah GPU-ku copy pannudhu
    cudaMemcpy(d_X, h_X, sizeof(h_X), cudaMemcpyHostToDevice);
    // atomicAdd use pannura naala output-ah starting-la 0-aa set pannudhu (mukkiyam!)
    cudaMemset(d_out, 0, sizeof(h_out));

    // Oru token-ku oru block (3 blocks x 256 threads) launch pannudhu
    selfAttention<<<N, 256>>>(d_X, d_out, N, D);

    // Output-ah GPU-la irundhu CPU-ku copy panni ovvoru token print pannudhu
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; i++)
        printf("%.4f %.4f\n", h_out[i * D], h_out[i * D + 1]);

    // GPU memory free pannudhu
    cudaFree(d_X);
    cudaFree(d_out);
    return 0;
}