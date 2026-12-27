#include <cstdio>
#include <cmath>

// oru block = oru token (N <= 256)
__global__ void selfAttention(const float *X, float *out, int N, int D) {
    __shared__ float temp[256];
    int i = blockIdx.x;    // current token
    int j = threadIdx.x;   // compare panra token

    // 1. score = dot product / sqrt(D)
    float score = -INFINITY;
    if (j < N) {
        score = 0.0f;
        for (int d = 0; d < D; d++) score += X[i * D + d] * X[j * D + d];
        score /= sqrtf((float)D);
    }

    // 2. softmax: max
    temp[j] = score;
    __syncthreads();
    for (int s = 128; s > 0; s /= 2) {
        if (j < s) temp[j] = fmaxf(temp[j], temp[j + s]);
        __syncthreads();
    }
    float mx = temp[0];
    __syncthreads();

    // 2. softmax: total
    float e = (j < N) ? expf(score - mx) : 0.0f;
    temp[j] = e;
    __syncthreads();
    for (int s = 128; s > 0; s /= 2) {
        if (j < s) temp[j] += temp[j + s];
        __syncthreads();
    }

    // 3. weighted sum
    if (j < N) {
        float w = e / temp[0];
        for (int d = 0; d < D; d++) atomicAdd(&out[i * D + d], w * X[j * D + d]);
    }
}

int main() {
    const int N = 3, D = 2;
    float h_X[N * D] = {1, 0,  0, 1,  1, 1};
    float h_out[N * D];

    float *d_X, *d_out;
    cudaMalloc(&d_X, sizeof(h_X));
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemcpy(d_X, h_X, sizeof(h_X), cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, sizeof(h_out));

    selfAttention<<<N, 256>>>(d_X, d_out, N, D);

    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; i++)
        printf("%.4f %.4f\n", h_out[i * D], h_out[i * D + 1]);

    cudaFree(d_X);
    cudaFree(d_out);
    return 0;
}