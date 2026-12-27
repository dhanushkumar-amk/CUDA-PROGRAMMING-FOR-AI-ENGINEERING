#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

// CUDA error checking macro - ovvoru CUDA call fail aana immediate-aa line number-oda kaattum
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                                \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

inline int divUp(int n, int t) { return (n + t - 1) / t; }

// ---------- 1. Embeddings (Token + Positional) ----------

// out[b, t, d] = tokEmb[tok[b, t], d] + posEmb[t, d]
__global__ void embedForwardKernel(const int *tok, const float *tokEmb,
                                   const float *posEmb, float *out,
                                   int B, int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * D;
    if (idx >= total) return;
    int d = idx % D;
    int bt = idx / D;
    int t = bt % T;
    int tokenId = tok[bt];
    out[idx] = tokEmb[tokenId * D + d] + posEmb[t * D + d];
}

// Embedding backward: atomicAdd moolama gradients-ah tokEmb & posEmb-ku accumulate pannum
__global__ void embedBackwardKernel(const int *tok, const float *dOut,
                                    float *dTokEmb, float *dPosEmb,
                                    int B, int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * D;
    if (idx >= total) return;
    int d = idx % D;
    int bt = idx / D;
    int t = bt % T;
    int tokenId = tok[bt];
    float g = dOut[idx];
    atomicAdd(&dTokEmb[tokenId * D + d], g);
    atomicAdd(&dPosEmb[t * D + d], g);
}

// ---------- 2. Linear Layer (Tiled MatMul + Bias) ----------

#define TILE 16

// Forward: Y (M x N) = X (M x K) @ W (K x N) + b (N)
// Fast shared memory tiling use pannudhu (tiledMatMul.cu concept!)
__global__ void linearForwardKernel(const float *X, const float *W, const float *b,
                                    float *Y, int M, int K, int N) {
    __shared__ float Xs[TILE][TILE];
    __shared__ float Ws[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float sum = (col < N && b != nullptr) ? b[col] : 0.0f;
    for (int s = 0; s < K; s += TILE) {
        Xs[ty][tx] = (row < M && s + tx < K) ? X[row * K + s + tx] : 0.0f;
        Ws[ty][tx] = (s + ty < K && col < N) ? W[(s + ty) * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; k++) sum += Xs[ty][k] * Ws[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) Y[row * N + col] = sum;
}

// Backward dX (M x K) = dY (M x N) @ W^T (N x K)  [Tiled 16x16 shared memory]
__global__ void linearBackwardXKernel(const float *dY, const float *W, float *dX,
                                      int M, int K, int N) {
    __shared__ float dYs[TILE][TILE];
    __shared__ float Ws[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty; // m
    int col = blockIdx.x * TILE + tx; // k

    float sum = 0.0f;
    for (int s = 0; s < N; s += TILE) {
        dYs[ty][tx] = (row < M && s + tx < N) ? dY[row * N + s + tx] : 0.0f;
        // W^T[s+ty, col] = W[col, s+ty]
        Ws[ty][tx]  = (col < K && s + ty < N) ? W[col * N + s + ty] : 0.0f;
        __syncthreads();
        for (int n = 0; n < TILE; n++) sum += dYs[ty][n] * Ws[n][tx];
        __syncthreads();
    }
    if (row < M && col < K) dX[row * K + col] = sum;
}

// Backward dW (K x N) += X^T (K x M) @ dY (M x N)  [Tiled 16x16 shared memory]
__global__ void linearBackwardWKernel(const float *X, const float *dY, float *dW,
                                      int M, int K, int N) {
    __shared__ float Xs[TILE][TILE];
    __shared__ float dYs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty; // k
    int col = blockIdx.x * TILE + tx; // n

    float sum = 0.0f;
    for (int s = 0; s < M; s += TILE) {
        // X^T[row, s+tx] = X[s+tx, row]
        Xs[ty][tx]  = (s + tx < M && row < K) ? X[(s + tx) * K + row] : 0.0f;
        dYs[ty][tx] = (s + ty < M && col < N) ? dY[(s + ty) * N + col] : 0.0f;
        __syncthreads();
        for (int m = 0; m < TILE; m++) sum += Xs[ty][m] * dYs[m][tx];
        __syncthreads();
    }
    if (row < K && col < N) dW[row * N + col] += sum;
}

// Backward db (N) += sum_m dY (M x N)
__global__ void linearBackwardBKernel(const float *dY, float *db, int M, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float sum = 0.0f;
    for (int m = 0; m < M; m++) sum += dY[m * N + n];
    db[n] += sum;
}

// ---------- 3. Layer Normalization (Parallel Shared Memory Reduction) ----------

#define LN_THREADS 64

// Oru block = oru token row (N rows, D cols)
// Forward: y = gamma * (x - mean) * rstd + beta
__global__ void layerNormForwardKernel(const float *x, const float *gamma,
                                       const float *beta, float *y,
                                       float *meanOut, float *rstdOut,
                                       int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;
    int t = threadIdx.x;
    __shared__ float sBuf[LN_THREADS];
    const float *xr = x + row * D;
    float *yr = y + row * D;

    // Parallel sum -> mean
    float localSum = 0.0f;
    for (int i = t; i < D; i += LN_THREADS) localSum += xr[i];
    sBuf[t] = localSum;
    __syncthreads();
    for (int s = LN_THREADS / 2; s > 0; s /= 2) {
        if (t < s) sBuf[t] += sBuf[t + s];
        __syncthreads();
    }
    float mean = sBuf[0] / D;
    __syncthreads();

    // Parallel variance
    float localVar = 0.0f;
    for (int i = t; i < D; i += LN_THREADS) {
        float diff = xr[i] - mean;
        localVar += diff * diff;
    }
    sBuf[t] = localVar;
    __syncthreads();
    for (int s = LN_THREADS / 2; s > 0; s /= 2) {
        if (t < s) sBuf[t] += sBuf[t + s];
        __syncthreads();
    }
    float rstd = 1.0f / sqrtf(sBuf[0] / D + 1e-5f);
    if (t == 0) {
        meanOut[row] = mean;
        rstdOut[row] = rstd;
    }

    // Parallel normalize
    for (int i = t; i < D; i += LN_THREADS) {
        float norm = (xr[i] - mean) * rstd;
        yr[i] = gamma[i] * norm + beta[i];
    }
}

// LayerNorm exact analytical backward (parallel shared memory reduction)
__global__ void layerNormBackwardKernel(const float *dY, const float *x,
                                        const float *gamma, const float *meanIn,
                                        const float *rstdIn,
                                        float *dX, float *dGamma, float *dBeta,
                                        int N, int D) {
    int row = blockIdx.x;
    if (row >= N) return;
    int t = threadIdx.x;
    __shared__ float s1[LN_THREADS];
    __shared__ float s2[LN_THREADS];

    const float *dyr = dY + row * D;
    const float *xr = x + row * D;
    float *dxr = dX + row * D;
    float mean = meanIn[row];
    float rstd = rstdIn[row];

    float l1 = 0.0f, l2 = 0.0f;
    for (int i = t; i < D; i += LN_THREADS) {
        float norm = (xr[i] - mean) * rstd;
        float dy = dyr[i];
        atomicAdd(&dGamma[i], dy * norm);
        atomicAdd(&dBeta[i], dy);
        float dnorm = dy * gamma[i];
        l1 += dnorm;
        l2 += dnorm * norm;
    }
    s1[t] = l1;
    s2[t] = l2;
    __syncthreads();
    for (int s = LN_THREADS / 2; s > 0; s /= 2) {
        if (t < s) {
            s1[t] += s1[t + s];
            s2[t] += s2[t + s];
        }
        __syncthreads();
    }
    float dnorm_mean = s1[0] / D;
    float dnorm_norm_mean = s2[0] / D;

    for (int i = t; i < D; i += LN_THREADS) {
        float norm = (xr[i] - mean) * rstd;
        float dnorm = dyr[i] * gamma[i];
        dxr[i] += rstd * (dnorm - dnorm_mean - norm * dnorm_norm_mean);
    }
}

// ---------- 4. Multi-Head Causal Self-Attention ----------

// Oru thread = oru (b, h, t) combination
// Causal mask: s <= t mattum attend pannum (future tokens paakka koodadhu!)
__global__ void attentionForwardKernel(const float *Q, const float *K, const float *V,
                                       float *attProbs, float *out,
                                       int B, int T, int H, int HD) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * T;
    if (idx >= total) return;

    int t = idx % T;
    int bh = idx / T;
    int h = bh % H;
    int b = bh / H;
    int D = H * HD;
    float scale = 1.0f / sqrtf((float)HD);

    const float *q = Q + (b * T + t) * D + h * HD;
    float *probs = attProbs + ((b * H + h) * T + t) * T;

    // Step 1: Scaled dot-product scores + max (numerically stable softmax)
    float mx = -INFINITY;
    for (int s = 0; s <= t; s++) {
        const float *k = K + (b * T + s) * D + h * HD;
        float dot = 0.0f;
        for (int d = 0; d < HD; d++) dot += q[d] * k[d];
        float sc = dot * scale;
        probs[s] = sc;
        if (sc > mx) mx = sc;
    }
    // Step 2: Softmax normalize over 0..t
    float sum = 0.0f;
    for (int s = 0; s <= t; s++) {
        float e = expf(probs[s] - mx);
        probs[s] = e;
        sum += e;
    }
    float invSum = 1.0f / sum;
    for (int s = 0; s <= t; s++) probs[s] *= invSum;
    for (int s = t + 1; s < T; s++) probs[s] = 0.0f;

    // Step 3: Weighted sum of V
    float *o = out + (b * T + t) * D + h * HD;
    for (int d = 0; d < HD; d++) {
        float acc = 0.0f;
        for (int s = 0; s <= t; s++) {
            const float *v = V + (b * T + s) * D + h * HD;
            acc += probs[s] * v[d];
        }
        o[d] = acc;
    }
}

// Multi-Head Causal Self-Attention exact backward
__global__ void attentionBackwardKernel(const float *dOut, const float *Q,
                                        const float *K, const float *V,
                                        const float *attProbs,
                                        float *dQ, float *dK, float *dV,
                                        int B, int T, int H, int HD) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * T;
    if (idx >= total) return;

    int t = idx % T;
    int bh = idx / T;
    int h = bh % H;
    int b = bh / H;
    int D = H * HD;
    float scale = 1.0f / sqrtf((float)HD);

    const float *dout = dOut + (b * T + t) * D + h * HD;
    const float *q = Q + (b * T + t) * D + h * HD;
    const float *probs = attProbs + ((b * H + h) * T + t) * T;

    // Local buffer for dAtt (T <= 64)
    float dAtt[64];
    float dotPD = 0.0f;

    // Step 1: dV += probs * dOut, and compute dAtt[s] = dOut . V[s]
    for (int s = 0; s <= t; s++) {
        const float *v = V + (b * T + s) * D + h * HD;
        float *dv = dV + (b * T + s) * D + h * HD;
        float da = 0.0f;
        for (int d = 0; d < HD; d++) {
            atomicAdd(&dv[d], probs[s] * dout[d]);
            da += dout[d] * v[d];
        }
        dAtt[s] = da;
        dotPD += probs[s] * da;
    }

    // Step 2: Softmax backward -> dScore[s], then dQ & dK
    float *dq = dQ + (b * T + t) * D + h * HD;
    for (int s = 0; s <= t; s++) {
        float dScore = probs[s] * (dAtt[s] - dotPD) * scale;
        const float *k = K + (b * T + s) * D + h * HD;
        float *dk = dK + (b * T + s) * D + h * HD;
        for (int d = 0; d < HD; d++) {
            atomicAdd(&dq[d], dScore * k[d]);
            atomicAdd(&dk[d], dScore * q[d]);
        }
    }
}

// ---------- 5. GELU Activation (GPT-2 tanh approximation) ----------

__global__ void geluForwardKernel(const float *x, float *y, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float v = x[i];
    float c = 0.7978845608f * (v + 0.044715f * v * v * v);
    y[i] = 0.5f * v * (1.0f + tanhf(c));
}

__global__ void geluBackwardKernel(const float *dY, const float *x, float *dX, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float v = x[i];
    float k = 0.7978845608f; // sqrt(2 / pi)
    float u = k * (v + 0.044715f * v * v * v);
    float th = tanhf(u);
    float du = k * (1.0f + 3.0f * 0.044715f * v * v);
    float grad = 0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * du;
    dX[i] = dY[i] * grad;
}

// ---------- 6. Residual Add & Cross-Entropy Loss ----------

__global__ void addKernel(const float *a, const float *b, float *out, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) out[i] = a[i] + b[i];
}

__global__ void addInPlaceKernel(float *dst, const float *src, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) dst[i] += src[i];
}

// Cross-Entropy Loss + Combined Softmax-CE Gradient (oru row = oru token)
__global__ void crossEntropyKernel(const float *logits, const int *targets,
                                   float *dLogits, float *lossOut,
                                   int N, int V) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float *l = logits + row * V;
    float *dl = dLogits + row * V;

    float mx = -INFINITY;
    for (int v = 0; v < V; v++) if (l[v] > mx) mx = l[v];
    float sum = 0.0f;
    for (int v = 0; v < V; v++) sum += expf(l[v] - mx);
    float invSum = 1.0f / sum;

    int tgt = targets[row];
    float pTgt = fmaxf(expf(l[tgt] - mx) * invSum, 1e-7f);
    atomicAdd(lossOut, -logf(pTgt) / (float)N);

    float invN = 1.0f / (float)N;
    for (int v = 0; v < V; v++) {
        float p = expf(l[v] - mx) * invSum;
        dl[v] = (p - (v == tgt ? 1.0f : 0.0f)) * invN;
    }
}

// ---------- 7. AdamW Optimizer (Pure CUDA) ----------

__global__ void adamWKernel(float *param, const float *grad, float *m, float *v,
                            float lr, float beta1, float beta2,
                            float eps, float wd, float bc1, float bc2,
                            int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float g = grad[i];
    // Weight decay (AdamW decoupled)
    float p = param[i] - lr * wd * param[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float mHat = mi / bc1;
    float vHat = vi / bc2;
    param[i] = p - lr * mHat / (sqrtf(vHat) + eps);
}
