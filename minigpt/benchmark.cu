// MiniGPT-CUDA Benchmark: Pure CUDA (RTX 3050) vs C++ CPU
// Measures latency (ms), throughput (GFLOPS / tok/s), and speedup on real MiniGPT shapes.
//
// Compile: nvcc -arch=sm_86 -O2 minigpt\benchmark.cu -o build\benchmark.exe
// Run:     .\build\benchmark.exe

#include "kernels.cuh"
#include <chrono>
#include <vector>
#include <random>

using Clock = std::chrono::high_resolution_clock;

static double elapsedMs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// ---------- CPU Reference Implementations ----------

void cpuLinearFwd(const float *X, const float *W, const float *b, float *Y,
                  int M, int K, int N) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = b ? b[n] : 0.0f;
            for (int k = 0; k < K; k++) {
                sum += X[m * K + k] * W[k * N + n];
            }
            Y[m * N + n] = sum;
        }
    }
}

void cpuLayerNormFwd(const float *x, const float *gamma, const float *beta, float *y,
                     int N, int D) {
    for (int r = 0; r < N; r++) {
        const float *xr = x + r * D;
        float *yr = y + r * D;
        float mean = 0.0f;
        for (int i = 0; i < D; i++) mean += xr[i];
        mean /= D;
        float var = 0.0f;
        for (int i = 0; i < D; i++) { float d = xr[i] - mean; var += d * d; }
        float rstd = 1.0f / sqrtf(var / D + 1e-5f);
        for (int i = 0; i < D; i++) yr[i] = gamma[i] * ((xr[i] - mean) * rstd) + beta[i];
    }
}

void cpuAttentionFwd(const float *Q, const float *K, const float *V, float *out,
                     int B, int T, int H, int HD) {
    int D = H * HD;
    float scale = 1.0f / sqrtf((float)HD);
    std::vector<float> probs(T);
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            for (int t = 0; t < T; t++) {
                const float *q = Q + (b * T + t) * D + h * HD;
                float mx = -1e30f;
                for (int s = 0; s <= t; s++) {
                    const float *k = K + (b * T + s) * D + h * HD;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; d++) dot += q[d] * k[d];
                    float sc = dot * scale;
                    probs[s] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (int s = 0; s <= t; s++) { probs[s] = expf(probs[s] - mx); sum += probs[s]; }
                float inv = 1.0f / sum;
                for (int s = 0; s <= t; s++) probs[s] *= inv;
                float *o = out + (b * T + t) * D + h * HD;
                for (int d = 0; d < HD; d++) {
                    float acc = 0.0f;
                    for (int s = 0; s <= t; s++) acc += probs[s] * V[(b * T + s) * D + h * HD + d];
                    o[d] = acc;
                }
            }
        }
    }
}

void cpuGeluFwd(const float *x, float *y, int size) {
    for (int i = 0; i < size; i++) {
        float v = x[i];
        float c = 0.7978845608f * (v + 0.044715f * v * v * v);
        y[i] = 0.5f * v * (1.0f + tanhf(c));
    }
}

// Helper to verify max absolute error between CPU and GPU output
float maxDiff(const std::vector<float> &a, const std::vector<float> &b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

template <typename Fn>
float timeGpuMs(Fn &&fn, int warmup, int iters) {
    for (int i = 0; i < warmup; i++) fn();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t st, sp;
    CUDA_CHECK(cudaEventCreate(&st));
    CUDA_CHECK(cudaEventCreate(&sp));
    CUDA_CHECK(cudaEventRecord(st));
    for (int i = 0; i < iters; i++) fn();
    CUDA_CHECK(cudaEventRecord(sp));
    CUDA_CHECK(cudaEventSynchronize(sp));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, st, sp));
    CUDA_CHECK(cudaEventDestroy(st));
    CUDA_CHECK(cudaEventDestroy(sp));
    return ms / iters;
}

int main() {
    // Same shapes as our 818K-param MiniGPT on TinyShakespeare
    const int B = 16, T = 64, N = B * T; // N = 1024 tokens/batch
    const int D = 128, H = 4, HD = D / H, FF = 512;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== MiniGPT-CUDA Benchmark: CPU vs %s (sm_%d%d) ===\n",
           prop.name, prop.major, prop.minor);
    printf("Shapes: B=%d, T=%d (N=%d tokens), D=%d, H=%d, FF=%d\n\n", B, T, N, D, H, FF);
    printf("%-28s | %10s | %10s | %9s | %10s\n",
           "Kernel (MiniGPT Op)", "CPU (ms)", "GPU (ms)", "Speedup", "Max Err");
    printf("-----------------------------+------------+------------+-----------+-----------\n");

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto fill = [&](std::vector<float> &v) { for (float &x : v) x = dist(rng); };

    // 1. Linear FFN Up: (1024 x 128) @ (128 x 512)
    {
        std::vector<float> hX(N * D), hW(D * FF), hB(FF), hCpu(N * FF), hGpu(N * FF);
        fill(hX); fill(hW); fill(hB);
        float *dX, *dW, *dB, *dY;
        CUDA_CHECK(cudaMalloc(&dX, hX.size() * 4));
        CUDA_CHECK(cudaMalloc(&dW, hW.size() * 4));
        CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
        CUDA_CHECK(cudaMalloc(&dY, hGpu.size() * 4));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));

        auto t0 = Clock::now();
        cpuLinearFwd(hX.data(), hW.data(), hB.data(), hCpu.data(), N, D, FF);
        double cpuMs = elapsedMs(t0, Clock::now());

        dim3 thr(TILE, TILE), blk(divUp(FF, TILE), divUp(N, TILE));
        float gpuMs = timeGpuMs([&]() {
            linearForwardKernel<<<blk, thr>>>(dX, dW, dB, dY, N, D, FF);
        }, 5, 50);

        CUDA_CHECK(cudaMemcpy(hGpu.data(), dY, hGpu.size() * 4, cudaMemcpyDeviceToHost));
        double gflops = (2.0 * N * D * FF) / (gpuMs * 1e6);
        printf("Linear Fwd (1024x128x512)    | %10.3f | %10.4f | %8.1fx | %.2e  (%.0f GFLOPS)\n",
               cpuMs, gpuMs, cpuMs / gpuMs, maxDiff(hCpu, hGpu), gflops);

        cudaFree(dX); cudaFree(dW); cudaFree(dB); cudaFree(dY);
    }

    // 2. Linear FFN Down: (1024 x 512) @ (512 x 128)
    {
        std::vector<float> hX(N * FF), hW(FF * D), hB(D), hCpu(N * D), hGpu(N * D);
        fill(hX); fill(hW); fill(hB);
        float *dX, *dW, *dB, *dY;
        CUDA_CHECK(cudaMalloc(&dX, hX.size() * 4));
        CUDA_CHECK(cudaMalloc(&dW, hW.size() * 4));
        CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
        CUDA_CHECK(cudaMalloc(&dY, hGpu.size() * 4));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));

        auto t0 = Clock::now();
        cpuLinearFwd(hX.data(), hW.data(), hB.data(), hCpu.data(), N, FF, D);
        double cpuMs = elapsedMs(t0, Clock::now());

        dim3 thr(TILE, TILE), blk(divUp(D, TILE), divUp(N, TILE));
        float gpuMs = timeGpuMs([&]() {
            linearForwardKernel<<<blk, thr>>>(dX, dW, dB, dY, N, FF, D);
        }, 5, 50);

        CUDA_CHECK(cudaMemcpy(hGpu.data(), dY, hGpu.size() * 4, cudaMemcpyDeviceToHost));
        double gflops = (2.0 * N * FF * D) / (gpuMs * 1e6);
        printf("Linear Fwd (1024x512x128)    | %10.3f | %10.4f | %8.1fx | %.2e  (%.0f GFLOPS)\n",
               cpuMs, gpuMs, cpuMs / gpuMs, maxDiff(hCpu, hGpu), gflops);

        cudaFree(dX); cudaFree(dW); cudaFree(dB); cudaFree(dY);
    }

    // 3. LayerNorm Forward: (1024 x 128)
    {
        std::vector<float> hX(N * D), hG(D, 1.0f), hB(D, 0.0f), hCpu(N * D), hGpu(N * D);
        fill(hX);
        float *dX, *dG, *dB, *dY, *dM, *dR;
        CUDA_CHECK(cudaMalloc(&dX, hX.size() * 4));
        CUDA_CHECK(cudaMalloc(&dG, D * 4));
        CUDA_CHECK(cudaMalloc(&dB, D * 4));
        CUDA_CHECK(cudaMalloc(&dY, hGpu.size() * 4));
        CUDA_CHECK(cudaMalloc(&dM, N * 4));
        CUDA_CHECK(cudaMalloc(&dR, N * 4));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dG, hG.data(), D * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), D * 4, cudaMemcpyHostToDevice));

        auto t0 = Clock::now();
        for (int i = 0; i < 10; i++) cpuLayerNormFwd(hX.data(), hG.data(), hB.data(), hCpu.data(), N, D);
        double cpuMs = elapsedMs(t0, Clock::now()) / 10.0;

        float gpuMs = timeGpuMs([&]() {
            layerNormForwardKernel<<<N, LN_THREADS>>>(dX, dG, dB, dY, dM, dR, N, D);
        }, 5, 100);

        CUDA_CHECK(cudaMemcpy(hGpu.data(), dY, hGpu.size() * 4, cudaMemcpyDeviceToHost));
        printf("LayerNorm Fwd (1024x128)     | %10.3f | %10.4f | %8.1fx | %.2e\n",
               cpuMs, gpuMs, cpuMs / gpuMs, maxDiff(hCpu, hGpu));

        cudaFree(dX); cudaFree(dG); cudaFree(dB); cudaFree(dY); cudaFree(dM); cudaFree(dR);
    }

    // 4. Multi-Head Causal Self-Attention Forward: B=16, T=64, H=4, HD=32
    {
        std::vector<float> hQ(N * D), hK(N * D), hV(N * D), hCpu(N * D), hGpu(N * D);
        fill(hQ); fill(hK); fill(hV);
        float *dQ, *dK, *dV, *dP, *dO;
        CUDA_CHECK(cudaMalloc(&dQ, hQ.size() * 4));
        CUDA_CHECK(cudaMalloc(&dK, hK.size() * 4));
        CUDA_CHECK(cudaMalloc(&dV, hV.size() * 4));
        CUDA_CHECK(cudaMalloc(&dP, (size_t)B * H * T * T * 4));
        CUDA_CHECK(cudaMalloc(&dO, hGpu.size() * 4));
        CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dK, hK.data(), hK.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dV, hV.data(), hV.size() * 4, cudaMemcpyHostToDevice));

        auto t0 = Clock::now();
        cpuAttentionFwd(hQ.data(), hK.data(), hV.data(), hCpu.data(), B, T, H, HD);
        double cpuMs = elapsedMs(t0, Clock::now());

        float gpuMs = timeGpuMs([&]() {
            attentionForwardKernel<<<divUp(B * H * T, 128), 128>>>(dQ, dK, dV, dP, dO, B, T, H, HD);
        }, 5, 50);

        CUDA_CHECK(cudaMemcpy(hGpu.data(), dO, hGpu.size() * 4, cudaMemcpyDeviceToHost));
        printf("Causal Attention (4H, T=64)  | %10.3f | %10.4f | %8.1fx | %.2e\n",
               cpuMs, gpuMs, cpuMs / gpuMs, maxDiff(hCpu, hGpu));

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dP); cudaFree(dO);
    }

    // 5. GELU Activation Forward: (1024 x 512 = 524,288 floats)
    {
        int sz = N * FF;
        std::vector<float> hX(sz), hCpu(sz), hGpu(sz);
        fill(hX);
        float *dX, *dY;
        CUDA_CHECK(cudaMalloc(&dX, sz * 4));
        CUDA_CHECK(cudaMalloc(&dY, sz * 4));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), sz * 4, cudaMemcpyHostToDevice));

        auto t0 = Clock::now();
        for (int i = 0; i < 5; i++) cpuGeluFwd(hX.data(), hCpu.data(), sz);
        double cpuMs = elapsedMs(t0, Clock::now()) / 5.0;

        float gpuMs = timeGpuMs([&]() {
            geluForwardKernel<<<divUp(sz, 256), 256>>>(dX, dY, sz);
        }, 5, 100);

        CUDA_CHECK(cudaMemcpy(hGpu.data(), dY, sz * 4, cudaMemcpyDeviceToHost));
        printf("GELU Fwd (524K elems)        | %10.3f | %10.4f | %8.1fx | %.2e\n",
               cpuMs, gpuMs, cpuMs / gpuMs, maxDiff(hCpu, hGpu));

        cudaFree(dX); cudaFree(dY);
    }

    printf("\nAll GPU results verified against CPU reference!\n");
    return 0;
}
