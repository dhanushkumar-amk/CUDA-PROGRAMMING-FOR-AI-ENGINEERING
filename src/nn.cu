// Enhanced XOR Neural Network in PURE CUDA (no cuBLAS / no external libs)
// Architecture: 2 inputs -> 8 hidden (tanh) -> 1 output (sigmoid)
// Enhancements:
//   - Fused Linear + Bias + Activation kernels (kammi kernel launches)
//   - Dedicated biasGrad kernel (dummy 'ones' GPU array thevai illa)
//   - GPU-side BCE Loss kernel (atomicAdd)
//   - Dynamic grid size helper (periya N/H-kum work aagum)
//   - Xavier weight initialization + cudaEvent GPU timing
// Compile: nvcc -arch=sm_86 src\nn.cu -o build\nn.exe
// Run:     .\build\nn.exe
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                         \
            printf("CUDA error line %d: %s\n", __LINE__,                  \
                   cudaGetErrorString(err));                              \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

const int N = 4;  // samples (XOR truth table: 4 rows)
const int I = 2;  // input features
const int H = 8;  // hidden neurons

// Dynamic grid calculation helper (round up)
inline int gridSize(int n, int threads) {
    return (n + threads - 1) / threads;
}

// ---------- Kernels ----------

// Fused Forward Hidden Layer: H = tanh(X * W1 + b1)
// MatMul + Bias + tanh moonum ore kernel-la pannudhu (fast!)
__global__ void linearTanhKernel(const float *X, const float *W, const float *b,
                                 float *out, int M, int K, int Ncol) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * Ncol) return;
    int row = idx / Ncol, col = idx % Ncol;
    float sum = b[col]; // bias direct-aa start-la add pannidudhu
    for (int k = 0; k < K; k++) {
        sum += X[row * K + k] * W[k * Ncol + col];
    }
    out[idx] = tanhf(sum);
}

// Fused Forward Output Layer: P = sigmoid(H * W2 + b2)
__global__ void linearSigmoidKernel(const float *H_in, const float *W, const float *b,
                                    float *out, int M, int K, int Ncol) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * Ncol) return;
    int row = idx / Ncol, col = idx % Ncol;
    float sum = b[col];
    for (int k = 0; k < K; k++) {
        sum += H_in[row * K + k] * W[k * Ncol + col];
    }
    out[idx] = 1.0f / (1.0f + expf(-sum));
}

// General MatMul kernel: C (M x Ncol) = A * B (transA=false) or A^T * B (transA=true)
__global__ void matMul(const float *A, const float *B, float *C,
                       int M, int K, int Ncol, bool transA) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * Ncol) return;
    int row = idx / Ncol, col = idx % Ncol;
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        float a = transA ? A[k * M + row] : A[row * K + k];
        sum += a * B[k * Ncol + col];
    }
    C[idx] = sum;
}

// GPU-side Binary Cross-Entropy (BCE) Loss calculation
// Mean loss = -(1/N) * sum(y * log(p) + (1-y) * log(1-p))
__global__ void bceLossKernel(const float *p, const float *y, float *lossOut, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        // log(0) NaN varama irukka p-ah safe range-ku clamp pannudhu
        float prob = fminf(fmaxf(p[i], 1e-7f), 1.0f - 1e-7f);
        float sampleLoss = -(y[i] * logf(prob) + (1.0f - y[i]) * logf(1.0f - prob));
        atomicAdd(lossOut, sampleLoss / size);
    }
}

// Output layer error gradient (BCE + Sigmoid combined derivative): (p - y) / N
__global__ void outputGrad(const float *p, const float *y, float *d, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) d[i] = (p[i] - y[i]) / size;
}

// Bias gradient: column-wise sum of upstream gradient d (M x Ncol) -> gb (Ncol)
// Separate 'ones' array GPU-la allocate panna thevai illa!
__global__ void biasGrad(const float *d, float *gb, int M, int Ncol) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= Ncol) return;
    float sum = 0.0f;
    for (int row = 0; row < M; row++) {
        sum += d[row * Ncol + col];
    }
    gb[col] = sum;
}

// Hidden layer tanh derivative: dh *= (1 - h^2)
__global__ void tanhGrad(float *dh, const float *h, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) dh[i] *= 1.0f - h[i] * h[i];
}

// Gradient descent weight/bias update: w -= lr * g
__global__ void update(float *w, const float *g, float lr, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) w[i] -= lr * g[i];
}

// ---------- Helpers ----------

// GPU memory allocate panni optionally host array copy pannudhu (illana 0-aa set pannudhu)
float *gpuAlloc(int size, const float *init = nullptr) {
    float *p;
    CUDA_CHECK(cudaMalloc(&p, size * sizeof(float)));
    if (init) {
        CUDA_CHECK(cudaMemcpy(p, init, size * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemset(p, 0, size * sizeof(float)));
    }
    return p;
}

// Xavier/Glorot uniform initialization: stable training-ku help pannum
float xavierWeight(int fanIn) {
    float limit = sqrtf(1.0f / fanIn);
    return (2.0f * rand() / RAND_MAX - 1.0f) * limit;
}

int main() {
    // XOR truth table inputs & expected outputs
    const float h_X[N * I] = {0, 0,  0, 1,  1, 0,  1, 1};
    const float h_Y[N]     = {0, 1, 1, 0};

    // Random initial weights (Xavier scaling)
    srand(42);
    float h_W1[I * H], h_W2[H];
    for (int i = 0; i < I * H; i++) h_W1[i] = xavierWeight(I);
    for (int i = 0; i < H; i++)     h_W2[i] = xavierWeight(H);

    // GPU-la data, weights, biases, activations, gradients & loss allocate pannudhu
    float *X    = gpuAlloc(N * I, h_X), *Y = gpuAlloc(N, h_Y);
    float *W1   = gpuAlloc(I * H, h_W1), *b1 = gpuAlloc(H);
    float *W2   = gpuAlloc(H, h_W2),     *b2 = gpuAlloc(1);
    float *Hid  = gpuAlloc(N * H),       *P  = gpuAlloc(N);
    float *dOut = gpuAlloc(N),           *dH = gpuAlloc(N * H);
    float *gW1  = gpuAlloc(I * H),       *gb1 = gpuAlloc(H);
    float *gW2  = gpuAlloc(H),           *gb2 = gpuAlloc(1);
    float *dLoss = gpuAlloc(1);

    const int T = 64;        // threads per block
    const float lr = 0.5f;   // learning rate
    const int epochs = 5000;
    float h_P[N], h_loss = 0.0f;

    // GPU training time measure panna CUDA events
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    for (int epoch = 0; epoch <= epochs; epoch++) {
        // 1. Forward pass (fused kernels)
        linearTanhKernel<<<gridSize(N * H, T), T>>>(X, W1, b1, Hid, N, I, H);
        linearSigmoidKernel<<<gridSize(N, T), T>>>(Hid, W2, b2, P, N, H, 1);

        // Ovvoru 500 epoch-kum GPU-la loss calculate panni print pannudhu
        if (epoch % 500 == 0) {
            CUDA_CHECK(cudaMemset(dLoss, 0, sizeof(float)));
            bceLossKernel<<<gridSize(N, T), T>>>(P, Y, dLoss, N);
            CUDA_CHECK(cudaMemcpy(&h_loss, dLoss, sizeof(float), cudaMemcpyDeviceToHost));
            printf("epoch %4d  loss %.5f\n", epoch, h_loss);
        }

        // 2. Backward pass (gradients compute pannudhu)
        outputGrad<<<gridSize(N, T), T>>>(P, Y, dOut, N);
        matMul<<<gridSize(H, T), T>>>(Hid, dOut, gW2, H, N, 1, true);
        biasGrad<<<gridSize(1, T), T>>>(dOut, gb2, N, 1);
        matMul<<<gridSize(N * H, T), T>>>(dOut, W2, dH, N, 1, H, false);
        tanhGrad<<<gridSize(N * H, T), T>>>(dH, Hid, N * H);
        matMul<<<gridSize(I * H, T), T>>>(X, dH, gW1, I, N, H, true);
        biasGrad<<<gridSize(H, T), T>>>(dH, gb1, N, H);

        // 3. Weights & biases update (Gradient Descent)
        update<<<gridSize(I * H, T), T>>>(W1, gW1, lr, I * H);
        update<<<gridSize(H, T), T>>>(b1, gb1, lr, H);
        update<<<gridSize(H, T), T>>>(W2, gW2, lr, H);
        update<<<gridSize(1, T), T>>>(b2, gb2, lr, 1);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // Final trained weights vachu oru clean forward pass panni predictions verify pannudhu
    linearTanhKernel<<<gridSize(N * H, T), T>>>(X, W1, b1, Hid, N, I, H);
    linearSigmoidKernel<<<gridSize(N, T), T>>>(Hid, W2, b2, P, N, H, 1);
    CUDA_CHECK(cudaMemcpy(h_P, P, sizeof(h_P), cudaMemcpyDeviceToHost));

    int correct = 0;
    printf("\nTraining time: %.2f ms (%d epochs)\n", ms, epochs);
    printf("\nPredictions:\n");
    for (int i = 0; i < N; i++) {
        int predClass = (h_P[i] >= 0.5f) ? 1 : 0;
        if (predClass == (int)h_Y[i]) correct++;
        printf("%.0f XOR %.0f = %.4f  -> class %d (expected %.0f)\n",
               h_X[i * I], h_X[i * I + 1], h_P[i], predClass, h_Y[i]);
    }
    printf("Accuracy: %d/%d (%.0f%%)\n", correct, N, 100.0f * correct / N);

    // CUDA events & GPU memory free pannudhu
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Extra cool feature: GPU-la parallel-aa 16x16 grid (256 points) predict panni
    // XOR Decision Boundary ASCII heatmap print pannudhu!
    const int G = 16;
    float h_gridX[G * G * I], h_gridP[G * G];
    for (int row = 0; row < G; row++) {
        for (int col = 0; col < G; col++) {
            int idx = row * G + col;
            h_gridX[idx * I]     = (float)col / (G - 1); // x1: 0 -> 1
            h_gridX[idx * I + 1] = (float)row / (G - 1); // x2: 0 -> 1
        }
    }
    float *d_gridX = gpuAlloc(G * G * I, h_gridX);
    float *d_gridH = gpuAlloc(G * G * H);
    float *d_gridP = gpuAlloc(G * G);

    // Trained weights vachu 256 points-um ore nerathula GPU-la predict pannudhu
    linearTanhKernel<<<gridSize(G * G * H, T), T>>>(d_gridX, W1, b1, d_gridH, G * G, I, H);
    linearSigmoidKernel<<<gridSize(G * G, T), T>>>(d_gridH, W2, b2, d_gridP, G * G, H, 1);
    CUDA_CHECK(cudaMemcpy(h_gridP, d_gridP, sizeof(h_gridP), cudaMemcpyDeviceToHost));

    // Visual heatmap: '.' = ~0 (low), '+' = ~0.5 (boundary), '#' = ~1 (high)
    const char shades[] = " .:-=+*#%@";
    printf("\nXOR Decision Boundary (GPU 16x16 Heatmap):\n");
    printf("   x1: 0");
    for (int col = 0; col < G * 2 - 7; col++) printf(" ");
    printf("1\n");
    for (int row = G - 1; row >= 0; row--) {
        printf(row == G - 1 ? "x2=1 |" : (row == 0 ? "x2=0 |" : "     |"));
        for (int col = 0; col < G; col++) {
            float prob = h_gridP[row * G + col];
            int s = (int)(prob * 9.99f);
            printf("%c%c", shades[s], shades[s]);
        }
        printf("|\n");
    }

    float *all[] = {X, Y, W1, b1, W2, b2, Hid, P, dOut, dH, gW1, gb1, gW2, gb2,
                    dLoss, d_gridX, d_gridH, d_gridP};
    for (float *p : all) cudaFree(p);
    return 0;
}