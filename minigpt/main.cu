// MiniGPT-CUDA: Character-Level Decoder-Only Transformer LLM from Scratch in PURE CUDA
// Zero ML libraries (no PyTorch, no cuBLAS, no cuDNN).
//
// Compile:
//   nvcc -arch=sm_86 -O2 minigpt\main.cu -o build\minigpt.exe
// Run:
//   .\build\minigpt.exe

#include "kernels.cuh"
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <map>
#include <random>

// ---------- Hyperparameters (Scaled for TinyShakespeare - ~850K params) ----------
static const int CTX_LEN  = 64;   // Context window (T)
static const int D_MODEL  = 128;  // Embedding dimension (D)
static const int N_HEADS  = 4;    // Attention heads (H)
static const int HEAD_DIM = D_MODEL / N_HEADS; // 32
static const int FF_DIM   = 512;  // Feed-Forward hidden dim (4 * D)
static const int N_LAYERS = 4;    // Transformer blocks (L)
static const int BATCH    = 16;   // Mini-batch size (B) -> 1024 tokens/step
static const int STEPS    = 3000; // Training steps (~3M tokens seen)
static const int WARMUP   = 150;  // Linear LR warmup steps
static const int EVAL_EVERY = 250;
static const int EVAL_BATCHES = 10;
static const float LR_MAX = 0.003f;
static const float LR_MIN = 0.0003f;
static const float WD     = 0.01f;

// Linear warmup + Cosine annealing learning rate schedule
float getLR(int step) {
    if (step < WARMUP) {
        return LR_MAX * (float)step / (float)WARMUP;
    }
    float progress = (float)(step - WARMUP) / (float)(STEPS - WARMUP);
    return LR_MIN + 0.5f * (LR_MAX - LR_MIN) * (1.0f + cosf(3.14159265f * progress));
}

// Simple GPU parameter tensor with gradient + AdamW moment buffers
struct Param {
    int size = 0;
    bool decay = true;
    float *data = nullptr;
    float *grad = nullptr;
    float *m = nullptr;
    float *v = nullptr;

    void init(int n, float scale, bool useDecay = true) {
        size = n;
        decay = useDecay;
        CUDA_CHECK(cudaMalloc(&data, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&grad, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&v, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(grad, 0, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(m, 0, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(v, 0, n * sizeof(float)));

        std::vector<float> h(n);
        for (int i = 0; i < n; i++) {
            float u = (2.0f * rand() / (float)RAND_MAX) - 1.0f;
            h[i] = u * scale;
        }
        CUDA_CHECK(cudaMemcpy(data, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    }

    void initConst(int n, float val) {
        size = n;
        decay = false;
        CUDA_CHECK(cudaMalloc(&data, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&grad, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&v, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(grad, 0, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(m, 0, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(v, 0, n * sizeof(float)));

        std::vector<float> h(n, val);
        CUDA_CHECK(cudaMemcpy(data, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    }

    void zeroGrad() {
        CUDA_CHECK(cudaMemset(grad, 0, size * sizeof(float)));
    }

    void stepAdamW(float lr, float wd, float bc1, float bc2) {
        int t = 128;
        adamWKernel<<<divUp(size, t), t>>>(
            data, grad, m, v, lr, 0.9f, 0.999f, 1e-8f, decay ? wd : 0.0f, bc1, bc2, size);
    }

    void freeAll() {
        if (data) cudaFree(data);
        if (grad) cudaFree(grad);
        if (m) cudaFree(m);
        if (v) cudaFree(v);
    }
};

float *allocBuf(int n) {
    float *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(float)));
    return p;
}

void launchLinearFwd(const float *X, const float *W, const float *b, float *Y,
                     int M, int K, int N) {
    dim3 threads(TILE, TILE);
    dim3 blocks(divUp(N, TILE), divUp(M, TILE));
    linearForwardKernel<<<blocks, threads>>>(X, W, b, Y, M, K, N);
}

void launchLinearBwd(const float *X, const float *W, const float *dY,
                     float *dX, float *dW, float *db,
                     int M, int K, int N) {
    dim3 threads(TILE, TILE);
    if (dW) {
        dim3 blocksW(divUp(N, TILE), divUp(K, TILE));
        linearBackwardWKernel<<<blocksW, threads>>>(X, dY, dW, M, K, N);
    }
    if (db) linearBackwardBKernel<<<divUp(N, 128), 128>>>(dY, db, M, N);
    if (dX) {
        dim3 blocksX(divUp(K, TILE), divUp(M, TILE));
        linearBackwardXKernel<<<blocksX, threads>>>(dY, W, dX, M, K, N);
    }
}

// ---------- Transformer Block Weights & Cached Activations ----------
struct Block {
    // Parameters
    Param g1, b1n;       // LayerNorm 1
    Param Wq, bq;        // Query projection
    Param Wk, bk;        // Key projection
    Param Wv, bv;        // Value projection
    Param Wo, bo;        // Output projection
    Param g2, b2n;       // LayerNorm 2
    Param W1, b1;        // FFN up
    Param W2, b2;        // FFN down

    // Cached forward activations (for backward pass)
    float *xIn = nullptr;
    float *ln1 = nullptr, *mean1 = nullptr, *rstd1 = nullptr;
    float *Q = nullptr, *K = nullptr, *V = nullptr;
    float *attProbs = nullptr, *attOut = nullptr;
    float *proj = nullptr, *r1 = nullptr;
    float *ln2 = nullptr, *mean2 = nullptr, *rstd2 = nullptr;
    float *f1 = nullptr, *f1g = nullptr, *f2 = nullptr;

    void initParams() {
        float sD = sqrtf(1.0f / D_MODEL);
        float sF = sqrtf(1.0f / FF_DIM);
        float resScale = 1.0f / sqrtf(2.0f * (float)N_LAYERS); // GPT-2 residual scaling
        g1.initConst(D_MODEL, 1.0f);  b1n.initConst(D_MODEL, 0.0f);
        Wq.init(D_MODEL * D_MODEL, sD); bq.initConst(D_MODEL, 0.0f);
        Wk.init(D_MODEL * D_MODEL, sD); bk.initConst(D_MODEL, 0.0f);
        Wv.init(D_MODEL * D_MODEL, sD); bv.initConst(D_MODEL, 0.0f);
        Wo.init(D_MODEL * D_MODEL, sD * resScale); bo.initConst(D_MODEL, 0.0f);
        g2.initConst(D_MODEL, 1.0f);  b2n.initConst(D_MODEL, 0.0f);
        W1.init(D_MODEL * FF_DIM, sD);  b1.initConst(FF_DIM, 0.0f);
        W2.init(FF_DIM * D_MODEL, sF * resScale); b2.initConst(D_MODEL, 0.0f);
    }

    void allocActs(int B) {
        int N = B * CTX_LEN;
        xIn = allocBuf(N * D_MODEL);
        ln1 = allocBuf(N * D_MODEL); mean1 = allocBuf(N); rstd1 = allocBuf(N);
        Q = allocBuf(N * D_MODEL); K = allocBuf(N * D_MODEL); V = allocBuf(N * D_MODEL);
        attProbs = allocBuf(B * N_HEADS * CTX_LEN * CTX_LEN);
        attOut = allocBuf(N * D_MODEL);
        proj = allocBuf(N * D_MODEL); r1 = allocBuf(N * D_MODEL);
        ln2 = allocBuf(N * D_MODEL); mean2 = allocBuf(N); rstd2 = allocBuf(N);
        f1 = allocBuf(N * FF_DIM); f1g = allocBuf(N * FF_DIM); f2 = allocBuf(N * D_MODEL);
    }

    void collectParams(std::vector<Param*> &list) {
        list.push_back(&g1); list.push_back(&b1n);
        list.push_back(&Wq); list.push_back(&bq);
        list.push_back(&Wk); list.push_back(&bk);
        list.push_back(&Wv); list.push_back(&bv);
        list.push_back(&Wo); list.push_back(&bo);
        list.push_back(&g2); list.push_back(&b2n);
        list.push_back(&W1); list.push_back(&b1);
        list.push_back(&W2); list.push_back(&b2);
    }

    void freeActs() {
        float *a[] = {xIn, ln1, mean1, rstd1, Q, K, V, attProbs, attOut,
                      proj, r1, ln2, mean2, rstd2, f1, f1g, f2};
        for (float *p : a) if (p) cudaFree(p);
    }

    void freeParams() {
        std::vector<Param*> list;
        collectParams(list);
        for (Param *p : list) p->freeAll();
    }
};

// ---------- MiniGPT Model ----------
struct MiniGPT {
    int V;
    Param tokEmb, posEmb;
    Block blocks[N_LAYERS];
    Param gF, bF;     // Final LayerNorm
    Param Wlm, blm;   // LM Head (D -> V)

    // Shared activations & scratch gradient buffers (allocated for batch B)
    float *xEnd = nullptr, *lnf = nullptr, *meanF = nullptr, *rstdF = nullptr;
    float *logits = nullptr, *dLogits = nullptr, *dLoss = nullptr;
    float *dX = nullptr, *dR1 = nullptr, *dTmp = nullptr;
    float *dQ = nullptr, *dK = nullptr, *dV = nullptr;
    float *dAttOut = nullptr, *dLn = nullptr;
    float *dF1 = nullptr, *dF1g = nullptr;
    int *dTok = nullptr, *dTgt = nullptr;

    std::vector<Param*> allParams;

    void init(int vocabSize) {
        V = vocabSize;
        float sD = sqrtf(1.0f / D_MODEL);
        tokEmb.init(V * D_MODEL, 0.05f, false);
        posEmb.init(CTX_LEN * D_MODEL, 0.05f, false);
        for (int l = 0; l < N_LAYERS; l++) blocks[l].initParams();
        gF.initConst(D_MODEL, 1.0f);
        bF.initConst(D_MODEL, 0.0f);
        Wlm.init(D_MODEL * V, sD);
        blm.initConst(V, 0.0f);

        allParams.push_back(&tokEmb);
        allParams.push_back(&posEmb);
        for (int l = 0; l < N_LAYERS; l++) blocks[l].collectParams(allParams);
        allParams.push_back(&gF);
        allParams.push_back(&bF);
        allParams.push_back(&Wlm);
        allParams.push_back(&blm);

        // Allocate activation & gradient buffers for training batch B = BATCH
        for (int l = 0; l < N_LAYERS; l++) blocks[l].allocActs(BATCH);
        int N = BATCH * CTX_LEN;
        xEnd = allocBuf(N * D_MODEL);
        lnf = allocBuf(N * D_MODEL); meanF = allocBuf(N); rstdF = allocBuf(N);
        logits = allocBuf(N * V); dLogits = allocBuf(N * V); dLoss = allocBuf(1);
        dX = allocBuf(N * D_MODEL); dR1 = allocBuf(N * D_MODEL); dTmp = allocBuf(N * D_MODEL);
        dQ = allocBuf(N * D_MODEL); dK = allocBuf(N * D_MODEL); dV = allocBuf(N * D_MODEL);
        dAttOut = allocBuf(N * D_MODEL); dLn = allocBuf(N * D_MODEL);
        dF1 = allocBuf(N * FF_DIM); dF1g = allocBuf(N * FF_DIM);
        CUDA_CHECK(cudaMalloc(&dTok, N * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dTgt, N * sizeof(int)));
    }

    int countParams() const {
        int total = 0;
        for (const Param *p : allParams) total += p->size;
        return total;
    }

    void forward(int B, int T) {
        int N = B * T;
        int thr = 128;

        // 1. Token + Positional embedding -> blocks[0].xIn
        embedForwardKernel<<<divUp(N * D_MODEL, thr), thr>>>(
            dTok, tokEmb.data, posEmb.data, blocks[0].xIn, B, T, D_MODEL);

        // 2. Transformer blocks
        for (int l = 0; l < N_LAYERS; l++) {
            Block &blk = blocks[l];
            float *xOut = (l + 1 < N_LAYERS) ? blocks[l + 1].xIn : xEnd;

            // Pre-LN 1
            layerNormForwardKernel<<<N, LN_THREADS>>>(blk.xIn, blk.g1.data, blk.b1n.data,
                                             blk.ln1, blk.mean1, blk.rstd1, N, D_MODEL);
            // Q, K, V
            launchLinearFwd(blk.ln1, blk.Wq.data, blk.bq.data, blk.Q, N, D_MODEL, D_MODEL);
            launchLinearFwd(blk.ln1, blk.Wk.data, blk.bk.data, blk.K, N, D_MODEL, D_MODEL);
            launchLinearFwd(blk.ln1, blk.Wv.data, blk.bv.data, blk.V, N, D_MODEL, D_MODEL);
            // Multi-Head Causal Self-Attention
            attentionForwardKernel<<<divUp(B * N_HEADS * T, thr), thr>>>(
                blk.Q, blk.K, blk.V, blk.attProbs, blk.attOut, B, T, N_HEADS, HEAD_DIM);
            // Output projection + Residual 1
            launchLinearFwd(blk.attOut, blk.Wo.data, blk.bo.data, blk.proj, N, D_MODEL, D_MODEL);
            addKernel<<<divUp(N * D_MODEL, thr), thr>>>(blk.xIn, blk.proj, blk.r1, N * D_MODEL);

            // Pre-LN 2
            layerNormForwardKernel<<<N, LN_THREADS>>>(blk.r1, blk.g2.data, blk.b2n.data,
                                             blk.ln2, blk.mean2, blk.rstd2, N, D_MODEL);
            // FFN (Linear -> GELU -> Linear) + Residual 2
            launchLinearFwd(blk.ln2, blk.W1.data, blk.b1.data, blk.f1, N, D_MODEL, FF_DIM);
            geluForwardKernel<<<divUp(N * FF_DIM, thr), thr>>>(blk.f1, blk.f1g, N * FF_DIM);
            launchLinearFwd(blk.f1g, blk.W2.data, blk.b2.data, blk.f2, N, FF_DIM, D_MODEL);
            addKernel<<<divUp(N * D_MODEL, thr), thr>>>(blk.r1, blk.f2, xOut, N * D_MODEL);
        }

        // 3. Final LayerNorm + LM Head
        layerNormForwardKernel<<<N, LN_THREADS>>>(xEnd, gF.data, bF.data, lnf, meanF, rstdF, N, D_MODEL);
        launchLinearFwd(lnf, Wlm.data, blm.data, logits, N, D_MODEL, V);
    }

    float backwardAndLoss(int B, int T) {
        int N = B * T;
        int thr = 128;

        for (Param *p : allParams) p->zeroGrad();
        CUDA_CHECK(cudaMemset(dLoss, 0, sizeof(float)));

        // Loss + Softmax-CE gradient
        crossEntropyKernel<<<divUp(N, thr), thr>>>(logits, dTgt, dLogits, dLoss, N, V);

        // LM Head backward
        launchLinearBwd(lnf, Wlm.data, dLogits, dLn, Wlm.grad, blm.grad, N, D_MODEL, V);

        // Final LayerNorm backward -> dX
        CUDA_CHECK(cudaMemset(dX, 0, N * D_MODEL * sizeof(float)));
        layerNormBackwardKernel<<<N, LN_THREADS>>>(dLn, xEnd, gF.data, meanF, rstdF,
                                          dX, gF.grad, bF.grad, N, D_MODEL);

        // Transformer blocks backward (reverse order!)
        for (int l = N_LAYERS - 1; l >= 0; l--) {
            Block &blk = blocks[l];

            // Residual 2 split: dR1 = dX, dF2 = dX
            CUDA_CHECK(cudaMemcpy(dR1, dX, N * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice));

            // FFN backward
            launchLinearBwd(blk.f1g, blk.W2.data, dX, dF1g, blk.W2.grad, blk.b2.grad,
                            N, FF_DIM, D_MODEL);
            geluBackwardKernel<<<divUp(N * FF_DIM, thr), thr>>>(dF1g, blk.f1, dF1, N * FF_DIM);
            launchLinearBwd(blk.ln2, blk.W1.data, dF1, dLn, blk.W1.grad, blk.b1.grad,
                            N, D_MODEL, FF_DIM);

            // Pre-LN 2 backward accumulates into dR1
            layerNormBackwardKernel<<<N, LN_THREADS>>>(dLn, blk.r1, blk.g2.data, blk.mean2, blk.rstd2,
                                              dR1, blk.g2.grad, blk.b2n.grad, N, D_MODEL);

            // Residual 1 split: dX (for input) = dR1, dProj = dR1
            CUDA_CHECK(cudaMemcpy(dX, dR1, N * D_MODEL * sizeof(float), cudaMemcpyDeviceToDevice));

            // Output projection backward
            launchLinearBwd(blk.attOut, blk.Wo.data, dR1, dAttOut, blk.Wo.grad, blk.bo.grad,
                            N, D_MODEL, D_MODEL);

            // Multi-Head Attention backward
            CUDA_CHECK(cudaMemset(dQ, 0, N * D_MODEL * sizeof(float)));
            CUDA_CHECK(cudaMemset(dK, 0, N * D_MODEL * sizeof(float)));
            CUDA_CHECK(cudaMemset(dV, 0, N * D_MODEL * sizeof(float)));
            attentionBackwardKernel<<<divUp(B * N_HEADS * T, thr), thr>>>(
                dAttOut, blk.Q, blk.K, blk.V, blk.attProbs,
                dQ, dK, dV, B, T, N_HEADS, HEAD_DIM);

            // Q, K, V projections backward -> accumulate into dLn
            launchLinearBwd(blk.ln1, blk.Wq.data, dQ, dLn,  blk.Wq.grad, blk.bq.grad,
                            N, D_MODEL, D_MODEL);
            launchLinearBwd(blk.ln1, blk.Wk.data, dK, dTmp, blk.Wk.grad, blk.bk.grad,
                            N, D_MODEL, D_MODEL);
            addInPlaceKernel<<<divUp(N * D_MODEL, thr), thr>>>(dLn, dTmp, N * D_MODEL);
            launchLinearBwd(blk.ln1, blk.Wv.data, dV, dTmp, blk.Wv.grad, blk.bv.grad,
                            N, D_MODEL, D_MODEL);
            addInPlaceKernel<<<divUp(N * D_MODEL, thr), thr>>>(dLn, dTmp, N * D_MODEL);

            // Pre-LN 1 backward accumulates into dX
            layerNormBackwardKernel<<<N, LN_THREADS>>>(dLn, blk.xIn, blk.g1.data, blk.mean1, blk.rstd1,
                                              dX, blk.g1.grad, blk.b1n.grad, N, D_MODEL);
        }

        // Embedding backward
        embedBackwardKernel<<<divUp(N * D_MODEL, thr), thr>>>(
            dTok, dX, tokEmb.grad, posEmb.grad, B, T, D_MODEL);

        float lossVal = 0.0f;
        CUDA_CHECK(cudaMemcpy(&lossVal, dLoss, sizeof(float), cudaMemcpyDeviceToHost));
        return lossVal;
    }

    void step(int stepIdx, float lr) {
        float bc1 = 1.0f - powf(0.9f, (float)stepIdx);
        float bc2 = 1.0f - powf(0.999f, (float)stepIdx);
        for (Param *p : allParams) p->stepAdamW(lr, WD, bc1, bc2);
    }

    std::string generate(const std::string &prompt, int maxNewTokens,
                         float temperature, int topK,
                         const std::vector<char> &idToChar,
                         const std::map<char, int> &charToId) {
        std::vector<int> ctx;
        for (char c : prompt) {
            auto it = charToId.find(c);
            if (it != charToId.end()) ctx.push_back(it->second);
        }
        if (ctx.empty()) ctx.push_back(0);

        std::string out = prompt;
        std::vector<float> hLogits(V);

        for (int g = 0; g < maxNewTokens; g++) {
            int T = (int)std::min((size_t)CTX_LEN, ctx.size());
            std::vector<int> window(ctx.end() - T, ctx.end());
            CUDA_CHECK(cudaMemcpy(dTok, window.data(), T * sizeof(int), cudaMemcpyHostToDevice));

            forward(1, T);

            // Last token logits copy
            CUDA_CHECK(cudaMemcpy(hLogits.data(), logits + (T - 1) * V,
                                  V * sizeof(float), cudaMemcpyDeviceToHost));

            // Top-K + Temperature softmax sampling (garbage tokens avoid pannum!)
            std::vector<std::pair<float, int>> scored(V);
            for (int v = 0; v < V; v++) scored[v] = {hLogits[v] / temperature, v};
            int k = std::min(topK, V);
            std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                              [](const auto &a, const auto &b) { return a.first > b.first; });

            float mx = scored[0].first;
            float sum = 0.0f;
            std::vector<float> probs(k);
            for (int i = 0; i < k; i++) {
                probs[i] = expf(scored[i].first - mx);
                sum += probs[i];
            }
            float r = ((float)rand() / (float)RAND_MAX) * sum;
            float cdf = 0.0f;
            int nextId = scored[0].second;
            for (int i = 0; i < k; i++) {
                cdf += probs[i];
                if (r <= cdf) { nextId = scored[i].second; break; }
            }

            ctx.push_back(nextId);
            out.push_back(idToChar[nextId]);
        }
        return out;
    }

    float evalLossOnly(int B, int T) {
        int N = B * T;
        CUDA_CHECK(cudaMemset(dLoss, 0, sizeof(float)));
        forward(B, T);
        crossEntropyKernel<<<divUp(N, 128), 128>>>(logits, dTgt, dLogits, dLoss, N, V);
        float lossVal = 0.0f;
        CUDA_CHECK(cudaMemcpy(&lossVal, dLoss, sizeof(float), cudaMemcpyDeviceToHost));
        return lossVal;
    }

    void saveCheckpoint(const char *path, const std::vector<char> &idToChar) {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs.is_open()) return;
        int vSize = (int)idToChar.size();
        ofs.write((const char*)&vSize, sizeof(int));
        ofs.write(idToChar.data(), vSize);
        for (Param *p : allParams) {
            std::vector<float> h(p->size);
            CUDA_CHECK(cudaMemcpy(h.data(), p->data, p->size * sizeof(float), cudaMemcpyDeviceToHost));
            ofs.write((const char*)h.data(), p->size * sizeof(float));
        }
    }

    void freeAll() {
        for (Param *p : allParams) p->freeAll();
        for (int l = 0; l < N_LAYERS; l++) blocks[l].freeActs();
        float *a[] = {xEnd, lnf, meanF, rstdF, logits, dLogits, dLoss,
                      dX, dR1, dTmp, dQ, dK, dV, dAttOut, dLn, dF1, dF1g};
        for (float *p : a) if (p) cudaFree(p);
        if (dTok) cudaFree(dTok);
        if (dTgt) cudaFree(dTgt);
    }
};

int main() {
    srand(42);

    // GPU info banner
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== MiniGPT-CUDA (100%% Pure CUDA Transformer LLM) ===\n");
    printf("GPU: %s (sm_%d%d, %.1f GB VRAM)\n",
           prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1e9);

    // 1. Load dataset
    std::ifstream ifs("minigpt/data.txt");
    if (!ifs.is_open()) ifs.open("data.txt");
    if (!ifs.is_open()) {
        fprintf(stderr, "Could not open minigpt/data.txt\n");
        return 1;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();

    // 2. Build character-level vocabulary
    std::vector<char> idToChar;
    std::map<char, int> charToId;
    for (char c : text) {
        if (charToId.find(c) == charToId.end()) {
            charToId[c] = (int)idToChar.size();
            idToChar.push_back(c);
        }
    }
    int V = (int)idToChar.size();
    std::vector<int> data(text.size());
    for (size_t i = 0; i < text.size(); i++) data[i] = charToId[text[i]];

    // 90% train / 10% validation split (real generalization check!)
    size_t splitIdx = (data.size() * 9) / 10;
    int maxTrainStart = (int)splitIdx - CTX_LEN - 1;
    int maxValStart   = (int)(data.size() - splitIdx) - CTX_LEN - 1;

    printf("Dataset: %zu chars (train=%zu, val=%zu) | Vocab: %d unique chars\n",
           text.size(), splitIdx, data.size() - splitIdx, V);
    printf("Config:  layers=%d heads=%d d_model=%d ff=%d ctx=%d batch=%d\n",
           N_LAYERS, N_HEADS, D_MODEL, FF_DIM, CTX_LEN, BATCH);

    // 3. Init model
    MiniGPT model;
    model.init(V);
    printf("Params:  %d trainable parameters\n\n", model.countParams());

    // 4. Training loop (std::mt19937 so we sample ALL 1M+ chars, not MSVC's 32767 RAND_MAX!)
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> trainDist(0, maxTrainStart - 1);
    std::uniform_int_distribution<int> valDist(0, maxValStart - 1);
    std::vector<int> hTok(BATCH * CTX_LEN), hTgt(BATCH * CTX_LEN);
    float bestValLoss = 1e30f;

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));
    CUDA_CHECK(cudaEventRecord(evStart));

    for (int step = 1; step <= STEPS; step++) {
        for (int b = 0; b < BATCH; b++) {
            int s = trainDist(rng);
            for (int t = 0; t < CTX_LEN; t++) {
                hTok[b * CTX_LEN + t] = data[s + t];
                hTgt[b * CTX_LEN + t] = data[s + t + 1];
            }
        }
        CUDA_CHECK(cudaMemcpy(model.dTok, hTok.data(),
                              hTok.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.dTgt, hTgt.data(),
                              hTgt.size() * sizeof(int), cudaMemcpyHostToDevice));

        float curLR = getLR(step);
        model.forward(BATCH, CTX_LEN);
        float loss = model.backwardAndLoss(BATCH, CTX_LEN);
        model.step(step, curLR);

        if (step == 1 || step % EVAL_EVERY == 0) {
            float valSum = 0.0f;
            for (int eb = 0; eb < EVAL_BATCHES; eb++) {
                for (int b = 0; b < BATCH; b++) {
                    int s = (int)splitIdx + valDist(rng);
                    for (int t = 0; t < CTX_LEN; t++) {
                        hTok[b * CTX_LEN + t] = data[s + t];
                        hTgt[b * CTX_LEN + t] = data[s + t + 1];
                    }
                }
                CUDA_CHECK(cudaMemcpy(model.dTok, hTok.data(),
                                      hTok.size() * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(model.dTgt, hTgt.data(),
                                      hTgt.size() * sizeof(int), cudaMemcpyHostToDevice));
                valSum += model.evalLossOnly(BATCH, CTX_LEN);
            }
            float valLoss = valSum / EVAL_BATCHES;
            const char *tag = "";
            if (valLoss < bestValLoss) {
                bestValLoss = valLoss;
                model.saveCheckpoint("minigpt/model.bin", idToChar);
                tag = "  [saved best]";
            }
            printf("step %4d/%d  lr %.5f  train %.4f  val %.4f%s\n",
                   step, STEPS, curLR, loss, valLoss, tag);
            fflush(stdout);
        }
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
    double totalTokens = (double)STEPS * BATCH * CTX_LEN;
    printf("\nTraining complete in %.2f s (%.2f ms/step | %.0f tok/s | best val %.4f)\n\n",
           ms / 1000.0f, ms / STEPS, totalTokens / (ms / 1000.0), bestValLoss);

    // 5. Generate real Shakespeare passages!
    const char *prompts[] = {
        "ROMEO:\n",
        "First Citizen:\n",
        "To be, or not "
    };
    printf("=== Generated Text (temperature=0.70, top_k=10) ===\n");
    for (const char *p : prompts) {
        std::string gen = model.generate(p, 220, 0.70f, 10, idToChar, charToId);
        for (char &c : gen) if (c == '\r') c = ' ';
        printf("----------------------------------------\n%s\n\n", gen.c_str());
    }

    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    model.freeAll();
    return 0;
}
