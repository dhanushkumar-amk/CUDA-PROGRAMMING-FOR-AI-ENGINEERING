# MiniGPT-CUDA

A character-level decoder-only **Transformer LLM built from scratch in 100% pure CUDA** — zero ML libraries (no PyTorch, no cuBLAS, no cuDNN).

## Architecture (Pre-LN GPT-2 Style)
- **Tokenizer:** Character-level (built from `minigpt/data.txt`)
- **Embeddings:** Learned token + positional embeddings
- **Transformer Blocks (`L = 2`):**
  - Pre-LayerNorm (with exact analytical backward)
  - Multi-Head Causal Self-Attention (`H = 4`, `D = 32`, `HD = 8`)
  - Output Projection + Residual Connection
  - Pre-LayerNorm + FFN (`32 -> 128 -> 32`, GELU activation) + Residual Connection
- **Final LayerNorm + LM Head** (`D -> V`)
- **Loss:** Numerically stable Cross-Entropy with combined Softmax-CE gradient
- **Optimizer:** Pure CUDA **AdamW** with decoupled weight decay & bias correction
- **Linear Layers:** Tiled shared-memory MatMul (`16x16` tiles)

## Files
- `minigpt/kernels.cuh` — all pure CUDA forward/backward kernels & AdamW
- `minigpt/main.cu` — tokenizer, model, training loop, timing & text generation
- `minigpt/data.txt` — training corpus

## Compile & Run (direct `nvcc`)

From the project root (`C:\Users\dhanu\Documents\PROJECTS\CUDA`):

```powershell
nvcc -arch=sm_86 -O2 minigpt\main.cu -o build\minigpt.exe
.\build\minigpt.exe
```

## Notes
- To train on your own text, replace the contents of `minigpt/data.txt` and re-run.
- Increase `D_MODEL`, `N_LAYERS`, `CTX_LEN`, or `STEPS` in `minigpt/main.cu` to scale up the model.
