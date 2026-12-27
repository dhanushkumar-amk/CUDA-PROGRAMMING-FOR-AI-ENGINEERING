#include <cstdio>

__global__ void conv2d(const float *img, const float *filt, float *out,
                       int H, int W, int F) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int outH = H - F + 1, outW = W - F + 1;

    if (row < outH && col < outW) {
        float sum = 0.0f;
        for (int i = 0; i < F; i++)
            for (int j = 0; j < F; j++)
                sum += img[(row + i) * W + (col + j)] * filt[i * F + j];
        out[row * outW + col] = sum;
    }
}

int main() {
    const int H = 4, W = 4, F = 3;
    const int outH = H - F + 1, outW = W - F + 1;

    float h_img[H * W] = {1, 2, 3, 4,  5, 6, 7, 8,
                          9, 10, 11, 12,  13, 14, 15, 16};
    float h_filt[F * F] = {-1, 0, 1,  -1, 0, 1,  -1, 0, 1};
    float h_out[outH * outW];

    float *d_img, *d_filt, *d_out;
    cudaMalloc(&d_img, sizeof(h_img));
    cudaMalloc(&d_filt, sizeof(h_filt));
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemcpy(d_img, h_img, sizeof(h_img), cudaMemcpyHostToDevice);
    cudaMemcpy(d_filt, h_filt, sizeof(h_filt), cudaMemcpyHostToDevice);

    dim3 threads(16, 16);
    dim3 blocks((outW + 15) / 16, (outH + 15) / 16);
    conv2d<<<blocks, threads>>>(d_img, d_filt, d_out, H, W, F);

    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    for (int i = 0; i < outH; i++) {
        for (int j = 0; j < outW; j++) printf("%.0f ", h_out[i * outW + j]);
        printf("\n");
    }

    cudaFree(d_img);
    cudaFree(d_filt);
    cudaFree(d_out);
    return 0;
}