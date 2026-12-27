#include <cstdio>

// 2D Convolution kernel (valid convolution - padding illa)
// img size = H x W, filter size = F x F, output size = (H-F+1) x (W-F+1)
// Ovvoru thread-um output matrix-la oru pixel (row, col) calculate pannum
__global__ void conv2d(const float *img, const float *filt, float *out,
                       int H, int W, int F) {
    // 2D grid-la indha thread-oda column and row index
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    // Output matrix dimensions (padding illa)
    int outH = H - F + 1, outW = W - F + 1;

    // Output boundary kulla irukka nu check pannudhu
    if (row < outH && col < outW) {
        float sum = 0.0f;
        // F x F filter-ah (row, col) patch mela vachu element-by-element multiply + add
        for (int i = 0; i < F; i++)
            for (int j = 0; j < F; j++)
                sum += img[(row + i) * W + (col + j)] * filt[i * F + j];
        // Final convolution result-ah out[row, col]-la store pannudhu
        out[row * outW + col] = sum;
    }
}

int main() {
    // 4x4 input image, 3x3 filter -> 2x2 output
    const int H = 4, W = 4, F = 3;
    const int outH = H - F + 1, outW = W - F + 1;

    // Input 4x4 image (1D row-major array)
    float h_img[H * W] = {1, 2, 3, 4,  5, 6, 7, 8,
                          9, 10, 11, 12,  13, 14, 15, 16};
    // 3x3 vertical edge detection filter (Prewitt style): right col - left col
    float h_filt[F * F] = {-1, 0, 1,  -1, 0, 1,  -1, 0, 1};
    float h_out[outH * outW];

    // GPU-la memory allocate pannudhu
    float *d_img, *d_filt, *d_out;
    cudaMalloc(&d_img, sizeof(h_img));
    cudaMalloc(&d_filt, sizeof(h_filt));
    cudaMalloc(&d_out, sizeof(h_out));

    // Image & filter-ah CPU-la irundhu GPU-ku copy pannudhu
    cudaMemcpy(d_img, h_img, sizeof(h_img), cudaMemcpyHostToDevice);
    cudaMemcpy(d_filt, h_filt, sizeof(h_filt), cudaMemcpyHostToDevice);

    // 2D thread block (16x16) and grid size calculate pannudhu (round up)
    dim3 threads(16, 16);
    dim3 blocks((outW + 15) / 16, (outH + 15) / 16);
    conv2d<<<blocks, threads>>>(d_img, d_filt, d_out, H, W, F);

    // Output-ah GPU-la irundhu CPU-ku copy panni row by row print pannudhu
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    for (int i = 0; i < outH; i++) {
        for (int j = 0; j < outW; j++) printf("%.0f ", h_out[i * outW + j]);
        printf("\n");
    }

    // GPU memory free pannudhu
    cudaFree(d_img);
    cudaFree(d_filt);
    cudaFree(d_out);
    return 0;
}