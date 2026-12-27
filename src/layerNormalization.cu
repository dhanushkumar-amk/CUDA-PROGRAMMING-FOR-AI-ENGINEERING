#include <cstdio>
#include <cmath>

// __device__ function: GPU kernel-kulla irundhu mattum call panna mudiyum
// Block-la irukkura 256 threads-oda values (v) ellaam tree reduction panni total kudukum
__device__ float blockSum(float *temp, float v) {
    int t = threadIdx.x;
    // Ovvoru thread-um thanoda value-ah shared memory-la podudhu
    temp[t] = v;
    __syncthreads();
    // Half-half-aa serthu add pannudhu (128 -> 64 -> ... -> 1)
    for (int s = 128; s > 0; s /= 2) {
        if (t < s) temp[t] += temp[t + s];
        __syncthreads();
    }
    float total = temp[0]; // Final total ella threads-um save pannikkum
    // Next time temp[] reuse pannuradhukku munnadi ella threads-um total padikkattum
    __syncthreads();
    return total;
}

// Layer Normalization kernel: ovvoru row-ayum mean = 0, std = 1 aagura maari normalize pannum
// Formula: y = (x - mean) / sqrt(variance + eps)
// Oru block = oru row (cols <= 256)
__global__ void layerNorm(const float *x, float *y, int cols) {
    __shared__ float temp[256];
    int t = threadIdx.x;           // Row kulla element index
    int start = blockIdx.x * cols; // Indha row start aagura global index
    // Extra threads (t >= cols) sum-ah affect pannama irukka 0.0f podudhu
    float v = (t < cols) ? x[start + t] : 0.0f;

    // Step 1: Row-oda mean (average) kandupidikkudhu
    float mean = blockSum(temp, v) / cols;
    // Step 2: Ovvoru value-la irundhum mean minus panni variance kandupidikkudhu
    float d = (t < cols) ? v - mean : 0.0f;
    float var = blockSum(temp, d * d) / cols;

    // Step 3: Normalize panni output y-la store pannudhu (1e-5f = divide-by-zero avoid panna epsilon)
    if (t < cols) y[start + t] = d / sqrtf(var + 1e-5f);
}

int main() {
    // 2 rows, 4 cols -> Row 2 is just 10x of Row 1, so normalized output rendu row-kum same-aa varum!
    const int ROWS = 2, COLS = 4;
    float h_x[ROWS * COLS] = {1, 2, 3, 4, 10, 20, 30, 40};
    float h_y[ROWS * COLS];

    // GPU-la input & output memory allocate pannudhu
    float *d_x, *d_y;
    cudaMalloc(&d_x, sizeof(h_x));
    cudaMalloc(&d_y, sizeof(h_y));

    // Input data-va CPU-la irundhu GPU-ku copy pannudhu
    cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice);

    // Oru row-ku oru block (2 blocks x 256 threads) launch pannudhu
    layerNorm<<<ROWS, 256>>>(d_x, d_y, COLS);

    // Normalized output-ah GPU-la irundhu CPU-ku copy panni row by row print pannudhu
    cudaMemcpy(h_y, d_y, sizeof(h_y), cudaMemcpyDeviceToHost);
    for (int i = 0; i < ROWS; i++) {
        for (int j = 0; j < COLS; j++) printf("%.4f ", h_y[i * COLS + j]);
        printf("\n");
    }

    // GPU memory free pannudhu
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}