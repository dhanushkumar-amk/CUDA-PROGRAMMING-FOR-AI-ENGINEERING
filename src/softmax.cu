#include <cstdio>
#include <cmath>

// Numerically stable Softmax kernel: ovvoru row-ayum probabilities-aa (sum = 1) maatthum
// Oru block = oru row (cols <= 256)
__global__ void softmaxKernel(const float *x, float *y, int cols) {
    // Oru block-la irukkura 256 threads-um share panna fast shared memory
    __shared__ float temp[256];
    int t = threadIdx.x;           // Row kulla element index (thread index)
    int start = blockIdx.x * cols; // Indha row start aagura global index

    // Step 1: Row-oda maximum value (mx) kandupidi
    // Extra threads (t >= cols) max-ah affect pannama irukka -INFINITY podrom
    temp[t] = (t < cols) ? x[start + t] : -INFINITY;
    __syncthreads();
    // Tree reduction: half-half-aa compare panni max-ah temp[0]-ku kondu varudhu
    for (int s = 128; s > 0; s /= 2) {
        if (t < s) temp[t] = fmaxf(temp[t], temp[t + s]);
        __syncthreads();
    }
    float mx = temp[0]; // Row-oda max value ella threads-um save pannikkum
    // Step 2-la temp[] overwrite pannuradhukku munnadi ella threads-um mx padikkattum
    __syncthreads();

    // Step 2: exp(x - max) calculate panni, adhaella total (sum) pannudhu
    // max minus pannuradhunaala expf(1000) overflow (inf/NaN) aagadhhu!
    float e = (t < cols) ? expf(x[start + t] - mx) : 0.0f;
    temp[t] = e;
    __syncthreads();
    // Tree reduction: ella exp values-oda sum temp[0]-la varum
    for (int s = 128; s > 0; s /= 2) {
        if (t < s) temp[t] += temp[t + s];
        __syncthreads();
    }

    // Step 3: Ovvoru exp value-ayum total sum-aala divide panni output y-la store pannudhu
    if (t < cols) y[start + t] = e / temp[0];
}

int main() {
    // 2 rows, 3 cols -> Row 2 values (1000, 1001, 1002) overflow test-ku
    // max subtraction irukkura naala Row 1 and Row 2 output same-aa varum!
    const int ROWS = 2, COLS = 3;
    float h_x[ROWS * COLS] = {1, 2, 3, 1000, 1001, 1002};
    float h_y[ROWS * COLS];

    // GPU-la input (d_x) and output (d_y) memory allocate pannudhu
    float *d_x, *d_y;
    cudaMalloc(&d_x, sizeof(h_x));
    cudaMalloc(&d_y, sizeof(h_y));

    // Input data-va CPU-la irundhu GPU-ku copy pannudhu
    cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice);

    // Oru row-ku oru block (2 blocks x 256 threads) launch pannudhu
    softmaxKernel<<<ROWS, 256>>>(d_x, d_y, COLS);

    // Result-ah GPU-la irundhu CPU-ku copy panni row by row print pannudhu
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