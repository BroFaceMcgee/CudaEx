#include <stdio.h>
#include <stdlib.h>

/*
 * Example xor_backprop.cu
 */
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// Device activation helpers
__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ float sigmoid_derivative(float activated_x) {
    return activated_x * (1.0f - activated_x);
}

// ---------------------------------------------------------------------------
// 1. FORWARD PASS: Z = X * W + b, A = sigmoid(Z)
//    X: [B, In], W: [In, Out], b: [Out], A: [B, Out]
// ---------------------------------------------------------------------------
__global__ void forward_linear_sigmoid(const float* __restrict__ X,
                                       const float* __restrict__ W,
                                       const float* __restrict__ b,
                                       float* __restrict__ A,
                                       int B, int In, int Out) {
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Neuron index (Out)
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Sample index (B)

    if (row < B && col < Out) {
        float sum = b[col];
        for (int k = 0; k < In; ++k) {
            sum += X[row * In + k] * W[k * Out + col];
        }
        A[row * Out + col] = sigmoid(sum);
    }
}

// ---------------------------------------------------------------------------
// 2. OUTPUT LAYER DELTA (MSE Loss + Sigmoid)
//    dZ = (A - Y) * sigmoid'(A)
//    A, Y, dZ: [B, Out]
// ---------------------------------------------------------------------------
__global__ void compute_output_delta(const float* __restrict__ A,
                                     const float* __restrict__ Y,
                                     float* __restrict__ dZ,
                                     int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float err = A[idx] - Y[idx];
        dZ[idx] = err * sigmoid_derivative(A[idx]);
    }
}

// ---------------------------------------------------------------------------
// 3. HIDDEN LAYER DELTA: dZ1 = (dZ2 * W2^T) * sigmoid'(A1)
//    dZ2: [B, Out], W2: [Hid, Out], A1: [B, Hid], dZ1: [B, Hid]
// ---------------------------------------------------------------------------
__global__ void compute_hidden_delta(const float* __restrict__ dZ2,
                                     const float* __restrict__ W2,
                                     const float* __restrict__ A1,
                                     float* __restrict__ dZ1,
                                     int B, int Hid, int Out) {
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Hidden neuron (Hid)
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Sample index (B)

    if (row < B && col < Hid) {
        float sum = 0.0f;
        for (int k = 0; k < Out; ++k) {
            // W2 is [Hid, Out], so W2^T[k, col] == W2[col * Out + k]
            sum += dZ2[row * Out + k] * W2[col * Out + k];
        }
        dZ1[row * Hid + col] = sum * sigmoid_derivative(A1[row * Hid + col]);
    }
}

// ---------------------------------------------------------------------------
// 4. WEIGHT UPDATE (SGD): W -= lr * (1/B) * (X^T * dZ)
//    X: [B, In], dZ: [B, Out], W: [In, Out]
// ---------------------------------------------------------------------------
__global__ void update_weights(const float* __restrict__ X,
                               const float* __restrict__ dZ,
                               float* __restrict__ W,
                               int B, int In, int Out, float lr) {
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Out
    int row = blockIdx.y * blockDim.y + threadIdx.y; // In

    if (row < In && col < Out) {
        float grad = 0.0f;
        for (int b = 0; b < B; ++b) {
            // X^T[row, b] == X[b * In + row]
            grad += X[b * In + row] * dZ[b * Out + col];
        }
        W[row * Out + col] -= lr * (grad / static_cast<float>(B));
    }
}

// ---------------------------------------------------------------------------
// 5. BIAS UPDATE (SGD): b -= lr * (1/B) * sum_rows(dZ)
//    dZ: [B, Out], b: [Out]
// ---------------------------------------------------------------------------
__global__ void update_biases(const float* __restrict__ dZ,
                              float* __restrict__ b,
                              int B, int Out, float lr) {
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Out
    if (col < Out) {
        float grad = 0.0f;
        for (int i = 0; i < B; ++i) {
            grad += dZ[i * Out + col];
        }
        b[col] -= lr * (grad / static_cast<float>(B));
    }
}

int main (int argc, char *argv[])
{
    // Network dimensions: 2 -> 4 -> 1 (Batch size = 4)
    const int B = 4;
    const int IN = 2;
    const int HID = 4;
    const int OUT = 1;
    const float lr = 1.0f;
    const int epochs = 5000;

    // Host XOR dataset
    float h_X[B * IN] = {
        0.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        1.0f, 1.0f
    };
    float h_Y[B * OUT] = {0.0f, 1.0f, 1.0f, 0.0f};

    // Host weights & biases (initialized deterministically for reproducibility)
    float h_W1[IN * HID]  = { 0.5f, -0.4f,  0.3f, -0.2f,
                            -0.3f,  0.6f, -0.5f,  0.4f};
    float h_b1[HID]       = { 0.0f,  0.0f,  0.0f,  0.0f};
    float h_W2[HID * OUT] = { 0.4f, -0.5f,  0.6f, -0.3f};
    float h_b2[OUT]       = { 0.0f};

    // Device allocations
    float *d_X, *d_Y, *d_W1, *d_b1, *d_A1, *d_W2, *d_b2, *d_A2, *d_dZ1, *d_dZ2;
    CUDA_CHECK(cudaMalloc(&d_X,   B * IN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y,   B * OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W1,  IN * HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b1,  HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_A1,  B * HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W2,  HID * OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b2,  OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_A2,  B * OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dZ1, B * HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dZ2, B * OUT * sizeof(float)));

    // Copy inputs and initial parameters to GPU
    CUDA_CHECK(cudaMemcpy(d_X,  h_X,  B * IN * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Y,  h_Y,  B * OUT * sizeof(float),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W1, h_W1, IN * HID * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b1, h_b1, HID * sizeof(float),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W2, h_W2, HID * OUT * sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b2, h_b2, OUT * sizeof(float),      cudaMemcpyHostToDevice));

    // 2D thread block configuration
    dim3 block2D(16, 16);
    dim3 grid_fwd1((HID + 15) / 16, (B + 15) / 16);
    dim3 grid_fwd2((OUT + 15) / 16, (B + 15) / 16);
    dim3 grid_hid_delta((HID + 15) / 16, (B + 15) / 16);
    dim3 grid_upd_W2((OUT + 15) / 16, (HID + 15) / 16);
    dim3 grid_upd_W1((HID + 15) / 16, (IN + 15) / 16);

    // Training loop
    for (int epoch = 0; epoch < epochs; ++epoch) {
        // 1. Forward pass
        forward_linear_sigmoid<<<grid_fwd1, block2D>>>(d_X, d_W1, d_b1, d_A1, B, IN, HID);
        forward_linear_sigmoid<<<grid_fwd2, block2D>>>(d_A1, d_W2, d_b2, d_A2, B, HID, OUT);

        // 2. Backward pass (compute layer deltas)
        compute_output_delta<<<1, B * OUT>>>(d_A2, d_Y, d_dZ2, B * OUT);
        compute_hidden_delta<<<grid_hid_delta, block2D>>>(d_dZ2, d_W2, d_A1, d_dZ1, B, HID, OUT);

        // 3. Parameter updates (gradient descent)
        update_weights<<<grid_upd_W2, block2D>>>(d_A1, d_dZ2, d_W2, B, HID, OUT, lr);
        update_biases<<<1, OUT>>>(d_dZ2, d_b2, B, OUT, lr);

        update_weights<<<grid_upd_W1, block2D>>>(d_X, d_dZ1, d_W1, B, IN, HID, lr);
        update_biases<<<1, HID>>>(d_dZ1, d_b1, B, HID, lr);
    }

    // Retrieve and print final predictions
    float h_out[B * OUT];
    CUDA_CHECK(cudaMemcpy(h_out, d_A2, B * OUT * sizeof(float), cudaMemcpyDeviceToHost));

    printf("XOR Predictions after %d epochs:\n", epochs);
    for (int i = 0; i < B; ++i) {
        printf("Input: [%.0f, %.0f] -> Target: %.0f | Predicted: %.4f\n",
               h_X[i * 2], h_X[i * 2 + 1], h_Y[i], h_out[i]);
    }

    // Cleanup
    cudaFree(d_X);  cudaFree(d_Y);
    cudaFree(d_W1); cudaFree(d_b1); cudaFree(d_A1);
    cudaFree(d_W2); cudaFree(d_b2); cudaFree(d_A2);
    cudaFree(d_dZ1); cudaFree(d_dZ2);

    return 0;
}

