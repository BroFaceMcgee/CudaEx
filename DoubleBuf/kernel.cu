#include "color_converter.cuh"
#include "icc_parser.hpp"
#include "support.h"
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <string.h>

__constant__ float d_XYZ_matrix[9];
__constant__ float d_inverse_XYZ_matrix[9];

__device__ uint8_t inverseTRC(float linear, const float *inverse_lut)
{
    // Clamp linear RGB to [0, 1]
    linear = fminf(fmaxf(linear, 0.0f), 1.0f);

    float index = linear * (INVERSE_TRC_SIZE - 1);
    int low = (int)index;
    int high = (low < INVERSE_TRC_SIZE - 1) ? low + 1 : low;
    float fraction = index - low;

    // Interpolate and convert normalized RGB to 8-bit RGB
    float value = inverse_lut[low]
                + fraction * (inverse_lut[high] - inverse_lut[low]);

    return (uint8_t)__float2int_rn(value * 255.0f);
}

__global__ void convertRGBToRGBKernel(
    const uint8_t *input_image,
    uint8_t *output_image,
    uint32_t image_width,
    uint32_t image_height,
    uint32_t row_size,
    const float *red_TRC_lut,
    const float *green_TRC_lut,
    const float *blue_TRC_lut,
    const float *red_inverse_TRC_lut,
    const float *green_inverse_TRC_lut,
    const float *blue_inverse_TRC_lut
)
{
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    uint32_t idy = threadIdx.y + blockIdx.y * blockDim.y;

    // Check bounds
    if (idx >= image_width || idy >= image_height)
        return;

    // Locate input pixel (BGR format)
    size_t pixel_idx = (size_t)idy * row_size + idx * 3;

    uint8_t b = input_image[pixel_idx];
    uint8_t g = input_image[pixel_idx + 1];
    uint8_t r = input_image[pixel_idx + 2];

    // Apply source tone response curves
    float linear_r = red_TRC_lut[r];
    float linear_g = green_TRC_lut[g];
    float linear_b = blue_TRC_lut[b];

    // RGB to XYZ matrix multiplication
    float X = d_XYZ_matrix[0] * linear_r
            + d_XYZ_matrix[1] * linear_g
            + d_XYZ_matrix[2] * linear_b;

    float Y = d_XYZ_matrix[3] * linear_r
            + d_XYZ_matrix[4] * linear_g
            + d_XYZ_matrix[5] * linear_b;

    float Z = d_XYZ_matrix[6] * linear_r
            + d_XYZ_matrix[7] * linear_g
            + d_XYZ_matrix[8] * linear_b;

    // XYZ to destination linear RGB
    linear_r = d_inverse_XYZ_matrix[0] * X
             + d_inverse_XYZ_matrix[1] * Y
             + d_inverse_XYZ_matrix[2] * Z;

    linear_g = d_inverse_XYZ_matrix[3] * X
             + d_inverse_XYZ_matrix[4] * Y
             + d_inverse_XYZ_matrix[5] * Z;

    linear_b = d_inverse_XYZ_matrix[6] * X
             + d_inverse_XYZ_matrix[7] * Y
             + d_inverse_XYZ_matrix[8] * Z;

    // Apply destination inverse tone response curves
    r = inverseTRC(linear_r, red_inverse_TRC_lut);
    g = inverseTRC(linear_g, green_inverse_TRC_lut);
    b = inverseTRC(linear_b, blue_inverse_TRC_lut);

    // Store output (BGR format with BMP row padding)
    output_image[pixel_idx]     = b;
    output_image[pixel_idx + 1] = g;
    output_image[pixel_idx + 2] = r;
}


/*
 * https://www.coddykit.com/courses/learn_cuda/the-double-buffering-pipeline-12275510
 */
#define CHUNK_BYTES (4 * 1024 * 1024) // Target 4 MiB per chunk

void convertRGBToRGBDoubleBuffered(
    char *input_file,
    char *output_file,
    int data_offset,
    uint32_t image_width,
    int32_t image_height,
    uint32_t row_size,
    float *h_XYZ_matrix,
    float *h_inverse_XYZ_matrix,
    float *h_red_TRC_lut,
    float *h_green_TRC_lut,
    float *h_blue_TRC_lut,
    float *h_red_inverse_TRC_lut,
    float *h_green_inverse_TRC_lut,
    float *h_blue_inverse_TRC_lut
)
{
    cudaError_t cuda_ret;

    uint32_t actual_height = abs(image_height);

    // Each chunk must contain complete BMP rows, including row padding.
    uint32_t rows_per_chunk = CHUNK_BYTES / row_size;
    if(rows_per_chunk == 0)
        rows_per_chunk = 1;
    // Keep gridDim.y within the supported CUDA grid limit.
    if(rows_per_chunk > 65535u * BLOCK_SIZE)
        rows_per_chunk = 65535u * BLOCK_SIZE;
    if(rows_per_chunk > actual_height)
        rows_per_chunk = actual_height;

    size_t chunk_size = (size_t)rows_per_chunk * row_size;

    // Copy matrices to constant memory once, before launching either stream.
    cuda_ret = cudaMemcpyToSymbol(
        d_XYZ_matrix,
        h_XYZ_matrix,
        9 * sizeof(float)
    );
    if(cuda_ret != cudaSuccess)
        FATAL("Unable to copy XYZ matrix");

    cuda_ret = cudaMemcpyToSymbol(
        d_inverse_XYZ_matrix,
        h_inverse_XYZ_matrix,
        9 * sizeof(float)
    );
    if(cuda_ret != cudaSuccess)
        FATAL("Unable to copy inverse XYZ matrix");

    // Both streams share the same read-only TRC LUTs.
    float *d_TRC_luts[6];
    float *h_TRC_luts[6] = {
        h_red_TRC_lut,
        h_green_TRC_lut,
        h_blue_TRC_lut,
        h_red_inverse_TRC_lut,
        h_green_inverse_TRC_lut,
        h_blue_inverse_TRC_lut
    };

    for(int i = 0; i < 6; i++)
    {
        size_t trc_size = (i < 3)
            ? 256 * sizeof(float)
            : INVERSE_TRC_SIZE * sizeof(float);

        cuda_ret = cudaMalloc((void**)&d_TRC_luts[i], trc_size);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to allocate TRC LUT");

        cuda_ret = cudaMemcpy(
            d_TRC_luts[i], h_TRC_luts[i], trc_size,
            cudaMemcpyHostToDevice
        );
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to copy TRC LUT");
    }

    // Ensure all shared conversion data is ready before either stream uses it.
    cuda_ret = cudaDeviceSynchronize();
    if(cuda_ret != cudaSuccess)
        FATAL("Unable to initialize conversion data");

    // Allocate two sets of host and device buffers.
    // Host memory is pageable: no cudaMallocHost or cudaHostRegister.
    unsigned char *h_in[2], *h_out[2];
    unsigned char *d_in[2], *d_out[2];
    cudaStream_t streams[2];
    cudaEvent_t kernel_start[2], kernel_stop[2];
    size_t items_read[2] = {0, 0};
    float kernel_ms = 0.0f;

    for(int i = 0; i < 2; i++)
    {
        h_in[i] = (unsigned char*)malloc(chunk_size);
        h_out[i] = (unsigned char*)malloc(chunk_size);
        if(h_in[i] == NULL || h_out[i] == NULL)
            FATAL("Unable to allocate host buffers");

        cuda_ret = cudaMalloc((void**)&d_in[i], chunk_size);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to allocate device input buffer");

        cuda_ret = cudaMalloc((void**)&d_out[i], chunk_size);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to allocate device output buffer");

        cuda_ret = cudaStreamCreate(&streams[i]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to create CUDA stream");

        cuda_ret = cudaEventCreate(&kernel_start[i]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to create kernel start event");

        cuda_ret = cudaEventCreate(&kernel_stop[i]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to create kernel stop event");
    }

    dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
    size_t iter = 0;
    uint32_t rows_processed = 0;
    int totalOffset = data_offset;

    // Main double-buffering loop ---------------------------------------------
    while(rows_processed < actual_height)
    {
        int cur = iter % 2;

        // Wait for previous work on this slot before reading or writing it.
        if(iter >= 2)
        {
            cuda_ret = cudaStreamSynchronize(streams[cur]);
            if(cuda_ret != cudaSuccess)
                FATAL("Unable to complete previous chunk");

            float elapsed_ms;
            cuda_ret = cudaEventElapsedTime(
                &elapsed_ms, kernel_start[cur], kernel_stop[cur]
            );
            if(cuda_ret != cudaSuccess)
                FATAL("Unable to measure kernel time");
            kernel_ms += elapsed_ms;

            // Append the completed chunk in its original file order.
            writeBmpData(output_file, h_out[cur], items_read[cur]);
        }

        // Handle the last chunk without reading beyond the image data.
        uint32_t current_rows = actual_height - rows_processed;
        if(current_rows > rows_per_chunk)
            current_rows = rows_per_chunk;

        size_t current_bytes = (size_t)current_rows * row_size;

        // readBmp's chunk size, return value and offset are in bytes.
        items_read[cur] = readBmp(
            h_in[cur], (int)current_bytes, totalOffset, input_file
        );
        if(items_read[cur] != current_bytes)
            FATAL("Unable to read complete BMP chunk");

        totalOffset += (int)current_bytes;

        // Enqueue the copy, kernel, and return copy on the same stream.
        cuda_ret = cudaMemcpyAsync(
            d_in[cur], h_in[cur], current_bytes,
            cudaMemcpyHostToDevice, streams[cur]
        );
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to copy input chunk");

        // Initialize output including BMP padding, as in the baseline.
        cuda_ret = cudaMemsetAsync(d_out[cur], 0, current_bytes, streams[cur]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to initialize output chunk");

        dim3 gridDim(
            (image_width + blockDim.x - 1) / blockDim.x,
            (current_rows + blockDim.y - 1) / blockDim.y
        );

        cuda_ret = cudaEventRecord(kernel_start[cur], streams[cur]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to record kernel start");

        convertRGBToRGBKernel<<<gridDim, blockDim, 0, streams[cur]>>>(
            d_in[cur],
            d_out[cur],
            image_width,
            current_rows,
            row_size,
            d_TRC_luts[0],
            d_TRC_luts[1],
            d_TRC_luts[2],
            d_TRC_luts[3],
            d_TRC_luts[4],
            d_TRC_luts[5]
        );

        cuda_ret = cudaGetLastError();
        if(cuda_ret != cudaSuccess)
            FATAL("Kernel launch failed");

        cuda_ret = cudaEventRecord(kernel_stop[cur], streams[cur]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to record kernel stop");

        cuda_ret = cudaMemcpyAsync(
            h_out[cur], d_out[cur], current_bytes,
            cudaMemcpyDeviceToHost, streams[cur]
        );
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to copy output chunk");

        rows_processed += current_rows;
        iter++;
    }

    // Drain the remaining one or two buffers in submission order.
    size_t pending = (iter < 2) ? iter : 2;
    for(size_t i = iter - pending; i < iter; i++)
    {
        int slot = i % 2;

        cuda_ret = cudaStreamSynchronize(streams[slot]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to complete final chunk");

        float elapsed_ms;
        cuda_ret = cudaEventElapsedTime(
            &elapsed_ms, kernel_start[slot], kernel_stop[slot]
        );
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to measure kernel time");
        kernel_ms += elapsed_ms;

        writeBmpData(output_file, h_out[slot], items_read[slot]);
    }

    printf("Kernel execution (sum of chunk event times): %f s\n",
           kernel_ms / 1000.0f);

    // Free memory ------------------------------------------------------------
    for(int i = 0; i < 2; i++)
    {
        cudaEventDestroy(kernel_start[i]);
        cudaEventDestroy(kernel_stop[i]);
        cudaStreamDestroy(streams[i]);
        free(h_in[i]);
        free(h_out[i]);
        cudaFree(d_in[i]);
        cudaFree(d_out[i]);
    }

    for(int i = 0; i < 6; i++)
        cudaFree(d_TRC_luts[i]);
}

// Converts from XYZ to CIELab
__device__ float labFunction(float value)
{
    if (value > 0.0088564517f)
        return cbrtf(value);

    return (903.296296f * value + 16.0f) / 116.0f;
}
// Interpolates values in the A and B curve LUTs
__device__ float interpolateCurve(
    float value,
    const float *lut,
    int lut_size
)
{
    // Clamp value to [0, 1]
    value = fminf(fmaxf(value, 0.0f), 1.0f);

    float index = value * (lut_size - 1);

    int low = (int)index;
    int high = (low < lut_size - 1) ? low + 1 : low;

    float fraction = index - low;

    return lut[low] + fraction * (lut[high] - lut[low]);
}
// Interpolates values in the CMYK LUT
__device__ void interpolateCMYKCLUT(
    float l,
    float a,
    float b,
    const float *cmyk_lut,
    float *cmyk
)
{
    // Scale normalized input to CLUT coordinates
    l = fminf(fmaxf(l, 0.0f), 1.0f) * (CLUT_GRID_SIZE - 1);
    a = fminf(fmaxf(a, 0.0f), 1.0f) * (CLUT_GRID_SIZE - 1);
    b = fminf(fmaxf(b, 0.0f), 1.0f) * (CLUT_GRID_SIZE - 1);

    int l_low = (int)l;
    int a_low = (int)a;
    int b_low = (int)b;

    // Prevent accessing outside the CLUT
    if (l_low == CLUT_GRID_SIZE - 1)
        l_low--;

    if (a_low == CLUT_GRID_SIZE - 1)
        a_low--;

    if (b_low == CLUT_GRID_SIZE - 1)
        b_low--;

    // Fractional distances
    float l_fraction = l - l_low;
    float a_fraction = a - a_low;
    float b_fraction = b - b_low;

    // Initialize output channels
    for (int c = 0; c < CLUT_CHANNELS; c++)
        cmyk[c] = 0.0f;

    // Interpolate between the eight surrounding nodes
    for (int i = 0; i < 2; i++)
    {
        for (int j = 0; j < 2; j++)
        {
            for (int k = 0; k < 2; k++)
            {
                float weight =
                    (i ? l_fraction : 1.0f - l_fraction) *
                    (j ? a_fraction : 1.0f - a_fraction) *
                    (k ? b_fraction : 1.0f - b_fraction);

                int index =
                    (((l_low + i) * CLUT_GRID_SIZE
                    + (a_low + j)) * CLUT_GRID_SIZE
                    + (b_low + k)) * CLUT_CHANNELS;

                for (int c = 0; c < CLUT_CHANNELS; c++)
                {
                    cmyk[c] += weight * cmyk_lut[index + c];
                }
            }
        }
    }
}
// RGB to CMYK conversion kernel
__global__ void convertRGBToCMYKKernel(
    const uint8_t *input_image,
    uint8_t *output_image,
    uint32_t image_width,
    uint32_t image_height,
    uint32_t row_size,
    const float *red_TRC_lut,
    const float *green_TRC_lut,
    const float *blue_TRC_lut,
    const float *l_b_curve,
    const float *a_b_curve,
    const float *b_b_curve,
    const float *cmyk_lut,
    const float *cyan_a_curve,
    const float *magenta_a_curve,
    const float *yellow_a_curve,
    const float *black_a_curve,
    float lab_scale
)
{
    uint32_t idx = threadIdx.x + blockIdx.x * blockDim.x;
    uint32_t idy = threadIdx.y + blockIdx.y * blockDim.y;

    // Check bounds
    if (idx >= image_width || idy >= image_height)
        return;

    // Locate input pixel (BGR format)
    size_t input_idx = (size_t)idy * row_size + idx * 3;

    uint8_t b = input_image[input_idx];
    uint8_t g = input_image[input_idx + 1];
    uint8_t r = input_image[input_idx + 2];

    // Apply source tone response curves
    float linear_r = red_TRC_lut[r];
    float linear_g = green_TRC_lut[g];
    float linear_b = blue_TRC_lut[b];

    // RGB to XYZ matrix multiplication
    float X = d_XYZ_matrix[0] * linear_r
            + d_XYZ_matrix[1] * linear_g
            + d_XYZ_matrix[2] * linear_b;

    float Y = d_XYZ_matrix[3] * linear_r
            + d_XYZ_matrix[4] * linear_g
            + d_XYZ_matrix[5] * linear_b;

    float Z = d_XYZ_matrix[6] * linear_r
            + d_XYZ_matrix[7] * linear_g
            + d_XYZ_matrix[8] * linear_b;

    // XYZ to CIELAB using the ICC D50 reference white
    float fx = labFunction(X / 0.9642f);
    float fy = labFunction(Y);
    float fz = labFunction(Z / 0.8249f);

    float L = 116.0f * fy - 16.0f;
    float A = 500.0f * (fx - fy);
    float B = 200.0f * (fy - fz);

    // Normalize CIELAB to [0, 1]
    L = fminf(fmaxf(L / 100.0f, 0.0f), 1.0f);
    A = fminf(fmaxf((A + 128.0f) / 255.0f, 0.0f), 1.0f);
    B = fminf(fmaxf((B + 128.0f) / 255.0f, 0.0f), 1.0f);

    // Apply B curves
    L = interpolateCurve(L * lab_scale, l_b_curve, B_CURVE_SIZE);
    A = interpolateCurve(A * lab_scale, a_b_curve, B_CURVE_SIZE);
    B = interpolateCurve(B * lab_scale, b_b_curve, B_CURVE_SIZE);

    // Apply CMYK CLUT
    float cmyk[4];

    interpolateCMYKCLUT(L, A, B, cmyk_lut, cmyk);

    // Apply A curves
    cmyk[0] = interpolateCurve(cmyk[0], cyan_a_curve, A_CURVE_SIZE);
    cmyk[1] = interpolateCurve(cmyk[1], magenta_a_curve, A_CURVE_SIZE);
    cmyk[2] = interpolateCurve(cmyk[2], yellow_a_curve, A_CURVE_SIZE);
    cmyk[3] = interpolateCurve(cmyk[3], black_a_curve, A_CURVE_SIZE);

    // Locate output pixel (CMYK format, no padding)
    size_t output_idx = ((size_t)idy * image_width + idx) * 4;

    // Convert normalized CMYK to 8-bit CMYK
    for (int c = 0; c < 4; c++)
    {
        float value = fminf(fmaxf(cmyk[c], 0.0f), 1.0f);

        output_image[output_idx + c] =
            (uint8_t)__float2int_rn(value * 255.0f);
    }
}

void convertRGBToCMYKDoubleBuffered(
    char *input_file,
    uint8_t *h_output_image,
    int data_offset,
    uint32_t image_width,
    int32_t image_height,
    uint32_t row_size,
    float *h_XYZ_matrix,
    float *h_red_TRC_lut,
    float *h_green_TRC_lut,
    float *h_blue_TRC_lut,
    float *h_l_b_curve,
    float *h_a_b_curve,
    float *h_b_b_curve,
    float *h_cmyk_lut,
    float *h_cyan_a_curve,
    float *h_magenta_a_curve,
    float *h_yellow_a_curve,
    float *h_black_a_curve,
    float lab_scale
)
{
    cudaError_t cuda_ret;

    uint32_t actual_height = abs(image_height);

    // Each chunk must contain complete BMP rows, including row padding.
    uint32_t rows_per_chunk = CHUNK_BYTES / row_size;
    if(rows_per_chunk == 0)
        rows_per_chunk = 1;
    // Keep gridDim.y within the supported CUDA grid limit.
    if(rows_per_chunk > 65535u * BLOCK_SIZE)
        rows_per_chunk = 65535u * BLOCK_SIZE;
    if(rows_per_chunk > actual_height)
        rows_per_chunk = actual_height;

    size_t chunk_size = (size_t)rows_per_chunk * row_size;
    size_t output_row_size = (size_t)image_width * 4;
    size_t output_chunk_size = (size_t)rows_per_chunk * output_row_size;

    // Copy matrices to constant memory once, before launching either stream.
    cuda_ret = cudaMemcpyToSymbol(
        d_XYZ_matrix,
        h_XYZ_matrix,
        9 * sizeof(float)
    );
    if(cuda_ret != cudaSuccess)
        FATAL("Unable to copy XYZ matrix");

    // Both streams share the same read-only source and CMYK LUTs.
    float *d_luts[11];

    float *h_luts[11] = {
        h_red_TRC_lut,
        h_green_TRC_lut,
        h_blue_TRC_lut,
        h_l_b_curve,
        h_a_b_curve,
        h_b_b_curve,
        h_cmyk_lut,
        h_cyan_a_curve,
        h_magenta_a_curve,
        h_yellow_a_curve,
        h_black_a_curve
    };

    size_t lut_sizes[11] = {
        256 * sizeof(float),
        256 * sizeof(float),
        256 * sizeof(float),
        B_CURVE_SIZE * sizeof(float),
        B_CURVE_SIZE * sizeof(float),
        B_CURVE_SIZE * sizeof(float),
        CLUT_NODE_COUNT * CLUT_CHANNELS * sizeof(float),
        A_CURVE_SIZE * sizeof(float),
        A_CURVE_SIZE * sizeof(float),
        A_CURVE_SIZE * sizeof(float),
        A_CURVE_SIZE * sizeof(float)
    };

    // Allocate and copy lookup tables
    for(int i = 0; i < 11; i++)
    {
        cuda_ret = cudaMalloc(
            (void**)&d_luts[i],
            lut_sizes[i]
        );
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to allocate LUT");

        cuda_ret = cudaMemcpy(
            d_luts[i],
            h_luts[i],
            lut_sizes[i],
            cudaMemcpyHostToDevice
        );
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to copy LUT");
    }

    // Ensure all shared conversion data is ready before either stream uses it.
    cuda_ret = cudaDeviceSynchronize();
    if(cuda_ret != cudaSuccess)
        FATAL("Unable to initialize conversion data");

    // Allocate two sets of host and device buffers.
    // Host memory is pageable: no cudaMallocHost or cudaHostRegister.
    unsigned char *h_in[2], *h_out[2];
    unsigned char *d_in[2], *d_out[2];
    cudaStream_t streams[2];
    cudaEvent_t kernel_start[2], kernel_stop[2];
    size_t items_read[2] = {0, 0};
    size_t output_bytes[2] = {0, 0};
    size_t output_offsets[2] = {0, 0};
    float kernel_ms = 0.0f;

    for(int i = 0; i < 2; i++)
    {
        h_in[i] = (unsigned char*)malloc(chunk_size);
        h_out[i] = (unsigned char*)malloc(output_chunk_size);
        if(h_in[i] == NULL || h_out[i] == NULL)
            FATAL("Unable to allocate host buffers");

        cuda_ret = cudaMalloc((void**)&d_in[i], chunk_size);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to allocate device input buffer");

        cuda_ret = cudaMalloc((void**)&d_out[i], output_chunk_size);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to allocate device output buffer");

        cuda_ret = cudaStreamCreate(&streams[i]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to create CUDA stream");

        cuda_ret = cudaEventCreate(&kernel_start[i]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to create kernel start event");

        cuda_ret = cudaEventCreate(&kernel_stop[i]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to create kernel stop event");
    }

    dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
    size_t iter = 0;
    uint32_t rows_processed = 0;
    int totalOffset = data_offset;

    // Main double-buffering loop ---------------------------------------------
    while(rows_processed < actual_height)
    {
        int cur = iter % 2;

        // Wait for previous work on this slot before reading or writing it.
        if(iter >= 2)
        {
            cuda_ret = cudaStreamSynchronize(streams[cur]);
            if(cuda_ret != cudaSuccess)
                FATAL("Unable to complete previous chunk");

            float elapsed_ms;
            cuda_ret = cudaEventElapsedTime(
                &elapsed_ms, kernel_start[cur], kernel_stop[cur]
            );
            if(cuda_ret != cudaSuccess)
                FATAL("Unable to measure kernel time");
            kernel_ms += elapsed_ms;

            // Assemble the completed CMYK chunk in its original row order.
            memcpy(h_output_image + output_offsets[cur],
                   h_out[cur], output_bytes[cur]);
        }

        // Handle the last chunk without reading beyond the image data.
        uint32_t current_rows = actual_height - rows_processed;
        if(current_rows > rows_per_chunk)
            current_rows = rows_per_chunk;

        size_t current_bytes = (size_t)current_rows * row_size;
        output_bytes[cur] = (size_t)current_rows * output_row_size;
        output_offsets[cur] = (size_t)rows_processed * output_row_size;

        // readBmp's chunk size, return value and offset are in bytes.
        items_read[cur] = readBmp(
            h_in[cur], (int)current_bytes, totalOffset, input_file
        );
        if(items_read[cur] != current_bytes)
            FATAL("Unable to read complete BMP chunk");

        totalOffset += (int)current_bytes;

        // Enqueue the copy, kernel, and return copy on the same stream.
        cuda_ret = cudaMemcpyAsync(
            d_in[cur], h_in[cur], current_bytes,
            cudaMemcpyHostToDevice, streams[cur]
        );
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to copy input chunk");

        dim3 gridDim(
            (image_width + blockDim.x - 1) / blockDim.x,
            (current_rows + blockDim.y - 1) / blockDim.y
        );

        cuda_ret = cudaEventRecord(kernel_start[cur], streams[cur]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to record kernel start");

        convertRGBToCMYKKernel<<<gridDim, blockDim, 0, streams[cur]>>>(
            d_in[cur],
            d_out[cur],
            image_width,
            current_rows,
            row_size,
            d_luts[0],
            d_luts[1],
            d_luts[2],
            d_luts[3],
            d_luts[4],
            d_luts[5],
            d_luts[6],
            d_luts[7],
            d_luts[8],
            d_luts[9],
            d_luts[10],
            lab_scale
        );

        cuda_ret = cudaGetLastError();
        if(cuda_ret != cudaSuccess)
            FATAL("Kernel launch failed");

        cuda_ret = cudaEventRecord(kernel_stop[cur], streams[cur]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to record kernel stop");

        cuda_ret = cudaMemcpyAsync(
            h_out[cur], d_out[cur], output_bytes[cur],
            cudaMemcpyDeviceToHost, streams[cur]
        );
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to copy output chunk");

        rows_processed += current_rows;
        iter++;
    }

    // Drain the remaining one or two buffers in submission order.
    size_t pending = (iter < 2) ? iter : 2;
    for(size_t i = iter - pending; i < iter; i++)
    {
        int slot = i % 2;

        cuda_ret = cudaStreamSynchronize(streams[slot]);
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to complete final chunk");

        float elapsed_ms;
        cuda_ret = cudaEventElapsedTime(
            &elapsed_ms, kernel_start[slot], kernel_stop[slot]
        );
        if(cuda_ret != cudaSuccess)
            FATAL("Unable to measure kernel time");
        kernel_ms += elapsed_ms;

        memcpy(h_output_image + output_offsets[slot],
               h_out[slot], output_bytes[slot]);
    }

    printf("Kernel execution (sum of chunk event times): %f s\n",
           kernel_ms / 1000.0f);

    // Free memory ------------------------------------------------------------
    for(int i = 0; i < 2; i++)
    {
        cudaEventDestroy(kernel_start[i]);
        cudaEventDestroy(kernel_stop[i]);
        cudaStreamDestroy(streams[i]);
        free(h_in[i]);
        free(h_out[i]);
        cudaFree(d_in[i]);
        cudaFree(d_out[i]);
    }

    for(int i = 0; i < 11; i++)
        cudaFree(d_luts[i]);
}
