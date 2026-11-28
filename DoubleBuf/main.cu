#include <stdio.h>
#include <stdlib.h>
#include "support.h"

/*
 * https://www.coddykit.com/courses/learn_cuda/the-double-buffering-pipeline-12275510
 */

#define CHUNK_ELEMENTS (1024 * 1024) // 1M floats per chunk (~4 MB)
#define CHUNK_BYTES (CHUNK_ELEMENTS * sizeof(float))


__global__ void kernel(unsigned char* des_lut,             // [in] destination look up table
                        int lut_size,                       // [in] look up table size
                        unsigned char* input,               // [in/out] image pixels
                        unsigned char* output,               // [in/out] image pixels
                        int height,                         // [in] image height
                        int rowSize)                        // [in] 1 row of image size
{
    int i = blockDim.x * blockIdx.x + threadIdx.x * 3 ; 

    /*
     * Don't need src_lut if it is uniform 
     */
    if(i < (height * rowSize - 2)) {

        if(input[i] != 0 && input[i+1] != 0 && input[i+2] != 0) {
            unsigned char r = (unsigned char)(((float)input[i]*(float)25/(float)255));
            unsigned char g = (unsigned char)(((float)input[i+1]*(float)25/(float)255));
            unsigned char b = (unsigned char)(((float)input[i+2]*(float)25/(float)255));

            // calculate index into lut
            int j = (r * 25 * 25 + g * 25 + b) * 3;
            j = (j>=lut_size-3)? lut_size-3:j;

            unsigned char rr = des_lut[j]<=25?des_lut[j]:25;
            unsigned char gg = des_lut[j+1]<=25?des_lut[j+1]:25;
            unsigned char bb = des_lut[j+2]<=25?des_lut[j+2]:25;

            //printf("i:%d r:%d g:%d b%d j:%d rr:%d gg:%d bb:%d \n", i, (int)r, (int)g, (int)b, j, (int)rr, (int)gg, (int)bb);

            output[i] = (unsigned char)((float)rr*(float)255/(float)25);
            output[i+1] = (unsigned char)((float)gg*(float)255/(float)25);
            output[i+2] = (unsigned char)((float)bb*(float)255/(float)25);
            //printf("threadIdx.x: %d, blockIdx.x: %d, blockDim.x: %d i: %d\n", threadIdx.x, blockIdx.x, blockDim.x, i);
        }
    }
}

__global__ void processChunk(const float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = in[idx] * 2.0f + 1.0f;
    }
}
int main (int argc, char *argv[])
{
    Timer timer;
    cudaError_t cuda_ret;

    // Read GPU capability ----------------------------------------------

    int deviceId = 0; // Check the first GPU
    cudaDeviceProp prop;
    
    // Fetch device properties
    cudaError_t status = cudaGetDeviceProperties(&prop, deviceId);

    int maxThreadsPerBlock = prop.maxThreadsPerBlock;
    int maxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    int maxGridSize = prop.maxGridSize[0];

    // Load LUT ----------------------------------------------


    char *DES_LUT_FILE_PATH = "des_lut.raw";
    int NUM_PIXELS = 25 * 25 * 25;
    int NUM_COLORS = 3;
    int PIXEL_SIZE = sizeof(unsigned char) * NUM_COLORS;
    int LUT_ARRAY_SIZE = sizeof(unsigned char)*NUM_PIXELS*PIXEL_SIZE;
    unsigned char *des_lut;

    cudaError_t err = cudaMallocHost((void**)&des_lut, LUT_ARRAY_SIZE*sizeof(unsigned char));
    if (err != cudaSuccess) {
        printf("Pinned allocation failed des_lut: %s\n", cudaGetErrorString(err));
        return -1;
    }

    /*
     * Read rgb.raw file -- change to look up table file someday ?
     */
    readBinaryFile(des_lut, LUT_ARRAY_SIZE, DES_LUT_FILE_PATH);

    unsigned char *device_des_lut;
    cuda_ret = cudaMalloc((void**) &device_des_lut, sizeof(unsigned char)*LUT_ARRAY_SIZE);
    if(cuda_ret != cudaSuccess) FATAL("Unable to allocate device_des_lut");


    // Initialize host variables ----------------------------------------------

    printf("\nSetting up the problem..."); fflush(stdout);
    startTime(&timer);

    int width, height, rowSize, dataOffset;
    unsigned char *image;

    readBmpInfo(&width, &height, &rowSize, &dataOffset, argv[1]);
    int imageSize = height*rowSize;

    writeBmpInfo("processed.bmp", width, height, rowSize);

    unsigned char *h_in[2], *h_out[2];
    unsigned char *d_in[2], *d_out[2];
    cudaStream_t streams[2];
    size_t items_read[2] = {0, 0};

    for (int i = 0; i < 2; i++) {
        cudaMallocHost(&h_in[i], CHUNK_BYTES);
        cudaMallocHost(&h_out[i], CHUNK_BYTES);
        cudaMalloc(&d_in[i], CHUNK_BYTES);
        cudaMalloc(&d_out[i], CHUNK_BYTES);
        cudaStreamCreate(&streams[i]);
    }

    int blockSize = 256;
    int iter = 0;
    int totalOffset = dataOffset;

    // 2. Main Double-Buffering Loop
    while (1) {
        printf("while loop iter:%d\n", iter);
        int cur = iter % 2;

        // Wait for previous work on this buffer slot to finish before reusing it
        if (iter >= 2) {
            cudaStreamSynchronize(streams[cur]);
            // Write the completed output from 2 iterations ago to disk
            writeBmpData("processed.bmp", h_out[cur], items_read[cur]);
            //printf("cur: %d bytes_wrote: %d \n", cur, bytes_wrote);
        }

        // Read next chunk from disk into pinned host memory
        items_read[cur] = readBmp(h_in[cur], CHUNK_ELEMENTS, totalOffset, argv[1]);
        totalOffset += items_read[cur];

        //items_read[cur] = fread(h_in[cur], sizeof(float), CHUNK_ELEMENTS, fin);
        printf("items_read[%d]: %d \n", cur, items_read[cur]);

        if (items_read[cur] == 0) {
            break; // End of file reached
            printf("End of file reached \n");
        }

        size_t current_bytes = items_read[cur] * sizeof(float);
        int gridSize = (items_read[cur] + blockSize - 1) / blockSize;

        // Enqueue async H2D copy, kernel execution, and D2H copy into the stream
        cudaMemcpyAsync(device_des_lut, des_lut, LUT_ARRAY_SIZE, cudaMemcpyHostToDevice, streams[cur]);
        cudaMemcpyAsync(d_in[cur], h_in[cur], current_bytes, cudaMemcpyHostToDevice, streams[cur]);
        /*
         * TODO size of the last chunk will be smaller
         */
        kernel<<<gridSize,blockSize, 0, streams[cur]>>>(device_des_lut, LUT_ARRAY_SIZE, d_in[cur], d_out[cur], height, rowSize);
        cudaMemcpyAsync(h_out[cur], d_out[cur], current_bytes, cudaMemcpyDeviceToHost, streams[cur]);

        iter++;
    }

    // 3. Drain/Flush the remaining in-flight buffer(s)
    // If iter == 1, only slot 0 was used. If iter >= 2, both slots may have pending writes.
    // int pending = (iter == 1) ? 1 : 2;
    // for (int i = 0; i < pending; i++) {
    //     int slot = (iter - pending + i) % 2;
    //     if (items_read[slot] > 0) {
    //         cudaStreamSynchronize(streams[slot]);
    //         fwrite(h_out[slot], sizeof(float), items_read[slot], fout);
    //     }
    // }

    // Free memory ------------------------------------------------------------

    stopTime(&timer); printf("%f s\n", elapsedTime(timer));

    for (int i = 0; i < 2; i++) {
        cudaStreamDestroy(streams[i]);
        cudaFreeHost(h_in[i]);
        cudaFreeHost(h_out[i]);
        cudaFreeHost(h_out[i]);
        cudaFree(d_in[i]);
        cudaFree(d_out[i]);
    }
    return 0;
}

