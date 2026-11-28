#include <stdio.h>
#include <stdlib.h>
#include "support.h"


/*
 * Do device GPU execution
 */
void deviceLookUpTable( unsigned char* des_lut,             // [in] destination look up table
                        int lut_size,                       // [in] look up table size
                        unsigned char* image,               // [in/out] image pixels
                        int width,                          // [in] image width
                        int height,                         // [in] image height
                        int rowSize,                        // [in] 1 row of image size
                        int maxThreadsPerBlock,             // [in] max threads
                        int maxThreadsPerMultiProcessor,    // [in] max threads / process
                        int maxGridSize)                    // [in] max grid size
{
    printf("\n\ndeviceLookUpTable() \n");

    unsigned char *device_src_lut;
    unsigned char *device_des_lut;
    unsigned char *device_image;
    cudaError_t cuda_ret;

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // allocate
    cuda_ret = cudaMalloc((void**) &device_des_lut, sizeof(unsigned char)*lut_size);
    if(cuda_ret != cudaSuccess) FATAL("Unable to allocate device_des_lut");
    
    cuda_ret = cudaMalloc((void**) &device_image, sizeof(unsigned char)*rowSize*height);
    if(cuda_ret != cudaSuccess) FATAL("Unable to allocate device_image");


    // host to device memory
    cudaMemcpyAsync(device_src_lut, src_lut, sizeof(unsigned char)*lut_size, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(device_des_lut, des_lut, sizeof(unsigned char)*lut_size, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(device_image, image, sizeof(unsigned char)*height*rowSize, cudaMemcpyHostToDevice, stream);

    // INSERT CODE HERE
    int imageSize = rowSize * height * 3;
    int GridSizeNeeded = imageSize / maxThreadsPerBlock + 1;
    /*
     * !Need to handle image bigger than maxGridSize !
     */
     //printf("GridSizeNeeded:%d maxThreadsPerBlock:%d \n", GridSizeNeeded, maxThreadsPerBlock);
    kernel<<<GridSizeNeeded,maxThreadsPerBlock>>>(device_src_lut, device_des_lut, lut_size, device_image, width, height, rowSize);   
    
    // host to device memory
    cudaMemcpyAsync(image, device_image, sizeof(unsigned char)*height*rowSize, cudaMemcpyDeviceToHost, stream);

    cudaFree(device_src_lut);
    cudaFree(device_des_lut);
    cudaFree(device_image);
}
