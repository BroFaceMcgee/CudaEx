#include <stdio.h>
#include <stdlib.h>
#include "support.h"

void deviceTrain(unsigned char* input,              // [in] array of inputs of RGB triplets
                 float *input_layer_weights, 
                 float *hidden_layer_neurons,
                 float *output_layer_weights,
                 unsigned char* expected);           // [in] array of output of RGB triplets (for now)

void deviceRun  (unsigned char* input,              // [in] array of inputs of RGB triplets
                 int numInputPoints,                // [in] input array size in bytes
                 float* weights,                    // [in] array of hidden layer weights
                 int weights_size,                  // [in] weights array size in bytes
                 unsigned char* output_expected,    // [in] array of output of RGB triplets (for now)
                 int numOutputPoints);              // [in] output array size in bytes
                        
/*
 * 1) ./bpn train 
 *    input: input.bmp
 *    weight: weights.raw
 *    expected: expected.bmp
 *
 * 2) ./bpn run <input_name.bmp>
 *    input: <input_name.bmp> you specify
 *    weight: weights.raw
 *    output: output.bmp
 */
int main (int argc, char *argv[])
{
    Timer timer;
    cudaError_t cuda_ret;

    // Read GPU capability ----------------------------------------------
    printf("Start...\n"); 
    startTime(&timer);

    int deviceId = 0; // Check the first GPU
    cudaDeviceProp prop;
    
    // Fetch device properties
    cudaError_t status = cudaGetDeviceProperties(&prop, deviceId);

    int maxThreadsPerBlock = prop.maxThreadsPerBlock;
    int maxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    int maxGridSize = prop.maxGridSize[0];

    // Load Files for training ----------------------------------------------
    printf("Initialize hidden layer and weights...\n"); 
    float *input_layer_weights;
    float *hidden_layer_neurons;
    float *output_layer_weights;
    int weight_size = NUM_NEURONS * NUM_PIXELS;
    input_layer_weights = (float*)malloc(weight_size * sizeof(float));
    hidden_layer_neurons = (float*)malloc(weight_size * sizeof(float));
    output_layer_weights = (float*)malloc(weight_size * sizeof(float));

    initWeights(input_layer_weights, weight_size);
    initWeights(output_layer_weights, weight_size);

    // Input / Expected output ---------------------------
    printf("Initialize input and expected output...\n"); 


    unsigned char *input;   
    unsigned char *expected;
    input = (unsigned char*)malloc(TOTAL_DATA_BYTE_COUNT);
    expected = (unsigned char*)malloc(TOTAL_DATA_BYTE_COUNT);
    generateRGBData(input);
    generateRGBData(expected);
    //int width, height, rowSize, dataSize;

    // Launch kernel using standard sgemm interface ---------------------------
    printf("train...\n"); fflush(stdout);
    startTime(&timer);

    // if(argc < 2) {
    //     printf("Need to enter argument, train or run\n");
    //     return 1;
    // }

    // if(argv[1] == "train") {
        deviceTrain(input, 
                    input_layer_weights, 
                    hidden_layer_neurons,
                    output_layer_weights,
                    expected);
        cudaDeviceSynchronize();

        /*
         * TODO someday -- NUM_NEURONS may be dynamic from read file
         */
        writeWeights2File("input_layer_weights.bin", input_layer_weights, weight_size);
        writeWeights2File("output_layer_weights.bin", output_layer_weights, weight_size);
    // }

    // else if(argv[1] == "run") {
    //     weights = readWeightsFile("weights.bin", &weights_size);
    //     if(weights != NULL) {
    //         input = readBmp(&width, &height, &rowSize, argv[1]);
    //         dataSize = height*rowSize;
    //         output = (unsigned char*)malloc(dataSize);
    //         deviceRun(input, dataSize, weights, weights_size, output, dataSize);
    //         cudaDeviceSynchronize();
    //         writeBmp("output.bmp", output, width, height, rowSize);
    //     }
    // }
    // else {
    //     printf("Need to enter argument, train or run\n");
    //     return 1;
    // }
    
	if(cuda_ret != cudaSuccess) FATAL("Unable to launch kernel");
    stopTime(&timer); printf("%f s\n", elapsedTime(timer));

    // Copy device variables from host ----------------------------------------

    // printf("Copying data from device to host...\n"); fflush(stdout);
    // startTime(&timer);

    // stopTime(&timer); printf("%f s\n", elapsedTime(timer));

  
    // Free memory ------------------------------------------------------------

    free(input_layer_weights);
    free(output_layer_weights);
    free(hidden_layer_neurons);
    free(input);
    free(expected);
    return 0;
}

