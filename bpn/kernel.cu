#include <stdio.h>
#include <stdlib.h>
#include "support.h"

/*
 * GPU Kernel function
 * - do octree lookup ?
 * - do BPN ?
 * - do Matrix or other math on pixel 
 */
__global__ void kernel(unsigned char* src_lut,              // [in] source look up table
                        unsigned char* des_lut,             // [in] destination look up table
                        int lut_size,                       // [in] look up table size
                        unsigned char* image,               // [in/out] image pixels
                        int width,                          // [in] image width
                        int height,                         // [in] image height
                        int rowSize)                        // [in] 1 row of image size
{
    int i = blockDim.x * blockIdx.x + threadIdx.x * NUM_PIXELS ; 

    /*
     * Don't need src_lut if it is uniform 
     */
    if(i < (height * rowSize - 2)) {

        if(image[i] != 0 && image[i+1] != 0 && image[i+2] != 0) {
            unsigned char r = (unsigned char)(((float)image[i]*(float)25/(float)255));
            unsigned char g = (unsigned char)(((float)image[i+1]*(float)25/(float)255));
            unsigned char b = (unsigned char)(((float)image[i+2]*(float)25/(float)255));

            // calculate index into lut
            int j = (r * 25 * 25 + g * 25 + b) * NUM_PIXELS;
            j = (j>=lut_size-3)? lut_size-3:j;

            unsigned char rr = des_lut[j]<=25?des_lut[j]:25;
            unsigned char gg = des_lut[j+1]<=25?des_lut[j+1]:25;
            unsigned char bb = des_lut[j+2]<=25?des_lut[j+2]:25;

            //printf("i:%d r:%d g:%d b%d j:%d rr:%d gg:%d bb:%d \n", i, (int)r, (int)g, (int)b, j, (int)rr, (int)gg, (int)bb);

            image[i] = (unsigned char)((float)rr*(float)255/(float)25);
            image[i+1] = (unsigned char)((float)gg*(float)255/(float)25);
            image[i+2] = (unsigned char)((float)bb*(float)255/(float)25);
            //printf("threadIdx.x: %d, blockIdx.x: %d, blockDim.x: %d i: %d\n", threadIdx.x, blockIdx.x, blockDim.x, i);
        }
    }
}

void deviceRun  (unsigned char* input,              // [in] array of inputs of RGB triplets
                 float* weights,                    // [in] array of hidden layer weights
                 unsigned char* output_expected)    // [in] array of output of RGB triplets (for now)
{
    
}

void deviceTrain(unsigned char* input,              // [in] array of inputs of RGB triplets
                 float *input_layer_weights, 
                 float *hidden_layer_neurons,
                 float *output_layer_weights,
                 unsigned char* expected)    // [in] array of output of RGB triplets (for now)
{
	/*
	 * TODO create output array
	 */
	int i = 0;
	for(i=0; i<NUM_TRAIN_DATA_POINTS; i++) {
		forwardPropagation(input,
							input_layer_weights,
							hidden_layer_neurons,
							output_layer_weights,
							output);

		backPropagation(input,
						input_layer_weights,
						hidden_layer_neurons,
						output_layer_weights,
						output);

		adjusWeights();
	}
}

void forwardPropagation(unsigned char *input,
                        float *input_weights,
                        float *hiddenLayer,
                        float *output_weights,
                        unsigned char *output,
						int index) 
{
	// normalize range (0-1)
	int i, j;
	float r = (float)input[index] / 255.0;
	float g = (float)input[index+1] / 255.0;
	float b = (float)input[index+1] / 255.0;

// --- input -> hidden layer ---------------

	for (i = 0; i < NUM_PIXELS; i ++)
	{
		for (j = 0; j < NUM_NEURONS; j ++)								// walk through all the nodes
		{
			double sum = 0;
			sum += (double)input[index] / 255.0 * input_weights[j];

			if (func == 0)
				hiddenLayer[j] = Lin_func((sum);							// linear filtering

			else
				hiddenLayer[j] = Sig_func(sum);							// sigmoid filtering
		}
	}

// --- hidden -> output --------------------

	{
		float sum = 0;

		for (i = 0; i < NUM_NEURONS; i ++)								// walk through hidden layer
		{
			sum += hiddenLayer[i] * output_weights[i];
		}

		if (func == 0)
			output[j] = (unsigned char)(Lin_func(sum) * 255);			// linear filtering

		else
			output[j] = (unsigned char)(Sig_func(sum) * 255);			// sigmoid filtering
	}
}

void backPropagation(	float *input_weights,
                        float *hiddenLayer,
                        float *output_weights,
                        unsigned char *output,
                        unsigned char *expected,
						float *input_errors,
						float *output_errors)
{
	float *E = malloc(NUM_NEURONS * sizeof(float));							// error for output & hidden layer

// --- error of output ---------------------

	for (i = 0; i < NUM_PIXELS; i ++){
		/*
		 * TODO normalize to range (0 - 1)
		 */
		output_errors[i] = output[i] * (1.0 - output[i]) * (expected[i] - output[i]);
	}

// --- error of hidden layer ---------------

	for ( i = 0; i < NUM_NEURONS; i ++)
	{
		float buff = 0;
		for (int j = 0; j <NUM_PIXELS; j ++){
			buff += input_weights[(i * NUM_PIXELS) + j] * output_errors[j];
		}

		input_errors[i] = hiddenLayer[i] * (1.0 - hiddenLayer[i] ) * buff;
	}
}

void adjusWeights(unsigned char *input,
						float *input_weights,
                        float *hiddenLayer,
                        float *output_weights,
                        unsigned char *output,
                        unsigned char *expected,
						float *input_errors,
						float *output_errors)
{
// --- wts change at output layer ----------

	int		i,j;

	for (i = 0; i < NUM_NEURONS; i ++)
		for (j = 0; j < NUM_PIXELS; j ++)
			output_weights[i * NUM_PIXELS + j] += hiddenLayer[i] * output_errors[j] * LEARNING_RATE;		// dm[i][j] += y[i] * E4[j] * rt;

// --- wt change at hidden layer -----------

	for (i = 0; i < NUM_NEURONS; i ++)
		for (j = 0; j < NUM_PIXELS; j ++)
			input_weights[j * NUM_NEURONS + i] += input[i] * input_errors[j + NUM_PIXELS] * LEARNING_RATE;			// dm2[i][j] += x[i] * E3[j] * rt;
}

float absol(float value)
{
	if (value >= 0)												// when (+) or zero
		return value;

	else															
		return (0.0 - value);									// return (+) when (-) 
}

float Lin_func(float out)
{
	if (out > .9)												// upper bound. clip
		return .9;

	else if (out < .1)											// lower bound. clip
		return .1;
	
	else
		return out;												// linear function
}

float Sig_func(float out)
{
	out = 1 / (1 + (float)pow(e, out));							// sigmoid function			
	return out;
}
