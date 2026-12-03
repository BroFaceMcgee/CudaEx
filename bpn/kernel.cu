#include <stdio.h>
#include <stdlib.h>
#include "support.h"

float LEARNING_RATE = .8;
int FUNC = 1;

void forwardPropagation(unsigned char *input,
                        float *input_weights,
                        float *hiddenLayer,
                        float *output_weights,
                        unsigned char *output,
						int index);

void findErrors(	float *input_weights,
                        float *hiddenLayer,
                        float *output_weights,
                        unsigned char *output,
                        unsigned char *expected,
						int index,
						float *input_errors,
						float *output_errors);

void backPropagation(unsigned char *input,
					float *input_weights,
					float *hiddenLayer,
					float *output_weights,
					float *input_errors,
					float *output_errors);

float absol(double value);
float Lin_func(double out);
float Sig_func(double out);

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
    int i = blockDim.x * blockIdx.x + threadIdx.x * 3; 

    /*
     * Don't need src_lut if it is uniform 
     */
    if(i < (height * rowSize - 2)) {

        if(image[i] != 0 && image[i+1] != 0 && image[i+2] != 0) {
            unsigned char r = (unsigned char)(((float)image[i]*(float)25/(float)255));
            unsigned char g = (unsigned char)(((float)image[i+1]*(float)25/(float)255));
            unsigned char b = (unsigned char)(((float)image[i+2]*(float)25/(float)255));

            // calculate index into lut
            int j = (r * 25 * 25 + g * 25 + b) * 3;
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
	 * TODO random selection of training points
	 */
	unsigned char *output = (unsigned char*)malloc(TOTAL_DATA_BYTE_COUNT);
	float *input_errors = (float*)malloc(NUM_NEURONS*NUM_PIXELS*sizeof(float));
	float *output_errors = (float*)malloc(NUM_NEURONS*NUM_PIXELS*sizeof(float));

	srand((unsigned int)time(NULL));
	int i = 0;
	int min = 1, max = 100;
    int ranged_num = (rand() % (max - min + 1)) + min;

	for(i=0; i<NUM_TRAIN_DATA_POINTS; i++) {
		//printf("i %i \n");
		//printf("forwardPropagation \n");
		forwardPropagation(input,
							input_layer_weights,
							hidden_layer_neurons,
							output_layer_weights,
							output,
							i);
	
		//printf("findErrors \n");
		findErrors(input_layer_weights,
					hidden_layer_neurons,
					output_layer_weights,
					output,
					expected,
					i,
					input_errors,
					output_errors);

		//printf("backPropagation \n");
		backPropagation(input,
					input_layer_weights,
					hidden_layer_neurons,
					output_layer_weights,
					input_errors,
					output_errors);
		
		if(i%100==ranged_num){

			ranged_num = (rand() % (max - min + 1)) + min;

			double r = absol((double)output[i] - (double)expected[i]) / 255.0;			
			double g = absol((double)output[i+1] - (double)expected[i+1]) / 255.0;			
			double b = absol((double)output[i+2] - (double)expected[i+2]) / 255.0;			
			printf("Percent error at i: %d r: %.2f g: %.2f b: %.2f\n", i, r, g, b);
			printf("r out: %hhu expected: %hhu \n", output[i], expected[i]);
			printf("g out: %hhu expected: %hhu \n", output[i+1], expected[i+1]);
			printf("b out: %hhu expected: %hhu \n", output[i+2], expected[i+2]);
		}
	}

	free(output);
	free(input_errors);
	free(output_errors);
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
	double sum;
	int weightIndex;
	float out;

// --- input -> hidden layer ---------------

	for (j = 0; j < NUM_NEURONS; j ++)								// walk through all the destination neurons
	{
		sum = 0;
		weightIndex = j * NUM_PIXELS;
		for (i = 0; i < NUM_PIXELS; i ++)
		{
			// Matrix multiplication
			sum += (double)input[index+i] / 255.0 * input_weights[weightIndex + i];
		}
		if (FUNC == 0)
			hiddenLayer[j] = Lin_func(sum);							// linear filtering

		else
			hiddenLayer[j] = Sig_func(sum);							// sigmoid filtering
	}

// --- hidden -> output --------------------

	for (i = 0; i < NUM_PIXELS; i ++)								// walk through destination RGB nodes
	{
		sum = 0;
		weightIndex = i * NUM_NEURONS;

		for (j = 0; j < NUM_NEURONS; j ++)							// walk through hidden layer
		{
			// matrix multiplication
			sum += hiddenLayer[j] * output_weights[weightIndex + j];
		}

		if (FUNC == 0)
			out = Lin_func(sum);									// linear filtering

		else
			out = Sig_func(sum);									// sigmoid filtering

		// scale range from (0-10) to (0-255)
		output[i] = (unsigned char)(out * 255);
	}
}

void findErrors(float *input_weights,
				float *hiddenLayer,
				float *output_weights,
				unsigned char *output,
				unsigned char *expected,
				int index,
				float *input_errors,
				float *output_errors)
{
// --- error of output ---------------------
	int i;
	double totalError = 0;
	for (i = 0; i < NUM_PIXELS; i ++){
		// normalize to range (0 - 1)
		int p = index * NUM_PIXELS + i; 
		float out = (float)output[p]/255.0;
		float exp = (float)expected[p]/255.0;

		output_errors[i] = (exp - out) * (exp - out) / 2;
		totalError += output_errors[i];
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

void backPropagation(unsigned char *input,
					float *input_weights,
					float *hiddenLayer,
					float *output_weights,
					float *input_errors,
					float *output_errors)
{
// --- wts change at output layer ----------

	int		i,j;
	int weightIndex;
	
	//printf("output layer \n");
	for (j = 0; j < NUM_PIXELS; j ++) {
		weightIndex = j * NUM_NEURONS;
		for (i = 0; i < NUM_NEURONS; i ++) {
			output_weights[weightIndex + i] += hiddenLayer[i] * output_errors[j] * LEARNING_RATE;		// dm[i][j] += y[i] * E4[j] * rt;
		}
	}
	
// --- wt change at hidden layer -----------
	//printf("hidden layer \n");
	for (i = 0; i < NUM_NEURONS; i ++){
		weightIndex = i * NUM_PIXELS;
		for (j = 0; j < NUM_PIXELS; j ++) {
			float in = (float)input[j]/255.0;
			input_weights[weightIndex+j] += in * input_errors[i] * LEARNING_RATE;			// dm2[i][j] += x[i] * E3[j] * rt;
		}
	}
}

float absol(double value)
{
	if (value >= 0)												// when (+) or zero
		return value;

	else															
		return (0.0 - value);									// return (+) when (-) 
}

float Lin_func(double out)
{
	if (out > 1)												// upper bound. clip
		return 1;

	else if (out < 0)											// lower bound. clip
		return 0;
	
	else
		return out;												// linear function
}

float Sig_func(double out)
{
	double e = 2.718281828; 									// natural log value
	out = 1 / (1 + (float)pow(e, out));							// sigmoid function			
	return out;
}
