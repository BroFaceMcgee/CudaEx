#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include "support.h"
#include "color_converter.cuh"
#include "icc_parser.hpp"

/*
 * https://www.coddykit.com/courses/learn_cuda/the-double-buffering-pipeline-12275510
 */

// File-based wrapper for the double-buffering implementation in kernel.cu.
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
);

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
    float lab_scale = 1.0f
);

int main (int argc, char *argv[])
{
    Timer timer;

    if(argc != 4)
    {
        printf("Usage: %s <input.bmp> <source.icc> <destination.icc>\n",
               argv[0]);
        return 1;
    }
    /*
    Example Command Line
    This is just for copy paste ease

    ./doublebuf ../input_images/snail.bmp ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/sRGB-v4.icc
    */

    // Initialize host variables ----------------------------------------------
    printf("\nSetting up the problem..."); fflush(stdout);
    startTime(&timer);

    int width = 0, height = 0, rowSize = 0, dataOffset = 0;
    readBmpInfo(&width, &height, &rowSize, &dataOffset, argv[1]);

    if(width <= 0 || height == 0 || height == INT_MIN || rowSize <= 0 ||
       (size_t)rowSize < (size_t)width * 3 || dataOffset < 0)
    {
        fprintf(stderr, "Invalid BMP dimensions, row size or data offset\n");
        return 1;
    }

    // The existing chunk reader uses an integer file offset.
    size_t image_size = (size_t)abs(height) * rowSize;
    if(image_size > (size_t)(INT_MAX - dataOffset))
    {
        fprintf(stderr, "Image too large for integer file offsets\n");
        return 1;
    }

    // Source RGB profile (ordinary host memory)
    float h_XYZ_matrix[9];
    float h_red_TRC_lut[256];
    float h_green_TRC_lut[256];
    float h_blue_TRC_lut[256];

    if(!readSRGBProfile(
        argv[2],
        h_XYZ_matrix,
        h_red_TRC_lut,
        h_green_TRC_lut,
        h_blue_TRC_lut
    ))
        return 1;

    // Determine destination color space
    cmsHPROFILE destination_profile = cmsOpenProfileFromFile(argv[3], "r");

    if(destination_profile == NULL)
    {
        fprintf(stderr, "Unable to open destination ICC profile\n");
        return 1;
    }

    cmsColorSpaceSignature destination_space = cmsGetColorSpace(destination_profile);
    cmsCloseProfile(destination_profile);

    if(destination_space != cmsSigRgbData && destination_space != cmsSigCmykData)
    {
        fprintf(stderr, "Destination ICC profile must be RGB or CMYK\n");
        return 1;
    }

    // RGB to RGB conversion --------------------------------------------------
    if(destination_space == cmsSigRgbData)
    {
        // Destination RGB profile (ordinary host memory)
        float h_inverse_XYZ_matrix[9];
        float h_red_inverse_TRC_lut[INVERSE_TRC_SIZE];
        float h_green_inverse_TRC_lut[INVERSE_TRC_SIZE];
        float h_blue_inverse_TRC_lut[INVERSE_TRC_SIZE];

        if(!readRGBOutputProfile(
            argv[3],
            h_inverse_XYZ_matrix,
            h_red_inverse_TRC_lut,
            h_green_inverse_TRC_lut,
            h_blue_inverse_TRC_lut
        ))
            return 1;

        char output_file[] = "../output_images/double_buffering_processed.bmp";
        writeBmpInfo(output_file, width, height, rowSize);

        stopTime(&timer);
        printf("Host setup: %f s\n", elapsedTime(timer));
        printf("Image dimensions: %d x %d\n", width, abs(height));

        // Perform GPU color conversion -------------------------------------------
        printf("Launching double-buffered color conversion...\n"); fflush(stdout);
        startTime(&timer);

        convertRGBToRGBDoubleBuffered(
            argv[1],
            output_file,
            dataOffset,
            width,
            height,
            rowSize,
            h_XYZ_matrix,
            h_inverse_XYZ_matrix,
            h_red_TRC_lut,
            h_green_TRC_lut,
            h_blue_TRC_lut,
            h_red_inverse_TRC_lut,
            h_green_inverse_TRC_lut,
            h_blue_inverse_TRC_lut
        );

        stopTime(&timer);
        printf("Total double-buffered pipeline (including chunk I/O): %f s\n",
               elapsedTime(timer));
    }
    // RGB to CMYK conversion -------------------------------------------------
    else
    {
        // Destination CMYK profile
        float h_l_b_curve[B_CURVE_SIZE];
        float h_a_b_curve[B_CURVE_SIZE];
        float h_b_b_curve[B_CURVE_SIZE];

        float *h_cmyk_lut = (float*)malloc(
            CLUT_NODE_COUNT * CLUT_CHANNELS * sizeof(float)
        );

        float h_cyan_a_curve[A_CURVE_SIZE];
        float h_magenta_a_curve[A_CURVE_SIZE];
        float h_yellow_a_curve[A_CURVE_SIZE];
        float h_black_a_curve[A_CURVE_SIZE];

        if(h_cmyk_lut == NULL)
        {
            fprintf(stderr, "Unable to allocate CMYK LUT\n");
            return 1;
        }

        if(!readCMYKOutputProfile(
            argv[3],
            h_l_b_curve,
            h_a_b_curve,
            h_b_b_curve,
            h_cmyk_lut,
            h_cyan_a_curve,
            h_magenta_a_curve,
            h_yellow_a_curve,
            h_black_a_curve
        ))
        {
            free(h_cmyk_lut);
            return 1;
        }

        // CMYK output contains four bytes per pixel, with no BMP padding
        if((size_t)width > SIZE_MAX / 4 / (size_t)abs(height))
        {
            fprintf(stderr, "CMYK image is too large\n");
            free(h_cmyk_lut);
            return 1;
        }

        size_t output_size = (size_t)width * abs(height) * 4;
        unsigned char *output_image = (unsigned char*)malloc(output_size);

        if(output_image == NULL)
        {
            fprintf(stderr, "Unable to allocate CMYK output image\n");
            free(h_cmyk_lut);
            return 1;
        }

        stopTime(&timer);
        printf("Host setup: %f s\n", elapsedTime(timer));
        printf("Image dimensions: %d x %d\n", width, abs(height));

        // Perform GPU color conversion ---------------------------------------
        printf("Launching double-buffered RGB to CMYK conversion...\n"); fflush(stdout);
        startTime(&timer);

        convertRGBToCMYKDoubleBuffered(
            argv[1],
            output_image,
            dataOffset,
            width,
            height,
            rowSize,
            h_XYZ_matrix,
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
        );

        stopTime(&timer);
        printf("Total double-buffered pipeline (including chunk I/O): %f s\n",
               elapsedTime(timer));

        free(h_cmyk_lut);

        char output_file[] = "../output_images/double_buffering_processed.tiff";

        // TODO: Write CMYK output to a TIFF file here.
        // output_image contains interleaved 8-bit C, M, Y, K channels.
        // Each row contains width * 4 bytes (no padding).
        // Image height is abs(height), and rows retain the input buffer order.
        // If readBmp preserves BMP file order, positive height is bottom-up.
        // Use the appropriate TIFF orientation or reverse rows if necessary.
        // Embed the destination ICC profile (argv[3]) when writing the TIFF.

        printf("CMYK conversion complete. TIFF writing not implemented: %s\n",
               output_file);
        free(output_image);
    }

    return 0;
}
