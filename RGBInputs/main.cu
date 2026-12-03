#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include "support.h"
#include "color_converter.cuh"
#include "icc_parser.hpp"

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

    ./rgb ../input_images/snail.bmp ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/sRGB-v4.icc
    */

    // Initialize host variables ----------------------------------------------
    printf("\nSetting up the problem..."); fflush(stdout);
    startTime(&timer);

    // Read input image
    int width, height, rowSize;
    unsigned char *image = readBmp(&width, &height, &rowSize, argv[1]);

    if(image == NULL)
        return 1;

    if(width <= 0 || height == 0 || height == INT_MIN || rowSize <= 0 ||
       (size_t)rowSize < (size_t)width * 3)
    {
        fprintf(stderr, "Invalid BMP dimensions or row size\n");
        free(image);
        return 1;
    }

    // Source RGB profile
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
    {
        free(image);
        return 1;
    }

    // Determine destination color space
    cmsHPROFILE destination_profile = cmsOpenProfileFromFile(argv[3], "r");

    if(destination_profile == NULL)
    {
        fprintf(stderr, "Unable to open destination ICC profile\n");
        free(image);
        return 1;
    }

    cmsColorSpaceSignature destination_space = cmsGetColorSpace(destination_profile);
    cmsCloseProfile(destination_profile);

    if(destination_space != cmsSigRgbData && destination_space != cmsSigCmykData)
    {
        fprintf(stderr, "Destination ICC profile must be RGB or CMYK\n");
        free(image);
        return 1;
    }

    unsigned char *output_image = image;

    // RGB to RGB conversion --------------------------------------------------
    if(destination_space == cmsSigRgbData)
    {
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
        {
            free(image);
            return 1;
        }

        stopTime(&timer);
        printf("Host setup: %f s\n", elapsedTime(timer));
        printf("Image dimensions: %d x %d\n", width, abs(height));

        // Perform GPU color conversion ---------------------------------------
        printf("Launching RGB to RGB conversion...\n"); fflush(stdout);
        startTime(&timer);

        convertRGBToRGB(
            image,
            output_image,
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
        printf("Total GPU conversion: %f s\n", elapsedTime(timer));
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
            free(image);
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
            free(image);
            return 1;
        }

        // CMYK output contains four bytes per pixel, with no BMP padding
        if((size_t)width > SIZE_MAX / 4 / (size_t)abs(height))
        {
            fprintf(stderr, "CMYK image is too large\n");
            free(h_cmyk_lut);
            free(image);
            return 1;
        }

        size_t output_size = (size_t)width * abs(height) * 4;
        output_image = (unsigned char*)malloc(output_size);

        if(output_image == NULL)
        {
            fprintf(stderr, "Unable to allocate CMYK output image\n");
            free(h_cmyk_lut);
            free(image);
            return 1;
        }

        stopTime(&timer);
        printf("Host setup: %f s\n", elapsedTime(timer));
        printf("Image dimensions: %d x %d\n", width, abs(height));

        // Perform GPU color conversion ---------------------------------------
        printf("Launching RGB to CMYK conversion...\n"); fflush(stdout);
        startTime(&timer);

        convertRGBToCMYK(
            image,
            output_image,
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
        printf("Total GPU conversion: %f s\n", elapsedTime(timer));

        free(h_cmyk_lut);
    }

    // Write output image -----------------------------------------------------
    if(destination_space == cmsSigRgbData)
    {
        printf("Writing output image..."); fflush(stdout);
        startTime(&timer);

        char output_file[] = "../output_images/standard_processed.bmp";
        writeBmp(output_file, output_image, width, height, rowSize);

        stopTime(&timer);
        printf("%f s\n", elapsedTime(timer));
    }
    else
    {
        char output_file[] = "../output_images/standard_processed.tiff";

        // TODO: Write CMYK output to a TIFF file here.
        // output_image contains interleaved 8-bit C, M, Y, K channels.
        // Each row contains width * 4 bytes (no padding).
        // Image height is abs(height), and rows retain the input buffer order.
        // If readBmp preserves BMP file order, positive height is bottom-up.
        // Use the appropriate TIFF orientation or reverse rows if necessary.
        // Embed the destination ICC profile (argv[3]) when writing the TIFF.

        printf("CMYK conversion complete. TIFF writing not implemented: %s\n",
               output_file);
    }

    // Free memory ------------------------------------------------------------
    if(output_image != image)
        free(output_image);

    free(image);

    return 0;
}
