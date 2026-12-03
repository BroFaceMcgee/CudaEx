#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <cuda_runtime.h>
#include "support.h"
#include "color_converter.cuh"
#include "icc_parser.hpp"

// Store all ICC profile data in a single managed allocation
struct ProfileData
{
    float h_XYZ_matrix[9];
    float h_red_TRC_lut[256];
    float h_green_TRC_lut[256];
    float h_blue_TRC_lut[256];

    float h_inverse_XYZ_matrix[9];
    float h_red_inverse_TRC_lut[INVERSE_TRC_SIZE];
    float h_green_inverse_TRC_lut[INVERSE_TRC_SIZE];
    float h_blue_inverse_TRC_lut[INVERSE_TRC_SIZE];
};

// Store destination CMYK data in a separate managed allocation
struct CMYKProfileData
{
    float h_l_b_curve[B_CURVE_SIZE];
    float h_a_b_curve[B_CURVE_SIZE];
    float h_b_b_curve[B_CURVE_SIZE];
    float h_cmyk_lut[CLUT_NODE_COUNT * CLUT_CHANNELS];
    float h_cyan_a_curve[A_CURVE_SIZE];
    float h_magenta_a_curve[A_CURVE_SIZE];
    float h_yellow_a_curve[A_CURVE_SIZE];
    float h_black_a_curve[A_CURVE_SIZE];
};

int main (int argc, char *argv[])
{
    Timer timer;
    cudaError_t cuda_ret;

    if(argc != 4)
    {
        printf("Usage: %s <input.bmp> <source.icc> <destination.icc>\n",
               argv[0]);
        return 1;
    }
    /*
    Example Command Line
    This is just for copy paste ease

    ./unified ../input_images/snail.bmp ../icc_profiles/sRGB-elle-V4-srgbtrc.icc ../icc_profiles/sRGB-v4.icc
    */

    // Initialize host variables ----------------------------------------------
    printf("\nSetting up the problem..."); fflush(stdout);
    startTime(&timer);

    // Read input image information
    int width = 0, height = 0, rowSize = 0;
    unsigned char *image;

    readBmpInfo(&width, &height, &rowSize, argv[1]);

    if(width <= 0 || height == 0 || height == INT_MIN ||
       rowSize <= 0 || (size_t)rowSize < (size_t)width * 3)
    {
        fprintf(stderr, "Invalid BMP dimensions or row size\n");
        return 1;
    }

    size_t image_size = (size_t)abs(height) * rowSize;

    // The existing readBmp interface uses an integer image size
    if(image_size > INT_MAX)
    {
        fprintf(stderr, "Image too large for readBmp\n");
        return 1;
    }

    // Allocate managed host image
    cuda_ret = cudaMallocManaged((void**)&image, image_size);
    if(cuda_ret != cudaSuccess)
    {
        fprintf(stderr, "Managed allocation failed image: %s\n",
                cudaGetErrorString(cuda_ret));
        return 1;
    }

    readBmp(image, (int)image_size, argv[1]);

    // Allocate managed host matrices and TRC LUTs
    ProfileData *profile;

    cuda_ret = cudaMallocManaged((void**)&profile, sizeof(ProfileData));
    if(cuda_ret != cudaSuccess)
    {
        fprintf(stderr, "Managed allocation failed profile: %s\n",
                cudaGetErrorString(cuda_ret));
        cudaFree(image);
        return 1;
    }

    // Read source RGB profile
    if(!readSRGBProfile(
        argv[2],
        profile->h_XYZ_matrix,
        profile->h_red_TRC_lut,
        profile->h_green_TRC_lut,
        profile->h_blue_TRC_lut
    ))
    {
        cudaFree(profile);
        cudaFree(image);
        return 1;
    }

    // Determine destination color space
    cmsHPROFILE destination_profile = cmsOpenProfileFromFile(argv[3], "r");

    if(destination_profile == NULL)
    {
        fprintf(stderr, "Unable to open destination ICC profile\n");
        cudaFree(profile);
        cudaFree(image);
        return 1;
    }

    cmsColorSpaceSignature destination_space = cmsGetColorSpace(destination_profile);
    cmsCloseProfile(destination_profile);

    if(destination_space != cmsSigRgbData && destination_space != cmsSigCmykData)
    {
        fprintf(stderr, "Destination ICC profile must be RGB or CMYK\n");
        cudaFree(profile);
        cudaFree(image);
        return 1;
    }

    unsigned char *output_image = NULL;

    // RGB to RGB conversion --------------------------------------------------
    if(destination_space == cmsSigRgbData)
    {
        // Read destination RGB profile
        if(!readRGBOutputProfile(
            argv[3],
            profile->h_inverse_XYZ_matrix,
            profile->h_red_inverse_TRC_lut,
            profile->h_green_inverse_TRC_lut,
            profile->h_blue_inverse_TRC_lut
        ))
        {
            cudaFree(profile);
            cudaFree(image);
            return 1;
        }

        // Allocate a separate managed RGB output image
        cuda_ret = cudaMallocManaged((void**)&output_image, image_size);
        if(cuda_ret != cudaSuccess)
        {
            fprintf(stderr, "Managed allocation failed RGB output image: %s\n",
                    cudaGetErrorString(cuda_ret));
            cudaFree(profile);
            cudaFree(image);
            return 1;
        }

        stopTime(&timer);
        printf("Host setup: %f s\n", elapsedTime(timer));
        printf("Image dimensions: %d x %d\n", width, abs(height));

        // Perform GPU color conversion -------------------------------------------
        printf("Launching RGB to RGB conversion...\n"); fflush(stdout);
        startTime(&timer);

        convertRGBToRGB(
            image,
            output_image,
            width,
            height,
            rowSize,
            profile->h_XYZ_matrix,
            profile->h_inverse_XYZ_matrix,
            profile->h_red_TRC_lut,
            profile->h_green_TRC_lut,
            profile->h_blue_TRC_lut,
            profile->h_red_inverse_TRC_lut,
            profile->h_green_inverse_TRC_lut,
            profile->h_blue_inverse_TRC_lut
        );

        stopTime(&timer);
        printf("Total GPU conversion: %f s\n", elapsedTime(timer));
    }

    // RGB to CMYK conversion -------------------------------------------------
    else
    {
        // Allocate managed destination CMYK profile data
        CMYKProfileData *cmyk_profile;

        cuda_ret = cudaMallocManaged((void**)&cmyk_profile, sizeof(CMYKProfileData));
        if(cuda_ret != cudaSuccess)
        {
            fprintf(stderr, "Managed allocation failed CMYK profile: %s\n",
                    cudaGetErrorString(cuda_ret));
            cudaFree(profile);
            cudaFree(image);
            return 1;
        }

        if(!readCMYKOutputProfile(
            argv[3],
            cmyk_profile->h_l_b_curve,
            cmyk_profile->h_a_b_curve,
            cmyk_profile->h_b_b_curve,
            cmyk_profile->h_cmyk_lut,
            cmyk_profile->h_cyan_a_curve,
            cmyk_profile->h_magenta_a_curve,
            cmyk_profile->h_yellow_a_curve,
            cmyk_profile->h_black_a_curve
        ))
        {
            cudaFree(cmyk_profile);
            cudaFree(profile);
            cudaFree(image);
            return 1;
        }

        // CMYK output contains four bytes per pixel, with no BMP padding
        if((size_t)width > SIZE_MAX / 4 / (size_t)abs(height))
        {
            fprintf(stderr, "CMYK image is too large\n");
            cudaFree(cmyk_profile);
            cudaFree(profile);
            cudaFree(image);
            return 1;
        }

        size_t output_size = (size_t)width * abs(height) * 4;

        // Allocate managed host CMYK output image
        cuda_ret = cudaMallocManaged((void**)&output_image, output_size);
        if(cuda_ret != cudaSuccess)
        {
            fprintf(stderr, "Managed allocation failed CMYK output image: %s\n",
                    cudaGetErrorString(cuda_ret));
            cudaFree(cmyk_profile);
            cudaFree(profile);
            cudaFree(image);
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
            profile->h_XYZ_matrix,
            profile->h_red_TRC_lut,
            profile->h_green_TRC_lut,
            profile->h_blue_TRC_lut,
            cmyk_profile->h_l_b_curve,
            cmyk_profile->h_a_b_curve,
            cmyk_profile->h_b_b_curve,
            cmyk_profile->h_cmyk_lut,
            cmyk_profile->h_cyan_a_curve,
            cmyk_profile->h_magenta_a_curve,
            cmyk_profile->h_yellow_a_curve,
            cmyk_profile->h_black_a_curve
        );

        stopTime(&timer);
        printf("Total GPU conversion: %f s\n", elapsedTime(timer));

        cudaFree(cmyk_profile);
    }

    // Write output image -----------------------------------------------------
    // CPU access to managed output may trigger migration back to host.
    if(destination_space == cmsSigRgbData)
    {
        printf("Writing output image..."); fflush(stdout);
        startTime(&timer);

        char output_file[] = "../output_images/unified_processed.bmp";
        writeBmp(output_file, output_image, width, height, rowSize);

        stopTime(&timer);
        printf("%f s\n", elapsedTime(timer));
    }
    else
    {
        char output_file[] = "../output_images/unified_processed.tiff";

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
    cudaFree(output_image);

    cudaFree(profile);
    cudaFree(image);

    return 0;
}
