#include "icc_parser.hpp"

#include <lcms2.h>
#include <cstdio>
#include <cstdint>
#include <string>
#include <math.h>

std::string signatureToString(uint32_t sig)
{
    char name[5];

    name[0] = (char)(sig >> 24);
    name[1] = (char)(sig >> 16);
    name[2] = (char)(sig >> 8);
    name[3] = (char)sig;
    name[4] = '\0';

    return std::string(name);
}
// Create a LUT for applying transfer curves
// on pixels
void computeTransferCurveLUT(
    cmsToneCurve *red_curve,
    cmsToneCurve *green_curve,
    cmsToneCurve *blue_curve,
    float* red_lut,
    float* green_lut,
    float* blue_lut
)
{
    for(int i = 0; i < 256; i++)
    {
        float input = i / 255.0f;

        red_lut  [i] = cmsEvalToneCurveFloat(red_curve, input);
        green_lut[i] = cmsEvalToneCurveFloat(green_curve, input);
        blue_lut [i] = cmsEvalToneCurveFloat(blue_curve, input);
    }
}

bool invertXYZMatrix(const float *m, float *inv)
{
    float det =
        m[0] * (m[4]*m[8] - m[5]*m[7]) -
        m[1] * (m[3]*m[8] - m[5]*m[6]) +
        m[2] * (m[3]*m[7] - m[4]*m[6]);

    if (fabsf(det) < 1e-12f)
        return false;

    float inv_det = 1.0f / det;

    inv[0] = (m[4]*m[8] - m[5]*m[7]) * inv_det;
    inv[1] = (m[2]*m[7] - m[1]*m[8]) * inv_det;
    inv[2] = (m[1]*m[5] - m[2]*m[4]) * inv_det;

    inv[3] = (m[5]*m[6] - m[3]*m[8]) * inv_det;
    inv[4] = (m[0]*m[8] - m[2]*m[6]) * inv_det;
    inv[5] = (m[2]*m[3] - m[0]*m[5]) * inv_det;

    inv[6] = (m[3]*m[7] - m[4]*m[6]) * inv_det;
    inv[7] = (m[1]*m[6] - m[0]*m[7]) * inv_det;
    inv[8] = (m[0]*m[4] - m[1]*m[3]) * inv_det;

    return true;
}

void generateInverseTRCLut(
    const float *forward_lut,
    float *inverse_lut
)
{
    for (int i = 0; i < INVERSE_TRC_SIZE; i++)
    {
        float linear = (float)i / (INVERSE_TRC_SIZE - 1);

        // Clamp values outside the LUT range
        if (linear <= forward_lut[0])
        {
            inverse_lut[i] = 0.0f;
            continue;
        }

        if (linear >= forward_lut[255])
        {
            inverse_lut[i] = 1.0f;
            continue;
        }

        // Binary search
        int low = 0;
        int high = 255;

        while (high - low > 1)
        {
            int mid = (low + high) / 2;

            if (forward_lut[mid] < linear)
                low = mid;
            else
                high = mid;
        }

        // Linear interpolation
        float difference = forward_lut[high] - forward_lut[low];

        float fraction = 0.0f;

        if (difference > 0.0f)
            fraction = (linear - forward_lut[low]) / difference;

        inverse_lut[i] = (low + fraction) / 255.0f;
    }
}

bool readSRGBProfile(
    const char *ICCProfile,
    float *conversion_matrix,
    float *red_curve_lut,
    float *green_curve_lut,
    float *blue_curve_lut
)
{

    cmsHPROFILE profileHandle = cmsOpenProfileFromFile(ICCProfile, "r");

    // Check if profile opened successfully
    if (profileHandle == nullptr)
    {
        printf("Error: Could not open ICC profile: %s\n", ICCProfile);
        return false;
    }

    // Get color spaces and check them
    cmsColorSpaceSignature dcs = cmsGetColorSpace(profileHandle);
    cmsColorSpaceSignature pcs = cmsGetPCS(profileHandle);

    if(dcs != cmsSigRgbData)
    {
        printf("Error: RGB ICC profile color space not RGB");
        cmsCloseProfile(profileHandle);
        return false;
    }
    if(pcs != cmsSigXYZData)
    {
        printf("Error: RGB ICC profile PCS not XYZ");
        cmsCloseProfile(profileHandle);
        return false;
    }

    // printf("Color space: %s\n",
    //    signatureToString(dcs).c_str());

    // printf("PCS: %s\n",
    //     signatureToString(pcs).c_str());

    cmsInt32Number tagCount = cmsGetTagCount(profileHandle);
    // printf("Tag Count: %d\n", tagCount);

    // Get conversion matrix
    cmsCIEXYZ *redXYZ   = (cmsCIEXYZ *) cmsReadTag(profileHandle, cmsSigRedColorantTag);
    cmsCIEXYZ *greenXYZ = (cmsCIEXYZ *) cmsReadTag(profileHandle, cmsSigGreenColorantTag);
    cmsCIEXYZ *blueXYZ  = (cmsCIEXYZ *) cmsReadTag(profileHandle, cmsSigBlueColorantTag);

    // if(redXYZ && greenXYZ && blueXYZ)
    // {
    //     printf("R: %f %f %f\n", redXYZ->X, redXYZ->Y, redXYZ->Z);
    //     printf("G: %f %f %f\n", greenXYZ->X, greenXYZ->Y, greenXYZ->Z);
    //     printf("B: %f %f %f\n", blueXYZ->X, blueXYZ->Y, blueXYZ->Z);
    // }
    // Get conversion curves
    cmsToneCurve *redCurve   = (cmsToneCurve *) cmsReadTag(profileHandle, cmsSigRedTRCTag);
    cmsToneCurve *greenCurve = (cmsToneCurve *) cmsReadTag(profileHandle, cmsSigGreenTRCTag);
    cmsToneCurve *blueCurve  = (cmsToneCurve *) cmsReadTag(profileHandle, cmsSigBlueTRCTag);

    if (!redXYZ || !greenXYZ || !blueXYZ ||
    !redCurve || !greenCurve || !blueCurve)
    {
        fprintf(stderr, "Missing required ICC tags\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    conversion_matrix[0] = (float)redXYZ->X;
    conversion_matrix[1] = (float)greenXYZ->X;
    conversion_matrix[2] = (float)blueXYZ->X;
    conversion_matrix[3] = (float)redXYZ->Y;
    conversion_matrix[4] = (float)greenXYZ->Y;
    conversion_matrix[5] = (float)blueXYZ->Y;
    conversion_matrix[6] = (float)redXYZ->Z;
    conversion_matrix[7] = (float)greenXYZ->Z;
    conversion_matrix[8] = (float)blueXYZ->Z;

    computeTransferCurveLUT(
        redCurve,
        greenCurve,
        blueCurve,
        red_curve_lut,
        green_curve_lut,
        blue_curve_lut
    );

    cmsCloseProfile(profileHandle);

    return true;
}

bool readRGBOutputProfile(
    const char *ICCProfile,
    float *inverse_conversion_matrix,
    float *red_inverse_lut,
    float *green_inverse_lut,
    float *blue_inverse_lut
)
{
    float conversion_matrix[9];
    float red_curve_lut[256];
    float green_curve_lut[256];
    float blue_curve_lut[256];

    if (!readSRGBProfile(
        ICCProfile,
        conversion_matrix,
        red_curve_lut,
        green_curve_lut,
        blue_curve_lut
    ))
        return false;

    if (!invertXYZMatrix(conversion_matrix, inverse_conversion_matrix))
    {
        fprintf(stderr, "Error: Unable to invert XYZ matrix\n");
        return false;
    }

    generateInverseTRCLut(red_curve_lut, red_inverse_lut);
    generateInverseTRCLut(green_curve_lut, green_inverse_lut);
    generateInverseTRCLut(blue_curve_lut, blue_inverse_lut);

    return true;
}

// Compute lookup tables for the B and A curves
bool computeCMYKCurveLUT(
    cmsStage *stage,
    float *curve_luts[],
    int channels,
    int lut_size
)
{
    // Create a pipeline containing only the curves
    cmsPipeline *pipeline = cmsPipelineAlloc(
        NULL, channels, channels
    );

    if (pipeline == NULL)
        return false;

    cmsStage *curve_stage = cmsStageDup(stage);

    if (curve_stage == NULL)
    {
        cmsPipelineFree(pipeline);
        return false;
    }

    if (!cmsPipelineInsertStage(
        pipeline, cmsAT_END, curve_stage))
    {
        cmsStageFree(curve_stage);
        cmsPipelineFree(pipeline);
        return false;
    }

    float input[4] = {0};
    float output[4] = {0};

    // Generate LUT values
    for (int i = 0; i < lut_size; i++)
    {
        float value = (float)i / (lut_size - 1);

        for (int c = 0; c < channels; c++)
            input[c] = value;

        // Evaluate each curve
        cmsPipelineEvalFloat(input, output, pipeline);

        for (int c = 0; c < channels; c++)
            curve_luts[c][i] = output[c];
    }

    cmsPipelineFree(pipeline);

    return true;
}

// Structure used when copying CLUT entries
struct CLUTReadData
{
    float *lut;
    int count;
};

// Copy the original 16-bit CLUT data into a float array
cmsInt32Number copyCLUTNode(
    const cmsUInt16Number input[],
    cmsUInt16Number output[],
    void *cargo
)
{
    CLUTReadData *data = (CLUTReadData *)cargo;

    if (data->count >= CLUT_NODE_COUNT)
        return 0;

    // Determine the 3D grid coordinates
    int l = ((int)input[0] * (CLUT_GRID_SIZE - 1)
             + 32767) / 65535;
    int a = ((int)input[1] * (CLUT_GRID_SIZE - 1)
             + 32767) / 65535;
    int b = ((int)input[2] * (CLUT_GRID_SIZE - 1)
             + 32767) / 65535;

    int index = ((l * CLUT_GRID_SIZE + a)
                * CLUT_GRID_SIZE + b) * CLUT_CHANNELS;

    // Store the four CMYK outputs
    for (int c = 0; c < CLUT_CHANNELS; c++)
    {
        data->lut[index + c] =
            (float)output[c] / 65535.0f;
    }

    data->count++;
    return 1;
}

bool readCMYKOutputProfile(
    const char *ICCProfile,
    float *h_l_b_curve,
    float *h_a_b_curve,
    float *h_b_b_curve,
    float *h_cmyk_lut,
    float *h_cyan_a_curve,
    float *h_magenta_a_curve,
    float *h_yellow_a_curve,
    float *h_black_a_curve
)
{
    cmsHPROFILE profileHandle =
        cmsOpenProfileFromFile(ICCProfile, "r");

    if (profileHandle == NULL)
    {
        printf("Error: Could not open ICC profile: %s\n",
               ICCProfile);
        return false;
    }

    // Check color spaces
    cmsColorSpaceSignature dcs =
        cmsGetColorSpace(profileHandle);

    cmsColorSpaceSignature pcs =
        cmsGetPCS(profileHandle);

    if (dcs != cmsSigCmykData)
    {
        printf("Error: ICC profile color space not CMYK\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    if (pcs != cmsSigLabData)
    {
        printf("Error: ICC profile PCS not Lab\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    printf("Color space: %s\n",
           signatureToString(dcs).c_str());

    printf("PCS: %s\n",
           signatureToString(pcs).c_str());

    // Read B2A1 (relative colorimetric)
    cmsPipeline *pipeline = (cmsPipeline *)cmsReadTag(
        profileHandle, cmsSigBToA1Tag
    );

    if (pipeline == NULL)
    {
        printf("Error: Missing B2A1 tag\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    // Check expected transformation structure
    if (cmsPipelineInputChannels(pipeline) != 3 ||
        cmsPipelineOutputChannels(pipeline) != 4 ||
        cmsPipelineStageCount(pipeline) != 3)
    {
        printf("Error: Unexpected B2A1 pipeline\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    // Get the three stages
    cmsStage *b_stage =
        cmsPipelineGetPtrToFirstStage(pipeline);

    cmsStage *clut_stage =
        cmsStageNext(b_stage);

    cmsStage *a_stage =
        cmsStageNext(clut_stage);

    if (cmsStageType(b_stage) != cmsSigCurveSetElemType ||
        cmsStageType(clut_stage) != cmsSigCLutElemType ||
        cmsStageType(a_stage) != cmsSigCurveSetElemType)
    {
        printf("Error: Unexpected B2A1 stage types\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    // Get B curves (3 channels)
    float *b_curves[3] = {
        h_l_b_curve,
        h_a_b_curve,
        h_b_b_curve
    };

    if (!computeCMYKCurveLUT(
        b_stage, b_curves, 3, B_CURVE_SIZE))
    {
        printf("Error: Could not read B curves\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    // Get 33 x 33 x 33 CLUT (4 output channels)
    CLUTReadData clut_data;
    clut_data.lut = h_cmyk_lut;
    clut_data.count = 0;

    if (!cmsStageSampleCLut16bit(
        clut_stage,
        copyCLUTNode,
        &clut_data,
        SAMPLER_INSPECT))
    {
        printf("Error: Could not read CLUT\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    if (clut_data.count != CLUT_NODE_COUNT)
    {
        printf("Error: Unexpected CLUT size\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    // Get A curves (4 channels)
    float *a_curves[4] = {
        h_cyan_a_curve,
        h_magenta_a_curve,
        h_yellow_a_curve,
        h_black_a_curve
    };

    if (!computeCMYKCurveLUT(
        a_stage, a_curves, 4, A_CURVE_SIZE))
    {
        printf("Error: Could not read A curves\n");
        cmsCloseProfile(profileHandle);
        return false;
    }

    cmsCloseProfile(profileHandle);

    printf("CMYK ICC profile loaded successfully\n");
    return true;
}
