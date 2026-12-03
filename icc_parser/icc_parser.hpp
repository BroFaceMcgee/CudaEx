#ifndef ICC_PARSER_H
#define ICC_PARSER_H

#include <lcms2.h>

// Dimensions for your APTEC CMYK profile
#define B_CURVE_SIZE 256
#define A_CURVE_SIZE 4081
#define CLUT_GRID_SIZE 33
#define CLUT_CHANNELS 4
#define CLUT_NODE_COUNT (CLUT_GRID_SIZE * CLUT_GRID_SIZE * CLUT_GRID_SIZE)

// These structs are for holding necessary sRGB elements
// in the same variable
struct CIEXYZFull{
    cmsCIEXYZ *redXYZ;
    cmsCIEXYZ *greenXYZ;
    cmsCIEXYZ *blueXYZ;
};

struct TRCFull{
    cmsToneCurve *redCurve;
    cmsToneCurve *greenCurve;
    cmsToneCurve *blueCurve;
};

#define INVERSE_TRC_SIZE 4096

bool invertXYZMatrix(
    const float *matrix,
    float *inverse_matrix
);

void generateInverseTRCLut(
    const float *forward_lut,
    float *inverse_lut
);
// Reads an sRGB icc profile with transfer curves and
// a conversion matrix
bool readSRGBProfile(
    const char *ICCProfile,
    float *conversion_matrix,
    float *red_curve_lut,
    float *green_curve_lut,
    float *blue_curve_lut
);

bool readRGBOutputProfile(
    const char *ICCProfile,
    float *inverse_conversion_matrix,
    float *red_inverse_lut,
    float *green_inverse_lut,
    float *blue_inverse_lut
);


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
);

#endif