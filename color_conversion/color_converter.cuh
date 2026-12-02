#ifndef COLOR_CONVERTER_CUH
#define COLOR_CONVERTER_CUH

#define BLOCK_SIZE 16

#include "icc_parser.hpp"

#include <stdint.h>

void convertRGBToRGB(
    uint8_t *h_input_image,
    uint8_t *h_output_image,
    uint32_t image_width,
    int32_t  image_height,
    uint32_t row_size,
    float   *h_XYZ_matrix,
    float   *h_inverse_XYZ_matrix,
    float   *h_red_TRC_lut,
    float   *h_green_TRC_lut,
    float   *h_blue_TRC_lut,
    float   *h_red_inverse_TRC_lut,
    float   *h_green_inverse_TRC_lut,
    float   *h_blue_inverse_TRC_lut
);

void convertRGBToCMYK(
    uint8_t *h_input_image,
    uint8_t *h_output_image,
    uint32_t image_width,
    int32_t  image_height,
    uint32_t row_size,
    float   *h_XYZ_matrix,
    float   *h_red_TRC_lut,
    float   *h_green_TRC_lut,
    float   *h_blue_TRC_lut,
    float   *h_l_b_curve,
    float   *h_a_b_curve,
    float   *h_b_b_curve,
    float   *h_cmyk_lut,
    float   *h_cyan_a_curve,
    float   *h_magenta_a_curve,
    float   *h_yellow_a_curve,
    float   *h_black_a_curve,
    float    lab_scale = 1.0f
);

#endif
