#pragma once
// Resource IDs for embedded CUDA CUBINs (Blackwell SM 12.0 & Ada SM 8.9) and SHA-256 verified weights.
#define IDR_CUBIN_M_EXACT_SM120  101
#define IDR_CUBIN_M_FAST_SM120   102
#define IDR_CUBIN_K_FP8_SM120    103
#define IDR_CUBIN_M_EXACT_SM89   111
#define IDR_CUBIN_M_FAST_SM89    112
#define IDR_CUBIN_K_FP8_SM89     113

// Backward-compatible aliases for SM 12.0 resource IDs
#define IDR_CUBIN_M_EXACT        IDR_CUBIN_M_EXACT_SM120
#define IDR_CUBIN_M_FAST         IDR_CUBIN_M_FAST_SM120
#define IDR_CUBIN_K_FP8          IDR_CUBIN_K_FP8_SM120

#define IDR_WEIGHTS_M            201
#define IDR_WEIGHTS_K_QAT        202
