#include <inttypes.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <cufft.h>

_Static_assert(sizeof(cufftHandle) == sizeof(int), "FFT handle is expected to have same size as int on Haskell side");

#define CHECK_ERROR(c) if ((c) != CUFFT_SUCCESS) { printf("CUDA FFT call failed\n"); abort(); }
#define CHECK_INT(x) if (x > INT_MAX) { printf("FFT input is too large\n"); abort(); }

cufftHandle accelerate_ptx_fft_plan_many(int8_t is_double, int8_t sign, int64_t n1, int64_t n2) {
  CHECK_INT(n1);
  CHECK_INT(n2);

  cufftHandle handle;
  CHECK_ERROR(cufftPlan1d(
    &handle,
    (int) n2,
    is_double ? CUFFT_Z2Z : CUFFT_C2C,
    (int) n1
  ));

  return handle;
}

cufftHandle accelerate_ptx_fft_plan_dim2(int8_t is_double, int8_t sign, int64_t n1, int64_t n2) {
  CHECK_INT(n1);
  CHECK_INT(n2);

  cufftHandle handle;
  CHECK_ERROR(cufftPlan2d(
    &handle,
    (int) n1,
    (int) n2,
    is_double ? CUFFT_Z2Z : CUFFT_C2C
  ));

  return handle;
}

cufftHandle accelerate_ptx_fft_plan_dim3(int8_t is_double, int8_t sign, int64_t n1, int64_t n2, int64_t n3) {
  CHECK_INT(n1);
  CHECK_INT(n2);
  CHECK_INT(n3);

  cufftHandle handle;
  CHECK_ERROR(cufftPlan3d(
    &handle,
    (int) n1,
    (int) n2,
    (int) n3,
    is_double ? CUFFT_Z2Z : CUFFT_C2C
  ));

  return handle;
}

void accelerate_ptx_fft_exec_float(cudaStream_t stream, cufftHandle plan, cufftComplex *device_input, cufftComplex *device_output, int8_t sign) {
  cufftSetStream(plan, stream);
  CHECK_ERROR(cufftExecC2C(
    plan,
    device_input,
    device_output,
    sign == -1 ? CUFFT_FORWARD : CUFFT_INVERSE
  ));
}

void accelerate_ptx_fft_exec_double(cudaStream_t stream, cufftHandle plan, cufftDoubleComplex *device_input, cufftDoubleComplex *device_output, int8_t sign) {
  cufftSetStream(plan, stream);
  CHECK_ERROR(cufftExecZ2Z(
    plan,
    device_input,
    device_output,
    sign == -1 ? CUFFT_FORWARD : CUFFT_INVERSE
  ));
}

void accelerate_ptx_fft_plan_destroy(cufftHandle plan) {
  CHECK_ERROR(cufftDestroy(plan));
}
