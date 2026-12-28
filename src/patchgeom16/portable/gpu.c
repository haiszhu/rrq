// Where no GPU is built in: the names of apple_metal/launch.m and linux_cuda/launch.cu, which decline.
#include <stdint.h>

void pg_gpu_reserve(double bytes, int64_t *address) { (void)bytes; *address = 0; }
int pg_gpu_wait(void) { return -3; }
void pg_gpu_free(void) {}
int pg8_gpu_interpolate_r32(void) { return -3; }
int pg8_gpu_route_r32(void) { return -3; }
