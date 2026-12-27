// Kernels CUDA do spike do torchnim: saxpy + matmul ingênuo.
// Compilado com nvcc; o Nim chama os launchers via FFI (extern "C").
#include <cuda_runtime.h>

__global__ void saxpyKernel(float a, const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

__global__ void matmulKernel(const float* A, const float* B, float* C,
                             int M, int N, int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

extern "C" void tnSaxpy(float a, const float* x, float* y, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  saxpyKernel<<<blocks, threads>>>(a, x, y, n);
}

extern "C" void tnMatmul(const float* A, const float* B, float* C,
                         int M, int N, int K) {
  dim3 threads(16, 16);
  dim3 blocks((N + threads.x - 1) / threads.x,
              (M + threads.y - 1) / threads.y);
  matmulKernel<<<blocks, threads>>>(A, B, C, M, N, K);
}
