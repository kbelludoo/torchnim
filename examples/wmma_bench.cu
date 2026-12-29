// Protótipo WMMA (tensor cores FP16) medido na Tesla T4 do Kaggle:
// matmul 1024x1024 em 0,502 ms = 4.276,9 GFLOPS, contra 279-439 do
// matmul CUDA atual do torchnim. Tile de 64x64 por warp via 4x4
// fragmentos 16x16x16, acumulador float32. Entradas half row-major,
// dimensões múltiplas de 64. Próxima fatia: integrar no megakernel.
// Compilar: nvcc -O3 -arch=sm_75 -o wmma_bench wmma_bench.cu
#include <mma.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
using namespace nvcuda;

__global__ void wmmaKernel(const half* A, const half* B, float* C,
                           int M, int N, int K) {
  int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int warpN = blockIdx.y;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][4];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      wmma::fill_fragment(acc[i][j], 0.0f);
  for (int k = 0; k < K; k += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[4];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[4];
    for (int i = 0; i < 4; i++)
      wmma::load_matrix_sync(a[i], A + (warpM * 64 + i * 16) * K + k, K);
    for (int j = 0; j < 4; j++)
      wmma::load_matrix_sync(b[j], B + k * N + warpN * 64 + j * 16, N);
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
  }
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      wmma::store_matrix_sync(
          C + (warpM * 64 + i * 16) * N + warpN * 64 + j * 16,
          acc[i][j], N, wmma::mem_row_major);
}

int main() {
  int M = 1024, N = 1024, K = 1024;
  half *dA, *dB;
  float* dC;
  cudaMalloc(&dA, M * K * 2);
  cudaMalloc(&dB, K * N * 2);
  cudaMalloc(&dC, M * N * 4);
  half* h = (half*)malloc(M * K * 2);
  for (int i = 0; i < M * K; i++) h[i] = __float2half(0.01f * (i % 13));
  cudaMemcpy(dA, h, M * K * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, h, K * N * 2, cudaMemcpyHostToDevice);
  dim3 grid(M / 64 / 4, N / 64);
  int threads = 128;
  wmmaKernel<<<grid, threads>>>(dA, dB, dC, M, N, K);
  cudaDeviceSynchronize();
  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);
  float best = 1e9;
  for (int r = 0; r < 20; r++) {
    cudaEventRecord(s);
    wmmaKernel<<<grid, threads>>>(dA, dB, dC, M, N, K);
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms;
    cudaEventElapsedTime(&ms, s, e);
    if (ms < best) best = ms;
  }
  float c0;
  cudaMemcpy(&c0, dC, 4, cudaMemcpyDeviceToHost);
  printf("WMMA 1024: %.3f ms %.1f GFLOPS c0=%f err=%s\n", best,
         2.0 * M * N * K / best / 1e6, c0,
         cudaGetErrorString(cudaGetLastError()));
}
