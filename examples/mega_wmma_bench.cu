// Bench isolado: matmul atual do megakernel (tile 64x64 half2,
// cópia exata de mega::matmul em src/torchnim/kernels.cu) vs
// variantes WMMA (tensor cores FP16, acumulador f32) nos shapes
// REAIS das fases do megakernel, com grid residente igual ao do
// launch cooperativo (occupancy x SMs) e grid-stride sobre tiles.
//
// Shapes: configs v1 (batch32 ctx128 embd128 L4, BT=4096) e maior
// (batch32 ctx256 embd256 L6, BT=8192), vocab 95 (teste) — todas
// as fases de matmul por camada (fwd/bwd) + logits, com a
// multiplicidade por step. Entradas/saídas float32 como no mega:
// a conversão f32->half acontece no staging p/ shared (não há
// cache half: ativações/pesos mudam a cada step). Erro vs
// referência float32 tiled na GPU (mesma semântica bias/accumulate).
//
// Variantes WMMA (bloco 256 threads = 8 warps, como no mega):
//   wmmaA: tile de bloco 64x128, warp 32x32 (2x2 fragmentos)
//   wmmaB: tile de bloco 128x128, warp 64x32 (4x2 fragmentos)
//   wmmaA-lb+splitK (só fases dW accumulate): K fatiado, epílogo
//     atomicAdd no gradiente (já zerado no início do step);
//     mede o teto do split-K — integração determinística usaria
//     parciais em scratch + redução, custo pequeno a mais.
//   *-lb: __launch_bounds__(256,2) p/ caber 2 blocos/SM (grid 80,
//     como o atual); sem isso os regs do WMMA derrubam p/ 1/SM.
//   ragged: tile 64x128 com staging/epílogo predicados p/ shapes
//     não alinhados (logits/dW_tok/dlnf, vocab 95).
//   hybrid (total): B-lb nas fases M=BT, A-lb+splitK nos dW,
//     ragged nos não alinhados.
// WMMA alinhado exige M%BM==0, N%BN==0, K%16==0 e ponteiros 16B.
//
// Build/run (T4): nvcc -O3 -arch=sm_75 examples/mega_wmma_bench.cu
//   -o mega_wmma_bench && ./mega_wmma_bench
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                        \
  do {                                                               \
    cudaError_t e_ = (x);                                            \
    if (e_ != cudaSuccess) {                                         \
      printf("CUDA ERRO %s:%d %s\n", __FILE__, __LINE__,             \
             cudaGetErrorString(e_));                                \
      exit(1);                                                       \
    }                                                                \
  } while (0)

// ---- cópia exata do matmul atual do megakernel (kernels.cu) ----
__device__ void megaMatmulCur(const float* A, const float* Bm, float* Cm,
                              int M, int K, int N, int transA, int transB,
                              int accumulate, const float* bias, int batch,
                              int aStride, int bStride, int cStride) {
  __shared__ __half As[64][20];
  __shared__ __half Bs[16][68];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid256 = ty * 16 + tx;
  const int tilesM = (M + 63) / 64;
  const int tilesN = (N + 63) / 64;
  const int totalTiles = batch * tilesM * tilesN;
  for (int tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
    int bt = tile / (tilesM * tilesN);
    int rem = tile % (tilesM * tilesN);
    int tm = rem / tilesN;
    int tn = rem % tilesN;
    const float* a = A + bt * aStride;
    const float* b = Bm + bt * bStride;
    float* c = Cm + bt * cStride;
    const bool aVec = !transA && (K & 3) == 0 &&
                      ((uintptr_t)a & 15) == 0;
    const bool bVec = !transB && (N & 3) == 0 &&
                      ((uintptr_t)b & 15) == 0;
    float acc[4][4] = {};
    for (int kt = 0; kt < (K + 15) / 16; kt++) {
      const int k0 = kt * 16;
      if (aVec) {
        int m = tid256 >> 2;
        int k4 = (tid256 & 3) * 4;
        int row = tm * 64 + m;
        int col = k0 + k4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row < M) {
          if (col + 3 < K) {
            v = *(const float4*)(a + row * K + col);
          } else {
            float* vp = (float*)&v;
            for (int j = 0; j < 4; j++)
              if (col + j < K) vp[j] = a[row * K + col + j];
          }
        }
        As[m][k4] = __float2half(v.x); As[m][k4+1] = __float2half(v.y);
        As[m][k4+2] = __float2half(v.z); As[m][k4+3] = __float2half(v.w);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int idx = tid256 + j * 256;
          int m, k;
          if (transA) { k = idx >> 6; m = idx & 63; }
          else { m = idx >> 4; k = idx & 15; }
          int row = tm * 64 + m;
          int col = k0 + k;
          As[m][k] = __float2half((row < M && col < K)
              ? (transA ? a[col * M + row] : a[row * K + col])
              : 0.0f);
        }
      }
      if (bVec) {
        int k = tid256 >> 4;
        int n4 = (tid256 & 15) * 4;
        int gk = k0 + k;
        int gn = tn * 64 + n4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gk < K) {
          if (gn + 3 < N) {
            v = *(const float4*)(b + gk * N + gn);
          } else {
            float* vp = (float*)&v;
            for (int j = 0; j < 4; j++)
              if (gn + j < N) vp[j] = b[gk * N + gn + j];
          }
        }
        Bs[k][n4] = __float2half(v.x); Bs[k][n4+1] = __float2half(v.y);
        Bs[k][n4+2] = __float2half(v.z); Bs[k][n4+3] = __float2half(v.w);
      } else {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int idx = tid256 + j * 256;
          int k, n;
          if (transB) { n = idx >> 4; k = idx & 15; }
          else { k = idx >> 6; n = idx & 63; }
          int gk = k0 + k;
          int gn = tn * 64 + n;
          Bs[k][n] = __float2half((gk < K && gn < N)
              ? (transB ? b[gn * K + gk] : b[gk * N + gn])
              : 0.0f);
        }
      }
      __syncthreads();
      #pragma unroll
      for (int k = 0; k < 16; k += 2) {
        __half2 ar[4], br[4];
        #pragma unroll
        for (int r = 0; r < 4; r++)
          ar[r] = __halves2half2(As[ty + r * 16][k], As[ty + r * 16][k + 1]);
        #pragma unroll
        for (int cc = 0; cc < 4; cc++)
          br[cc] = __halves2half2(Bs[k][tx + cc * 16], Bs[k + 1][tx + cc * 16]);
        #pragma unroll
        for (int r = 0; r < 4; r++)
          #pragma unroll
          for (int cc = 0; cc < 4; cc++) {
            __half2 prod = __hmul2(ar[r], br[cc]);
            acc[r][cc] += __half2float(prod.x) + __half2float(prod.y);
          }
      }
      __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; r++) {
      int row = tm * 64 + ty + r * 16;
      if (row >= M) continue;
      #pragma unroll
      for (int cc = 0; cc < 4; cc++) {
        int col = tn * 64 + tx + cc * 16;
        if (col >= N) continue;
        if (accumulate) c[row * N + col] += acc[r][cc];
        else c[row * N + col] =
            acc[r][cc] + (bias ? bias[col] : 0.0f);
      }
    }
    __syncthreads();
  }
}

// ---- WMMA: mesma semântica, staging f32->half em shared ----
// Pré-condições (dispatch): M%BM==0, N%BN==0, K%16==0, A/B/C 16B.
// splitK>1: só accumulate (atomicAdd); bias não combina.
template <int BM, int BN, int WM, int WN, bool RAGGED = false>
__device__ void megaMatmulWmma(const float* A, const float* Bm, float* Cm,
                               int M, int K, int N, int transA, int transB,
                               int accumulate, const float* bias,
                               int splitK) {
  using namespace nvcuda;
  // shared único de 16 KiB: staging As[BM][24]+Bs[16][BN+8] half
  // (<=10,5 KiB) OU epílogo epi[64][64] float, nunca ao mesmo tempo
  __shared__ __align__(16) unsigned char shmem[16384];
  __half (*As)[24] = reinterpret_cast<__half (*)[24]>(shmem);
  __half (*Bs)[BN + 8] =
      reinterpret_cast<__half (*)[BN + 8]>(shmem + BM * 24 * 2);
  float (*epi)[64] = reinterpret_cast<float (*)[64]>(shmem);
  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int warp = tid >> 5;
  const int warpsN = BN / WN;
  const int warpM = warp / warpsN;
  const int warpN = warp % warpsN;
  const int tilesM = RAGGED ? (M + BM - 1) / BM : M / BM;
  const int tilesN = RAGGED ? (N + BN - 1) / BN : N / BN;
  const int totalTiles = tilesM * tilesN * splitK;
  const int kChunks = RAGGED ? (K + 15) / 16 : K / 16;
  const int kPer = (kChunks + splitK - 1) / splitK;
  for (int tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
    const int split = tile / (tilesM * tilesN);
    const int rem = tile % (tilesM * tilesN);
    const int tm = rem / tilesN;
    const int tn = rem % tilesN;
    const int kStart = split * kPer * 16;
    const int kEnd = min(kChunks * 16, kStart + kPer * 16);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WM / 16][WN / 16];
    #pragma unroll
    for (int i = 0; i < WM / 16; i++)
      #pragma unroll
      for (int j = 0; j < WN / 16; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = kStart; k0 < kEnd; k0 += 16) {
      // staging A [BM][16]
      if (!transA) {
        for (int g = tid; g < BM * 4; g += 256) {
          int m = g >> 2, k4 = (g & 3) * 4;
          int row = tm * BM + m;
          if (!RAGGED || (K % 4 == 0 && row < M && k0 + k4 + 4 <= K)) {
            float4 v = *(const float4*)(A + row * K + k0 + k4);
            As[m][k4] = __float2half(v.x);
            As[m][k4 + 1] = __float2half(v.y);
            As[m][k4 + 2] = __float2half(v.z);
            As[m][k4 + 3] = __float2half(v.w);
          } else {
            for (int j = 0; j < 4; j++)
              As[m][k4 + j] = __float2half(
                  (row < M && k0 + k4 + j < K) ? A[row * K + k0 + k4 + j]
                                               : 0.0f);
          }
        }
      } else {
        for (int g = tid; g < 16 * (BM / 4); g += 256) {
          int kk = g / (BM / 4), m4 = (g % (BM / 4)) * 4;
          if (!RAGGED || (M % 4 == 0 && k0 + kk < K && tm * BM + m4 + 4 <= M)) {
            float4 v = *(const float4*)(A + (k0 + kk) * M + tm * BM + m4);
            As[m4][kk] = __float2half(v.x);
            As[m4 + 1][kk] = __float2half(v.y);
            As[m4 + 2][kk] = __float2half(v.z);
            As[m4 + 3][kk] = __float2half(v.w);
          } else {
            for (int j = 0; j < 4; j++)
              As[m4 + j][kk] = __float2half(
                  (k0 + kk < K && tm * BM + m4 + j < M)
                      ? A[(k0 + kk) * M + tm * BM + m4 + j]
                      : 0.0f);
          }
        }
      }
      // staging B [16][BN]
      if (!transB) {
        for (int g = tid; g < 16 * (BN / 4); g += 256) {
          int kk = g / (BN / 4), n4 = (g % (BN / 4)) * 4;
          if (!RAGGED || (N % 4 == 0 && k0 + kk < K && tn * BN + n4 + 4 <= N)) {
            float4 v = *(const float4*)(Bm + (k0 + kk) * N + tn * BN + n4);
            Bs[kk][n4] = __float2half(v.x);
            Bs[kk][n4 + 1] = __float2half(v.y);
            Bs[kk][n4 + 2] = __float2half(v.z);
            Bs[kk][n4 + 3] = __float2half(v.w);
          } else {
            for (int j = 0; j < 4; j++)
              Bs[kk][n4 + j] = __float2half(
                  (k0 + kk < K && tn * BN + n4 + j < N)
                      ? Bm[(k0 + kk) * N + tn * BN + n4 + j]
                      : 0.0f);
          }
        }
      } else {
        for (int g = tid; g < BN * 4; g += 256) {
          int n = g >> 2, k4 = (g & 3) * 4;
          int col = tn * BN + n;
          if (!RAGGED || (K % 4 == 0 && col < N && k0 + k4 + 4 <= K)) {
            float4 v = *(const float4*)(Bm + col * K + k0 + k4);
            Bs[k4][n] = __float2half(v.x);
            Bs[k4 + 1][n] = __float2half(v.y);
            Bs[k4 + 2][n] = __float2half(v.z);
            Bs[k4 + 3][n] = __float2half(v.w);
          } else {
            for (int j = 0; j < 4; j++)
              Bs[k4 + j][n] = __float2half(
                  (col < N && k0 + k4 + j < K) ? Bm[col * K + k0 + k4 + j]
                                               : 0.0f);
          }
        }
      }
      __syncthreads();
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>
          af[WM / 16];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major>
          bf[WN / 16];
      #pragma unroll
      for (int i = 0; i < WM / 16; i++)
        wmma::load_matrix_sync(af[i], &As[warpM * WM + i * 16][0], 24);
      #pragma unroll
      for (int j = 0; j < WN / 16; j++)
        wmma::load_matrix_sync(bf[j], &Bs[0][warpN * WN + j * 16],
                               BN + 8);
      #pragma unroll
      for (int i = 0; i < WM / 16; i++)
        #pragma unroll
        for (int j = 0; j < WN / 16; j++)
          wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
      __syncthreads();
    }
    if (!RAGGED && splitK == 1 && !accumulate && !bias) {
      #pragma unroll
      for (int i = 0; i < WM / 16; i++)
        #pragma unroll
        for (int j = 0; j < WN / 16; j++)
          wmma::store_matrix_sync(
              Cm + (tm * BM + warpM * WM + i * 16) * N + tn * BN +
                  warpN * WN + j * 16,
              acc[i][j], N, wmma::mem_row_major);
    } else {
      // epílogo via shared em chunks 64x64 (bias/accumulate/atomic)
      for (int rc = 0; rc < BM / 64; rc++) {
        for (int cc = 0; cc < BN / 64; cc++) {
          if ((warpM * WM) / 64 == rc && (warpN * WN) / 64 == cc) {
            #pragma unroll
            for (int i = 0; i < WM / 16; i++)
              #pragma unroll
              for (int j = 0; j < WN / 16; j++)
                wmma::store_matrix_sync(
                    &epi[(warpM * WM) % 64 + i * 16]
                           [(warpN * WN) % 64 + j * 16],
                    acc[i][j], 64, wmma::mem_row_major);
          }
          __syncthreads();
          for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            if (RAGGED && (tm * BM + rc * 64 + r >= M ||
                           tn * BN + cc * 64 + c >= N))
              continue;
            float v = epi[r][c];
            float* dst = Cm + (tm * BM + rc * 64 + r) * N + tn * BN +
                         cc * 64 + c;
            if (splitK > 1) atomicAdd(dst, v);
            else if (accumulate) *dst += v;
            else *dst = v + (bias ? bias[tn * BN + cc * 64 + c] : 0.0f);
          }
          __syncthreads();
        }
      }
    }
    __syncthreads();
  }
}

__global__ void curKernel(const float* A, const float* B, float* C, int M,
                          int K, int N, int tA, int tB, int acc,
                          const float* bias) {
  megaMatmulCur(A, B, C, M, K, N, tA, tB, acc, bias, 1, 0, 0, 0);
}
__global__ void wmmaAKernel(const float* A, const float* B, float* C, int M,
                            int K, int N, int tA, int tB, int acc,
                            const float* bias, int splitK) {
  megaMatmulWmma<64, 128, 32, 32>(A, B, C, M, K, N, tA, tB, acc, bias, splitK);
}
__global__ void wmmaBKernel(const float* A, const float* B, float* C, int M,
                            int K, int N, int tA, int tB, int acc,
                            const float* bias, int splitK) {
  megaMatmulWmma<128, 128, 64, 32>(A, B, C, M, K, N, tA, tB, acc, bias, splitK);
}
// launch_bounds(256,2): força <=128 regs p/ caber 2 blocos/SM
// (grid residente 80 na T4, como o matmul atual)
__global__ void __launch_bounds__(256, 2)
    wmmaALbKernel(const float* A, const float* B, float* C, int M, int K,
                  int N, int tA, int tB, int acc, const float* bias,
                  int splitK) {
  megaMatmulWmma<64, 128, 32, 32>(A, B, C, M, K, N, tA, tB, acc, bias, splitK);
}
__global__ void __launch_bounds__(256, 2)
    wmmaBLbKernel(const float* A, const float* B, float* C, int M, int K,
                  int N, int tA, int tB, int acc, const float* bias,
                  int splitK) {
  megaMatmulWmma<128, 128, 64, 32>(A, B, C, M, K, N, tA, tB, acc, bias, splitK);
}
__global__ void __launch_bounds__(256, 2)
    wmmaRaggedKernel(const float* A, const float* B, float* C, int M, int K,
                     int N, int tA, int tB, int acc, const float* bias,
                     int splitK) {
  megaMatmulWmma<64, 128, 32, 32, true>(A, B, C, M, K, N, tA, tB, acc, bias,
                                        splitK);
}

// referência float32 tiled (mesma semântica bias/accumulate)
__global__ void refKernel(const float* A, const float* B, float* C, int M,
                          int K, int N, int tA, int tB, int acc,
                          const float* bias) {
  __shared__ float As[16][16];
  __shared__ float Bs[16][16];
  int row = blockIdx.y * 16 + threadIdx.y;
  int col = blockIdx.x * 16 + threadIdx.x;
  float sum = 0.0f;
  for (int k0 = 0; k0 < K; k0 += 16) {
    int ka = k0 + threadIdx.x;
    As[threadIdx.y][threadIdx.x] =
        (row < M && ka < K) ? (tA ? A[ka * M + row] : A[row * K + ka]) : 0.0f;
    int kb = k0 + threadIdx.y;
    Bs[threadIdx.y][threadIdx.x] =
        (kb < K && col < N) ? (tB ? B[col * K + kb] : B[kb * N + col]) : 0.0f;
    __syncthreads();
    for (int k = 0; k < 16; k++) sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  if (row < M && col < N) {
    if (acc) C[row * N + col] += sum;
    else C[row * N + col] = sum + (bias ? bias[col] : 0.0f);
  }
}

struct Phase {
  const char* name;
  int M, K, N, tA, tB, acc, bias, mult;
  float sA, sB;
};

static unsigned lcgState;
static float rnd(float scale) {
  lcgState = lcgState * 1664525u + 1013904223u;
  float u = (float)((lcgState >> 8) & 0xFFFFFF) / 16777216.0f;
  return (2.0f * u - 1.0f) * scale;
}

struct Ctx {
  float *dA, *dB, *dC, *dBias;
  Phase ph;
  int variant;  // 0 cur, 1 wmmaA, 2 wmmaB, 3 wmmaA-lb, 4 wmmaB-lb, 5 ragged
  int splitK;
  int grid;
};

static void launch(const Ctx& c) {
  const Phase& p = c.ph;
  const float* bias = p.bias ? c.dBias : nullptr;
  if (c.variant == 0)
    curKernel<<<c.grid, dim3(16, 16)>>>(c.dA, c.dB, c.dC, p.M, p.K, p.N,
                                        p.tA, p.tB, p.acc, bias);
  else if (c.variant == 1)
    wmmaAKernel<<<c.grid, dim3(16, 16)>>>(c.dA, c.dB, c.dC, p.M, p.K, p.N,
                                          p.tA, p.tB, p.acc, bias, c.splitK);
  else if (c.variant == 2)
    wmmaBKernel<<<c.grid, dim3(16, 16)>>>(c.dA, c.dB, c.dC, p.M, p.K, p.N,
                                          p.tA, p.tB, p.acc, bias, c.splitK);
  else if (c.variant == 3)
    wmmaALbKernel<<<c.grid, dim3(16, 16)>>>(c.dA, c.dB, c.dC, p.M, p.K, p.N,
                                            p.tA, p.tB, p.acc, bias, c.splitK);
  else if (c.variant == 4)
    wmmaBLbKernel<<<c.grid, dim3(16, 16)>>>(c.dA, c.dB, c.dC, p.M, p.K, p.N,
                                            p.tA, p.tB, p.acc, bias, c.splitK);
  else
    wmmaRaggedKernel<<<c.grid, dim3(16, 16)>>>(c.dA, c.dB, c.dC, p.M, p.K,
                                               p.N, p.tA, p.tB, p.acc, bias,
                                               c.splitK);
}

int main() {
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s sm_%d%d SMs=%d\n", prop.name, prop.major, prop.minor,
         prop.multiProcessorCount);
  if (prop.major < 7) {
    printf("SEM tensor cores (sm<70): WMMA indisponivel nesta GPU\n");
    return 3;
  }
  // grid residente como no mega: occupancy x SMs, bloco 256
  const void* kernels[6] = {(const void*)curKernel, (const void*)wmmaAKernel,
                            (const void*)wmmaBKernel,
                            (const void*)wmmaALbKernel,
                            (const void*)wmmaBLbKernel,
                            (const void*)wmmaRaggedKernel};
  const char* vnames[6] = {"cur", "wmmaA", "wmmaB",
                           "wmmaA-lb", "wmmaB-lb", "ragged"};
  int grids[6];
  for (int v = 0; v < 6; v++) {
    int bpsm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, kernels[v], 256, 0));
    cudaFuncAttributes at;
    CK(cudaFuncGetAttributes(&at, kernels[v]));
    grids[v] = bpsm * prop.multiProcessorCount;
    printf("kernel %-9s regs=%d shared=%zuB blocos/SM=%d gridResidente=%d\n",
           vnames[v], at.numRegs, at.sharedSizeBytes, bpsm, grids[v]);
  }

  struct Cfg { const char* name; int BT, C, L, V; };
  Cfg cfgs[2] = {{"v1 BT4096 C128 L4", 4096, 128, 4, 95},
                 {"maior BT8192 C256 L6", 8192, 256, 6, 95}};
  for (auto cfg : cfgs) {
    int BT = cfg.BT, C = cfg.C, L = cfg.L, V = cfg.V;
    // fases por camada (mult=L) + logits (mult=1), ordem do mega
    Phase phases[] = {
        {"fwd_qkv",    BT, C, 3 * C, 0, 1, 0, 1, L, 1.0f, 0.1f},
        {"fwd_cproj",  BT, C, C,     0, 1, 0, 1, L, 1.0f, 0.1f},
        {"fwd_fc",     BT, C, 4 * C, 0, 1, 0, 1, L, 1.0f, 0.1f},
        {"fwd_proj",   BT, 4 * C, C, 0, 1, 0, 1, L, 1.0f, 0.1f},
        {"dW_proj",    C, BT, 4 * C, 1, 0, 1, 0, L, 0.01f, 1.0f},
        {"dmlp",       BT, C, 4 * C, 0, 0, 0, 0, L, 0.01f, 0.1f},
        {"dW_fc",      4 * C, BT, C, 1, 0, 1, 0, L, 0.01f, 1.0f},
        {"dln2",       BT, 4 * C, C, 0, 0, 0, 0, L, 0.01f, 0.1f},
        {"dW_cproj",   C, BT, C,     1, 0, 1, 0, L, 0.01f, 1.0f},
        {"dy",         BT, C, C,     0, 0, 0, 0, L, 0.01f, 0.1f},
        {"dW_qkv",     3 * C, BT, C, 1, 0, 1, 0, L, 0.01f, 1.0f},
        {"dln1",       BT, 3 * C, C, 0, 0, 0, 0, L, 0.01f, 0.1f},
        {"logits",     BT, C, V,     0, 1, 0, 0, 1, 1.0f, 0.1f},
        {"dW_tok",     V, BT, C,     1, 0, 1, 0, 1, 0.01f, 1.0f},
        {"dlnf",       BT, V, C,     0, 0, 0, 0, 1, 0.01f, 0.1f},
    };
    double totCur = 0, totA = 0, totB = 0, totASplit = 0, totAlb = 0,
           totBlb = 0, totHybrid = 0;
    printf("\n== config %s (vocab %d) ==\n", cfg.name, V);
    for (auto ph : phases) {
      size_t nA = (size_t)ph.M * ph.K, nB = (size_t)ph.K * ph.N,
             nC = (size_t)ph.M * ph.N;
      std::vector<float> hA(nA), hB(nB), hCinit(nC), hBias(ph.N), hRef(nC),
          hOut(nC);
      lcgState = 12345u + ph.M * 131u + ph.K * 17u + ph.N;
      for (auto& v : hA) v = rnd(ph.sA);
      for (auto& v : hB) v = rnd(ph.sB);
      for (auto& v : hCinit) v = ph.acc ? rnd(0.01f) : 999.0f;
      for (auto& v : hBias) v = rnd(0.1f);
      float *dA, *dB, *dC, *dBias;
      CK(cudaMalloc(&dA, nA * 4));
      CK(cudaMalloc(&dB, nB * 4));
      CK(cudaMalloc(&dC, nC * 4));
      CK(cudaMalloc(&dBias, ph.N * 4));
      CK(cudaMemcpy(dA, hA.data(), nA * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dB, hB.data(), nB * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dBias, hBias.data(), ph.N * 4, cudaMemcpyHostToDevice));
      // referência f32
      CK(cudaMemcpy(dC, hCinit.data(), nC * 4, cudaMemcpyHostToDevice));
      dim3 rgrid((ph.N + 15) / 16, (ph.M + 15) / 16);
      refKernel<<<rgrid, dim3(16, 16)>>>(dA, dB, dC, ph.M, ph.K, ph.N, ph.tA,
                                         ph.tB, ph.acc,
                                         ph.bias ? dBias : nullptr);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(hRef.data(), dC, nC * 4, cudaMemcpyDeviceToHost));
      double rmsRef = 0;
      for (float v : hRef) rmsRef += (double)v * v;
      rmsRef = sqrt(rmsRef / nC);

      bool okA = ph.M % 64 == 0 && ph.N % 128 == 0 && ph.K % 16 == 0;
      bool okB = ph.M % 128 == 0 && ph.N % 128 == 0 && ph.K % 16 == 0;
      struct Run { int variant, splitK; const char* label; };
      std::vector<Run> runs = {{0, 1, "cur"}};
      if (okA) runs.push_back({1, 1, "wmmaA"});
      if (okB) runs.push_back({2, 1, "wmmaB"});
      if (okA) runs.push_back({3, 1, "wmmaA-lb"});
      if (okB) runs.push_back({4, 1, "wmmaB-lb"});
      if (okA && ph.acc)
        for (int s : {4, 16, 64})
          if (s <= ph.K / 16) runs.push_back({3, s, "wmmaA-lb+splitK"});
      if (!okA) {
        runs.push_back({5, 1, "ragged"});
        if (ph.acc)
          for (int s : {4, 16, 64})
            if (s <= ph.K / 16) runs.push_back({5, s, "ragged+splitK"});
      }
      double msCur = 0, msA = -1, msB = -1, msSplit = -1, msAlb = -1,
             msBlb = -1, msRag = -1;
      long long mac = (long long)ph.M * ph.K * ph.N;
      int reps = (int)std::min(500LL, std::max(10LL, 4000000000LL / mac));
      for (auto run : runs) {
        Ctx ctx{dA, dB, dC, dBias, ph, run.variant, run.splitK,
                grids[run.variant]};
        // erro: 1 launch sobre C inicial conhecido
        CK(cudaMemcpy(dC, hCinit.data(), nC * 4, cudaMemcpyHostToDevice));
        launch(ctx);
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());
        CK(cudaMemcpy(hOut.data(), dC, nC * 4, cudaMemcpyDeviceToHost));
        double errMax = 0, errRms = 0;
        for (size_t i = 0; i < nC; i++) {
          double d = (double)hOut[i] - hRef[i];
          errMax = std::max(errMax, fabs(d));
          errRms += d * d;
        }
        errRms = sqrt(errRms / nC);
        // tempo: grid residente, reps launches (accumulate soma
        // sobre o mesmo C; valores ficam sãos nas escalas usadas)
        CK(cudaMemcpy(dC, hCinit.data(), nC * 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < 3; i++) launch(ctx);
        CK(cudaDeviceSynchronize());
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int i = 0; i < reps; i++) launch(ctx);
        cudaEventRecord(t1);
        CK(cudaDeviceSynchronize());
        float ms = 0;
        cudaEventElapsedTime(&ms, t0, t1);
        ms /= reps;
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
        int tiles = (run.variant == 0)
                        ? ((ph.M + 63) / 64) * ((ph.N + 63) / 64)
                        : ((ph.M + (run.variant == 2 || run.variant == 4
                                        ? 127
                                        : 63)) /
                           (run.variant == 2 || run.variant == 4 ? 128 : 64)) *
                              ((ph.N + 127) / 128) * run.splitK;
        printf("%-9s %5dx%-5dx%-5d tA%d tB%d acc%d bias%d x%-2d "
               "%-13s S=%-3d grid=%-4d tiles=%-5d %8.4f ms %8.0f GFLOPS "
               "errMax=%.2e errRmsRel=%.2e\n",
               ph.name, ph.M, ph.K, ph.N, ph.tA, ph.tB, ph.acc, ph.bias,
               ph.mult, run.label, run.splitK, ctx.grid, tiles, ms,
               2.0 * mac / 1e6 / ms, errMax,
               rmsRef > 0 ? errRms / rmsRef : 0.0);
        if (run.variant == 0) msCur = ms;
        else if (run.variant == 1) msA = ms;
        else if (run.variant == 2) msB = ms;
        else if (run.variant == 3 && run.splitK == 1) msAlb = ms;
        else if (run.variant == 4) msBlb = ms;
        else if (run.variant == 5) {
          if (msRag < 0 || ms < msRag) msRag = ms;
        } else if (msSplit < 0 || ms < msSplit) msSplit = ms;
      }
      totCur += ph.mult * msCur;
      totA += ph.mult * (msA >= 0 ? msA : msCur);
      totB += ph.mult * (msB >= 0 ? msB : msCur);
      totASplit += ph.mult * (msSplit >= 0 ? msSplit
                                           : (msA >= 0 ? msA : msCur));
      totAlb += ph.mult * (msAlb >= 0 ? msAlb : msCur);
      totBlb += ph.mult * (msBlb >= 0 ? msBlb : msCur);
      double msHybrid = msRag >= 0 ? msRag
                        : ph.acc   ? (msSplit >= 0 ? msSplit : msAlb)
                                   : (msBlb >= 0 ? msBlb : msAlb);
      totHybrid += ph.mult * (msHybrid >= 0 ? msHybrid : msCur);
      cudaFree(dA);
      cudaFree(dB);
      cudaFree(dC);
      cudaFree(dBias);
    }
    printf("SUMMARY %s matmulMsPorStep cur=%.3f wmmaA=%.3f wmmaB=%.3f "
           "wmmaA-lb=%.3f wmmaB-lb=%.3f A-lb+splitK=%.3f hybrid=%.3f "
           "speedupHybrid=%.2fx\n",
           cfg.name, totCur, totA, totB, totAlb, totBlb, totASplit,
           totHybrid, totCur / totHybrid);
  }
  return 0;
}
