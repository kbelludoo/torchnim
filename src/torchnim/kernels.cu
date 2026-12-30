// Kernels CUDA do torchnim (float32 e float64). Launchers extern "C" chamados
// pelo Nim via dynlib (ver cuda.nim). op/mode = mesma numeração dos
// kernels CPU em tensor.nim:
//   binary op: 0 add, 1 sub, 2 mul, 3 div
//   binary mode: 0 mesmo shape, 1 b sufixo (bias), 2 a sufixo,
//                3 b escalar por linha, 4 a escalar por linha
//   unary op: 0 relu, 1 gelu (tanh approx), 2 tanh, 3 sigmoid, 4 exp,
//             5 log, 6 sqrt, 7 abs, 8 neg, 9 +escalar, 10 *escalar,
//             11 pow escalar (x^s, p/ LayerNorm)
// Backward sempre acumula (+=) no gradiente de destino.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cooperative_groups.h>
#include <math.h>
#include <stdlib.h>
#include <stdint.h>

namespace {

template <typename T>
__device__ __forceinline__ T binop(int op, T x, T y) {
  return op == 0 ? x + y : op == 1 ? x - y : op == 2 ? x * y : x / y;
}

template <typename T>
__global__ void binaryKernel(int op, int mode, const T* a,
                             const T* b, T* o, int n, int mod) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int ai = mode == 2 ? i % mod : mode == 4 ? i / mod : i;
  int bi = mode == 1 ? i % mod : mode == 3 ? i / mod : i;
  o[i] = binop(op, a[ai], b[bi]);
}

template <typename T>
__global__ void binaryBwdKernel(int op, int mode, const T* a,
                                const T* b, const T* g,
                                T* ga, T* gb, int n, int mod,
                                int needA, int needB) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int ai = mode == 2 ? i % mod : mode == 4 ? i / mod : i;
  int bi = mode == 1 ? i % mod : mode == 3 ? i / mod : i;
  T x = a[ai], y = b[bi], gv = g[i];
  // atomicAdd: no broadcast várias saídas acumulam no mesmo gradiente
  if (needA) {
    T d = (op == 0 || op == 1) ? T(1.0) : op == 2 ? y : T(1.0) / y;
    atomicAdd(&ga[ai], gv * d);
  }
  if (needB) {
    T d = op == 0 ? T(1.0) : op == 1 ? -T(1.0) : op == 2 ? x
                                                        : -x / (y * y);
    atomicAdd(&gb[bi], gv * d);
  }
}

template <typename T>
__device__ __forceinline__ T unaryF(int op, T x, T s) {
  switch (op) {
    case 0: return x > 0 ? x : T(0.0);
    case 1: return T(0.5) * x * (T(1.0) + tanh((T)T(0.7978845608028654) *
                        (x + T(0.044715) * x * x * x)));
    case 2: return tanh((T)x);
    case 3: return T(1.0) / (T(1.0) + exp((T)-x));
    case 4: return exp((T)x);
    case 5: return log((T)x);
    case 6: return sqrt((T)x);
    case 7: return fabs((T)x);
    case 8: return -x;
    case 9: return x + s;
    case 11: return pow((T)x, s);
    case 12: return x / (T(1.0) + exp((T)-x));
    default: return x * s;
  }
}

template <typename T>
__device__ __forceinline__ T unaryDf(int op, T x, T s) {
  switch (op) {
    case 0: return x > 0 ? T(1.0) : T(0.0);
    case 1: {
      T u = T(0.7978845608028654) * (x + T(0.044715) * x * x * x);
      T th = tanh((T)u);
      T du = T(0.7978845608028654) * (T(1.0) + T(3.0) * T(0.044715) * x * x);
      return T(0.5) * (T(1.0) + th) + T(0.5) * x * (T(1.0) - th * th) * du;
    }
    case 2: { T t = tanh((T)x); return T(1.0) - t * t; }
    case 3: { T v = T(1.0) / (T(1.0) + exp((T)-x)); return v * (T(1.0) - v); }
    case 4: return exp((T)x);
    case 5: return T(1.0) / x;
    case 6: return T(0.5) / sqrt((T)x);
    case 7: return x > 0 ? T(1.0) : x < 0 ? -T(1.0) : T(0.0);
    case 8: return -T(1.0);
    case 9: return T(1.0);
    case 11: return s * pow((T)x, s - T(1.0));
    case 12: { T v = T(1.0) / (T(1.0) + exp((T)-x));
               return v * (T(1.0) + x * (T(1.0) - v)); }
    default: return s;
  }
}

template <typename T>
__global__ void unaryKernel(int op, const T* a, T* o, int n,
                            T s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = unaryF(op, a[i], s);
}

template <typename T>
__global__ void unaryBwdKernel(int op, const T* a, const T* g,
                               T* ga, int n, T s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ga[i] += g[i] * unaryDf(op, a[i], s);
}

template <typename T>
__global__ void softmaxKernel(const T* a, T* o, int rows,
                              int last) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const T* arow = a + r * last;
  T* orow = o + r * last;
  T mx = arow[0];
  for (int j = 1; j < last; j++) mx = fmax((T)mx, arow[j]);
  T total = T(0.0);
  for (int j = 0; j < last; j++) {
    orow[j] = exp((T)arow[j] - mx);
    total += orow[j];
  }
  T inv = T(1.0) / total;
  for (int j = 0; j < last; j++) orow[j] *= inv;
}

template <typename T>
__global__ void softmaxBwdKernel(const T* o, const T* g,
                                 T* ga, int rows, int last) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const T* orow = o + r * last;
  const T* grow = g + r * last;
  T* garow = ga + r * last;
  T dot = T(0.0);
  for (int j = 0; j < last; j++) dot += grow[j] * orow[j];
  for (int j = 0; j < last; j++) garow[j] += orow[j] * (grow[j] - dot);
}

// Matmul com tiling em shared memory. transA/transB cobrem o backward:
//   fwd: C[m,n]  = A[m,k] @ B[k,n]
//   Tb:  GA[m,k] += G[m,n] @ B[k,n]^T   (B lido transposto)
//   Ta:  GB[k,n] += A[m,k]^T @ G[m,n]   (A lido transposto)
constexpr int TILE = 16;

template <typename T>
__global__ void matmulKernel(const T* A, const T* B, T* C,
                             int M, int K, int N, int transA, int transB,
                             int accumulate, int aBatchStride = 0,
                             int bBatchStride = 0, int cBatchStride = 0) {
  A += blockIdx.z * aBatchStride;
  B += blockIdx.z * bBatchStride;
  C += blockIdx.z * cBatchStride;
  __shared__ T As[TILE][TILE + 1];
  __shared__ T Bs[TILE][TILE + 1];
  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  T acc = T(0.0);
  for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
    int aCol = t * TILE + threadIdx.x;
    int bRow = t * TILE + threadIdx.y;
    // A lógica é [M,K]; se transA, o buffer físico é [K,M]
    As[threadIdx.y][threadIdx.x] =
        (row < M && aCol < K)
            ? (transA ? A[aCol * M + row] : A[row * K + aCol])
            : T(0.0);
    // B lógica é [K,N]; se transB, o buffer físico é [N,K]
    Bs[threadIdx.y][threadIdx.x] =
        (bRow < K && col < N)
            ? (transB ? B[col * K + bRow] : B[bRow * N + col])
            : T(0.0);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < TILE; j++) acc += As[threadIdx.y][j] * Bs[j][threadIdx.x];
    __syncthreads();
  }
  if (row < M && col < N) {
    if (accumulate) C[row * N + col] += acc;
    else C[row * N + col] = acc;
  }
}

template <typename T>
__global__ void reduceLastKernel(const T* a, T* o, int rows,
                                 int last, T scale) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  T s = T(0.0);
  const T* arow = a + r * last;
  for (int j = 0; j < last; j++) s += arow[j];
  o[r] = s * scale;
}

template <typename T>
__global__ void reduceAllKernel(const T* a, T* o, int n,
                                T scale) {
  __shared__ T partial[1024];
  int tid = threadIdx.x;
  T s = T(0.0);
  for (int i = tid; i < n; i += blockDim.x) s += a[i];
  partial[tid] = s;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  if (tid == 0) o[0] = partial[0] * scale;
}

template <typename T>
__global__ void broadcastGradLastKernel(const T* g, T* ga,
                                        int rows, int last, T scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * last) ga[i] += g[i / last] * scale;
}

template <typename T>
__global__ void broadcastGradAllKernel(const T* g, T* ga, int n,
                                       T scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ga[i] += g[0] * scale;
}

template <typename T>
__global__ void fillKernel(T* o, int n, T v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = v;
}

template <typename T>
__global__ void axpyKernel(T a, const T* x, T* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}

// Cópia strided (contiguous de view na GPU): out[flat] =
// src[offset + soma idx_d * stride_d], até 4 dims.
template <typename T>
__global__ void stridedCopyKernel(const T* src, T* dst, int n,
                                  int ndim, int s0, int s1, int s2, int s3,
                                  int st0, int st1, int st2, int st3,
                                  int offset) {
  int flat = blockIdx.x * blockDim.x + threadIdx.x;
  if (flat >= n) return;
  int shape[4] = {s0, s1, s2, s3};
  int strides[4] = {st0, st1, st2, st3};
  int rem = flat;
  int pos = offset;
  for (int d = ndim - 1; d >= 0; d--) {
    int idx = rem % shape[d];
    rem /= shape[d];
    pos += idx * strides[d];
  }
  dst[flat] = src[pos];
}

// Backward de view: scatter-add do grad da view (ordem lógica) para o
// grad do pai (ordem lógica do pai). A posição no storage é convertida
// de volta p/ índice lógico do pai pelos strides do pai (vale p/ pai
// contíguo ou fatia de contíguo, os casos do transformer).
template <typename T>
__global__ void viewScatterBwdKernel(
    const T* g, T* parentGrad, int n, int vNdim, int vs0, int vs1,
    int vs2, int vs3, int vst0, int vst1, int vst2, int vst3, int vOffset,
    int pNdim, int ps0, int ps1, int ps2, int ps3, int pst0, int pst1,
    int pst2, int pst3, int pOffset) {
  int flat = blockIdx.x * blockDim.x + threadIdx.x;
  if (flat >= n) return;
  int vShape[4] = {vs0, vs1, vs2, vs3};
  int vStrides[4] = {vst0, vst1, vst2, vst3};
  int pShape[4] = {ps0, ps1, ps2, ps3};
  int pStrides[4] = {pst0, pst1, pst2, pst3};
  int rem = flat;
  int pos = vOffset;
  for (int d = vNdim - 1; d >= 0; d--) {
    int idx = rem % vShape[d];
    rem /= vShape[d];
    pos += idx * vStrides[d];
  }
  int rel = pos - pOffset;
  int logical = 0;
  int contig = 1;
  for (int d = pNdim - 1; d >= 0; d--) {
    int idx = pStrides[d] > 0 ? rel / pStrides[d] : 0;
    if (pStrides[d] > 0) rel -= idx * pStrides[d];
    logical += idx * contig;
    contig *= pShape[d];
  }
  atomicAdd(&parentGrad[logical], g[flat]);
}

template <typename T>
__global__ void embeddingKernel(const T* w, const int* idx, T* o,
                                int n, int cols) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * cols) o[i] = w[idx[i / cols] * cols + i % cols];
}

template <typename T>
__global__ void embeddingBwdKernel(const T* g, const int* idx,
                                   T* gradW, int n, int cols) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * cols)
    atomicAdd(&gradW[idx[i / cols] * cols + i % cols], g[i]);
}

// Cross-entropy fundida: forward grava a loss média; backward grava
// (softmax - onehot) / rows * gOut, acumulando no grad dos logits.
// Gather plano (im2col do Conv2d): índice -1 vira zero (padding);
// backward é scatter-add atômico, índice repetido acumula.
template <typename T>
__global__ void gatherFlatKernel(const T* a, const int* idx,
                                 T* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = idx[i] >= 0 ? a[idx[i]] : T(0.0);
}

template <typename T>
__global__ void gatherFlatBwdKernel(const T* g, const int* idx,
                                    T* ga, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && idx[i] >= 0) atomicAdd(&ga[idx[i]], g[i]);
}

template <typename T>
__global__ void crossEntropyKernel(const T* logits,
                                   const int* targets, T* out,
                                   int rows, int cols) {
  __shared__ T partial[256];
  int tid = threadIdx.x;
  T s = T(0.0);
  for (int r = tid; r < rows; r += blockDim.x) {
    const T* row = logits + r * cols;
    T mx = row[0];
    for (int j = 1; j < cols; j++) mx = fmax((T)mx, row[j]);
    T total = T(0.0);
    for (int j = 0; j < cols; j++) total += exp((T)row[j] - mx);
    s += (mx + log((T)total)) - row[targets[r]];
  }
  partial[tid] = s;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  if (tid == 0) out[0] = partial[0] / rows;
}

template <typename T>
__global__ void crossEntropyBwdKernel(const T* logits,
                                      const int* targets,
                                      const T* gOut, T* grad,
                                      int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const T* row = logits + r * cols;
  T* grow = grad + r * cols;
  T mx = row[0];
  for (int j = 1; j < cols; j++) mx = fmax((T)mx, row[j]);
  T total = T(0.0);
  for (int j = 0; j < cols; j++) total += exp((T)row[j] - mx);
  T scale = gOut[0] / rows;
  for (int j = 0; j < cols; j++) {
    T p = exp((T)row[j] - mx) / total;
    grow[j] += scale * (p - (j == targets[r] ? T(1.0) : T(0.0)));
  }
}

template <typename T>
__global__ void adamKernel(T* p, const T* g, T* m, T* v,
                           int n, T lr, T beta1, T beta2,
                           T eps, T weightDecay, T bc1,
                           T bc2, int adamw) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  T pv = p[i];
  if (adamw && weightDecay != T(0.0)) pv -= lr * weightDecay * pv;
  T gv = g[i];
  if (!adamw && weightDecay != T(0.0)) gv += weightDecay * pv;
  T mv = beta1 * m[i] + (T(1.0) - beta1) * gv;
  T vv = beta2 * v[i] + (T(1.0) - beta2) * gv * gv;
  m[i] = mv;
  v[i] = vv;
  T mHat = mv / bc1;
  T vHat = vv / bc2;
  p[i] = pv - lr * mHat / (sqrt((T)vHat) + eps);
}

int blocksFor(int n) { return (n + 255) / 256; }

}  // namespace


// WMMA tensor cores FP16: tile 64x64 por warp (4x4 fragmentos
// 16x16x16), acumulador float32. Medido na T4: 4.276,9 GFLOPS no
// matmul 1024 (protótipo examples/wmma_bench.cu).
__global__ void wmmaMatmulKernel(const half* A, const half* B, float* C,
                                 int M, int N, int K) {
  using namespace nvcuda;
  int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int warpN = blockIdx.y;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][4];
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) wmma::fill_fragment(acc[i][j], 0.0f);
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
      wmma::store_matrix_sync(C + (warpM * 64 + i * 16) * N + warpN * 64 +
                                  j * 16,
                              acc[i][j], N, wmma::mem_row_major);
}

__global__ void floatToHalfKernel(const float* a, half* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = __float2half(a[i]);
}

extern "C" {

void tnCudaBinary(int op, int mode, const float* a, const float* b,
                  float* o, int n, int mod) {
  if (n > 0) binaryKernel<<<blocksFor(n), 256>>>(op, mode, a, b, o, n, mod);
}

void tnCudaBinaryBwd(int op, int mode, const float* a, const float* b,
                     const float* g, float* ga, float* gb, int n, int mod,
                     int needA, int needB) {
  if (n > 0)
    binaryBwdKernel<<<blocksFor(n), 256>>>(op, mode, a, b, g, ga, gb, n,
                                           mod, needA, needB);
}

void tnCudaUnary(int op, const float* a, float* o, int n, float s) {
  if (n > 0) unaryKernel<<<blocksFor(n), 256>>>(op, a, o, n, s);
}

void tnCudaUnaryBwd(int op, const float* a, const float* g, float* ga,
                    int n, float s) {
  if (n > 0) unaryBwdKernel<<<blocksFor(n), 256>>>(op, a, g, ga, n, s);
}

void tnCudaSoftmax(const float* a, float* o, int rows, int last) {
  if (rows > 0) softmaxKernel<<<blocksFor(rows), 256>>>(a, o, rows, last);
}

void tnCudaSoftmaxBwd(const float* o, const float* g, float* ga, int rows,
                      int last) {
  if (rows > 0)
    softmaxBwdKernel<<<blocksFor(rows), 256>>>(o, g, ga, rows, last);
}

void tnCudaMatmul(const float* a, const float* b, float* o, int m, int k,
                  int n) {
  dim3 threads(TILE, TILE);
  dim3 blocks((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
  matmulKernel<<<blocks, threads>>>(a, b, o, m, k, n, 0, 0, 0);
}

void tnCudaMatmulTb(const float* g, const float* b, float* ga, int m,
                    int k, int n) {
  // GA[m,k] += G[m,n] @ B[k,n]^T
  dim3 threads(TILE, TILE);
  dim3 blocks((k + TILE - 1) / TILE, (m + TILE - 1) / TILE);
  matmulKernel<<<blocks, threads>>>(g, b, ga, m, n, k, 0, 1, 1);
}

void tnCudaMatmulTa(const float* a, const float* g, float* gb, int m,
                    int k, int n) {
  // GB[k,n] += A[m,k]^T @ G[m,n]
  dim3 threads(TILE, TILE);
  dim3 blocks((n + TILE - 1) / TILE, (k + TILE - 1) / TILE);
  matmulKernel<<<blocks, threads>>>(a, g, gb, k, m, n, 1, 0, 1);
}

// Scratch half reusado entre chamadas (grow-only, sem cudaMalloc/
// cudaFree por matmul). Mesma premissa do resto do backend: uma
// stream, chamadas sequenciais do host.
static half* wmmaScratchA = nullptr;
static size_t wmmaScratchACap = 0;
static half* wmmaScratchB = nullptr;
static size_t wmmaScratchBCap = 0;

static half* wmmaScratch(half** buf, size_t* cap, size_t elems) {
  if (*cap < elems) {
    if (*buf) cudaFree(*buf);
    if (cudaMalloc(buf, elems * sizeof(half)) != cudaSuccess) {
      *buf = nullptr;
      *cap = 0;
      return nullptr;
    }
    *cap = elems;
  }
  return *buf;
}

static int wmmaAligned(int m, int k, int n) {
  return m % 256 == 0 && n % 64 == 0 && k % 16 == 0;
}

void tnCudaMatmulWmma(const float* a, const float* b, float* o, int m,
                      int k, int n) {
  // Tensor cores FP16; exige m%256==0, n%64==0, k%16==0, senão
  // cai no matmul float32 comum. Conversão float->half em scratch
  // reusado. Sobrescreve `o` (não acumula).
  if (!wmmaAligned(m, k, n)) {
    tnCudaMatmul(a, b, o, m, k, n);
    return;
  }
  half* ha = wmmaScratch(&wmmaScratchA, &wmmaScratchACap, (size_t)m * k);
  half* hb = wmmaScratch(&wmmaScratchB, &wmmaScratchBCap, (size_t)k * n);
  if (!ha || !hb) {
    tnCudaMatmul(a, b, o, m, k, n);
    return;
  }
  floatToHalfKernel<<<(m * k + 255) / 256, 256>>>(a, ha, m * k);
  floatToHalfKernel<<<(k * n + 255) / 256, 256>>>(b, hb, k * n);
  dim3 grid(m / 256, n / 64);
  wmmaMatmulKernel<<<grid, 128>>>(ha, hb, o, m, n, k);
}

// Cache explícito de pesos half: converte B [k,n] uma vez e reusa em
// matmuls repetidos (inferência/treino com peso fixo entre updates).
// Handle opaco; quem cria libera com tnCudaHalfCacheFree. Se o peso
// mudar, tnCudaHalfCacheUpdate reconverte no mesmo buffer — sem
// cache implícito por ponteiro, que reusaria peso velho em silêncio.
struct TnHalfCache {
  half* data;
  int k, n;
};

void* tnCudaHalfCacheCreate(const float* b, int k, int n) {
  if (!b || k <= 0 || n <= 0) return nullptr;
  TnHalfCache* c = new TnHalfCache();
  c->k = k;
  c->n = n;
  if (cudaMalloc(&c->data, (size_t)k * n * sizeof(half)) != cudaSuccess) {
    delete c;
    return nullptr;
  }
  floatToHalfKernel<<<(k * n + 255) / 256, 256>>>(b, c->data, k * n);
  return c;
}

int tnCudaHalfCacheUpdate(void* cache, const float* b) {
  TnHalfCache* c = (TnHalfCache*)cache;
  if (!c || !b) return -1;
  floatToHalfKernel<<<(c->k * c->n + 255) / 256, 256>>>(b, c->data,
                                                         c->k * c->n);
  return 0;
}

void tnCudaHalfCacheFree(void* cache) {
  TnHalfCache* c = (TnHalfCache*)cache;
  if (!c) return;
  cudaFree(c->data);
  delete c;
}

// A [m,k] float32 @ B cacheado half -> o [m,n]. Retorna 0 em sucesso,
// -1 se cache/dimensões/alinhamento não batem (sem escrever em `o`:
// não há B float32 aqui para cair no caminho comum).
int tnCudaMatmulWmmaCachedB(const float* a, const void* cacheB, float* o,
                            int m, int k, int n) {
  const TnHalfCache* c = (const TnHalfCache*)cacheB;
  if (!c || c->k != k || c->n != n || !wmmaAligned(m, k, n)) return -1;
  half* ha = wmmaScratch(&wmmaScratchA, &wmmaScratchACap, (size_t)m * k);
  if (!ha) return -1;
  floatToHalfKernel<<<(m * k + 255) / 256, 256>>>(a, ha, m * k);
  dim3 grid(m / 256, n / 64);
  wmmaMatmulKernel<<<grid, 128>>>(ha, c->data, o, m, n, k);
  return 0;
}

// Dispatch automático OPT-IN: matmul grande e alinhado vai pros
// tensor cores FP16 (precisão menor, declarada); o resto fica no
// float32 comum. tnCudaMatmul não muda de semântica.
void tnCudaMatmulAuto(const float* a, const float* b, float* o, int m,
                      int k, int n) {
  long long macs = (long long)m * k * n;
  if (wmmaAligned(m, k, n) && macs >= 16777216LL) {
    tnCudaMatmulWmma(a, b, o, m, k, n);
  } else {
    tnCudaMatmul(a, b, o, m, k, n);
  }
}

void tnCudaReduceLast(const float* a, float* o, int rows, int last,
                      float scale) {
  if (rows > 0)
    reduceLastKernel<<<blocksFor(rows), 256>>>(a, o, rows, last, scale);
}

void tnCudaReduceAll(const float* a, float* o, int n, float scale) {
  if (n > 0) reduceAllKernel<<<1, 1024>>>(a, o, n, scale);
}

void tnCudaBroadcastGradLast(const float* g, float* ga, int rows, int last,
                             float scale) {
  int n = rows * last;
  if (n > 0)
    broadcastGradLastKernel<<<blocksFor(n), 256>>>(g, ga, rows, last, scale);
}

void tnCudaBroadcastGradAll(const float* g, float* ga, int n, float scale) {
  if (n > 0) broadcastGradAllKernel<<<blocksFor(n), 256>>>(g, ga, n, scale);
}

void tnCudaFill(float* o, int n, float v) {
  if (n > 0) fillKernel<<<blocksFor(n), 256>>>(o, n, v);
}

void tnCudaAxpy(float a, const float* x, float* y, int n) {
  if (n > 0) axpyKernel<<<blocksFor(n), 256>>>(a, x, y, n);
}

void tnCudaMatmulBatch(const float* a, const float* b, float* o,
                       int batch, int m, int k, int n, int aStride,
                       int bStride) {
  dim3 threads(TILE, TILE);
  dim3 blocks((n + TILE - 1) / TILE, (m + TILE - 1) / TILE, batch);
  matmulKernel<<<blocks, threads>>>(a, b, o, m, k, n, 0, 0, 0, aStride,
                                    bStride, m * n);
}

void tnCudaMatmulBatchTb(const float* g, const float* b, float* ga,
                         int batch, int m, int k, int n, int bStride,
                         int gaStride) {
  dim3 threads(TILE, TILE);
  dim3 blocks((k + TILE - 1) / TILE, (m + TILE - 1) / TILE, batch);
  matmulKernel<<<blocks, threads>>>(g, b, ga, m, n, k, 0, 1, 1, m * n,
                                    bStride, gaStride);
}

void tnCudaMatmulBatchTa(const float* a, const float* g, float* gb,
                         int batch, int m, int k, int n, int aStride,
                         int gbStride) {
  dim3 threads(TILE, TILE);
  dim3 blocks((n + TILE - 1) / TILE, (k + TILE - 1) / TILE, batch);
  matmulKernel<<<blocks, threads>>>(a, g, gb, k, m, n, 1, 0, 1, aStride,
                                    m * n, gbStride);
}

void tnCudaStridedCopy(const float* src, float* dst, int n, int ndim,
                       int s0, int s1, int s2, int s3, int st0, int st1,
                       int st2, int st3, int offset) {
  if (n > 0)
    stridedCopyKernel<<<blocksFor(n), 256>>>(src, dst, n, ndim, s0, s1, s2,
                                             s3, st0, st1, st2, st3,
                                             offset);
}

void tnCudaViewScatterBwd(const float* g, float* parentGrad, int n,
                          int vNdim, int vs0, int vs1, int vs2, int vs3,
                          int vst0, int vst1, int vst2, int vst3,
                          int vOffset, int pNdim, int ps0, int ps1,
                          int ps2, int ps3, int pst0, int pst1, int pst2,
                          int pst3, int pOffset) {
  if (n > 0)
    viewScatterBwdKernel<<<blocksFor(n), 256>>>(
        g, parentGrad, n, vNdim, vs0, vs1, vs2, vs3, vst0, vst1, vst2,
        vst3, vOffset, pNdim, ps0, ps1, ps2, ps3, pst0, pst1, pst2, pst3,
        pOffset);
}

void tnCudaEmbedding(const float* w, const int* idx, float* o, int n,
                     int cols) {
  if (n > 0)
    embeddingKernel<<<blocksFor(n * cols), 256>>>(w, idx, o, n, cols);
}

void tnCudaEmbeddingBwd(const float* g, const int* idx, float* gradW,
                        int n, int cols) {
  if (n > 0)
    embeddingBwdKernel<<<blocksFor(n * cols), 256>>>(g, idx, gradW, n,
                                                     cols);
}

void tnCudaGatherFlat(const float* a, const int* idx, float* o,
                      int n) {
  if (n > 0) gatherFlatKernel<<<blocksFor(n), 256>>>(a, idx, o, n);
}

void tnCudaGatherFlatBwd(const float* g, const int* idx, float* ga,
                         int n) {
  if (n > 0) gatherFlatBwdKernel<<<blocksFor(n), 256>>>(g, idx, ga, n);
}

void tnCudaCrossEntropy(const float* logits, const int* targets,
                        float* out, int rows, int cols) {
  if (rows > 0) crossEntropyKernel<<<1, 256>>>(logits, targets, out, rows, cols);
}

void tnCudaCrossEntropyBwd(const float* logits, const int* targets,
                           const float* gOut, float* grad, int rows,
                           int cols) {
  if (rows > 0)
    crossEntropyBwdKernel<<<blocksFor(rows), 256>>>(logits, targets, gOut,
                                                    grad, rows, cols);
}

void tnCudaAdam(float* p, const float* g, float* m, float* v, int n,
                float lr, float beta1, float beta2, float eps,
                float weightDecay, float bc1, float bc2, int adamw) {
  if (n > 0)
    adamKernel<<<blocksFor(n), 256>>>(p, g, m, v, n, lr, beta1, beta2, eps,
                                      weightDecay, bc1, bc2, adamw);
}

// ---- launchers float64 (mesmos kernels, T=double)

void tnCudaBinaryF64(int op, int mode, const double* a, const double* b,
                  double* o, int n, int mod) {
  if (n > 0) binaryKernel<double><<<blocksFor(n), 256>>>(op, mode, a, b, o, n, mod);
}

void tnCudaBinaryBwdF64(int op, int mode, const double* a, const double* b,
                     const double* g, double* ga, double* gb, int n, int mod,
                     int needA, int needB) {
  if (n > 0)
    binaryBwdKernel<double><<<blocksFor(n), 256>>>(op, mode, a, b, g, ga, gb, n,
                                           mod, needA, needB);
}

void tnCudaUnaryF64(int op, const double* a, double* o, int n, double s) {
  if (n > 0) unaryKernel<double><<<blocksFor(n), 256>>>(op, a, o, n, s);
}

void tnCudaUnaryBwdF64(int op, const double* a, const double* g, double* ga,
                    int n, double s) {
  if (n > 0) unaryBwdKernel<double><<<blocksFor(n), 256>>>(op, a, g, ga, n, s);
}

void tnCudaSoftmaxF64(const double* a, double* o, int rows, int last) {
  if (rows > 0) softmaxKernel<double><<<blocksFor(rows), 256>>>(a, o, rows, last);
}

void tnCudaSoftmaxBwdF64(const double* o, const double* g, double* ga, int rows,
                      int last) {
  if (rows > 0)
    softmaxBwdKernel<double><<<blocksFor(rows), 256>>>(o, g, ga, rows, last);
}

void tnCudaMatmulF64(const double* a, const double* b, double* o, int m, int k,
                  int n) {
  dim3 threads(TILE, TILE);
  dim3 blocks((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
  matmulKernel<double><<<blocks, threads>>>(a, b, o, m, k, n, 0, 0, 0);
}

void tnCudaMatmulTbF64(const double* g, const double* b, double* ga, int m,
                    int k, int n) {
  // GA[m,k] += G[m,n] @ B[k,n]^T
  dim3 threads(TILE, TILE);
  dim3 blocks((k + TILE - 1) / TILE, (m + TILE - 1) / TILE);
  matmulKernel<double><<<blocks, threads>>>(g, b, ga, m, n, k, 0, 1, 1);
}

void tnCudaMatmulTaF64(const double* a, const double* g, double* gb, int m,
                    int k, int n) {
  // GB[k,n] += A[m,k]^T @ G[m,n]
  dim3 threads(TILE, TILE);
  dim3 blocks((n + TILE - 1) / TILE, (k + TILE - 1) / TILE);
  matmulKernel<double><<<blocks, threads>>>(a, g, gb, k, m, n, 1, 0, 1);
}

void tnCudaReduceLastF64(const double* a, double* o, int rows, int last,
                      double scale) {
  if (rows > 0)
    reduceLastKernel<double><<<blocksFor(rows), 256>>>(a, o, rows, last, scale);
}

void tnCudaReduceAllF64(const double* a, double* o, int n, double scale) {
  if (n > 0) reduceAllKernel<double><<<1, 1024>>>(a, o, n, scale);
}

void tnCudaBroadcastGradLastF64(const double* g, double* ga, int rows, int last,
                             double scale) {
  int n = rows * last;
  if (n > 0)
    broadcastGradLastKernel<double><<<blocksFor(n), 256>>>(g, ga, rows, last, scale);
}

void tnCudaBroadcastGradAllF64(const double* g, double* ga, int n, double scale) {
  if (n > 0) broadcastGradAllKernel<double><<<blocksFor(n), 256>>>(g, ga, n, scale);
}

void tnCudaFillF64(double* o, int n, double v) {
  if (n > 0) fillKernel<double><<<blocksFor(n), 256>>>(o, n, v);
}

void tnCudaAxpyF64(double a, const double* x, double* y, int n) {
  if (n > 0) axpyKernel<double><<<blocksFor(n), 256>>>(a, x, y, n);
}

void tnCudaMatmulBatchF64(const double* a, const double* b, double* o,
                       int batch, int m, int k, int n, int aStride,
                       int bStride) {
  dim3 threads(TILE, TILE);
  dim3 blocks((n + TILE - 1) / TILE, (m + TILE - 1) / TILE, batch);
  matmulKernel<double><<<blocks, threads>>>(a, b, o, m, k, n, 0, 0, 0, aStride,
                                    bStride, m * n);
}

void tnCudaMatmulBatchTbF64(const double* g, const double* b, double* ga,
                         int batch, int m, int k, int n, int bStride,
                         int gaStride) {
  dim3 threads(TILE, TILE);
  dim3 blocks((k + TILE - 1) / TILE, (m + TILE - 1) / TILE, batch);
  matmulKernel<double><<<blocks, threads>>>(g, b, ga, m, n, k, 0, 1, 1, m * n,
                                    bStride, gaStride);
}

void tnCudaMatmulBatchTaF64(const double* a, const double* g, double* gb,
                         int batch, int m, int k, int n, int aStride,
                         int gbStride) {
  dim3 threads(TILE, TILE);
  dim3 blocks((n + TILE - 1) / TILE, (k + TILE - 1) / TILE, batch);
  matmulKernel<double><<<blocks, threads>>>(a, g, gb, k, m, n, 1, 0, 1, aStride,
                                    m * n, gbStride);
}

void tnCudaStridedCopyF64(const double* src, double* dst, int n, int ndim,
                       int s0, int s1, int s2, int s3, int st0, int st1,
                       int st2, int st3, int offset) {
  if (n > 0)
    stridedCopyKernel<double><<<blocksFor(n), 256>>>(src, dst, n, ndim, s0, s1, s2,
                                             s3, st0, st1, st2, st3,
                                             offset);
}

void tnCudaViewScatterBwdF64(const double* g, double* parentGrad, int n,
                          int vNdim, int vs0, int vs1, int vs2, int vs3,
                          int vst0, int vst1, int vst2, int vst3,
                          int vOffset, int pNdim, int ps0, int ps1,
                          int ps2, int ps3, int pst0, int pst1, int pst2,
                          int pst3, int pOffset) {
  if (n > 0)
    viewScatterBwdKernel<double><<<blocksFor(n), 256>>>(
        g, parentGrad, n, vNdim, vs0, vs1, vs2, vs3, vst0, vst1, vst2,
        vst3, vOffset, pNdim, ps0, ps1, ps2, ps3, pst0, pst1, pst2, pst3,
        pOffset);
}

void tnCudaEmbeddingF64(const double* w, const int* idx, double* o, int n,
                     int cols) {
  if (n > 0)
    embeddingKernel<double><<<blocksFor(n * cols), 256>>>(w, idx, o, n, cols);
}

void tnCudaEmbeddingBwdF64(const double* g, const int* idx, double* gradW,
                        int n, int cols) {
  if (n > 0)
    embeddingBwdKernel<double><<<blocksFor(n * cols), 256>>>(g, idx, gradW, n,
                                                     cols);
}

void tnCudaGatherFlatF64(const double* a, const int* idx, double* o,
                      int n) {
  if (n > 0) gatherFlatKernel<double><<<blocksFor(n), 256>>>(a, idx, o, n);
}

void tnCudaGatherFlatBwdF64(const double* g, const int* idx, double* ga,
                         int n) {
  if (n > 0) gatherFlatBwdKernel<double><<<blocksFor(n), 256>>>(g, idx, ga, n);
}

void tnCudaCrossEntropyF64(const double* logits, const int* targets,
                        double* out, int rows, int cols) {
  if (rows > 0) crossEntropyKernel<double><<<1, 256>>>(logits, targets, out, rows, cols);
}

void tnCudaCrossEntropyBwdF64(const double* logits, const int* targets,
                           const double* gOut, double* grad, int rows,
                           int cols) {
  if (rows > 0)
    crossEntropyBwdKernel<double><<<blocksFor(rows), 256>>>(logits, targets, gOut,
                                                    grad, rows, cols);
}

void tnCudaAdamF64(double* p, const double* g, double* m, double* v, int n,
                double lr, double beta1, double beta2, double eps,
                double weightDecay, double bc1, double bc2, int adamw) {
  if (n > 0)
    adamKernel<double><<<blocksFor(n), 256>>>(p, g, m, v, n, lr, beta1, beta2, eps,
                                      weightDecay, bc1, bc2, adamw);
}

}  // extern "C"

// ============================================================ megakernel
// Treino persistente do GPT com configuração VARIÁVEL (batch, ctx,
// embd, camadas, heads, vocab<=256, float32; limites validados no
// Nim em torchnim/mega). UM launch cooperativo executa N steps
// inteiros na GPU: amostragem do corpus residente, forward,
// backward, cross-entropy e AdamW, com grid.sync() entre fases.
// A CPU só sobe corpus/pesos uma vez e lê losses/pesos no fim.
// Sem alocação dentro do kernel: pesos, gradientes, m/v do AdamW,
// ativações e scratch são buffers fixos pré-alocados pelo host,
// com layout calculado da config (funções abaixo, espelhadas em
// mega.nim e conferidas em runtime contra os tamanhos do Nim).
// A config v1 (B32/T128/C128/L4/H4) segue o mesmo caminho de
// código e os mesmos offsets que tinha com constantes compile-time.
//
// Layout de pesos (float32, concatenado):
//   tokEmb [V*C] | posEmb [T*C] | Lx bloco | lnF [2*C]
//   bloco: ln1 w/b [C,C] | cAttn W [3C,C] b [3C] | cProj W [C,C] b [C]
//          ln2 w/b [C,C] | mlpFc W [4C,C] b [4C] | mlpProj W [C,4C] b [C]
// Ativações por camada e scratch: offsets calculados no kernel a
// partir de BT=B*T, BTC=BT*C e PROBS=B*H*T*T (probs materializado:
// 64 MiB/camada no config B32/T256/H8 — cabe, ver mega.nim).

namespace cg = cooperative_groups;

namespace mega {

struct Cfg {
  int B, T, C, L, H, V;
};

__host__ __device__ __forceinline__ int blockParams(int C) {
  return 12 * C * C + 13 * C;
}
__host__ __device__ __forceinline__ int totalParams(Cfg c) {
  return c.V * c.C + c.T * c.C + c.L * blockParams(c.C) + 2 * c.C;
}
// offsets de ativações de uma camada (em floats)
__host__ __device__ __forceinline__ int actLayerFloats(Cfg c) {
  int btc = c.B * c.T * c.C;
  int probs = 2 * c.B * c.H * c.T;  // flash: (max, soma) por linha
  // X,LN1,XH1,QKV(3),Q,K,V,Y,MID,LN2,XH2,PRE(4),GELU(4) = 21*BTC
  return 21 * btc + probs + 2 * c.B * c.T;
}
__host__ __device__ __forceinline__ int actTotalFloats(Cfg c) {
  int btc = c.B * c.T * c.C;
  // final: CUR,LNF,XHF (3*BTC) + logits [BT,V] + rstd [BT]
  return c.L * actLayerFloats(c) + 3 * btc + c.B * c.T * c.V +
         c.B * c.T;
}
__host__ __device__ __forceinline__ int scratchTotalFloats(Cfg c) {
  int btc = c.B * c.T * c.C;
  // DX,TMP,DMLP(4),DQKV(3),DQ,DK,DV,DYH = 13*BTC (flash: sem DPROBS)
  // + dlogits [BT,V] + lossAcc [1]
  return 13 * btc + c.B * c.T * c.V + 1;
}

__device__ __forceinline__ unsigned xorshift32(unsigned x) {
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  return x;
}

// Shared único do megakernel (16 KiB): todas as variantes de
// matmul reusam o mesmo buffer. __shared__ separado por
// instanciação de template somaria no kernel (3x16 KiB do WMMA
// + 4,7 KiB do half2 > 48 KiB: ptxas recusa), e as fases são
// separadas por grid.sync(), sem uso simultâneo.
__shared__ __align__(16) unsigned char megaShmem[16384];

// ---- perfil por fase + flags de otimização (2026-12-30) ----
// TN_MEGA_PROF=1: a thread 0 mede clock64() entre os grid.sync()
// de cada fase e acumula em megaProfAcc (ciclos; o bench escala
// p/ ms/step pelo tempo de parede). Fora do modo perfil, PHASE é
// só o grid.sync() que já existia. TN_MEGA_OPT é bitmask das
// otimizações abaixo (default: todas; 0 = caminho original):
//   1 attn backward com dK/dV acumulados em shared por tile de j
//     (sem atomicAdd global por linha; flush atômico 1x/elemento)
//   2 attn forward com tile K/V em shared reusado pelos 8 warps
//   4 fast-math (__expf/__tanhf) em atenção/CE/GELU
//   8 elementwise float4, chunks maiores em biasGrad/LN-bwd e
//     split/merge/scatter warp-por-linha (sem div/mod por elemento)
//  16 balanceamento causal da atenção: o stride original
//     (r = warp; r += nwarps, nwarps múltiplo de T) prendia cada
//     warp num t fixo — warp de t=127 fazia 128 iterações/linha e
//     o de t=0 fazia 1, fase limitada pelo pior warp (~2x). Com
//     16, o índice é transposto (bh = idx % (B*H), t = idx/(B*H))
//     e cada warp/block varre t variado. Medido 2026-12-30:
//     atenção fwd+bwd = ~81% do step no perfil (matmul ~10%).
//  32 attn backward warp-por-j (fatia 2026-12-30, attn_bwd era
//     ~57% do step com OPT=31): bloco cobre (bh, tile de t);
//     Q/dY/dQ do tile em shared, dK/dV em registrador por warp
//     (1 atomicAdd shared/par (t,j) em vez de 2), dQ com store
//     comum (tile exclusivo do bloco), flush dK/dV atômico
//     1x/tile. dot[t] segue da passada global prévia.
//  64 como 32, mas dot[t] calculado dentro do bloco (1a passada
//     sobre Q/dY em shared), sem a passada global de dot nem o
//     grid.sync() dela. Implica warp-por-j. No warp-por-j o dot
//     interno também liga sozinho com T >= 256 (medido: ganha na
//     config maior, perde na v1 T=128).
// 128 warp-por-j com 2 j's intercalados por warp (ILP; opt-in:
//     ganhou na config maior com dot interno, inconclusivo na
//     v1 por throttling da sessão). Default: 63.
//     TN_MEGA_SPLITS, no caminho warp-por-j, força o tile de t
//     (8/16/32, se couber na shared); no caminho 1, o nº de
//     fatias de t como antes.
__device__ unsigned long long megaProfAcc[32];
enum MegaProf {
  MP_ZERO = 0, MP_SAMPLE, MP_EMBED, MP_LN_FWD, MP_MATMUL_FWD,
  MP_SPLIT, MP_ATTN_FWD, MP_MERGE, MP_RESID, MP_GELU_FWD, MP_CE,
  MP_MATMUL_BWD, MP_LN_BWD, MP_BIAS_GRAD, MP_GELU_BWD,
  MP_SCATTER_DY, MP_ZERO_DKDV, MP_ATTN_BWD, MP_PACK_DQKV,
  MP_DX_ADD, MP_EMBED_BWD, MP_ADAM, MP_ATTN_DOT, MP_COUNT
};
enum MegaOpt {
  MO_ATTN_BWD_SHARED = 1, MO_ATTN_FWD_TILE = 2,
  MO_FASTMATH = 4, MO_ELEM = 8, MO_BALANCE = 16,
  MO_ATTN_BWD_WARPJ = 32, MO_ATTN_BWD_DOTIN = 64,
  MO_ATTN_BWD_2J = 128
};
#ifndef TN_MEGA_MINBLOCKS
#define TN_MEGA_MINBLOCKS 2
#endif

__device__ __forceinline__ float megaExpf(float x, int fast) {
  return fast ? __expf(x) : expf(x);
}
__device__ __forceinline__ float megaGelu(float x, int fast) {
  float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + (fast ? __tanhf(u) : tanhf(u)));
}
__device__ __forceinline__ float megaGeluDf(float x, int fast) {
  float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  float th = fast ? __tanhf(u) : tanhf(u);
  float du = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x * x);
  return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du;
}
__device__ __forceinline__ int megaChunks(int rows, int opt) {
  // chunks de redução (biasGrad/dgamma): 32 no original deixava só
  // cols*32 threads ativas com loop serial de rows/32; 256 satura
  // o grid residente. Precisa dividir rows (múltiplo de 32).
  if (!(opt & MO_ELEM)) return 32;
  int chunks = 256;
  while (chunks > 32 && rows % chunks != 0) chunks >>= 1;
  return chunks;
}
__device__ void megaAddResidual(float* dst, const float* a,
                                const float* b, int n, int tid,
                                int nthreads, int vec) {
  if (vec && (n & 3) == 0 && ((uintptr_t)dst & 15) == 0 &&
      ((uintptr_t)a & 15) == 0 && ((uintptr_t)b & 15) == 0) {
    float4* d4 = (float4*)dst;
    const float4* a4 = (const float4*)a;
    const float4* b4 = (const float4*)b;
    for (int i = tid; i < n / 4; i += nthreads) {
      float4 x = a4[i], y = b4[i];
      d4[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }
  } else {
    for (int i = tid; i < n; i += nthreads) dst[i] = a[i] + b[i];
  }
}
__device__ void megaAddInplace(float* dst, const float* a, int n,
                               int tid, int nthreads, int vec) {
  if (vec && (n & 3) == 0 && ((uintptr_t)dst & 15) == 0 &&
      ((uintptr_t)a & 15) == 0) {
    float4* d4 = (float4*)dst;
    const float4* a4 = (const float4*)a;
    for (int i = tid; i < n / 4; i += nthreads) {
      float4 x = d4[i], y = a4[i];
      d4[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }
  } else {
    for (int i = tid; i < n; i += nthreads) dst[i] += a[i];
  }
}
__device__ void megaGeluFwd(float* dst, const float* src, int n,
                            int tid, int nthreads, int fast, int vec) {
  if (vec && (n & 3) == 0 && ((uintptr_t)dst & 15) == 0 &&
      ((uintptr_t)src & 15) == 0) {
    float4* d4 = (float4*)dst;
    const float4* s4 = (const float4*)src;
    for (int i = tid; i < n / 4; i += nthreads) {
      float4 x = s4[i];
      d4[i] = make_float4(megaGelu(x.x, fast), megaGelu(x.y, fast),
                          megaGelu(x.z, fast), megaGelu(x.w, fast));
    }
  } else {
    for (int i = tid; i < n; i += nthreads)
      dst[i] = megaGelu(src[i], fast);
  }
}
__device__ void megaGeluBwd(float* dst, const float* pre, int n,
                            int tid, int nthreads, int fast, int vec) {
  if (vec && (n & 3) == 0 && ((uintptr_t)dst & 15) == 0 &&
      ((uintptr_t)pre & 15) == 0) {
    float4* d4 = (float4*)dst;
    const float4* p4 = (const float4*)pre;
    for (int i = tid; i < n / 4; i += nthreads) {
      float4 x = d4[i], y = p4[i];
      d4[i] = make_float4(x.x * megaGeluDf(y.x, fast),
                          x.y * megaGeluDf(y.y, fast),
                          x.z * megaGeluDf(y.z, fast),
                          x.w * megaGeluDf(y.w, fast));
    }
  } else {
    for (int i = tid; i < n; i += nthreads)
      dst[i] *= megaGeluDf(pre[i], fast);
  }
}

// Matmul WMMA (tensor cores FP16, acumulador f32) p/ o megakernel:
// staging f32->half em shared (ativações/pesos mudam a cada step,
// sem cache half), fragmentos 16x16x16, epílogo direto quando não
// há bias/accumulate e via shared 64x64 quando há. RAGGED: staging
// e epílogo predicados p/ shapes não alinhados (ex.: vocab 95);
// float4 só com stride múltiplo de 4 e dentro dos limites.
// splitK>1 (só accumulate): K fatiado entre blocos e epílogo
// atomicAdd — ordem de soma não determinística no gradiente
// (zerado no início do step; cada dW é escrito por uma fase só).
// Medido em examples/mega_wmma_bench.cu (T4, grid residente):
// matmul/step v1 20,8 -> 4,5 ms e config maior 91,1 -> 26,2 ms
// no dispatch híbrido abaixo; erro RMS relativo vs f32 ~2,8e-4,
// menor que o half2 (~3,5e-4: produto arredondado p/ half antes
// de somar; no WMMA o produto half*half é exato em f32).
template <int BM, int BN, int WM, int WN, bool RAGGED = false>
__device__ void matmulWmma(const float* A, const float* Bm, float* Cm,
                               int M, int K, int N, int transA, int transB,
                               int accumulate, const float* bias,
                               int splitK) {
  using namespace nvcuda;
  // staging As[BM][24]+Bs[16][BN+8] half (<=10,5 KiB) OU epílogo
  // epi[64][64] float no megaShmem, nunca ao mesmo tempo
  __half (*As)[24] = reinterpret_cast<__half (*)[24]>(megaShmem);
  __half (*Bs)[BN + 8] =
      reinterpret_cast<__half (*)[BN + 8]>(megaShmem + BM * 24 * 2);
  float (*epi)[64] = reinterpret_cast<float (*)[64]>(megaShmem);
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


// Matmul tiled 64x64 FP16 (tiles half, half2, acumulador
// float32) com register blocking 4x4 por thread (256
// threads, tile K=16): 16 acumuladores em registrador, 8 loads de
// shared por 16 FMA (antes: tile 16x16, 1 acumulador, 2 loads/FMA).
// Loads globais vetorizadas float4 quando a orientação é contígua
// (transA=0 p/ A, transB=0 p/ B) e alinhamento/dims permitem;
// senão scalar com mapeamento coalescido por transposição.
// C[M,N] = A[M,K] @ B[K,N]; transA: A físico é [K,M]; transB: B
// físico é [N,K]. accumulate: C += resultado (senão C = resultado
// + bias[col] se bias != nullptr). Grid-stride sobre tiles+batch.
__device__ void matmulHalf2(const float* A, const float* Bm, float* Cm,
                       int M, int K, int N, int transA, int transB,
                       int accumulate, const float* bias, int batch,
                       int aStride, int bStride, int cStride) {
  __half (*As)[20] = reinterpret_cast<__half (*)[20]>(megaShmem);
  __half (*Bs)[68] =
      reinterpret_cast<__half (*)[68]>(megaShmem + 64 * 20 * 2);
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
      // ---- load A tile [64][16]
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
      // ---- load B tile [16][64]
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


// Dispatch do matmul do megakernel: WMMA quando batch==1 e
// ponteiros 16B (caso de todas as fases; offsets ímpares caem no
// half2). Tile 128x128 só quando há tiles bastantes p/ o grid
// residente (>=128); dW (accumulate) em tile 64x128 + split-K
// (poucos tiles, K=BT: sem fatiar, a maioria dos blocos fica
// ociosa); não alinhado vai p/ variante ragged. Semântica
// idêntica à do matmulHalf2 (bias/accumulate/transposições).
__device__ void matmul(const float* A, const float* Bm, float* Cm,
                       int M, int K, int N, int transA, int transB,
                       int accumulate, const float* bias, int batch,
                       int aStride, int bStride, int cStride) {
  if (batch == 1 && ((uintptr_t)A & 15) == 0 &&
      ((uintptr_t)Bm & 15) == 0 && ((uintptr_t)Cm & 15) == 0) {
    const bool alignedA =
        (M % 64 == 0) && (N % 128 == 0) && (K % 16 == 0);
    if (accumulate) {
      int splitK = K / 256;
      if (splitK > 16) splitK = 16;
      if (splitK < 1) splitK = 1;
      if (alignedA)
        matmulWmma<64, 128, 32, 32>(A, Bm, Cm, M, K, N, transA, transB,
                                    accumulate, bias, splitK);
      else
        matmulWmma<64, 128, 32, 32, true>(A, Bm, Cm, M, K, N, transA,
                                          transB, accumulate, bias,
                                          splitK);
      return;
    }
    if ((M % 128 == 0) && (N % 128 == 0) && (K % 16 == 0) &&
        (M / 128) * (N / 128) >= 128) {
      matmulWmma<128, 128, 64, 32>(A, Bm, Cm, M, K, N, transA, transB,
                                   accumulate, bias, 1);
      return;
    }
    if (alignedA) {
      matmulWmma<64, 128, 32, 32>(A, Bm, Cm, M, K, N, transA, transB,
                                  accumulate, bias, 1);
      return;
    }
    matmulWmma<64, 128, 32, 32, true>(A, Bm, Cm, M, K, N, transA,
                                      transB, accumulate, bias, 1);
    return;
  }
  matmulHalf2(A, Bm, Cm, M, K, N, transA, transB, accumulate, bias,
              batch, aStride, bStride, cStride);
}

__device__ __forceinline__ float warpSum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, o);
  return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ float warpMax(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
  return __shfl_sync(0xffffffffu, v, 0);
}

// LayerNorm warp-por-linha: lane cobre colunas com stride 32
// (acesso coalescido), reduções via shuffle. Antes era 1 thread
// por linha serial, com threads vizinhas em linhas distantes
// (stride C floats) — acesso global não-coalescido.
__device__ void lnForward(const float* x, float* out, float* xhat,
                          float* rstd, const float* gamma,
                          const float* beta, int BT, int C,
                          int tid, int nthreads) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = nthreads >> 5;
  for (int r = warp; r < BT; r += nwarps) {
    const float* xr = x + r * C;
    float s = 0.0f;
    for (int j = lane; j < C; j += 32) s += xr[j];
    float mean = warpSum(s) / C;
    float vs = 0.0f;
    for (int j = lane; j < C; j += 32) {
      float d = xr[j] - mean;
      vs += d * d;
    }
    float rs = rsqrtf(warpSum(vs) / C + 1e-5f);
    if (lane == 0) rstd[r] = rs;
    float* orow = out + r * C;
    float* hrow = xhat + r * C;
    for (int j = lane; j < C; j += 32) {
      float h = (xr[j] - mean) * rs;
      hrow[j] = h;
      orow[j] = h * gamma[j] + beta[j];
    }
  }
}

// dx warp-por-linha + dgamma/dbeta por chunks (32 chunks por
// coluna; idx ordenado por coluna p/ leitura coalescida).
__device__ void lnBackward(const float* dy, const float* xhat,
                           const float* rstd, const float* gamma,
                           float* dx, float* dgamma, float* dbeta,
                           int BT, int C, int tid, int nthreads,
                           int chunks = 32) {
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = nthreads >> 5;
  for (int r = warp; r < BT; r += nwarps) {
    const float* dyr = dy + r * C;
    const float* hr = xhat + r * C;
    float s1 = 0.0f, s2 = 0.0f;
    for (int j = lane; j < C; j += 32) {
      float dg = dyr[j] * gamma[j];
      s1 += dg;
      s2 += dg * hr[j];
    }
    s1 = warpSum(s1);
    s2 = warpSum(s2);
    float scale = rstd[r] / C;
    float* dxr = dx + r * C;
    for (int j = lane; j < C; j += 32)
      dxr[j] = scale * (C * dyr[j] * gamma[j] - s1 - hr[j] * s2);
  }
  for (int idx = tid; idx < C * chunks; idx += nthreads) {
    int col = idx % C;
    int chunk = idx / C;
    float sg = 0.0f, sb = 0.0f;
    for (int r = chunk * (BT / chunks); r < (chunk + 1) * (BT / chunks);
         r++) {
      sg += dy[r * C + col] * xhat[r * C + col];
      sb += dy[r * C + col];
    }
    atomicAdd(&dgamma[col], sg);
    atomicAdd(&dbeta[col], sb);
  }
}

__device__ void biasGrad(const float* dy, float* dbias, int rows,
                         int cols, int tid, int nthreads,
                         int chunks = 32) {
  const int per = rows / chunks;
  // idx ordenado por coluna: threads vizinhas leem colunas
  // vizinhas da mesma linha (coalescido).
  for (int idx = tid; idx < cols * chunks; idx += nthreads) {
    int col = idx % cols;
    int chunk = idx / cols;
    float s = 0.0f;
    for (int r = chunk * per; r < (chunk + 1) * per; r++)
      s += dy[r * cols + col];
    atomicAdd(&dbias[col], s);
  }
}

// Atenção forward com tile K/V em shared: o bloco cobre (bh, 8
// linhas t consecutivas), 1 warp por linha como no original, mas
// K/V de cada tile de j é carregado 1x p/ shared e reusado pelos
// 8 warps (no original cada linha relê K/V inteiros da global).
// Requer HS potência de 2 <= 128 e T múltiplo de 8; senão o
// chamador usa o caminho original. Y sai em [B,H,T,HS] (S_DYH).
__device__ void attnForwardTiled(const float* Q, const float* K,
                                 const float* V, float* Y,
                                 float* probs, int B, int T, int H,
                                 int HS, float attnScale, int fast,
                                 int balance) {
  int jTile = 2048 / HS;
  if (jTile > T) jTile = T;
  float* Ks = (float*)megaShmem;
  float* Vs = Ks + jTile * HS;
  const int tid256 = threadIdx.y * 16 + threadIdx.x;
  const int warp = tid256 >> 5;
  const int lane = tid256 & 31;
  int hsShift = 0;
  while ((1 << hsShift) < HS) hsShift++;
  const int groups = B * H * (T / 8);
  for (int g = blockIdx.x; g < groups; g += gridDim.x) {
    const int tb = balance ? g / (B * H) : g % (T / 8);
    const int bh = balance ? g % (B * H) : g / (T / 8);
    const int t = tb * 8 + warp;
    const float* q = Q + (bh * T + t) * HS;
    float qreg[4], acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < 4; c++) {
      int d = lane + c * 32;
      qreg[c] = d < HS ? q[d] : 0.0f;
    }
    float mx = -1e30f, total = 0.0f;
    const int tMax = tb * 8 + 7;
    for (int j0 = 0; j0 <= tMax; j0 += jTile) {
      const int jn = min(jTile, T - j0);
      for (int i = tid256; i < jn * HS; i += 256) {
        int j = i >> hsShift, d = i & (HS - 1);
        Ks[i] = K[(bh * T + j0 + j) * HS + d];
        Vs[i] = V[(bh * T + j0 + j) * HS + d];
      }
      __syncthreads();
      const int jLim = min(jn, t + 1 - j0);
      for (int j = 0; j < jLim; j++) {
        const float* krow = Ks + j * HS;
        float dot = 0.0f;
        for (int c = 0; c < 4; c++) {
          int d = lane + c * 32;
          if (d < HS) dot += qreg[c] * krow[d];
        }
        float score = warpSum(dot) * attnScale;
        float newMx = fmaxf(mx, score);
        float corr = megaExpf(mx - newMx, fast);
        float e = megaExpf(score - newMx, fast);
        total = total * corr + e;
        const float* vrow = Vs + j * HS;
        for (int c = 0; c < 4; c++) {
          int d = lane + c * 32;
          acc[c] = acc[c] * corr + (d < HS ? e * vrow[d] : 0.0f);
        }
        mx = newMx;
      }
      __syncthreads();
    }
    const int r = bh * T + t;
    probs[r * 2] = mx;
    probs[r * 2 + 1] = total;
    const float inv = 1.0f / total;
    float* y = Y + r * HS;
    for (int c = 0; c < 4; c++) {
      int d = lane + c * 32;
      if (d < HS) y[d] = acc[c] * inv;
    }
  }
}

// Atenção backward com dK/dV em shared: bloco cobre (bh, fatia de
// t); por tile de j, os 8 warps acumulam dk/dv do tile em shared
// (atomicAdd shared, ordem de j rotacionada por warp p/ espalhar
// contenção) e o flush p/ global é 1 atomicAdd por elemento por
// bloco — contra 1 atomicAdd global por (linha, j, d) no original
// (~67M/camada na config v1, com contenção de ~T/2 linhas no
// mesmo endereço). dot[t] vem pré-computado (dotBuf, scratch
// morto nesta fase); dQ parcial por tile vai p/ DQ (linha própria,
// sem atômico). DK/DV precisam estar zerados antes (flush soma).
// Requer HS potência de 2 <= 128; senão caminho original.
__device__ void attnBackwardShared(const float* Q, const float* K,
                                   const float* V, const float* DY,
                                   const float* probs,
                                   const float* dotBuf, float* DQ,
                                   float* DK, float* DV, int B,
                                   int T, int H, int HS,
                                   float attnScale, int fast,
                                   int balance, int splitsOverride) {
  int jTile = 2048 / HS;
  if (jTile > T) jTile = T;
  float* dkS = (float*)megaShmem;
  float* dvS = dkS + jTile * HS;
  const int tid256 = threadIdx.y * 16 + threadIdx.x;
  const int warp = tid256 >> 5;
  const int lane = tid256 & 31;
  int hsShift = 0;
  while ((1 << hsShift) < HS) hsShift++;
  int splits = splitsOverride > 0
                   ? splitsOverride
                   : (2 * (int)gridDim.x) / (B * H);
  if (splits < 1) splits = 1;
  if (splits > T) splits = T;
  const int tChunk = (T + splits - 1) / splits;
  const int assigns = B * H * splits;
  for (int g = blockIdx.x; g < assigns; g += gridDim.x) {
    const int bh = balance ? g % (B * H) : g / splits;
    const int split = balance ? g / (B * H) : g % splits;
    const int tStart = split * tChunk;
    const int tEnd = min(T, tStart + tChunk);
    for (int j0 = 0; j0 < tEnd; j0 += jTile) {
      const int jn = min(jTile, T - j0);
      for (int i = tid256; i < 2 * jn * HS; i += 256)
        ((float*)megaShmem)[i] = 0.0f;
      __syncthreads();
      const int rot = warp * (jn / 8);
      for (int t = tStart + warp; t < tEnd; t += 8) {
        const int r = bh * T + t;
        const float* q = Q + r * HS;
        const float* dy = DY + r * HS;
        float qreg[4], dyreg[4], dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < 4; c++) {
          int d = lane + c * 32;
          qreg[c] = d < HS ? q[d] : 0.0f;
          dyreg[c] = d < HS ? dy[d] : 0.0f;
        }
        const float mx = probs[r * 2];
        const float invTotal = 1.0f / probs[r * 2 + 1];
        const float dot = dotBuf[r];
        for (int jj = 0; jj < jn; jj++) {
          int j = jj + rot;
          if (j >= jn) j -= jn;
          const int gj = j0 + j;
          if (gj > t) continue;
          const float* k = K + (bh * T + gj) * HS;
          const float* v = V + (bh * T + gj) * HS;
          float s1 = 0.0f, s2 = 0.0f;
          for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < HS) {
              s1 += qreg[c] * k[d];
              s2 += dyreg[c] * v[d];
            }
          }
          float p = megaExpf(warpSum(s1) * attnScale - mx, fast) *
                    invTotal;
          float ds = p * (warpSum(s2) - dot) * attnScale;
          for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < HS) {
              dq[c] += ds * k[d];
              atomicAdd(&dkS[j * HS + d], ds * qreg[c]);
              atomicAdd(&dvS[j * HS + d], p * dyreg[c]);
            }
          }
        }
        float* dqOut = DQ + r * HS;
        for (int c = 0; c < 4; c++) {
          int d = lane + c * 32;
          if (d < HS) dqOut[d] = (j0 == 0) ? dq[c] : dqOut[d] + dq[c];
        }
      }
      __syncthreads();
      for (int i = tid256; i < jn * HS; i += 256) {
        int j = i >> hsShift, d = i & (HS - 1);
        atomicAdd(&DK[(bh * T + j0 + j) * HS + d], dkS[i]);
        atomicAdd(&DV[(bh * T + j0 + j) * HS + d], dvS[i]);
      }
      __syncthreads();
    }
  }
}

// Atenção backward warp-por-j: bloco cobre (bh, tile de TT
// linhas t); Q/dY/dQ do tile ficam em shared (stride HS+4 p/
// espalhar os bancos dos atomicAdd de dQ entre warps, ordem de
// tt rotacionada por warp pelo mesmo motivo) e cada warp é dono
// de JJ colunas j, com K/V e dK/dV em registrador — 1 atomicAdd
// shared por par (t,j) (só dQ) contra 2 no caminho por tile de
// j, e nenhum load global por par (Q/dY vêm da shared; K/V são
// lidos 1x por (j,tile)). dQ sai com store comum (o tile é
// exclusivo do bloco); dK/dV flush atômico global 1x por tile
// (DK/DV zerados antes). dot[t] vem de dotBuf (passada global)
// ou, com internalDot, de uma 1a passada do próprio bloco sobre
// Q/dY em shared (lane 0 acumula dotS[tt] atômico; ordem de
// soma não-determinística, como nos outros atomics daqui).
// Tiles de t mais pesados (t maior = mais j) primeiro quando
// balance, p/ a cauda do grid-stride ser leve. Requer HS
// potência de 2 <= 128; TT cai p/ caber nos 16 KiB de shared.
template <int JJ>
__device__ void attnBackwardWarpJ(const float* Q, const float* K,
                                  const float* V, const float* DY,
                                  const float* probs,
                                  const float* dotBuf, float* DQ,
                                  float* DK, float* DV, int B,
                                  int T, int H, int HS,
                                  float attnScale, int fast,
                                  int balance, int internalDot,
                                  int ttOverride) {
  int TT = 32;
  while (TT > 8 && 3 * TT * (HS + 4) + 3 * TT > 4096) TT >>= 1;
  if (ttOverride >= 8 && ttOverride <= 32 &&
      (ttOverride & (ttOverride - 1)) == 0 &&
      3 * ttOverride * (HS + 4) + 3 * ttOverride <= 4096)
    TT = ttOverride;
  const int stride = HS + 4;
  float* Qs = (float*)megaShmem;
  float* DYs = Qs + TT * stride;
  float* DQs = DYs + TT * stride;
  float* mxS = DQs + TT * stride;
  float* invS = mxS + TT;
  float* dotS = invS + TT;
  const int tid256 = threadIdx.y * 16 + threadIdx.x;
  const int warp = tid256 >> 5;
  const int lane = tid256 & 31;
  int hsShift = 0;
  while ((1 << hsShift) < HS) hsShift++;
  const int tiles = (T + TT - 1) / TT;
  const int assigns = B * H * tiles;
  const int rotStep = TT / 8 > 0 ? TT / 8 : 1;
  for (int g = blockIdx.x; g < assigns; g += gridDim.x) {
    const int bh = balance ? g % (B * H) : g / tiles;
    const int tileIdx = balance ? g / (B * H) : g % tiles;
    const int tile = balance ? (tiles - 1 - tileIdx) : tileIdx;
    const int t0 = tile * TT;
    const int tEnd = min(T, t0 + TT);
    for (int i = tid256; i < TT * HS; i += 256) {
      const int tt = i >> hsShift, d = i & (HS - 1);
      const int t = t0 + tt;
      Qs[tt * stride + d] =
          t < T ? Q[(bh * T + t) * HS + d] : 0.0f;
      DYs[tt * stride + d] =
          t < T ? DY[(bh * T + t) * HS + d] : 0.0f;
      DQs[tt * stride + d] = 0.0f;
    }
    if (tid256 < TT) {
      const int t = t0 + tid256;
      if (t < T) {
        const int r = bh * T + t;
        mxS[tid256] = probs[r * 2];
        invS[tid256] = 1.0f / probs[r * 2 + 1];
        dotS[tid256] = internalDot ? 0.0f : dotBuf[r];
      } else {
        mxS[tid256] = 0.0f;
        invS[tid256] = 0.0f;
        dotS[tid256] = 0.0f;
      }
    }
    __syncthreads();
    // passadas sobre j: pass=0 só dot interno (se houver),
    // pass=1 acumula dQ/dK/dV.
    for (int pass = internalDot ? 0 : 1; pass < 2; pass++) {
      for (int jBase = 0; jBase < tEnd; jBase += 8 * JJ) {
        float kreg[JJ][4], vreg[JJ][4];
        float dk[JJ][4], dv[JJ][4];
        int js[JJ];
        #pragma unroll
        for (int jj = 0; jj < JJ; jj++) {
          js[jj] = jBase + jj * 8 + warp;
          #pragma unroll
          for (int c = 0; c < 4; c++) {
            const int d = lane + c * 32;
            const bool ok = js[jj] < tEnd && d < HS;
            kreg[jj][c] =
                ok ? K[(bh * T + js[jj]) * HS + d] : 0.0f;
            vreg[jj][c] =
                ok ? V[(bh * T + js[jj]) * HS + d] : 0.0f;
            dk[jj][c] = 0.0f;
            dv[jj][c] = 0.0f;
          }
        }
        for (int i = 0; i < TT; i++) {
          const int tt = (i + warp * rotStep) & (TT - 1);
          const int t = t0 + tt;
          if (t >= T) continue;
          #pragma unroll
          for (int jj = 0; jj < JJ; jj++) {
            if (js[jj] > t) continue;
            float qv[4], dyv[4];
            float s1 = 0.0f, s2 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
              const int d = lane + c * 32;
              qv[c] = d < HS ? Qs[tt * stride + d] : 0.0f;
              dyv[c] = d < HS ? DYs[tt * stride + d] : 0.0f;
              s1 += qv[c] * kreg[jj][c];
              s2 += dyv[c] * vreg[jj][c];
            }
            const float p =
                megaExpf(warpSum(s1) * attnScale - mxS[tt], fast) *
                invS[tt];
            const float s2sum = warpSum(s2);
            if (pass == 0) {
              if (lane == 0) atomicAdd(&dotS[tt], p * s2sum);
            } else {
              const float ds =
                  p * (s2sum - dotS[tt]) * attnScale;
              #pragma unroll
              for (int c = 0; c < 4; c++) {
                const int d = lane + c * 32;
                if (d < HS) {
                  dk[jj][c] += ds * qv[c];
                  dv[jj][c] += p * dyv[c];
                  atomicAdd(&DQs[tt * stride + d],
                            ds * kreg[jj][c]);
                }
              }
            }
          }
        }
        if (pass == 1) {
          #pragma unroll
          for (int jj = 0; jj < JJ; jj++) {
            if (js[jj] >= tEnd) continue;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
              const int d = lane + c * 32;
              if (d < HS) {
                atomicAdd(&DK[(bh * T + js[jj]) * HS + d],
                          dk[jj][c]);
                atomicAdd(&DV[(bh * T + js[jj]) * HS + d],
                          dv[jj][c]);
              }
            }
          }
        }
      }
      __syncthreads();
    }
    for (int i = tid256; i < TT * HS; i += 256) {
      const int tt = i >> hsShift, d = i & (HS - 1);
      const int t = t0 + tt;
      if (t < T) DQ[(bh * T + t) * HS + d] = DQs[tt * stride + d];
    }
    __syncthreads();
  }
}

}  // namespace mega

__global__ void __launch_bounds__(256, TN_MEGA_MINBLOCKS) megaTrainKernel(const int* corpus, int corpusLen,
                                int vocab, int cfgB, int cfgT,
                                int cfgC, int cfgL, int cfgH,
                                int steps, unsigned seed,
                                float lr, float weightDecay, float* W,
                                float* G, float* M, float* V,
                                float* acts, float* scratch,
                                float* losses, int* idx, int* targets,
                                int* starts, int optFlags,
                                int profOn, int attnSplits) {
  using namespace mega;
  cg::grid_group grid = cg::this_grid();
  const int tid = blockIdx.x * 256 + threadIdx.y * 16 + threadIdx.x;
  const int nthreads = gridDim.x * 256;
  const int fastMath = (optFlags & MO_FASTMATH) ? 1 : 0;
  const int elemVec = (optFlags & MO_ELEM) ? 1 : 0;
  const int balance = (optFlags & MO_BALANCE) ? 1 : 0;
  long long profLast = profOn ? clock64() : 0;
#define PHASE(id)                                                    \
  do {                                                               \
    grid.sync();                                                     \
    if (profOn && tid == 0) {                                        \
      long long now_ = clock64();                                    \
      megaProfAcc[id] += (unsigned long long)(now_ - profLast);      \
      profLast = now_;                                               \
    }                                                                \
  } while (0)
#define PHASE_MARK(id)                                               \
  do {                                                               \
    if (profOn) PHASE(id);                                           \
  } while (0)
  const Cfg cfg{cfgB, cfgT, cfgC, cfgL, cfgH, vocab};
  const int B = cfgB, T = cfgT, C = cfgC, L = cfgL, H = cfgH;
  const int HS = C / H;
  const int BT = B * T;
  const int MLP = 4 * C;
  const int BTC = BT * C;
  const int PROBS = 2 * B * H * T;  // flash (max,soma)/linha
  const int nParams = totalParams(cfg);
  const float attnScale = rsqrtf((float)HS);
  // offsets de parâmetros
  const int tokBase = 0;
  const int posBase = vocab * C;
  const int layerBase = vocab * C + T * C;
  const int lnFBase = layerBase + L * blockParams(C);
  const int P_LN1W = 0, P_LN1B = C;
  const int P_CATTNW = 2 * C, P_CATTNB = 2 * C + 3 * C * C;
  const int P_CPROJW = P_CATTNB + 3 * C;
  const int P_CPROJB = P_CPROJW + C * C;
  const int P_LN2W = P_CPROJB + C, P_LN2B = P_LN2W + C;
  const int P_FCW = P_LN2B + C, P_FCB = P_FCW + 4 * C * C;
  const int P_PROJW = P_FCB + 4 * C, P_PROJB = P_PROJW + 4 * C * C;
  // offsets de ativações por camada
  const int A_X = 0;
  const int A_LN1 = BTC;
  const int A_XH1 = 2 * BTC;
  const int A_QKV = 3 * BTC;
  const int A_Q = 6 * BTC;
  const int A_K = 7 * BTC;
  const int A_V = 8 * BTC;
  const int A_PROBS = 9 * BTC;
  const int A_Y = A_PROBS + PROBS;
  const int A_MID = A_Y + BTC;
  const int A_LN2 = A_MID + BTC;
  const int A_XH2 = A_LN2 + BTC;
  const int A_PRE = A_XH2 + BTC;
  const int A_GELU = A_PRE + 4 * BTC;
  const int A_RSTD1 = A_GELU + 4 * BTC;
  const int A_RSTD2 = A_RSTD1 + BT;
  const int ACT_LAYER = actLayerFloats(cfg);
  const int A_FIN = L * ACT_LAYER;
  const int A_CUR = A_FIN;
  const int A_LNF = A_FIN + BTC;
  const int A_XHF = A_FIN + 2 * BTC;
  const int A_LOGITS = A_FIN + 3 * BTC;
  const int A_RSTDF = A_LOGITS + BT * vocab;
  // offsets de scratch
  const int S_DX = 0;
  const int S_TMP = BTC;
  const int S_DMLP = 2 * BTC;
  const int S_DQKV = 6 * BTC;
  const int S_DQ = S_DQKV + 3 * BTC;
  const int S_DK = S_DQ + BTC;
  const int S_DV = S_DK + BTC;
  const int S_DYH = S_DV + BTC;
  const int S_DLOGITS = S_DYH + BTC;
  const int S_LOSSACC = S_DLOGITS + BT * vocab;

  for (int step = 0; step < steps; step++) {
    // ---- zera gradientes + amostra batch do corpus residente
    if (elemVec && (nParams & 3) == 0 && ((uintptr_t)G & 15) == 0) {
      float4* g4 = (float4*)G;
      const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int i = tid; i < nParams / 4; i += nthreads) g4[i] = z;
    } else {
      for (int i = tid; i < nParams; i += nthreads) G[i] = 0.0f;
    }
    if (tid < B) {
      unsigned s = seed ^ (unsigned)(step + 1) * 2654435761u ^
                   (unsigned)(tid + 1) * 40503u;
      if (s == 0) s = 1;
      s = xorshift32(s);
      starts[tid] = (int)(s % (unsigned)(corpusLen - T - 1));
    }
    if (tid == 0) scratch[S_LOSSACC] = 0.0f;
    PHASE(MP_ZERO);
    for (int i = tid; i < BT; i += nthreads) {
      int start = starts[i / T];
      int t = i % T;
      idx[i] = corpus[start + t];
      targets[i] = corpus[start + t + 1];
    }
    PHASE(MP_SAMPLE);

    // ---- embedding tok+pos -> X da camada 0
    {
      const float* tok = W + tokBase;
      const float* pos = W + posBase;
      float* x = acts + A_X;
      if (elemVec) {
        const int lane = tid & 31, warp = tid >> 5;
        const int nwarps = nthreads >> 5;
        for (int r = warp; r < BT; r += nwarps) {
          const float* tr = tok + idx[r] * C;
          const float* pr = pos + (r % T) * C;
          float* xr = x + r * C;
          for (int j = lane; j < C; j += 32) xr[j] = tr[j] + pr[j];
        }
      } else {
        for (int i = tid; i < BT * C; i += nthreads) {
          int tok_i = idx[i / C];
          int t = (i / C) % T;
          x[i] = tok[tok_i * C + i % C] + pos[t * C + i % C];
        }
      }
    }
    PHASE(MP_EMBED);

    // ---- forward das camadas
    for (int l = 0; l < L; l++) {
      float* act = acts + l * ACT_LAYER;
      const float* p = W + layerBase + l * blockParams(C);
      lnForward(act + A_X, act + A_LN1, act + A_XH1, act + A_RSTD1,
                p + P_LN1W, p + P_LN1B, BT, C, tid, nthreads);
      PHASE(MP_LN_FWD);
      matmul(act + A_LN1, p + P_CATTNW, act + A_QKV, BT, C, 3 * C,
             0, 1, 0, p + P_CATTNB, 1, 0, 0, 0);
      PHASE(MP_MATMUL_FWD);
      // split heads: qkv [B,T,3C] -> q/k/v [B,H,T,HS]
      if (elemVec) {
        const int lane = tid & 31, warp = tid >> 5;
        const int nwarps = nthreads >> 5;
        for (int r = warp; r < BT; r += nwarps) {
          const int b = r / T, t = r % T;
          const float* src = act + A_QKV + r * 3 * C;
          for (int h = 0; h < H; h++) {
            float* q = act + A_Q + ((b * H + h) * T + t) * HS;
            float* k = act + A_K + ((b * H + h) * T + t) * HS;
            float* v = act + A_V + ((b * H + h) * T + t) * HS;
            const float* sh = src + h * HS;
            for (int d = lane; d < HS; d += 32) {
              q[d] = sh[d];
              k[d] = sh[C + d];
              v[d] = sh[2 * C + d];
            }
          }
        }
      } else {
        for (int i = tid; i < BT * C; i += nthreads) {
          int d = i % HS;
          int t = (i / HS) % T;
          int h = (i / (HS * T)) % H;
          int b = i / (HS * T * H);
          int src = (b * T + t) * 3 * C + h * HS + d;
          act[A_Q + i] = act[A_QKV + src];
          act[A_K + i] = act[A_QKV + src + C];
          act[A_V + i] = act[A_QKV + src + 2 * C];
        }
      }
      PHASE(MP_SPLIT);
      // flash attention: softmax online warp-por-linha, sem
      // materializar probs [B,H,T,T]; guarda só (max, soma) por
      // linha p/ o backward recomputar p_j. HS<=128 (4 chunks/lane).
      if ((optFlags & MO_ATTN_FWD_TILE) && HS <= 128 &&
          (HS & (HS - 1)) == 0 && T % 8 == 0) {
        attnForwardTiled(act + A_Q, act + A_K, act + A_V,
                         scratch + S_DYH, act + A_PROBS, B, T, H, HS,
                         attnScale, fastMath, balance);
      } else {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nwarps = nthreads >> 5;
        for (int idx = warp; idx < B * H * T; idx += nwarps) {
          int bh = balance ? idx % (B * H) : idx / T;
          int t = balance ? idx / (B * H) : idx % T;
          int r = bh * T + t;
          const float* q = act + A_Q + (bh * T + t) * HS;
          float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          float mx = -1e30f;
          float total = 0.0f;
          for (int j = 0; j <= t; j++) {
            const float* k = act + A_K + (bh * T + j) * HS;
            float dot = 0.0f;
            for (int d = lane; d < HS; d += 32) dot += q[d] * k[d];
            float score = warpSum(dot) * attnScale;
            float newMx = fmaxf(mx, score);
            float corr = megaExpf(mx - newMx, fastMath);
            float e = megaExpf(score - newMx, fastMath);
            total = total * corr + e;
            const float* v = act + A_V + (bh * T + j) * HS;
            for (int c = 0; c < 4; c++) {
              int d = lane + c * 32;
              acc[c] = acc[c] * corr + (d < HS ? e * v[d] : 0.0f);
            }
            mx = newMx;
          }
          act[A_PROBS + r * 2] = mx;
          act[A_PROBS + r * 2 + 1] = total;
          float inv = 1.0f / total;
          float* y = scratch + S_DYH + (bh * T + t) * HS;
          for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < HS) y[d] = acc[c] * inv;
          }
        }
      }
      PHASE(MP_ATTN_FWD);
      // merge heads: [B,H,T,HS] -> Y [B,T,C]
      if (elemVec) {
        const int lane = tid & 31, warp = tid >> 5;
        const int nwarps = nthreads >> 5;
        for (int r = warp; r < BT; r += nwarps) {
          const int b = r / T, t = r % T;
          float* y = act + A_Y + r * C;
          for (int h = 0; h < H; h++) {
            const float* yh =
                scratch + S_DYH + ((b * H + h) * T + t) * HS;
            for (int d = lane; d < HS; d += 32) y[h * HS + d] = yh[d];
          }
        }
      } else {
        for (int i = tid; i < BT * C; i += nthreads) {
          int d = i % HS;
          int t = (i / HS) % T;
          int h = (i / (HS * T)) % H;
          int b = i / (HS * T * H);
          act[A_Y + (b * T + t) * C + h * HS + d] = scratch[S_DYH + i];
        }
      }
      PHASE(MP_MERGE);
      matmul(act + A_Y, p + P_CPROJW, scratch + S_TMP, BT, C, C,
             0, 1, 0, p + P_CPROJB, 1, 0, 0, 0);
      PHASE(MP_MATMUL_FWD);
      megaAddResidual(act + A_MID, act + A_X, scratch + S_TMP,
                      BT * C, tid, nthreads, elemVec);
      PHASE(MP_RESID);
      lnForward(act + A_MID, act + A_LN2, act + A_XH2, act + A_RSTD2,
                p + P_LN2W, p + P_LN2B, BT, C, tid, nthreads);
      PHASE(MP_LN_FWD);
      matmul(act + A_LN2, p + P_FCW, act + A_PRE, BT, C, MLP,
             0, 1, 0, p + P_FCB, 1, 0, 0, 0);
      PHASE(MP_MATMUL_FWD);
      megaGeluFwd(act + A_GELU, act + A_PRE, BT * MLP, tid, nthreads,
                  fastMath, elemVec);
      PHASE(MP_GELU_FWD);
      matmul(act + A_GELU, p + P_PROJW, scratch + S_TMP, BT, MLP, C,
             0, 1, 0, p + P_PROJB, 1, 0, 0, 0);
      PHASE(MP_MATMUL_FWD);
      float* nextX = (l + 1 < L) ? acts + (l + 1) * ACT_LAYER + A_X
                                 : acts + A_CUR;
      megaAddResidual(nextX, act + A_MID, scratch + S_TMP, BT * C,
                      tid, nthreads, elemVec);
      PHASE(MP_RESID);
    }

    // ---- lnF + cabeça amarrada + cross-entropy (fwd+bwd dos logits)
    {
      const float* p = W + lnFBase;
      lnForward(acts + A_CUR, acts + A_LNF, acts + A_XHF,
                acts + A_RSTDF, p, p + C, BT, C, tid, nthreads);
      PHASE(MP_LN_FWD);
      matmul(acts + A_LNF, W + tokBase, acts + A_LOGITS,
             BT, C, vocab, 0, 1, 0, nullptr, 1, 0, 0, 0);
      PHASE(MP_MATMUL_FWD);
      {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nwarps = nthreads >> 5;
        for (int r = warp; r < BT; r += nwarps) {
          const float* row = acts + A_LOGITS + r * vocab;
          float* drow = scratch + S_DLOGITS + r * vocab;
          float mx = -1e30f;
          for (int j = lane; j < vocab; j += 32)
            mx = fmaxf(mx, row[j]);
          mx = warpMax(mx);
          float total = 0.0f;
          for (int j = lane; j < vocab; j += 32)
            total += megaExpf(row[j] - mx, fastMath);
          total = warpSum(total);
          if (lane == 0)
            atomicAdd(&scratch[S_LOSSACC],
                      (mx + logf(total)) - row[targets[r]]);
          float inv = 1.0f / (total * BT);
          for (int j = lane; j < vocab; j += 32)
            drow[j] = megaExpf(row[j] - mx, fastMath) * inv -
                      (j == targets[r] ? 1.0f / BT : 0.0f);
        }
      }
      PHASE(MP_CE);
      if (tid == 0) losses[step] = scratch[S_LOSSACC] / BT;
    }
    PHASE(MP_CE);

    // ---- backward: cabeça + lnF
    matmul(scratch + S_DLOGITS, acts + A_LNF, G + tokBase,
           vocab, BT, C, 1, 0, 1, nullptr, 1, 0, 0, 0);
    PHASE(MP_MATMUL_BWD);
    matmul(scratch + S_DLOGITS, W + tokBase, scratch + S_TMP,
           BT, vocab, C, 0, 0, 0, nullptr, 1, 0, 0, 0);
    PHASE(MP_MATMUL_BWD);
    lnBackward(scratch + S_TMP, acts + A_XHF, acts + A_RSTDF,
               W + lnFBase, scratch + S_DX,
               G + lnFBase, G + lnFBase + C,
               BT, C, tid, nthreads, megaChunks(BT, optFlags));
    PHASE(MP_LN_BWD);

    // ---- backward das camadas (reverso)
    for (int l = L - 1; l >= 0; l--) {
      float* act = acts + l * ACT_LAYER;
      const float* p = W + layerBase + l * blockParams(C);
      float* g = G + layerBase + l * blockParams(C);
      // MLP: proj
      matmul(scratch + S_DX, act + A_GELU, g + P_PROJW,
             C, BT, MLP, 1, 0, 1, nullptr, 1, 0, 0, 0);
      PHASE(MP_MATMUL_BWD);
      biasGrad(scratch + S_DX, g + P_PROJB, BT, C, tid, nthreads,
               megaChunks(BT, optFlags));
      PHASE_MARK(MP_BIAS_GRAD);
      matmul(scratch + S_DX, p + P_PROJW, scratch + S_DMLP,
             BT, C, MLP, 0, 0, 0, nullptr, 1, 0, 0, 0);
      PHASE(MP_MATMUL_BWD);
      megaGeluBwd(scratch + S_DMLP, act + A_PRE, BT * MLP, tid,
                  nthreads, fastMath, elemVec);
      PHASE(MP_GELU_BWD);
      // MLP: fc
      matmul(scratch + S_DMLP, act + A_LN2, g + P_FCW,
             MLP, BT, C, 1, 0, 1, nullptr, 1, 0, 0, 0);
      PHASE(MP_MATMUL_BWD);
      biasGrad(scratch + S_DMLP, g + P_FCB, BT, MLP, tid, nthreads,
               megaChunks(BT, optFlags));
      PHASE_MARK(MP_BIAS_GRAD);
      matmul(scratch + S_DMLP, p + P_FCW, scratch + S_TMP,
             BT, MLP, C, 0, 0, 0, nullptr, 1, 0, 0, 0);
      PHASE(MP_MATMUL_BWD);
      lnBackward(scratch + S_TMP, act + A_XH2, act + A_RSTD2,
                 p + P_LN2W, scratch + S_DYH, g + P_LN2W, g + P_LN2B,
                 BT, C, tid, nthreads, megaChunks(BT, optFlags));
      PHASE(MP_LN_BWD);
      megaAddInplace(scratch + S_DX, scratch + S_DYH, BT * C, tid,
                     nthreads, elemVec);
      PHASE(MP_DX_ADD);
      // atenção: cProj
      matmul(scratch + S_DX, act + A_Y, g + P_CPROJW,
             C, BT, C, 1, 0, 1, nullptr, 1, 0, 0, 0);
      PHASE(MP_MATMUL_BWD);
      biasGrad(scratch + S_DX, g + P_CPROJB, BT, C, tid, nthreads,
               megaChunks(BT, optFlags));
      PHASE_MARK(MP_BIAS_GRAD);
      matmul(scratch + S_DX, p + P_CPROJW, scratch + S_TMP,
             BT, C, C, 0, 0, 0, nullptr, 1, 0, 0, 0);
      PHASE(MP_MATMUL_BWD);
      // dy [B,T,C] -> DYH [B,H,T,HS]
      if (elemVec) {
        const int lane = tid & 31, warp = tid >> 5;
        const int nwarps = nthreads >> 5;
        for (int r = warp; r < BT; r += nwarps) {
          const int b = r / T, t = r % T;
          const float* dy = scratch + S_TMP + r * C;
          for (int h = 0; h < H; h++) {
            float* yh =
                scratch + S_DYH + ((b * H + h) * T + t) * HS;
            for (int d = lane; d < HS; d += 32) yh[d] = dy[h * HS + d];
          }
        }
      } else {
        for (int i = tid; i < BT * C; i += nthreads) {
          int d = i % HS;
          int t = (i / HS) % T;
          int h = (i / (HS * T)) % H;
          int b = i / (HS * T * H);
          scratch[S_DYH + i] =
              scratch[S_TMP + (b * T + t) * C + h * HS + d];
        }
      }
      PHASE(MP_SCATTER_DY);
      // flash backward: recomputa p_j de (max,soma) guardados;
      // dV/dK acumulam atômico entre linhas, dQ é da própria linha.
      for (int i = tid; i < BT * C; i += nthreads) {
        scratch[S_DK + i] = 0.0f;
        scratch[S_DV + i] = 0.0f;
      }
      PHASE(MP_ZERO_DKDV);
      const int useWarpJ =
          (optFlags & (MO_ATTN_BWD_WARPJ | MO_ATTN_BWD_DOTIN)) &&
          HS <= 128 && (HS & (HS - 1)) == 0;
      // Dot interno: forçado pelo bit 64 e automático no
      // warp-por-j com T >= 256 (medido 2026-12-30: na config
      // maior ele corta a passada global de dot, ~25% do step;
      // na v1 T=128 a passada separada é mais rápida).
      const int dotInternal =
          useWarpJ &&
          ((optFlags & MO_ATTN_BWD_DOTIN) || T >= 256);
      if (((optFlags & MO_ATTN_BWD_SHARED) || useWarpJ) &&
          HS <= 128 && (HS & (HS - 1)) == 0) {
        // dot[t] pré-computado warp-por-linha em S_DQKV (morto
        // nesta fase; o pack de dqkv escreve por cima depois).
        // Com dot interno (64) a passada e o sync dela somem.
        if (!dotInternal) {
          const int lane = tid & 31;
          const int warp = tid >> 5;
          const int nwarps = nthreads >> 5;
          for (int idx = warp; idx < B * H * T; idx += nwarps) {
            const int bh = balance ? idx % (B * H) : idx / T;
            const int t = balance ? idx / (B * H) : idx % T;
            const int r = bh * T + t;
            const float* q = act + A_Q + (bh * T + t) * HS;
            const float* dy = scratch + S_DYH + (bh * T + t) * HS;
            const float mx = act[A_PROBS + r * 2];
            const float invTotal = 1.0f / act[A_PROBS + r * 2 + 1];
            float dot = 0.0f;
            for (int j = 0; j <= t; j++) {
              const float* k = act + A_K + (bh * T + j) * HS;
              const float* v = act + A_V + (bh * T + j) * HS;
              float s1 = 0.0f, s2 = 0.0f;
              for (int d = lane; d < HS; d += 32) {
                s1 += q[d] * k[d];
                s2 += dy[d] * v[d];
              }
              float pp = megaExpf(warpSum(s1) * attnScale - mx,
                                  fastMath) * invTotal;
              dot += pp * warpSum(s2);
            }
            if (lane == 0) scratch[S_DQKV + r] = dot;
          }
          PHASE(MP_ATTN_DOT); // sync real: dotBuf lido por outros blocos
        }
        if (useWarpJ) {
          if (optFlags & MO_ATTN_BWD_2J)
            attnBackwardWarpJ<2>(
                act + A_Q, act + A_K, act + A_V, scratch + S_DYH,
                act + A_PROBS, scratch + S_DQKV, scratch + S_DQ,
                scratch + S_DK, scratch + S_DV, B, T, H, HS,
                attnScale, fastMath, balance, dotInternal,
                attnSplits);
          else
            attnBackwardWarpJ<1>(
                act + A_Q, act + A_K, act + A_V, scratch + S_DYH,
                act + A_PROBS, scratch + S_DQKV, scratch + S_DQ,
                scratch + S_DK, scratch + S_DV, B, T, H, HS,
                attnScale, fastMath, balance, dotInternal,
                attnSplits);
        } else {
          attnBackwardShared(act + A_Q, act + A_K, act + A_V,
                             scratch + S_DYH, act + A_PROBS,
                             scratch + S_DQKV, scratch + S_DQ,
                             scratch + S_DK, scratch + S_DV, B, T, H,
                             HS, attnScale, fastMath, balance,
                             attnSplits);
        }
      } else {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nwarps = nthreads >> 5;
        for (int idx = warp; idx < B * H * T; idx += nwarps) {
          int bh = balance ? idx % (B * H) : idx / T;
          int t = balance ? idx / (B * H) : idx % T;
          int r = bh * T + t;
          const float* q = act + A_Q + (bh * T + t) * HS;
          const float* dy = scratch + S_DYH + (bh * T + t) * HS;
          float mx = act[A_PROBS + r * 2];
          float invTotal = 1.0f / act[A_PROBS + r * 2 + 1];
          // dot = soma_j p_j * (dy . v_j)
          float dot = 0.0f;
          for (int j = 0; j <= t; j++) {
            const float* k = act + A_K + (bh * T + j) * HS;
            const float* v = act + A_V + (bh * T + j) * HS;
            float s1 = 0.0f, s2 = 0.0f;
            for (int d = lane; d < HS; d += 32) {
              s1 += q[d] * k[d];
              s2 += dy[d] * v[d];
            }
            float p = megaExpf(warpSum(s1) * attnScale - mx,
                               fastMath) * invTotal;
            dot += p * warpSum(s2);
          }
          float dq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          for (int j = 0; j <= t; j++) {
            const float* k = act + A_K + (bh * T + j) * HS;
            const float* v = act + A_V + (bh * T + j) * HS;
            float s1 = 0.0f, s2 = 0.0f;
            for (int d = lane; d < HS; d += 32) {
              s1 += q[d] * k[d];
              s2 += dy[d] * v[d];
            }
            float p = megaExpf(warpSum(s1) * attnScale - mx,
                               fastMath) * invTotal;
            float ds = p * (warpSum(s2) - dot) * attnScale;
            float* dk = scratch + S_DK + (bh * T + j) * HS;
            float* dv = scratch + S_DV + (bh * T + j) * HS;
            for (int c = 0; c < 4; c++) {
              int d = lane + c * 32;
              if (d < HS) {
                dq[c] += ds * k[d];
                atomicAdd(&dk[d], ds * q[d]);
                atomicAdd(&dv[d], p * dy[d]);
              }
            }
          }
          float* dqOut = scratch + S_DQ + (bh * T + t) * HS;
          for (int c = 0; c < 4; c++) {
            int d = lane + c * 32;
            if (d < HS) dqOut[d] = dq[c];
          }
        }
      }
      PHASE(MP_ATTN_BWD);
      // monta dqkv [B,T,3C] a partir de dq/dk/dv [B,H,T,HS]
      if (elemVec) {
        const int lane = tid & 31, warp = tid >> 5;
        const int nwarps = nthreads >> 5;
        for (int r = warp; r < BT; r += nwarps) {
          const int b = r / T, t = r % T;
          float* dst = scratch + S_DQKV + r * 3 * C;
          for (int h = 0; h < H; h++) {
            const int base = ((b * H + h) * T + t) * HS;
            float* dh = dst + h * HS;
            for (int d = lane; d < HS; d += 32) {
              dh[d] = scratch[S_DQ + base + d];
              dh[C + d] = scratch[S_DK + base + d];
              dh[2 * C + d] = scratch[S_DV + base + d];
            }
          }
        }
      } else {
        for (int i = tid; i < BT * C; i += nthreads) {
          int d = i % HS;
          int t = (i / HS) % T;
          int h = (i / (HS * T)) % H;
          int b = i / (HS * T * H);
          int dst = (b * T + t) * 3 * C + h * HS + d;
          scratch[S_DQKV + dst] = scratch[S_DQ + i];
          scratch[S_DQKV + dst + C] = scratch[S_DK + i];
          scratch[S_DQKV + dst + 2 * C] = scratch[S_DV + i];
        }
      }
      PHASE(MP_PACK_DQKV);
      matmul(scratch + S_DQKV, act + A_LN1, g + P_CATTNW,
             3 * C, BT, C, 1, 0, 1, nullptr, 1, 0, 0, 0);
      PHASE(MP_MATMUL_BWD);
      biasGrad(scratch + S_DQKV, g + P_CATTNB, BT, 3 * C,
               tid, nthreads, megaChunks(BT, optFlags));
      PHASE_MARK(MP_BIAS_GRAD);
      matmul(scratch + S_DQKV, p + P_CATTNW, scratch + S_TMP,
             BT, 3 * C, C, 0, 0, 0, nullptr, 1, 0, 0, 0);
      PHASE(MP_MATMUL_BWD);
      lnBackward(scratch + S_TMP, act + A_XH1, act + A_RSTD1,
                 p + P_LN1W, scratch + S_DYH, g + P_LN1W, g + P_LN1B,
                 BT, C, tid, nthreads, megaChunks(BT, optFlags));
      PHASE(MP_LN_BWD);
      megaAddInplace(scratch + S_DX, scratch + S_DYH, BT * C, tid,
                     nthreads, elemVec);
      PHASE(MP_DX_ADD);
    }

    // ---- backward dos embeddings
    {
      float* gTok = G + tokBase;
      for (int i = tid; i < BT * C; i += nthreads)
        atomicAdd(&gTok[idx[i / C] * C + i % C], scratch[S_DX + i]);
      float* gPos = G + posBase;
      for (int i = tid; i < T * C; i += nthreads) {
        int t = i / C;
        float s = 0.0f;
        for (int b = 0; b < B; b++)
          s += scratch[S_DX + (b * T + t) * C + i % C];
        gPos[i] += s;
      }
    }
    PHASE(MP_EMBED_BWD);

    // ---- AdamW em todos os parâmetros (como o caminho atual)
    {
      const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
      float bc1 = 1.0f - powf(beta1, (float)(step + 1));
      float bc2 = 1.0f - powf(beta2, (float)(step + 1));
      if (elemVec && (nParams & 3) == 0 &&
          ((uintptr_t)W & 15) == 0 && ((uintptr_t)G & 15) == 0 &&
          ((uintptr_t)M & 15) == 0 && ((uintptr_t)V & 15) == 0) {
        float4* w4 = (float4*)W;
        const float4* g4 = (const float4*)G;
        float4* m4 = (float4*)M;
        float4* v4 = (float4*)V;
        for (int i = tid; i < nParams / 4; i += nthreads) {
          float4 w = w4[i], g = g4[i], m = m4[i], v = v4[i];
          float wp[4] = {w.x, w.y, w.z, w.w};
          float gp[4] = {g.x, g.y, g.z, g.w};
          float mp[4] = {m.x, m.y, m.z, m.w};
          float vp[4] = {v.x, v.y, v.z, v.w};
          for (int c = 0; c < 4; c++) {
            float pv = wp[c] - lr * weightDecay * wp[c];
            float mv = beta1 * mp[c] + (1.0f - beta1) * gp[c];
            float vv = beta2 * vp[c] +
                       (1.0f - beta2) * gp[c] * gp[c];
            mp[c] = mv;
            vp[c] = vv;
            wp[c] = pv - lr * (mv / bc1) / (sqrtf(vv / bc2) + eps);
          }
          w4[i] = make_float4(wp[0], wp[1], wp[2], wp[3]);
          m4[i] = make_float4(mp[0], mp[1], mp[2], mp[3]);
          v4[i] = make_float4(vp[0], vp[1], vp[2], vp[3]);
        }
      } else {
        for (int i = tid; i < nParams; i += nthreads) {
          float pv = W[i] - lr * weightDecay * W[i];
          float gv = G[i];
          float mv = beta1 * M[i] + (1.0f - beta1) * gv;
          float vv = beta2 * V[i] + (1.0f - beta2) * gv * gv;
          M[i] = mv;
          V[i] = vv;
          W[i] = pv - lr * (mv / bc1) / (sqrtf(vv / bc2) + eps);
        }
      }
    }
    PHASE(MP_ADAM);
  }
}

extern "C" {

// Lança o megakernel cooperativo. Retorna 0 em sucesso ou o código
// cudaError_t do lançamento/occupancy; -1 se nenhum bloco couber
// residente (grid cooperativo impossível nesta GPU/config).
// outBlocks (se não-nulo) recebe o tamanho do grid lançado.
int tnCudaMegaTrain(const int* corpus, int corpusLen, int vocab,
                    int batch, int ctx, int embd, int layers,
                    int heads, int steps, unsigned seed, float lr,
                    float weightDecay, float* W, float* G, float* M,
                    float* V, float* acts, float* scratch,
                    float* losses, int* idx, int* targets,
                    int* starts, int* outBlocks) {
  int blocksPerSM = 0;
  cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocksPerSM, (const void*)megaTrainKernel, 256, 0);
  if (err != cudaSuccess) return (int)err;
  int smCount = 0;
  err = cudaDeviceGetAttribute(&smCount,
                               cudaDevAttrMultiProcessorCount, 0);
  if (err != cudaSuccess) return (int)err;
  if (blocksPerSM <= 0 || smCount <= 0) return -1;
  int grid = blocksPerSM * smCount;
  // Override p/ demonstrar/testar o erro de lançamento: com
  // TN_MEGA_BLOCKS=100000 o grid não cabe residente e
  // cudaLaunchCooperativeKernel falha de forma síncrona (nada é
  // lançado, GPU não trava). Sem a variável, grid = occupancy.
  if (const char* env = getenv("TN_MEGA_BLOCKS")) {
    int forced = atoi(env);
    if (forced > 0) grid = forced;
  }
  if (outBlocks) *outBlocks = grid;
  // TN_MEGA_OPT: bitmask de otimizações (default todas; 0 =
  // caminho original). TN_MEGA_PROF=1: perfil por fase.
  int optFlags = 63;  // 31 + warp-por-j (32); ver bits acima
  if (const char* env = getenv("TN_MEGA_OPT")) optFlags = atoi(env);
  int profOn = 0;
  if (const char* env = getenv("TN_MEGA_PROF")) profOn = atoi(env);
  int attnSplits = 0;
  if (const char* env = getenv("TN_MEGA_SPLITS"))
    attnSplits = atoi(env);
  void* args[] = {(void*)&corpus, (void*)&corpusLen, (void*)&vocab,
                  (void*)&batch,  (void*)&ctx,       (void*)&embd,
                  (void*)&layers, (void*)&heads,     (void*)&steps,
                  (void*)&seed,   (void*)&lr,        (void*)&weightDecay,
                  (void*)&W,      (void*)&G,         (void*)&M,
                  (void*)&V,      (void*)&acts,      (void*)&scratch,
                  (void*)&losses, (void*)&idx,       (void*)&targets,
                  (void*)&starts, (void*)&optFlags,  (void*)&profOn,
                  (void*)&attnSplits};
  err = cudaLaunchCooperativeKernel((void*)megaTrainKernel,
                                    dim3(grid), dim3(16, 16), args,
                                    0, 0);
  if (err != cudaSuccess) {
    // Limpa o erro pendente p/ não contaminar chamadas seguintes;
    // o código volta p/ o Nim, que levanta IOError com a mensagem
    // de cudaGetErrorString. Nada ficou rodando na GPU.
    (void)cudaGetLastError();
    return (int)err;
  }
  return (int)cudaGetLastError();
}

// Tamanhos dos buffers fixos p/ o host alocar sem duplicar contas
// (o Nim espelha as fórmulas e confere contra estes valores).
int tnCudaMegaActFloats(int batch, int ctx, int embd, int layers,
                        int heads, int vocab) {
  return mega::actTotalFloats(
      mega::Cfg{batch, ctx, embd, layers, heads, vocab});
}
int tnCudaMegaScratchFloats(int batch, int ctx, int embd, int layers,
                            int heads, int vocab) {
  return mega::scratchTotalFloats(
      mega::Cfg{batch, ctx, embd, layers, heads, vocab});
}
int tnCudaMegaParamFloats(int vocab, int ctx, int embd, int layers) {
  return mega::totalParams(mega::Cfg{0, ctx, embd, layers, 0, vocab});
}

// Perfil por fase (TN_MEGA_PROF=1): ciclos acumulados por fase
// (enum MegaProf em kernels.cu), lidos pelo bench.
int tnCudaMegaProfCount() { return mega::MP_COUNT; }
int tnCudaMegaProfReset() {
  unsigned long long zeros[32] = {};
  return (int)cudaMemcpyToSymbol(mega::megaProfAcc, zeros,
                                 sizeof(zeros));
}
int tnCudaMegaProfRead(unsigned long long* out, int n) {
  if (n > 32) n = 32;
  return (int)cudaMemcpyFromSymbol(out, mega::megaProfAcc,
                                   n * sizeof(unsigned long long));
}

}  // extern "C"
