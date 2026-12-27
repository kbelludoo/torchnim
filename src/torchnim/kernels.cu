// Kernels CUDA do torchnim (float32). Launchers extern "C" chamados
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
#include <cooperative_groups.h>
#include <math.h>
#include <stdlib.h>

namespace {

__device__ __forceinline__ float binop(int op, float x, float y) {
  return op == 0 ? x + y : op == 1 ? x - y : op == 2 ? x * y : x / y;
}

__global__ void binaryKernel(int op, int mode, const float* a,
                             const float* b, float* o, int n, int mod) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int ai = mode == 2 ? i % mod : mode == 4 ? i / mod : i;
  int bi = mode == 1 ? i % mod : mode == 3 ? i / mod : i;
  o[i] = binop(op, a[ai], b[bi]);
}

__global__ void binaryBwdKernel(int op, int mode, const float* a,
                                const float* b, const float* g,
                                float* ga, float* gb, int n, int mod,
                                int needA, int needB) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int ai = mode == 2 ? i % mod : mode == 4 ? i / mod : i;
  int bi = mode == 1 ? i % mod : mode == 3 ? i / mod : i;
  float x = a[ai], y = b[bi], gv = g[i];
  // atomicAdd: no broadcast várias saídas acumulam no mesmo gradiente
  if (needA) {
    float d = (op == 0 || op == 1) ? 1.0f : op == 2 ? y : 1.0f / y;
    atomicAdd(&ga[ai], gv * d);
  }
  if (needB) {
    float d = op == 0 ? 1.0f : op == 1 ? -1.0f : op == 2 ? x
                                                        : -x / (y * y);
    atomicAdd(&gb[bi], gv * d);
  }
}

__device__ __forceinline__ float unaryF(int op, float x, float s) {
  switch (op) {
    case 0: return x > 0 ? x : 0.0f;
    case 1: return 0.5f * x * (1.0f + tanhf(0.7978845608028654f *
                        (x + 0.044715f * x * x * x)));
    case 2: return tanhf(x);
    case 3: return 1.0f / (1.0f + expf(-x));
    case 4: return expf(x);
    case 5: return logf(x);
    case 6: return sqrtf(x);
    case 7: return fabsf(x);
    case 8: return -x;
    case 9: return x + s;
    case 11: return powf(x, s);
    default: return x * s;
  }
}

__device__ __forceinline__ float unaryDf(int op, float x, float s) {
  switch (op) {
    case 0: return x > 0 ? 1.0f : 0.0f;
    case 1: {
      float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
      float th = tanhf(u);
      float du = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x * x);
      return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du;
    }
    case 2: { float t = tanhf(x); return 1.0f - t * t; }
    case 3: { float v = 1.0f / (1.0f + expf(-x)); return v * (1.0f - v); }
    case 4: return expf(x);
    case 5: return 1.0f / x;
    case 6: return 0.5f / sqrtf(x);
    case 7: return x > 0 ? 1.0f : x < 0 ? -1.0f : 0.0f;
    case 8: return -1.0f;
    case 9: return 1.0f;
    case 11: return s * powf(x, s - 1.0f);
    default: return s;
  }
}

__global__ void unaryKernel(int op, const float* a, float* o, int n,
                            float s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = unaryF(op, a[i], s);
}

__global__ void unaryBwdKernel(int op, const float* a, const float* g,
                               float* ga, int n, float s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ga[i] += g[i] * unaryDf(op, a[i], s);
}

__global__ void softmaxKernel(const float* a, float* o, int rows,
                              int last) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* arow = a + r * last;
  float* orow = o + r * last;
  float mx = arow[0];
  for (int j = 1; j < last; j++) mx = fmaxf(mx, arow[j]);
  float total = 0.0f;
  for (int j = 0; j < last; j++) {
    orow[j] = expf(arow[j] - mx);
    total += orow[j];
  }
  float inv = 1.0f / total;
  for (int j = 0; j < last; j++) orow[j] *= inv;
}

__global__ void softmaxBwdKernel(const float* o, const float* g,
                                 float* ga, int rows, int last) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* orow = o + r * last;
  const float* grow = g + r * last;
  float* garow = ga + r * last;
  float dot = 0.0f;
  for (int j = 0; j < last; j++) dot += grow[j] * orow[j];
  for (int j = 0; j < last; j++) garow[j] += orow[j] * (grow[j] - dot);
}

// Matmul com tiling em shared memory. transA/transB cobrem o backward:
//   fwd: C[m,n]  = A[m,k] @ B[k,n]
//   Tb:  GA[m,k] += G[m,n] @ B[k,n]^T   (B lido transposto)
//   Ta:  GB[k,n] += A[m,k]^T @ G[m,n]   (A lido transposto)
constexpr int TILE = 16;

__global__ void matmulKernel(const float* A, const float* B, float* C,
                             int M, int K, int N, int transA, int transB,
                             int accumulate, int aBatchStride = 0,
                             int bBatchStride = 0, int cBatchStride = 0) {
  A += blockIdx.z * aBatchStride;
  B += blockIdx.z * bBatchStride;
  C += blockIdx.z * cBatchStride;
  __shared__ float As[TILE][TILE + 1];
  __shared__ float Bs[TILE][TILE + 1];
  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.0f;
  for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
    int aCol = t * TILE + threadIdx.x;
    int bRow = t * TILE + threadIdx.y;
    // A lógica é [M,K]; se transA, o buffer físico é [K,M]
    As[threadIdx.y][threadIdx.x] =
        (row < M && aCol < K)
            ? (transA ? A[aCol * M + row] : A[row * K + aCol])
            : 0.0f;
    // B lógica é [K,N]; se transB, o buffer físico é [N,K]
    Bs[threadIdx.y][threadIdx.x] =
        (bRow < K && col < N)
            ? (transB ? B[col * K + bRow] : B[bRow * N + col])
            : 0.0f;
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

__global__ void reduceLastKernel(const float* a, float* o, int rows,
                                 int last, float scale) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float s = 0.0f;
  const float* arow = a + r * last;
  for (int j = 0; j < last; j++) s += arow[j];
  o[r] = s * scale;
}

__global__ void reduceAllKernel(const float* a, float* o, int n,
                                float scale) {
  __shared__ float partial[1024];
  int tid = threadIdx.x;
  float s = 0.0f;
  for (int i = tid; i < n; i += blockDim.x) s += a[i];
  partial[tid] = s;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  if (tid == 0) o[0] = partial[0] * scale;
}

__global__ void broadcastGradLastKernel(const float* g, float* ga,
                                        int rows, int last, float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * last) ga[i] += g[i / last] * scale;
}

__global__ void broadcastGradAllKernel(const float* g, float* ga, int n,
                                       float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ga[i] += g[0] * scale;
}

__global__ void fillKernel(float* o, int n, float v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) o[i] = v;
}

__global__ void axpyKernel(float a, const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}

// Cópia strided (contiguous de view na GPU): out[flat] =
// src[offset + soma idx_d * stride_d], até 4 dims.
__global__ void stridedCopyKernel(const float* src, float* dst, int n,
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
__global__ void viewScatterBwdKernel(
    const float* g, float* parentGrad, int n, int vNdim, int vs0, int vs1,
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

__global__ void embeddingKernel(const float* w, const int* idx, float* o,
                                int n, int cols) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * cols) o[i] = w[idx[i / cols] * cols + i % cols];
}

__global__ void embeddingBwdKernel(const float* g, const int* idx,
                                   float* gradW, int n, int cols) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * cols)
    atomicAdd(&gradW[idx[i / cols] * cols + i % cols], g[i]);
}

// Cross-entropy fundida: forward grava a loss média; backward grava
// (softmax - onehot) / rows * gOut, acumulando no grad dos logits.
__global__ void crossEntropyKernel(const float* logits,
                                   const int* targets, float* out,
                                   int rows, int cols) {
  __shared__ float partial[256];
  int tid = threadIdx.x;
  float s = 0.0f;
  for (int r = tid; r < rows; r += blockDim.x) {
    const float* row = logits + r * cols;
    float mx = row[0];
    for (int j = 1; j < cols; j++) mx = fmaxf(mx, row[j]);
    float total = 0.0f;
    for (int j = 0; j < cols; j++) total += expf(row[j] - mx);
    s += (mx + logf(total)) - row[targets[r]];
  }
  partial[tid] = s;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  if (tid == 0) out[0] = partial[0] / rows;
}

__global__ void crossEntropyBwdKernel(const float* logits,
                                      const int* targets,
                                      const float* gOut, float* grad,
                                      int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* row = logits + r * cols;
  float* grow = grad + r * cols;
  float mx = row[0];
  for (int j = 1; j < cols; j++) mx = fmaxf(mx, row[j]);
  float total = 0.0f;
  for (int j = 0; j < cols; j++) total += expf(row[j] - mx);
  float scale = gOut[0] / rows;
  for (int j = 0; j < cols; j++) {
    float p = expf(row[j] - mx) / total;
    grow[j] += scale * (p - (j == targets[r] ? 1.0f : 0.0f));
  }
}

__global__ void adamKernel(float* p, const float* g, float* m, float* v,
                           int n, float lr, float beta1, float beta2,
                           float eps, float weightDecay, float bc1,
                           float bc2, int adamw) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float pv = p[i];
  if (adamw && weightDecay != 0.0f) pv -= lr * weightDecay * pv;
  float gv = g[i];
  if (!adamw && weightDecay != 0.0f) gv += weightDecay * pv;
  float mv = beta1 * m[i] + (1.0f - beta1) * gv;
  float vv = beta2 * v[i] + (1.0f - beta2) * gv * gv;
  m[i] = mv;
  v[i] = vv;
  float mHat = mv / bc1;
  float vHat = vv / bc2;
  p[i] = pv - lr * mHat / (sqrtf(vHat) + eps);
}

int blocksFor(int n) { return (n + 255) / 256; }

}  // namespace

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

}  // extern "C"

// ============================================================ megakernel
// Treino persistente do GPT (config fixa v1: B=32, T=128, C=128,
// L=4, H=4, hs=32, MLP=512, vocab runtime <= 128, float32).
// UM launch cooperativo executa N steps inteiros na GPU: amostragem
// do corpus residente, forward, backward, cross-entropy e AdamW,
// com grid.sync() entre fases. A CPU só sobe corpus/pesos uma vez e
// lê losses/pesos no fim. Sem alocação dentro do kernel: pesos,
// gradientes, m/v do AdamW, ativações e scratch são buffers fixos
// pré-alocados pelo host (layout abaixo, espelhado em mega.nim).
//
// Layout de pesos (float32, concatenado):
//   tokEmb [V*C] | posEmb [T*C] | 4x bloco | lnF [2*C]
//   bloco: ln1 w/b [C,C] | cAttn W [3C,C] b [3C] | cProj W [C,C] b [C]
//          ln2 w/b [C,C] | mlpFc W [4C,C] b [4C] | mlpProj W [C,4C] b [C]
// Layout de ativações por camada (ACT_LAYER floats) e scratch:
//   ver constantes MEGA_ACT_* / MEGA_SCR_* abaixo.

namespace cg = cooperative_groups;

namespace mega {

constexpr int B = 32, T = 128, C = 128, L = 4, H = 4, HS = 32;
constexpr int BT = B * T;              // 4096 tokens
constexpr int MLP = 4 * C;             // 512
constexpr int BLOCK_PARAMS = 198272;   // por camada (ver layout acima)

// ativações por camada
constexpr int A_X = 0;                       // [BT,C] residual in
constexpr int A_LN1 = 524288;                // [BT,C]
constexpr int A_XH1 = 1048576;               // [BT,C] xhat ln1
constexpr int A_QKV = 1572864;               // [BT,3C]
constexpr int A_Q = 3145728;                 // [B*H,T,HS]
constexpr int A_K = 3670016;
constexpr int A_V = 4194304;
constexpr int A_PROBS = 4718592;             // [B*H,T,T]
constexpr int A_Y = 6815744;                 // [BT,C] attn merged
constexpr int A_MID = 7340032;               // [BT,C] residual meio
constexpr int A_LN2 = 7864320;               // [BT,C]
constexpr int A_XH2 = 8388608;               // [BT,C]
constexpr int A_PRE = 8912896;               // [BT,MLP]
constexpr int A_GELU = 11010048;             // [BT,MLP]
constexpr int A_RSTD1 = 13107200;            // [BT]
constexpr int A_RSTD2 = 13111296;            // [BT]
constexpr int ACT_LAYER = 13115392;
constexpr int A_FIN = L * ACT_LAYER;
constexpr int A_CUR = A_FIN;                 // [BT,C] residual final
constexpr int A_LNF = A_FIN + 524288;        // [BT,C]
constexpr int A_XHF = A_FIN + 1048576;       // [BT,C]
constexpr int A_LOGITS = A_FIN + 1572864;    // [BT,128] (vocab<=128)
constexpr int A_RSTDF = A_FIN + 2097152;     // [BT]
constexpr int ACT_TOTAL = A_FIN + 2101248;

// scratch (reusado entre fases, sempre após grid.sync)
constexpr int S_DX = 0;                      // [BT,C] grad residual
constexpr int S_TMP = 524288;                // [BT,C]
constexpr int S_DMLP = 1048576;              // [BT,MLP]
constexpr int S_DPROBS = 3145728;            // [B*H,T,T]
constexpr int S_DQKV = 5242880;              // [BT,3C]
constexpr int S_DQ = 6815744;                // [B*H,T,HS]
constexpr int S_DK = 7340032;
constexpr int S_DV = 7864320;
constexpr int S_DYH = 8388608;               // [B*H,T,HS] / ramo LN
constexpr int S_DLOGITS = 8912896;           // [BT,128]
constexpr int S_LOSSACC = 9437184;           // [1]
constexpr int SCRATCH_TOTAL = 9437185;

// offsets dentro do bloco de parâmetros de uma camada
constexpr int P_LN1W = 0, P_LN1B = 128;
constexpr int P_CATTNW = 256, P_CATTNB = 49408;
constexpr int P_CPROJW = 49792, P_CPROJB = 66176;
constexpr int P_LN2W = 66304, P_LN2B = 66432;
constexpr int P_FCW = 66560, P_FCB = 132096;
constexpr int P_PROJW = 132608, P_PROJB = 198144;
static_assert(P_PROJB + C == BLOCK_PARAMS,
              "layout do bloco nao fecha em BLOCK_PARAMS");

__host__ __device__ __forceinline__ int tokOff(int vocab) { return 0; }
__host__ __device__ __forceinline__ int posOff(int vocab) { return vocab * C; }
__host__ __device__ __forceinline__ int layerOff(int vocab, int l) {
  return vocab * C + T * C + l * BLOCK_PARAMS;
}
__host__ __device__ __forceinline__ int lnFOff(int vocab) {
  return vocab * C + T * C + L * BLOCK_PARAMS;
}
__host__ __device__ __forceinline__ int totalParams(int vocab) {
  return lnFOff(vocab) + 2 * C;
}

__device__ __forceinline__ unsigned xorshift32(unsigned x) {
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  return x;
}

// Matmul tiled 16x16 com grid-stride sobre tiles (batch incluído).
// C[M,N] = A[M,K] @ B[K,N]; transA: A físico é [K,M]; transB: B
// físico é [N,K]. accumulate: C += resultado (senão C = resultado
// + bias[col] se bias != nullptr).
__device__ void matmul(const float* A, const float* Bm, float* Cm,
                       int M, int K, int N, int transA, int transB,
                       int accumulate, const float* bias, int batch,
                       int aStride, int bStride, int cStride) {
  __shared__ float As[16][17];
  __shared__ float Bs[16][17];
  const int tilesM = (M + 15) / 16;
  const int tilesN = (N + 15) / 16;
  const int totalTiles = batch * tilesM * tilesN;
  for (int tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
    int bt = tile / (tilesM * tilesN);
    int rem = tile % (tilesM * tilesN);
    int tm = rem / tilesN;
    int tn = rem % tilesN;
    const float* a = A + bt * aStride;
    const float* b = Bm + bt * bStride;
    float* c = Cm + bt * cStride;
    int row = tm * 16 + threadIdx.y;
    int col = tn * 16 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (K + 15) / 16; t++) {
      int aCol = t * 16 + threadIdx.x;
      int bRow = t * 16 + threadIdx.y;
      As[threadIdx.y][threadIdx.x] =
          (row < M && aCol < K)
              ? (transA ? a[aCol * M + row] : a[row * K + aCol])
              : 0.0f;
      Bs[threadIdx.y][threadIdx.x] =
          (bRow < K && col < N)
              ? (transB ? b[col * K + bRow] : b[bRow * N + col])
              : 0.0f;
      __syncthreads();
      #pragma unroll
      for (int j = 0; j < 16; j++)
        acc += As[threadIdx.y][j] * Bs[j][threadIdx.x];
      __syncthreads();
    }
    if (row < M && col < N) {
      if (accumulate) c[row * N + col] += acc;
      else c[row * N + col] = acc + (bias ? bias[col] : 0.0f);
    }
    __syncthreads();
  }
}

__device__ void lnForward(const float* x, float* out, float* xhat,
                          float* rstd, const float* gamma,
                          const float* beta, int tid, int nthreads) {
  for (int r = tid; r < BT; r += nthreads) {
    const float* xr = x + r * C;
    float mean = 0.0f;
    for (int j = 0; j < C; j++) mean += xr[j];
    mean /= C;
    float var = 0.0f;
    for (int j = 0; j < C; j++) {
      float d = xr[j] - mean;
      var += d * d;
    }
    var /= C;
    float rs = rsqrtf(var + 1e-5f);
    rstd[r] = rs;
    float* orow = out + r * C;
    float* hrow = xhat + r * C;
    for (int j = 0; j < C; j++) {
      float h = (xr[j] - mean) * rs;
      hrow[j] = h;
      orow[j] = h * gamma[j] + beta[j];
    }
  }
}

// dx de uma linha + dgamma/dbeta por chunks (32 chunks por coluna).
__device__ void lnBackward(const float* dy, const float* xhat,
                           const float* rstd, const float* gamma,
                           float* dx, float* dgamma, float* dbeta,
                           int tid, int nthreads) {
  for (int r = tid; r < BT; r += nthreads) {
    const float* dyr = dy + r * C;
    const float* hr = xhat + r * C;
    float s1 = 0.0f, s2 = 0.0f;
    for (int j = 0; j < C; j++) {
      float dg = dyr[j] * gamma[j];
      s1 += dg;
      s2 += dg * hr[j];
    }
    float scale = rstd[r] / C;
    float* dxr = dx + r * C;
    for (int j = 0; j < C; j++)
      dxr[j] = scale * (C * dyr[j] * gamma[j] - s1 - hr[j] * s2);
  }
  for (int idx = tid; idx < C * 32; idx += nthreads) {
    int col = idx / 32;
    int chunk = idx % 32;
    float sg = 0.0f, sb = 0.0f;
    for (int r = chunk * (BT / 32); r < (chunk + 1) * (BT / 32); r++) {
      sg += dy[r * C + col] * xhat[r * C + col];
      sb += dy[r * C + col];
    }
    atomicAdd(&dgamma[col], sg);
    atomicAdd(&dbeta[col], sb);
  }
}

__device__ void biasGrad(const float* dy, float* dbias, int rows,
                         int cols, int tid, int nthreads) {
  const int chunks = 32;
  const int per = rows / chunks;
  for (int idx = tid; idx < cols * chunks; idx += nthreads) {
    int col = idx / chunks;
    int chunk = idx % chunks;
    float s = 0.0f;
    for (int r = chunk * per; r < (chunk + 1) * per; r++)
      s += dy[r * cols + col];
    atomicAdd(&dbias[col], s);
  }
}

}  // namespace mega

__global__ void megaTrainKernel(const int* corpus, int corpusLen,
                                int vocab, int steps, unsigned seed,
                                float lr, float weightDecay, float* W,
                                float* G, float* M, float* V,
                                float* acts, float* scratch,
                                float* losses, int* idx, int* targets,
                                int* starts) {
  using namespace mega;
  cg::grid_group grid = cg::this_grid();
  const int tid = blockIdx.x * 256 + threadIdx.y * 16 + threadIdx.x;
  const int nthreads = gridDim.x * 256;
  const int nParams = totalParams(vocab);
  const float attnScale = 0.17677669529663687f;  // 1/sqrt(32)

  for (int step = 0; step < steps; step++) {
    // ---- zera gradientes + amostra batch do corpus residente
    for (int i = tid; i < nParams; i += nthreads) G[i] = 0.0f;
    if (tid < B) {
      unsigned s = seed ^ (unsigned)(step + 1) * 2654435761u ^
                   (unsigned)(tid + 1) * 40503u;
      if (s == 0) s = 1;
      s = xorshift32(s);
      starts[tid] = (int)(s % (unsigned)(corpusLen - T - 1));
    }
    if (tid == 0) scratch[S_LOSSACC] = 0.0f;
    grid.sync();
    for (int i = tid; i < BT; i += nthreads) {
      int start = starts[i / T];
      int t = i % T;
      idx[i] = corpus[start + t];
      targets[i] = corpus[start + t + 1];
    }
    grid.sync();

    // ---- embedding tok+pos -> X da camada 0
    {
      const float* tok = W + tokOff(vocab);
      const float* pos = W + posOff(vocab);
      float* x = acts + A_X;
      for (int i = tid; i < BT * C; i += nthreads) {
        int tok_i = idx[i / C];
        int t = (i / C) % T;
        x[i] = tok[tok_i * C + i % C] + pos[t * C + i % C];
      }
    }
    grid.sync();

    // ---- forward das camadas
    for (int l = 0; l < L; l++) {
      float* act = acts + l * ACT_LAYER;
      const float* p = W + layerOff(vocab, l);
      lnForward(act + A_X, act + A_LN1, act + A_XH1, act + A_RSTD1,
                p + P_LN1W, p + P_LN1B, tid, nthreads);
      grid.sync();
      matmul(act + A_LN1, p + P_CATTNW, act + A_QKV, BT, C, 3 * C,
             0, 1, 0, p + P_CATTNB, 1, 0, 0, 0);
      grid.sync();
      // split heads: qkv [B,T,3C] -> q/k/v [B,H,T,HS]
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
      grid.sync();
      matmul(act + A_Q, act + A_K, act + A_PROBS, T, HS, T,
             0, 1, 0, nullptr, B * H, T * HS, T * HS, T * T);
      grid.sync();
      // softmax causal com escala, in-place em PROBS
      for (int r = tid; r < B * H * T; r += nthreads) {
        int t = r % T;
        float* row = act + A_PROBS + r * T;
        float mx = -1e30f;
        for (int j = 0; j <= t; j++)
          mx = fmaxf(mx, row[j] * attnScale);
        float total = 0.0f;
        for (int j = 0; j < T; j++) {
          float e = j <= t ? expf(row[j] * attnScale - mx) : 0.0f;
          row[j] = e;
          total += e;
        }
        float inv = 1.0f / total;
        for (int j = 0; j < T; j++) row[j] *= inv;
      }
      grid.sync();
      matmul(act + A_PROBS, act + A_V, scratch + S_DYH, T, T, HS,
             0, 0, 0, nullptr, B * H, T * T, T * HS, T * HS);
      grid.sync();
      // merge heads: [B,H,T,HS] -> Y [B,T,C]
      for (int i = tid; i < BT * C; i += nthreads) {
        int d = i % HS;
        int t = (i / HS) % T;
        int h = (i / (HS * T)) % H;
        int b = i / (HS * T * H);
        act[A_Y + (b * T + t) * C + h * HS + d] = scratch[S_DYH + i];
      }
      grid.sync();
      matmul(act + A_Y, p + P_CPROJW, scratch + S_TMP, BT, C, C,
             0, 1, 0, p + P_CPROJB, 1, 0, 0, 0);
      grid.sync();
      for (int i = tid; i < BT * C; i += nthreads)
        act[A_MID + i] = act[A_X + i] + scratch[S_TMP + i];
      grid.sync();
      lnForward(act + A_MID, act + A_LN2, act + A_XH2, act + A_RSTD2,
                p + P_LN2W, p + P_LN2B, tid, nthreads);
      grid.sync();
      matmul(act + A_LN2, p + P_FCW, act + A_PRE, BT, C, MLP,
             0, 1, 0, p + P_FCB, 1, 0, 0, 0);
      grid.sync();
      for (int i = tid; i < BT * MLP; i += nthreads)
        act[A_GELU + i] = unaryF(1, act[A_PRE + i], 0.0f);
      grid.sync();
      matmul(act + A_GELU, p + P_PROJW, scratch + S_TMP, BT, MLP, C,
             0, 1, 0, p + P_PROJB, 1, 0, 0, 0);
      grid.sync();
      float* nextX = (l + 1 < L) ? acts + (l + 1) * ACT_LAYER + A_X
                                 : acts + A_CUR;
      for (int i = tid; i < BT * C; i += nthreads)
        nextX[i] = act[A_MID + i] + scratch[S_TMP + i];
      grid.sync();
    }

    // ---- lnF + cabeça amarrada + cross-entropy (fwd+bwd dos logits)
    {
      const float* p = W + lnFOff(vocab);
      lnForward(acts + A_CUR, acts + A_LNF, acts + A_XHF,
                acts + A_RSTDF, p, p + C, tid, nthreads);
      grid.sync();
      matmul(acts + A_LNF, W + tokOff(vocab), acts + A_LOGITS,
             BT, C, vocab, 0, 1, 0, nullptr, 1, 0, 0, 0);
      grid.sync();
      for (int r = tid; r < BT; r += nthreads) {
        const float* row = acts + A_LOGITS + r * vocab;
        float* drow = scratch + S_DLOGITS + r * vocab;
        float mx = row[0];
        for (int j = 1; j < vocab; j++) mx = fmaxf(mx, row[j]);
        float total = 0.0f;
        for (int j = 0; j < vocab; j++) total += expf(row[j] - mx);
        atomicAdd(&scratch[S_LOSSACC],
                  (mx + logf(total)) - row[targets[r]]);
        float inv = 1.0f / (total * BT);
        for (int j = 0; j < vocab; j++)
          drow[j] = expf(row[j] - mx) * inv -
                    (j == targets[r] ? 1.0f / BT : 0.0f);
      }
      grid.sync();
      if (tid == 0) losses[step] = scratch[S_LOSSACC] / BT;
    }
    grid.sync();

    // ---- backward: cabeça + lnF
    matmul(scratch + S_DLOGITS, acts + A_LNF, G + tokOff(vocab),
           vocab, BT, C, 1, 0, 1, nullptr, 1, 0, 0, 0);
    grid.sync();
    matmul(scratch + S_DLOGITS, W + tokOff(vocab), scratch + S_TMP,
           BT, vocab, C, 0, 0, 0, nullptr, 1, 0, 0, 0);
    grid.sync();
    lnBackward(scratch + S_TMP, acts + A_XHF, acts + A_RSTDF,
               W + lnFOff(vocab), scratch + S_DX,
               G + lnFOff(vocab), G + lnFOff(vocab) + C,
               tid, nthreads);
    grid.sync();

    // ---- backward das camadas (reverso)
    for (int l = L - 1; l >= 0; l--) {
      float* act = acts + l * ACT_LAYER;
      const float* p = W + layerOff(vocab, l);
      float* g = G + layerOff(vocab, l);
      // MLP: proj
      matmul(scratch + S_DX, act + A_GELU, g + P_PROJW,
             C, BT, MLP, 1, 0, 1, nullptr, 1, 0, 0, 0);
      grid.sync();
      biasGrad(scratch + S_DX, g + P_PROJB, BT, C, tid, nthreads);
      matmul(scratch + S_DX, p + P_PROJW, scratch + S_DMLP,
             BT, C, MLP, 0, 0, 0, nullptr, 1, 0, 0, 0);
      grid.sync();
      for (int i = tid; i < BT * MLP; i += nthreads)
        scratch[S_DMLP + i] *=
            unaryDf(1, act[A_PRE + i], 0.0f);
      grid.sync();
      // MLP: fc
      matmul(scratch + S_DMLP, act + A_LN2, g + P_FCW,
             MLP, BT, C, 1, 0, 1, nullptr, 1, 0, 0, 0);
      grid.sync();
      biasGrad(scratch + S_DMLP, g + P_FCB, BT, MLP, tid, nthreads);
      matmul(scratch + S_DMLP, p + P_FCW, scratch + S_TMP,
             BT, MLP, C, 0, 0, 0, nullptr, 1, 0, 0, 0);
      grid.sync();
      lnBackward(scratch + S_TMP, act + A_XH2, act + A_RSTD2,
                 p + P_LN2W, scratch + S_DYH, g + P_LN2W, g + P_LN2B,
                 tid, nthreads);
      grid.sync();
      for (int i = tid; i < BT * C; i += nthreads)
        scratch[S_DX + i] += scratch[S_DYH + i];
      grid.sync();
      // atenção: cProj
      matmul(scratch + S_DX, act + A_Y, g + P_CPROJW,
             C, BT, C, 1, 0, 1, nullptr, 1, 0, 0, 0);
      grid.sync();
      biasGrad(scratch + S_DX, g + P_CPROJB, BT, C, tid, nthreads);
      matmul(scratch + S_DX, p + P_CPROJW, scratch + S_TMP,
             BT, C, C, 0, 0, 0, nullptr, 1, 0, 0, 0);
      grid.sync();
      // dy [B,T,C] -> DYH [B,H,T,HS]
      for (int i = tid; i < BT * C; i += nthreads) {
        int d = i % HS;
        int t = (i / HS) % T;
        int h = (i / (HS * T)) % H;
        int b = i / (HS * T * H);
        scratch[S_DYH + i] =
            scratch[S_TMP + (b * T + t) * C + h * HS + d];
      }
      grid.sync();
      matmul(scratch + S_DYH, act + A_V, scratch + S_DPROBS,
             T, HS, T, 0, 1, 0, nullptr, B * H, T * HS, T * HS, T * T);
      grid.sync();
      matmul(act + A_PROBS, scratch + S_DYH, scratch + S_DV,
             T, T, HS, 1, 0, 0, nullptr, B * H, T * T, T * HS, T * HS);
      grid.sync();
      // softmax backward causal com escala, in-place em DPROBS
      for (int r = tid; r < B * H * T; r += nthreads) {
        int t = r % T;
        const float* prow = act + A_PROBS + r * T;
        float* drow = scratch + S_DPROBS + r * T;
        float dot = 0.0f;
        for (int j = 0; j <= t; j++) dot += drow[j] * prow[j];
        for (int j = 0; j < T; j++)
          drow[j] = j <= t ? prow[j] * (drow[j] - dot) * attnScale
                           : 0.0f;
      }
      grid.sync();
      matmul(scratch + S_DPROBS, act + A_K, scratch + S_DQ,
             T, T, HS, 0, 0, 0, nullptr, B * H, T * T, T * HS, T * HS);
      grid.sync();
      matmul(scratch + S_DPROBS, act + A_Q, scratch + S_DK,
             T, T, HS, 1, 0, 0, nullptr, B * H, T * T, T * HS, T * HS);
      grid.sync();
      // monta dqkv [B,T,3C] a partir de dq/dk/dv [B,H,T,HS]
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
      grid.sync();
      matmul(scratch + S_DQKV, act + A_LN1, g + P_CATTNW,
             3 * C, BT, C, 1, 0, 1, nullptr, 1, 0, 0, 0);
      grid.sync();
      biasGrad(scratch + S_DQKV, g + P_CATTNB, BT, 3 * C,
               tid, nthreads);
      matmul(scratch + S_DQKV, p + P_CATTNW, scratch + S_TMP,
             BT, 3 * C, C, 0, 0, 0, nullptr, 1, 0, 0, 0);
      grid.sync();
      lnBackward(scratch + S_TMP, act + A_XH1, act + A_RSTD1,
                 p + P_LN1W, scratch + S_DYH, g + P_LN1W, g + P_LN1B,
                 tid, nthreads);
      grid.sync();
      for (int i = tid; i < BT * C; i += nthreads)
        scratch[S_DX + i] += scratch[S_DYH + i];
      grid.sync();
    }

    // ---- backward dos embeddings
    {
      float* gTok = G + tokOff(vocab);
      for (int i = tid; i < BT * C; i += nthreads)
        atomicAdd(&gTok[idx[i / C] * C + i % C], scratch[S_DX + i]);
      float* gPos = G + posOff(vocab);
      for (int i = tid; i < T * C; i += nthreads) {
        int t = i / C;
        float s = 0.0f;
        for (int b = 0; b < B; b++)
          s += scratch[S_DX + (b * T + t) * C + i % C];
        gPos[i] += s;
      }
    }
    grid.sync();

    // ---- AdamW em todos os parâmetros (como o caminho atual)
    {
      const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
      float bc1 = 1.0f - powf(beta1, (float)(step + 1));
      float bc2 = 1.0f - powf(beta2, (float)(step + 1));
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
    grid.sync();
  }
}

extern "C" {

// Lança o megakernel cooperativo. Retorna 0 em sucesso ou o código
// cudaError_t do lançamento/occupancy; -1 se nenhum bloco couber
// residente (grid cooperativo impossível nesta GPU/config).
// outBlocks (se não-nulo) recebe o tamanho do grid lançado.
int tnCudaMegaTrain(const int* corpus, int corpusLen, int vocab,
                    int steps, unsigned seed, float lr,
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
  void* args[] = {(void*)&corpus, (void*)&corpusLen, (void*)&vocab,
                  (void*)&steps,  (void*)&seed,      (void*)&lr,
                  (void*)&weightDecay, (void*)&W,    (void*)&G,
                  (void*)&M,      (void*)&V,         (void*)&acts,
                  (void*)&scratch, (void*)&losses,   (void*)&idx,
                  (void*)&targets, (void*)&starts};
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

// Tamanhos dos buffers fixos p/ o host alocar sem duplicar contas.
int tnCudaMegaActFloats() { return mega::ACT_TOTAL; }
int tnCudaMegaScratchFloats() { return mega::SCRATCH_TOTAL; }
int tnCudaMegaParamFloats(int vocab) {
  return mega::totalParams(vocab);
}

}  // extern "C"
