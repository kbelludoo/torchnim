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
#include <math.h>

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
