## torchnim/optim — SGD (com momentum) e Adam/AdamW, como torch.optim.
## Adam/AdamW rodam na GPU quando o parâmetro está na GPU (estado m/v
## mora na GPU, gradiente lido direto do gradDev). O SGD com momentum
## ainda é CPU; na GPU use `sgdStep` (sem momentum) ou AdamW.
import std/math
import ./tensor
import ./cuda as cudabackend

# Kernels CPU em C emitido (mesmo motivo do elementwise em tensor.nim:
# restrict + laço especializado por variante deixa o compilador
# vetorizar; o laço Nim escalar com matemática float64 por elemento
# custava ~50 cpu_ms num AdamW f32 de 4M). A fórmula é a mesma do
# laço antigo, na mesma ordem: Adam calcula em float64 e arredonda
# m/v/data para T ao gravar; SGD calcula em T. Branches de
# momentum/weightDecay/adamw são resolvidos fora do laço.
{.emit: """
#include <math.h>
#define TN_SGD_LOOP(T, WD, MOM) \
  for (int i = 0; i < n; i++) { \
    T g = grad[i]; \
    if (WD) g += wd * data[i]; \
    if (MOM) { vel[i] = mom * vel[i] + g; g = vel[i]; } \
    data[i] -= lr * g; \
  }
#define TN_SGD(T, NAME) \
static void NAME(T* __restrict__ data, const T* __restrict__ grad, \
                 T* __restrict__ vel, int n, T lr, T mom, T wd) { \
  if (wd != (T)0 && mom != (T)0) { TN_SGD_LOOP(T, 1, 1) } \
  else if (mom != (T)0) { TN_SGD_LOOP(T, 0, 1) } \
  else if (wd != (T)0) { TN_SGD_LOOP(T, 1, 0) } \
  else { TN_SGD_LOOP(T, 0, 0) } \
}
TN_SGD(float, tn_sgd_f32)
TN_SGD(double, tn_sgd_f64)
/* mode: 0 = sem decay, 1 = AdamW (decay desacoplado antes),
   2 = L2 no gradiente. decay = (T)(lr*wd) no modo 1. */
#define TN_ADAM_LOOP(T, MODE) \
  for (int i = 0; i < n; i++) { \
    if (MODE == 1) data[i] -= decay * data[i]; \
    double g = (double)grad[i]; \
    if (MODE == 2) g += wd * (double)data[i]; \
    m[i] = (T)(b1 * (double)m[i] + (1.0 - b1) * g); \
    v[i] = (T)(b2 * (double)v[i] + (1.0 - b2) * g * g); \
    double mHat = (double)m[i] / bc1; \
    double vHat = (double)v[i] / bc2; \
    data[i] -= (T)(lr * mHat / (sqrt(vHat) + eps)); \
  }
#define TN_ADAM(T, NAME) \
static void NAME(T* __restrict__ data, const T* __restrict__ grad, \
                 T* __restrict__ m, T* __restrict__ v, int n, \
                 double lr, double b1, double b2, double eps, \
                 double wd, T decay, double bc1, double bc2, \
                 int mode) { \
  if (mode == 1) { TN_ADAM_LOOP(T, 1) } \
  else if (mode == 2) { TN_ADAM_LOOP(T, 2) } \
  else { TN_ADAM_LOOP(T, 0) } \
}
TN_ADAM(double, tn_adam_f64)
/* Adam f32 AVX2 em float32 (como o PyTorch; a formula float64
   por elemento custava ~2,4 ms/1M params local mesmo paralela).
   Diferenca contra a versao float64 ~1e-7 relativo. */
#if defined(__AVX2__) && !defined(_MSC_VER)
#include <immintrin.h>
static void tn_adam_f32(float* __restrict__ data,
    const float* __restrict__ grad, float* __restrict__ m,
    float* __restrict__ v, int n, double lr, double b1, double b2,
    double eps, double wd, float decay, double bc1, double bc2,
    int mode) {
  __m256 vb1 = _mm256_set1_ps((float)b1);
  __m256 v1mb1 = _mm256_set1_ps((float)(1.0 - b1));
  __m256 vb2 = _mm256_set1_ps((float)b2);
  __m256 v1mb2 = _mm256_set1_ps((float)(1.0 - b2));
  __m256 vlr = _mm256_set1_ps((float)lr);
  __m256 veps = _mm256_set1_ps((float)eps);
  __m256 vibc1 = _mm256_set1_ps((float)(1.0 / bc1));
  __m256 vibc2 = _mm256_set1_ps((float)(1.0 / bc2));
  __m256 vwd = _mm256_set1_ps((float)wd);
  __m256 vdecay = _mm256_set1_ps(decay);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 d = _mm256_loadu_ps(data + i);
    if (mode == 1) d = _mm256_fnmadd_ps(vdecay, d, d);
    __m256 g = _mm256_loadu_ps(grad + i);
    if (mode == 2) g = _mm256_fmadd_ps(vwd, d, g);
    __m256 mm = _mm256_fmadd_ps(v1mb1, g,
                 _mm256_mul_ps(vb1, _mm256_loadu_ps(m + i)));
    __m256 vv = _mm256_fmadd_ps(v1mb2, _mm256_mul_ps(g, g),
                 _mm256_mul_ps(vb2, _mm256_loadu_ps(v + i)));
    _mm256_storeu_ps(m + i, mm);
    _mm256_storeu_ps(v + i, vv);
    __m256 mHat = _mm256_mul_ps(mm, vibc1);
    __m256 vHat = _mm256_mul_ps(vv, vibc2);
    __m256 upd = _mm256_div_ps(_mm256_mul_ps(vlr, mHat),
                   _mm256_add_ps(_mm256_sqrt_ps(vHat), veps));
    _mm256_storeu_ps(data + i, _mm256_sub_ps(d, upd));
  }
  for (; i < n; i++) {
    if (mode == 1) data[i] -= decay * data[i];
    float g = grad[i];
    if (mode == 2) g += (float)wd * data[i];
    m[i] = (float)b1 * m[i] + (float)(1.0 - b1) * g;
    v[i] = (float)b2 * v[i] + (float)(1.0 - b2) * g * g;
    float mHat = m[i] / (float)bc1;
    float vHat = v[i] / (float)bc2;
    data[i] -= (float)lr * mHat / (sqrtf(vHat) + (float)eps);
  }
}
#else
TN_ADAM(float, tn_adam_f32)
#endif
/* Paralelo por faixas (antes serial: Adam 1M params dominava o
   step BitLinear 256x1024 Kaggle, 19,0 ms contra 12,6 do Linear
   float+Adam do PyTorch). Formula identica por elemento. */
typedef void (*tn_opt_task_fn)(void* ctx, int task);
void tn_parfor(tn_opt_task_fn fn, void* ctx, int ntasks,
               long long work);
int tn_gemm_threads(void);
typedef struct {
  float* data; const float* grad; float* m; float* v;
  int n, chunk, mode; double lr, b1, b2, eps, wd, bc1, bc2;
  float decay;
} tn_adam_f32_ctx;
static void tn_adam_f32_task(void* vctx, int task) {
  tn_adam_f32_ctx* c = (tn_adam_f32_ctx*)vctx;
  int begin = task * c->chunk;
  int end = begin + c->chunk < c->n ? begin + c->chunk : c->n;
  if (begin < end)
    tn_adam_f32(c->data + begin, c->grad + begin, c->m + begin,
                c->v + begin, end - begin, c->lr, c->b1, c->b2,
                c->eps, c->wd, c->decay, c->bc1, c->bc2, c->mode);
}
static void tn_adam_f32_par(float* data, const float* grad, float* m,
    float* v, int n, double lr, double b1, double b2, double eps,
    double wd, float decay, double bc1, double bc2, int mode) {
  tn_adam_f32_ctx ctx;
  ctx.data = data; ctx.grad = grad; ctx.m = m; ctx.v = v;
  ctx.n = n; ctx.mode = mode; ctx.lr = lr; ctx.b1 = b1;
  ctx.b2 = b2; ctx.eps = eps; ctx.wd = wd; ctx.bc1 = bc1;
  ctx.bc2 = bc2; ctx.decay = decay;
  int want = tn_gemm_threads() * 4;
  if (want < 1) want = 1;
  ctx.chunk = (n + want - 1) / want;
  if (ctx.chunk < 1) ctx.chunk = 1;
  tn_parfor(tn_adam_f32_task, &ctx, (n + ctx.chunk - 1) / ctx.chunk,
            (long long)n * 4);
}
typedef struct {
  double* data; const double* grad; double* m; double* v;
  int n, chunk, mode; double lr, b1, b2, eps, wd, bc1, bc2, decay;
} tn_adam_f64_ctx;
static void tn_adam_f64_task(void* vctx, int task) {
  tn_adam_f64_ctx* c = (tn_adam_f64_ctx*)vctx;
  int begin = task * c->chunk;
  int end = begin + c->chunk < c->n ? begin + c->chunk : c->n;
  if (begin < end)
    tn_adam_f64(c->data + begin, c->grad + begin, c->m + begin,
                c->v + begin, end - begin, c->lr, c->b1, c->b2,
                c->eps, c->wd, c->decay, c->bc1, c->bc2, c->mode);
}
static void tn_adam_f64_par(double* data, const double* grad,
    double* m, double* v, int n, double lr, double b1, double b2,
    double eps, double wd, double decay, double bc1, double bc2,
    int mode) {
  tn_adam_f64_ctx ctx;
  ctx.data = data; ctx.grad = grad; ctx.m = m; ctx.v = v;
  ctx.n = n; ctx.mode = mode; ctx.lr = lr; ctx.b1 = b1;
  ctx.b2 = b2; ctx.eps = eps; ctx.wd = wd; ctx.bc1 = bc1;
  ctx.bc2 = bc2; ctx.decay = decay;
  int want = tn_gemm_threads() * 4;
  if (want < 1) want = 1;
  ctx.chunk = (n + want - 1) / want;
  if (ctx.chunk < 1) ctx.chunk = 1;
  tn_parfor(tn_adam_f64_task, &ctx, (n + ctx.chunk - 1) / ctx.chunk,
            (long long)n * 4);
}
#define TN_SGD_PAR(T, NAME, IMPL) \
typedef struct { T* data; const T* grad; T* vel; int n, chunk; \
                 T lr, mom, wd; } NAME##_ctx; \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->n ? begin + c->chunk : c->n; \
  if (begin < end) \
    IMPL(c->data + begin, c->grad + begin, c->vel + begin, \
         end - begin, c->lr, c->mom, c->wd); \
} \
static void NAME(T* data, const T* grad, T* vel, int n, T lr, \
                 T mom, T wd) { \
  NAME##_ctx ctx; \
  ctx.data = data; ctx.grad = grad; ctx.vel = vel; ctx.n = n; \
  ctx.lr = lr; ctx.mom = mom; ctx.wd = wd; \
  int want = tn_gemm_threads() * 4; \
  if (want < 1) want = 1; \
  ctx.chunk = (n + want - 1) / want; \
  if (ctx.chunk < 1) ctx.chunk = 1; \
  tn_parfor(NAME##_task, &ctx, (n + ctx.chunk - 1) / ctx.chunk, \
            (long long)n * 4); \
}
TN_SGD_PAR(float, tn_sgd_f32_par, tn_sgd_f32)
TN_SGD_PAR(double, tn_sgd_f64_par, tn_sgd_f64)
""".}

proc tnSgdF32(data, grad, vel: ptr UncheckedArray[float32], n: cint,
              lr, mom, wd: float32) {.importc: "tn_sgd_f32_par", nodecl.}
proc tnSgdF64(data, grad, vel: ptr UncheckedArray[float64], n: cint,
              lr, mom, wd: float64) {.importc: "tn_sgd_f64_par", nodecl.}
proc tnAdamF32(data, grad, m, v: ptr UncheckedArray[float32], n: cint,
               lr, b1, b2, eps, wd: float64, decay: float32,
               bc1, bc2: float64, mode: cint)
  {.importc: "tn_adam_f32_par", nodecl.}
proc tnAdamF64(data, grad, m, v: ptr UncheckedArray[float64], n: cint,
               lr, b1, b2, eps, wd, decay, bc1, bc2: float64,
               mode: cint) {.importc: "tn_adam_f64_par", nodecl.}

type
  SGD*[T: float32 | float64] = object
    params*: seq[Tensor[T]]
    lr*: float64
    momentum*: float64
    weightDecay*: float64
    velocity: seq[seq[T]]

  Adam*[T: float32 | float64] = object
    params*: seq[Tensor[T]]
    lr*: float64
    beta1*, beta2*, eps*: float64
    weightDecay*: float64
    adamw*: bool  ## true: decay desacoplado (AdamW); false: L2 no grad
    m, v: seq[seq[T]]
    mDev, vDev: seq[ptr T]  ## estado na GPU (nil até o 1º step)
    t: int

proc initSGD*[T](params: openArray[Tensor[T]], lr: float64,
                 momentum = 0.0, weightDecay = 0.0): SGD[T] =
  result = SGD[T](params: @params, lr: lr, momentum: momentum,
                  weightDecay: weightDecay)
  for p in params:
    result.velocity.add newSeq[T](p.numel)

proc step*[T](opt: var SGD[T]) =
  for pi, p in opt.params:
    doAssert p.device == devCpu,
      "SGD com momentum é CPU; na GPU use sgdStep ou AdamW"
    doAssert p.isContiguous
    if p.numel == 0: continue
    let data = p.dataPtr
    let grad = p.gradPtr
    let vel = cast[ptr UncheckedArray[T]](addr opt.velocity[pi][0])
    when T is float32:
      tnSgdF32(data, grad, vel, p.numel.cint, T(opt.lr),
               T(opt.momentum), T(opt.weightDecay))
    else:
      tnSgdF64(data, grad, vel, p.numel.cint, T(opt.lr),
               T(opt.momentum), T(opt.weightDecay))

proc zeroGrad*[T](opt: SGD[T]) = zeroGrad(opt.params)

proc initAdam*[T](params: openArray[Tensor[T]], lr = 1e-3,
                  beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
                  weightDecay = 0.0, adamw = false): Adam[T] =
  result = Adam[T](params: @params, lr: lr, beta1: beta1, beta2: beta2,
                   eps: eps, weightDecay: weightDecay, adamw: adamw)
  for p in params:
    result.m.add newSeq[T](p.numel)
    result.v.add newSeq[T](p.numel)
    result.mDev.add nil
    result.vDev.add nil

proc initAdamW*[T](params: openArray[Tensor[T]], lr = 1e-3,
                   beta1 = 0.9, beta2 = 0.999, eps = 1e-8,
                   weightDecay = 0.01): Adam[T] =
  initAdam(params, lr, beta1, beta2, eps, weightDecay, adamw = true)

proc step*[T](opt: var Adam[T]) =
  inc opt.t
  let biasCorr1 = 1.0 - pow(opt.beta1, opt.t.float64)
  let biasCorr2 = 1.0 - pow(opt.beta2, opt.t.float64)
  for pi, p in opt.params:
    doAssert p.isContiguous
    if p.device == devCuda:
      if opt.mDev[pi] == nil:
        opt.mDev[pi] = cudabackend.devAlloc[T](p.numel)
        cudabackend.devZero(opt.mDev[pi], p.numel)
        opt.vDev[pi] = cudabackend.devAlloc[T](p.numel)
        cudabackend.devZero(opt.vDev[pi], p.numel)
      cudabackend.tnCudaAdam(
        p.dataPtrCuda, p.gradDevPtr,
        opt.mDev[pi], opt.vDev[pi], p.numel.cint,
        T(opt.lr), T(opt.beta1), T(opt.beta2),
        T(opt.eps), T(opt.weightDecay),
        T(biasCorr1), T(biasCorr2),
        opt.adamw.cint)
      continue
    if p.numel == 0: continue
    let data = p.dataPtr
    let grad = p.gradPtr
    let m = cast[ptr UncheckedArray[T]](addr opt.m[pi][0])
    let v = cast[ptr UncheckedArray[T]](addr opt.v[pi][0])
    let mode = if opt.weightDecay == 0.0: 0
               elif opt.adamw: 1
               else: 2
    when T is float32:
      tnAdamF32(data, grad, m, v, p.numel.cint, opt.lr, opt.beta1,
                opt.beta2, opt.eps, opt.weightDecay,
                T(opt.lr * opt.weightDecay), biasCorr1, biasCorr2,
                mode.cint)
    else:
      tnAdamF64(data, grad, m, v, p.numel.cint, opt.lr, opt.beta1,
                opt.beta2, opt.eps, opt.weightDecay,
                opt.lr * opt.weightDecay, biasCorr1, biasCorr2,
                mode.cint)

proc zeroGrad*[T](opt: Adam[T]) = zeroGrad(opt.params)
