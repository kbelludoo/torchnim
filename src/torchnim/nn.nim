## torchnim/nn — camadas e losses, no espírito do torch.nn.
## Linear mora no módulo tensor (fase 0); aqui entram Conv2d, pooling,
## Embedding, LayerNorm, Dropout e CrossEntropy.
import std/[math, random]
import ./tensor

# Kernel da inferência BitLinear empacotada em C emitido: decodifica
# os códigos de 2 bits (-1/0/+1) direto no FMA, sem materializar o
# peso float (antes: unpack escalar em Nim + matmul, ~208 cpu_ms num
# 4096x4096 m=1 contra ~15 do matmul float). m <= 4 funde decode+FMA
# com um acumulador vetorial por linha de x; m maior decodifica a
# matriz inteira vetorizado e cai no GEMM existente. A ordem de soma
# muda contra o caminho antigo (acumuladores vetoriais): diferença
# de arredondamento float, declarada no bench/README.
{.emit: """
#if defined(__AVX2__) && !defined(_MSC_VER)
#include <immintrin.h>
#define TN_NN_AVX2 1
#endif
/* Decodifica 8 codigos (2 bytes) para float -1/0/+1. */
#ifdef TN_NN_AVX2
static __m256 tn_dec8(const unsigned char* p) {
  unsigned w = (unsigned)p[0] | ((unsigned)p[1] << 8);
  __m256i v = _mm256_set1_epi32((int)w);
  __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
  __m256i code = _mm256_and_si256(_mm256_srlv_epi32(v, sh),
                                  _mm256_set1_epi32(3));
  return _mm256_cvtepi32_ps(
    _mm256_sub_epi32(code, _mm256_set1_epi32(1)));
}
static float tn_hsum256(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                        _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}
#endif
typedef void (*tn_nn_task_fn)(void* ctx, int task);
void tn_parfor(tn_nn_task_fn fn, void* ctx, int ntasks,
               long long work);
int tn_gemm_threads(void);
/* out[mi*rows + r] = scale[r] * sum_c q[r,c]*x[mi,c] + bias[r],
   q do pacote de 2 bits (indice i=r*cols+c, byte i/4, shift
   2*(i%4), codigo q+1). Exige cols % 4 == 0 (linha alinhada em
   byte) e m <= 4. Paralelo por faixas de linhas (antes serial:
   packed m=1 4096x4096 Kaggle 4,85 ms contra 2,65 do Linear
   float do PyTorch, que le 16x mais bytes de peso). */
typedef struct {
  const unsigned char* pk; const float* x; const float* scales;
  const float* bias; float* out; int m, rows, cols, chunk;
} tn_packed_ctx;
static void tn_packed_rows(const tn_packed_ctx* ctx, int r0, int r1) {
  const unsigned char* pk = ctx->pk;
  const float* x = ctx->x;
  const float* scales = ctx->scales;
  const float* bias = ctx->bias;
  float* out = ctx->out;
  int m = ctx->m, rows = ctx->rows, cols = ctx->cols;
  int rowBytes = cols / 4;
  for (int r = r0; r < r1; r++) {
    const unsigned char* prow = pk + (long)r * rowBytes;
    float acc[4] = {0, 0, 0, 0};
    int c = 0;
#ifdef TN_NN_AVX2
    __m256 vacc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                      _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (; c + 8 <= cols; c += 8) {
      __m256 q = tn_dec8(prow + c / 4);
      for (int mi = 0; mi < m; mi++)
        vacc[mi] = _mm256_fmadd_ps(
          q, _mm256_loadu_ps(x + (long)mi * cols + c), vacc[mi]);
    }
    for (int mi = 0; mi < m; mi++) acc[mi] = tn_hsum256(vacc[mi]);
#endif
    for (; c < cols; c++) {
      int code = (prow[c / 4] >> (2 * (c % 4))) & 3;
      float q = (float)(code - 1);
      if (q != 0.0f)
        for (int mi = 0; mi < m; mi++)
          acc[mi] += q * x[(long)mi * cols + c];
    }
    for (int mi = 0; mi < m; mi++)
      out[(long)mi * rows + r] = acc[mi] * scales[r] + bias[r];
  }
}
static void tn_packed_task(void* vctx, int task) {
  tn_packed_ctx* ctx = (tn_packed_ctx*)vctx;
  int r0 = task * ctx->chunk;
  int r1 = r0 + ctx->chunk < ctx->rows ? r0 + ctx->chunk
                                       : ctx->rows;
  if (r0 < r1) tn_packed_rows(ctx, r0, r1);
}
static void tn_packed_ternary_f32(const unsigned char* pk,
    const float* x, const float* scales, const float* bias,
    float* out, int m, int rows, int cols) {
  tn_packed_ctx ctx;
  ctx.pk = pk; ctx.x = x; ctx.scales = scales; ctx.bias = bias;
  ctx.out = out; ctx.m = m; ctx.rows = rows; ctx.cols = cols;
  int want = tn_gemm_threads() * 4;
  if (want < 1) want = 1;
  ctx.chunk = (rows + want - 1) / want;
  if (ctx.chunk < 1) ctx.chunk = 1;
  tn_parfor(tn_packed_task, &ctx,
            (rows + ctx.chunk - 1) / ctx.chunk,
            (long long)rows * cols * m);
}
/* Decodifica a matriz inteira p/ float ja multiplicada pela escala
   da linha (caminho m grande: decode vetorizado + GEMM).
   Paralelo por faixas de linhas igual ao packed. */
typedef struct {
  const unsigned char* pk; const float* scales; float* out;
  int rows, cols, chunk;
} tn_unpack_ctx;
static void tn_unpack_rows(const tn_unpack_ctx* ctx, int r0, int r1) {
  const unsigned char* pk = ctx->pk;
  const float* scales = ctx->scales;
  float* out = ctx->out;
  int cols = ctx->cols;
  for (int r = r0; r < r1; r++) {
    float sc = scales[r];
    const unsigned char* prow = pk + (long)r * (cols / 4);
    float* orow = out + (long)r * cols;
    int c = 0;
#ifdef TN_NN_AVX2
    __m256 vsc = _mm256_set1_ps(sc);
    for (; c + 8 <= cols; c += 8)
      _mm256_storeu_ps(orow + c,
                       _mm256_mul_ps(tn_dec8(prow + c / 4), vsc));
#endif
    for (; c < cols; c++) {
      int code = (prow[c / 4] >> (2 * (c % 4))) & 3;
      orow[c] = (float)(code - 1) * sc;
    }
  }
}
static void tn_unpack_task(void* vctx, int task) {
  tn_unpack_ctx* ctx = (tn_unpack_ctx*)vctx;
  int r0 = task * ctx->chunk;
  int r1 = r0 + ctx->chunk < ctx->rows ? r0 + ctx->chunk
                                       : ctx->rows;
  if (r0 < r1) tn_unpack_rows(ctx, r0, r1);
}
static void tn_unpack_ternary_f32(const unsigned char* pk,
    const float* scales, float* out, int rows, int cols) {
  tn_unpack_ctx ctx;
  ctx.pk = pk; ctx.scales = scales; ctx.out = out;
  ctx.rows = rows; ctx.cols = cols;
  int want = tn_gemm_threads() * 4;
  if (want < 1) want = 1;
  ctx.chunk = (rows + want - 1) / want;
  if (ctx.chunk < 1) ctx.chunk = 1;
  /* work x4: decode+store float custa mais que 1 elemento de
     GEMM; sem isso 1024x1024 ficava serial no limiar do pool */
  tn_parfor(tn_unpack_task, &ctx,
            (rows + ctx.chunk - 1) / ctx.chunk,
            (long long)rows * cols * 4);
}
""".}

proc tnPackedTernaryF32(pk: ptr byte, x, scales, bias,
                        outp: ptr UncheckedArray[float32],
                        m, rows, cols: cint)
  {.importc: "tn_packed_ternary_f32", nodecl.}
proc tnUnpackTernaryF32(pk: ptr byte, scales,
                        outp: ptr UncheckedArray[float32],
                        rows, cols: cint)
  {.importc: "tn_unpack_ternary_f32", nodecl.}

# ------------------------------------------------------------------ Conv2d

type
  Conv2d*[T: float32 | float64] = object
    weight*: Tensor[T]  ## [outChannels, inChannels, kh, kw]
    bias*: Tensor[T]    ## [outChannels]
    stride*: int
    padding*: int

proc initConv2d*[T: float32 | float64](inChannels, outChannels, kernelSize: int,
                                       rng: var Rand, stride = 1,
                                       padding = 0): Conv2d[T] =
  ## Init uniforme estilo PyTorch: U(-k, k), k = 1/sqrt(fan_in).
  let fanIn = inChannels * kernelSize * kernelSize
  let k = 1.0 / sqrt(fanIn.float64)
  var w = newSeq[T](outChannels * fanIn)
  for i in 0 ..< w.len:
    w[i] = T(rng.rand(2.0 * k) - k)
  var b = newSeq[T](outChannels)
  for i in 0 ..< b.len:
    b[i] = T(rng.rand(2.0 * k) - k)
  Conv2d[T](weight: tensor(w, @[outChannels, inChannels, kernelSize,
                                 kernelSize], true),
            bias: tensor(b, @[outChannels], true),
            stride: stride, padding: padding)

proc conv2d*[T](inChannels, outChannels, kernelSize: int, rng: var Rand,
                stride = 1, padding = 0): Conv2d[float64] =
  initConv2d[float64](inChannels, outChannels, kernelSize, rng, stride, padding)

{.emit: """

/* im2col/col2im em C emitido: o caminho antigo montava o vetor de
   indices em Nim escalar a cada forward (50176x27 indices) e o
   backward era scatter escalar. Threads por linha de saida
   (im2col) e por fatia n*cin (col2im, disjunto). */
#include <stdlib.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
static int tn_conv_par_ok(long long elems) {
  const char* e = getenv("TORCHNIM_EW_THREADS");
  if (e && e[0] == '0') return 0;
  return elems >= 262144 && tn_gemm_threads() > 1;
}
#define TN_CONV(T, NAME) \
typedef struct { \
  const T* x; T* col; const T* dcol; T* gx; \
  int n, cin, h, w, hout, wout, kh, kw, stride, padding, chunk; \
} NAME##_ctx; \
static void NAME##_im2col_rows(const T* x, T* col, int r0, int r1, \
                               int cin, int h, int w, int hout, \
                               int wout, int kh, int kw, \
                               int stride, int padding) { \
  int kdim = cin * kh * kw; \
  for (int r = r0; r < r1; r++) { \
    int ni = r / (hout * wout); \
    int rem = r % (hout * wout); \
    int ho = rem / wout, wo = rem % wout; \
    T* crow = col + (long)r * kdim; \
    int pos = 0; \
    for (int ci = 0; ci < cin; ci++) { \
      const T* xs = x + ((long)ni * cin + ci) * h * w; \
      for (int ki = 0; ki < kh; ki++) { \
        int hi = ho * stride + ki - padding; \
        for (int kj = 0; kj < kw; kj++) { \
          int wi = wo * stride + kj - padding; \
          crow[pos++] = (hi >= 0 && hi < h && wi >= 0 && wi < w) \
            ? xs[hi * w + wi] : (T)0; \
        } \
      } \
    } \
  } \
} \
static void NAME##_im2col_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int rows = c->n * c->hout * c->wout; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < rows ? begin + c->chunk : rows; \
  if (begin < end) \
    NAME##_im2col_rows(c->x, c->col, begin, end, c->cin, c->h, \
                       c->w, c->hout, c->wout, c->kh, c->kw, \
                       c->stride, c->padding); \
} \
static void NAME##_im2col(const T* x, T* col, int n, int cin, \
                          int h, int w, int hout, int wout, \
                          int kh, int kw, int stride, \
                          int padding) { \
  int rows = n * hout * wout; \
  long long elems = (long long)rows * cin * kh * kw; \
  if (!tn_conv_par_ok(elems)) { \
    NAME##_im2col_rows(x, col, 0, rows, cin, h, w, hout, wout, \
                       kh, kw, stride, padding); \
    return; \
  } \
  NAME##_ctx c; \
  c.x = x; c.col = col; c.n = n; c.cin = cin; c.h = h; c.w = w; \
  c.hout = hout; c.wout = wout; c.kh = kh; c.kw = kw; \
  c.stride = stride; c.padding = padding; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (rows + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_im2col_task, &c, \
            (rows + c.chunk - 1) / c.chunk, elems); \
} \
static void NAME##_col2im_slices(const T* dcol, T* gx, int s0, \
                                 int s1, int cin, int h, int w, \
                                 int hout, int wout, int kh, \
                                 int kw, int stride, \
                                 int padding) { \
  int kdim = cin * kh * kw; \
  for (int s = s0; s < s1; s++) { \
    int ni = s / cin, ci = s % cin; \
    T* gxs = gx + (long)s * h * w; \
    for (int ho = 0; ho < hout; ho++) \
      for (int wo = 0; wo < wout; wo++) { \
        const T* drow = dcol + \
          ((long)ni * hout * wout + ho * wout + wo) * kdim + \
          ci * kh * kw; \
        int pos = 0; \
        for (int ki = 0; ki < kh; ki++) { \
          int hi = ho * stride + ki - padding; \
          for (int kj = 0; kj < kw; kj++) { \
            int wi = wo * stride + kj - padding; \
            T v = drow[pos++]; \
            if (hi >= 0 && hi < h && wi >= 0 && wi < w) \
              gxs[hi * w + wi] += v; \
          } \
        } \
      } \
  } \
} \
static void NAME##_col2im_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int slices = c->n * c->cin; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < slices ? begin + c->chunk \
                                      : slices; \
  if (begin < end) \
    NAME##_col2im_slices(c->dcol, c->gx, begin, end, c->cin, \
                         c->h, c->w, c->hout, c->wout, c->kh, \
                         c->kw, c->stride, c->padding); \
} \
static void NAME##_col2im(const T* dcol, T* gx, int n, int cin, \
                          int h, int w, int hout, int wout, \
                          int kh, int kw, int stride, \
                          int padding) { \
  int slices = n * cin; \
  long long elems = (long long)n * hout * wout * cin * kh * kw; \
  if (!tn_conv_par_ok(elems)) { \
    NAME##_col2im_slices(dcol, gx, 0, slices, cin, h, w, hout, \
                         wout, kh, kw, stride, padding); \
    return; \
  } \
  NAME##_ctx c; \
  c.dcol = dcol; c.gx = gx; c.n = n; c.cin = cin; c.h = h; \
  c.w = w; c.hout = hout; c.wout = wout; c.kh = kh; c.kw = kw; \
  c.stride = stride; c.padding = padding; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (slices + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_col2im_task, &c, \
            (slices + c.chunk - 1) / c.chunk, elems); \
} \
/* im2col transposto [kdim, n*hw]: GEMM vira [cout,kdim]@[kdim,rows] \
   (N grande, saida ja NCHW sem permute) e col2im le o mesmo layout. \
   Paralelo por fatias (ni,ci): escrita sequencial em wo. */ \
static void NAME##_im2colt_slices(const T* x, T* col, int s0, \
                                  int s1, int n, int cin, int h, \
                                  int w, int hout, int wout, \
                                  int kh, int kw, int stride, \
                                  int padding) { \
  int hw = hout * wout; \
  int rows = n * hw; \
  for (int s = s0; s < s1; s++) { \
    int ni = s / cin, ci = s % cin; \
    const T* xs = x + ((long)ni * cin + ci) * h * w; \
    for (int ki = 0; ki < kh; ki++) \
      for (int kj = 0; kj < kw; kj++) { \
        T* dst = col + ((long)ni * cin * kh * kw + \
                        (ci * kh + ki) * kw + kj) * hw; \
        for (int ho = 0; ho < hout; ho++) { \
          int hi = ho * stride + ki - padding; \
          T* drow = dst + (long)ho * wout; \
          if (hi < 0 || hi >= h) { \
            for (int wo = 0; wo < wout; wo++) drow[wo] = (T)0; \
          } else { \
            const T* xrow = xs + (long)hi * w; \
            for (int wo = 0; wo < wout; wo++) { \
              int wi = wo * stride + kj - padding; \
              drow[wo] = (wi >= 0 && wi < w) ? xrow[wi] : (T)0; \
            } \
          } \
        } \
      } \
  } \
} \
static void NAME##_im2colt_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int slices = c->n * c->cin; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < slices ? begin + c->chunk : slices; \
  if (begin < end) \
    NAME##_im2colt_slices(c->x, c->col, begin, end, c->n, c->cin, \
                          c->h, c->w, c->hout, c->wout, c->kh, \
                          c->kw, c->stride, c->padding); \
} \
static void NAME##_im2colt(const T* x, T* col, int n, int cin, \
                           int h, int w, int hout, int wout, \
                           int kh, int kw, int stride, \
                           int padding) { \
  int slices = n * cin; \
  long long elems = (long long)n * hout * wout * cin * kh * kw; \
  if (!tn_conv_par_ok(elems)) { \
    NAME##_im2colt_slices(x, col, 0, slices, n, cin, h, w, hout, \
                          wout, kh, kw, stride, padding); \
    return; \
  } \
  NAME##_ctx c; \
  c.x = x; c.col = col; c.n = n; c.cin = cin; c.h = h; c.w = w; \
  c.hout = hout; c.wout = wout; c.kh = kh; c.kw = kw; \
  c.stride = stride; c.padding = padding; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (slices + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_im2colt_task, &c, \
            (slices + c.chunk - 1) / c.chunk, elems); \
} \
static void NAME##_col2imt_slices(const T* dcol, T* gx, int s0, \
                                  int s1, int n, int cin, int h, \
                                  int w, int hout, int wout, \
                                  int kh, int kw, int stride, \
                                  int padding) { \
  int hw = hout * wout; \
  int rows = n * hw; \
  for (int s = s0; s < s1; s++) { \
    int ni = s / cin, ci = s % cin; \
    T* gxs = gx + (long)s * h * w; \
    for (int ki = 0; ki < kh; ki++) \
      for (int kj = 0; kj < kw; kj++) { \
        const T* src = dcol + ((long)ni * cin * kh * kw + \
                               (ci * kh + ki) * kw + kj) * hw; \
        for (int ho = 0; ho < hout; ho++) { \
          int hi = ho * stride + ki - padding; \
          if (hi < 0 || hi >= h) continue; \
          const T* srow = src + (long)ho * wout; \
          T* grow = gxs + (long)hi * w; \
          for (int wo = 0; wo < wout; wo++) { \
            int wi = wo * stride + kj - padding; \
            if (wi >= 0 && wi < w) grow[wi] += srow[wo]; \
          } \
        } \
      } \
  } \
} \
static void NAME##_col2imt_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int slices = c->n * c->cin; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < slices ? begin + c->chunk : slices; \
  if (begin < end) \
    NAME##_col2imt_slices(c->dcol, c->gx, begin, end, c->n, \
                          c->cin, c->h, c->w, c->hout, c->wout, \
                          c->kh, c->kw, c->stride, c->padding); \
} \
static void NAME##_col2imt(const T* dcol, T* gx, int n, int cin, \
                           int h, int w, int hout, int wout, \
                           int kh, int kw, int stride, \
                           int padding) { \
  int slices = n * cin; \
  long long elems = (long long)n * hout * wout * cin * kh * kw; \
  if (!tn_conv_par_ok(elems)) { \
    NAME##_col2imt_slices(dcol, gx, 0, slices, n, cin, h, w, hout, \
                          wout, kh, kw, stride, padding); \
    return; \
  } \
  NAME##_ctx c; \
  c.dcol = dcol; c.gx = gx; c.n = n; c.cin = cin; c.h = h; \
  c.w = w; c.hout = hout; c.wout = wout; c.kh = kh; c.kw = kw; \
  c.stride = stride; c.padding = padding; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (slices + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_col2imt_task, &c, \
            (slices + c.chunk - 1) / c.chunk, elems); \
}
TN_CONV(float, tn_conv_f32)
TN_CONV(double, tn_conv_f64)
/* grad [n,cout,hw] -> g [n*hw,cout] transposta em blocos +
   dbias = soma das linhas de g. Antes: lacos Nim escalares no
   backward da conv (conv 8x32x32x32 Kaggle 52,8 ms contra 9,3
   do PyTorch; permute NHWC->NCHW ja cortou p/ 30,5). */
#define TN_CONV_GRADT(T, NAME) \
typedef struct { const T* grad; T* g; int n, cout, hw, chunk; } \
  NAME##_ctx; \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->n ? begin + c->chunk : c->n; \
  for (int ni = begin; ni < end; ni++) { \
    const T* src = c->grad + (long)ni * c->cout * c->hw; \
    T* dst = c->g + (long)ni * c->hw * c->cout; \
    for (int i0 = 0; i0 < c->hw; i0 += 32) { \
      int imax = i0 + 32 < c->hw ? i0 + 32 : c->hw; \
      for (int j0 = 0; j0 < c->cout; j0 += 32) { \
        int jmax = j0 + 32 < c->cout ? j0 + 32 : c->cout; \
        for (int i = i0; i < imax; i++) \
          for (int j = j0; j < jmax; j++) \
            dst[(long)i * c->cout + j] = src[(long)j * c->hw + i]; \
      } \
    } \
  } \
} \
static void NAME(const T* grad, T* g, int n, int cout, int hw) { \
  NAME##_ctx c; \
  c.grad = grad; c.g = g; c.n = n; c.cout = cout; c.hw = hw; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (n + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_task, &c, (n + c.chunk - 1) / c.chunk, \
            (long long)n * cout * hw); \
} \
static void NAME##_bias(const T* g, T* dbias, int rows, int cout) { \
  for (int r = 0; r < rows; r++) { \
    const T* gr = g + (long)r * cout; \
    for (int j = 0; j < cout; j++) dbias[j] += gr[j]; \
  } \
}
TN_CONV_GRADT(float, tn_conv_grad_t_f32)
TN_CONV_GRADT(double, tn_conv_grad_t_f64)
""".}

proc tnConvGradTF32(grad, g: ptr UncheckedArray[float32],
                    n, cout, hw: cint)
  {.importc: "tn_conv_grad_t_f32", nodecl.}
proc tnConvGradTF64(grad, g: ptr UncheckedArray[float64],
                    n, cout, hw: cint)
  {.importc: "tn_conv_grad_t_f64", nodecl.}
proc tnConvBiasF32(g, dbias: ptr UncheckedArray[float32],
                   rows, cout: cint)
  {.importc: "tn_conv_grad_t_f32_bias", nodecl.}
proc tnConvBiasF64(g, dbias: ptr UncheckedArray[float64],
                   rows, cout: cint)
  {.importc: "tn_conv_grad_t_f64_bias", nodecl.}

proc tnIm2colF32(x, col: ptr UncheckedArray[float32],
                 n, cin, h, w, hout, wout, kh, kw, stride,
                 padding: cint) {.importc: "tn_conv_f32_im2col", nodecl.}
proc tnIm2colF64(x, col: ptr UncheckedArray[float64],
                 n, cin, h, w, hout, wout, kh, kw, stride,
                 padding: cint) {.importc: "tn_conv_f64_im2col", nodecl.}
proc tnCol2imF32(dcol, gx: ptr UncheckedArray[float32],
                 n, cin, h, w, hout, wout, kh, kw, stride,
                 padding: cint) {.importc: "tn_conv_f32_col2im", nodecl.}
proc tnCol2imF64(dcol, gx: ptr UncheckedArray[float64],
                 n, cin, h, w, hout, wout, kh, kw, stride,
                 padding: cint) {.importc: "tn_conv_f64_col2im", nodecl.}
proc tnIm2colTF32(x, col: ptr UncheckedArray[float32],
                  n, cin, h, w, hout, wout, kh, kw, stride,
                  padding: cint)
  {.importc: "tn_conv_f32_im2colt", nodecl.}
proc tnIm2colTF64(x, col: ptr UncheckedArray[float64],
                  n, cin, h, w, hout, wout, kh, kw, stride,
                  padding: cint)
  {.importc: "tn_conv_f64_im2colt", nodecl.}
proc tnCol2imTF32(dcol, gx: ptr UncheckedArray[float32],
                  n, cin, h, w, hout, wout, kh, kw, stride,
                  padding: cint)
  {.importc: "tn_conv_f32_col2imt", nodecl.}
proc tnCol2imTF64(dcol, gx: ptr UncheckedArray[float64],
                  n, cin, h, w, hout, wout, kh, kw, stride,
                  padding: cint)
  {.importc: "tn_conv_f64_col2imt", nodecl.}

{.emit: """
/* Conv direta f32 k3/s1 (pad 0/1): sem im2col (que escrevia e
   relia n*kdim*hw floats, 9,4 MB no bench 8x32x32x32->64) nem
   GEMMs pequenos por imagem. A entrada e copiada uma vez p/
   buffer com borda de 1 zero (1,2 MB no bench): o kernel interno
   nao checa borda nem cai em escalar nas colunas da ponta.
   Bloco de 16 saidas em registrador, FMA com peso broadcast.
   Backward direto nos tres lados; ow_* = grad zerado conhecido
   (escreve sem acumular). TORCHNIM_CONV_OLD=1 volta p/
   im2col+GEMM (A/B, lado Nim). */
#include <stdlib.h>
#include <string.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
typedef struct {
  const float* x; const float* w; const float* bias;
  const float* g; float* y; float* gx; float* dw; float* dbias;
  const float* xp; const float* gp;
  const float* pad_src; float* pad_dst;
  int n, cin, cout, h, wdt, hout, wout, pad, chunk;
  int pad_c, pad_h, pad_w;
  int do_x, do_w, do_b, ow_x, ow_w, ow_b;
} tn_convd_ctx;
static void tn_convd_run(void (*task)(void*, int), tn_convd_ctx* c,
                         int slices, long long work) {
  int want = tn_gemm_threads() * 2;
  c->chunk = (slices + want - 1) / want;
  if (c->chunk < 1) c->chunk = 1;
  tn_parfor(task, c, (slices + c->chunk - 1) / c->chunk, work);
}
static void tn_convd_pad_task(void* vctx, int task) {
  tn_convd_ctx* c = (tn_convd_ctx*)vctx;
  int slices = c->n * c->pad_c;
  int begin = task * c->chunk;
  int end = begin + c->chunk < slices ? begin + c->chunk : slices;
  int pw = c->pad_w + 2;
  for (int s = begin; s < end; s++) {
    const float* src = c->pad_src + (long)s * c->pad_h * c->pad_w;
    float* dst = c->pad_dst + (long)s * (c->pad_h + 2) * pw;
    for (int r = 0; r < c->pad_h; r++)
      memcpy(dst + (long)(r + 1) * pw + 1,
             src + (long)r * c->pad_w, sizeof(float) * c->pad_w);
  }
}
static float* tn_convd_padded(tn_convd_ctx* c, const float* src,
                              int ch, int h, int wdt) {
  float* dst = (float*)calloc((size_t)c->n * ch * (h + 2) *
                               (wdt + 2), sizeof(float));
  c->pad_src = src; c->pad_dst = dst;
  c->pad_c = ch; c->pad_h = h; c->pad_w = wdt;
  tn_convd_run(tn_convd_pad_task, c, c->n * ch,
               (long long)c->n * ch * h * wdt);
  return dst;
}
static void tn_convd_fwd_slice(tn_convd_ctx* c, int s) {
  int ni = s / c->cout, co = s % c->cout;
  int pw = c->wdt + 2;
  /* xp com borda: linha ho+ki, coluna wo+kj (pad ja embutido:
     pad=1 usa a borda; pad=0 comeca 1 dentro) */
  int off = 1 - c->pad;
  const float* xs = c->xp + (long)ni * c->cin * (c->h + 2) * pw;
  const float* ws = c->w + (long)co * c->cin * 9;
  float* ys = c->y + ((long)ni * c->cout + co) * c->hout * c->wout;
  for (int ho = 0; ho < c->hout; ho++) {
    float* yrow = ys + (long)ho * c->wout;
    int wo = 0;
#ifdef TN_NN_AVX2
    for (; wo + 16 <= c->wout; wo += 16) {
      __m256 a0 = _mm256_set1_ps(c->bias[co]);
      __m256 a1 = a0;
      for (int ci = 0; ci < c->cin; ci++) {
        const float* xc = xs + (long)ci * (c->h + 2) * pw;
        const float* wc = ws + ci * 9;
        for (int ki = 0; ki < 3; ki++) {
          const float* xrow = xc + (long)(ho + ki + off) * pw + off;
          __m256 w0 = _mm256_set1_ps(wc[ki * 3]);
          __m256 w1 = _mm256_set1_ps(wc[ki * 3 + 1]);
          __m256 w2 = _mm256_set1_ps(wc[ki * 3 + 2]);
          a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xrow + wo), a0);
          a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xrow + wo + 8), a1);
          a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xrow + wo + 1), a0);
          a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xrow + wo + 9), a1);
          a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xrow + wo + 2), a0);
          a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xrow + wo + 10), a1);
        }
      }
      _mm256_storeu_ps(yrow + wo, a0);
      _mm256_storeu_ps(yrow + wo + 8, a1);
    }
#endif
    for (; wo < c->wout; wo++) {
      float acc = c->bias[co];
      for (int ci = 0; ci < c->cin; ci++) {
        const float* xc = xs + (long)ci * (c->h + 2) * pw;
        const float* wc = ws + ci * 9;
        for (int ki = 0; ki < 3; ki++) {
          const float* xrow = xc + (long)(ho + ki + off) * pw + off;
          acc += wc[ki * 3] * xrow[wo] +
                 wc[ki * 3 + 1] * xrow[wo + 1] +
                 wc[ki * 3 + 2] * xrow[wo + 2];
        }
      }
      yrow[wo] = acc;
    }
  }
}
static void tn_convd_fwd_task(void* vctx, int task) {
  tn_convd_ctx* c = (tn_convd_ctx*)vctx;
  int slices = c->n * c->cout;
  int begin = task * c->chunk;
  int end = begin + c->chunk < slices ? begin + c->chunk : slices;
  for (int s = begin; s < end; s++) tn_convd_fwd_slice(c, s);
}
static void tn_convd_dx_slice(tn_convd_ctx* c, int s) {
  int ni = s / c->cin, ci = s % c->cin;
  int pw = c->wout + 2;
  /* gp com borda: wo = wi - kj + pad -> coluna wi - kj + pad + 1;
     ho = hi - ki + pad -> linha hi - ki + pad + 1 */
  const float* gs = c->gp + (long)ni * c->cout * (c->hout + 2) * pw;
  float* gxs = c->gx + ((long)ni * c->cin + ci) * c->h * c->wdt;
  for (int hi = 0; hi < c->h; hi++) {
    float* grow = gxs + (long)hi * c->wdt;
    int wi = 0;
#ifdef TN_NN_AVX2
    for (; wi + 16 <= c->wdt; wi += 16) {
      __m256 a0 = c->ow_x ? _mm256_setzero_ps()
                          : _mm256_loadu_ps(grow + wi);
      __m256 a1 = c->ow_x ? _mm256_setzero_ps()
                          : _mm256_loadu_ps(grow + wi + 8);
      for (int co = 0; co < c->cout; co++) {
        const float* gc = gs + (long)co * (c->hout + 2) * pw;
        const float* wc = c->w + ((long)co * c->cin + ci) * 9;
        for (int ki = 0; ki < 3; ki++) {
          const float* grow2 = gc +
            (long)(hi - ki + c->pad + 1) * pw + c->pad + 1;
          __m256 w0 = _mm256_set1_ps(wc[ki * 3]);
          __m256 w1 = _mm256_set1_ps(wc[ki * 3 + 1]);
          __m256 w2 = _mm256_set1_ps(wc[ki * 3 + 2]);
          a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(grow2 + wi), a0);
          a1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(grow2 + wi + 8), a1);
          a0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(grow2 + wi - 1), a0);
          a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(grow2 + wi + 7), a1);
          a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(grow2 + wi - 2), a0);
          a1 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(grow2 + wi + 6), a1);
        }
      }
      _mm256_storeu_ps(grow + wi, a0);
      _mm256_storeu_ps(grow + wi + 8, a1);
    }
#endif
    for (; wi < c->wdt; wi++) {
      float acc = c->ow_x ? 0.0f : grow[wi];
      for (int co = 0; co < c->cout; co++) {
        const float* gc = gs + (long)co * (c->hout + 2) * pw;
        const float* wc = c->w + ((long)co * c->cin + ci) * 9;
        for (int ki = 0; ki < 3; ki++) {
          const float* grow2 = gc +
            (long)(hi - ki + c->pad + 1) * pw + c->pad + 1;
          acc += wc[ki * 3] * grow2[wi] +
                 wc[ki * 3 + 1] * grow2[wi - 1] +
                 wc[ki * 3 + 2] * grow2[wi - 2];
        }
      }
      grow[wi] = acc;
    }
  }
}
static void tn_convd_dx_task(void* vctx, int task) {
  tn_convd_ctx* c = (tn_convd_ctx*)vctx;
  int slices = c->n * c->cin;
  int begin = task * c->chunk;
  int end = begin + c->chunk < slices ? begin + c->chunk : slices;
  for (int s = begin; s < end; s++) tn_convd_dx_slice(c, s);
}
static void tn_convd_dw_slice(tn_convd_ctx* c, int s) {
  int co = s / c->cin, ci = s % c->cin;
  int pw = c->wdt + 2;
  int off = 1 - c->pad;
  float* dw = c->dw + ((long)co * c->cin + ci) * 9;
  float acc[9];
  for (int k = 0; k < 9; k++) acc[k] = c->ow_w ? 0.0f : dw[k];
#ifdef TN_NN_AVX2
  __m256 vacc[9];
  for (int k = 0; k < 9; k++) vacc[k] = _mm256_setzero_ps();
#endif
  for (int ni = 0; ni < c->n; ni++) {
    const float* gc = c->g +
      ((long)ni * c->cout + co) * c->hout * c->wout;
    const float* xc = c->xp +
      ((long)ni * c->cin + ci) * (c->h + 2) * pw;
    for (int ho = 0; ho < c->hout; ho++) {
      const float* grow = gc + (long)ho * c->wout;
      int wo = 0;
#ifdef TN_NN_AVX2
      for (; wo + 16 <= c->wout; wo += 16) {
        __m256 g0 = _mm256_loadu_ps(grow + wo);
        __m256 g1 = _mm256_loadu_ps(grow + wo + 8);
        for (int ki = 0; ki < 3; ki++) {
          const float* xrow = xc + (long)(ho + ki + off) * pw + off;
          vacc[ki * 3] = _mm256_fmadd_ps(g0,
            _mm256_loadu_ps(xrow + wo), vacc[ki * 3]);
          vacc[ki * 3] = _mm256_fmadd_ps(g1,
            _mm256_loadu_ps(xrow + wo + 8), vacc[ki * 3]);
          vacc[ki * 3 + 1] = _mm256_fmadd_ps(g0,
            _mm256_loadu_ps(xrow + wo + 1), vacc[ki * 3 + 1]);
          vacc[ki * 3 + 1] = _mm256_fmadd_ps(g1,
            _mm256_loadu_ps(xrow + wo + 9), vacc[ki * 3 + 1]);
          vacc[ki * 3 + 2] = _mm256_fmadd_ps(g0,
            _mm256_loadu_ps(xrow + wo + 2), vacc[ki * 3 + 2]);
          vacc[ki * 3 + 2] = _mm256_fmadd_ps(g1,
            _mm256_loadu_ps(xrow + wo + 10), vacc[ki * 3 + 2]);
        }
      }
      for (; wo + 8 <= c->wout; wo += 8) {
        __m256 g0 = _mm256_loadu_ps(grow + wo);
        for (int ki = 0; ki < 3; ki++) {
          const float* xrow = xc + (long)(ho + ki + off) * pw + off;
          vacc[ki * 3] = _mm256_fmadd_ps(g0,
            _mm256_loadu_ps(xrow + wo), vacc[ki * 3]);
          vacc[ki * 3 + 1] = _mm256_fmadd_ps(g0,
            _mm256_loadu_ps(xrow + wo + 1), vacc[ki * 3 + 1]);
          vacc[ki * 3 + 2] = _mm256_fmadd_ps(g0,
            _mm256_loadu_ps(xrow + wo + 2), vacc[ki * 3 + 2]);
        }
      }
#endif
      for (; wo < c->wout; wo++)
        for (int ki = 0; ki < 3; ki++) {
          const float* xrow = xc + (long)(ho + ki + off) * pw + off;
          acc[ki * 3] += grow[wo] * xrow[wo];
          acc[ki * 3 + 1] += grow[wo] * xrow[wo + 1];
          acc[ki * 3 + 2] += grow[wo] * xrow[wo + 2];
        }
    }
  }
#ifdef TN_NN_AVX2
  for (int k = 0; k < 9; k++) {
    float tmp[8];
    _mm256_storeu_ps(tmp, vacc[k]);
    for (int t = 0; t < 8; t++) acc[k] += tmp[t];
  }
#endif
  for (int k = 0; k < 9; k++) dw[k] = acc[k];
}
static void tn_convd_dw_task(void* vctx, int task) {
  tn_convd_ctx* c = (tn_convd_ctx*)vctx;
  int slices = c->cout * c->cin;
  int begin = task * c->chunk;
  int end = begin + c->chunk < slices ? begin + c->chunk : slices;
  for (int s = begin; s < end; s++) tn_convd_dw_slice(c, s);
}
static void tn_convd_db_task(void* vctx, int task) {
  tn_convd_ctx* c = (tn_convd_ctx*)vctx;
  int begin = task * c->chunk;
  int end = begin + c->chunk < c->cout ? begin + c->chunk : c->cout;
  for (int co = begin; co < end; co++) {
    float acc = c->ow_b ? 0.0f : c->dbias[co];
    for (int ni = 0; ni < c->n; ni++) {
      const float* gc = c->g +
        ((long)ni * c->cout + co) * c->hout * c->wout;
      int hw = c->hout * c->wout, i = 0;
#ifdef TN_NN_AVX2
      __m256 vacc = _mm256_setzero_ps();
      __m256 vacc2 = _mm256_setzero_ps();
      for (; i + 16 <= hw; i += 16) {
        vacc = _mm256_add_ps(vacc, _mm256_loadu_ps(gc + i));
        vacc2 = _mm256_add_ps(vacc2, _mm256_loadu_ps(gc + i + 8));
      }
      for (; i + 8 <= hw; i += 8)
        vacc = _mm256_add_ps(vacc, _mm256_loadu_ps(gc + i));
      {
        float tmp[8];
        _mm256_storeu_ps(tmp, _mm256_add_ps(vacc, vacc2));
        for (int t = 0; t < 8; t++) acc += tmp[t];
      }
#endif
      for (; i < hw; i++) acc += gc[i];
    }
    c->dbias[co] = acc;
  }
}
static void tn_conv_direct_f32_fwd(const float* x, const float* w,
    const float* bias, float* y, int n, int cin, int cout,
    int h, int wdt, int pad) {
  tn_convd_ctx c;
  c.x = x; c.w = w; c.bias = bias; c.y = y;
  c.n = n; c.cin = cin; c.cout = cout; c.h = h; c.wdt = wdt;
  c.hout = h + 2 * pad - 2; c.wout = wdt + 2 * pad - 2;
  c.pad = pad;
  float* xp = tn_convd_padded(&c, x, cin, h, wdt);
  c.xp = xp;
  tn_convd_run(tn_convd_fwd_task, &c, n * cout,
               (long long)n * cout * c.hout * c.wout * cin * 9);
  free(xp);
}
static void tn_conv_direct_f32_bwd(const float* x, const float* w,
    const float* g, float* gx, float* dw, float* dbias,
    int n, int cin, int cout, int h, int wdt, int pad,
    int do_x, int do_w, int do_b, int ow_x, int ow_w, int ow_b) {
  tn_convd_ctx c;
  c.x = x; c.w = w; c.g = g; c.gx = gx; c.dw = dw; c.dbias = dbias;
  c.n = n; c.cin = cin; c.cout = cout; c.h = h; c.wdt = wdt;
  c.hout = h + 2 * pad - 2; c.wout = wdt + 2 * pad - 2;
  c.pad = pad; c.do_x = do_x; c.do_w = do_w; c.do_b = do_b;
  c.ow_x = ow_x; c.ow_w = ow_w; c.ow_b = ow_b;
  long long work = (long long)n * cout * c.hout * c.wout * cin * 9;
  if (do_b) tn_convd_run(tn_convd_db_task, &c, cout, work / 9);
  float* xp = 0;
  float* gp = 0;
  if (do_w) {
    xp = tn_convd_padded(&c, x, cin, h, wdt);
    c.xp = xp;
    tn_convd_run(tn_convd_dw_task, &c, cout * cin, work);
  }
  if (do_x) {
    gp = tn_convd_padded(&c, g, cout, c.hout, c.wout);
    c.gp = gp;
    tn_convd_run(tn_convd_dx_task, &c, n * cin, work);
  }
  free(xp);
  free(gp);
}
""".}

proc tnConvDirectFwd(x, w, bias, y: ptr UncheckedArray[float32],
                     n, cin, cout, h, wdt, pad: cint)
  {.importc: "tn_conv_direct_f32_fwd", nodecl.}
proc tnConvDirectBwd(x, w, g, gx, dw, dbias:
                       ptr UncheckedArray[float32],
                     n, cin, cout, h, wdt, pad: cint,
                     doX, doW, doB, owX, owW, owB: cint)
  {.importc: "tn_conv_direct_f32_bwd", nodecl.}

proc forward*[T](c: Conv2d[T], x: Tensor[T]): Tensor[T] =
  ## x: [N, Cin, H, W] -> [N, Cout, Hout, Wout], via im2col + matmul
  ## (o autograd atravessa o gather e o matmul sozinho).
  doAssert x.ndim == 4
  let (n, cin, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
  let cout = c.weight.shape[0]
  doAssert c.weight.shape[1] == cin
  let kh = c.weight.shape[2]
  let kw = c.weight.shape[3]
  let hout = (h + 2 * c.padding - kh) div c.stride + 1
  let wout = (w + 2 * c.padding - kw) div c.stride + 1
  doAssert hout > 0 and wout > 0
  if x.device == devCpu and x.isContiguous and
     c.weight.device == devCpu and c.weight.isContiguous and
     c.bias.isContiguous:
    when T is float32:
      proc cGetenv(name: cstring): cstring
        {.importc: "getenv", nodecl.}
      if kh == 3 and kw == 3 and c.stride == 1 and
         c.padding <= 1 and cGetenv("TORCHNIM_CONV_OLD") == nil:
        # Conv direta k3/s1: sem im2col nem GEMMs por imagem.
        var data = newSeqUninit[T](n * cout * hout * wout)
        if data.len > 0:
          tnConvDirectFwd(x.dataPtr, c.weight.dataPtr,
                          c.bias.dataPtr,
                          cast[ptr UncheckedArray[T]](addr data[0]),
                          n.cint, cin.cint, cout.cint, h.cint,
                          w.cint, c.padding.cint)
        let weight = c.weight
        let bias = c.bias
        let pad = c.padding
        return node(@[n, cout, hout, wout], data, [x, weight, bias],
          proc (grad: openArray[T]) =
            var dummy = newSeq[T](1)
            let dummyPtr = cast[ptr UncheckedArray[T]](addr dummy[0])
            tnConvDirectBwd(x.dataPtr, weight.dataPtr,
              cast[ptr UncheckedArray[T]](unsafeAddr grad[0]),
              if x.requiresGrad: x.gradPtr else: dummyPtr,
              if weight.requiresGrad: weight.gradPtr else: dummyPtr,
              if bias.requiresGrad: bias.gradPtr else: dummyPtr,
              n.cint, cin.cint, cout.cint, h.cint, w.cint,
              pad.cint, x.requiresGrad.cint,
              weight.requiresGrad.cint, bias.requiresGrad.cint,
              x.gradIsZero.cint, weight.gradIsZero.cint,
              bias.gradIsZero.cint))
    # Nó único CPU: im2col em kernel C + matmul; backward com
    # col2im em kernel. (Antes: índices montados em Nim a cada
    # forward + gather/scatter escalar no grafo.)
    let rows = n * hout * wout
    let hw = hout * wout
    let kdim = cin * kh * kw
    # im2col transposto por imagem [n, kdim, hw]: GEMM
    # [cout,kdim]@[kdim,hw] por imagem (N=hw grande, saida ja
    # NCHW sem permute; antes [rows,kdim]@[kdim,cout] + permute
    # NHWC->NCHW + transposta do grad no backward).
    var colT = empty[T](@[n, kdim, hw])
    when T is float32:
      tnIm2colTF32(x.dataPtr, colT.dataPtr, n.cint, cin.cint,
                   h.cint, w.cint, hout.cint, wout.cint, kh.cint,
                   kw.cint, c.stride.cint, c.padding.cint)
    else:
      tnIm2colTF64(x.dataPtr, colT.dataPtr, n.cint, cin.cint,
                   h.cint, w.cint, hout.cint, wout.cint, kh.cint,
                   kw.cint, c.stride.cint, c.padding.cint)
    let wmat = reshape(c.weight, @[cout, kdim])  # view do mestre
    var outT = zeros[T](@[n, cout, hout, wout])
    for ni in 0 ..< n:
      let colNi = reshape(slice(colT, 0, ni, ni + 1), @[kdim, hw])
      # bias como [cout,1] (broadcast mode 3); [1,cout,1,1] no
      # tensor 4D caia no broadcast generico escalar com div/mod
      let yNi = matmul(wmat, colNi) + reshape(c.bias, @[cout, 1])
      let op = cast[ptr UncheckedArray[T]](
        cast[uint](outT.dataPtr) +
        uint(ni * cout * hw * sizeof(T)))
      copyMem(op, yNi.dataPtr, cout * hw * sizeof(T))
    let weight = c.weight
    let bias = c.bias
    let stride = c.stride
    let padding = c.padding
    return node(@[n, cout, hout, wout], takeData(outT),
                [x, weight, bias],
      proc (grad: openArray[T]) =
        # grad ja esta em [n, cout, hw]: GEMMs por imagem direto
        # do ponteiro, sem transposta do grad.
        let gp0 = cast[ptr UncheckedArray[T]](
          unsafeAddr grad[0])
        proc offsetP(p: ptr UncheckedArray[T],
                     elems: int): ptr UncheckedArray[T] =
          cast[ptr UncheckedArray[T]](
            cast[uint](p) + uint(elems * sizeof(T)))
        if bias.requiresGrad:
          let gp = bias.gradPtr
          for ni in 0 ..< n:
            for co in 0 ..< cout:
              var acc: T = 0
              let base = (ni * cout + co) * hw
              for pos in 0 ..< hw: acc += grad[base + pos]
              gp[co] += acc
        if weight.requiresGrad:
          for ni in 0 ..< n:
            # dw += g[cout,hw] @ colT[ni]^T
            mmTbKernel(offsetP(gp0, ni * cout * hw),
                       offsetP(colT.dataPtr, ni * kdim * hw),
                       weight.gradPtr, cout, kdim, hw)
        if x.requiresGrad:
          var dcolT = newSeq[T](n * kdim * hw)
          let dp = cast[ptr UncheckedArray[T]](addr dcolT[0])
          for ni in 0 ..< n:
            # dcolT[ni] = wmat^T @ g[ni]
            mmTaKernel(wmat.dataPtr,
                       offsetP(gp0, ni * cout * hw),
                       offsetP(dp, ni * kdim * hw),
                       cout, kdim, hw)
          when T is float32:
            tnCol2imTF32(dp, x.gradPtr, n.cint,
                         cin.cint, h.cint, w.cint, hout.cint,
                         wout.cint, kh.cint, kw.cint,
                         stride.cint, padding.cint)
          else:
            tnCol2imTF64(dp, x.gradPtr, n.cint,
                         cin.cint, h.cint, w.cint, hout.cint,
                         wout.cint, kh.cint, kw.cint,
                         stride.cint, padding.cint))
  # im2col: linhas = posições de saída, colunas = janela achatada
  var indices = newSeq[int](n * hout * wout * cin * kh * kw)
  var pos = 0
  for ni in 0 ..< n:
    for ho in 0 ..< hout:
      for wo in 0 ..< wout:
        for ci in 0 ..< cin:
          for ki in 0 ..< kh:
            let hi = ho * c.stride + ki - c.padding
            for kj in 0 ..< kw:
              let wi = wo * c.stride + kj - c.padding
              indices[pos] = if hi >= 0 and hi < h and wi >= 0 and wi < w:
                               ((ni * cin + ci) * h + hi) * w + wi
                             else: -1
              inc pos
  let col = gatherFlat(x, indices, @[n * hout * wout, cin * kh * kw])
  let wmat = reshape(c.weight, @[cout, cin * kh * kw]).t
  let outFlat = matmul(col, wmat) + c.bias        # [N*Hout*Wout, Cout]
  permute(reshape(outFlat, @[n, hout, wout, cout]), @[0, 3, 1, 2])

proc parameters*[T](c: Conv2d[T]): seq[Tensor[T]] = @[c.weight, c.bias]

proc cuda*[T](c: Conv2d[T]): Conv2d[T] =
  ## Move peso/bias para a GPU (float32); o forward roda o im2col
  ## (gatherFlat CUDA) + matmul na placa.
  Conv2d[T](weight: cudaLeaf(c.weight), bias: cudaLeaf(c.bias),
            stride: c.stride, padding: c.padding)

# ----------------------------------------------------------------- pooling

{.emit: """

/* Pooling 2D em C emitido: o laco Nim com ravel/getFlat por
   elemento custava 69 (max) a 119 (avg) cpu_ms num
   64x32x28x28 k2 fwd+bwd. Threads por fatia (n*ch) acima de
   262k elementos de entrada. Empate no max: primeiro vence,
   como antes. */
#include <stdlib.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
static int tn_pool_par_ok(long long elems) {
  const char* e = getenv("TORCHNIM_EW_THREADS");
  if (e && e[0] == '0') return 0;
  return elems >= 262144 && tn_gemm_threads() > 1;
}
#ifdef TN_NN_AVX2
/* Pool k2/s2 f32 vetorizado: desentrelaça pares even/odd.
   Empate no max: primeiro vence (comparacoes estritas na ordem
   (0,0),(0,1),(1,0),(1,1)). */
static void tn_pool2_f32_fwd_slices(const float* x, float* y,
    int* arg, int s0, int s1, int h, int w, int hout, int wout,
    int is_max) {
  for (int s = s0; s < s1; s++) {
    const float* xs = x + (long)s * h * w;
    float* ys = y + (long)s * hout * wout;
    int* args = arg + (long)s * hout * wout;
    for (int ho = 0; ho < hout; ho++) {
      const float* r0 = xs + (long)(2 * ho) * w;
      const float* r1 = r0 + w;
      float* yr = ys + (long)ho * wout;
      int* ar = args + (long)ho * wout;
      int wo = 0;
      for (; wo + 8 <= wout; wo += 8) {
        __m256 a0 = _mm256_loadu_ps(r0 + 2 * wo);
        __m256 a1 = _mm256_loadu_ps(r0 + 2 * wo + 8);
        __m256 b0 = _mm256_loadu_ps(r1 + 2 * wo);
        __m256 b1 = _mm256_loadu_ps(r1 + 2 * wo + 8);
        __m256 e0 = _mm256_shuffle_ps(a0, a1, 0x88);
        __m256 o0 = _mm256_shuffle_ps(a0, a1, 0xDD);
        __m256 e1 = _mm256_shuffle_ps(b0, b1, 0x88);
        __m256 o1 = _mm256_shuffle_ps(b0, b1, 0xDD);
        e0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(e0), 0xD8));
        o0 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(o0), 0xD8));
        e1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(e1), 0xD8));
        o1 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(o1), 0xD8));
        if (is_max) {
          __m256 best = e0;
          __m256i bidx = _mm256_setzero_si256();
          __m256 m1 = _mm256_cmp_ps(o0, best, _CMP_GT_OQ);
          best = _mm256_blendv_ps(best, o0, m1);
          bidx = _mm256_blendv_epi8(bidx,
                   _mm256_set1_epi32(1),
                   _mm256_castps_si256(m1));
          __m256 m2 = _mm256_cmp_ps(e1, best, _CMP_GT_OQ);
          best = _mm256_blendv_ps(best, e1, m2);
          bidx = _mm256_blendv_epi8(bidx,
                   _mm256_set1_epi32(w),
                   _mm256_castps_si256(m2));
          __m256 m3 = _mm256_cmp_ps(o1, best, _CMP_GT_OQ);
          best = _mm256_blendv_ps(best, o1, m3);
          bidx = _mm256_blendv_epi8(bidx,
                   _mm256_set1_epi32(w + 1),
                   _mm256_castps_si256(m3));
          _mm256_storeu_ps(yr + wo, best);
          __m256i base = _mm256_add_epi32(
            _mm256_set1_epi32(2 * ho * w + 2 * wo),
            _mm256_mullo_epi32(
              _mm256_setr_epi32(0,1,2,3,4,5,6,7),
              _mm256_set1_epi32(2)));
          _mm256_storeu_si256((__m256i*)(ar + wo),
                              _mm256_add_epi32(base, bidx));
        } else {
          __m256 total = _mm256_add_ps(_mm256_add_ps(e0, o0),
                                       _mm256_add_ps(e1, o1));
          _mm256_storeu_ps(yr + wo,
            _mm256_mul_ps(total, _mm256_set1_ps(0.25f)));
        }
      }
      for (; wo < wout; wo++) {
        float v0 = r0[2 * wo], v1 = r0[2 * wo + 1];
        float v2 = r1[2 * wo], v3 = r1[2 * wo + 1];
        if (is_max) {
          float best = v0; int bi = 0;
          if (v1 > best) { best = v1; bi = 1; }
          if (v2 > best) { best = v2; bi = w; }
          if (v3 > best) { best = v3; bi = w + 1; }
          yr[wo] = best;
          ar[wo] = 2 * ho * w + 2 * wo + bi;
        } else {
          yr[wo] = (v0 + v1 + v2 + v3) * 0.25f;
        }
      }
    }
  }
}
static void tn_pool2_f32_bwd_slices(const float* g, const int* arg,
    float* gx, int s0, int s1, int h, int w, int hout, int wout,
    int is_max) {
  for (int s = s0; s < s1; s++) {
    const float* gs = g + (long)s * hout * wout;
    float* gxs = gx + (long)s * h * w;
    if (is_max) {
      const int* args = arg + (long)s * hout * wout;
      for (int i = 0; i < hout * wout; i++)
        gxs[args[i]] += gs[i];
    } else {
      for (int ho = 0; ho < hout; ho++) {
        const float* gr = gs + (long)ho * wout;
        float* gx0 = gxs + (long)(2 * ho) * w;
        float* gx1 = gx0 + w;
        int wo = 0;
        for (; wo + 8 <= wout; wo += 8) {
          __m256 gv = _mm256_mul_ps(_mm256_loadu_ps(gr + wo),
                                    _mm256_set1_ps(0.25f));
          __m256 lo = _mm256_unpacklo_ps(gv, gv);
          __m256 hi = _mm256_unpackhi_ps(gv, gv);
          __m256 d0 = _mm256_permute2f128_ps(lo, hi, 0x20);
          __m256 d1 = _mm256_permute2f128_ps(lo, hi, 0x31);
          _mm256_storeu_ps(gx0 + 2 * wo, _mm256_add_ps(
            _mm256_loadu_ps(gx0 + 2 * wo), d0));
          _mm256_storeu_ps(gx0 + 2 * wo + 8, _mm256_add_ps(
            _mm256_loadu_ps(gx0 + 2 * wo + 8), d1));
          _mm256_storeu_ps(gx1 + 2 * wo, _mm256_add_ps(
            _mm256_loadu_ps(gx1 + 2 * wo), d0));
          _mm256_storeu_ps(gx1 + 2 * wo + 8, _mm256_add_ps(
            _mm256_loadu_ps(gx1 + 2 * wo + 8), d1));
        }
        for (; wo < wout; wo++) {
          float gv = gr[wo] * 0.25f;
          gx0[2 * wo] += gv; gx0[2 * wo + 1] += gv;
          gx1[2 * wo] += gv; gx1[2 * wo + 1] += gv;
        }
      }
    }
  }
}
#define TN_POOL2_FWD_HOOK(T) \
  if (sizeof(T) == 4 && kernel == 2 && stride == 2 && \
      w == 2 * wout && h == 2 * hout) { \
    tn_pool2_f32_fwd_slices((const float*)x, (float*)y, arg, \
                            s0, s1, h, w, hout, wout, is_max); \
    return; \
  }
#define TN_POOL2_BWD_HOOK(T) \
  if (sizeof(T) == 4 && kernel == 2 && stride == 2 && \
      w == 2 * wout && h == 2 * hout) { \
    tn_pool2_f32_bwd_slices((const float*)g, arg, (float*)gx, \
                            s0, s1, h, w, hout, wout, is_max); \
    return; \
  }
#else
#define TN_POOL2_FWD_HOOK(T)
#define TN_POOL2_BWD_HOOK(T)
#endif
#define TN_POOL(T, NAME) \
typedef struct { \
  const T* x; T* y; int* arg; const T* g; T* gx; \
  int slices, h, w, hout, wout, kernel, stride, is_max, chunk; \
} NAME##_ctx; \
static void NAME##_fwd_slices(const T* x, T* y, int* arg, \
                              int s0, int s1, int h, int w, \
                              int hout, int wout, int kernel, \
                              int stride, int is_max) { \
  TN_POOL2_FWD_HOOK(T) \
  for (int s = s0; s < s1; s++) { \
    const T* xs = x + (long)s * h * w; \
    T* ys = y + (long)s * hout * wout; \
    int* args = arg + (long)s * hout * wout; \
    for (int ho = 0; ho < hout; ho++) { \
      for (int wo = 0; wo < wout; wo++) { \
        int hi0 = ho * stride, wi0 = wo * stride; \
        T best = xs[hi0 * w + wi0]; \
        int bestIdx = hi0 * w + wi0; \
        T total = 0; \
        for (int ki = 0; ki < kernel; ki++) { \
          const T* xrow = xs + (hi0 + ki) * w + wi0; \
          for (int kj = 0; kj < kernel; kj++) { \
            T v = xrow[kj]; \
            total += v; \
            if (v > best) { \
              best = v; \
              bestIdx = (hi0 + ki) * w + wi0 + kj; \
            } \
          } \
        } \
        int oi = ho * wout + wo; \
        ys[oi] = is_max ? best \
                        : total / (T)(kernel * kernel); \
        args[oi] = bestIdx; \
      } \
    } \
  } \
} \
static void NAME##_bwd_slices(const T* g, const int* arg, T* gx, \
                              int s0, int s1, int h, int w, \
                              int hout, int wout, int kernel, \
                              int stride, int is_max) { \
  TN_POOL2_BWD_HOOK(T) \
  for (int s = s0; s < s1; s++) { \
    const T* gs = g + (long)s * hout * wout; \
    T* gxs = gx + (long)s * h * w; \
    if (is_max) { \
      const int* args = arg + (long)s * hout * wout; \
      for (int i = 0; i < hout * wout; i++) \
        gxs[args[i]] += gs[i]; \
    } else { \
      T inv = (T)1 / (T)(kernel * kernel); \
      for (int ho = 0; ho < hout; ho++) \
        for (int wo = 0; wo < wout; wo++) { \
          T gv = gs[ho * wout + wo] * inv; \
          int hi0 = ho * stride, wi0 = wo * stride; \
          for (int ki = 0; ki < kernel; ki++) { \
            T* gxrow = gxs + (hi0 + ki) * w + wi0; \
            for (int kj = 0; kj < kernel; kj++) \
              gxrow[kj] += gv; \
          } \
        } \
    } \
  } \
} \
static void NAME##_fwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->slices ? begin + c->chunk \
                                         : c->slices; \
  if (begin < end) \
    NAME##_fwd_slices(c->x, c->y, c->arg, begin, end, c->h, \
                      c->w, c->hout, c->wout, c->kernel, \
                      c->stride, c->is_max); \
} \
static void NAME##_bwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->slices ? begin + c->chunk \
                                         : c->slices; \
  if (begin < end) \
    NAME##_bwd_slices(c->g, c->arg, c->gx, begin, end, c->h, \
                      c->w, c->hout, c->wout, c->kernel, \
                      c->stride, c->is_max); \
} \
static void NAME##_fwd(const T* x, T* y, int* arg, int slices, \
                       int h, int w, int hout, int wout, \
                       int kernel, int stride, int is_max) { \
  long long elems = (long long)slices * h * w; \
  if (!tn_pool_par_ok(elems)) { \
    NAME##_fwd_slices(x, y, arg, 0, slices, h, w, hout, wout, \
                      kernel, stride, is_max); \
    return; \
  } \
  NAME##_ctx c; \
  c.x = x; c.y = y; c.arg = arg; c.slices = slices; \
  c.h = h; c.w = w; c.hout = hout; c.wout = wout; \
  c.kernel = kernel; c.stride = stride; c.is_max = is_max; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (slices + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_fwd_task, &c, (slices + c.chunk - 1) / c.chunk, \
            elems); \
} \
static void NAME##_bwd(const T* g, const int* arg, T* gx, \
                       int slices, int h, int w, int hout, \
                       int wout, int kernel, int stride, \
                       int is_max) { \
  long long elems = (long long)slices * h * w; \
  if (!tn_pool_par_ok(elems)) { \
    NAME##_bwd_slices(g, arg, gx, 0, slices, h, w, hout, wout, \
                      kernel, stride, is_max); \
    return; \
  } \
  NAME##_ctx c; \
  c.g = g; c.arg = arg; c.gx = gx; c.slices = slices; \
  c.h = h; c.w = w; c.hout = hout; c.wout = wout; \
  c.kernel = kernel; c.stride = stride; c.is_max = is_max; \
  int want = tn_gemm_threads() * 2; \
  c.chunk = (slices + want - 1) / want; \
  if (c.chunk < 1) c.chunk = 1; \
  tn_parfor(NAME##_bwd_task, &c, (slices + c.chunk - 1) / c.chunk, \
            elems); \
}
TN_POOL(float, tn_pool_f32)
TN_POOL(double, tn_pool_f64)
""".}

proc tnPoolFwdF32(x, y: ptr UncheckedArray[float32],
                  arg: ptr UncheckedArray[cint],
                  slices, h, w, hout, wout, kernel, stride,
                  isMax: cint) {.importc: "tn_pool_f32_fwd", nodecl.}
proc tnPoolFwdF64(x, y: ptr UncheckedArray[float64],
                  arg: ptr UncheckedArray[cint],
                  slices, h, w, hout, wout, kernel, stride,
                  isMax: cint) {.importc: "tn_pool_f64_fwd", nodecl.}
proc tnPoolBwdF32(g: ptr UncheckedArray[float32],
                  arg: ptr UncheckedArray[cint],
                  gx: ptr UncheckedArray[float32],
                  slices, h, w, hout, wout, kernel, stride,
                  isMax: cint) {.importc: "tn_pool_f32_bwd", nodecl.}
proc tnPoolBwdF64(g: ptr UncheckedArray[float64],
                  arg: ptr UncheckedArray[cint],
                  gx: ptr UncheckedArray[float64],
                  slices, h, w, hout, wout, kernel, stride,
                  isMax: cint) {.importc: "tn_pool_f64_bwd", nodecl.}

proc pool2d[T](x: Tensor[T], kernel, stride: int,
               isMax: bool): Tensor[T] =
  doAssert x.ndim == 4
  let (n, ch, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
  let hout = (h - kernel) div stride + 1
  let wout = (w - kernel) div stride + 1
  doAssert hout > 0 and wout > 0
  let xc = contiguous(x)
  var data = newSeqUninit[T](n * ch * hout * wout)
  var argmaxIdx = newSeqUninit[cint](data.len)
  let slices = n * ch
  when T is float32:
    tnPoolFwdF32(xc.dataPtr,
                 cast[ptr UncheckedArray[T]](addr data[0]),
                 cast[ptr UncheckedArray[cint]](addr argmaxIdx[0]),
                 slices.cint, h.cint, w.cint, hout.cint,
                 wout.cint, kernel.cint, stride.cint, isMax.cint)
  else:
    tnPoolFwdF64(xc.dataPtr,
                 cast[ptr UncheckedArray[T]](addr data[0]),
                 cast[ptr UncheckedArray[cint]](addr argmaxIdx[0]),
                 slices.cint, h.cint, w.cint, hout.cint,
                 wout.cint, kernel.cint, stride.cint, isMax.cint)
  node(@[n, ch, hout, wout], data, [x], proc (grad: openArray[T]) =
    if x.requiresGrad:
      when T is float32:
        tnPoolBwdF32(
          cast[ptr UncheckedArray[T]](unsafeAddr grad[0]),
          cast[ptr UncheckedArray[cint]](addr argmaxIdx[0]),
          x.gradPtr, slices.cint, h.cint, w.cint, hout.cint,
          wout.cint, kernel.cint, stride.cint, isMax.cint)
      else:
        tnPoolBwdF64(
          cast[ptr UncheckedArray[T]](unsafeAddr grad[0]),
          cast[ptr UncheckedArray[cint]](addr argmaxIdx[0]),
          x.gradPtr, slices.cint, h.cint, w.cint, hout.cint,
          wout.cint, kernel.cint, stride.cint, isMax.cint))

proc maxPool2d*[T](x: Tensor[T], kernel: int, stride = -1): Tensor[T] =
  pool2d(x, kernel, if stride < 0: kernel else: stride, true)

proc avgPool2d*[T](x: Tensor[T], kernel: int, stride = -1): Tensor[T] =
  pool2d(x, kernel, if stride < 0: kernel else: stride, false)

proc flatten*[T](x: Tensor[T], startDim = 1): Tensor[T] =
  ## [N, ...] -> [N, resto], como `torch.flatten(x, 1)`.
  let nd = normalizeDim(startDim, x.ndim)
  var shape = x.shape[0 ..< nd]
  var rest = 1
  for i in nd ..< x.ndim: rest *= x.shape[i]
  shape.add rest
  reshape(x, shape)

# --------------------------------------------------------------- Embedding

type
  Embedding*[T: float32 | float64] = object
    weight*: Tensor[T]  ## [numEmbeddings, embeddingDim]

proc initEmbedding*[T: float32 | float64](numEmbeddings, embeddingDim: int,
                                          rng: var Rand): Embedding[T] =
  Embedding[T](weight: randn[T](@[numEmbeddings, embeddingDim], rng, 1.0, true))

proc forward*[T](e: Embedding[T], indices: openArray[int]): Tensor[T] =
  ## indices: [n] -> [n, embeddingDim]. Índice repetido acumula grad.
  indexSelect(e.weight, 0, indices)

proc forward*[T](e: Embedding[T], indices: seq[seq[int]]): Tensor[T] =
  ## indices: [batch, seq] -> [batch, seq, embeddingDim].
  var flat: seq[int]
  for row in indices: flat.add row
  reshape(indexSelect(e.weight, 0, flat),
          @[indices.len, indices[0].len, e.weight.shape[1]])

proc parameters*[T](e: Embedding[T]): seq[Tensor[T]] = @[e.weight]

# --------------------------------------------------------------- LayerNorm

# LayerNorm/RMSNorm fundidas em C emitido: um passe por linha no
# forward (mean/var ou rms + normaliza) e um no backward, contra
# ~8 passes elementwise/redução + grafo da composição de ops
# (medido: LN 4096x1024 fwd+bwd ~43 cpu_ms composto). Salva
# mu/rstd (ou rstd) por linha p/ o backward. Ordem de soma das
# reduções muda (4 acumuladores): arredondamento declarado.
{.emit: """
#include <math.h>
#define TN_LN_FWD(T, NAME, SQRT) \
static void NAME(const T* __restrict__ x, \
                 const T* __restrict__ gamma, \
                 const T* __restrict__ beta, \
                 T* __restrict__ y, T* __restrict__ mu_out, \
                 T* __restrict__ rstd_out, int rows, int cols, \
                 double eps) { \
  for (int r = 0; r < rows; r++) { \
    const T* xr = x + (long)r * cols; \
    T s0 = 0, s1 = 0, s2 = 0, s3 = 0; \
    int j = 0; \
    for (; j + 4 <= cols; j += 4) { \
      s0 += xr[j]; s1 += xr[j+1]; s2 += xr[j+2]; s3 += xr[j+3]; \
    } \
    for (; j < cols; j++) s0 += xr[j]; \
    T mu = (s0 + s1 + s2 + s3) / (T)cols; \
    s0 = s1 = s2 = s3 = 0; \
    for (j = 0; j + 4 <= cols; j += 4) { \
      T d0 = xr[j] - mu, d1 = xr[j+1] - mu; \
      T d2 = xr[j+2] - mu, d3 = xr[j+3] - mu; \
      s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2; s3 += d3 * d3; \
    } \
    for (; j < cols; j++) { T d = xr[j] - mu; s0 += d * d; } \
    T var = (s0 + s1 + s2 + s3) / (T)cols; \
    T rstd = (T)1 / SQRT(var + (T)eps); \
    mu_out[r] = mu; \
    rstd_out[r] = rstd; \
    T* yr = y + (long)r * cols; \
    for (j = 0; j < cols; j++) \
      yr[j] = (xr[j] - mu) * rstd * gamma[j] + beta[j]; \
  } \
}
TN_LN_FWD(float, tn_ln_fwd_f32, sqrtf)
TN_LN_FWD(double, tn_ln_fwd_f64, sqrt)
/* Backward: dx acumula em gx; dgamma/dbeta acumulam nos buffers
   (zerados pelo chamador quando o pai pede gradiente; passe
   ponteiros validos sempre, com flag do lado Nim). */
#define TN_LN_BWD(T, NAME) \
static void NAME(const T* __restrict__ x, \
                 const T* __restrict__ gamma, \
                 const T* __restrict__ g, \
                 const T* __restrict__ mu_in, \
                 const T* __restrict__ rstd_in, \
                 T* __restrict__ gx, T* __restrict__ dgamma, \
                 T* __restrict__ dbeta, int rows, int cols, \
                 int do_x, int do_gamma, int do_beta, int ow_x) { \
  for (int r = 0; r < rows; r++) { \
    const T* xr = x + (long)r * cols; \
    const T* gr = g + (long)r * cols; \
    T mu = mu_in[r]; \
    T rstd = rstd_in[r]; \
    T s_dxhat = 0, s_dxhat_xhat = 0; \
    for (int j = 0; j < cols; j++) { \
      T xhat = (xr[j] - mu) * rstd; \
      T dxhat = gr[j] * gamma[j]; \
      s_dxhat += dxhat; \
      s_dxhat_xhat += dxhat * xhat; \
      if (do_gamma) dgamma[j] += gr[j] * xhat; \
      if (do_beta) dbeta[j] += gr[j]; \
    } \
    if (do_x) { \
      T* gxr = gx + (long)r * cols; \
      T coef = rstd / (T)cols; \
      for (int j = 0; j < cols; j++) { \
        T xhat = (xr[j] - mu) * rstd; \
        T dxhat = gr[j] * gamma[j]; \
        gxr[j] = (ow_x ? (T)0 : gxr[j]) + coef * ((T)cols * dxhat - s_dxhat - \
                          xhat * s_dxhat_xhat); \
      } \
    } \
  } \
}
TN_LN_BWD(float, tn_ln_bwd_f32)
TN_LN_BWD(double, tn_ln_bwd_f64)
#define TN_RMS_FWD(T, NAME, SQRT) \
static void NAME(const T* __restrict__ x, \
                 const T* __restrict__ gamma, \
                 T* __restrict__ y, T* __restrict__ rstd_out, \
                 int rows, int cols, double eps) { \
  for (int r = 0; r < rows; r++) { \
    const T* xr = x + (long)r * cols; \
    T s0 = 0, s1 = 0, s2 = 0, s3 = 0; \
    int j = 0; \
    for (; j + 4 <= cols; j += 4) { \
      s0 += xr[j] * xr[j]; s1 += xr[j+1] * xr[j+1]; \
      s2 += xr[j+2] * xr[j+2]; s3 += xr[j+3] * xr[j+3]; \
    } \
    for (; j < cols; j++) s0 += xr[j] * xr[j]; \
    T ms = (s0 + s1 + s2 + s3) / (T)cols; \
    T rstd = (T)1 / SQRT(ms + (T)eps); \
    rstd_out[r] = rstd; \
    T* yr = y + (long)r * cols; \
    for (j = 0; j < cols; j++) yr[j] = xr[j] * rstd * gamma[j]; \
  } \
}
TN_RMS_FWD(float, tn_rms_fwd_f32, sqrtf)
TN_RMS_FWD(double, tn_rms_fwd_f64, sqrt)
#define TN_RMS_BWD(T, NAME) \
static void NAME(const T* __restrict__ x, \
                 const T* __restrict__ gamma, \
                 const T* __restrict__ g, \
                 const T* __restrict__ rstd_in, \
                 T* __restrict__ gx, T* __restrict__ dgamma, \
                 int rows, int cols, int do_x, int do_gamma, int ow_x) { \
  for (int r = 0; r < rows; r++) { \
    const T* xr = x + (long)r * cols; \
    const T* gr = g + (long)r * cols; \
    T rstd = rstd_in[r]; \
    T s = 0; \
    for (int j = 0; j < cols; j++) { \
      T xhat = xr[j] * rstd; \
      s += gr[j] * gamma[j] * xhat; \
      if (do_gamma) dgamma[j] += gr[j] * xhat; \
    } \
    if (do_x) { \
      T* gxr = gx + (long)r * cols; \
      T coef = rstd / (T)cols; \
      for (int j = 0; j < cols; j++) { \
        T xhat = xr[j] * rstd; \
        gxr[j] = (ow_x ? (T)0 : gxr[j]) + rstd * gr[j] * gamma[j] - coef * xhat * s; \
      } \
    } \
  } \
}
TN_RMS_BWD(float, tn_rms_bwd_f32)
TN_RMS_BWD(double, tn_rms_bwd_f64)
#ifdef TN_NN_AVX2
/* LN/RMS f32 AVX2 explicitos (reducoes com 4 acumuladores
   vetoriais; ordem de soma muda, declarado). LN 4096x1024
   fwd+bwd Kaggle era 13,3 ms contra 6,3 do PyTorch. */
static float tn_nn_hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                        _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}
static void tn_ln_fwd_f32_vec(const float* __restrict__ x,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ y, float* __restrict__ mu_out,
    float* __restrict__ rstd_out, int rows, int cols, double eps) {
  int ln_old = getenv("TORCHNIM_LN_OLD") ? 1 : 0;
  for (int r = 0; r < rows; r++) {
    const float* xr = x + (long)r * cols;
    /* Uma passada: soma e soma de quadrados de (x - x0), x0 = xr[0]
       (deslocamento mantem a variancia estavel); var = E[d^2]-E[d]^2.
       Se o deslocamento for ruim (cancelamento: var << E[d^2] ou
       var < 0), refaz a passada exata em volta da media.
       TORCHNIM_LN_OLD=1 volta p/ duas passadas (A/B). */
    float x0 = cols > 0 ? xr[0] : 0.0f;
    __m256 vx0 = _mm256_set1_ps(x0);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
    __m256 q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 32 <= cols; j += 32) {
      __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vx0);
      __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vx0);
      __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 16), vx0);
      __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 24), vx0);
      a0 = _mm256_add_ps(a0, d0); a1 = _mm256_add_ps(a1, d1);
      a2 = _mm256_add_ps(a2, d2); a3 = _mm256_add_ps(a3, d3);
      q0 = _mm256_fmadd_ps(d0, d0, q0);
      q1 = _mm256_fmadd_ps(d1, d1, q1);
      q2 = _mm256_fmadd_ps(d2, d2, q2);
      q3 = _mm256_fmadd_ps(d3, d3, q3);
    }
    for (; j + 8 <= cols; j += 8) {
      __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vx0);
      a0 = _mm256_add_ps(a0, d);
      q0 = _mm256_fmadd_ps(d, d, q0);
    }
    float sum = tn_nn_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                         _mm256_add_ps(a2, a3)));
    float qsum = tn_nn_hsum(_mm256_add_ps(_mm256_add_ps(q0, q1),
                                          _mm256_add_ps(q2, q3)));
    for (; j < cols; j++) {
      float d = xr[j] - x0; sum += d; qsum += d * d;
    }
    float dmu = sum / (float)cols;
    float mu = x0 + dmu;
    float var = qsum / (float)cols - dmu * dmu;
    if (ln_old || var < 0.0f ||
        var < 1e-4f * (qsum / (float)cols)) {
      __m256 vmu2 = _mm256_set1_ps(mu);
      a0 = a1 = a2 = a3 = _mm256_setzero_ps();
      j = 0;
      for (; j + 32 <= cols; j += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vmu2);
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vmu2);
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 16), vmu2);
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(xr + j + 24), vmu2);
        a0 = _mm256_fmadd_ps(d0, d0, a0);
        a1 = _mm256_fmadd_ps(d1, d1, a1);
        a2 = _mm256_fmadd_ps(d2, d2, a2);
        a3 = _mm256_fmadd_ps(d3, d3, a3);
      }
      for (; j + 8 <= cols; j += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(xr + j), vmu2);
        a0 = _mm256_fmadd_ps(d, d, a0);
      }
      float vsum = tn_nn_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                            _mm256_add_ps(a2, a3)));
      for (; j < cols; j++) { float d = xr[j] - mu; vsum += d * d; }
      var = vsum / (float)cols;
    }
    __m256 vmu = _mm256_set1_ps(mu);
    float rstd = 1.0f / sqrtf(var + (float)eps);
    mu_out[r] = mu;
    rstd_out[r] = rstd;
    __m256 vrstd = _mm256_set1_ps(rstd);
    float* yr = y + (long)r * cols;
    j = 0;
    for (; j + 8 <= cols; j += 8) {
      __m256 xhat = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_loadu_ps(xr + j), vmu), vrstd);
      _mm256_storeu_ps(yr + j, _mm256_fmadd_ps(
        xhat, _mm256_loadu_ps(gamma + j),
        _mm256_loadu_ps(beta + j)));
    }
    for (; j < cols; j++)
      yr[j] = (xr[j] - mu) * rstd * gamma[j] + beta[j];
  }
}
static void tn_ln_bwd_f32_vec(const float* __restrict__ x,
    const float* __restrict__ gamma, const float* __restrict__ g,
    const float* __restrict__ mu_in,
    const float* __restrict__ rstd_in, float* __restrict__ gx,
    float* __restrict__ dgamma, float* __restrict__ dbeta,
    int rows, int cols, int do_x, int do_gamma, int do_beta, int ow_x) {
  for (int r = 0; r < rows; r++) {
    const float* xr = x + (long)r * cols;
    const float* gr = g + (long)r * cols;
    float mu = mu_in[r];
    float rstd = rstd_in[r];
    __m256 vmu = _mm256_set1_ps(mu);
    __m256 vrstd = _mm256_set1_ps(rstd);
    __m256 s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
    __m256 s1b = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    int j = 0;
    for (; j + 16 <= cols; j += 16) {
      __m256 xhat0 = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_loadu_ps(xr + j), vmu), vrstd);
      __m256 gv0 = _mm256_loadu_ps(gr + j);
      __m256 dxhat0 = _mm256_mul_ps(gv0, _mm256_loadu_ps(gamma + j));
      __m256 xhat1 = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_loadu_ps(xr + j + 8), vmu), vrstd);
      __m256 gv1 = _mm256_loadu_ps(gr + j + 8);
      __m256 dxhat1 = _mm256_mul_ps(gv1,
                                    _mm256_loadu_ps(gamma + j + 8));
      s1 = _mm256_add_ps(s1, dxhat0);
      s2 = _mm256_fmadd_ps(dxhat0, xhat0, s2);
      s1b = _mm256_add_ps(s1b, dxhat1);
      s2b = _mm256_fmadd_ps(dxhat1, xhat1, s2b);
      if (do_gamma) {
        _mm256_storeu_ps(dgamma + j, _mm256_fmadd_ps(
          gv0, xhat0, _mm256_loadu_ps(dgamma + j)));
        _mm256_storeu_ps(dgamma + j + 8, _mm256_fmadd_ps(
          gv1, xhat1, _mm256_loadu_ps(dgamma + j + 8)));
      }
      if (do_beta) {
        _mm256_storeu_ps(dbeta + j, _mm256_add_ps(
          _mm256_loadu_ps(dbeta + j), gv0));
        _mm256_storeu_ps(dbeta + j + 8, _mm256_add_ps(
          _mm256_loadu_ps(dbeta + j + 8), gv1));
      }
    }
    for (; j + 8 <= cols; j += 8) {
      __m256 xhat = _mm256_mul_ps(
        _mm256_sub_ps(_mm256_loadu_ps(xr + j), vmu), vrstd);
      __m256 gv = _mm256_loadu_ps(gr + j);
      __m256 dxhat = _mm256_mul_ps(gv, _mm256_loadu_ps(gamma + j));
      s1 = _mm256_add_ps(s1, dxhat);
      s2 = _mm256_fmadd_ps(dxhat, xhat, s2);
      if (do_gamma)
        _mm256_storeu_ps(dgamma + j, _mm256_fmadd_ps(
          gv, xhat, _mm256_loadu_ps(dgamma + j)));
      if (do_beta)
        _mm256_storeu_ps(dbeta + j, _mm256_add_ps(
          _mm256_loadu_ps(dbeta + j), gv));
    }
    float s_dxhat = tn_nn_hsum(_mm256_add_ps(s1, s1b));
    float s_dxhat_xhat = tn_nn_hsum(_mm256_add_ps(s2, s2b));
    for (; j < cols; j++) {
      float xhat = (xr[j] - mu) * rstd;
      float dxhat = gr[j] * gamma[j];
      s_dxhat += dxhat;
      s_dxhat_xhat += dxhat * xhat;
      if (do_gamma) dgamma[j] += gr[j] * xhat;
      if (do_beta) dbeta[j] += gr[j];
    }
    if (do_x) {
      float* gxr = gx + (long)r * cols;
      float coef = rstd / (float)cols;
      __m256 vcoef = _mm256_set1_ps(coef);
      __m256 vcols = _mm256_set1_ps((float)cols);
      __m256 vs1 = _mm256_set1_ps(s_dxhat);
      __m256 vs2 = _mm256_set1_ps(s_dxhat_xhat);
      j = 0;
      for (; j + 8 <= cols; j += 8) {
        __m256 xhat = _mm256_mul_ps(
          _mm256_sub_ps(_mm256_loadu_ps(xr + j), vmu), vrstd);
        __m256 dxhat = _mm256_mul_ps(_mm256_loadu_ps(gr + j),
                                     _mm256_loadu_ps(gamma + j));
        __m256 val = _mm256_fnmadd_ps(xhat, vs2,
                       _mm256_sub_ps(_mm256_mul_ps(vcols, dxhat),
                                     vs1));
        ow_x ? _mm256_storeu_ps(gxr + j, _mm256_mul_ps(vcoef, val)) : _mm256_storeu_ps(gxr + j, _mm256_fmadd_ps(vcoef, val, _mm256_loadu_ps(gxr + j)));
      }
      for (; j < cols; j++) {
        float xhat = (xr[j] - mu) * rstd;
        float dxhat = gr[j] * gamma[j];
        gxr[j] = (ow_x ? 0.0f : gxr[j]) + coef * ((float)cols * dxhat - s_dxhat -
                          xhat * s_dxhat_xhat);
      }
    }
  }
}
static void tn_rms_fwd_f32_vec(const float* __restrict__ x,
    const float* __restrict__ gamma, float* __restrict__ y,
    float* __restrict__ rstd_out, int rows, int cols, double eps) {
  for (int r = 0; r < rows; r++) {
    const float* xr = x + (long)r * cols;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int j = 0;
    for (; j + 32 <= cols; j += 32) {
      __m256 x0 = _mm256_loadu_ps(xr + j);
      __m256 x1 = _mm256_loadu_ps(xr + j + 8);
      __m256 x2 = _mm256_loadu_ps(xr + j + 16);
      __m256 x3 = _mm256_loadu_ps(xr + j + 24);
      a0 = _mm256_fmadd_ps(x0, x0, a0);
      a1 = _mm256_fmadd_ps(x1, x1, a1);
      a2 = _mm256_fmadd_ps(x2, x2, a2);
      a3 = _mm256_fmadd_ps(x3, x3, a3);
    }
    for (; j + 8 <= cols; j += 8) {
      __m256 xv = _mm256_loadu_ps(xr + j);
      a0 = _mm256_fmadd_ps(xv, xv, a0);
    }
    float sum = tn_nn_hsum(_mm256_add_ps(_mm256_add_ps(a0, a1),
                                         _mm256_add_ps(a2, a3)));
    for (; j < cols; j++) sum += xr[j] * xr[j];
    float rstd = 1.0f / sqrtf(sum / (float)cols + (float)eps);
    rstd_out[r] = rstd;
    __m256 vrstd = _mm256_set1_ps(rstd);
    float* yr = y + (long)r * cols;
    j = 0;
    for (; j + 8 <= cols; j += 8)
      _mm256_storeu_ps(yr + j, _mm256_mul_ps(
        _mm256_mul_ps(_mm256_loadu_ps(xr + j), vrstd),
        _mm256_loadu_ps(gamma + j)));
    for (; j < cols; j++) yr[j] = xr[j] * rstd * gamma[j];
  }
}
static void tn_rms_bwd_f32_vec(const float* __restrict__ x,
    const float* __restrict__ gamma, const float* __restrict__ g,
    const float* __restrict__ rstd_in, float* __restrict__ gx,
    float* __restrict__ dgamma, int rows, int cols,
    int do_x, int do_gamma, int ow_x) {
  for (int r = 0; r < rows; r++) {
    const float* xr = x + (long)r * cols;
    const float* gr = g + (long)r * cols;
    float rstd = rstd_in[r];
    __m256 vrstd = _mm256_set1_ps(rstd);
    __m256 sacc = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
      __m256 xhat = _mm256_mul_ps(_mm256_loadu_ps(xr + j), vrstd);
      __m256 gv = _mm256_loadu_ps(gr + j);
      sacc = _mm256_fmadd_ps(
        _mm256_mul_ps(gv, _mm256_loadu_ps(gamma + j)), xhat, sacc);
      if (do_gamma)
        _mm256_storeu_ps(dgamma + j, _mm256_fmadd_ps(
          gv, xhat, _mm256_loadu_ps(dgamma + j)));
    }
    float s = tn_nn_hsum(sacc);
    for (; j < cols; j++) {
      float xhat = xr[j] * rstd;
      s += gr[j] * gamma[j] * xhat;
      if (do_gamma) dgamma[j] += gr[j] * xhat;
    }
    if (do_x) {
      float* gxr = gx + (long)r * cols;
      float coef = rstd / (float)cols;
      __m256 vcoef_s = _mm256_set1_ps(coef * s);
      j = 0;
      for (; j + 8 <= cols; j += 8) {
        __m256 xhat = _mm256_mul_ps(_mm256_loadu_ps(xr + j), vrstd);
        __m256 val = _mm256_fnmadd_ps(vcoef_s, xhat,
          _mm256_mul_ps(vrstd, _mm256_mul_ps(
            _mm256_loadu_ps(gr + j),
            _mm256_loadu_ps(gamma + j))));
        ow_x ? _mm256_storeu_ps(gxr + j, val) : _mm256_storeu_ps(gxr + j, _mm256_add_ps(_mm256_loadu_ps(gxr + j), val));
      }
      for (; j < cols; j++) {
        float xhat = xr[j] * rstd;
        gxr[j] = (ow_x ? 0.0f : gxr[j]) + rstd * gr[j] * gamma[j] - coef * xhat * s;
      }
    }
  }
}
#define TN_LN_F32_IMPL tn_ln_fwd_f32_vec
#define TN_LN_BWD_F32_IMPL tn_ln_bwd_f32_vec
#define TN_RMS_F32_IMPL tn_rms_fwd_f32_vec
#define TN_RMS_BWD_F32_IMPL tn_rms_bwd_f32_vec
#else
#define TN_LN_F32_IMPL tn_ln_fwd_f32
#define TN_LN_BWD_F32_IMPL tn_ln_bwd_f32
#define TN_RMS_F32_IMPL tn_rms_fwd_f32
#define TN_RMS_BWD_F32_IMPL tn_rms_bwd_f32
#endif

/* LN/RMS com threads por linha (pool do tensor.nim). Forward:
   linhas disjuntas. Backward: dgamma/dbeta acumulam entre linhas,
   entao cada tarefa tem buffer parcial proprio e o fim reduz.
   Limiar 2M elementos, TORCHNIM_EW_THREADS=0 desliga (mesma
   regra do elementwise). */
#include <stdlib.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
static int tn_nn_par_ok(long long elems) {
  const char* e = getenv("TORCHNIM_EW_THREADS");
  if (e && e[0] == '0') return 0;
  return elems >= 2097152 && tn_gemm_threads() > 1;
}
static int tn_nn_chunk(int rows) {
  int want = tn_gemm_threads() * 2;
  int chunk = (rows + want - 1) / want;
  return chunk < 1 ? 1 : chunk;
}
#define TN_LN_FWD_PAR(T, NAME, IMPL) \
typedef struct { \
  const T* x; const T* gamma; const T* beta; \
  T* y; T* mu; T* rstd; int rows, cols, chunk; double eps; \
} NAME##_ctx; \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin >= end) return; \
  IMPL(c->x + (long)begin * c->cols, c->gamma, c->beta, \
       c->y + (long)begin * c->cols, c->mu + begin, \
       c->rstd + begin, end - begin, c->cols, c->eps); \
} \
static void NAME(const T* x, const T* gamma, const T* beta, \
                 T* y, T* mu, T* rstd, int rows, int cols, \
                 double eps) { \
  if (!tn_nn_par_ok((long long)rows * cols)) { \
    IMPL(x, gamma, beta, y, mu, rstd, rows, cols, eps); \
    return; \
  } \
  NAME##_ctx c; \
  c.x = x; c.gamma = gamma; c.beta = beta; c.y = y; \
  c.mu = mu; c.rstd = rstd; c.rows = rows; c.cols = cols; \
  c.chunk = tn_nn_chunk(rows); c.eps = eps; \
  tn_parfor(NAME##_task, &c, (rows + c.chunk - 1) / c.chunk, \
            (long long)rows * cols); \
}
TN_LN_FWD_PAR(float, tn_ln_fwd_f32_par, TN_LN_F32_IMPL)
TN_LN_FWD_PAR(double, tn_ln_fwd_f64_par, tn_ln_fwd_f64)
#define TN_RMS_FWD_PAR(T, NAME, IMPL) \
typedef struct { \
  const T* x; const T* gamma; T* y; T* rstd; \
  int rows, cols, chunk; double eps; \
} NAME##_ctx; \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin >= end) return; \
  IMPL(c->x + (long)begin * c->cols, c->gamma, \
       c->y + (long)begin * c->cols, c->rstd + begin, \
       end - begin, c->cols, c->eps); \
} \
static void NAME(const T* x, const T* gamma, T* y, T* rstd, \
                 int rows, int cols, double eps) { \
  if (!tn_nn_par_ok((long long)rows * cols)) { \
    IMPL(x, gamma, y, rstd, rows, cols, eps); \
    return; \
  } \
  NAME##_ctx c; \
  c.x = x; c.gamma = gamma; c.y = y; c.rstd = rstd; \
  c.rows = rows; c.cols = cols; \
  c.chunk = tn_nn_chunk(rows); c.eps = eps; \
  tn_parfor(NAME##_task, &c, (rows + c.chunk - 1) / c.chunk, \
            (long long)rows * cols); \
}
TN_RMS_FWD_PAR(float, tn_rms_fwd_f32_par, TN_RMS_F32_IMPL)
TN_RMS_FWD_PAR(double, tn_rms_fwd_f64_par, tn_rms_fwd_f64)
#define TN_LN_BWD_PAR(T, NAME, IMPL) \
typedef struct { \
  const T* x; const T* gamma; const T* g; \
  const T* mu; const T* rstd; T* gx; \
  T* partials; int rows, cols, chunk; \
  int do_x, do_gamma, do_beta, ow_x; \
} NAME##_ctx; \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin >= end) return; \
  T* dg = c->partials + (long)task * 2 * c->cols; \
  T* db = dg + c->cols; \
  for (int j = 0; j < 2 * c->cols; j++) dg[j] = 0; \
  IMPL(c->x + (long)begin * c->cols, c->gamma, \
       c->g + (long)begin * c->cols, c->mu + begin, \
       c->rstd + begin, \
       c->gx ? c->gx + (long)begin * c->cols : c->gx, \
       dg, db, end - begin, c->cols, \
       c->do_x, c->do_gamma, c->do_beta, c->ow_x); \
} \
static void NAME(const T* x, const T* gamma, const T* g, \
                 const T* mu, const T* rstd, T* gx, \
                 T* dgamma, T* dbeta, int rows, int cols, \
                 int do_x, int do_gamma, int do_beta, int ow_x) { \
  if (!tn_nn_par_ok((long long)rows * cols) || \
      (!do_gamma && !do_beta)) { \
    if (tn_nn_par_ok((long long)rows * cols) && do_x && \
        !do_gamma && !do_beta) { \
      /* so dx: linhas disjuntas, sem parcial */ \
    } else { \
      IMPL(x, gamma, g, mu, rstd, gx, dgamma, dbeta, rows, \
           cols, do_x, do_gamma, do_beta, ow_x); \
      return; \
    } \
  } \
  int chunk = tn_nn_chunk(rows); \
  int ntasks = (rows + chunk - 1) / chunk; \
  T* partials = (T*)malloc(sizeof(T) * (long)ntasks * 2 * cols); \
  NAME##_ctx c; \
  c.x = x; c.gamma = gamma; c.g = g; c.mu = mu; c.rstd = rstd; \
  c.gx = gx; c.partials = partials; c.rows = rows; \
  c.cols = cols; c.chunk = chunk; \
  c.do_x = do_x; c.do_gamma = do_gamma; c.do_beta = do_beta; \
  c.ow_x = ow_x; \
  tn_parfor(NAME##_task, &c, ntasks, (long long)rows * cols); \
  for (int t = 0; t < ntasks; t++) { \
    T* dg = partials + (long)t * 2 * cols; \
    if (do_gamma) \
      for (int j = 0; j < cols; j++) dgamma[j] += dg[j]; \
    if (do_beta) \
      for (int j = 0; j < cols; j++) dbeta[j] += dg[cols + j]; \
  } \
  free(partials); \
}
TN_LN_BWD_PAR(float, tn_ln_bwd_f32_par, TN_LN_BWD_F32_IMPL)
TN_LN_BWD_PAR(double, tn_ln_bwd_f64_par, tn_ln_bwd_f64)
#define TN_RMS_BWD_PAR(T, NAME, IMPL) \
typedef struct { \
  const T* x; const T* gamma; const T* g; const T* rstd; \
  T* gx; T* partials; int rows, cols, chunk; \
  int do_x, do_gamma, ow_x; \
} NAME##_ctx; \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin >= end) return; \
  T* dg = c->partials + (long)task * c->cols; \
  for (int j = 0; j < c->cols; j++) dg[j] = 0; \
  IMPL(c->x + (long)begin * c->cols, c->gamma, \
       c->g + (long)begin * c->cols, c->rstd + begin, \
       c->gx ? c->gx + (long)begin * c->cols : c->gx, dg, \
       end - begin, c->cols, c->do_x, c->do_gamma, c->ow_x); \
} \
static void NAME(const T* x, const T* gamma, const T* g, \
                 const T* rstd, T* gx, T* dgamma, \
                 int rows, int cols, int do_x, int do_gamma, int ow_x) { \
  if (!tn_nn_par_ok((long long)rows * cols)) { \
    IMPL(x, gamma, g, rstd, gx, dgamma, rows, cols, do_x, \
         do_gamma, ow_x); \
    return; \
  } \
  int chunk = tn_nn_chunk(rows); \
  int ntasks = (rows + chunk - 1) / chunk; \
  T* partials = (T*)malloc(sizeof(T) * (long)ntasks * cols); \
  NAME##_ctx c; \
  c.x = x; c.gamma = gamma; c.g = g; c.rstd = rstd; \
  c.gx = gx; c.partials = partials; c.rows = rows; \
  c.cols = cols; c.chunk = chunk; \
  c.do_x = do_x; c.do_gamma = do_gamma; c.ow_x = ow_x; \
  tn_parfor(NAME##_task, &c, ntasks, (long long)rows * cols); \
  if (do_gamma) \
    for (int t = 0; t < ntasks; t++) { \
      T* dg = partials + (long)t * cols; \
      for (int j = 0; j < cols; j++) dgamma[j] += dg[j]; \
    } \
  free(partials); \
}
TN_RMS_BWD_PAR(float, tn_rms_bwd_f32_par, TN_RMS_BWD_F32_IMPL)
TN_RMS_BWD_PAR(double, tn_rms_bwd_f64_par, tn_rms_bwd_f64)
""".}

proc tnLnFwdF32(x, gamma, beta, y, mu, rstd:
                  ptr UncheckedArray[float32],
                rows, cols: cint, eps: float64)
  {.importc: "tn_ln_fwd_f32_par", nodecl.}
proc tnLnFwdF64(x, gamma, beta, y, mu, rstd:
                  ptr UncheckedArray[float64],
                rows, cols: cint, eps: float64)
  {.importc: "tn_ln_fwd_f64_par", nodecl.}
proc tnLnBwdF32(x, gamma, g, mu, rstd, gx, dgamma, dbeta:
                  ptr UncheckedArray[float32],
                rows, cols: cint, doX, doGamma, doBeta, owX: cint)
  {.importc: "tn_ln_bwd_f32_par", nodecl.}
proc tnLnBwdF64(x, gamma, g, mu, rstd, gx, dgamma, dbeta:
                  ptr UncheckedArray[float64],
                rows, cols: cint, doX, doGamma, doBeta, owX: cint)
  {.importc: "tn_ln_bwd_f64_par", nodecl.}
proc tnRmsFwdF32(x, gamma, y, rstd: ptr UncheckedArray[float32],
                 rows, cols: cint, eps: float64)
  {.importc: "tn_rms_fwd_f32_par", nodecl.}
proc tnRmsFwdF64(x, gamma, y, rstd: ptr UncheckedArray[float64],
                 rows, cols: cint, eps: float64)
  {.importc: "tn_rms_fwd_f64_par", nodecl.}
proc tnRmsBwdF32(x, gamma, g, rstd, gx, dgamma:
                   ptr UncheckedArray[float32],
                 rows, cols: cint, doX, doGamma, owX: cint)
  {.importc: "tn_rms_bwd_f32_par", nodecl.}
proc tnRmsBwdF64(x, gamma, g, rstd, gx, dgamma:
                   ptr UncheckedArray[float64],
                 rows, cols: cint, doX, doGamma, owX: cint)
  {.importc: "tn_rms_bwd_f64_par", nodecl.}

type
  LayerNorm*[T: float32 | float64] = object
    weight*: Tensor[T]  ## gamma [normalizedShape]
    bias*: Tensor[T]    ## beta  [normalizedShape]
    eps*: float64

proc initLayerNorm*[T: float32 | float64](normalizedShape: int,
                                          eps = 1e-5): LayerNorm[T] =
  LayerNorm[T](weight: ones[T](@[normalizedShape], true),
               bias: zeros[T](@[normalizedShape], true), eps: eps)

proc forward*[T](ln: LayerNorm[T], x: Tensor[T]): Tensor[T] =
  ## Normaliza na última dim: (x - mean) / sqrt(var + eps) * gamma + beta.
  ## CPU contíguo: kernel fundido (um passe/linha fwd e bwd). CUDA ou
  ## não-contíguo: composição de ops como antes.
  if x.device == devCpu and x.isContiguous and x.ndim >= 1 and
     x.shape[^1] == ln.weight.shape[0]:
    let cols = x.shape[^1]
    let rows = x.numel div cols
    var data = newSeqUninit[T](x.numel)
    var mu = newSeqUninit[T](rows)
    var rstd = newSeqUninit[T](rows)
    let xp = x.dataPtr
    let gp = ln.weight.dataPtr
    let bp = ln.bias.dataPtr
    if rows > 0:
      when T is float32:
        tnLnFwdF32(xp, gp, bp,
                   cast[ptr UncheckedArray[T]](addr data[0]),
                   cast[ptr UncheckedArray[T]](addr mu[0]),
                   cast[ptr UncheckedArray[T]](addr rstd[0]),
                   rows.cint, cols.cint, ln.eps)
      else:
        tnLnFwdF64(xp, gp, bp,
                   cast[ptr UncheckedArray[T]](addr data[0]),
                   cast[ptr UncheckedArray[T]](addr mu[0]),
                   cast[ptr UncheckedArray[T]](addr rstd[0]),
                   rows.cint, cols.cint, ln.eps)
    let gamma = ln.weight
    let beta = ln.bias
    return node(x.shape, data, [x, gamma, beta],
      proc (grad: openArray[T]) =
        if rows == 0: return
        var dummy = newSeq[T](1)
        let dummyPtr = cast[ptr UncheckedArray[T]](addr dummy[0])
        let gx = if x.requiresGrad: x.gradPtr else: dummyPtr
        let dg = if gamma.requiresGrad: gamma.gradPtr
                 else: dummyPtr
        let db = if beta.requiresGrad: beta.gradPtr else: dummyPtr
        when T is float32:
          tnLnBwdF32(xp, gp,
                     cast[ptr UncheckedArray[T]](
                       unsafeAddr grad[0]),
                     cast[ptr UncheckedArray[T]](addr mu[0]),
                     cast[ptr UncheckedArray[T]](addr rstd[0]),
                     gx, dg, db, rows.cint, cols.cint,
                     x.requiresGrad.cint, gamma.requiresGrad.cint,
                     beta.requiresGrad.cint, x.gradIsZero.cint)
        else:
          tnLnBwdF64(xp, gp,
                     cast[ptr UncheckedArray[T]](
                       unsafeAddr grad[0]),
                     cast[ptr UncheckedArray[T]](addr mu[0]),
                     cast[ptr UncheckedArray[T]](addr rstd[0]),
                     gx, dg, db, rows.cint, cols.cint,
                     x.requiresGrad.cint, gamma.requiresGrad.cint,
                     beta.requiresGrad.cint, x.gradIsZero.cint))
  let mu = mean(x, dim = -1, keepdim = true)
  let centered = x - mu
  let variance = mean(centered * centered, dim = -1, keepdim = true)
  centered * pow(variance + ln.eps, -0.5) * ln.weight + ln.bias

proc parameters*[T](ln: LayerNorm[T]): seq[Tensor[T]] = @[ln.weight, ln.bias]

# ---------------------------------------------------------------- RMSNorm

type
  RMSNorm*[T: float32 | float64] = object
    weight*: Tensor[T]  ## gamma [normalizedShape]
    eps*: float64

proc initRMSNorm*[T: float32 | float64](normalizedShape: int,
                                        eps = 1e-6): RMSNorm[T] =
  RMSNorm[T](weight: ones[T](@[normalizedShape], true), eps: eps)

proc forward*[T](rn: RMSNorm[T], x: Tensor[T]): Tensor[T] =
  ## x / sqrt(mean(x^2) + eps) * gamma na última dim (bloco LLM,
  ## como F.rms_norm). CPU contíguo: kernel fundido; demais casos:
  ## composição de ops.
  if x.device == devCpu and x.isContiguous and x.ndim >= 1 and
     x.shape[^1] == rn.weight.shape[0]:
    let cols = x.shape[^1]
    let rows = x.numel div cols
    var data = newSeqUninit[T](x.numel)
    var rstd = newSeqUninit[T](rows)
    let xp = x.dataPtr
    let gp = rn.weight.dataPtr
    if rows > 0:
      when T is float32:
        tnRmsFwdF32(xp, gp,
                    cast[ptr UncheckedArray[T]](addr data[0]),
                    cast[ptr UncheckedArray[T]](addr rstd[0]),
                    rows.cint, cols.cint, rn.eps)
      else:
        tnRmsFwdF64(xp, gp,
                    cast[ptr UncheckedArray[T]](addr data[0]),
                    cast[ptr UncheckedArray[T]](addr rstd[0]),
                    rows.cint, cols.cint, rn.eps)
    let gamma = rn.weight
    return node(x.shape, data, [x, gamma],
      proc (grad: openArray[T]) =
        if rows == 0: return
        var dummy = newSeq[T](1)
        let dummyPtr = cast[ptr UncheckedArray[T]](addr dummy[0])
        let gx = if x.requiresGrad: x.gradPtr else: dummyPtr
        let dg = if gamma.requiresGrad: gamma.gradPtr
                 else: dummyPtr
        when T is float32:
          tnRmsBwdF32(xp, gp,
                      cast[ptr UncheckedArray[T]](
                        unsafeAddr grad[0]),
                      cast[ptr UncheckedArray[T]](addr rstd[0]),
                      gx, dg, rows.cint, cols.cint,
                      x.requiresGrad.cint,
                      gamma.requiresGrad.cint, x.gradIsZero.cint)
        else:
          tnRmsBwdF64(xp, gp,
                      cast[ptr UncheckedArray[T]](
                        unsafeAddr grad[0]),
                      cast[ptr UncheckedArray[T]](addr rstd[0]),
                      gx, dg, rows.cint, cols.cint,
                      x.requiresGrad.cint,
                      gamma.requiresGrad.cint, x.gradIsZero.cint))
  let ms = mean(x * x, dim = -1, keepdim = true)
  x * pow(ms + rn.eps, -0.5) * rn.weight

proc parameters*[T](rn: RMSNorm[T]): seq[Tensor[T]] = @[rn.weight]

# ----------------------------------------------------------------- Dropout

{.emit: """

/* Mascara de dropout em C emitido: o laco Nim com rng.rand por
   elemento custava ~128 cpu_ms num 4096x1024. xorshift64* por
   bloco fixo de 65536 (deterministico dado o seed, independente
   do numero de threads), threads por bloco. */
#include <stdlib.h>
#include <stdint.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
#define TN_DROPOUT(T, NAME) \
typedef struct { \
  T* mask; long n; double p; T scale; uint64_t seed; \
} NAME##_ctx; \
static void NAME##_chunk(T* mask, long begin, long end, \
                         double p, T scale, uint64_t seed, \
                         long chunk_idx) { \
  uint64_t s = seed + (uint64_t)chunk_idx * \
               0x9E3779B97F4A7C15ULL; \
  if (s == 0) s = 0x2545F4914F6CDD1DULL; \
  for (long i = begin; i < end; i++) { \
    s ^= s >> 12; \
    s ^= s << 25; \
    s ^= s >> 27; \
    uint64_t v = s * 0x2545F4914F6CDD1DULL; \
    double u = (double)(v >> 11) * (1.0 / 9007199254740992.0); \
    mask[i] = u >= p ? scale : (T)0; \
  } \
} \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  long begin = (long)task * 65536; \
  long end = begin + 65536 < c->n ? begin + 65536 : c->n; \
  if (begin < end) \
    NAME##_chunk(c->mask, begin, end, c->p, c->scale, c->seed, \
                 task); \
} \
static void NAME(T* mask, long n, double p, T scale, \
                 uint64_t seed) { \
  const char* e = getenv("TORCHNIM_EW_THREADS"); \
  if (n < 262144 || tn_gemm_threads() <= 1 || \
      (e && e[0] == '0')) { \
    long chunks = (n + 65535) / 65536; \
    for (long t = 0; t < chunks; t++) { \
      long begin = t * 65536; \
      long end = begin + 65536 < n ? begin + 65536 : n; \
      NAME##_chunk(mask, begin, end, p, scale, seed, t); \
    } \
    return; \
  } \
  NAME##_ctx c; \
  c.mask = mask; c.n = n; c.p = p; c.scale = scale; \
  c.seed = seed; \
  tn_parfor(NAME##_task, &c, (int)((n + 65535) / 65536), n); \
}
TN_DROPOUT(float, tn_dropout_mask_f32)
TN_DROPOUT(double, tn_dropout_mask_f64)
/* Dropout fundido CPU: gera mascara byte + y=x*mask*scale num
   passe (antes mascara float + mul binaria + backward binario:
   46,5 ms num 8M fwd+bwd Kaggle, ja ganhando do PyTorch 160).
   RNG xorshift64* por bloco, u em float (fluxo muda, declarado). */
#define TN_DROPOUT_FUSED(T, NAME) \
typedef struct { \
  const T* x; T* y; unsigned char* mask; const T* g; T* gx; \
  long n; double p; T scale; uint64_t seed; \
} NAME##_ctx; \
static void NAME##_fwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  long begin = (long)task * 65536; \
  long end = begin + 65536 < c->n ? begin + 65536 : c->n; \
  uint64_t s = c->seed + (uint64_t)task * 0x9E3779B97F4A7C15ULL; \
  if (s == 0) s = 0x2545F4914F6CDD1DULL; \
  float pf = (float)c->p; \
  for (long i = begin; i < end; i++) { \
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27; \
    uint64_t v = s * 0x2545F4914F6CDD1DULL; \
    float u = (float)(v >> 40) * (1.0f / 16777216.0f); \
    unsigned char keep = u >= pf ? 1 : 0; \
    c->mask[i] = keep; \
    c->y[i] = keep ? c->x[i] * c->scale : (T)0; \
  } \
} \
static void NAME##_fwd(const T* x, T* y, unsigned char* mask, \
                       long n, double p, T scale, uint64_t seed) { \
  NAME##_ctx c; \
  c.x = x; c.y = y; c.mask = mask; c.n = n; c.p = p; \
  c.scale = scale; c.seed = seed; \
  tn_parfor(NAME##_fwd_task, &c, (int)((n + 65535) / 65536), n); \
} \
static void NAME##_bwd_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  long begin = (long)task * 65536; \
  long end = begin + 65536 < c->n ? begin + 65536 : c->n; \
  for (long i = begin; i < end; i++) \
    if (c->mask[i]) c->gx[i] += c->g[i] * c->scale; \
} \
static void NAME##_bwd(const T* g, const unsigned char* mask, \
                       T* gx, long n, T scale) { \
  NAME##_ctx c; \
  c.g = g; c.mask = (unsigned char*)mask; c.gx = gx; c.n = n; \
  c.scale = scale; \
  tn_parfor(NAME##_bwd_task, &c, (int)((n + 65535) / 65536), n); \
}
TN_DROPOUT_FUSED(float, tn_dropout_f32)
TN_DROPOUT_FUSED(double, tn_dropout_f64)
""".}

proc tnDropoutFwdF32(x, y: ptr UncheckedArray[float32],
                     mask: ptr byte, n: clong, p: float64,
                     scale: float32, seed: uint64)
  {.importc: "tn_dropout_f32_fwd", nodecl.}
proc tnDropoutFwdF64(x, y: ptr UncheckedArray[float64],
                     mask: ptr byte, n: clong, p: float64,
                     scale: float64, seed: uint64)
  {.importc: "tn_dropout_f64_fwd", nodecl.}
proc tnDropoutBwdF32(g: ptr UncheckedArray[float32],
                     mask: ptr byte,
                     gx: ptr UncheckedArray[float32],
                     n: clong, scale: float32)
  {.importc: "tn_dropout_f32_bwd", nodecl.}
proc tnDropoutBwdF64(g: ptr UncheckedArray[float64],
                     mask: ptr byte,
                     gx: ptr UncheckedArray[float64],
                     n: clong, scale: float64)
  {.importc: "tn_dropout_f64_bwd", nodecl.}

proc tnDropoutMaskF32(mask: ptr UncheckedArray[float32], n: clong,
                      p: float64, scale: float32, seed: uint64)
  {.importc: "tn_dropout_mask_f32", nodecl.}
proc tnDropoutMaskF64(mask: ptr UncheckedArray[float64], n: clong,
                      p: float64, scale: float64, seed: uint64)
  {.importc: "tn_dropout_mask_f64", nodecl.}

proc dropout*[T](x: Tensor[T], p: float64, rng: var Rand,
                 training = true): Tensor[T] =
  ## Inverted dropout, como o PyTorch: escala por 1/(1-p) no treino,
  ## identidade na avaliação.
  if not training or p == 0.0:
    return x
  doAssert p > 0.0 and p < 1.0
  let scale = T(1.0 / (1.0 - p))
  # Seed sorteado do rng do chamador; a máscara em si é gerada
  # em kernel C (xorshift64* por bloco fixo, determinística
  # dado o seed). O fluxo de números muda contra o laço Nim
  # antigo — declarado; estatística é a mesma.
  let seed = uint64(rng.rand(high(int32))) or
             (uint64(rng.rand(high(int32))) shl 32)
  if x.device == devCpu and x.isContiguous:
    var data = newSeqUninit[T](x.numel)
    var mask = newSeq[byte](x.numel)
    if x.numel > 0:
      when T is float32:
        tnDropoutFwdF32(x.dataPtr,
          cast[ptr UncheckedArray[T]](addr data[0]),
          cast[ptr byte](addr mask[0]), x.numel.clong, p, scale,
          seed)
      else:
        tnDropoutFwdF64(x.dataPtr,
          cast[ptr UncheckedArray[T]](addr data[0]),
          cast[ptr byte](addr mask[0]), x.numel.clong, p, scale,
          seed)
    return node(x.shape, data, [x],
      proc (grad: openArray[T]) =
        if x.requiresGrad and grad.len > 0:
          let gp = cast[ptr UncheckedArray[T]](
            unsafeAddr grad[0])
          when T is float32:
            tnDropoutBwdF32(gp, cast[ptr byte](addr mask[0]),
                            x.gradPtr, grad.len.clong, scale)
          else:
            tnDropoutBwdF64(gp, cast[ptr byte](addr mask[0]),
                            x.gradPtr, grad.len.clong, scale))
  var maskT = empty[T](x.shape)
  when T is float32:
    tnDropoutMaskF32(maskT.dataPtr, x.numel.clong, p, scale, seed)
  else:
    tnDropoutMaskF64(maskT.dataPtr, x.numel.clong, p, scale, seed)
  if x.device == devCuda:
    maskT = maskT.cuda()
  x * maskT

# ------------------------------------------------------------------ losses

proc crossEntropyLoss*[T](logits: Tensor[T],
                          targets: openArray[int]): Tensor[T] =
  ## logits: [N, classes], targets: classe certa de cada linha.
  ## Equivale a log_softmax + NLL, numericamente estável.
  doAssert logits.ndim == 2 and targets.len == logits.shape[0]
  if logits.device == devCuda:
    return crossEntropyLossCuda(logits, targets)
  if logits.isContiguous:
    return crossEntropyLossCpu(logits, targets)
  let logProbs = logSoftmax(logits, dim = 1)
  var indices = newSeq[int](targets.len)
  for i, t in targets:
    doAssert t >= 0 and t < logits.shape[1]
    indices[i] = i * logits.shape[1] + t
  neg(mean(gatherFlat(logProbs, indices, @[targets.len])))

# Quantização ternária de treino em C emitido: escala por linha +
# quantiza num passe só, sem copiar o tensor (o caminho Nim copiava
# w.data inteiro e calculava escalar em float64: ~24 cpu_ms num
# 1024x1024, mais que o matmul do step). Threads por linha acima
# de 262k elementos. f32 quantiza vetorizado (escala difere
# ~1e-7 rel. do caminho float64 antigo; empate .5 arredonda
# half-even) — declarado, checksum do bench confere.
{.emit: """
#include <math.h>
#include <stdlib.h>
typedef void (*tn_task_fn)(void* ctx, int task);
void tn_parfor(tn_task_fn fn, void* ctx, int ntasks, long long work);
int tn_gemm_threads(void);
static int tn_quant_par_ok(long long elems) {
  const char* e = getenv("TORCHNIM_EW_THREADS");
  if (e && e[0] == '0') return 0;
  return elems >= 262144 && tn_gemm_threads() > 1;
}
#define TN_TERNARY(T, NAME, FABS) \
typedef struct { \
  const T* w; T* q; T* scales; unsigned char* packed; \
  int rows, cols, chunk, mode; \
} NAME##_ctx; \
static void NAME##_rows(const T* w, T* q, T* scales, \
                        unsigned char* packed, int r0, int r1, \
                        int cols, int mode) { \
  for (int r = r0; r < r1; r++) { \
    const T* wr = w + (long)r * cols; \
    double s = 0; \
    for (int c = 0; c < cols; c++) s += FABS((double)wr[c]); \
    double sc = s / cols; \
    if (scales) scales[r] = (T)sc; \
    if (mode == 0) continue; \
    if (mode == 1) { \
      T* qr = q + (long)r * cols; \
      for (int c = 0; c < cols; c++) { \
        double v = sc == 0 ? 0 \
          : round((double)wr[c] / sc); \
        if (v > 1) v = 1; else if (v < -1) v = -1; \
        qr[c] = (T)(v * sc); \
      } \
    } else { \
      for (int c = 0; c < cols; c++) { \
        long i = (long)r * cols + c; \
        double v = sc == 0 ? 0 \
          : round((double)wr[c] / sc); \
        if (v > 1) v = 1; else if (v < -1) v = -1; \
        int code = (int)v + 1; \
        packed[i / 4] |= (unsigned char)(code << (2 * (i % 4))); \
      } \
    } \
  } \
} \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin < end) \
    NAME##_rows(c->w, c->q, c->scales, c->packed, begin, end, \
                c->cols, c->mode); \
} \
/* mode: 0 so escalas, 1 quantiza p/ q, 2 empacota 2 bits/peso \
   (packed zerado pelo chamador; linhas multiplas de 4 colunas \
   nao dividem byte entre tarefas -- se cols % 4 != 0, serial). */ \
static void NAME(const T* w, T* q, T* scales, \
                 unsigned char* packed, int rows, int cols, \
                 int mode) { \
  if (!tn_quant_par_ok((long long)rows * cols) || \
      (mode == 2 && cols % 4 != 0)) { \
    NAME##_rows(w, q, scales, packed, 0, rows, cols, mode); \
    return; \
  } \
  int want = tn_gemm_threads() * 2; \
  int chunk = (rows + want - 1) / want; \
  if (chunk < 1) chunk = 1; \
  NAME##_ctx c; \
  c.w = w; c.q = q; c.scales = scales; c.packed = packed; \
  c.rows = rows; c.cols = cols; c.chunk = chunk; c.mode = mode; \
  tn_parfor(NAME##_task, &c, (rows + chunk - 1) / chunk, \
            (long long)rows * cols); \
}
TN_TERNARY(float, tn_ternary_f32_gen, fabs)
#if defined(__AVX2__) && !defined(_MSC_VER)
#include <immintrin.h>
/* Quantiza f32 vetorizado: escala por linha (soma |w| em __m256,
   ordem muda -> escala difere ~1e-7 relativo do caminho float64),
   q = clamp(round(w/escala),-1,1)*escala com round_ps (half-even;
   o round() escalar e half-away: difere so em empate exato .5). */
typedef struct {
  const float* w; float* q; float* scales;
  int rows, cols, chunk;
} tn_ternary_avx2_ctx;
static void tn_ternary_avx2_rows(const float* w, float* q,
                                 float* scales, int r0, int r1,
                                 int cols) {
  const __m256 absmask = _mm256_castsi256_ps(
    _mm256_set1_epi32(0x7fffffff));
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 mone = _mm256_set1_ps(-1.0f);
  for (int r = r0; r < r1; r++) {
    const float* wr = w + (long)r * cols;
    __m256 acc = _mm256_setzero_ps();
    int c = 0;
    for (; c + 8 <= cols; c += 8)
      acc = _mm256_add_ps(acc, _mm256_and_ps(
        _mm256_loadu_ps(wr + c), absmask));
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc),
                             _mm256_extractf128_ps(acc, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    float s = _mm_cvtss_f32(s128);
    for (; c < cols; c++) s += fabsf(wr[c]);
    float sc = s / (float)cols;
    if (scales) scales[r] = sc;
    float* qr = q + (long)r * cols;
    if (sc == 0) {
      for (c = 0; c < cols; c++) qr[c] = 0;
      continue;
    }
    __m256 vinv = _mm256_set1_ps(1.0f / sc);
    __m256 vsc = _mm256_set1_ps(sc);
    for (c = 0; c + 8 <= cols; c += 8) {
      __m256 v = _mm256_mul_ps(_mm256_loadu_ps(wr + c), vinv);
      v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT);
      v = _mm256_max_ps(mone, _mm256_min_ps(one, v));
      _mm256_storeu_ps(qr + c, _mm256_mul_ps(v, vsc));
    }
    for (; c < cols; c++) {
      float v = roundf(wr[c] / sc);
      if (v > 1) v = 1; else if (v < -1) v = -1;
      qr[c] = v * sc;
    }
  }
}
static void tn_ternary_avx2_task(void* vctx, int task) {
  tn_ternary_avx2_ctx* c = (tn_ternary_avx2_ctx*)vctx;
  int begin = task * c->chunk;
  int end = begin + c->chunk < c->rows ? begin + c->chunk
                                       : c->rows;
  if (begin < end)
    tn_ternary_avx2_rows(c->w, c->q, c->scales, begin, end,
                         c->cols);
}
static void tn_ternary_f32(const float* w, float* q, float* scales,
                           unsigned char* packed, int rows,
                           int cols, int mode) {
  if (mode != 1) {
    tn_ternary_f32_gen(w, q, scales, packed, rows, cols, mode);
    return;
  }
  if (!tn_quant_par_ok((long long)rows * cols)) {
    tn_ternary_avx2_rows(w, q, scales, 0, rows, cols);
    return;
  }
  int want = tn_gemm_threads() * 2;
  int chunk = (rows + want - 1) / want;
  if (chunk < 1) chunk = 1;
  tn_ternary_avx2_ctx c;
  c.w = w; c.q = q; c.scales = scales;
  c.rows = rows; c.cols = cols; c.chunk = chunk;
  tn_parfor(tn_ternary_avx2_task, &c, (rows + chunk - 1) / chunk,
            (long long)rows * cols);
}
#else
static void tn_ternary_f32(const float* w, float* q, float* scales,
                           unsigned char* packed, int rows,
                           int cols, int mode) {
  tn_ternary_f32_gen(w, q, scales, packed, rows, cols, mode);
}
#endif

TN_TERNARY(double, tn_ternary_f64, fabs)

/* Preparo ternario fundido: quantiza ja transposto no layout
   [in, out] que o matmul consome (qT[c*rows + r]), num buffer so.
   src_t=0: w e [out, in] (BitLinear), escala por linha;
   src_t=1: w e [in, out] (forwardBit), escala por coluna.
   Antes o forward pagava quantize + contiguous(wq.t) no
   BitLinear e detach + transpose + quantize + transpose no
   forwardBit: 2-4 buffers do tamanho do peso por chamada, e
   preparar custava mais que o matmul de lote pequeno. A
   aritmetica e identica a do tn_ternary (mesma ordem de soma da
   escala, mesmo round): qT e bit a bit o
   contiguous(ternaryQuantize(w).t) de antes.
   Escrita transposta ingenua (uma coluna por tarefa) perde para
   as copias: threads dividem as mesmas linhas de cache do qT
   (false sharing) e cada store cai numa linha diferente. Por
   isso src_t=0 quantiza em blocos de linhas com transposta
   8x8 em registrador e src_t=1 em blocos de colunas com as
   somas parciais por lane da escala: leitura e escrita
   sequenciais, bloco alinhado a linha de cache. */
#define TN_TERNARY_T(T, NAME, FABS) \
typedef struct { \
  const T* w; T* qT; T* scales; int rows, cols, chunk, src_t; \
} NAME##_ctx; \
static void NAME##_scales(const T* w, T* scales, int r0, int r1, \
                          int rows, int cols) { \
  for (int r = r0; r < r1; r++) { \
    double s = 0; \
    for (int c = 0; c < cols; c++) \
      s += FABS((double)w[(long)c * rows + r]); \
    scales[r] = (T)(s / cols); \
  } \
} \
static void NAME##_quant_rows(const T* w, T* qT, \
                              const T* scales, int c0, int c1, \
                              int rows, int cols) { \
  for (int c = c0; c < c1; c++) { \
    const T* wr = w + (long)c * rows; \
    T* qr = qT + (long)c * rows; \
    for (int r = 0; r < rows; r++) { \
      double sc = (double)scales[r]; \
      double v = sc == 0 ? 0 : round((double)wr[r] / sc); \
      if (v > 1) v = 1; else if (v < -1) v = -1; \
      qr[r] = (T)(v * sc); \
    } \
  } \
} \
static void NAME##_blocks(const T* w, T* qT, int r0, int r1, \
                          int rows, int cols) { \
  for (int rb = r0; rb < r1; rb += 16) { \
    int re = rb + 16 < r1 ? rb + 16 : r1; \
    double sc[16]; \
    for (int r = rb; r < re; r++) { \
      double s = 0; \
      for (int c = 0; c < cols; c++) \
        s += FABS((double)w[(long)r * cols + c]); \
      sc[r - rb] = s / cols; \
    } \
    for (int cb = 0; cb < cols; cb += 32) { \
      int ce = cb + 32 < cols ? cb + 32 : cols; \
      for (int r = rb; r < re; r++) { \
        for (int c = cb; c < ce; c++) { \
          double v = sc[r - rb] == 0 ? 0 \
            : round((double)w[(long)r * cols + c] / sc[r - rb]); \
          if (v > 1) v = 1; else if (v < -1) v = -1; \
          qT[(long)c * rows + r] = (T)(v * sc[r - rb]); \
        } \
      } \
    } \
  } \
} \
static void NAME##_task(void* vctx, int task) { \
  NAME##_ctx* c = (NAME##_ctx*)vctx; \
  int begin = task * c->chunk; \
  if (c->src_t == 2) { \
    int end = begin + c->chunk < c->cols ? begin + c->chunk \
                                         : c->cols; \
    if (begin < end) \
      NAME##_quant_rows(c->w, c->qT, c->scales, begin, end, \
                        c->rows, c->cols); \
    return; \
  } \
  int end = begin + c->chunk < c->rows ? begin + c->chunk \
                                       : c->rows; \
  if (begin >= end) return; \
  if (c->src_t == 1) \
    NAME##_scales(c->w, c->scales, begin, end, c->rows, c->cols); \
  else \
    NAME##_blocks(c->w, c->qT, begin, end, c->rows, c->cols); \
} \
static void NAME(const T* w, T* qT, int rows, int cols, \
                 int src_t) { \
  int par = tn_quant_par_ok((long long)rows * cols); \
  int want = tn_gemm_threads() * 2; \
  if (!src_t) { \
    if (!par) { NAME##_blocks(w, qT, 0, rows, rows, cols); return; } \
    int chunk = ((rows + want - 1) / want + 15) / 16 * 16; \
    NAME##_ctx c; \
    c.w = w; c.qT = qT; c.scales = 0; c.rows = rows; \
    c.cols = cols; c.chunk = chunk; c.src_t = 0; \
    tn_parfor(NAME##_task, &c, (rows + chunk - 1) / chunk, \
              (long long)rows * cols); \
    return; \
  } \
  T* scales = (T*)malloc(sizeof(T) * (rows > 0 ? rows : 1)); \
  if (!par) { \
    NAME##_scales(w, scales, 0, rows, rows, cols); \
    NAME##_quant_rows(w, qT, scales, 0, cols, rows, cols); \
    free(scales); \
    return; \
  } \
  NAME##_ctx c; \
  c.w = w; c.qT = qT; c.scales = scales; c.rows = rows; \
  c.cols = cols; c.src_t = 1; \
  c.chunk = (rows + want - 1) / want; \
  tn_parfor(NAME##_task, &c, (rows + c.chunk - 1) / c.chunk, \
            (long long)rows * cols); \
  c.src_t = 2; \
  c.chunk = (cols + want - 1) / want; \
  tn_parfor(NAME##_task, &c, (cols + c.chunk - 1) / c.chunk, \
            (long long)rows * cols); \
  free(scales); \
}
TN_TERNARY_T(double, tn_ternary_t_f64, fabs)
#if defined(__AVX2__) && !defined(_MSC_VER)
typedef struct {
  const float* w; float* qT;
  int rows, cols, chunk, src_t;
} tn_ternary_t_avx2_ctx;
/* src_t=1, bloco de colunas [o0, o1): escala por coluna com as
   mesmas somas parciais por lane do caminho antigo (partial[l]
   acumula |w[i][o]| com i%8==l, na ordem; a arvore do hsum e a
   mesma), lendo w sequencial; depois quantiza sequencial. Sem
   barreira nem buffer de escalas: o bloco inteiro e da tarefa. */
static void tn_ternary_t_colblock(const float* w, float* qT,
                                  int o0, int o1, int rows,
                                  int cols) {
  const __m256 absmask = _mm256_castsi256_ps(
    _mm256_set1_epi32(0x7fffffff));
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 mone = _mm256_set1_ps(-1.0f);
  int main_cols = cols & ~7;
  for (int ob = o0; ob < o1; ob += 8) {
    if (ob + 8 > rows) {
      /* cauda de colunas: escalar, mesma aritmetica */
      for (int o = ob; o < o1 && o < rows; o++) {
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8)
          acc = _mm256_add_ps(acc, _mm256_and_ps(_mm256_set_ps(
            w[(long)(c + 7) * rows + o],
            w[(long)(c + 6) * rows + o],
            w[(long)(c + 5) * rows + o],
            w[(long)(c + 4) * rows + o],
            w[(long)(c + 3) * rows + o],
            w[(long)(c + 2) * rows + o],
            w[(long)(c + 1) * rows + o],
            w[(long)c * rows + o]), absmask));
        __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc),
                                 _mm256_extractf128_ps(acc, 1));
        s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
        s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
        float s = _mm_cvtss_f32(s128);
        for (; c < cols; c++) s += fabsf(w[(long)c * rows + o]);
        float sc = s / (float)cols;
        for (c = 0; c < cols; c++) {
          float v;
          if (sc == 0) v = 0;
          else if (c >= main_cols) {
            v = roundf(w[(long)c * rows + o] / sc);
            if (v > 1) v = 1; else if (v < -1) v = -1;
            v *= sc;
          } else {
            __m256 vv = _mm256_mul_ps(
              _mm256_set1_ps(w[(long)c * rows + o]),
              _mm256_set1_ps(1.0f / sc));
            vv = _mm256_round_ps(vv, _MM_FROUND_TO_NEAREST_INT);
            vv = _mm256_max_ps(mone, _mm256_min_ps(one, vv));
            float tmp[8];
            _mm256_storeu_ps(tmp,
              _mm256_mul_ps(vv, _mm256_set1_ps(sc)));
            v = tmp[0];
          }
          qT[(long)c * rows + o] = v;
        }
      }
      continue;
    }
    __m256 partial[8];
    for (int l = 0; l < 8; l++) partial[l] = _mm256_setzero_ps();
    for (int c = 0; c < main_cols; c++)
      partial[c & 7] = _mm256_add_ps(partial[c & 7],
        _mm256_and_ps(_mm256_loadu_ps(w + (long)c * rows + ob),
                      absmask));
    __m256 s = _mm256_add_ps(
      _mm256_add_ps(_mm256_add_ps(partial[0], partial[4]),
                    _mm256_add_ps(partial[2], partial[6])),
      _mm256_add_ps(_mm256_add_ps(partial[1], partial[5]),
                    _mm256_add_ps(partial[3], partial[7])));
    for (int c = main_cols; c < cols; c++)
      s = _mm256_add_ps(s, _mm256_and_ps(
        _mm256_loadu_ps(w + (long)c * rows + ob), absmask));
    __m256 vsc = _mm256_div_ps(s, _mm256_set1_ps((float)cols));
    /* inv = 1/sc por elemento (divisao IEEE, igual ao escalar);
       sc==0 -> inv 0, q sai 0 como no caminho antigo */
    __m256 vinv = _mm256_div_ps(one, vsc);
    vinv = _mm256_andnot_ps(
      _mm256_cmp_ps(vsc, _mm256_setzero_ps(), _CMP_EQ_OQ), vinv);
    for (int c = 0; c < cols; c++) {
      float* qr = qT + (long)c * rows + ob;
      if (c >= main_cols) {
        float sc8[8];
        _mm256_storeu_ps(sc8, vsc);
        for (int lane = 0; lane < 8; lane++) {
          float sc = sc8[lane];
          float v = sc == 0 ? 0
            : roundf(w[(long)c * rows + ob + lane] / sc);
          if (v > 1) v = 1; else if (v < -1) v = -1;
          qr[lane] = v * sc;
        }
        continue;
      }
      __m256 v = _mm256_mul_ps(
        _mm256_loadu_ps(w + (long)c * rows + ob), vinv);
      v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT);
      v = _mm256_max_ps(mone, _mm256_min_ps(one, v));
      _mm256_storeu_ps(qr, _mm256_mul_ps(v, vsc));
    }
  }
}
/* src_t=0: blocos de 32 linhas; escala exata por linha e
   quantizacao com transposta 8x8 em registrador (leitura e
   escrita sequenciais) */
static void tn_ternary_t_blocks(const float* w, float* qT,
                                int r0, int r1, int rows,
                                int cols) {
  const __m256 absmask = _mm256_castsi256_ps(
    _mm256_set1_epi32(0x7fffffff));
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 mone = _mm256_set1_ps(-1.0f);
  int main_cols = cols & ~7;
  for (int rb = r0; rb < r1; rb += 32) {
    int re = rb + 32 < r1 ? rb + 32 : r1;
    float sc[32];
    for (int r = rb; r < re; r++) {
      const float* wr = w + (long)r * cols;
      __m256 acc = _mm256_setzero_ps();
      int c = 0;
      for (; c + 8 <= cols; c += 8)
        acc = _mm256_add_ps(acc, _mm256_and_ps(
          _mm256_loadu_ps(wr + c), absmask));
      __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc),
                               _mm256_extractf128_ps(acc, 1));
      s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
      s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
      float s = _mm_cvtss_f32(s128);
      for (; c < cols; c++) s += fabsf(wr[c]);
      sc[r - rb] = s / (float)cols;
    }
    for (int r = rb; r + 8 <= re; r += 8) {
      __m256 vinv[8], vsc[8];
      for (int i = 0; i < 8; i++) {
        float s = sc[r - rb + i];
        vsc[i] = _mm256_set1_ps(s);
        vinv[i] = _mm256_set1_ps(s == 0 ? 0.0f : 1.0f / s);
      }
      for (int cb = 0; cb < main_cols; cb += 8) {
        __m256 a[8];
        for (int i = 0; i < 8; i++) {
          __m256 v = _mm256_mul_ps(
            _mm256_loadu_ps(w + (long)(r + i) * cols + cb),
            vinv[i]);
          v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT);
          v = _mm256_max_ps(mone, _mm256_min_ps(one, v));
          a[i] = _mm256_mul_ps(v, vsc[i]);
        }
        __m256 t0 = _mm256_unpacklo_ps(a[0], a[1]);
        __m256 t1 = _mm256_unpackhi_ps(a[0], a[1]);
        __m256 t2 = _mm256_unpacklo_ps(a[2], a[3]);
        __m256 t3 = _mm256_unpackhi_ps(a[2], a[3]);
        __m256 t4 = _mm256_unpacklo_ps(a[4], a[5]);
        __m256 t5 = _mm256_unpackhi_ps(a[4], a[5]);
        __m256 t6 = _mm256_unpacklo_ps(a[6], a[7]);
        __m256 t7 = _mm256_unpackhi_ps(a[6], a[7]);
        __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44);
        __m256 u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44);
        __m256 u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44);
        __m256 u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44);
        __m256 u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        _mm256_storeu_ps(qT + (long)cb * rows + r,
          _mm256_permute2f128_ps(u0, u4, 0x20));
        _mm256_storeu_ps(qT + (long)(cb + 1) * rows + r,
          _mm256_permute2f128_ps(u1, u5, 0x20));
        _mm256_storeu_ps(qT + (long)(cb + 2) * rows + r,
          _mm256_permute2f128_ps(u2, u6, 0x20));
        _mm256_storeu_ps(qT + (long)(cb + 3) * rows + r,
          _mm256_permute2f128_ps(u3, u7, 0x20));
        _mm256_storeu_ps(qT + (long)(cb + 4) * rows + r,
          _mm256_permute2f128_ps(u0, u4, 0x31));
        _mm256_storeu_ps(qT + (long)(cb + 5) * rows + r,
          _mm256_permute2f128_ps(u1, u5, 0x31));
        _mm256_storeu_ps(qT + (long)(cb + 6) * rows + r,
          _mm256_permute2f128_ps(u2, u6, 0x31));
        _mm256_storeu_ps(qT + (long)(cb + 7) * rows + r,
          _mm256_permute2f128_ps(u3, u7, 0x31));
      }
      for (int i = 0; i < 8; i++) {
        float s = sc[r - rb + i];
        for (int c = main_cols; c < cols; c++) {
          float v = s == 0 ? 0
            : roundf(w[(long)(r + i) * cols + c] / s);
          if (v > 1) v = 1; else if (v < -1) v = -1;
          qT[(long)c * rows + r + i] = v * s;
        }
      }
    }
    /* cauda de linhas do bloco (< 8): mesma aritmetica */
    for (int r = rb + ((re - rb) & ~7); r < re; r++) {
      float s = sc[r - rb];
      const float* wr = w + (long)r * cols;
      if (s == 0) {
        for (int c = 0; c < cols; c++)
          qT[(long)c * rows + r] = 0;
        continue;
      }
      __m256 vinv = _mm256_set1_ps(1.0f / s);
      __m256 vsc = _mm256_set1_ps(s);
      int c = 0;
      for (; c < main_cols; c += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(wr + c), vinv);
        v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT);
        v = _mm256_max_ps(mone, _mm256_min_ps(one, v));
        float tmp[8];
        _mm256_storeu_ps(tmp, _mm256_mul_ps(v, vsc));
        for (int lane = 0; lane < 8; lane++)
          qT[(long)(c + lane) * rows + r] = tmp[lane];
      }
      for (; c < cols; c++) {
        float v = roundf(wr[c] / s);
        if (v > 1) v = 1; else if (v < -1) v = -1;
        qT[(long)c * rows + r] = v * s;
      }
    }
  }
}
static void tn_ternary_t_avx2_task(void* vctx, int task) {
  tn_ternary_t_avx2_ctx* c = (tn_ternary_t_avx2_ctx*)vctx;
  int begin = task * c->chunk;
  int end = begin + c->chunk < c->rows ? begin + c->chunk
                                       : c->rows;
  if (begin >= end) return;
  if (c->src_t)
    tn_ternary_t_colblock(c->w, c->qT, begin, end, c->rows,
                          c->cols);
  else
    tn_ternary_t_blocks(c->w, c->qT, begin, end, c->rows,
                        c->cols);
}
static void tn_ternary_t_f32(const float* w, float* qT, int rows,
                             int cols, int src_t) {
  if (!tn_quant_par_ok((long long)rows * cols)) {
    if (src_t)
      tn_ternary_t_colblock(w, qT, 0, rows, rows, cols);
    else
      tn_ternary_t_blocks(w, qT, 0, rows, rows, cols);
    return;
  }
  int want = tn_gemm_threads() * 2;
  int chunk = ((rows + want - 1) / want + 31) / 32 * 32;
  tn_ternary_t_avx2_ctx c;
  c.w = w; c.qT = qT; c.rows = rows; c.cols = cols;
  c.chunk = chunk; c.src_t = src_t;
  tn_parfor(tn_ternary_t_avx2_task, &c,
            (rows + chunk - 1) / chunk,
            (long long)rows * cols);
}
#else
TN_TERNARY_T(float, tn_ternary_t_f32, fabs)
#endif
""".}

proc tnTernaryF32(w, q, scales: ptr UncheckedArray[float32],
                  packed: ptr byte, rows, cols, mode: cint)
  {.importc: "tn_ternary_f32", nodecl.}
proc tnTernaryF64(w, q, scales: ptr UncheckedArray[float64],
                  packed: ptr byte, rows, cols, mode: cint)
  {.importc: "tn_ternary_f64", nodecl.}
proc tnTernaryTF32(w, qT: ptr UncheckedArray[float32],
                   rows, cols, srcT: cint)
  {.importc: "tn_ternary_t_f32", nodecl.}
proc tnTernaryTF64(w, qT: ptr UncheckedArray[float64],
                   rows, cols, srcT: cint)
  {.importc: "tn_ternary_t_f64", nodecl.}

# ---------------------------------------------------------------- BitLinear
# Pesos ternários {-1, 0, +1} (1,58-bit, estilo BitNet b1.58):
# escala por linha (neurônio de saída) = média dos |w| da linha;
# q = clamp(round(w / escala), -1, 1); peso efetivo = q * escala.
# Treino com STE (straight-through estimator): forward usa o peso
# ternário, backward passa o gradiente direto pro peso mestre float
# via truque Wq + (W - detach(W)). Inferência empacota 2 bits/peso.

type
  BitLinear*[T: float32 | float64] = object
    weight*: Tensor[T]  ## mestre float [outFeatures, inFeatures]
    bias*: Tensor[T]    ## [outFeatures]

  PackedBitLinear*[T: float32 | float64] = object
    packed*: seq[byte]  ## 2 bits por peso (código q+1 em 0..2)
    scales*: seq[T]     ## uma escala por linha de saída
    bias*: seq[T]
    inFeatures*: int
    outFeatures*: int

proc initBitLinear*[T: float32 | float64](inFeatures, outFeatures: int,
                                          rng: var Rand): BitLinear[T] =
  let scale = sqrt(2.0 / (inFeatures + outFeatures).float64)
  BitLinear[T](weight: randn[T](@[outFeatures, inFeatures], rng, scale, true),
               bias: zeros[T](@[outFeatures], true))

proc ternaryScales*[T](w: Tensor[T]): seq[T] =
  ## Escala por linha: média dos |w| (como no BitNet).
  doAssert w.ndim == 2
  let (rows, cols) = (w.shape[0], w.shape[1])
  result = newSeqUninit[T](rows)
  if w.device == devCpu and w.isContiguous and rows > 0:
    when T is float32:
      tnTernaryF32(w.dataPtr, nil,
                   cast[ptr UncheckedArray[T]](addr result[0]),
                   nil, rows.cint, cols.cint, 0)
    else:
      tnTernaryF64(w.dataPtr, nil,
                   cast[ptr UncheckedArray[T]](addr result[0]),
                   nil, rows.cint, cols.cint, 0)
    return result
  let data = w.data
  for r in 0 ..< rows:
    var s = 0.0
    for c in 0 ..< cols:
      s += abs(float64(data[r * cols + c]))
    result[r] = T(s / cols.float64)

proc ternaryQuantize*[T](w: Tensor[T]): Tensor[T] =
  ## Peso efetivo ternário (sem grafo), no mesmo device de `w`.
  let (rows, cols) = (w.shape[0], w.shape[1])
  if w.device == devCpu and w.isContiguous and rows > 0:
    result = empty[T](@[rows, cols])
    var scales = newSeqUninit[T](rows)
    when T is float32:
      tnTernaryF32(w.dataPtr, result.dataPtr,
                   cast[ptr UncheckedArray[T]](addr scales[0]),
                   nil, rows.cint, cols.cint, 1)
    else:
      tnTernaryF64(w.dataPtr, result.dataPtr,
                   cast[ptr UncheckedArray[T]](addr scales[0]),
                   nil, rows.cint, cols.cint, 1)
    return result
  let scales = ternaryScales(w)
  let data = w.data
  var q = newSeq[T](data.len)
  for r in 0 ..< rows:
    let sc = float64(scales[r])
    for c in 0 ..< cols:
      let v = if sc == 0: 0.0
              else: clamp(round(float64(data[r * cols + c]) / sc),
                          -1.0, 1.0)
      q[r * cols + c] = T(v * sc)
  let qt = tensor(q, @[rows, cols])
  if w.device == devCuda: qt.cuda() else: qt

proc ternaryQuantizeT*[T](w: Tensor[T],
                          srcTransposed: bool): Tensor[T] =
  ## Preparo ternário fundido (CPU): quantiza já transposto no
  ## layout [in, out] que o matmul consome, num buffer só — sem
  ## detach, sem transposta materializada. `srcTransposed=false`:
  ## `w` é [out, in] (BitLinear), escala por linha; `true`: `w` é
  ## [in, out] (forwardBit), escala por coluna de saída. O valor
  ## é bit a bit o `contiguous(ternaryQuantize(w).t)` de antes
  ## (no forwardBit, o de `ternaryQuantize(contiguous(w.t)).t`).
  doAssert w.ndim == 2 and w.device == devCpu and w.isContiguous
  let outF = if srcTransposed: w.shape[1] else: w.shape[0]
  let inF = if srcTransposed: w.shape[0] else: w.shape[1]
  result = empty[T](@[inF, outF])
  if outF == 0 or inF == 0: return result
  when T is float32:
    tnTernaryTF32(w.dataPtr, result.dataPtr, outF.cint, inF.cint,
                  srcTransposed.cint)
  else:
    tnTernaryTF64(w.dataPtr, result.dataPtr, outF.cint, inF.cint,
                  srcTransposed.cint)

proc bitLinearNode[T](wMaster, bias, x: Tensor[T],
                      transposeGrad: bool): Tensor[T] =
  ## Forward ternário + STE como nó único (CPU): quantiza, matmul,
  ## e o backward escreve dx/dW/dbias direto. A composição antiga
  ## (wq + (w - detach w) + transposta contígua + grafo) custava
  ## ~95 cpu_ms num step 64x1024x1024 contra ~10 do Linear float:
  ## era grafo/cópia/backward strided, não o matmul. dW do STE é o
  ## gradiente em relação ao peso ternário, direto pro mestre.
  ## `transposeGrad=false`: mestre [out, in] (BitLinear); `true`:
  ## mestre [in, out] (forwardBit) e o dW volta transposto. O
  ## preparo é fundido: um buffer só, já no layout do matmul.
  let outF = if transposeGrad: wMaster.shape[1]
             else: wMaster.shape[0]
  let inF = if transposeGrad: wMaster.shape[0]
            else: wMaster.shape[1]
  let rows = x.numel div inF
  let wqT = ternaryQuantizeT(wMaster, transposeGrad)  # [in, out]
  let x2 = reshape(x, @[rows, inF])
  let y2 = matmul(x2, wqT) + bias
  var outShape = x.shape
  outShape[^1] = outF
  let weight = wMaster
  node(outShape, takeData(y2), [x, weight, bias],
    proc (grad: openArray[T]) =
      # direto no ponteiro do grad: `tensor(grad, shape)` copiava
      # o grad inteiro e `contiguous(g.t)` copiava de novo
      if grad.len == 0: return
      let gp0 = cast[ptr UncheckedArray[T]](unsafeAddr grad[0])
      if x.requiresGrad:
        # dx = g @ wq direto do layout [in, out], sem
        # materializar a transposta do peso
        mmTbKernel(gp0, wqT.dataPtr, x.gradPtr, rows, inF, outF)
      if weight.requiresGrad:
        let gp = weight.gradPtr
        if transposeGrad:
          var dw = newSeq[T](outF * inF)  # [out, in], kernel acumula
          mmTaKernel(gp0, x2.dataPtr,
                     cast[ptr UncheckedArray[T]](addr dw[0]),
                     rows, outF, inF)
          for o in 0 ..< outF:
            for i in 0 ..< inF:
              gp[i * outF + o] += dw[o * inF + i]
        else:
          mmTaKernel(gp0, x2.dataPtr, gp, rows, outF, inF)
      if bias.requiresGrad:
        let gp = bias.gradPtr
        for r in 0 ..< rows:
          let base = r * outF
          for i in 0 ..< outF: gp[i] += grad[base + i])

proc forward*[T](l: BitLinear[T], x: Tensor[T]): Tensor[T] =
  ## x: [..., inFeatures] -> [..., outFeatures], STE no peso.
  if x.device == devCpu and x.isContiguous and
     l.weight.device == devCpu and l.weight.isContiguous:
    return bitLinearNode(l.weight, l.bias, x, false)
  let wq = ternaryQuantize(l.weight)
  let wSte = wq + (l.weight - detach(l.weight))
  let lin = Linear[T](weight: contiguous(wSte.t), bias: l.bias)
  lin.forward(x)

proc forwardBit*[T](l: Linear[T], x: Tensor[T]): Tensor[T] =
  ## Linear comum rodando como BitLinear 1,58-bit: peso [in, out]
  ## ternarizado por coluna de saída (escala = média |w| da coluna),
  ## STE no backward. É o caminho do transformer BitNet: mesmos
  ## parâmetros, forward com peso ternário.
  if x.device == devCpu and x.isContiguous and
     l.weight.device == devCpu and l.weight.isContiguous:
    # mesmo nó fundido do BitLinear, com o mestre [in, out]:
    # preparo num buffer só, dW volta transposto pro peso original
    return bitLinearNode(l.weight, l.bias, x, true)
  let wT = contiguous(l.weight.t)          # [out, in]
  let wq = ternaryQuantize(wT)
  let wSte = contiguous((wq + (wT - detach(wT))).t)
  Linear[T](weight: wSte, bias: l.bias).forward(x)

proc parameters*[T](l: BitLinear[T]): seq[Tensor[T]] =
  @[l.weight, l.bias]

proc packWeights*[T](l: BitLinear[T]): PackedBitLinear[T] =
  ## Empacota os pesos ternários em 2 bits/peso + escalas + bias.
  let (rows, cols) = (l.weight.shape[0], l.weight.shape[1])
  var scales = newSeqUninit[T](rows)
  var packed = newSeq[byte]((rows * cols + 3) div 4)
  if l.weight.device == devCpu and l.weight.isContiguous and
     rows > 0:
    when T is float32:
      tnTernaryF32(l.weight.dataPtr, nil,
                   cast[ptr UncheckedArray[T]](addr scales[0]),
                   cast[ptr byte](addr packed[0]),
                   rows.cint, cols.cint, 2)
    else:
      tnTernaryF64(l.weight.dataPtr, nil,
                   cast[ptr UncheckedArray[T]](addr scales[0]),
                   cast[ptr byte](addr packed[0]),
                   rows.cint, cols.cint, 2)
    return PackedBitLinear[T](packed: packed, scales: scales,
                              bias: l.bias.data,
                              inFeatures: cols, outFeatures: rows)
  scales = ternaryScales(l.weight)
  let data = l.weight.data
  for r in 0 ..< rows:
    let sc = float64(scales[r])
    for c in 0 ..< cols:
      let i = r * cols + c
      let q = if sc == 0: 0
              else: int(clamp(round(float64(data[i]) / sc), -1.0, 1.0))
      packed[i div 4] = packed[i div 4] or
        byte((q + 1) shl (2 * (i mod 4)))
  PackedBitLinear[T](packed: packed, scales: scales, bias: l.bias.data,
                     inFeatures: cols, outFeatures: rows)

proc packedBytes*[T](p: PackedBitLinear[T]): int =
  p.packed.len + (p.scales.len + p.bias.len) * sizeof(T)

proc floatBytes*[T](p: PackedBitLinear[T]): int =
  (p.inFeatures * p.outFeatures + p.outFeatures) * sizeof(T)

proc unpackWeights*[T](p: PackedBitLinear[T]): Tensor[T] =
  ## Reconstrói o peso efetivo ternário [out, in] a partir do pacote.
  var q = newSeq[T](p.inFeatures * p.outFeatures)
  for r in 0 ..< p.outFeatures:
    for c in 0 ..< p.inFeatures:
      let i = r * p.inFeatures + c
      let code = int((p.packed[i div 4] shr (2 * (i mod 4))) and 3'u8)
      q[i] = T(float64(code - 1) * float64(p.scales[r]))
  tensor(q, @[p.outFeatures, p.inFeatures])

proc forwardPacked*[T](p: PackedBitLinear[T], x: Tensor[T]): Tensor[T] =
  ## Inferência a partir do pacote de 2 bits/peso. CPU float32 sem
  ## gradiente e x 2D contíguo: kernel direto do pacote (m <= 4) ou
  ## decode vetorizado + GEMM (m maior), sem materializar peso via
  ## laço escalar. Demais casos: dequant + matmul como antes.
  when T is float32:
    if x.device == devCpu and not x.requiresGrad and x.ndim == 2 and
       x.isContiguous and x.shape[1] == p.inFeatures and
       p.inFeatures mod 4 == 0 and p.packed.len > 0:
      let m = x.shape[0]
      let pk = cast[ptr byte](addr p.packed[0])
      let scales = cast[ptr UncheckedArray[float32]](
        addr p.scales[0])
      if m <= 4:
        result = zeros[float32](@[m, p.outFeatures])
        let bias = cast[ptr UncheckedArray[float32]](
          addr p.bias[0])
        tnPackedTernaryF32(pk, x.dataPtr, scales, bias,
                           result.dataPtr, m.cint,
                           p.outFeatures.cint, p.inFeatures.cint)
        return result
      if p.outFeatures * p.inFeatures <= 4_194_304:
        # Peso ate 4M: decode inteiro paralelo + GEMM com B
        # transposto (mmTb), sem transposta materializada nem
        # GEMMs pequenos por bloco (packed m=256 1024x1024
        # Kaggle: 9,2-11,1 ms contra 4,1-4,7 do Linear float).
        var w = empty[float32](@[p.outFeatures, p.inFeatures])
        tnUnpackTernaryF32(pk, scales, w.dataPtr,
                           p.outFeatures.cint, p.inFeatures.cint)
        result = zeros[float32](@[m, p.outFeatures])
        mmTbKernel(x.dataPtr, w.dataPtr, result.dataPtr,
                   m, p.outFeatures, p.inFeatures)
        return result + tensor(p.bias)
      # Decode em blocos de linhas + GEMM por bloco: nao
      # materializa o peso inteiro nem a transposta inteira
      # (m=32 4096x4096: 85 -> ~68 cpu_ms, host disputado).
      result = empty[float32](@[m, p.outFeatures])
      let rowBytes = p.inFeatures div 4
      let biasT = tensor(p.bias)
      var r0 = 0
      while r0 < p.outFeatures:
        let rows = min(128, p.outFeatures - r0)
        var w = empty[float32](@[rows, p.inFeatures])
        tnUnpackTernaryF32(
          cast[ptr byte](cast[uint](pk) + uint(r0 * rowBytes)),
          cast[ptr UncheckedArray[float32]](
            addr p.scales[r0]),
          w.dataPtr, rows.cint, p.inFeatures.cint)
        let yt = matmul(x, contiguous(w.t))
        let yp = result.dataPtr
        let tp = yt.dataPtr
        for i in 0 ..< m:
          copyMem(addr yp[i * p.outFeatures + r0],
                  addr tp[i * rows], rows * 4)
        r0 += rows
      return result + biasT
  var w = unpackWeights(p)
  var b = tensor(p.bias)
  if x.device == devCuda:
    w = w.cuda()
    b = b.cuda()
  matmul(x, contiguous(w.t)) + b

