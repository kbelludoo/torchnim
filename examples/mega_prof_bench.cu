// Bench/perfil do megakernel: config v1 (B32 T128 C128 L4 H4,
// BT=4096) ou maior (--config big: B32 T256 C256 L6 H8), vocab 95,
// corpus/pesos sintéticos determinísticos (mesma init p/ qualquer
// variante: loss comparável). Variante via env TN_MEGA_OPT
// (bitmask, ver kernels.cu; 0 = original) e TN_MEGA_PROF=1 p/
// imprimir ms/step por fase (ciclos clock64 escalados pelo parede).
//
// Build (T4): nvcc -O3 -arch=sm_75 examples/mega_prof_bench.cu \
//   src/torchnim/kernels.cu -o mega_prof_bench
// Uso: TN_MEGA_OPT=15 ./mega_prof_bench [--steps 150] [--warmup 10]
//      TN_MEGA_OPT=0 TN_MEGA_PROF=1 ./mega_prof_bench --steps 100
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int tnCudaMegaTrain(const int* corpus, int corpusLen, int vocab,
                    int batch, int ctx, int embd, int layers,
                    int heads, int steps, unsigned seed, float lr,
                    float weightDecay, float* W, float* G, float* M,
                    float* V, float* acts, float* scratch,
                    float* losses, int* idx, int* targets,
                    int* starts, int* outBlocks);
int tnCudaMegaActFloats(int batch, int ctx, int embd, int layers,
                        int heads, int vocab);
int tnCudaMegaScratchFloats(int batch, int ctx, int embd, int layers,
                            int heads, int vocab);
int tnCudaMegaParamFloats(int vocab, int ctx, int embd, int layers);
// weak: o bench também linka contra o kernels.cu original
// (sem perfil) p/ medir o baseline intocado.
__attribute__((weak)) int tnCudaMegaProfCount();
__attribute__((weak)) int tnCudaMegaProfReset();
__attribute__((weak)) int tnCudaMegaProfRead(unsigned long long* out,
                                              int n);
}

#define CK(x)                                                        \
  do {                                                               \
    cudaError_t e_ = (x);                                            \
    if (e_ != cudaSuccess) {                                         \
      printf("CUDA ERRO %s:%d %s\n", __FILE__, __LINE__,             \
             cudaGetErrorString(e_));                                \
      exit(1);                                                       \
    }                                                                \
  } while (0)

static uint32_t lcgState = 123456789u;
static float frand() {  // uniforme [-1,1)
  lcgState = lcgState * 1664525u + 1013904223u;
  return (float)((lcgState >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

static const char* kPhaseNames[] = {
    "zero_grad",   "sample",      "embed",       "ln_fwd",
    "matmul_fwd",  "split_qkv",   "attn_fwd",    "merge_heads",
    "residual",    "gelu_fwd",    "ce",          "matmul_bwd",
    "ln_bwd",      "bias_grad",   "gelu_bwd",    "scatter_dy",
    "zero_dkdv",   "attn_bwd",    "pack_dqkv",   "dx_add",
    "embed_bwd",   "adam",        "attn_dot"};

int main(int argc, char** argv) {
  int steps = 150, warmup = 10;
  int B = 32, T = 128, C = 128, L = 4, H = 4;
  const int V = 95;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--steps") && i + 1 < argc)
      steps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--warmup") && i + 1 < argc)
      warmup = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--config") && i + 1 < argc) {
      if (!strcmp(argv[++i], "big")) {
        T = 256; C = 256; L = 6; H = 8;
      }
    }
  }
  const char* optEnv = getenv("TN_MEGA_OPT");
  const char* profEnv = getenv("TN_MEGA_PROF");
  printf("config B%d T%d C%d L%d H%d V%d steps=%d warmup=%d "
         "TN_MEGA_OPT=%s TN_MEGA_PROF=%s\n",
         B, T, C, L, H, V, steps, warmup, optEnv ? optEnv : "(default)",
         profEnv ? profEnv : "0");
  fflush(stdout);

  const int nParams = tnCudaMegaParamFloats(V, T, C, L);
  const int actFloats = tnCudaMegaActFloats(B, T, C, L, H, V);
  const int scratchFloats = tnCudaMegaScratchFloats(B, T, C, L, H, V);
  printf("nParams=%d acts=%.1fMiB scratch=%.1fMiB\n", nParams,
         actFloats * 4.0 / 1048576.0, scratchFloats * 4.0 / 1048576.0);

  // pesos: uniforme +-0.02, gammas de LN = 1, betas = 0
  std::vector<float> w0(nParams);
  for (int i = 0; i < nParams; i++) w0[i] = 0.02f * frand();
  const int blockParams = 12 * C * C + 13 * C;
  const int layerBase = V * C + T * C;
  const int lnFBase = layerBase + L * blockParams;
  auto setLN = [&](int base) {
    for (int j = 0; j < C; j++) {
      w0[base + j] = 1.0f;
      w0[base + C + j] = 0.0f;
    }
  };
  for (int l = 0; l < L; l++) {
    int p = layerBase + l * blockParams;
    setLN(p);                                   // ln1
    setLN(p + 2 * C + 3 * C * C + 3 * C + C * C + C);  // ln2
  }
  setLN(lnFBase);

  const int corpusLen = 262144;
  std::vector<int> corpus(corpusLen);
  for (int i = 0; i < corpusLen; i++)
    corpus[i] = (i * 7 + i / 13 + (int)(frand() * 2.0f + 2.0f)) % V;

  int *dCorpus, *dIdx, *dTargets, *dStarts;
  float *dW, *dG, *dM, *dV, *dActs, *dScratch, *dLosses;
  CK(cudaMalloc(&dCorpus, corpusLen * sizeof(int)));
  CK(cudaMalloc(&dW, nParams * sizeof(float)));
  CK(cudaMalloc(&dG, nParams * sizeof(float)));
  CK(cudaMalloc(&dM, nParams * sizeof(float)));
  CK(cudaMalloc(&dV, nParams * sizeof(float)));
  CK(cudaMalloc(&dActs, (size_t)actFloats * sizeof(float)));
  CK(cudaMalloc(&dScratch, (size_t)scratchFloats * sizeof(float)));
  CK(cudaMalloc(&dLosses, steps * sizeof(float)));
  CK(cudaMalloc(&dIdx, B * T * sizeof(int)));
  CK(cudaMalloc(&dTargets, B * T * sizeof(int)));
  CK(cudaMalloc(&dStarts, B * sizeof(int)));
  CK(cudaMemcpy(dCorpus, corpus.data(), corpusLen * sizeof(int),
                cudaMemcpyHostToDevice));

  auto resetState = [&]() {
    CK(cudaMemcpy(dW, w0.data(), nParams * sizeof(float),
                  cudaMemcpyHostToDevice));
    CK(cudaMemset(dM, 0, nParams * sizeof(float)));
    CK(cudaMemset(dV, 0, nParams * sizeof(float)));
    CK(cudaMemset(dG, 0, nParams * sizeof(float)));
  };
  auto run = [&](int nSteps, int* blocks) {
    int err = tnCudaMegaTrain(dCorpus, corpusLen, V, B, T, C, L, H,
                              nSteps, 42u, 3e-3f, 0.01f, dW, dG, dM,
                              dV, dActs, dScratch, dLosses, dIdx,
                              dTargets, dStarts, blocks);
    if (err != 0) {
      printf("tnCudaMegaTrain erro %d (%s)\n", err,
             cudaGetErrorString((cudaError_t)err));
      exit(1);
    }
    CK(cudaDeviceSynchronize());
  };

  int blocks = 0;
  resetState();
  if (warmup > 0) run(warmup, &blocks);
  resetState();
  const int profOn = profEnv && atoi(profEnv) != 0 &&
                     tnCudaMegaProfReset != nullptr;
  if (profOn) CK((cudaError_t)tnCudaMegaProfReset());
  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  CK(cudaEventRecord(t0));
  run(steps, &blocks);
  CK(cudaEventRecord(t1));
  CK(cudaEventSynchronize(t1));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, t0, t1));

  std::vector<float> losses(steps), wEnd(nParams);
  CK(cudaMemcpy(losses.data(), dLosses, steps * sizeof(float),
                cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(wEnd.data(), dW, nParams * sizeof(float),
                cudaMemcpyDeviceToHost));
  double tail = 0;
  int tailN = steps < 10 ? steps : 10;
  for (int i = 0; i < tailN; i++) tail += losses[steps - 1 - i];
  tail /= tailN;
  double wSum = 0, wSq = 0;
  for (float x : wEnd) {
    wSum += x;
    wSq += (double)x * x;
  }
  printf("RESULT blocks=%d ms/step=%.3f loss0=%.4f loss_tail10=%.4f "
         "w_sum=%.4f w_sumsq=%.4f\n",
         blocks, ms / steps, losses[0], tail, wSum, wSq);
  fflush(stdout);

  if (profOn) {
    int n = tnCudaMegaProfCount();
    std::vector<unsigned long long> acc(n, 0);
    CK((cudaError_t)tnCudaMegaProfRead(acc.data(), n));
    unsigned long long total = 0;
    for (auto v : acc) total += v;
    printf("PROF total_ciclos/step=%llu parede_ms/step=%.3f\n",
           total / (unsigned long long)steps, ms / steps);
    for (int i = 0; i < n; i++) {
      double frac = total ? (double)acc[i] / (double)total : 0;
      printf("PROF %-12s %6.2f%%  %7.3f ms/step\n",
             i < (int)(sizeof(kPhaseNames) / sizeof(char*))
                 ? kPhaseNames[i]
                 : "?",
             frac * 100.0, frac * ms / steps);
    }
    fflush(stdout);
  }
  return 0;
}
