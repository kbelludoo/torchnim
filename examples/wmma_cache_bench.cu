// Benchmark do WMMA integrado: sem cache, com cache de pesos half e
// dispatch automático, contra o matmul float32 comum.
// Compilar junto com o backend:
//   nvcc -O3 -arch=sm_75 examples/wmma_cache_bench.cu \
//     src/torchnim/kernels.cu -o wmma_cache_bench
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
void tnCudaMatmul(const float*, const float*, float*, int, int, int);
void tnCudaMatmulWmma(const float*, const float*, float*, int, int, int);
void tnCudaMatmulAuto(const float*, const float*, float*, int, int, int);
void* tnCudaHalfCacheCreate(const float*, int, int);
int tnCudaMatmulWmmaCachedB(const float*, const void*, float*, int, int, int);
void tnCudaHalfCacheFree(void*);
}

static float benchMs(void (*fn)(void*), void* ctx, int reps) {
  cudaEvent_t t0, t1;
  cudaEventCreate(&t0);
  cudaEventCreate(&t1);
  fn(ctx);  // warmup
  cudaDeviceSynchronize();
  cudaEventRecord(t0);
  for (int i = 0; i < reps; i++) fn(ctx);
  cudaEventRecord(t1);
  cudaDeviceSynchronize();
  float ms = 0;
  cudaEventElapsedTime(&ms, t0, t1);
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  return ms / reps;
}

struct Ctx {
  float *a, *b, *o;
  void* cache;
  int m, k, n;
};

int main() {
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  printf("GPU: %s\n", prop.name);
  for (int s : {512, 1024, 2048}) {
    int m = s, k = s, n = s;
    std::vector<float> ha(m * k), hb(k * n);
    srand(42);
    for (auto& v : ha) v = (rand() / (float)RAND_MAX - 0.5f) * 0.2f;
    for (auto& v : hb) v = (rand() / (float)RAND_MAX - 0.5f) * 0.2f;
    float *da, *db, *dRef, *dOut;
    cudaMalloc(&da, ha.size() * 4);
    cudaMalloc(&db, hb.size() * 4);
    cudaMalloc(&dRef, (size_t)m * n * 4);
    cudaMalloc(&dOut, (size_t)m * n * 4);
    cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);
    tnCudaMatmul(da, db, dRef, m, k, n);
    std::vector<float> ref(m * n), out(m * n);
    cudaMemcpy(ref.data(), dRef, ref.size() * 4, cudaMemcpyDeviceToHost);
    void* cache = tnCudaHalfCacheCreate(db, k, n);
    Ctx ctx{da, db, dOut, cache, m, k, n};
    int reps = s >= 2048 ? 20 : 50;
    struct Case {
      const char* name;
      void (*fn)(void*);
    };
    Case cases[] = {
        {"f32", [](void* c) { Ctx* x = (Ctx*)c; tnCudaMatmul(x->a, x->b, x->o, x->m, x->k, x->n); }},
        {"wmma", [](void* c) { Ctx* x = (Ctx*)c; tnCudaMatmulWmma(x->a, x->b, x->o, x->m, x->k, x->n); }},
        {"wmma-cache", [](void* c) { Ctx* x = (Ctx*)c; tnCudaMatmulWmmaCachedB(x->a, x->cache, x->o, x->m, x->k, x->n); }},
        {"auto", [](void* c) { Ctx* x = (Ctx*)c; tnCudaMatmulAuto(x->a, x->b, x->o, x->m, x->k, x->n); }},
    };
    double gflops = 2.0 * m * k * n / 1e9;
    for (auto& cs : cases) {
      float ms = benchMs(cs.fn, &ctx, reps);
      cudaMemcpy(out.data(), dOut, out.size() * 4, cudaMemcpyDeviceToHost);
      double err = 0;
      for (size_t i = 0; i < ref.size(); i++)
        err = fmax(err, fabs((double)out[i] - ref[i]));
      printf("%dx%dx%d %-10s %8.3f ms %9.1f GFLOPS err_max=%.2e\n", m, k, n,
             cs.name, ms, gflops / (ms / 1e3), err);
    }
    tnCudaHalfCacheFree(cache);
    cudaFree(da); cudaFree(db); cudaFree(dRef); cudaFree(dOut);
  }
  return 0;
}
