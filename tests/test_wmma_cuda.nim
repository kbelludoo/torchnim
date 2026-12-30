## Teste isolado do WMMA (cache half + dispatch automático).
## Processo próprio: se outro teste CUDA envenenar o contexto,
## este continua válido. Build igual ao test_cuda.nim.
import std/[math, random, strformat, unittest]
import torchnim/cuda

if not cudaAvailable():
  echo "SKIP: CUDA não disponível nesta máquina (sem GPU/libcudart)"
  quit(0)

proc maxErr(a, b: seq[float32]): float32 =
  for i in 0 ..< a.len:
    result = max(result, abs(a[i] - b[i]))

suite "torchnim WMMA cache/auto":
  test "cache half + auto vs float32 (256x256x256 e 512x256x128)":
    for (m, k, n) in [(256, 256, 256), (512, 256, 128)]:
      var rng = initRand(23)
      var a = newSeq[float32](m * k)
      var b = newSeq[float32](k * n)
      for i in 0 ..< a.len: a[i] = rng.rand(0.2'f32) - 0.1'f32
      for i in 0 ..< b.len: b[i] = rng.rand(0.2'f32) - 0.1'f32
      let da = devUpload(a)
      let db = devUpload(b)
      let doRef = devAlloc[float32](m * n)
      let doOut = devAlloc[float32](m * n)
      tnCudaMatmul(da, db, doRef, m.cint, k.cint, n.cint)
      let refData = devDownload(doRef, m * n)
      tnCudaMatmulWmma(da, db, doOut, m.cint, k.cint, n.cint)
      let errWmma = maxErr(devDownload(doOut, m * n), refData)
      let cache = tnCudaHalfCacheCreate(db, k.cint, n.cint)
      tnCudaMatmulWmmaCachedB(da, cache, doOut, m.cint, k.cint, n.cint)
      let errCache = maxErr(devDownload(doOut, m * n), refData)
      let dbZero = devUpload(newSeq[float32](k * n))
      tnCudaHalfCacheUpdate(cache, dbZero)
      tnCudaMatmulWmmaCachedB(da, cache, doOut, m.cint, k.cint, n.cint)
      var maxAbs = 0'f32
      for v in devDownload(doOut, m * n): maxAbs = max(maxAbs, abs(v))
      tnCudaHalfCacheFree(cache)
      tnCudaMatmulAuto(da, db, doOut, m.cint, k.cint, n.cint)
      let errAuto = maxErr(devDownload(doOut, m * n), refData)
      echo &"  {m}x{k}x{n} wmma err={errWmma:.2e} cache err={errCache:.2e} " &
           &"auto err={errAuto:.2e} update-zero max={maxAbs:.2e}"
      check errWmma <= 1e-2
      check errCache <= 1e-2
      check errAuto <= 1e-2
      check maxAbs == 0
      devFree(da, a.len); devFree(db, b.len); devFree(dbZero, k * n)
      devFree(doRef, m * n); devFree(doOut, m * n)
