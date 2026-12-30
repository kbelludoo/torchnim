## Testes do backend CUDA v1 + BitLinear. Só rodam com GPU:
## sem CUDA, imprime aviso e sai com código 0 (skip limpo).
##
## Build (Colab/T4):
##   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
##     src/torchnim/kernels.cu -o libtorchnim_cuda.so
##   nim c -d:release --mm:orc --path:src -o:test_cuda tests/test_cuda.nim
##   LD_LIBRARY_PATH=. ./test_cuda
import std/[math, random, strformat, times, unittest]
import torchnim
import torchnim/cuda

if not cudaAvailable():
  echo "SKIP: CUDA não disponível nesta máquina (sem GPU/libcudart)"
  quit(0)

proc maxErr[T](a, b: seq[T]): T =
  doAssert a.len == b.len
  for i in 0 ..< a.len:
    result = max(result, abs(a[i] - b[i]))

suite "torchnim backend CUDA v1":
  test "transferência cpu->cuda->cpu e device":
    let x = tensor(@[@[1'f32, 2], @[3'f32, 4]])
    check x.device == devCpu
    let g = x.cuda()
    check g.device == devCuda
    check maxErr(g.data, x.data) == 0
    check g.cpu().device == devCpu
    check abs(tensor(@[42'f32]).cuda().item - 42) < 1e-6  # item baixa da GPU

  test "binary/unary/softmax forward+backward vs CPU":
    var rng = initRand(3)
    let a0 = randn[float32](@[8, 16], rng, 1.0, true)
    let b0 = randn[float32](@[8, 16], rng, 1.0, true)
    let bias0 = randn[float32](@[16], rng, 0.5, true)
    proc run(a, b, bias: Tensor[float32]): Tensor[float32] =
      sum(softmax(gelu(a * b + bias), dim = -1) * a)
    let lossCpu = run(a0, b0, bias0)
    lossCpu.backward()
    let ag = tensor(a0.data, a0.shape, true).cuda()
    let bg = tensor(b0.data, b0.shape, true).cuda()
    let biasg = tensor(bias0.data, bias0.shape, true).cuda()
    let lossGpu = run(ag, bg, biasg)
    echo &"  erro forward loss={abs(lossGpu.item - lossCpu.item):.2e}"
    check abs(lossGpu.item - lossCpu.item) <= 1e-3
    lossGpu.backward()
    echo &"  erro max grad a={maxErr(ag.grad, a0.grad):.2e} b={maxErr(bg.grad, b0.grad):.2e} bias={maxErr(biasg.grad, bias0.grad):.2e}"
    check maxErr(ag.grad, a0.grad) <= 1e-3
    check maxErr(bg.grad, b0.grad) <= 1e-3
    check maxErr(biasg.grad, bias0.grad) <= 1e-3

  test "matmul 2D forward+backward vs CPU":
    var rng = initRand(5)
    let a0 = randn[float32](@[32, 24], rng, 0.5, true)
    let b0 = randn[float32](@[24, 16], rng, 0.5, true)
    let lossCpu = mean(matmul(a0, b0) * matmul(a0, b0))
    lossCpu.backward()
    let ag = tensor(a0.data, a0.shape, true).cuda()
    let bg = tensor(b0.data, b0.shape, true).cuda()
    let lossGpu = mean(matmul(ag, bg) * matmul(ag, bg))
    echo &"  erro forward matmul loss={abs(lossGpu.item - lossCpu.item):.2e}"
    check abs(lossGpu.item - lossCpu.item) <= 1e-3
    lossGpu.backward()
    echo &"  erro max grad matmul a={maxErr(ag.grad, a0.grad):.2e} b={maxErr(bg.grad, b0.grad):.2e}"
    check maxErr(ag.grad, a0.grad) <= 1e-3
    check maxErr(bg.grad, b0.grad) <= 1e-3

  test "bench matmul 1024x1024 >= 100 GFLOPS":
    var rng = initRand(1)
    let a = randn[float32](@[1024, 1024], rng, 0.1).cuda()
    let b = randn[float32](@[1024, 1024], rng, 0.1).cuda()
    discard matmul(a, b).data  # warmup
    devSync()
    let t0 = cpuTime()
    let reps = 20
    for _ in 0 ..< reps:
      discard matmul(a, b)
    devSync()
    let dt = (cpuTime() - t0) / reps.float
    let gflops = 2.0 * 1024.0^3 / dt / 1e9
    echo &"  matmul 1024 GPU: {dt*1000:.2f} ms, {gflops:.1f} GFLOPS"
    check gflops >= 100

  test "MLP na GPU aprende XOR (loss < 0.1 em 200 steps)":
    var rng = initRand(42)
    let x = tensor(@[@[0'f32, 0], @[0'f32, 1],
                     @[1'f32, 0], @[1'f32, 1]]).cuda()
    let y = tensor(@[@[0'f32], @[1'f32], @[1'f32], @[0'f32]]).cuda()
    var l1 = initLinear[float32](2, 16, rng)
    var l2 = initLinear[float32](16, 1, rng)
    l1.weight = l1.weight.cuda(); l1.bias = l1.bias.cuda()
    l2.weight = l2.weight.cuda(); l2.bias = l2.bias.cuda()
    let params = parameters(l1) & parameters(l2)
    var loss: Tensor[float32]
    for step in 0 ..< 200:
      loss = mseLoss(forward(l2, relu(forward(l1, x))), y)
      zeroGrad(params)
      loss.backward()
      sgdStep(params, 0.1)
    echo &"  MLP GPU loss final: {loss.item:.5f}"
    check loss.item < 0.1

  test "BitLinear: memória <= 25% e aprende XOR (loss < 0.01)":
    var rng = initRand(7)
    let big = initBitLinear[float32](128, 128, rng)
    let packed = packWeights(big)
    let ratio = packedBytes(packed).float / floatBytes(packed).float
    echo &"  BitLinear packed {packedBytes(packed)}B vs float " &
         &"{floatBytes(packed)}B ({ratio*100:.1f}%)"
    check ratio <= 0.25
    # pacote reconstrói o peso ternário exato
    let x0 = randn[float32](@[4, 128], rng)
    check maxErr(forwardPacked(packed, x0).data,
                 (matmul(x0, contiguous(ternaryQuantize(big.weight).t)) +
                  big.bias).data) <= 1e-6
    proc train(bit: bool): float32 =
      var r = initRand(42)
      let x = tensor(@[@[0'f32, 0], @[0'f32, 1],
                       @[1'f32, 0], @[1'f32, 1]]).cuda()
      let y = tensor(@[@[0'f32], @[1'f32], @[1'f32], @[0'f32]]).cuda()
      var f1 = initLinear[float32](2, 16, r)
      var f2 = initLinear[float32](16, 1, r)
      var b1 = initBitLinear[float32](2, 16, r)
      var b2 = initBitLinear[float32](16, 1, r)
      f1.weight = f1.weight.cuda(); f1.bias = f1.bias.cuda()
      f2.weight = f2.weight.cuda(); f2.bias = f2.bias.cuda()
      b1.weight = b1.weight.cuda(); b1.bias = b1.bias.cuda()
      b2.weight = b2.weight.cuda(); b2.bias = b2.bias.cuda()
      var loss: Tensor[float32]
      for step in 0 ..< 300:
        if bit:
          loss = mseLoss(forward(b2, relu(forward(b1, x))), y)
          let ps = parameters(b1) & parameters(b2)
          zeroGrad(ps); loss.backward(); sgdStep(ps, 0.1)
        else:
          loss = mseLoss(forward(f2, relu(forward(f1, x))), y)
          let ps = parameters(f1) & parameters(f2)
          zeroGrad(ps); loss.backward(); sgdStep(ps, 0.1)
      loss.item
    let lossFloat = train(false)
    let lossBit = train(true)
    echo &"  loss float32={lossFloat:.8f} bitlinear={lossBit:.8f} razao={lossBit/max(lossFloat,1e-12):.2f}x"
    check lossBit < 0.01

  test "Conv2d GPU (im2col gatherFlat) forward+backward vs CPU":
    var rng = initRand(7)
    let x0 = randn[float32](@[2, 3, 8, 8], rng, 0.5, true)
    let conv0 = initConv2d[float32](3, 5, 3, rng, stride = 1,
                                    padding = 1)
    let lossCpu = sum(relu(forward(conv0, x0)) *
                      relu(forward(conv0, x0)))
    lossCpu.backward()
    let xg = tensor(x0.data, x0.shape, true).cuda()
    let convG = conv0.cuda()
    let outG = forward(convG, xg)
    check outG.shape == @[2, 5, 8, 8]
    let lossGpu = sum(relu(outG) * relu(outG))
    echo &"  erro forward loss={abs(lossGpu.item - lossCpu.item):.2e}"
    check abs(lossGpu.item - lossCpu.item) <= 1e-2
    lossGpu.backward()
    echo &"  erro max grad x={maxErr(xg.grad, x0.grad):.2e} " &
         &"w={maxErr(convG.weight.grad, conv0.weight.grad):.2e} " &
         &"b={maxErr(convG.bias.grad, conv0.bias.grad):.2e}"
    check maxErr(xg.grad, x0.grad) <= 1e-2
    check maxErr(convG.weight.grad, conv0.weight.grad) <= 1e-2
    check maxErr(convG.bias.grad, conv0.bias.grad) <= 1e-2

  test "float64 GPU forward+backward vs CPU (erro <= 1e-9)":
    var rng = initRand(11)
    let a0 = randn[float64](@[16, 24], rng, 0.5, true)
    let b0 = randn[float64](@[24, 8], rng, 0.5, true)
    let lossCpu = sum(softmax(matmul(a0, b0), -1) *
                      matmul(a0, b0)) + sum(relu(a0) * relu(a0))
    lossCpu.backward()
    let ag = tensor(a0.data, a0.shape, true).cuda()
    let bg = tensor(b0.data, b0.shape, true).cuda()
    let lossGpu = sum(softmax(matmul(ag, bg), -1) *
                      matmul(ag, bg)) + sum(relu(ag) * relu(ag))
    echo &"  f64 erro loss={abs(lossGpu.item - lossCpu.item):.2e}"
    check abs(lossGpu.item - lossCpu.item) <= 1e-9
    lossGpu.backward()
    echo &"  f64 erro grad a={maxErr(ag.grad, a0.grad):.2e} " &
         &"b={maxErr(bg.grad, b0.grad):.2e}"
    check maxErr(ag.grad, a0.grad) <= 1e-9
    check maxErr(bg.grad, b0.grad) <= 1e-9
    # Adam f64 na GPU roda e move o parâmetro
    var p = tensor(@[@[1.0, 2.0]], true).cudaLeaf()
    var opt = initAdamW(@[p], lr = 0.01)
    let l2 = sum(p * p)
    zeroGrad(@[p]); l2.backward(); opt.step()
    check abs(p.data[0] - 1.0) > 1e-6

  test "WMMA cache half + auto vs float32 (256x256x256)":
    var rng = initRand(23)
    let (m, k, n) = (256, 256, 256)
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
    # sem cache
    tnCudaMatmulWmma(da, db, doOut, m.cint, k.cint, n.cint)
    let errWmma = maxErr(devDownload(doOut, m * n), refData)
    # com cache de pesos half
    let cache = tnCudaHalfCacheCreate(db, k.cint, n.cint)
    tnCudaMatmulWmmaCachedB(da, cache, doOut, m.cint, k.cint, n.cint)
    let errCache = maxErr(devDownload(doOut, m * n), refData)
    # update: peso zerado -> saída zerada
    let dbZero = devUpload(newSeq[float32](k * n))
    tnCudaHalfCacheUpdate(cache, dbZero)
    tnCudaMatmulWmmaCachedB(da, cache, doOut, m.cint, k.cint, n.cint)
    var maxAbs = 0'f32
    for v in devDownload(doOut, m * n): maxAbs = max(maxAbs, abs(v))
    tnCudaHalfCacheFree(cache)
    # dispatch automático (256^3 atinge o limiar)
    tnCudaMatmulAuto(da, db, doOut, m.cint, k.cint, n.cint)
    let errAuto = maxErr(devDownload(doOut, m * n), refData)
    echo &"  wmma err={errWmma:.2e} cache err={errCache:.2e} " &
         &"auto err={errAuto:.2e} update-zero max={maxAbs:.2e}"
    check errWmma <= 1e-2
    check errCache <= 1e-2
    check errAuto <= 1e-2
    check maxAbs == 0
    devFree(da, a.len); devFree(db, b.len); devFree(dbZero, k * n)
    devFree(doRef, m * n); devFree(doOut, m * n)
