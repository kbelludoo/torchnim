## bench_torchnim — lado Nim do benchmark torchnim x PyTorch (CPU, f32).
##
## Protocolo idêntico ao lado PyTorch em runner_bench_pytorch.py:
## mesmas entradas determinísticas (mesma fórmula de preenchimento),
## mesmos tamanhos/reps/warmup, melhor de N (mediana também reportada),
## checksum da saída acumulado em float64 fora da região cronometrada.
##
## Workloads:
##   matmul_fwd_<n>       forward sem grad (torch: no_grad)
##   matmul_fwdgrad_512   forward com grad, sem backward (ponte com o
##                        bench_matmul.nim existente, que mede assim)
##   matmul_fwdbwd_<n>    sum(matmul).backward(); zeroGrad fora do tempo
##   elementwise_8m       y = a*b + a, sem grad
##   mlp_step             256x784 -> 128 -> 10, ReLU, MSE, Adam:
##                        zeroGrad+forward+backward+step dentro do tempo
##
## Saída: uma linha RESULT por workload (parseada pelo runner) +
## linha humana. GFLOPS: fwd 2n^3/t; fwd+bwd ~6n^3/t (aprox.);
## elementwise GB/s com tráfego de 5 arrays f32 (mesma conta do
## benchmarks/bench_matmul.nim); MLP ~3x flops do forward/t (aprox.,
## ignora bias/ReLU/Adam).
##
## Uso standalone (na raiz do repo):
##   nim c -r -d:release --mm:orc --path:src \
##     colab/bench-pytorch/bench_torchnim.nim
## BENCH_QUICK=1 reduz reps/warmup (o runner passa o mesmo p/ torch).

import std/[algorithm, os, random, strformat, times]
import torchnim/tensor
import torchnim/nn
import torchnim/optim

let quick = getEnv("BENCH_QUICK") == "1"
let warmup = if quick: 1 else: 3

proc repsFor(full: int): int = (if quick: max(2, full div 5) else: full)

proc fillData(n, salt: int): seq[float32] =
  ## Mesma fórmula do lado PyTorch: valores em [-0.1, 0.1].
  result = newSeq[float32](n)
  for i in 0 ..< n:
    result[i] = float32(((i * 37 + salt * 17) mod 101) - 50) / 500.0'f32

proc checksum(t: Tensor[float32]): float64 =
  for i in 0 ..< t.numel:
    result += float64(t.getFlat(i))

proc report(workload: string, size, reps: int, timesMs: seq[float64],
            flops: float64, unit: string, chk: float64) =
  var sorted = timesMs
  sorted.sort()
  let best = sorted[0]
  let median = sorted[sorted.len div 2]
  let rate = flops / (best / 1000.0) / 1e9
  echo &"RESULT side=torchnim workload={workload} size={size} reps={reps} " &
       &"best_ms={best:.4f} median_ms={median:.4f} rate={rate:.3f} " &
       &"unit={unit} checksum={chk:.6f}"
  echo &"  torchnim {workload}: melhor {best:.3f} ms (mediana " &
       &"{median:.3f} ms), {rate:.2f} {unit}, checksum {chk:.4f}"

proc benchMatmul(n, reps: int) =
  let flopsFwd = 2.0 * float64(n) * float64(n) * float64(n)
  # forward sem grad
  block:
    let a = tensor(fillData(n * n, 1), @[n, n], false)
    let b = tensor(fillData(n * n, 2), @[n, n], false)
    var chk = 0.0
    for _ in 1 .. warmup:
      chk = checksum(matmul(a, b))
    var ts: seq[float64]
    for _ in 1 .. reps:
      let t0 = epochTime()
      let y = matmul(a, b)
      ts.add (epochTime() - t0) * 1000.0
      chk = checksum(y)
    report(&"matmul_fwd_{n}", n, reps, ts, flopsFwd, "GFLOPS", chk)
  # forward com grad, sem backward (só 512: ponte com bench existente)
  if n == 512:
    let a = tensor(fillData(n * n, 1), @[n, n], true)
    let b = tensor(fillData(n * n, 2), @[n, n], true)
    var chk = 0.0
    for _ in 1 .. warmup:
      let y = matmul(a, b)
      chk = checksum(y)
      freeGraph(y)
    var ts: seq[float64]
    for _ in 1 .. reps:
      let t0 = epochTime()
      let y = matmul(a, b)
      ts.add (epochTime() - t0) * 1000.0
      chk = checksum(y)
      freeGraph(y)
    report(&"matmul_fwdgrad_{n}", n, reps, ts, flopsFwd, "GFLOPS", chk)
  # forward + backward de sum(matmul)
  block:
    let a = tensor(fillData(n * n, 1), @[n, n], true)
    let b = tensor(fillData(n * n, 2), @[n, n], true)
    var chk = 0.0
    for _ in 1 .. warmup:
      zeroGrad([a, b])
      let loss = sum(matmul(a, b))
      loss.backward()
      chk = float64(loss.item())
      freeGraph(loss)
    var ts: seq[float64]
    for _ in 1 .. reps:
      zeroGrad([a, b])
      let t0 = epochTime()
      let loss = sum(matmul(a, b))
      loss.backward()
      ts.add (epochTime() - t0) * 1000.0
      chk = float64(loss.item())
      freeGraph(loss)
    report(&"matmul_fwdbwd_{n}", n, reps, ts, 3.0 * flopsFwd,
           "GFLOPS", chk)

proc benchElementwise(n, reps: int) =
  let a = tensor(fillData(n, 1), @[n], false)
  let b = tensor(fillData(n, 2), @[n], false)
  var chk = 0.0
  for _ in 1 .. warmup:
    chk = checksum(a * b + a)
  var ts: seq[float64]
  for _ in 1 .. reps:
    let t0 = epochTime()
    let y = a * b + a
    ts.add (epochTime() - t0) * 1000.0
    chk = checksum(y)
  # tráfego: 5 arrays f32 (mesma conta de benchmarks/bench_matmul.nim)
  report("elementwise_8m", n, reps, ts, float64(n * 4 * 5), "GB/s", chk)
  # Puros (onde perdíamos pro PyTorch): add/relu/tanh/silu 8M.
  # tanh/silu sobre a*20 (valores em [-2,2], fora do trecho quase
  # linear); mesmo a20 do lado PyTorch, fora do tempo.
  let a20 = a * 20.0
  # diagnóstico de conflito de cache set: b deslocado 1024 floats
  let bSkew = slice(tensor(fillData(n + 16, 2), @[n + 16],
                            false), 0, 16, n + 16)
  let pureReps = repsFor(15)
  for (name, arrays, f) in [
      ("add_8m", 3, proc (): Tensor[float32] = a + b),
      ("add_8m_skew", 3, proc (): Tensor[float32] = a + bSkew),
      ("add_self_8m", 2, proc (): Tensor[float32] = a + a),
      ("add_scalar0_8m", 2, proc (): Tensor[float32] = a + 0.0),
      ("add_4m", 3, proc (): Tensor[float32] =
        slice(a, 0, 0, 4_000_000) + slice(b, 0, 0, 4_000_000)),
      ("add_2m", 3, proc (): Tensor[float32] =
        slice(a, 0, 0, 2_000_000) + slice(b, 0, 0, 2_000_000)),
      ("mul_8m", 3, proc (): Tensor[float32] = a * b),
      ("sub_8m", 3, proc (): Tensor[float32] = a - b),
      ("relu_8m", 2, proc (): Tensor[float32] = relu(a20)),
      ("tanh_8m", 2, proc (): Tensor[float32] = tanh(a20)),
      ("silu_8m", 2, proc (): Tensor[float32] = silu(a20)),
      ("gelu_8m", 2, proc (): Tensor[float32] = gelu(a20)),
      ("sigmoid_8m", 2, proc (): Tensor[float32] = sigmoid(a20)),
      ("exp_8m", 2, proc (): Tensor[float32] = exp(a20)),
      ("softmax_8m", 2, proc (): Tensor[float32] =
        softmax(reshape(a20, @[8000, 1000]), dim = 1))]:
    var pchk = 0.0
    for _ in 1 .. warmup:
      pchk = checksum(f())
    var pts: seq[float64]
    for _ in 1 .. pureReps:
      let t0 = epochTime()
      let y = f()
      pts.add (epochTime() - t0) * 1000.0
      pchk = checksum(y)
    report(name, n, pureReps, pts, float64(n * 4 * arrays),
           "GB/s", pchk)

proc benchBinaryAB(n, reps: int) =
  ## A/B do add 8M no mesmo processo (interruptores sem cache):
  ## padrao x sem vec explicito x NT forcado x serial.
  let a = tensor(fillData(n, 1), @[n], false)
  let b = tensor(fillData(n, 2), @[n], false)
  for (name, env, val, kind) in [
      ("add_ab_default", "", "", 0),
      ("add_ab_novec", "TORCHNIM_NO_BIN_VEC", "1", 0),
      ("add_ab_nt", "TORCHNIM_NT", "1", 0),
      ("add_ab_serial", "TORCHNIM_EW_THREADS", "0", 0),
      ("add_ab_pf", "TORCHNIM_BIN_PREFETCH", "1", 0),
      ("add_ab_u8", "TORCHNIM_BIN_UNROLL8", "1", 0),
      ("add_ab_mult1", "TORCHNIM_EW_MULT", "1", 0),
      ("add_ab_mult4", "TORCHNIM_EW_MULT", "4", 0),
      ("add_ab_mult8", "TORCHNIM_EW_MULT", "8", 0),
      ("relu_ab_serial", "TORCHNIM_EW_THREADS", "0", 1),
      ("alloc_empty_8m", "", "", 2)]:
    if env.len > 0: putEnv(env, val)
    let k = kind
    proc run(): Tensor[float32] =
      case k
      of 1: relu(a)
      of 2: empty[float32](@[n])
      else: a + b
    var ts: seq[float64]
    var chk = 0.0
    for _ in 1 .. warmup: chk = checksum(run())
    for _ in 1 .. reps:
      let t0 = epochTime()
      let y = run()
      ts.add (epochTime() - t0) * 1000.0
      chk = checksum(y)
    if env.len > 0: delEnv(env)
    report(name, n, reps, ts, float64(n * 4 * 3), "GB/s", chk)
  # Diagnostico 2: saida viva em anel (alocador nao reusa o bloco),
  # tamanhos que cabem em cache, bias broadcast (2 fluxos) e f64.
  var ring: seq[Tensor[float32]]
  for (name, kind) in [("add_ring8_8m", 0), ("relu_ring8_8m", 1)]:
    ring.setLen(0)
    var ts: seq[float64]
    var chk = 0.0
    for r in 1 .. warmup + reps:
      let t0 = epochTime()
      let y = if kind == 0: a + b else: relu(a)
      if r > warmup: ts.add (epochTime() - t0) * 1000.0
      ring.add y
      if ring.len > 8: ring.delete(0)
      chk += float64(y.getFlat(999))
    report(name, n, reps, ts, float64(n * 4 * 3), "GB/s", chk)
  for (name, m) in [("add_256k", 262144), ("add_512k", 524288),
                    ("add_1m", 1048576)]:
    let am = slice(a, 0, 0, m)
    let bm = slice(b, 0, 0, m)
    var ts: seq[float64]
    var chk = 0.0
    for _ in 1 .. warmup: chk = checksum(am + bm)
    for _ in 1 .. reps:
      let t0 = epochTime()
      let y = am + bm
      ts.add (epochTime() - t0) * 1000.0
      chk = checksum(y)
    report(name, m, reps, ts, float64(m * 4 * 3), "GB/s", chk)
  block:
    let a2 = reshape(a, @[8000, 1000])
    let bias = tensor(fillData(1000, 2), @[1000], false)
    var ts: seq[float64]
    var chk = 0.0
    for _ in 1 .. warmup: chk = checksum(a2 + bias)
    for _ in 1 .. reps:
      let t0 = epochTime()
      let y = a2 + bias
      ts.add (epochTime() - t0) * 1000.0
      chk = checksum(y)
    report("add_bias_8m", n, reps, ts, float64(n * 4 * 2),
           "GB/s", chk)
  # Deslocamento grande (2 MiB) entre fluxos: conflito de canal/
  # banco DRAM ou cache set com enderecos multiplos de 32 MiB.
  block:
    let bBig = tensor(fillData(n + 524288, 2), @[n + 524288], false)
    let bSkew2m = slice(bBig, 0, 524288, n + 524288)
    let aBig = tensor(fillData(n + 262144, 1), @[n + 262144], false)
    let aSkew = slice(aBig, 0, 262144, n + 262144)
    for (name, x, y) in [("add_skew2m_8m", a, bSkew2m),
                         ("add_skewab_8m", aSkew, bSkew2m)]:
      var ts: seq[float64]
      var chk = 0.0
      for _ in 1 .. warmup: chk = checksum(x + y)
      for _ in 1 .. reps:
        let t0 = epochTime()
        let z = x + y
        ts.add (epochTime() - t0) * 1000.0
        chk = checksum(z)
      report(name, n, reps, ts, float64(n * 4 * 3), "GB/s", chk)

proc benchMlp(reps: int) =
  const batch = 256
  const inF = 784
  const hid = 128
  const outF = 10
  let x = tensor(fillData(batch * inF, 1), @[batch, inF], false)
  let target = tensor(fillData(batch * outF, 2), @[batch, outF], false)
  let fc1 = Linear[float32](
    weight: tensor(fillData(inF * hid, 3), @[inF, hid], true),
    bias: zeros[float32](@[hid], true))
  let fc2 = Linear[float32](
    weight: tensor(fillData(hid * outF, 4), @[hid, outF], true),
    bias: zeros[float32](@[outF], true))
  let params = fc1.parameters & fc2.parameters
  var opt = initAdam[float32](params, lr = 1e-3)

  proc forwardLoss(): Tensor[float32] =
    mseLoss(fc2.forward(relu(fc1.forward(x))), target)

  # checksum = loss inicial (pesos determinísticos, antes de qualquer
  # step): tem que bater com o lado PyTorch a menos de erro de float.
  let loss0 = forwardLoss()
  let chk = float64(loss0.item())
  freeGraph(loss0)

  for _ in 1 .. warmup:
    zeroGrad(params)
    let loss = forwardLoss()
    loss.backward()
    opt.step()
    freeGraph(loss)
  var ts: seq[float64]
  for _ in 1 .. reps:
    let t0 = epochTime()
    zeroGrad(params)
    let loss = forwardLoss()
    loss.backward()
    opt.step()
    ts.add (epochTime() - t0) * 1000.0
    freeGraph(loss)
  let flopsFwd = 2.0 * float64(batch) *
                 float64(inF * hid + hid * outF)
  report("mlp_step", batch, reps, ts, 3.0 * flopsFwd, "GFLOPS", chk)

proc benchBit(reps: int) =
  ## Ternário (especialidade): treino BitLinear 256x1024->1024
  ## fwd+bwd+Adam e inferência empacotada m=1 4096x4096 /
  ## m=256 1024x1024. Lado PyTorch: Linear float equivalente
  ## (não há BitLinear no PyTorch; checksum difere de propósito).
  const batch = 256
  const dim = 1024
  let x = tensor(fillData(batch * dim, 1), @[batch, dim], false)
  let target = tensor(fillData(batch * dim, 2), @[batch, dim], false)
  let bl = BitLinear[float32](
    weight: tensor(fillData(dim * dim, 3), @[dim, dim], true),
    bias: zeros[float32](@[dim], true))
  let params = bl.parameters
  var opt = initAdam[float32](params, lr = 1e-3)
  proc forwardLoss(): Tensor[float32] =
    mseLoss(bl.forward(x), target)
  let loss0 = forwardLoss()
  let chk = float64(loss0.item())
  freeGraph(loss0)
  for _ in 1 .. warmup:
    zeroGrad(params)
    let loss = forwardLoss()
    loss.backward()
    opt.step()
    freeGraph(loss)
  var ts: seq[float64]
  for _ in 1 .. reps:
    let t0 = epochTime()
    zeroGrad(params)
    let loss = forwardLoss()
    loss.backward()
    opt.step()
    ts.add (epochTime() - t0) * 1000.0
    freeGraph(loss)
  report("bitlinear_step", batch, reps, ts,
         3.0 * 2.0 * float64(batch * dim * dim), "GFLOPS", chk)
  # inferência empacotada
  for (name, m, d) in [("packed_fwd_m1", 1, 4096),
                       ("packed_fwd_m256", 256, 1024)]:
    let bl2 = BitLinear[float32](
      weight: tensor(fillData(d * d, 3), @[d, d], false),
      bias: zeros[float32](@[d], false))
    let pk = packWeights(bl2)
    let xm = tensor(fillData(m * d, 1), @[m, d], false)
    var pchk = 0.0
    for _ in 1 .. warmup:
      pchk = checksum(forwardPacked(pk, xm))
    var pts: seq[float64]
    let preps = repsFor(15)
    for _ in 1 .. preps:
      let t0 = epochTime()
      let y = forwardPacked(pk, xm)
      pts.add (epochTime() - t0) * 1000.0
      pchk = checksum(y)
    report(name, m, preps, pts, 2.0 * float64(m * d * d),
           "GFLOPS", pchk)

proc benchNorm(reps: int) =
  ## LayerNorm/RMSNorm fwd+bwd 4096x1024 e CE 4096x1000.
  const rows = 4096
  const cols = 1024
  let x = tensor(fillData(rows * cols, 1), @[rows, cols], true)
  let ln = initLayerNorm[float32](cols)
  let rn = initRMSNorm[float32](cols)
  for (name, f) in [
      ("layernorm_fwdbwd", proc(): Tensor[float32] = ln.forward(x)),
      ("layernorm_fwdbwd_old",
       proc(): Tensor[float32] = ln.forward(x)),
      ("rmsnorm_fwdbwd", proc(): Tensor[float32] = rn.forward(x))]:
    # A/B LN: uma passada (padrão) x duas passadas (old)
    if name == "layernorm_fwdbwd_old":
      putEnv("TORCHNIM_LN_OLD", "1")
    else:
      delEnv("TORCHNIM_LN_OLD")
    let y0 = f()
    let chk = checksum(y0)
    freeGraph(y0)
    var ts: seq[float64]
    for _ in 1 .. warmup:
      zeroGrad(@[x] & ln.parameters & rn.parameters)
      let loss = sum(f())
      loss.backward()
      freeGraph(loss)
    for _ in 1 .. reps:
      zeroGrad(@[x] & ln.parameters & rn.parameters)
      let t0 = epochTime()
      let loss = sum(f())
      loss.backward()
      ts.add (epochTime() - t0) * 1000.0
      freeGraph(loss)
    report(name, rows, reps, ts, float64(rows * cols * 4 * 4),
           "GB/s", chk)
  let logits = tensor(fillData(rows * 1000, 1), @[rows, 1000], true)
  var targets = newSeq[int](rows)
  for i in 0 ..< rows: targets[i] = (i * 37) mod 1000
  let ce0 = crossEntropyLoss(logits, targets)
  let chkCe = float64(ce0.item())
  freeGraph(ce0)
  var ts: seq[float64]
  for _ in 1 .. warmup:
    zeroGrad(@[logits])
    let loss = crossEntropyLoss(logits, targets)
    loss.backward()
    freeGraph(loss)
  for _ in 1 .. reps:
    zeroGrad(@[logits])
    let t0 = epochTime()
    let loss = crossEntropyLoss(logits, targets)
    loss.backward()
    ts.add (epochTime() - t0) * 1000.0
    freeGraph(loss)
  report("crossentropy_fwdbwd", rows, reps, ts,
         float64(rows * 1000 * 4 * 3), "GB/s", chkCe)

proc benchConv(reps: int) =
  ## Conv2d fwd+bwd 8x32x32x32 -> 64, k=3 pad=1.
  let x = tensor(fillData(8 * 32 * 32 * 32, 1), @[8, 32, 32, 32],
                 true)
  let conv = Conv2d[float32](
    weight: tensor(fillData(64 * 32 * 3 * 3, 3), @[64, 32, 3, 3],
                   true),
    bias: zeros[float32](@[64], true),
    stride: 1, padding: 1)
  let y0 = conv.forward(x)
  let chk = checksum(y0)
  freeGraph(y0)
  let params = @[x, conv.weight, conv.bias]
  # A/B na mesma sessão: direta (padrão) x im2col+GEMM (old)
  for (name, old) in [("conv2d_fwdbwd", false),
                      ("conv2d_fwdbwd_old", true)]:
    if old: putEnv("TORCHNIM_CONV_OLD", "1")
    else: delEnv("TORCHNIM_CONV_OLD")
    var ts: seq[float64]
    for _ in 1 .. warmup:
      zeroGrad(params)
      let loss = sum(conv.forward(x))
      loss.backward()
      freeGraph(loss)
    for _ in 1 .. reps:
      zeroGrad(params)
      let t0 = epochTime()
      let loss = sum(conv.forward(x))
      loss.backward()
      ts.add (epochTime() - t0) * 1000.0
      freeGraph(loss)
    report(name, 8, reps, ts,
           3.0 * 2.0 * float64(8 * 32 * 32 * 64 * 32 * 9),
           "GFLOPS", chk)
  delEnv("TORCHNIM_CONV_OLD")

proc benchPoolEmb(reps: int) =
  let x = tensor(fillData(64 * 32 * 28 * 28, 1), @[64, 32, 28, 28],
                 true)
  for (name, f) in [
      ("maxpool_fwdbwd", proc(): Tensor[float32] = maxPool2d(x, 2)),
      ("avgpool_fwdbwd", proc(): Tensor[float32] = avgPool2d(x, 2))]:
    let y0 = f()
    let chk = checksum(y0)
    freeGraph(y0)
    var ts: seq[float64]
    for _ in 1 .. warmup:
      zeroGrad(@[x])
      let loss = sum(f())
      loss.backward()
      freeGraph(loss)
    for _ in 1 .. reps:
      zeroGrad(@[x])
      let t0 = epochTime()
      let loss = sum(f())
      loss.backward()
      ts.add (epochTime() - t0) * 1000.0
      freeGraph(loss)
    report(name, 64, reps, ts, float64(64 * 32 * 28 * 28 * 4 * 2),
           "GB/s", chk)
  let emb = Embedding[float32](
    weight: tensor(fillData(10000 * 256, 3), @[10000, 256], true))
  var idx = newSeq[int](8192)
  for i in 0 ..< idx.len: idx[i] = (i * 37) mod 10000
  let y0 = emb.forward(idx)
  let chk = checksum(y0)
  freeGraph(y0)
  # A/B: partição por faixa (padrão) x idx % nthreads (old)
  for (name, old) in [("embedding_fwdbwd", false),
                      ("embedding_fwdbwd_old", true)]:
    if old: putEnv("TORCHNIM_EMB_OLD", "1")
    else: delEnv("TORCHNIM_EMB_OLD")
    var ts: seq[float64]
    for _ in 1 .. warmup:
      zeroGrad(@[emb.weight])
      let loss = sum(emb.forward(idx))
      loss.backward()
      freeGraph(loss)
    for _ in 1 .. reps:
      zeroGrad(@[emb.weight])
      let t0 = epochTime()
      let loss = sum(emb.forward(idx))
      loss.backward()
      ts.add (epochTime() - t0) * 1000.0
      freeGraph(loss)
    report(name, 8192, reps, ts,
           float64(8192 * 256 * 4 * 2), "GB/s", chk)
  delEnv("TORCHNIM_EMB_OLD")

proc benchMisc(reps: int) =
  ## Transposta 4096x4096, soma 8M, dropout 8M fwd+bwd.
  let a = tensor(fillData(4096 * 4096, 1), @[4096, 4096], false)
  var ts: seq[float64]
  var chk = 0.0
  for _ in 1 .. warmup: chk = checksum(contiguous(a.t))
  for _ in 1 .. reps:
    let t0 = epochTime()
    let y = contiguous(a.t)
    ts.add (epochTime() - t0) * 1000.0
    chk = checksum(y)
  report("transpose_4096", 4096, reps, ts,
         float64(4096 * 4096 * 4 * 2), "GB/s", chk)
  let v = tensor(fillData(8_000_000, 1), @[8_000_000], false)
  ts = @[]
  for _ in 1 .. warmup: chk = float64(sum(v).item())
  for _ in 1 .. reps:
    let t0 = epochTime()
    let y = sum(v)
    ts.add (epochTime() - t0) * 1000.0
    chk = float64(y.item())
  report("sum_8m", 8_000_000, reps, ts, float64(8_000_000 * 4),
         "GB/s", chk)

proc benchDropout(reps: int) =
  let x = tensor(fillData(8_000_000, 1), @[8_000_000], true)
  var rng = initRand(42)
  var ts: seq[float64]
  var chk = 0.0
  for _ in 1 .. warmup:
    zeroGrad(@[x])
    let loss = sum(dropout(x, 0.5, rng))
    loss.backward()
    freeGraph(loss)
  for _ in 1 .. reps:
    zeroGrad(@[x])
    let t0 = epochTime()
    let loss = sum(dropout(x, 0.5, rng))
    loss.backward()
    ts.add (epochTime() - t0) * 1000.0
    freeGraph(loss)
  report("dropout_fwdbwd", 8_000_000, reps, ts,
         float64(8_000_000 * 4 * 3), "GB/s", chk)

proc benchReduce(reps: int) =
  let a = tensor(fillData(4096 * 1024, 1), @[4096, 1024], false)
  for (name, f) in [
      ("mean_last", proc(): Tensor[float32] = mean(a, dim = -1)),
      ("sum_last", proc(): Tensor[float32] = sum(a, dim = -1)),
      ("max_last", proc(): Tensor[float32] = max(a, dim = -1)),
      ("mean_first", proc(): Tensor[float32] = mean(a, dim = 0))]:
    var ts: seq[float64]
    var chk = 0.0
    for _ in 1 .. warmup: chk = checksum(f())
    for _ in 1 .. reps:
      let t0 = epochTime()
      let y = f()
      ts.add (epochTime() - t0) * 1000.0
      chk = checksum(y)
    report(name, 4096, reps, ts, float64(4096 * 1024 * 4),
           "GB/s", chk)

proc benchCat(reps: int) =
  let a = tensor(fillData(4096 * 512, 1), @[4096, 512], true)
  let b = tensor(fillData(4096 * 512, 2), @[4096, 512], true)
  for (name, dim) in [("cat_dim0", 0), ("cat_dim1", 1)]:
    var ts: seq[float64]
    var chk = 0.0
    for _ in 1 .. warmup:
      zeroGrad(@[a, b])
      let loss = sum(cat(@[a, b], dim = dim))
      loss.backward()
      freeGraph(loss)
    for _ in 1 .. reps:
      zeroGrad(@[a, b])
      let t0 = epochTime()
      let loss = sum(cat(@[a, b], dim = dim))
      loss.backward()
      ts.add (epochTime() - t0) * 1000.0
      freeGraph(loss)
    report(name, 4096, reps, ts, float64(4096 * 1024 * 4 * 2),
           "GB/s", chk)

when isMainModule:
  echo &"torchnim bench CPU f32 (quick={quick}, warmup={warmup}, " &
       &"OMP_NUM_THREADS={getEnv(\"OMP_NUM_THREADS\", \"(padrao)\")})"
  benchMatmul(512, repsFor(15))
  benchMatmul(1024, repsFor(7))
  benchElementwise(8_000_000, repsFor(7))
  benchBinaryAB(8_000_000, repsFor(15))
  benchMlp(repsFor(15))
  benchBit(repsFor(15))
  benchNorm(repsFor(15))
  benchConv(repsFor(7))
  benchPoolEmb(repsFor(15))
  benchMisc(repsFor(15))
  benchDropout(repsFor(15))
  benchReduce(repsFor(15))
  benchCat(repsFor(15))
