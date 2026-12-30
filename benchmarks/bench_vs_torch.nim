## Bench torchnim para comparação com PyTorch na MESMA máquina e
## sessão (lote Kaggle): wall por repetição, mediana + mínimo,
## warmup 3. Protocolo espelhado no script Python do lote:
## mesmas formas, dtype float32, reps e threads (OMP_NUM_THREADS).
## Saída: linhas "RESULT nome mediana_ms min_ms checksum".
import std/[algorithm, os, random, strformat, strutils]
import ../src/torchnim
import ../src/torchnim/tensor as tnst
import ../src/torchnim/nn
import ../src/torchnim/optim

type Timespec = object
  tv_sec: clong
  tv_nsec: clong
proc clock_gettime(clk: cint, ts: ptr Timespec): cint
  {.importc, header: "<time.h>".}
proc nowWall(): float64 =
  var ts: Timespec
  discard clock_gettime(1, addr ts)
  float64(ts.tv_sec) + float64(ts.tv_nsec) * 1e-9

proc bench(label: string, reps: int, body: proc (): float64) =
  var cs = 0.0
  for _ in 1 .. 3: cs = body()
  var times: seq[float64]
  for _ in 1 .. reps:
    let t0 = nowWall()
    cs = body()
    times.add (nowWall() - t0) * 1000.0
  times.sort()
  let med = times[times.len div 2]
  echo &"RESULT {label} {med:.3f} {times[0]:.3f} {cs:.6f}"

let mode = if paramCount() >= 1: paramStr(1) else: "all"
var rng = initRand(42)

if mode == "all" or mode == "matmul":
  let a512 = randn[float32](@[512, 512], rng, 0.1, false)
  let b512 = randn[float32](@[512, 512], rng, 0.1, false)
  bench("matmul_512", 30, proc (): float64 =
    float64(matmul(a512, b512).getFlat(7)))
  let a1024 = randn[float32](@[1024, 1024], rng, 0.1, false)
  let b1024 = randn[float32](@[1024, 1024], rng, 0.1, false)
  bench("matmul_1024", 15, proc (): float64 =
    float64(matmul(a1024, b1024).getFlat(7)))

if mode == "all":
  const N = 8_388_608
  let a = randn[float32](@[N], rng, 0.5, false)
  let b = randn[float32](@[N], rng, 0.5, false)
  let c = randn[float32](@[N], rng, 0.5, false)
  bench("add_8m", 20, proc (): float64 =
    float64((a + b).getFlat(7)))
  bench("mul_add_eager_8m", 20, proc (): float64 =
    float64((a * b + c).getFlat(7)))
  bench("mul_add_fused_8m", 20, proc (): float64 =
    float64(fused3(a, b, c, x * y + z).getFlat(7)))
  bench("relu_add_eager_8m", 20, proc (): float64 =
    float64(relu(a + b).getFlat(7)))
  bench("relu_add_fused_8m", 20, proc (): float64 =
    float64(fused2(a, b, max(x + y, 0'f32)).getFlat(7)))
  bench("silu_8m", 20, proc (): float64 =
    float64(silu(a).getFlat(7)))
  bench("tanh_8m", 20, proc (): float64 =
    float64(tanh(a).getFlat(7)))

  let x = randn[float32](@[4096, 1024], rng, 1.0, true)
  let ln = initLayerNorm[float32](1024)
  bench("ln_fwd_bwd", 10, proc (): float64 =
    tnst.zeroGrad([x, ln.weight, ln.bias])
    let y = ln.forward(x)
    sum(y).backward()
    float64(y.getFlat(0)) + float64(x.grad[0]))
  let rms = initRMSNorm[float32](1024)
  bench("rms_fwd_bwd", 10, proc (): float64 =
    tnst.zeroGrad([x, rms.weight])
    let y = rms.forward(x)
    sum(y).backward()
    float64(y.getFlat(0)) + float64(x.grad[0]))

  # MLP 784->128->10, batch 64: fwd+bwd+AdamW (step de treino)
  let fc1 = initLinear[float32](784, 128, rng)
  let fc2 = initLinear[float32](128, 10, rng)
  let xb = randn[float32](@[64, 784], rng, 1.0, false)
  var targets = newSeq[int](64)
  for i in 0 ..< 64: targets[i] = i mod 10
  var opt = initAdamW[float32](
    [fc1.weight, fc1.bias, fc2.weight, fc2.bias], lr = 1e-3)
  bench("mlp_step", 30, proc (): float64 =
    opt.zeroGrad()
    let h = relu(fc1.forward(xb))
    let logits = fc2.forward(h)
    let loss = crossEntropyLoss(logits, targets)
    loss.backward()
    opt.step()
    float64(loss.getFlat(0)))

  let p = randn[float32](@[4_194_304], rng, 0.5, true)
  zeroGrad([p])  # grad preguiçoso: materializa antes de escrever
  for i in 0 ..< p.numel: p.grad[i] = 0.001'f32
  var adam = initAdamW[float32]([p], lr = 1e-3)
  bench("adamw_4m", 20, proc (): float64 =
    adam.step()
    float64(p.getFlat(4242)))
