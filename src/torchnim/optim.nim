## torchnim/optim — SGD (com momentum) e Adam/AdamW, como torch.optim.
## Adam/AdamW rodam na GPU quando o parâmetro está na GPU (estado m/v
## mora na GPU, gradiente lido direto do gradDev). O SGD com momentum
## ainda é CPU; na GPU use `sgdStep` (sem momentum) ou AdamW.
import std/math
import ./tensor
import ./cuda as cudabackend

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
    mDev, vDev: seq[ptr float32]  ## estado na GPU (nil até o 1º step)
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
    let data = p.dataPtr
    let grad = p.gradPtr
    let vel = cast[ptr UncheckedArray[T]](addr opt.velocity[pi][0])
    for i in 0 ..< p.numel:
      var g = grad[i]
      if opt.weightDecay != 0.0:
        g += T(opt.weightDecay) * data[i]
      if opt.momentum != 0.0:
        vel[i] = T(opt.momentum) * vel[i] + g
        g = vel[i]
      data[i] -= T(opt.lr) * g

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
      when T is float32:
        if opt.mDev[pi] == nil:
          opt.mDev[pi] = cudabackend.devAlloc(p.numel)
          cudabackend.devZero(opt.mDev[pi], p.numel)
          opt.vDev[pi] = cudabackend.devAlloc(p.numel)
          cudabackend.devZero(opt.vDev[pi], p.numel)
        cudabackend.tnCudaAdam(
          cast[ptr float32](p.dataPtrCuda), p.gradDevPtr,
          opt.mDev[pi], opt.vDev[pi], p.numel.cint,
          float32(opt.lr), float32(opt.beta1), float32(opt.beta2),
          float32(opt.eps), float32(opt.weightDecay),
          float32(biasCorr1), float32(biasCorr2),
          opt.adamw.cint)
        continue
      else:
        doAssert false, "Adam CUDA é só float32"
    let data = p.dataPtr
    let grad = p.gradPtr
    let m = cast[ptr UncheckedArray[T]](addr opt.m[pi][0])
    let v = cast[ptr UncheckedArray[T]](addr opt.v[pi][0])
    for i in 0 ..< p.numel:
      if opt.adamw and opt.weightDecay != 0.0:
        data[i] -= T(opt.lr * opt.weightDecay) * data[i]
      var g = float64(grad[i])
      if not opt.adamw and opt.weightDecay != 0.0:
        g += opt.weightDecay * float64(data[i])
      m[i] = T(opt.beta1 * float64(m[i]) + (1.0 - opt.beta1) * g)
      v[i] = T(opt.beta2 * float64(v[i]) + (1.0 - opt.beta2) * g * g)
      let mHat = float64(m[i]) / biasCorr1
      let vHat = float64(v[i]) / biasCorr2
      data[i] -= T(opt.lr * mHat / (sqrt(vHat) + opt.eps))

proc zeroGrad*[T](opt: Adam[T]) = zeroGrad(opt.params)
