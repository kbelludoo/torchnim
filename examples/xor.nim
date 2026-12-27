## O mesmo treino que em PyTorch seria:
##   model = nn.Sequential(nn.Linear(2,8), nn.Tanh(), nn.Linear(8,1), nn.Sigmoid())
##   loss = F.mse_loss(model(x), y); loss.backward(); optimizer.step()
import std/[random, strformat, times]
import ../src/torchnim

var rng = initRand(7)
let x = tensor(@[@[0.0, 0.0], @[0.0, 1.0], @[1.0, 0.0], @[1.0, 1.0]])
let y = tensor(@[@[0.0], @[1.0], @[1.0], @[0.0]])
let l1 = linear(2, 8, rng)
let l2 = linear(8, 1, rng)
let params = l1.parameters & l2.parameters

proc forward(x: Tensor): Tensor = sigmoid(l2.forward(tanh(l1.forward(x))))

let t0 = cpuTime()
for epoch in 1 .. 3000:
  zeroGrad(params)
  let loss = mseLoss(forward(x), y)
  if epoch == 1 or epoch mod 500 == 0:
    echo &"epoch {epoch:4}  loss {loss.item:.6f}"
  loss.backward()
  sgdStep(params, 0.5)
echo &"3000 epochs em {(cpuTime() - t0) * 1000:.1f} ms"
echo "predições: ", forward(x)
echo "esperado : ", y
