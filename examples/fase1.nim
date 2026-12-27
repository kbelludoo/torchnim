## Novidades da fase 1 em uso: broadcasting, views, matmul em lote,
## reduções, softmax e float32.
import std/[random, strformat]
import ../src/torchnim

# broadcasting: [3,1] + [4] -> [3,4], igual ao PyTorch
let col = tensor(@[@[1.0], @[2.0], @[3.0]])
let row = tensor(@[10.0, 20.0, 30.0, 40.0])
echo "broadcast [3,1]+[4]:\n", col + row

# view: transpose não copia, compartilha o storage
var a = tensor(@[@[1.0, 2.0], @[3.0, 4.0]])
let at = a.t
a.setFlat(1, 99.0)
echo &"transpose enxerga a mutação do pai: at[1,0] = {at[1, 0]}"

# matmul em lote com broadcast: [1,2,3] @ [4,3,2] -> [4,2,2]
var rng = initRand(1)
let x = randn[float64](@[1, 2, 3], rng)
let w = randn[float64](@[4, 3, 2], rng)
echo "matmul batched shape: ", matmul(x, w).shape

# softmax + redução, com gradiente
let logits = tensor(@[@[2.0, 1.0, 0.1], @[0.5, 2.5, 0.3]],
                    requiresGrad = true)
let probs = softmax(logits, dim = 1)
echo "softmax:\n", probs
sum(probs * tensor(@[@[1.0, 0.0, 0.0], @[0.0, 1.0, 0.0]])).backward()
echo "grad dos logits: ", logits.grad

# float32 e Linear aceitando entrada N-d: [5,7,2] -> [5,7,3]
let layer = initLinear[float32](2, 3, rng)
echo "Linear float32 N-d shape: ",
     layer.forward(randn[float32](@[5, 7, 2], rng)).shape
