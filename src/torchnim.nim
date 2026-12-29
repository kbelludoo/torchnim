## torchnim — núcleo tipo PyTorch em Nim puro.
## `import torchnim` traz tudo: tensor/autograd, nn, otimizadores,
## DataLoader, serialização de pesos, o GPT (transformer) e o backend
## CUDA v1 (`t.cuda()`, kernels em torchnim/kernels.cu).
## Módulos também podem ser importados direto: `import torchnim/nn`.
import ./torchnim/[tensor, nn, optim, dataset, serialize, safetensors,
                   transformer, mega, onnx]
import ./torchnim/cuda
export tensor, nn, optim, dataset, serialize, safetensors, transformer, mega, onnx
export cuda.cudaAvailable
