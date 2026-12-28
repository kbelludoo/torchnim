# Contributing to torchnim

> Versão em português: [CONTRIBUTING.md](CONTRIBUTING.md)

Thanks for your interest. torchnim is a PyTorch-style core in **pure Nim**
(tensor, autograd, `nn`, transformer, CUDA backend), with no Python and no
libtorch. It is listed in the official Nimble package list:

```bash
nimble install torchnim
```

Contributions are welcome: bug fixes, new tests, examples, documentation
and small features with tests. This is a personal project with no support
team: issues and PRs are read when possible, **with no guaranteed response
time**. By contributing, you agree your code is licensed under the
project's MIT license (see [LICENSE](LICENSE)).

## Before you start

- Check the [issues](https://github.com/kbelludoo/torchnim/issues) to see
  if the topic already exists.
- For a large feature or an API change, open an issue before coding so the
  design can be aligned and no work is wasted.
- Good first tasks are listed in
  [docs/good-first-issues.md](docs/good-first-issues.md).

## Setup

Requirements: Nim >= 2.0 (developed and tested with Nim 2.4.4). No
dependencies beyond the Nim stdlib on CPU. GPU/CUDA is only needed for the
CUDA tests and examples, which skip cleanly without a GPU.

```bash
git clone https://github.com/kbelludoo/torchnim.git
cd torchnim
```

## Running the tests

CPU suite (31 tests: 15 + 11 + 5):

```bash
nim c -r -d:release --mm:orc --path:src tests/test_torchnim.nim
nim c -r -d:release --mm:orc --path:src tests/test_nn.nim
nim c -r -d:release --mm:orc --path:src tests/test_transformer.nim
```

Quick example:

```bash
nim c -r -d:release --mm:orc --path:src examples/xor.nim
```

CUDA tests (`tests/test_cuda.nim`, `tests/test_gpt_cuda.nim`,
`tests/test_mega_cuda.nim`) need the kernels built with `nvcc`; see the
[README](README.md#backend-cuda--bitlinear-158-bit--gpt-na-gpu) for the
steps. Without a GPU they skip cleanly with exit 0.

## Code rules

- **Pure Nim.** No new Python in the repository; not depending on it is
  the point of the project.
- **No new dependencies** without discussing in an issue first. CPU code
  uses only the Nim stdlib today.
- **Tests included.** A new feature or bug fix comes with a test that
  fails before and passes after. For a new op with gradients, include a
  gradcheck (analytic vs numeric) following the existing tests.
- **Honest numbers.** Any benchmark or accuracy claim in a PR must state
  machine, dataset, size and the exact command. Numbers without a stated
  perimeter do not land.
- **Declared limitations.** If something only works on CPU, only float32
  or only with contiguous shapes, say so in code/README instead of letting
  users find out from an error.
- Style: follow the surrounding code (English API names, short comments
  explaining why, not the obvious).

## Opening an issue

Use the repository issue templates. For a bug, the minimum that helps:

- torchnim and Nim versions (`nim --version`), operating system;
- minimal Nim code that reproduces it;
- what you expected and what happened (full error, if any).

## Opening a PR

1. Fork and branch from `main`.
2. One topic per PR; small diffs review fast.
3. Run the full CPU suite and paste the result (counts) in the
   description.
4. Describe what changes, why, and what was left out.
5. If behavior or API changes, update the README in the same PR.

Review checks: tests passing, gradcheck for new gradients, no new
dependencies or Python, numbers with a stated perimeter, and declared
limitations. A PR that misses these gets change requests, no drama.

## What not to promise

torchnim is not a full PyTorch clone and does not aim to be: it is the
core most usage touches, growing in testable phases (see the phase table
in the [README](README.md)). Proposals outside that direction may be
declined even when well made; that is why large work starts with an issue.
