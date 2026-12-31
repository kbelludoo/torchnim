#!/usr/bin/env python3
"""Monta o runner de arquivo unico p/ o kernel Kaggle (sem dataset).

Embute em runner_bench_pytorch.py:
  - tarball gzip+base64 da fonte atual do torchnim (src/ + .nimble);
  - fonte de bench_torchnim.nim.
Gera runner_bench_pytorch_embutido.py ao lado (ou -o CAMINHO).
Nao sobrescreve arquivo existente sem --force; nao apaga nada.

Uso (na raiz do repo ou em qualquer lugar):
  python3 colab/bench-pytorch/montar_runner.py
Depois o pai sobe SO o arquivo embutido como script do kernel, no
lote unico com as outras provas. Rodar o embutido localmente tambem
funciona (extrai p/ /tmp/bench-pytorch e compila de la).
"""
import argparse
import base64
import hashlib
import io
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def make_tarball():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        tf.add(REPO / "src", arcname="src")
        nimble = REPO / "torchnim.nimble"
        if nimble.exists():
            tf.add(nimble, arcname="torchnim.nimble")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--output",
                    default=str(HERE / "runner_bench_pytorch_embutido.py"))
    ap.add_argument("--force", action="store_true",
                    help="sobrescrever o arquivo de saida se ja existir")
    args = ap.parse_args()

    runner = (HERE / "runner_bench_pytorch.py").read_text()
    bench = (HERE / "bench_torchnim.nim").read_text()
    for marker in ('TORCHNIM_TARBALL_B64 = ""', 'BENCH_NIM_SRC = ""'):
        if marker not in runner:
            print(f"ERRO: marcador nao encontrado no runner: {marker}",
                  file=sys.stderr)
            return 1
    if not (REPO / "src/torchnim.nim").exists():
        print(f"ERRO: fonte do torchnim nao achada em {REPO}/src",
              file=sys.stderr)
        return 1

    tarball = make_tarball()
    b64 = base64.b64encode(tarball).decode()
    out_text = runner.replace(
        'TORCHNIM_TARBALL_B64 = ""',
        f"TORCHNIM_TARBALL_B64 = {b64!r}", 1).replace(
        'BENCH_NIM_SRC = ""',
        f"BENCH_NIM_SRC = {bench!r}", 1)

    out = Path(args.output)
    if out.exists() and not args.force:
        print(f"ERRO: {out} ja existe (use --force p/ sobrescrever)",
              file=sys.stderr)
        return 1
    out.write_text(out_text)
    print(f"gerado: {out} ({out.stat().st_size} bytes)")
    print(f"tarball src/: {len(tarball)} bytes, "
          f"sha256:{hashlib.sha256(tarball).hexdigest()[:16]}")
    print(f"bench_torchnim.nim embutido: {len(bench)} bytes")
    print("proximo passo (pai): subir esse arquivo unico como script "
          "do kernel Kaggle no lote; ele imprime RESULT/tabela/"
          "SUMMARY_JSON e grava o resumo em /kaggle/working.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
