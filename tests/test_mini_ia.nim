## Teste da mini IA do torchnim: empacotamento ternario, limites
## do ajuste e aprendizado. Nao toca nos kernels: so o modulo novo.
import std/[unittest, os, strutils]
import ../src/torchnim/mini_ia

suite "mini IA torchnim":
  test "empacotamento 5 pesos por byte, ida e volta exata":
    var pesos: seq[int]
    for i in 0 ..< 406: pesos.add((i mod 3) - 1)
    let bytes = empacotarTernario(pesos)
    check bytes.len == 82
    check desempacotarTernario(bytes, 406) == pesos

  test "matriz pequena: caminho simples, 1 thread":
    let ajuste = ajustar(FormaMatmul(m: 8, k: 8, n: 8, lote: 1,
      contiguo: true, bytesElemento: 4, nucleos: 8))
    check ajuste.caminho == cmSimples
    check ajuste.threads == 1

  test "matriz grande contigua: GEMM em blocos dentro do limite":
    let ajuste = ajustar(FormaMatmul(m: 1024, k: 1024, n: 1024,
      lote: 1, contiguo: true, bytesElemento: 4, nucleos: 8))
    check ajuste.caminho == cmGemmBlocos
    check ajuste.threads >= 1 and ajuste.threads <= 8
    check ajuste.blocoLinhas >= 16 and ajuste.blocoLinhas <= 512

  test "limites nunca estouram, mesmo com forma extrema":
    let ajuste = ajustar(FormaMatmul(m: 100000, k: 100000,
      n: 100000, lote: 10000, contiguo: false, bytesElemento: 8,
      nucleos: 256))
    check ajuste.threads <= 16
    check ajuste.blocoLinhas <= 512
    check ajuste.confianca > 0.0 and ajuste.confianca <= 1.0

  test "aprender mantem peso ternario":
    var ia = miniIaPadrao()
    let forma = FormaMatmul(m: 512, k: 512, n: 512, lote: 1,
      contiguo: true, bytesElemento: 4, nucleos: 8)
    for _ in 1 .. 3:
      ia.aprender(forma, cmGemmBlocos, true)
    for s in 0 ..< 3:
      for i in 0 ..< 6:
        check ia.pesos[s][i] in [-1, 0, 1]
    check ajustar(ia, forma).caminho == cmGemmBlocos
  test "log persistente: aprender grava, nova instancia retoma":
    let caminho = getTempDir() / "mini-ia-log-torchnim.log"
    if fileExists(caminho): removeFile(caminho)
    var ia = miniIaComLog(caminho)  # ausente: iniciais, sem crash
    check ia.pesos == miniIaPadrao().pesos
    let medidas = FormaMatmul(m: 512, k: 512, n: 512, lote: 1, contiguo: true, bytesElemento: 4, nucleos: 8)
    for _ in 1 .. 3:
      ia.aprender(medidas, cmGemmBlocos, true)
    check fileExists(caminho)
    let conteudo = readFile(caminho)
    check "ts=" in conteudo
    check "entradas=" in conteudo
    check "ajuste=" in conteudo
    check "resultado=bom" in conteudo
    check "pesos=" in conteudo
    var retomada = miniIaComLog(caminho)
    check retomada.pesos == ia.pesos
    check $ajustar(retomada, medidas) == $ajustar(ia, medidas)
    writeFile(caminho, "lixo sem pesos validos\\n")
    var corrompida = miniIaComLog(caminho)
    check corrompida.pesos == miniIaPadrao().pesos
    zerarLog(caminho)
    check not fileExists(caminho)
