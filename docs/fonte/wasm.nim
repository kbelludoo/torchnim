# Camada linear ternaria em miniatura do site torchnim (Nim puro -> C ->
# wasm32 -msimd128). Cada rodada e uma camada SINTETICA: 128 ativacoes
# geradas por xorshift, 32 saidas, pesos ternarios (-1/0/+1) fixos em
# padrao deterministico, como os pesos ternarios do torchnim em escala
# de brinquedo. NAO e o runtime do torchnim, nao treina rede, nao usa
# dado real e nao mede GPU/Kaggle; o numero vale so para este nucleo
# no navegador do visitante.
# Sem alocacao, sem libc: standalone.
# Compilar:
#   nim c --cpu:wasm32 --os:standalone --cc:clang -d:release --mm:arc \
#     --threads:off --exceptions:goto --noMain:on --compileOnly \
#     --nimcache:nimcache wasm.nim
#   clang --target=wasm32 -O3 -msimd128 -nostdlib -I<nim>/lib \
#     -Wl,--no-entry -Wl,--export=bench_ternario -o bench.wasm nimcache/*.c
# O mesmo algoritmo roda em JS como reserva (fallback) na pagina;
# os dois tem que devolver o mesmo checksum.
proc benchTernario*(rodadas: cint): cint {.exportc: "bench_ternario".} =
  var soma: uint32 = 0
  var r: int32 = 0
  while r < rodadas:
    var saida = 0
    while saida < 32:
      # Ativacoes regeneradas por saida (sem alocacao nem array): a
      # mesma sequencia xorshift de 128 valores -128..127 em cada saida.
      var x: uint32 = 0x9E3779B9'u32 xor uint32(r + 1) * 2654435761'u32
      var nota: int32 = 0
      # Peso ternario em ciclo -1/0/+1 sem divisao no laco interno:
      # comeca deslocado pela saida e avanca um passo por entrada.
      var ciclo = (saida + 1) mod 3
      var j = 0
      while j < 128:
        x = x xor (x shl 13); x = x xor (x shr 17); x = x xor (x shl 5)
        let ativacao = int32(x shr 24) - 128
        nota += int32(ciclo - 1) * ativacao
        inc ciclo
        if ciclo == 3: ciclo = 0
        inc j
      soma += uint32(nota + 16384) * 2654435761'u32
      soma = soma xor (soma shl 7)
      inc saida
    inc r
  result = cint(soma and 0x7FFFFFFF'u32)
