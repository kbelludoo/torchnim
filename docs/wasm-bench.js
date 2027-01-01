// Camada linear ternaria em miniatura WASM do torchnim: nucleo em Nim
// puro (fonte/wasm.nim) compilado Nim -> C -> wasm32 -msimd128
// (660 bytes, embutido em base64 porque o Pages deste repo publica
// a pasta docs/ direto). Reserva (fallback): o mesmo algoritmo em JS,
// mesmo checksum. Camada sintetica de 128 entradas x 32 saidas com
// pesos ternarios -1/0/+1; nao e o runtime do torchnim nem treino real.
(function () {
  var B64 = "AGFzbQEAAAABCQJgAX8Bf2AAAAMDAgABBQMBAAEHGwIGbWVtb3J5AgAOYmVuY2hfdGVybmFyaW8AAAqYAgKSAgMIfwF+AX8CQCAAQQFODQBBAA8LQQAhAUEAIQICQANAIAJBAWoiAkGx893xeWxBufPd8XlzIQNBACEEA0AgBEEBaiIEQQNwIQVBACEGQYABIQcgAyEIA0AgBUF/aqwgCEENdCAIcyIIQRF2IAhzIghBBXQgCHMiCEEYdkGAf2qsfiIJQiCIpyAJpyIKQR91Rw0DIApBAEggBiAKaiIKIAZIRw0DIAVBAWoiBiAFSA0DQQAgBiAGQQNGGyEFIAohBiAHQX9qIgcNAAsgCkGAgAFqIgUgCkgNAiAFQbHz3fF5bCABaiIFQQd0IAVzIQEgBEEgRw0ACyACIABHDQALIAFB/////wdxDwsQgYCAgABBAAsCAAsANARuYW1lAAsKYmVuY2gud2FzbQEgAgAOYmVuY2hfdGVybmFyaW8BDXJhaXNlT3ZlcmZsb3cAZwlwcm9kdWNlcnMBDHByb2Nlc3NlZC1ieQEMVWJ1bnR1IGNsYW5nQDIzLjEuOCAoKysyMDI2MTIwMTA3NDAyNSswN2QxZWVkNzgzZjMtMX5leHAxfjIwMjYxMjAxMTk0MDM2LjEwNCkAnQEPdGFyZ2V0X2ZlYXR1cmVzCSsLYnVsay1tZW1vcnkrD2J1bGstbWVtb3J5LW9wdCsWY2FsbC1pbmRpcmVjdC1vdmVybG9uZysKbXVsdGl2YWx1ZSsPbXV0YWJsZS1nbG9iYWxzKxNub250cmFwcGluZy1mcHRvaW50Kw9yZWZlcmVuY2UtdHlwZXMrCHNpZ24tZXh0KwdzaW1kMTI4";
  var RODADAS = 2000; // camadas sinteticas por lado
  function benchJs(rodadas) {
    var soma = 0;
    for (var r = 0; r < rodadas; r++) {
      for (var saida = 0; saida < 32; saida++) {
        var x = (0x9E3779B9 ^ Math.imul(r + 1, 2654435761)) >>> 0;
        var nota = 0;
        var ciclo = (saida + 1) % 3;
        for (var j = 0; j < 128; j++) {
          x ^= x << 13; x >>>= 0; x ^= x >>> 17; x ^= x << 5; x >>>= 0;
          var ativacao = (x >>> 24) - 128;
          nota += (ciclo - 1) * ativacao;
          ciclo++;
          if (ciclo === 3) ciclo = 0;
        }
        soma = (soma + Math.imul(nota + 16384, 2654435761)) >>> 0;
        soma = (soma ^ (soma << 7)) >>> 0;
      }
    }
    return soma & 0x7FFFFFFF;
  }
  function fmt(n, casas) { return n.toFixed(casas).replace(".", ","); }
  async function rodar() {
    var saida = document.getElementById("wasm-resultado");
    var botao = document.getElementById("wasm-rodar");
    botao.disabled = true; saida.textContent = "Medindo no seu navegador...";
    await new Promise(function (res) { setTimeout(res, 30); });
    var linhas = [], somaW = null;
    try {
      var bytes = Uint8Array.from(atob(B64), function (c) { return c.charCodeAt(0); });
      var inst = (await WebAssembly.instantiate(bytes, {})).instance;
      var f = inst.exports.bench_ternario;
      f(10); // aquece
      var t0 = performance.now(); somaW = f(RODADAS); var msW = performance.now() - t0;
      linhas.push("WASM (Nim): " + fmt(msW, 1) + " ms · " + fmt(RODADAS * 32 * 128 / (msW / 1000) / 1000000, 1) + " milhões de peso×ativação/s · checksum " + somaW);
    } catch (e) {
      linhas.push("WASM indisponível neste navegador — usando só a reserva JS.");
    }
    benchJs(10);
    var t1 = performance.now(); var somaJ = benchJs(RODADAS); var msJ = performance.now() - t1;
    linhas.push("Reserva JS: " + fmt(msJ, 1) + " ms · " + fmt(RODADAS * 32 * 128 / (msJ / 1000) / 1000000, 1) + " milhões de peso×ativação/s · checksum " + somaJ);
    if (somaW !== null) linhas.push(somaW === somaJ ? "Checksums iguais: WASM e JS calcularam a mesma coisa." : "ATENÇÃO: checksums diferentes!");
    linhas.push("Escala de brinquedo: camada sintética 128×32, pesos ternários -1/0/+1, ativações geradas na hora. Não é o runtime do torchnim nem treino real.");
    saida.textContent = linhas.join("\n");
    botao.disabled = false;
  }
  var botao = document.getElementById("wasm-rodar");
  if (botao) botao.addEventListener("click", rodar);
})();
