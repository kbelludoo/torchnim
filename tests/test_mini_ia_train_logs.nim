## Synthetic fixtures test the trainer, not the quality of a deployed AI.
import std/[os, json, strutils, tempfiles, unittest, math]
import ../tools/mini_ia_train_logs

proc mockLog(n: int, reverseHoldout = false, singleAction = false,
             sameTimestamp = false): string =
  for i in 0..<n:
    let a = if singleAction: 0 else: i mod 2
    let high = (i div 2) mod 2 == 1
    let x = if high: "1.0" else: "0.0"
    var good = if a == 0: high else: not high
    if reverseHoldout and i >= n*4 div 5: good = not good
    let label = if good: "bom" else: "ruim"
    let ts = if sameTimestamp: 1 else: i+1
    result.add("ts=" & $ts & " entradas=" & x & ",0.5 ajuste=" &
      $a & " resultado=" & label & " pesos=28\n")

suite "Offline mini IA log trainer":
  let tmp = createTempDir("mini-trainer-", "")
  let path = tmp / "events.log"
  let actions = @["0","1"]

  test "deterministic chronological holdout and ternary candidate":
    writeFile(path, mockLog(240))
    let data = parseDataset(path, 2, actions)
    check data.rows.len == 240
    check data.rejected == 0
    let r = fitReport(data, "test_fixture", 2, actions)
    check r["eligible_candidate"].getBool()
    check not r["deployment_approved"].getBool()
    check r["train_rows"].getInt() == 192
    check r["holdout_rows"].getInt() == 48
    check r["holdout_start_ts"].getInt() == 193
    check r["model"]["weights"][0][0].getInt() == 1
    check r["model"]["weights"][1][0].getInt() == -1
    for w in r["model"]["weights"]:
      for x in w: check x.getInt() in -1..1
    check r["model"]["packed_weights_hex_base3"].getStr().len == 2
    check $r == $fitReport(data, "test_fixture", 2, actions)
    for m in r["metrics"]:
      check m["candidate_logloss"].getFloat() < m["baseline_logloss"].getFloat()
      check m["candidate_brier"].getFloat() < m["baseline_brier"].getFloat()

  test "heldout reversal must not export model":
    writeFile(path, mockLog(240, reverseHoldout=true))
    let r = fitReport(parseDataset(path,2,actions),"test_fixture",2,actions)
    check not r["eligible_candidate"].getBool()
    check r["reason"].getStr() == "no_validated_improvement"
    check r["model"].kind == JNull

  test "missing action coverage blocks candidate":
    writeFile(path, mockLog(240, singleAction=true))
    let r = fitReport(parseDataset(path,2,actions),"test_fixture",2,actions)
    check r["reason"].getStr() == "insufficient_per_action_coverage"
    check r["model"].kind == JNull

  test "same timestamp cannot leak into holdout":
    writeFile(path, mockLog(240, sameTimestamp=true))
    let r = fitReport(parseDataset(path,2,actions),"test_fixture",2,actions)
    check r["reason"].getStr() == "no_chronological_holdout"

  test "observation-only JSONL cannot provide reward":
    writeFile(path, """{"event":"parse","suggestion_applied":false,"trained":false}""" & "\n")
    let data = parseDataset(path,2,actions)
    check data.observations == 1
    check data.rows.len == 0
    check fitReport(data,"test_fixture",2,actions)["reason"].getStr() == "insufficient_labeled_data"

  test "invalid labels, weights, nonfinite values and mixed schema reject export":
    writeFile(path, mockLog(240) &
      "ts=241 entradas=nan,0.5 ajuste=0 resultado=bom pesos=28\n" &
      "ts=242 entradas=1,0.5 ajuste=2 resultado=bom pesos=28\n" &
      "ts=243 entradas=1,0.5 ajuste=0 resultado=bom pesos=FF\n" &
      "ts=244 entradas=1,0.5 ajuste=0 resultado=unknown pesos=28\n")
    let data = parseDataset(path,2,actions)
    check data.rejected == 4
    check fitReport(data,"test_fixture",2,actions)["reason"].getStr() == "invalid_labeled_rows"

  test "out-of-order timestamps cannot enter split":
    writeFile(path, mockLog(40) & "ts=1 entradas=1,0.5 ajuste=0 resultado=bom pesos=28\n")
    expect IOError:
      discard parseDataset(path,2,actions)

  test "exact packed ternary format":
    let n = Neuron(w: @[-1,0,1,-1,1], bias: 0.0)
    check packedHex(@[n]) == toHex(0+3+18+0+162,2)
  test "direct dataset rejects invalid action and feature shape":
    writeFile(path, mockLog(240))
    for brokenAction in [-1, actions.len, high(int)]:
      var d = parseDataset(path, 2, actions)
      d.rows[35].action = brokenAction
      let r = fitReport(d, "test_fixture", 2, actions)
      check r["reason"].getStr() == "invalid_labeled_rows"
      check not r["eligible_candidate"].getBool()
      check r["model"].kind == JNull
    for width in [0, 1, 3]:
      var d = parseDataset(path, 2, actions)
      d.rows[35].x.setLen(width)
      let r = fitReport(d, "test_fixture", 2, actions)
      check r["reason"].getStr() == "invalid_labeled_rows"
      check r["model"].kind == JNull

  test "direct dataset rejects nonfinite and out-of-range features":
    writeFile(path, mockLog(240))
    for invalid in [NaN, Inf, NegInf, -0.01, 1.01]:
      var d = parseDataset(path, 2, actions)
      d.rows[35].x[0] = invalid
      let r = fitReport(d, "test_fixture", 2, actions)
      check r["reason"].getStr() == "invalid_labeled_rows"
      check r["model"].kind == JNull

  test "direct dataset rejects negative and unordered timestamps":
    writeFile(path, mockLog(240))
    for brokenTime in [-1'i64, 1'i64]:
      var d = parseDataset(path, 2, actions)
      d.rows[192].ts = brokenTime
      let r = fitReport(d, "test_fixture", 2, actions)
      check r["reason"].getStr() == "invalid_labeled_rows"
      check r["model"].kind == JNull

  test "direct dataset refuses invalid configuration":
    writeFile(path, mockLog(240))
    let d = parseDataset(path, 2, actions)
    for features in [0, 17]:
      expect ValueError:
        discard fitReport(d, "test_fixture", features, actions)
    for badNames in [@["0", "0"], newSeq[string](),
                     @["0", "bad action"]]:
      expect ValueError:
        discard fitReport(d, "test_fixture", 2, badNames)

  test "direct dataset refuses impossible metadata and excess rows":
    for d in [Dataset(rejected: -1), Dataset(observations: -1),
              Dataset(rows: newSeq[Sample](50_001))]:
      let r = fitReport(d, "test_fixture", 2, actions)
      check r["reason"].getStr() == "invalid_dataset_metadata"
      check r["model"].kind == JNull

  removeDir(tmp)
