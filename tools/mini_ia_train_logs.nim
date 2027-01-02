## Offline trainer for one project's verified, labeled mini_ia.log.
## One ternary linear neuron per action predicts the observed reward.
## Never writes or deploys application weights/logs.
import std/[os, strutils, math, json, sets]

type
  Sample* = object
    ts*: int64
    x*: seq[float64]
    action*: int
    good*: bool
  Neuron* = object
    w*: seq[int]
    bias*: float64
  Score* = object
    loss*, brier*: float64
  Dataset* = object
    rows*: seq[Sample]
    rejected*: int
    observations*: int

const
  MaxBytes = 16 * 1024 * 1024
  MaxRows = 50_000
  MinTrain = 20
  MinHoldout = 8

proc validName(s: string): bool =
  s.len > 0 and s.len <= 80 and
    s.allCharsInSet({'a'..'z', 'A'..'Z', '0'..'9', '-', '_', '.'})

proc validateConfig(features: int, actions: seq[string]) =
  if features notin 1..16 or actions.len notin 1..16:
    raise newException(ValueError, "feature/action count outside 1..16")
  var names = initHashSet[string]()
  for action in actions:
    if not validName(action) or action in names:
      raise newException(ValueError, "invalid or duplicate action")
    names.incl(action)

proc validSample(row: Sample, features, actionCount: int): bool =
  if row.ts < 0 or row.action < 0 or row.action >= actionCount or
     row.x.len != features:
    return false
  for value in row.x:
    if value.classify in {fcNan, fcInf, fcNegInf} or value < 0 or value > 1:
      return false
  true

proc parseDataset*(path: string, features: int, actions: seq[string]): Dataset =
  validateConfig(features, actions)
  if getFileSize(path) > MaxBytes:
    raise newException(ValueError, "log exceeds 16 MiB; use an audited chronological segment")
  for line in lines(path):
    if line.strip().len == 0: continue
    if line.len > 4096:
      inc result.rejected
      continue
    if line.strip().startsWith("{"):
      # Observation-only JSONL (e.g. FastJSON/TorchNim) is not a reward.
      inc result.observations
      continue
    let parts = line.splitWhitespace()
    if parts.len != 5 or not parts[0].startsWith("ts=") or
       not parts[1].startsWith("entradas=") or not parts[2].startsWith("ajuste=") or
       not parts[3].startsWith("resultado=") or not parts[4].startsWith("pesos="):
      inc result.rejected
      continue
    try:
      let timestamp = parseBiggestInt(parts[0][3..^1])
      let values = parts[1][9..^1].split(',')
      let action = actions.find(parts[2][7..^1])
      let outcome = parts[3][10..^1]
      let encoded = parts[4][6..^1]
      if timestamp < 0 or values.len != features or action < 0 or
         outcome notin ["bom", "ruim"] or
         encoded.len != ((features * actions.len + 4) div 5) * 2 or
         not encoded.allCharsInSet(HexDigits):
        inc result.rejected
        continue
      var x: seq[float64]
      var valid = true
      for i in countup(0, encoded.len-2, 2):
        if parseHexInt(encoded[i..i+1]) > 242: valid = false
      for s in values:
        let v = parseFloat(s)
        if v.classify in {fcNan, fcInf, fcNegInf} or v < 0 or v > 1:
          valid = false
          break
        x.add(v)
      if not valid:
        inc result.rejected
        continue
      if result.rows.len > 0 and timestamp < result.rows[^1].ts:
        raise newException(IOError, "timestamps out of order; isolate one ordered log")
      if result.rows.len >= MaxRows:
        raise newException(IOError, "too many labeled rows; use an audited chronological segment")
      result.rows.add(Sample(ts: timestamp, x: x, action: action, good: outcome == "bom"))
    except ValueError:
      inc result.rejected

proc logit(n: Neuron, x: seq[float64]): float64 =
  result = n.bias
  for i, w in n.w:
    case w
    of -1: result -= x[i]
    of 1: result += x[i]
    else: discard

proc sigmoid(z: float64): float64 =
  if z >= 0: 1.0 / (1.0 + exp(-z))
  else: exp(z) / (1.0 + exp(z))

proc score*(n: Neuron, rows: seq[Sample]): Score =
  if rows.len == 0: raise newException(ValueError, "empty assessment")
  for r in rows:
    let z = logit(n, r.x)
    let y = if r.good: 1.0 else: 0.0
    result.loss += max(z, 0.0) - y*z + ln(1.0 + exp(-abs(z)))
    let p = sigmoid(z)
    result.brier += (p-y)*(p-y)
  result.loss /= rows.len.float
  result.brier /= rows.len.float

proc fitBias(n: var Neuron, rows: seq[Sample]) =
  # Monotone derivative of binary log-loss; fixed bisection bounds.
  var lo = -20.0
  var hi = 20.0
  for _ in 0..<32:
    n.bias = (lo+hi)*0.5
    var grad = 0.0
    for r in rows:
      grad += sigmoid(logit(n, r.x)) - (if r.good: 1.0 else: 0.0)
    if grad > 0: hi = n.bias
    else: lo = n.bias
  n.bias = (lo+hi)*0.5

proc baseline(rows: seq[Sample], features: int): Neuron =
  result.w = newSeq[int](features)
  result.fitBias(rows)

proc train*(rows: seq[Sample], features: int): Neuron =
  result = baseline(rows, features)
  # Coordinate descent directly over ternary weights; no post-training
  # rounding can silently change the evaluated candidate.
  for _ in 0..<8:
    var changed = false
    for i in 0..<features:
      var winner = result.w[i]
      var best = result.score(rows).loss
      let old = winner
      for candidate in [-1, 0, 1]:
        result.w[i] = candidate
        let loss = result.score(rows).loss
        if loss + 1e-12 < best:
          best = loss
          winner = candidate
      result.w[i] = winner
      if winner != old: changed = true
    result.fitBias(rows)
    if not changed: break

proc covers(rows: seq[Sample], minimum: int): bool =
  var good = 0
  for r in rows:
    if r.good: inc good
  rows.len >= minimum and good >= 2 and rows.len-good >= 2

proc packedHex*(model: seq[Neuron]): string =
  var all: seq[int]
  for n in model: all.add(n.w)
  var i = 0
  while i < all.len:
    var byteValue = 0
    var factor = 1
    for j in 0..<5:
      if i+j < all.len: byteValue += (all[i+j]+1)*factor
      factor *= 3
    result.add(toHex(byteValue, 2))
    i += 5

proc fitReport*(data: Dataset, project: string, features: int,
                actions: seq[string]): JsonNode =
  if not validName(project): raise newException(ValueError, "invalid project name")
  validateConfig(features, actions)
  result = %*{
    "schema": 1, "project": project, "features": features, "actions": actions,
    "labeled_rows": data.rows.len, "rejected_rows": data.rejected,
    "observation_only_rows": data.observations, "eligible_candidate": false,
    "deployment_approved": false, "model": newJNull()
  }
  if data.rejected < 0 or data.observations < 0 or data.rows.len > MaxRows:
    result["reason"] = %"invalid_dataset_metadata"
    return
  if data.rejected > 0:
    result["reason"] = %"invalid_labeled_rows"
    return
  # Dataset and Sample are public: callers may construct them without
  # parseDataset. Validate before indexing, splitting or fitting a model.
  for i, row in data.rows:
    if not validSample(row, features, actions.len) or
       (i > 0 and row.ts < data.rows[i-1].ts):
      result["reason"] = %"invalid_labeled_rows"
      return
  if data.rows.len < MinTrain + MinHoldout:
    result["reason"] = %"insufficient_labeled_data"
    return
  # Holdout is the latest ~20%; keep same-second records together.
  var split = data.rows.len * 4 div 5
  while split > 0 and data.rows[split-1].ts == data.rows[split].ts: dec split
  if split == 0:
    result["reason"] = %"no_chronological_holdout"
    return
  result["train_rows"] = %split
  result["holdout_rows"] = %(data.rows.len - split)
  result["holdout_start_ts"] = %data.rows[split].ts
  var trainRows = newSeq[seq[Sample]](actions.len)
  var testRows = newSeq[seq[Sample]](actions.len)
  for i,r in data.rows:
    if i < split: trainRows[r.action].add(r)
    else: testRows[r.action].add(r)
  var metrics = newJArray()
  var model: seq[Neuron]
  var eligible = true
  var coverage = true
  var improvement = 0.0
  for a, name in actions:
    let tr = trainRows[a]
    let te = testRows[a]
    if not covers(tr, MinTrain) or not covers(te, MinHoldout):
      coverage = false
      metrics.add(%*{"action": name, "train": tr.len, "holdout": te.len,
                     "coverage": false})
      continue
    let n = train(tr, features)
    let base = baseline(tr, features)
    let candidate = n.score(te)
    let reference = base.score(te)
    let better = candidate.loss <= reference.loss and candidate.brier <= reference.brier
    if not better: eligible = false
    improvement += (reference.loss - candidate.loss)*te.len.float
    metrics.add(%*{"action": name, "train": tr.len, "holdout": te.len,
      "coverage": true, "candidate_logloss": candidate.loss,
      "baseline_logloss": reference.loss, "candidate_brier": candidate.brier,
      "baseline_brier": reference.brier, "non_regression": better})
    model.add(n)
  result["metrics"] = metrics
  if not coverage:
    result["reason"] = %"insufficient_per_action_coverage"
    return
  if not eligible or improvement / (data.rows.len-split).float < 0.001:
    result["reason"] = %"no_validated_improvement"
    return
  var weights = newJArray()
  var biases = newJArray()
  for n in model:
    weights.add(%n.w)
    biases.add(%n.bias)
  result["eligible_candidate"] = %true
  result["reason"] = %"holdout_passed_candidate_only"
  result["model"] = %*{"architecture": "ternary_reward_per_action",
    "activation": "sigmoid", "weights": weights, "bias": biases,
    "packed_weights_hex_base3": packedHex(model)}

when isMainModule:
  if paramCount() != 6 or paramStr(6) != "--verified-labels":
    quit("usage: mini_ia_train_logs <project> <features> <actions_csv> <log> <new_report.json> --verified-labels", 2)
  try:
    let project = paramStr(1)
    let features = parseInt(paramStr(2))
    let actions = paramStr(3).split(',')
    let source = paramStr(4)
    let outPath = paramStr(5)
    if fileExists(outPath) or dirExists(outPath) or symlinkExists(outPath):
      quit("output already exists; choose a new candidate path", 2)
    let data = parseDataset(source, features, actions)
    let report = fitReport(data, project, features, actions)
    writeFile(outPath, pretty(report) & "\n")
    echo "labeled_rows=", report["labeled_rows"], " rejected=", report["rejected_rows"],
         " observation_only=", report["observation_only_rows"],
         " candidate=", report["eligible_candidate"], " reason=", report["reason"].getStr()
    quit(if report["eligible_candidate"].getBool(): 0 else: 3)
  except CatchableError:
    quit("training not completed: invalid input, log ordering, or I/O", 2)
