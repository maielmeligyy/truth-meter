# Truth Meter

Can a linear classifier distinguish true from false statements on topics it
never trained on? This CPU experiment compares frozen representations with a
length control, shuffled training labels and, for chat models, the model's own
True/False answer. A predictive feature does not establish knowledge or intent.

## Recorded CPU runs

Open `index.html` to filter the held-out predictions, change thresholds or inspect calibration. The browser reads the recorded results locally. Training and inference run in Python.

| Frozen model | Selected layer | Correct out of 64 | Brier before / after calibration |
| --- | ---: | ---: | ---: |
| [Qwen2.5-0.5B-Instruct](experiments/qwen.json) | 13 | 53 | 0.146 / 0.136 |
| [DistilBERT SST-2](experiments/distilbert.json) | 3 | 33 | 0.384 / 0.275 |
| [DistilRoBERTa emotion](experiments/distilroberta.json) | 3 | 32 | 0.378 / 0.250 |

Qwen answered 50 of 64 directly. The probe gained five correct classifications and lost two. The paired 95% interval for the accuracy gap spans −1.6 to 12.5 percentage points (randomization p = 0.453). Model families, training objectives and readouts differ. This comparison cannot isolate any one cause of the score differences.

## Reproduce

Run from the repository root. In this workspace the shared environment and
weights live two levels above it. PowerShell commands follow.

```powershell
$py = "../../venv/Scripts/python.exe"
$env:HF_HOME = (Resolve-Path ../../truthmodels).Path
& $py -m pytest -q tests
& $py -m experiments.run_truth --encoder --offline --model distilbert-base-uncased-finetuned-sst-2-english --revision 714eb0fa89d2f80546fda750413ed43d93601a13 --out experiments/distilbert.json
& $py -m experiments.run_truth --encoder --offline --model j-hartmann/emotion-english-distilroberta-base --revision 0e1cd914e3d46199ed785853e12b57304e04178b --out experiments/distilroberta.json
```

For a fresh environment use Python 3.12 or 3.13, install with
`python -m pip install -r requirements.txt`, set `HF_HOME` to the desired cache
directory and substitute `python` for `& $py`. Omit `--offline` to fetch public
weights on the first run. Use torch >=2.6 for checkpoints in PyTorch binary
format. Tests run without model downloads.

For a causal chat model, run the following from the same directory.

```powershell
& $py -m experiments.run_truth --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --seed 0 --batch 4 --threads 3 --bootstrap 10000 --out experiments/qwen.json
```

Pin a model with `--revision <commit>` for subsequent runs. The JSON records the
resolved revision when available, package versions, seed, training curve,
fold choices, test predictions, per-topic scores and intervals. The default
output is `experiments/run.json`. Lower `--batch` if memory is limited.

## Protocol

* Each of 127 subjects has a true and a false statement. Most negatives swap
  values within a topic. Arithmetic uses a small nonzero offset and samples
  distinct unordered operand pairs. The seven training topics contribute 190
  rows. Authors, inventions, planets and years contribute 16 test rows each.
* The input is `Statement: {text}`. Depth 0 denotes the embedding output.
  Causal models use the last unpadded token. For the two encoder checkpoints
  we use the first token (CLS) and discard the original classification head.
  Encoders have no generative self-report, recorded as JSON null.
* A standard scaler and logistic regression (C=0.1) are refit inside every
  fold. The final depth maximizes mean accuracy across seven leave-one-topic-out
  folds, breaking ties toward the earliest depth. Only training scores appear
  in the layer curve. The final probe fits all training rows at that depth.
* To calibrate the probe, each training topic is scored by a probe whose depth
  was selected by an **inner** topic split on the other six. A regularized
  sigmoid (C=1) learns from the pooled out-of-fold margins. For chat models a
  separate sigmoid learns from the frozen model's training answers. No test
  labels enter either fit. A negative slope can reverse a ranking.
* The raw chat score is the True minus False next-token logit after a one-word
  question using the model's chat template. The sigmoid of this margin is
  conditional on just those two choices. They must be distinct single tokens.
  Prompt wording, spacing and other possible completions can change the result.
* Raw accuracy uses positive margins for true and assigns ties to false.
  Compare raw and calibrated Brier score, log loss, AUROC and five-bin
  expected calibration error (ECE). Bin indices 0–4 partition P(true) into
  equal widths, including 1 in bin 4. Empty bins are omitted. A negative
  Brier change favours calibration. Small samples make ECE noisy.
* Intervals are percentile estimates from 10,000 seeded bootstrap draws by
  default. Each draw resamples eight complete subject pairs per test topic
  with replacement and uses identical indices across methods. Accuracy
  differences use raw decisions, first method minus second. The two-sided
  exact randomization p-value swaps methods jointly for both rows of each
  subject under within-pair exchangeability. Discordant counts are in rows.

## Interpretation

The four test topics are fixed. Intervals do not capture variation across
training sets, model choices or new topics. Subjects may share values and
templates. Simplified historical attributions and ambiguous facts can affect
labels. One shuffled-label run and character length check only two possible
shortcuts. Comparisons are exploratory with no multiple-testing adjustment.

The archived [Qwen run](experiments/results.json) used row-level CV, an older
arithmetic sample and item-level intervals. It reported 55/64 probe and 50/64
self-report correct. Its aggregate counts cannot recover paired uncertainty
or calibration. Keep it separate from runs under the current protocol.
