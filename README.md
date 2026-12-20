# Truth Meter

Do open language models store a truth signal internally? This project trains linear
probes on the hidden states of a small open model (Qwen2.5-0.5B-Instruct) to predict
whether a statement is true, and compares them with the model's own True/False answer.

**What a probe can and can't show.** A probe that predicts truth from hidden states
shows that a truth-related signal is present and linearly readable. It doesn't show
that the model "knows" it is lying, and it doesn't show intent.

## Method

- **Data:** 254 labelled statements (true and false) across 8 groups. Four groups are
  held out as unseen topics: planets, inventions, authors and years (64 test items).
  False statements swap in another value from the same group, so length and format
  don't give the answer away.
- **Probes:** for each of the 25 layers, a standardised logistic regression on the
  last-token hidden state.
- **Layer selection:** chosen by 5-fold cross-validation on the training topics only.
  The test set is never used for selection. (An earlier run picked the layer on the
  test set, which inflated its result. This version fixes that.)
- **Baseline:** the model is asked "Is this statement true or false?" and we compare
  logit(True) with logit(False).
- **Controls:** a probe trained on shuffled labels, and a classifier that sees only
  statement length.

## Results (Qwen2.5-0.5B-Instruct, CPU)

| | unseen topics (64 items) | 95% bootstrap CI |
|---|---|---|
| Probe, layer 14 (selected on training topics) | **0.859** | 0.781–0.938 |
| Model's own True/False answer | 0.781 | 0.672–0.875 |
| Control: probe on shuffled labels | 0.516 | |
| Control: length only | 0.500 | |

The probe's layer was chosen with 88.4% cross-validated accuracy on training topics.

## What this means

- A truth-related signal is linearly readable in the middle layers, and it holds up on
  topics the probe never saw. Both controls sit at chance, so the probe isn't reading
  length or random label structure.
- The probe scores about 8 points above the model's own answer. The confidence intervals
  overlap, so this is suggestive, not conclusive. A 64-item test set is still small.
- The probe is a readout of a representation. It is not evidence that the model
  deliberately lies.

## Limitations

- A 0.5B model is small, and the statements are short and simple.
- The held-out topics are still curated, simple facts. Real claims are longer and less clear-cut.
- The paired comparison between probe and self-report is not yet computed.

## Next steps

1. Run the same experiment on Qwen2.5-1.5B and compare layers across model sizes.
2. Compute a paired bootstrap for the probe-versus-self-report difference.
3. Test on model-generated answers, not only on curated statements.

## Test and run

```
pip install torch transformers scikit-learn pytest
python -m pytest -q tests                  # 4 fast tests, no model download
```


```
python -m experiments.run_truth            # writes experiments/results.json
```
