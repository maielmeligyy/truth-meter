# Truth Meter

Do open language models store a truth signal internally? This project trains linear
probes on the hidden states of a small open model (Qwen2.5-0.5B-Instruct) to predict
whether a statement is true, and compares them with the model's own True/False answer.

**What a probe can and can't show.** A probe that predicts truth from hidden states
shows that a truth-related signal is present and linearly readable. It doesn't show
that the model "knows" it is lying, and it doesn't show intent.

## Method

- **Data:** 188 labelled statements (true and false) across 5 in-distribution topics
  (capitals, chemistry, animals, languages, arithmetic) and 2 held-out topics
  (planets, inventions). False statements swap in another value from the same group,
  so length and format don't give the answer away.
- **Probes:** for each of the 25 layers, a standardised logistic regression on the
  last-token hidden state.
- **Baseline:** the model is asked "Is this statement true or false?" and we compare
  logit(True) with logit(False).
- **Test:** the probes are trained on in-distribution topics only. Accuracy is then
  measured on the held-out topics.

## Results (Qwen2.5-0.5B-Instruct, CPU)

| | in-distribution (5-fold CV) | unseen topics (32 items) |
|---|---|---|
| Best probe, layer 16 | 0.916 | 0.719 |
| Probe, layer 14 | 0.948 | 0.656 |
| Probe, layer 9 | 0.923 | 0.594 |
| Model's own answer (self-report) | 0.788 | 0.719 |

Probe accuracy is near chance in the first 8 layers, and it rises sharply around layer 9.

## What this means

- The truth signal is linearly readable in the middle layers, which is the expected pattern.
- The probes do not generalise to unseen topics any better than the model's own answer.
  The gap between 0.92 in-distribution and 0.72 on unseen topics is the main finding.
- The unseen test set has 32 items. At that size, the standard error is about 8 percentage
  points, so the probe-versus-self-report difference is not significant. Only the in-distribution
  gap is clearly real.

## Limitations

- A 0.5B model is small, and the dataset is small.
- The probe may pick up topic-specific surface features that don't transfer.
- Statements are short and simple, so the result may not carry over to long or ambiguous claims.

## Next steps

1. Grow the dataset to 20+ topics, with at least 4 held out, for a larger test set.
2. Add controls: shuffled-label probes and length-matched negatives.
3. Scale to Qwen2.5-1.5B, and compare layers across model sizes.
4. Test on model-generated answers, not only on curated statements.

## Run

```
python -m experiments.run_truth            # writes experiments/results.json
```
