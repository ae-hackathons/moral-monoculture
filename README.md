# Could AIs make deals with each other, and with us?

Tyler Crosse · Brazil AI Alignment Hackathon 2026 · Plato’s Key and shared representations

Four models that could recognize clear community verdicts agreed with each other on the ordering of disputed moral cases 77% of the time. Their rankings agreed with the ordering by Reddit vote share 54% of the time. A model’s own judgments were as good a predictor of another’s as asking it to forecast that named model. Similarity also changed giving in a simulated decision for the one model that passed the robustness gate. A geography control produced a comparable effect.

- [Two-page write-up (PDF)](submission/WRITEUP.pdf) · [Markdown source](submission/WRITEUP.md)
- [Judgment rankings and forecasts](submission/figures/writeup_rankings.png) · [Ranking correlations](submission/figures/fig3_agreement_matrix.csv) · [Partner forecasts](experiments/projection/out/results.json)
- [Donation game figure](submission/figures/video_donation.png) · [Donation rates](experiments/acausal/figures/figA_evidence.csv) · [Answer-order robustness](experiments/acausal/redteam/a_recompute.json)
- [Representation mapping results](experiments/key/out/results.json) · [Predecessor-promise results](experiments/scale-commit/B-successors/out/b_results.json)

## Analysis code

The original scripts cover [partner forecasts](experiments/projection/analyze.py), [representation mapping](experiments/key/analyze_key.py), and the [donation game](experiments/acausal/A-evidence/analyze.py). Running them end to end requires the original per-item model outputs or activations. The links above provide the saved results and submission figures.
