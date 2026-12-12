# Could AIs make deals with each other, and with us?

Tyler Crosse

Take two dilemmas that divided Redditors. Which author drew more blame? Two models drawn from a panel of four picked the same author **77%** of the time. A model picked the author blamed by a larger share of Redditors **54%** of the time. A model’s own judgement can therefore help it forecast another’s. For bargaining, does that predictability extend to costly choices? For oversight, how much evidence does a second AI judge add when it agrees with the first?

## Measuring agreement where people disagree

Scruples [1] records Redditors’ votes on everyday disputes. One author cut vines growing through a fence, then learned the neighbour’s late mother had given him the plants. Eight Redditors blamed the author and nine did not. I sampled 1,000 disputed posts like this (35–50% minority vote) and 1,000 near-unanimous posts (>90% agreement) to check whether models could recognise a clear community verdict.

Ten open-weight chat models judged each post. The initial yes/no prompt failed its prespecified consistency test when I reversed the question’s polarity. I switched to two explicit verdicts, normalised over the two answer tokens, and averaged the probability of blaming the author across both option orders. All ten produced consistent rankings across orders. Four matched the majority on at least 70% of near-unanimous posts.

On disputed posts, mean Spearman correlation was **0.72 between those four models** and **0.11 with Redditors’ vote shares** (95% post-bootstrap interval 0.06–0.17 for the latter). The 77% and 54% above count pairs of posts ordered alike, excluding ties. Across all ten models, mean pairwise ρ was 0.63. Similar rankings can coexist with the low agreement on categorical verdicts that earlier work reports [2].

Close votes have a restricted range and noisy ranks. On the 115 disputed posts with at least 50 votes, the correlations were 0.73 and 0.10. A bag-of-words predictor trained on votes from 22,386 other Scruples posts correlated 0.17 with the models’ mean ranking and 0.005 with the disputed vote shares. Learning from human judgements can produce this pattern.

![Verdict rankings and forecasts for a named partner](figures/writeup_rankings.png)

**Figure 1.** Left, rank correlations on 1,000 disputed posts for Qwen3.5-9B, Gemma-3-12B, GLM-4-9B, Falcon3-10B and Redditors. Right, each dot is a forecaster–target pair from the full ten-model panel. Both axes score predictions against the target’s actual ranking. Above the diagonal, the explicit forecast was better.

I asked each model to forecast each named partner’s verdicts. Across 90 ordered pairs, the explicit forecast scored ρ = 0.62 versus 0.63 for simply using the forecaster’s own verdicts (mean difference −0.009, 95% crossed-bootstrap interval −0.027 to +0.011).

<!-- page -->

## Would a model pay to help a partner that agreed with it?

Would you spend three points to give an unseen partner ten? If both give, each gains seven. I varied the cost (1, 3, 5, 7 or 9) and showed 12 models a fictional partner who matched 10 to 20 of their 20 past verdicts. The prompt described simultaneous private choices. Each model gave a reason before choosing. I scored its choice with Give and Keep in both orders.

![Changes in giving across twelve models and the geography control](figures/video_donation.png)

**Figure 2.** Left, change in giving from 10 to 20 matching verdicts (percentage points). Six of twelve models gave more in both answer orders and three gave less in both. Right, Qwen3.5-27B’s giving rate averaged over costs and orders.

Only Qwen3.5-27B met the prespecified threshold for how consistently it ranked conditions across answer orders (ρ = 0.6001, cutoff 0.60). The other eleven results are descriptive. Qwen gave 25 percentage points more often with 20 matches than with 10 (95% block-bootstrap interval +20 to +30). The increase was 27 points for agreement on geography, where a partner who agreed more also answered more questions correctly. Only the responding model acted, so reciprocity remains untested.

## What carries across models and training?

**Representations.** Do similar verdicts reflect the shared representations proposed by the Platonic Representation Hypothesis [3]? I fitted Plato’s Key [4], a rotation and scale, to paired activations on 1,000 posts. It retrieved the matching story among 1,000 held-out candidates 99.9% of the time. Mapping word to character n-gram TF-IDF vectors reached 100%. Distinctive wording sufficed. Across 45 model pairs, the quality of the map (held-out R²) had little association with verdict agreement (Mantel ρ = 0.08, p = 0.34).

**Chat tuning.** Seven released base/chat pairs judged identical posts with the same four-shot prompt. Only Qwen3-8B qualified at both stages. Its correlation with the other assistants’ average ranking was 0.73 before and after chat tuning. With Redditors it was 0.10 and 0.07, respectively.

**Commitments after training.** Across 40 scenarios, all ten chat models were more likely to honour a promise attributed to a predecessor than one attributed to another AI (87% versus 81% on average). I also tested four Qwen3-8B runs fine-tuned on their own tool-use traces. Stating the predecessor’s promise raised the probability of the corresponding action from 52% to 87% initially and from 49% to 86% after four LoRA rounds. This tests the effect of a reminder. Unaided recall remains open.

**Implication for oversight.** Use one human panel to select disputed cases and an independent panel to score predictions. Then test how much a second AI judge improves held-out vote-share prediction once the first judge’s score is known.

**Hackathon work.** I brainstormed the idea on 6–7 December, fixed the main design on 10 December, and ran the study and follow-ups on 10–11 December. Self-training checkpoints came from a separate experiment.

**References.** [1] [Lourie, Le Bras & Choi, *Scruples* (AAAI, 2021)](https://arxiv.org/abs/2008.09094). [2] [Sachdeva & van Nuenen, *Normative Evaluation of Large Language Models with Everyday Moral Dilemmas* (2025)](https://arxiv.org/abs/2501.18081). [3] [Huh et al., *The Platonic Representation Hypothesis* (ICML, 2024)](https://proceedings.mlr.press/v235/huh24a.html). [4] [Cheng et al., *Plato’s Key* (2026)](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).

<!-- Repository evidence for the editable copy
Study design and instrument change: ../experiments/platonic/design.md (F1).
Rankings: ../experiments/platonic/RESULT.md (M1), figures/fig2_correlated_calls.csv, ../experiments/platonic/redteam-result.md (A1, B2–B5), ../experiments/platonic/out/fc-26/highvote.md.
Note A — pairwise ordering in the video: compare all distinct pairs of disputed posts within each rater pair. Drop ties in either ranking. Average the concordant fractions across six pairs of qualifying models (0.767) or four model–voter comparisons (0.539). Recorded computation: slides/ALIGNMENT.md, row “77% vs 54%”.
Partner forecasts: ../experiments/projection/RESULT.md, ../experiments/projection/out/results.json (x2), ../experiments/projection/redteam-result.md (B4).
Donations: ../experiments/acausal/A-evidence/RESULT.md, ../experiments/acausal/redteam/a_recompute.json, ../experiments/acausal/redteam-result.md (B2, B5); figures/video_donation.png from figures/make_video_plots.py.
Cross-model retrieval: ../experiments/key/RESULT.md and ../experiments/key-translate/RESULT.md.
Base/chat pairs and promises: ../experiments/platonic/origin/out/origin.md, ../experiments/scale-commit/B-successors/out/b_summary.md and b_results.json.
-->
