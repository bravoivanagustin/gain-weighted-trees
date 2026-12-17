# Sampling splits by their gain: lower forest variance than Random Forest, but no better strength–correlation trade-off

*Draft v0.1, 2026-12-17. Every number cites the run that produced it (E### in `docs/project/log.md`). Items marked **[ref needed]** are citations not yet in `docs/project/references.bib`; they must be resolved with literature-scout, never filled from memory.*

## Abstract

Random Forest decorrelates its trees by drawing a random subset of features at each node and then taking the best split among them. The draw ignores how much better one split is than another. We study a family of split selectors that instead samples the split with probability given by a softmax over its gain, normalized by the best gain in the node, with a temperature and an optional nucleus (top-p) truncation borrowed from language-model decoding. To measure the mechanism and not only accuracy, we use a decomposition of the forest's prediction variance over training sets into the correlation between trees ρ̄ and the variance of a single tree σ², estimated over 20 training sets per dataset, for which V_M = ρ̄σ² + (1 − ρ̄)σ²/M holds exactly. The hypotheses, decision rules and analysis code were frozen before the 19 held-out OpenML-CC18 datasets and the 4 synthetic generators were evaluated. Tuned per dataset on validation data with the same budget and rule as Random Forest, the family lowers the forest's variance (Hodges–Lehmann estimate −8.6 %, 95 % CI [−15.3, −2.6]) at equal accuracy (+0.09 pp [−0.06, +0.29]). It does so by lowering ρ̄ by 18.5 % while each tree gets 2–3 % worse. However, the preregistered test of this result was inconclusive because of an aggregation bug in the frozen analysis code, and the supported verdict comes from the corrected, therefore exploratory, analysis. The family does not reach a better trade-off between tree error and correlation than the best of Random Forest, ExtraTrees, Dietterich's random top-k and Multinomial Random Forest (refuted). Restricting candidates to local maxima of the gain makes no detectable difference.

## 1 Introduction

The variance of an average of M identically distributed predictors with variance σ² and pairwise correlation ρ is ρσ² + (1 − ρ)σ²/M. Ensembles of randomized trees exploit this: as M grows the second term vanishes, and what remains is controlled by how correlated the trees are. Breiman (2001) [R1] frames the design of a random forest as lowering the correlation while keeping the strength of each tree, and Random Forest injects randomness in two places: each tree sees a bootstrap sample, and each node chooses the best split among a random subset of `max_features` features.

The feature draw randomizes by *rank*: among the sampled features the best split always wins, and a split that is almost as good as the best one is never chosen. Dietterich (2000) [R3] randomized differently, choosing uniformly among the 20 best splits of a node, and closed his paper suggesting that "an obvious next step would be to make the probability of choosing a split be proportional to the information gain of that split". Sampling splits by a function of their quality has since appeared in several forms (Section 2), but, to our knowledge, nobody has measured what it does to the correlation between trees and to the variance of the forest, or compared it on that ground with the existing randomizations.

We propose a family of split selectors inspired by how language models decode: a softmax over the gain of every candidate split in the node, normalized by the best gain, with a temperature T and an optional top-p truncation (Section 3). T → 0 recovers the greedy CART split. We ask two questions:

- **Q1.** Does the family reach a better trade-off between the error of each tree and the correlation between trees than Random Forest, ExtraTrees [R2], Dietterich's random top-k [R3] and Multinomial Random Forest [R4]?
- **Q3.** Does restricting each feature's candidate thresholds to the local maxima of the gain improve on the flat draw? *(Q2 was dropped before the design; see Section 5.6.)*

We answer them with a preregistered design: hypotheses, decision rules, tuning budget and analysis code were frozen and tagged before the held-out datasets were evaluated, and every run, pilots included, is logged. Our contributions are:

1. A gain-weighted split selector with temperature and nucleus truncation, implemented on a CART tree verified node by node against scikit-learn **[ref needed: scikit-learn]**.
2. A measurement protocol that estimates ρ̄, σ² and the forest variance V_M over 20 training sets per dataset, for which V_M = ρ̄σ² + (1 − ρ̄)σ²/M holds exactly (Section 4).
3. A preregistered comparison against four randomizations on 22 evaluation units, with a mixed result that we report in full: lower variance than Random Forest at equal accuracy, through the predicted mechanism, but no advantage over the best existing randomization (Section 6).

## 2 Related work

**Randomized split selection.** Random Forest [R1] draws features and keeps the best split. ExtraTrees [R2] draws one random threshold per sampled feature and keeps the best of those, without bootstrap; it reduces variance the most among the ensembles Geurts et al. compared, at the cost of more bias. Dietterich [R3] draws uniformly among the 20 best splits. Liu et al. [R8] mix the greedy split with a completely random one with probability α and trace strength–correlation curves as α moves; our H1.2 follows their idea of comparing whole curves.

**Sampling by split quality.** Ali and Pazzani [R7] keep the splits whose resulting entropy is within a factor 1.25 of the best one and draw among them with probability proportional to 1/entropy, which is close to uniform within the band. Multinomial Random Forest [R4] draws, at each node and over all features, first a feature with a softmax over its best gain normalized min–max within the node, then a threshold with a softmax over that feature's normalized gains; the data-driven variant [R6] combines this with bootstrap-like row sampling and √D features. The exponential mechanism of differential privacy is a softmax over split quality whose temperature is fixed by the privacy budget [R11]. GRASP Forest [R9, R10] draws among a restricted list of good candidates, with randomness that decreases with node size in the annealed version. Tsipouras et al. [R12] assign probabilities to features in a stochastic induction; we could not read how. None of these works measures the correlation between trees, the strength or the variance of the forest, and none compares against Random Forest, ExtraTrees and Dietterich under the same base (bootstrap, `max_features`). The truncations we take from language models, temperature on a max-normalized score and top-p **[ref needed: nucleus sampling, Holtzman et al.]**, do not appear in the works we found.

**Variance and correlation.** We measure correlation as in Louppe's decomposition [R16]: the fraction of a tree's variance that comes from the training set, for two trees trained on the same set with independent seeds. This is neither Breiman's ρ̄ between raw margins [R1] nor the estimator used by Liu et al. [R8]. We estimate it over training sets drawn from a pool, following Kohavi and Wolpert [R21], whose 0-1 variance we also report. Liu and Mazumder [R15] show that the randomization of Random Forest can reduce bias as well as variance, which is why we report tree error and accuracy alongside variance and do not read a variance reduction as an improvement by itself.

## 3 Gain-weighted split selection

**Candidates.** At a node, the splitter enumerates every candidate split of every feature drawn by `max_features`: for each feature, every threshold between consecutive distinct values, as CART does. Each candidate i has a Gini gain g_i ≥ 0. Candidates with null gain are discarded; if none is left, the node takes the greedy split.

**The family.** With g_max the largest gain in the node, the selector draws candidate i with probability

  p_i ∝ exp(s_i / T),  s_i = g_i / g_max  (`scale="max"`, the main variant),

then optionally keeps the shortest prefix of candidates, by decreasing probability, whose cumulative probability reaches top_p, and renormalizes. A top-k truncation is implemented but was not in the evaluated grid. Dividing by g_max makes the score scale-free: T means the same in every node, namely how much a candidate is penalized for being a given fraction worse than the best (decision 0008). As T → 0 the draw tends to the best split, so the greedy Random Forest is the limit of the family; as T → ∞ it is uniform over the splits with positive gain. A secondary variant, declared before any forest was trained, uses s_i = w_t · g_i, where w_t is the fraction of the training weight in the node (`scale="weight"`): it makes the draw more uniform in small nodes, where differences in gain are less reliable.

Note the contrast with Multinomial Random Forest [R4]: there the scores are normalized min–max, so the worst candidate always scores 0 however close it is to the best, the draw has two stages (feature, then threshold) and nothing is truncated.

**Local maxima (Q3).** Neighbouring thresholds of a good split are almost the same split, and a flat draw spends probability on them. The `local_maxima` variant first keeps, within each feature, only the thresholds whose gain is strictly higher than that of the neighbouring thresholds (a plateau of equal gain counts once, by its smallest threshold), then applies the same softmax (decision 0021).

**Forest.** Each tree is trained on a bootstrap sample passed as integer sample weights, as scikit-learn does, with `max_features = ⌈√d⌉` and fully grown. The same base hosts Dietterich's and Multinomial Random Forest's selectors, so that the comparisons in Section 6 differ only in the selector (Section 5.2).

**Verification.** The tree is our own NumPy implementation. With the greedy selector and all features it is identical to `sklearn.tree.DecisionTreeClassifier` 1.8 field by field on one feature, chooses a maximum-gain split at every node on any data (checked node by node against scikit-learn stumps), and matches it in distribution with `max_features < d`. The forest with the greedy selector matches `sklearn.ensemble.RandomForestClassifier` in distribution (`pytest -m control`). Ties between features are broken with our own random generator, so trees are not bit-identical to scikit-learn's.

## 4 Measuring variance and correlation

For a test point x with one-hot label y, tree t trained on set L with seed θ predicts the class proportions p_{L,θ}(x) of its leaf, and a forest of M trees averages them, f_L(x) = (1/M) Σ_t p_{L,θ_t}(x). Distances are squared Euclidean over the class vector, so the loss is the multiclass Brier score.

We train K forests, one per training set L_1 … L_K, with the same seeds, and evaluate them on the same test set. Per test point,

- W_k(x) = 1/(M−1) Σ_t ‖p_{k,t}(x) − f_k(x)‖² estimates the variance of a tree over seeds with L_k fixed;
- B(x) = 1/(K−1) Σ_k ‖f_k(x) − f̄(x)‖² is the variance of the forest over training sets.

Averaging over test points gives W̄ and B̄, and we report

| Quantity | Estimator | Meaning |
|---|---|---|
| V_M, forest variance | B̄ | how much the forest's prediction changes when the training set changes |
| v_L | B̄ − W̄/M | variance over training sets of the seed-averaged tree |
| σ², tree variance | v_L + W̄ | variance of a single tree over training sets and seeds |
| ρ̄, correlation | v_L / σ² | fraction of a tree's variance due to the training set |

With these definitions V_M = ρ̄σ² + (1 − ρ̄)σ²/M holds exactly. ρ̄ is Louppe's ρ(x) [R16, eq. 4.31] aggregated as a ratio of sums over points and classes rather than a mean of ratios, so that the identity holds for the averages and points with σ²(x) ≈ 0 do not dominate. The forest's Brier error also equals the mean Brier error of its trees minus (M−1)/M · W̄, an identity on the same trees that our analysis checks on every run. We call the mean Brier error of the individual trees the *tree error*; it plays the role of Breiman's strength.

## 5 Experimental setup

### 5.1 Data and protocol

**Datasets.** We filtered the 72 tasks of OpenML-CC18 [R18] using metadata only, before training any forest: numeric features only, no missing values, d/n < 1/10 with n truncated to 5000 [R19], and no documented problems (the errors its authors acknowledge, a deterministic target, or non-i.i.d. rows according to the description). 29 datasets remained (decision 0015). A draw stratified by size (seed 20261203) assigned 10 to development and held out 19 for the final evaluation. The two held-out versions of mfeat (karhunen and morphological) are the same digits with different features, so they count as one evaluation unit, the mean of the two. With the synthetic generators twonorm, threenorm, ringnorm and waveform [R20], evaluated on seeds never used in development, there are 22 evaluation units. Table A1 lists them.

**Protocol (decision 0016).** Each dataset is subsampled to at most 5000 rows (stratified), and a stratified third is set aside as a fixed test set. The rest is a pool of size 2m, from which we draw K = 20 training sets of m rows uniformly without replacement, as Kohavi and Wolpert do [R21]; the bootstrap of each forest happens inside L_k, as weights. The synthetic units draw each L_k fresh with m = 300 and use 3000 test points. Every forest has M = 100 trees. Forest k uses seed 1000 + k for every method and configuration, so the comparisons are paired.

**Validation.** For each L_k, the m pool rows not in L_k form a validation set V_k (fresh points for the synthetic units). It is used only to choose the configuration of H1.1 (decision 0023).

### 5.2 Methods and tuning budget

Every method gets at most 12 configurations, the same on every dataset:

| Method | Base | Configurations |
|---|---|---|
| Random Forest [R1] | ours, bootstrap, greedy split | `max_features` ∈ m(d) |
| ExtraTrees [R2] | scikit-learn, no bootstrap | `max_features` ∈ m(d) |
| Dietterich [R3] | ours, bootstrap, `max_features = ⌈√d⌉` | uniform among top k, k ∈ {2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 200} |
| Multinomial RF [R4] | ours, bootstrap, `max_features = ⌈√d⌉` | b₁ = b₂ = b ∈ {0.3, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300} |
| Family (ours) | ours, bootstrap, `max_features = ⌈√d⌉` | `max`: T ∈ {0.03, 0.1, 0.3, 0.5, 1, 2}, and T ∈ {0.3, 1} with top_p = 0.9; `weight`: T ∈ {0.001, 0.003, 0.01, 0.03} |

m(d) are the distinct values of {1, ⌈√d/4⌉, ⌈√d/2⌉, ⌈√d⌉, ⌈2√d⌉, ⌈d/8⌉, ⌈d/4⌉, ⌈3d/8⌉, ⌈d/2⌉, ⌈5d/8⌉, ⌈3d/4⌉, d}, so small d gives fewer than 12. Dietterich did not use bootstrap and Multinomial RF does not draw features; we put both selectors on the family's base so that the comparison is between selectors, not implementations. ExtraTrees keeps its original form. The family's temperature grid comes from development pilots (E002–E004, decision 0020): the first grid, taken from a single-tree pilot (E001), left the family almost identical to Random Forest. For Q3 we add the local-maxima variant over the same grid and a top-p control (Section 5.4).

### 5.3 Hypotheses and decision rules

All rules have three outcomes and no minimum effect for variance or correlation: only the direction was preregistered, and the size is reported with its confidence interval (decision 0019). The unit of analysis is the evaluation unit. Tests are one-sided Wilcoxon signed-rank tests [R22]; sizes are Hodges–Lehmann estimates **[ref needed]** with 95 % bootstrap intervals (10 000 resamples of units, seed 0).

**H1.1: some configuration of the family has lower forest variance than Random Forest at equal accuracy.** In each unit, Random Forest and the family each choose the configuration with the best mean validation accuracy (R* and G*; ties go to the first in grid order). The metrics are r = V_M(G*)/V_M(R*) − 1 and a = acc(G*) − acc(R*), with accuracy measured on the test set. *Supported* if the Wilcoxon test of r < 0 rejects at the Holm-adjusted level **[ref needed: Holm 1979]** and the lower bound of the interval of a is above −δ, with δ = 0.5 pp. *Refuted* if the interval of a lies below −δ or that of r above 0. *Inconclusive* otherwise. δ is of the order of the differences between Random Forest and ExtraTrees in [R2] and above the seed noise of accuracy in development (0.14–0.44 pp, E004).

**H1.2: at equal tree error, the family reaches lower ρ̄ than the best of the four competitors.** Each configuration gives a point (tree error, ρ̄). A method's curve is its Pareto front joined by segments; the competitors' frontier is the pointwise minimum of their four curves. Δρ is the mean difference, family minus frontier, over the range of tree error both cover (trapezoid rule on 200 points). A unit whose shared range is under 10 % of the range of the family's Pareto front is reported as without overlap and left out of the test. *Supported* if the Wilcoxon test of Δρ < 0 rejects (Holm) and at least 16 of the 22 units overlap. *Refuted* if the interval of Δρ lies above 0, or if the Hodges–Lehmann estimate of Δρ against ExtraTrees alone or against Multinomial RF alone is ≥ 0. *Inconclusive* otherwise.

**H3.1: at equal ρ̄, the local-maxima variant has lower tree error than the flat draw.** The same Δρ construction, variant minus flat family. A competing explanation is that local maxima act only as a stronger tail cut; the control is the flat family with a top-p calibrated in development to keep as many candidates as the local-maxima filter, (T, top_p) ∈ {(0.3, 0.65), (1, 0.4), (2, 0.35)} (E007, decision 0022). *Supported* if the Wilcoxon test rejects at α = 0.05 and at least 16 units overlap. *Refuted* if the interval of Δρ lies above 0, or the Hodges–Lehmann estimate of the variant against the control, over the range they share, is ≥ 0. *Inconclusive* otherwise.

**Multiplicity.** H1.1 and H1.2 answer Q1 and form one family, corrected with Holm at α = 0.05: the smaller p-value is compared with 0.025. H3.1 answers Q3 and is tested alone at α = 0.05. Comparisons against each competitor separately are descriptive.

**Competing explanations of H1.1.** (a) The family has more knobs: both methods choose with the same budget and rule, and H1.2 compares whole curves. (b) Smaller trees: if G* grows smaller trees than R*, the comparison is repeated against a Random Forest with trees of matched size. (c) Choice of datasets: the list and the development/held-out split were fixed before training any forest, and the same analysis is reported on development.

### 5.4 Preregistration and what happened before the freeze

The design (`docs/project/04-design.md`) and the analysis code were frozen and tagged (`design-v1.0`) on 2026-12-10, before the held-out datasets were evaluated, once each, with every configuration at once. Before the freeze, nine exploratory runs on development data (E001–E009) debugged the code and set three things that we state because they were decided after seeing development results: the family's temperature grid (after E002–E004), the per-dataset validation rule of H1.1, which replaced a single configuration chosen on development after that configuration turned out almost identical to Random Forest (E005, decision 0023), and the top-p control of H3.1 (E006–E008). Q3 was preregistered as conditional on a negative Q1 result, and was run regardless by the author's decision (0022). Held-out files were loaded on 2026-12-03 for blind profiling (row counts, duplicates, thresholds per feature), without any outcome.

### 5.5 Deviation: the mfeat aggregation

The frozen code built the mfeat unit by merging the two datasets' rows by configuration label. Random Forest's labels depend on d, so a configuration that existed only in mfeat-karhunen (`max_features = 8`) entered the unit without being averaged, and was chosen as R*. A results review found the bug after the confirmatory verdicts had been computed. The corrected code analyses each dataset on its own and averages the two values, as the design text says (deviation DEV01). We report both: the verdicts of the frozen code are the confirmatory record (E010–E012), and the corrected ones are exploratory, because the fix was decided after seeing the results (E013). A sensitivity analysis that keeps the two mfeat datasets as separate units (23 units) gives the corrected verdicts too.

### 5.6 Not tested

Q2, sampling the feature first and then the threshold, was dropped during framing because Multinomial Random Forest [R4] already does it; it enters as a competitor instead. Increasing the temperature with depth was planned only if the `weight` scale did well; validation chose it in 1 of 23 datasets, and we did not run it.

## 6 Results

| Hypothesis | Frozen code (confirmatory) | Corrected, DEV01 (exploratory) |
|---|---|---|
| H1.1 | inconclusive: p = 0.043 > 0.025 (E010) | supported: p = 0.0078 (E013) |
| H1.2 | refuted (E011) | refuted (E013) |
| H3.1 | refuted, by the control condition (E012) | inconclusive (E013) |

Unless stated otherwise, the numbers below are those of the corrected analysis.

### 6.1 H1.1: lower forest variance than Random Forest at equal accuracy

Tuned on validation, the family's forest varies less than Random Forest's: r has Hodges–Lehmann estimate −8.6 % [−15.3, −2.6] over the 22 units, with Wilcoxon p = 0.0078. Accuracy is unchanged: a = +0.09 pp [−0.06, +0.29], well inside the ±0.5 pp margin. Both conditions hold at once (r < 0 and a > −δ) in 18 of the 22 units (E013). With the frozen code the estimate is −6.9 % [−14.9, +1.0], p = 0.043, which misses the Holm threshold of 0.025 (E010). The difference comes from the mfeat unit alone (Section 5.5).

Validation chose `scale="max"` with T between 0.03 and 2 in 21 of 22 units, top_p = 0.9 in 5 of them, and `scale="weight"` once (E013). Table A1 gives the choice and r per dataset. The reduction is largest in wilt (−38 %), climate-model-simulation-crashes (−33 %) and numerai28.6 (−32 %). It reverses in ringnorm (+63 %, with −1.9 pp accuracy), qsar-biodeg (+23 %), spambase (+10 %) and vehicle (+2 %) (E015).

**Where the reduction comes from.** Table 1 splits the change of G* relative to R* into the quantities of Section 4 (E016). The forest varies less because its trees are less correlated: ρ̄ falls by 18.5 %, and v_L, the part of the variance that follows the training set, falls by 16.8 %, both in 18 of 22 units. Each tree is slightly worse: σ² and the tree error rise by 2–3 %, in 16–17 of 22 units. The forest's Brier error does not change measurably (+0.7 % [−1.3, +2.0]). This is the trade-off Q1 proposed: lower correlation for a small loss in tree quality. Correlations are small in absolute terms in this protocol (the median ρ̄ of R* is 0.020), so both terms of V_M = ρ̄σ² + (1 − ρ̄)σ²/M matter at M = 100.

*Table 1. G* relative to R*, 22 units: Hodges–Lehmann estimate [95 % CI] and units where G* is lower (E016).*

| Quantity | Change | Units lower |
|---|---|---|
| V_M | −8.6 % [−15.3, −2.6] | 18 |
| ρ̄ | −18.5 % [−29.1, −4.2] | 18 |
| v_L | −16.8 % [−24.5, −4.7] | 18 |
| σ² | +2.7 % [+0.5, +6.7] | 5 |
| W̄ (seed variance) | +3.3 % [+0.9, +8.0] | 6 |
| Tree error (Brier) | +2.1 % [+0.4, +4.6] | 6 |
| Forest error (Brier) | +0.7 % [−1.3, +2.0] | 8 |

**Tree size, control (b).** G* does not grow smaller trees: it has more leaves than R* in 19 of 23 datasets. In the four where it has fewer (qsar-biodeg, ringnorm, spambase, vehicle), r is positive, so the size-matched control does not apply where the effect is. Leaving those four out, r is −12.3 % (p < 10⁻⁵, 18 units) (E015). Smaller trees do not explain the reduction.

**0-1 variance.** With Kohavi and Wolpert's 0-1 variance [R21], computed over the K forests' predicted classes, the direction is the same and the size smaller: −3.7 % [−9.2, −0.5], lower in 16 of 22 units, p = 0.025 (E015).

**Development data, control (c).** The same analysis on the 14 development units, with configurations chosen in the same way, gives r = −13.7 % [−22.7, −5.4], p = 0.0067, a = +0.04 pp [−0.28, +0.32] (E015). The effect is not specific to the held-out datasets.

**Number of trees.** On four development units, with the same configurations and seeds at M = 500, ρ̄ and σ² change little (median change per unit between −2.2 % and +0.2 % for ρ̄, within ±0.4 % for σ²), as the protocol assumes. V_M falls by 10–27 %, as the 1/M term predicts, and r stays negative in all four (−12.5 % to −50.3 %, against −16.7 % to −42.5 % at M = 100) (E014).

### 6.2 H1.2: no better trade-off than the best competitor

At equal tree error, the family's trees are *more* correlated than those of the best competitor: Δρ = +0.001 [+0.001, +0.002], with the family below the frontier in 1 of 21 overlapping units (kc1 has no overlap) (E013; frozen code: +0.002 [+0.001, +0.004], 0 of 21, E011). Against each competitor alone, the family is lower than Random Forest (−0.003) and ExtraTrees (−0.002), level with Dietterich (−0.000) and higher than Multinomial RF (+0.001). H1.2 is refuted by both conditions: the interval lies above 0 and Multinomial RF reaches at least the same. The development units give the same pattern (E015).

The gain of H1.1 therefore does not come from a selector that converts tree error into decorrelation more efficiently than the existing ones. At a matched tree error, Multinomial Random Forest and Dietterich's random top-k decorrelate at least as well; the family moves Random Forest along a trade-off curve that other randomizations already reach.

**Figure 1 (to do).** Pareto fronts in the (tree error, ρ̄) plane for the five methods on representative units. `analysis/plot_mechanism.py`.

### 6.3 H3.1: local maxima make no detectable difference

Over 19 overlapping units (climate-model-simulation-crashes, pc1 and pc3 lack overlap), the local-maxima variant is not below the flat draw: Δρ = +0.0001 [−0.0005, +0.0010], lower in 8 of 19, p = 0.72. Against the calibrated top-p control, over 15 units, the estimate is −0.0002 (E013). With the frozen code it is +0.0002, which meets the control condition and makes the confirmatory verdict refuted (E012); with the corrected code it does not, and the verdict is inconclusive. The design has no equivalence margin, so neither reading shows that local maxima equal a tail cut; we can only say that no difference was detected, from the flat draw or from the control. The comparison with the control applies the same 10 % overlap rule as the main test; without it, the estimate is +0.0007 over 17 units, and no verdict changes.

By dataset, the variant lowers ρ̄ by 12–14 % in ringnorm and threenorm, as it did on development seeds (E006), and changes it little or raises it elsewhere. The relative change shows no clear trend with the number of features (Spearman −0.27, p = 0.24, 20 datasets) (E015).

## 7 Discussion

**What the family does.** Tuned like a user would tune it, on validation data with the same budget as Random Forest, the family yields forests whose predictions vary less across training sets at the same accuracy, and it does so through the mechanism that motivated it: less correlated trees, each slightly worse, with larger rather than smaller trees. The 0-1 variance, the development data and a larger M point the same way. As a practical modification of Random Forest it lowers the variance with one extra parameter. With equal accuracy and lower variance, the bias term rises by the same amount; we read the result as more stable predictions at the same error, not as a better model.

**What it does not do.** The motivation of the project was a better trade-off than the existing randomizations, and it does not hold: at a matched tree error, Multinomial Random Forest and Dietterich's top-k reach the same or lower correlation. Weighting by how much better a split is, rather than by rank or uniformly among the best, does not by itself buy more decorrelation per unit of tree error. By the project's own criterion, beating Random Forest but not ExtraTrees or Multinomial RF is a failure of the contribution, and we report it as such.

**Local maxima.** Removing the thresholds next to a better one does not change the trade-off in general. Its only consistent effect appears in ringnorm and threenorm, where development seeds had already shown it (E006) and fresh seeds replicate it. Why these two generators, and not twonorm or waveform, is a question for future work.

**Limitations.**
- The supported verdict of H1.1 is exploratory: the preregistered analysis code had a bug, and the corrected verdict was computed after seeing the confirmatory one. The fix follows the design's text, and keeping the two mfeat datasets separate gives the same verdict, but the confirmatory record is inconclusive.
- Several design choices were made after development pilots (the temperature grid, the per-dataset selection rule, the H3.1 control). All touched development data only and were recorded before the freeze.
- The training sets of the pool protocol overlap by half on average [R21], so the variance we measure is conditional on the pool. Datasets were subsampled to at most 5000 rows, and training sets have at most about 1670 rows.
- Only numeric classification datasets, Gini impurity and M = 100 (M = 500 on four development units).
- Dietterich and Multinomial RF were evaluated on our base, with bootstrap and `max_features = ⌈√d⌉`, not in their original form. This makes the comparison one between selectors, but it is not a comparison with the published methods.
- Correlations in this protocol are small (median ρ̄ of 0.02), and the absolute differences of H1.2 and H3.1 are of the order of 10⁻³.

## 8 Conclusion

Sampling the split of each node by a softmax over its gain, normalized by the best gain in the node, lowers the variance of a random forest by about 9 % at equal accuracy against a Random Forest tuned with the same budget, by lowering the correlation between trees by about 18 %. The trade-off between tree error and correlation it reaches is not better than those of Multinomial Random Forest and Dietterich's random top-k, so the gain-weighted draw is a working variance reduction for Random Forest, not a better randomization than the existing ones. Restricting the draw to local maxima of the gain adds nothing detectable.

## Reproducibility

Code, the frozen design (tag `design-v1.0`), every run's configuration, seeds and commit (`runs/E###/meta.json`) and the full experiment log (`docs/project/log.md`, including failed and exploratory runs) are in the repository. The confirmatory run is reproduced with

```bash
uv run python experiments/mechanism.py experiments/configs/mechanism_heldout.json runs/E010 --unit <each unit>
uv run python analysis/compare_methods.py runs/E010/summary/*.csv
uv run python analysis/secondary_analyses.py runs/E010
```

## Appendix A: per-dataset results

*Table A1. Held-out datasets: configuration chosen on validation for the family (G*) and Random Forest (R*, `max_features`), ratio of mean leaves, r and a (E015), and ρ̄ of each (E016). The two mfeat rows form one evaluation unit.*

| Dataset | d | G* | R* | Leaves G*/R* | r | a (pp) | ρ̄ R* | ρ̄ G* |
|---|---|---|---|---|---|---|---|---|
| analcatdata_authorship | 70 | max, T=0.3, p=0.9 | 3 | 1.33 | −8.3 % | −0.32 | 0.003 | 0.002 |
| banknote-authentication | 4 | max, T=2 | 1 | 2.81 | −15.6 % | +0.59 | 0.020 | 0.011 |
| blood-transfusion-service-center | 4 | max, T=2 | 4 | 1.67 | −22.5 % | +1.30 | 0.172 | 0.123 |
| climate-model-simulation-crashes | 20 | max, T=0.1 | 7 | 1.11 | −32.6 % | −0.14 | 0.047 | 0.028 |
| kc1 | 21 | weight, T=0.01 | 1 | 1.48 | −3.6 % | +0.14 | 0.064 | 0.062 |
| letter | 16 | max, T=0.3, p=0.9 | 4 | 1.30 | −9.1 % | +0.68 | 0.022 | 0.015 |
| mfeat-karhunen | 64 | max, T=0.1 | 8 | 1.21 | −3.3 % | +0.16 | 0.006 | 0.004 |
| mfeat-morphological | 6 | max, T=0.3, p=0.9 | 3 | 1.37 | −20.2 % | −0.18 | 0.096 | 0.062 |
| numerai28.6 | 21 | max, T=0.3, p=0.9 | 11 | 1.89 | −32.2 % | +0.29 | 0.015 | 0.007 |
| optdigits | 64 | max, T=0.1 | 8 | 1.11 | −4.7 % | +0.38 | 0.006 | 0.005 |
| pc1 | 21 | max, T=2 | 6 | 2.70 | −15.0 % | +0.00 | 0.065 | 0.054 |
| pc3 | 37 | max, T=1, p=0.9 | 1 | 1.46 | −3.1 % | −0.11 | 0.035 | 0.032 |
| qsar-biodeg | 41 | max, T=0.03 | 1 | 0.60 | +22.7 % | −0.45 | 0.028 | 0.040 |
| ringnorm | 20 | max, T=0.1 | 1 | 0.71 | +62.6 % | −1.91 | 0.018 | 0.036 |
| satimage | 36 | max, T=0.03 | 6 | 1.01 | −0.3 % | +0.10 | 0.015 | 0.015 |
| spambase | 57 | max, T=0.03 | 4 | 0.78 | +9.8 % | −0.27 | 0.017 | 0.022 |
| steel-plates-fault | 27 | max, T=0.03 | 17 | 1.18 | −21.4 % | +0.15 | 0.039 | 0.026 |
| texture | 40 | max, T=0.1 | 7 | 1.22 | −10.8 % | +0.34 | 0.015 | 0.011 |
| threenorm | 20 | max, T=0.5 | 1 | 1.49 | −7.3 % | +0.10 | 0.013 | 0.011 |
| twonorm | 20 | max, T=0.5 | 1 | 1.58 | −1.6 % | −0.01 | 0.008 | 0.007 |
| vehicle | 18 | max, T=0.1 | 3 | 0.94 | +2.3 % | +0.59 | 0.034 | 0.036 |
| waveform | 21 | max, T=0.3, p=0.9 | 2 | 1.38 | −10.6 % | +0.02 | 0.020 | 0.016 |
| wilt | 5 | max, T=0.1 | 4 | 1.38 | −37.6 % | +0.08 | 0.082 | 0.038 |

## To do before submission

- Resolve the **[ref needed]** citations with literature-scout (scikit-learn, nucleus sampling, Holm, Hodges–Lehmann, Wilcoxon, CART).
- Figure 1 (Pareto fronts) and a figure of r against a per unit.
- Decide the venue and convert to its LaTeX template.
- Re-read R12 (Tsipouras et al.) and R9/R10 (GRASP) in full: the related work relies on abstracts for them.
