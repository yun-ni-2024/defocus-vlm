# Method B — Deblurring text before Qwen transcription

Method B restores real out-of-focus text photographs before sending them to a frozen Qwen2-VL-2B-Instruct model. Qwen transcribes the restored images. Its weights stay fixed throughout these experiments. The test asks whether optical restoration makes text easier for Qwen to read.

## Experimental pipeline

1. Load the full-resolution 2360 × 1460 grayscale TIFF and normalize its intensity so that the white paper is approximately 1.
2. Obtain a blur radius in original-image pixels and construct a unit-sum circular disk point spread function (PSF). The radius determines how far the model spreads light from a single point.
3. Restore the native-resolution photograph with Wiener, ADMM + TV, DPIR, or RAM. Clip the restored image to the display range when converting it to RGB, then resize its long side to 1024 pixels before passing it to Qwen.
4. Give Qwen the same transcription prompt and settings in both radius conditions for each method. Score each transcription against the reference using character accuracy, defined as one minus normalized Levenshtein edit distance, clipped at zero. Whitespace is removed before scoring.
5. Evaluate the same 800 held-out photographs (40 per defocus step, 20 steps) in all conditions. Report the mean across photographs and the mean within each defocus step.

**Estimated radius.** The radius estimator sees only the blurred photograph. It starts with a spectrum-based estimate using the disk model’s frequency response. For spectral estimates of at most 12 px, it also fits disk-blurred edge profiles to isolated text edges. The edge estimate is used when enough spatially separated edges pass the checks and the resulting estimate is at least 3.5 px. Otherwise the spectral estimate is retained. A fixed average spectrum from training photographs helps the combined spectral estimator.

**Calibrated radius.** The reference experiment uses the known defocus step to look up one radius per step in [the calibration table](../assets/radius_table.json). The table was built using training-set calibration targets. It combines line fits to CAM02 with paired CAM01 checks, and uses the paired fit for step 0. Black-dot targets provide an additional check. The radius is an effective disk approximation measured on calibration images. It can differ from the effective radius of an individual test photograph. The [validation record](../assets/radius_validation.json) documents the quality checks.

**Baseline A** sends the original blurred image directly to the same frozen Qwen model. The main estimated-versus-calibrated comparison holds each restoration method and its hyperparameters fixed. DPIR and RAM use pretrained restoration networks without fine-tuning.

## Hyperparameter selection

All hyperparameter choices used training photographs. Candidate configurations shared the same photos within each comparison. The final test set was used to report results.

| Method | Training comparisons | Settings used for the main test |
| --- | --- | --- |
| Wiener | Four regularization strengths (0.0003, 0.001, 0.003, 0.01) were screened on 40 photos. The top two were compared on 120 different photos. | Regularization 0.001 |
| DPIR | On 12 photos, compared 8 iterations at initial denoiser noise level 49/255, 4 iterations at 49/255, and 8 iterations at 25/255. The top two were confirmed on 24 different photos. | 4 iterations, noise schedule 49/255 to 0.01, measurement noise 0.01, tile size 512 with 64 px context |
| ADMM + TV | Eight combinations were screened on 40 photos, varying TV weights from 0.0001 to 0.003, ADMM penalty 0.005 or 0.05, and 30 or 90 iterations. The two leading TV weights were compared on 120 different photos. | TV weight 0.001, ADMM penalty 0.05, 30 iterations |
| RAM | Screened noise levels 0.005, 0.01, and 0.02 on 12 photos with overlap blending. Compared hard stitching against blending at 0.02 on 12 new photos. Hard stitching scored higher and ran faster. With hard stitching, tested 0.01, 0.02, and 0.04 and confirmed the top two on another 12 photos. | Noise level 0.04, 512 px output tiles, 64 px extra context, hard stitching |

For the calibrated condition, Wiener also received a separate training-only sweep and 120-image confirmation using the same candidate strengths. This selected 0.003. Its separate formal test scored **80.39%**, compared with **78.27%** when retaining 0.001. The supplementary run is excluded from the main comparison below. A calibrated ADMM sweep and confirmation also tested ADMM penalty 0.005. Its confirmation gain was only 0.56 percentage points, so no retuned ADMM test was run. DPIR and RAM kept their Task 3 settings.

## Results with estimated radii

Scores are percentages. **↓** marks a drop of at least 10 percentage points from the preceding step in the same column. The bold final row is the mean character accuracy across all 800 photographs.

| Step | Baseline A | Wiener | DPIR | ADMM + TV | RAM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 98.89% | 99.23% | 98.63% | 99.23% | 98.97% |
| 1 | 99.06% | 99.23% | 99.07% | 99.33% | 98.89% |
| 2 | 99.58% | 97.61% | 97.33% | 96.84% | 98.39% |
| 3 | 98.87% | 97.05% | 94.87% | 96.16% | 99.31% |
| 4 | 97.93% | 96.14% | 94.37% | 95.50% | 96.05% |
| 5 | 92.37% | 94.89% | 91.14% | 96.17% | 93.40% |
| 6 | 60.57% ↓ | 93.12% | 89.72% | 93.81% | 66.58% ↓ |
| 7 | 19.19% ↓ | 97.01% | 93.95% | 94.21% | 68.03% |
| 8 | 3.50% ↓ | 96.26% | 92.94% | 93.28% | 56.63% ↓ |
| 9 | 4.37% | 93.73% | 92.45% | 90.55% | 53.00% |
| 10 | 2.46% | 94.41% | 92.80% | 84.18% | 30.83% ↓ |
| 11 | 2.40% | 91.92% | 89.27% | 74.85% | 35.86% |
| 12 | 2.81% | 90.32% | 88.22% | 67.30% | 21.31% ↓ |
| 13 | 2.63% | 88.97% | 87.16% | 56.81% ↓ | 26.18% |
| 14 | 3.06% | 83.22% | 83.13% | 45.04% ↓ | 31.16% |
| 15 | 2.63% | 82.73% | 81.83% | 29.03% ↓ | 24.07% |
| 16 | 3.37% | 71.60% ↓ | 73.07% | 6.28% ↓ | 4.47% ↓ |
| 17 | 2.96% | 48.41% ↓ | 45.25% ↓ | 2.97% | 3.23% |
| 18 | 3.14% | 29.36% ↓ | 24.62% ↓ | 2.70% | 2.37% |
| 19 | 3.26% | 17.83% ↓ | 17.35% | 2.74% | 2.92% |
| **Mean** | **35.15%** | **83.15%** | **81.36%** | **66.35%** | **50.58%** |

Baseline A first drops sharply at step 6. With estimated radii, RAM also drops sharply at step 6. ADMM + TV’s first marked drop is at step 13, after a decline already visible by steps 10–12. Wiener first drops sharply at step 16 and DPIR at step 17.

## Results with calibrated radii

The four methods use the same restoration settings as in the previous table. **↓** uses the same adjacent-step rule.

| Step | Wiener | DPIR | ADMM + TV | RAM |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 99.40% | 99.57% | 99.23% | 98.63% |
| 1 | 99.16% | 98.73% | 99.07% | 98.81% |
| 2 | 97.60% | 97.42% | 97.09% | 98.39% |
| 3 | 95.64% | 90.63% | 92.98% | 98.02% |
| 4 | 94.80% | 92.77% | 91.55% | 94.78% |
| 5 | 96.81% | 95.08% | 97.27% | 93.22% |
| 6 | 93.66% | 90.03% | 94.51% | 66.67% ↓ |
| 7 | 96.76% | 93.95% | 94.38% | 68.45% |
| 8 | 96.52% | 94.29% | 94.03% | 58.29% ↓ |
| 9 | 93.98% | 93.20% | 90.46% | 53.94% |
| 10 | 89.22% | 83.81% | 60.78% ↓ | 28.01% ↓ |
| 11 | 81.51% | 73.14% ↓ | 48.51% ↓ | 22.52% |
| 12 | 83.62% | 78.27% | 47.63% | 19.16% |
| 13 | 81.46% | 75.68% | 42.16% | 24.35% |
| 14 | 81.64% | 76.41% | 45.74% | 28.15% |
| 15 | 20.69% ↓ | 9.74% ↓ | 4.42% ↓ | 4.19% ↓ |
| 16 | 68.46% | 70.46% | 4.50% | 3.81% |
| 17 | 47.74% ↓ | 44.11% ↓ | 2.80% | 3.31% |
| 18 | 33.68% ↓ | 35.44% | 2.54% | 2.11% |
| 19 | 13.00% ↓ | 14.39% ↓ | 2.58% | 1.96% |
| **Mean** | **78.27%** | **75.36%** | **60.61%** | **48.34%** |

| Method | Overall change from estimated to calibrated | Step 15 change from estimated to calibrated |
| --- | ---: | ---: |
| Wiener | −4.88 pp | −62.04 pp |
| DPIR | −6.00 pp | −72.09 pp |
| ADMM + TV | −5.74 pp | −24.61 pp |
| RAM | −2.24 pp | −19.88 pp |

**Step 15 is the clearest shared drop.** It is not the first drop for every method. Calibrated RAM already has a large decline at step 6, and calibrated DPIR and ADMM + TV drop at step 11 and step 10, respectively. Wiener and DPIR recover at step 16 before declining again. Some steps improve under calibration, including step 18 for Wiener and DPIR.

## Interpretation

### Why Wiener and DPIR scored highest with estimated radii

- **Wiener** uses a frequency-domain inverse filter with fixed regularization to limit amplification where the blur suppresses signal. Its tuned regularization may have struck a good balance between recovering thin strokes and limiting ringing.
- **DPIR** alternates a disk-based data-consistency update with a pretrained DRUNet denoising step. Denoising can suppress reconstruction noise while keeping useful strokes. Four iterations outscored the two eight-iteration candidates in the training comparisons.
- **ADMM + TV** iteratively fits the blur model while penalizing image gradients. This favors smooth regions separated by edges. Under strong blur, the same penalty can suppress faint character strokes and narrow gaps that matter for transcription. In two synthetic checks, ADMM + TV obtained lower pixel error than Wiener with a known radius. The recorded real-text result instead favored Wiener on character accuracy.
- **RAM** uses a pretrained reconstruction network conditioned on the supplied blur operator and noise level. Here it runs on full-resolution tiles to fit GPU memory. The pretrained model may be mismatched to the real defocused text, and hard stitching can introduce boundaries. Overlap blending visibly reduced seams but scored lower than hard stitching on the matched 12-image training comparison. The relative contributions of the model, tiling, and blur mismatch remain unmeasured.

These are explanations to investigate. The results establish how well the particular configurations worked for Qwen transcription.

### Why the calibrated runs scored lower overall

- **A training calibration radius may transfer poorly to a test step.** At step 15, the table gives 119 px. A matched diagnostic on four test photos gave blind estimates of 108.85–109.95 px. With the same Qwen and Wiener strength, those four photos averaged **87.24%** with the blind estimates and **20.17%** with 119 px. The blind estimates for the earlier training validation photos at step 15 had a median of 120.12 px. This suggests a train–test difference in effective blur at that step. The diagnostic does not establish the physical PSF of the test camera or how much of the difference is due to the disk approximation.
- **A single radius compresses the blur into one number.** Real optical blur can vary by direction, image location, and capture conditions. A radius estimated from the individual text photograph may better match the details a given restoration method actually uses. This remains a hypothesis.
- **The best regularization can depend on the radius source.** Separately tuning calibrated Wiener raised its mean by 2.12 percentage points and raised step 15 from 20.69% to 36.52%. The remaining gap to the estimated-radius version indicates that this regularization change recovered only part of the loss.

Under the fixed settings, all four methods scored higher with estimated radii than with the calibration-table radii on this test set. Wiener had the highest average character accuracy in both conditions. The calibrated condition is a reference experiment. Its measured performance depends on how well the calibration transfers to the test photographs.

## Reproducing the comparisons

Use [the common evaluator](../scripts/evaluate.py) with the corresponding YAML in [configs](../configs). See [cluster setup](cluster.md), [the inference pipeline](pipeline.md), and [the scoring protocol](evaluation.md). Each [result directory](../assets/results) stores its run config, commit metadata, per-image predictions, and per-step summary with confidence intervals. The supplementary Wiener result is under [b_wiener_calibrated_retuned](../assets/results/b_wiener_calibrated_retuned).
