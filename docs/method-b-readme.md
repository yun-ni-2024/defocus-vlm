# Method B — Deblurring text before Qwen transcription

Method B restores real out-of-focus text photographs before sending them to a frozen Qwen2-VL-2B-Instruct model. Qwen transcribes the restored images. Its weights stay fixed throughout these experiments. The test asks whether optical restoration makes text easier for Qwen to read.

## Experimental pipeline

1. Load the full-resolution 2360 × 1460 grayscale TIFF and normalize its intensity so that the white paper is approximately 1.
2. Estimate the blur radius from the blurred photograph in original-image pixels and construct a unit-sum circular disk point spread function (PSF). The radius determines how far the model spreads light from a single point.
3. Restore the native-resolution photograph with Wiener, ADMM + TV, DPIR, or RAM. Clip the restored image to the display range when converting it to RGB, then resize its long side to 1024 pixels before passing it to Qwen.
4. Give Qwen the same transcription prompt for every method. Score each transcription against the reference using character accuracy, defined as one minus normalized Levenshtein edit distance, clipped at zero. Whitespace is removed before scoring.
5. Evaluate the same 800 held-out photographs (40 per defocus step, 20 steps) for all four restorers and Baseline A. Report the mean across photographs and the mean within each defocus step.

**Estimated radius.** The radius estimator sees only the blurred photograph. It starts with a spectrum-based estimate using the disk model’s frequency response. For spectral estimates of at most 12 px, it also fits disk-blurred edge profiles to isolated text edges. The edge estimate is used when enough spatially separated edges pass the checks and the resulting estimate is at least 3.5 px. Otherwise the spectral estimate is retained. A fixed average spectrum from training photographs helps the combined spectral estimator.

**Baseline A** sends the original blurred image directly to the same frozen Qwen model. DPIR and RAM use pretrained restoration networks without fine-tuning.

## Hyperparameter selection

All hyperparameter choices used training photographs. Candidate configurations shared the same photos within each comparison. The final test set was used to report results.

| Method | Training comparisons | Settings used for the main test |
| --- | --- | --- |
| Wiener | Four regularization strengths (0.0003, 0.001, 0.003, 0.01) were screened on 40 photos. The top two were compared on 120 different photos. | Regularization 0.001 |
| DPIR | On 12 photos, compared 8 iterations at initial denoiser noise level 49/255, 4 iterations at 49/255, and 8 iterations at 25/255. The top two were confirmed on 24 different photos. | 4 iterations, noise schedule 49/255 to 0.01, measurement noise 0.01, tile size 512 with 64 px context |
| ADMM + TV | Eight combinations were screened on 40 photos, varying TV weights from 0.0001 to 0.003, ADMM penalty 0.005 or 0.05, and 30 or 90 iterations. The two leading TV weights were compared on 120 different photos. | TV weight 0.001, ADMM penalty 0.05, 30 iterations |
| RAM | Screened noise levels 0.005, 0.01, and 0.02 on 12 photos with overlap blending. Compared hard stitching against blending at 0.02 on 12 new photos. Hard stitching scored higher and ran faster. With hard stitching, tested 0.01, 0.02, and 0.04 and confirmed the top two on another 12 photos. | Noise level 0.04, 512 px output tiles, 64 px extra context, hard stitching |

## Results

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

Baseline A first drops sharply at step 6. RAM also drops sharply at step 6. ADMM + TV’s first marked drop is at step 13, after a decline already visible by steps 10–12. Wiener first drops sharply at step 16 and DPIR at step 17.

## Interpretation

### Why Wiener and DPIR scored highest

- **Wiener** uses a frequency-domain inverse filter with fixed regularization to limit amplification where the blur suppresses signal. Its tuned regularization may have struck a good balance between recovering thin strokes and limiting ringing.
- **DPIR** alternates a disk-based data-consistency update with a pretrained DRUNet denoising step. Denoising can suppress reconstruction noise while keeping useful strokes. Four iterations outscored the two eight-iteration candidates in the training comparisons.
- **ADMM + TV** iteratively fits the blur model while penalizing image gradients. This favors smooth regions separated by edges. Under strong blur, the same penalty can suppress faint character strokes and narrow gaps that matter for transcription. In two synthetic checks, ADMM + TV obtained lower pixel error than Wiener with a known radius. The recorded real-text result instead favored Wiener on character accuracy.
- **RAM** uses a pretrained reconstruction network conditioned on the supplied blur operator and noise level. Here it runs on full-resolution tiles to fit GPU memory. The pretrained model may be mismatched to the real defocused text, and hard stitching can introduce boundaries. Overlap blending visibly reduced seams but scored lower than hard stitching on the matched 12-image training comparison. The relative contributions of the model, tiling, and blur mismatch remain unmeasured.

These are explanations to investigate. The results establish how well the particular configurations worked for Qwen transcription.

## Reproducing the comparisons

Use [the common evaluator](../scripts/evaluate.py) with the corresponding YAML in [configs](../configs). See [cluster setup](cluster.md), [the inference pipeline](pipeline.md), and [the scoring protocol](evaluation.md). Each [result directory](../assets/results) stores its run config, commit metadata, per-image predictions, and per-step summary with confidence intervals.
