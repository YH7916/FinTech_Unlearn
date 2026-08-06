# Full complete experiment with Gold-5 and full MIA

This directory records the complete CUDA experiment used as the final result.

Compared with previous intermediate runs, this version removes the main shortcuts:

- Gold Model is trained for `5` epochs;
- Amnesiac is trained for `3` epochs;
- retain-aware lambda ablation is run for `lambda = 0.5, 1, 2`;
- MIA uses the improved multi-feature evaluator with no sample cap (`--mia-max-samples 0`);
- EA-GPBT is added as the latest entanglement-aware gradient-projected method.

## Setup

- Device: CUDA / NVIDIA GeForce RTX 4060 Laptop GPU
- Dataset: CIFAR-100, grouped into CIFAR-100 Super20 labels
- Forget class: `69`
- Forget train samples: `500`
- Retain train samples: `49500`
- Forget validation samples: `100`
- Retain validation samples: `9900`
- Retain train subset size: `14850`
- MIA max samples per split: unlimited
- Gold model epochs: `5`
- EA-GPBT related retain ratio: `0.3`
- EA-GPBT related retain samples: `14850 / 49500`

Command:

```powershell
python run_experiment.py --out-dir outputs\full_complete_gold5_fullmia --batch-size 256 --base-epochs 5 --gold-epochs 5 --amnesiac-epochs 3 --badteacher-epochs 1 --retain-ce-weights 0.5 1 2 --mia-max-samples 0
```

EA-GPBT was then added without repeating the completed baselines:

```powershell
python run_experiment.py --out-dir outputs\full_complete_gold5_fullmia --batch-size 256 --base-epochs 5 --gold-epochs 5 --amnesiac-epochs 3 --badteacher-epochs 1 --retain-ce-weights 0.5 1 2 --mia-max-samples 0 --only-ea-gpbt --baseline-results results\full_complete_gold5_fullmia\unlearning_results.csv --related-retain-ratio 0.3 --force-ea-gpbt
```

## Main result

| Method | Forget Acc ↓ | Retain Acc ↑ | MIA ↓ | ZRF ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original | 55.00 | 47.14 | 0.622 | 0.549 |
| Gold | 0.00 | 55.59 | 0.002 | 0.586 |
| Amnesiac | 7.00 | 60.03 | 0.098 | 0.682 |
| Bad Teacher | 25.00 | 47.69 | 0.328 | 0.774 |
| Bad Teacher + Retain lambda=0.5 | 25.00 | 52.69 | 0.390 | 0.760 |
| Bad Teacher + Retain lambda=1 | 23.00 | 53.83 | 0.316 | 0.722 |
| Bad Teacher + Retain lambda=2 | 36.00 | 54.64 | 0.392 | 0.682 |
| EA-GPBT (ours) | 6.00 | 47.75 | 0.042 | 0.864 |

## Conclusion

`Bad Teacher + Retain lambda=1` is the best retain-aware trade-off in this run. Compared with standard Bad Teacher, it improves all three primary comparison points:

- Forget Acc decreases from `25.00%` to `23.00%`, indicating slightly stronger target-class forgetting;
- Retain Acc increases from `47.69%` to `53.83%`, indicating better preservation of non-forgotten knowledge;
- MIA decreases from `0.328` to `0.316`, indicating slightly lower membership leakage under the improved full MIA evaluator.

The lambda ablation shows the expected trade-off. `lambda=2` reaches the highest Retain Acc (`54.64%`) but weakens forgetting (`36.00%` Forget Acc). `lambda=0.5` keeps the same Forget Acc as Bad Teacher (`25.00%`) and improves Retain Acc to `52.69%`. Overall, `lambda=1` is the recommended setting because it improves forgetting, retention, and MIA simultaneously relative to standard Bad Teacher.

EA-GPBT further changes the trade-off. It reaches the strongest forgetting/privacy scores among approximate unlearning methods: Forget Acc `6.00%`, MIA `0.042`, and ZRF `0.864`. This makes it close to Amnesiac on forgetting (`6.00%` vs `7.00%`) while producing a stronger ZRF score. Its Retain Acc is `47.75%`, so it is not the best choice if the main objective is maximizing retained-class accuracy; it is best interpreted as the aggressive privacy/forgetting variant.

The Gold Model is now a complete 5-epoch reference: it achieves `0.00%` Forget Acc, `55.59%` Retain Acc, and `0.002` MIA, which provides a meaningful target for approximate unlearning methods.
