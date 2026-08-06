# Full complete experiment with Gold-1 and lambda ablation

This directory records the extended CUDA experiment that adds:

- a Gold Model reference;
- a retain-aware lambda ablation for `lambda = 0.5, 1, 2`;
- an improved multi-feature MIA evaluator with a fixed sample cap.

## Setup

- Device: CUDA / NVIDIA GeForce RTX 4060 Laptop GPU
- Dataset: CIFAR-100, grouped into CIFAR-100 Super20 labels
- Forget class: `69`
- Forget train samples: `500`
- Retain train samples: `49500`
- Forget validation samples: `100`
- Retain validation samples: `9900`
- Retain train subset size: `14850`
- MIA max samples per split: `1000`
- Gold model epochs: `1`

Command:

```powershell
python run_experiment.py --out-dir outputs\full_complete_gold1 --batch-size 256 --base-epochs 5 --gold-epochs 1 --amnesiac-epochs 1 --badteacher-epochs 1 --retain-ce-weights 0.5 1 2 --mia-max-samples 1000
```

## Main result

| Method | Forget Acc ↓ | Retain Acc ↑ | MIA ↓ | ZRF ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original | 55.00 | 47.14 | 0.716 | 0.549 |
| Gold | 0.00 | 22.51 | 0.442 | 0.733 |
| Amnesiac | 15.00 | 56.94 | 0.156 | 0.679 |
| Bad Teacher | 27.00 | 47.51 | 0.616 | 0.769 |
| Bad Teacher + Retain lambda=0.5 | 31.00 | 51.93 | 0.396 | 0.745 |
| Bad Teacher + Retain lambda=1 | 28.00 | 54.54 | 0.400 | 0.720 |
| Bad Teacher + Retain lambda=2 | 35.00 | 55.76 | 0.388 | 0.680 |

## Conclusion

Compared with standard Bad Teacher, `Bad Teacher + Retain lambda=1` keeps a very similar forgetting level (`28.00%` vs. `27.00%` Forget Acc) while improving Retain Acc from `47.51%` to `54.54%`. Its MIA score also drops from `0.616` to `0.400`, indicating that the improved MIA evaluator can now distinguish privacy leakage differences between methods.

The lambda ablation shows the expected trade-off: larger lambda values improve retention but make forgetting more conservative. `lambda=2` reaches the highest Retain Acc (`55.76%`) but also has the weakest forgetting among the retain-aware variants (`35.00%` Forget Acc). Therefore `lambda=1` is the recommended presentation setting.

Note: the Gold Model in this run is trained for only 1 epoch to provide a runnable reference point. Its Forget Acc is already `0.00%`, but its Retain Acc is not a fully trained upper bound. A final report can increase `--gold-epochs` after allocating more training time.
