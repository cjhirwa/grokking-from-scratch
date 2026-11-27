# Grokking from scratch

A small transformer learns `(a + b) mod 113`. It memorizes its training set in **200 steps**, but its test accuracy stays at or below **11%** until step 10,000. Then it suddenly generalizes, reaching **≥99%** test accuracy by step 11,700.

If you trained it with early stopping, you'd have stopped long before it learned anything.

This notebook reproduces **grokking** ([Power et al., 2022](https://arxiv.org/abs/2201.02177)) from scratch in plain PyTorch on two GPUs. The task, model and hyperparameters follow [Nanda et al., 2023](https://arxiv.org/abs/2301.05217), and the Fourier analysis tests their finding on a fresh run. It then looks inside the trained network to find out *what* it learned and *why* the delay happens.

## Results

### 1. Generalization arrives long after memorization

Two identical 1-layer transformers, trained on the same 30% of all pairs. The only difference is weight decay.

| | Train acc ≥ 99% | Test acc ≥ 99% | Final weight norm |
| --- | --- | --- | --- |
| `weight_decay = 1.0` | step 200 | **step 11,700** | ~30 |
| `weight_decay = 0.0` | step 200 | never (stays at 1%) | ~68 |

The weight norm fits the standard explanation. Memorizing 3,830 answers needs large weights. Once training loss is near zero, weight decay is the main pressure left, and it slowly drives the model toward a smaller solution that generalizes. In this run, the norm drops sharply from about 50 to about 30 at the moment test accuracy jumps. Without weight decay, test loss keeps *rising*, which looks like textbook overfitting.

### 2. The network finds a Fourier transform by itself

Grokked models solve modular addition with trigonometry ([Nanda et al., 2023](https://arxiv.org/abs/2301.05217)). They embed each number as waves at a few frequencies and combine them using `cos(a+b) = cos a·cos b − sin a·sin b`.

- **Spectrum:** the grokked model's embedding has 4 sharp spikes in Fourier space (frequencies 21, 38, 49 and 56). The top 5 frequencies hold **95%** of its energy. The memorizing model's spectrum is flat, with 15% in its top 5.
- **Ablation:** rebuilding the embedding from only those **4 of 56 frequencies** keeps **≥99%** test accuracy. Keeping 30 *random* frequencies gives about 25%.

### 3. Less data means a longer wait

Eight runs with 20% to 70% of all pairs used for training, split across both GPUs, each stopped once test accuracy reaches 99%. There is one run (one seed) per fraction, so treat individual numbers as rough; the trend is the result.

| Training data | Train acc ≥ 99% | Test acc ≥ 99% | Delay |
| --- | --- | --- | --- |
| 70% | step 200 | step 200 | none |
| 60% | step 200 | step 300 | 100 steps |
| 50% | step 300 | step 600 | 300 steps |
| 40% | step 200 | step 1,500 | 1,300 steps |
| 35% | step 200 | step 2,100 | 1,900 steps |
| 30% | step 200 | step 9,800 | 9,600 steps |
| 25% | step 200 | not within 20,000 | > 19,800 steps |
| 20% | step 200 | not within 20,000 | > 19,800 steps |

Memorization always takes about 200 steps. The delay before generalizing grows from nothing at 70% data to about 10,000 steps at 30%. Below 30%, the model hadn't generalized after 20,000 steps. With plenty of data, the general solution wins right away, and "grokking" looks like ordinary learning. With little data, memorizing is relatively cheap, and weight decay needs far longer to make the general solution win.

The delay also depends on the random seed: the 30% run grokked at step 11,700 in experiment 1 (seed 0) and at step 9,800 here (seed 1).

## Run it

Open the notebook ([`grokking.ipynb`](grokking.ipynb)) on a machine with CUDA GPUs. It was built for and run on a **Kaggle 2× Tesla T4** kernel. The notebook stops with a clear error if no GPU is found, and it falls back to a single GPU if only one is present.

- Experiments 1 and 2: about 8 minutes on 2× T4
- Experiment 3: about 9 minutes on 2× T4

Requirements: `torch` and `matplotlib` (both preinstalled on Kaggle).

## Setup details

| Setting | Value |
| --- | --- |
| Task | `[a, b, =] → (a + b) mod 113`, all 12,769 pairs |
| Model | 1-layer transformer, 4 heads, d_model 128, MLP 512, no LayerNorm, 227k params |
| Training | full-batch AdamW, lr 1e-3, betas (0.9, 0.98), 10-step warmup, float64 loss |
| Measurement | metrics logged every 100 steps, so step numbers are accurate to ±100 |
| Multi-GPU | runs are pinned to devices and stepped in one loop, so both GPUs work in parallel without multiprocessing. The model is tiny, so Python launch overhead, not GPU compute, limits speed |

## Try next

- Replace `+` with `-`, `*`, or `a² + b²` in `make_data`. Which operations grok, and how fast?
- Sweep weight decay (0.1, 0.3, 3.0), or swap it for dropout.
- Replace the transformer with an MLP on one-hot inputs. Does it find the same frequencies?

## License

MIT License. Copyright (c) 2026 cjhirwa
