# latentR

`latentR` studies whether four visual latent updates improve answer accuracy with Qwen2.5-VL-7B-Instruct. This repository contains two experiments with different state representations, training data and answer inputs.

## VisualProbe · alternating SFT · 2026-12-16

[中文研究交接与复现步骤](docs/visualprobe-handoff-2026-12-16.md) · [Training code](visualprobe/) · [Paired results](results/visualprobe/summary.json)

A selector chooses a quadrant from a thumbnail and a frozen child policy picks a smaller region. Four zoomed crops update the full-image visual grid. The answer model receives the question and the final grid, with no separate image bypass. After one answer-LoRA epoch, we relabel all four routes, update the quadrant selector once and continue answer training. The controls use the original selector or a whole-image grid. All three arms share the same answer initialization, 4,194,304-pixel cap and 278 answer updates. The crop arms use additional visual computation. This experiment uses supervised training only.

| Evaluation | Whole SFT | Fixed SFT | Alternating SFT | Alternating − whole, pp (paired 95% CI) |
|---|---:|---:|---:|---:|
| VisualProbe test | 220/577 | 218/577 | 222/577 | +0.35 [−1.73, +2.43] |
| V* | 154/191 | 155/191 | 159/191 | +2.62 [−0.52, +6.28] |
| HRBench-4K | 570/800 | 576/800 | 576/800 | +0.75 [−0.39, +1.97] |
| HRBench-8K | 522/800 | 518/800 | 513/800 | −1.125 [−2.76, +0.38] |

All four intervals include zero. These single-seed results come from the original two-GPU run. The portable implementation reproduced the split and recomputed the metrics from 2,368 archived predictions. A full retraining with this release is still outstanding.

Run from the repository root on Linux with Python 3.11, a compatible CUDA build of PyTorch and local data. The [handoff](docs/visualprobe-handoff-2026-12-16.md) specifies the input revisions, JSONL schema, checkpoints and resume behavior. The script accepts `WORKERS=1`, `2` or `4` on one node. Use a separate working directory for each experiment.

```bash
python -m pip install -r visualprobe/requirements.txt
python -m unittest discover -s tests -p 'test_v*.py' -v
CUDA_VISIBLE_DEVICES=0,1 WORKERS=2 bash visualprobe/run_5090.sh \
  /path/to/Qwen2.5-VL-7B-Instruct /path/to/VisualProbe_train \
  /path/to/benchmarks.json runs/vp
```

## Zebra-CoT · latent SFT, R0 and R3

`latentR` trains a four-step visual latent policy on top of Qwen2.5-VL-7B-Instruct. First, supervised fine-tuning (SFT) trains the latent update head and an answer-side LoRA adapter. Stepwise reinforcement learning (R3) then freezes the adapter and trains the update head using the final answer reward, immediate gains and counterfactual advantages. R0 uses the same starting checkpoint and only the terminal reward.

### Model and training objective

A frozen vision encoder turns a 448 × 448 thumbnail into 256 initial latent vectors. For each of four steps, the frozen backbone reads the original image, the question and the current latent state. A shared `LayerNorm → Linear(3584, 16) → tanh` head writes a residual in a fixed PCA basis. The answer is computed in a fresh forward pass. During training it receives the question and the current latent state (interface N). During the reported evaluation it receives the original image as well (interface B).

| Stage | Updated parameters | Data and supervision |
|---|---|---|
| SFT | Shared update head and rank-8 attention LoRA (α = 16) | One epoch on 182,384 Zebra-CoT examples, cross-entropy on final answer tokens |
| R0 | Shared update head | One epoch on 55,076 image-choice questions, terminal correctness |
| R3 | Shared update head | Same questions and order, terminal correctness plus the two signals below |

R3 samples eight four-step trajectories per question. At steps 2–4 the immediate gain is the change in log probability of the correct option under N. At every step the counterfactual advantage compares the chosen action to four alternative actions sampled from the collection policy. Each branch recomputes all remaining steps using its own state and the policy mean. The per-step advantage adds the normalized gain and counterfactual terms with weights 0.1 and 0.5. REINFORCE updates are regularized toward the SFT head and constrained by a joint-Gaussian KL check. Evaluation uses mean actions throughout. See `latentr/rollouts.py`, `latentr/rl_math.py` and `latentr/policy.py`.

### Run

Use a Linux CUDA environment with Python 3.11 or newer and a compatible PyTorch build. The reference run used four GPUs. The commands run from the repository root. Supply a local Qwen2.5-VL-7B-Instruct snapshot (reference revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`) and a Zebra-CoT dataset directory containing the task directories and their `train-*.parquet` files.

```bash
python -m pip install -r requirements.txt
export LATENTR_MODEL=/path/to/Qwen2.5-VL-7B-Instruct
export ZEBRA_DATA=/path/to/Zebra-CoT
export LATENTR_WORK="$PWD/runs"
python -m latentr.pack
python -m latentr.select_pool
torchrun --standalone --nproc-per-node=4 -m latentr.sft
python -m latentr.rl --bootstrap
torchrun --standalone --nproc-per-node=4 -m latentr.rl
```

The data packer writes the question, problem images and final answer into local SQLite shards. Pool selection accepts unambiguous image-choice examples and checks image hashes against the evaluation sets. The reference pool contains 21,899 visual jigsaws, 19,677 chess questions, 3,500 mazes and 10,000 Tetris questions. Its exact file digest is in `results/pool_summary.json`.

The SFT entry point trains the answer-only arm used to initialize both RL policies. Its final checkpoint is `runs/sft/results/answer_only_s0.pt`. The optional bootstrap command performs the first RL update on four questions and checks that zero-noise rollout recovers the SFT latent state. The next command resumes both arms from the saved cursor. The default run root is `runs/`. It holds the raw-data index, optimizer checkpoints and final weights. Model weights, training examples and per-question predictions are supplied or generated locally.

### Evaluate

Create a manifest mapping dataset names to JSONL files. Paths in the manifest are relative to the manifest file. Each image path is relative to its JSONL file. Example manifest and example row schema follow.

```json
{"dev":"dev.jsonl", "vstar":"vstar.jsonl", "hrbench_4k":"hrbench_4k.jsonl", "hrbench_8k":"hrbench_8k.jsonl", "mmvp":"mmvp.jsonl"}
```

```json
{"id":"question-1", "question":"Which object is on the left?", "options":["A cup", "A book"], "answer_letter":"B", "image":"images/example.png", "image_sha256":"<64 hex characters>", "group":"image-1"}
```

MMVP rows also require a `pair_id` shared by exactly two questions. Both answers in a pair must be correct. The evaluation script writes per-question predictions, accuracies and paired group-bootstrap intervals. Use `--arms SFT` to score the supervised checkpoint before running RL.

```bash
python -m latentr.evaluate /path/to/manifest.json --arms SFT R0 R3 --interface B
```

### Reference results

Single seed, final checkpoints, interface B. The three columns share the same SFT initialization and answer readout. Each RL arm trained for 13,769 optimizer batches. R3 showed no consistent accuracy gain across these five evaluations.

| Evaluation | Units | SFT | R0 | R3 |
|---|---:|---:|---:|---:|
| Dev | 151 questions | 57.62% | 58.28% | 58.28% |
| V* | 191 questions | 82.72% | 82.20% | 81.68% |
| HRBench-4K | 800 questions | 73.88% | 74.00% | 74.00% |
| HRBench-8K | 800 questions | 63.63% | 63.75% | 63.63% |
| MMVP | 150 pairs | 52.00% | 52.00% | 52.67% |

`results/final_summary.json` contains the original aggregate scores, correct counts and 95% paired bootstrap intervals. They describe evaluation-set sampling for one seed. The original evaluation used four ranks and saved baseline predictions. The release evaluator recomputes each selected arm on one GPU. CPU checks can be run with `python -m pytest tests` after installing pytest.
