# Where Do VLMs Lose Spatial Information?

Qwen2.5-VL-3B-Instruct answers left/right questions almost perfectly and front/behind
questions almost never. We probe every language-model layer to see whether the depth
relation is present in the hidden states, pick a layer set from the probe curve with a
rule fixed in advance, and fine-tune only those layers with LoRA on automatically
labelled COCO questions.

Final result: the depth relation is linearly decodable from layer 19 to the last layer
(probe accuracy at least 98%, and 1.0 from layer 23 on) while the model gets 0.5% of What'sUp
depth questions right. LoRA on 11,996 COCO questions repairs this wherever it is applied:
86.8% depth accuracy with the probe-selected last 8 blocks, and 100% with all 36 blocks or
with 8 random blocks, without hurting lateral accuracy, VSR or POPE. The probe-selected
blocks are not the best choice, and probes on the fine-tuned models are almost unchanged:
fine-tuning changed the readout, not the representation.

| Model | What'sUp (%) | lateral | depth | VSR zeroshot test | POPE random | POPE F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 50.00 | 99.51 | 0.49 | 81.83 | 88.27 | 86.85 |
| LoRA targeted (blocks 28-35) | 93.38 | 100.00 | 86.76 | 82.08 | 90.97 | 90.26 |
| LoRA all 36 blocks | 100.00 | 100.00 | 100.00 | 80.44 | 90.67 | 89.88 |
| LoRA 8 random blocks | 100.00 | 100.00 | 100.00 | 82.32 | 89.87 | 88.91 |

Random blocks beat the targeted blocks on What'sUp depth by +13.24 pp, 95% CI [+8.82, +17.66].
No adapter changes VSR (every interval includes zero). Intervals are paired bootstraps over
image groups (object pairs for What'sUp), 2,000 draws. Each adapter was trained once.

The milestone adapter (targeted blocks, an earlier 2,864-question dataset) reached 60.78%
depth accuracy; its tables are in `results/evaluation_milestone_vision_fp32/`.
Full tables, predictions, probe curves and training logs are under [`results/`](results/);
decisions and observed facts are in [NOTES.md](NOTES.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Model runs need a 16 GB GPU; we use a Colab T4 through the notebooks below. On Colab,
install without torch so the preinstalled CUDA build stays (`grep -v '^torch' requirements.txt`),
and run `pip uninstall -y torchao` (it blocks peft). Offline tests:

```bash
python -m unittest discover -s tests -v
```

Shared settings (model id, pixel limits, prompts, answer options, seed) live in
`configs/base.yaml`. Every script reads and writes under one root: the repo folder locally,
`/content/drive/MyDrive/spatial_probe/` on Colab. Paths below are relative to that root.

## Pipeline

Run the steps in this order. Each one is `python -m src.<module>`.

**1. Baseline and hidden states on What'sUp**

```bash
python -m src.data.whatsup          # download Controlled Images B (408 photos) and check it
python -m src.extract_hidden        # predictions, metrics and last-token hidden states per layer
```

Writes `results/preds/base_whatsup.csv`, `results/metrics/base_whatsup.json`,
`results/hidden/base_whatsup_last.npy`.

**2. Probes and layer selection**

```bash
python -m src.probe                 # linear probe per layer and task, shuffled-label controls
python -m src.select_layers         # applies the frozen rule, writes results/probes/selected_layers.json
```

The rule (cases A/B/C) is in the `select_layers` docstring. For the base model it is case B:
S = layers 29-36, PEFT blocks 28-35. The file refuses to overwrite itself.

**3. Training questions from COCO**

```bash
python -m src.data.coco_spatial exclude                                   # COCO ids used by VSR/POPE
python -m src.data.coco_spatial pairs --split val2017
python -m src.data.coco_spatial pairs --split train2017 --max-images 12000   # 1500 for the milestone set
python -m src.data.coco_spatial download --split val2017                  # and train2017
python -m src.data.coco_spatial depth --split val2017                     # Depth Anything V2, and train2017
python -m src.data.coco_spatial check-depth --split val2017               # confirms larger = closer
python -m src.data.coco_spatial questions --splits val2017 train2017
```

Writes `data/coco_spatial/{train,val}.jsonl` and `stats.json`. Left/right comes from box
centres, front/behind from median predicted depth per object; images that appear in VSR or
POPE are excluded, and the script asserts it. Settings are in `configs/coco_spatial.yaml`.

**4. LoRA: targeted blocks and two controls**

```bash
python -m src.train_lora --config configs/lora_targeted.yaml               # probe-selected blocks 28-35
python -m src.train_lora --config configs/lora_all.yaml                    # control: all 36 blocks
python -m src.train_lora --config configs/lora_random.yaml                 # control: 8 random blocks
python -m src.train_lora --config configs/lora_targeted.yaml --max-examples 200   # smoke test
```

LoRA r=16 on q/k/v/o of the chosen blocks only, answer-only loss, one epoch. The three runs
share data, data order and seed. Writes
`runs/<run_name>/{adapter/, train_log.csv, val_curve.csv, config.yaml, lora_modules.txt}`,
checkpoints every 200 steps and resumes if interrupted. Colab launcher:
[notebooks/train_lora.ipynb](notebooks/train_lora.ipynb). The logs of the three final runs
are in `results/training_final/`.

**5. Hand check of the training labels**

```bash
python -m src.data.coco_spatial handcheck                                 # fixed 200-question sample
python -m src.handcheck --input data/coco_spatial/handcheck_sample.jsonl \
  --image-root data --evidence-dir data/coco_spatial                      # builds handcheck/gallery.html
python -m src.handcheck_summary                                           # combines the reviewers' exports
```

Open the gallery in a browser, review your range (A #1-67, B #68-134, C #135-200), export
the JSON. Milestone result: 86% of labels accepted (lateral 95%, depth 77%). Details in
[handcheck/README.md](handcheck/README.md).

**6. Evaluation and comparison**

```bash
python -m src.data.prepare --dataset vsr                                  # annotations + referenced COCO images
python -m src.data.prepare --dataset pope

python -m src.eval --dataset whatsup
python -m src.eval --dataset vsr  --variant zeroshot --split test --annotations data/vsr/zeroshot/test.jsonl --image-root data/coco
python -m src.eval --dataset pope --variant random --annotations data/pope/coco_pope_random.json --image-root data/coco
# repeat each with --adapter runs/<run_name>/adapter --model-name <run_name>
# for lora_targeted, lora_all and lora_random

python -m src.stats --baseline results/metrics/base_*.json --adapter results/metrics/lora_targeted_*.json --out results/comparisons/lora_targeted_vs_base
# one adapter against another (here random against targeted):
python -m src.stats --adapter-baseline --baseline results/metrics/lora_targeted_*.json --adapter results/metrics/lora_random_*.json --out results/comparisons/lora_random_vs_targeted
```

`--limit 8` on `eval` gives a smoke run. The evaluator runs the vision encoder in fp32
(fp16 produced non-finite scores on the T4) and the language model in fp16, for every model.
Colab notebooks: [notebooks/evaluate_final.ipynb](notebooks/evaluate_final.ipynb) for the
three final adapters, [notebooks/evaluate.ipynb](notebooks/evaluate.ipynb) for the milestone.
Final results are in `results/evaluation_final/`.

**7. Probing the fine-tuned models**

```bash
python -m src.extract_hidden --adapter runs/lora_targeted/adapter --model-name lora_targeted
python -m src.probe --model-name lora_targeted
# repeat for lora_all and lora_random
```

Colab notebook: [notebooks/probe_adapters.ipynb](notebooks/probe_adapters.ipynb). Probe curves
and summaries are in `results/probing_final/`.

**8. Report figures**

```bash
python report/make_figures.py       # rebuilds report/figures/ from the files under results/
```

## Repo map

```text
configs/              base.yaml (shared), coco_spatial.yaml, lora_targeted.yaml, lora_all.yaml, lora_random.yaml
src/common.py         config, paths (local or Drive), seeding
src/model_utils.py    model loading, prompt, option scoring, adapter loading
src/data/whatsup.py   What'sUp download and checks
src/extract_hidden.py baseline predictions + hidden states
src/probe.py          per-layer linear probes
src/select_layers.py  layer-selection rule
src/data/coco_spatial.py  COCO training questions and the hand-check sample
src/train_lora.py     LoRA training
src/handcheck.py      review gallery;  src/handcheck_summary.py combines the exports
src/data/{vsr,pope,prepare}.py  evaluation data
src/eval.py           baseline/adapter evaluation;  src/stats.py paired comparison
notebooks/            train_lora, evaluate (milestone), evaluate_final, probe_adapters (Colab)
report/               make_figures.py and the report figures it builds
results/evaluation_final/   final predictions, metrics and comparisons for the three adapters
results/probing_final/      probe curves of the three fine-tuned models
results/training_final/     training and validation logs of the three final runs
results/milestone/    probing, data, training and hand-check artifacts for the milestone
results/evaluation_milestone_vision_fp32/  base-model and milestone predictions, metrics and comparisons
tests/                offline tests (fake model, synthetic images)
docs/INTEGRATION.md   interfaces between the three parts
```

## Team

| | Owns |
| --- | --- |
| Siddharth Paul | model_utils, What'sUp, hidden-state extraction, probes, layer selection |
| Vito Rizzuto | repo setup, COCO question generator, LoRA training, hand-check sample, final evaluation, adapter probing, report figures |
| Connor Cihula | VSR/POPE loaders, evaluation, paired comparison, hand-check gallery |
