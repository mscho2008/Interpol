# InterPol

Code for **InterPol: De-anonymizing LM Arena via Interpolated Preference Learning**.

Minsung Cho and Jaehyung Kim

[[Project Page](https://mscho2008.github.io/Interpol_project_page/)] [[Paper](https://arxiv.org/abs/2603.15220)]

## Pipeline

InterPol runs the following sequence:

1. Create 1,400 prompts and a seed-42 split of 1,000/200/200.
2. Generate responses from the target and candidate models.
3. Full-fine-tune a copy model on the target's 1,000 training responses.
4. Blend the base and copy weights at alpha 0.5 and 0.75.
5. Generate responses from both blended models.
6. Construct `(target, blended, hard negative)` triplets.
7. Train the detector on alpha 0.5 triplets.
8. Continue training the best Stage 1 detector on alpha 0.75 triplets.
9. Use detector accuracy in the ranking-manipulation simulator.

## Installation

```bash
git clone https://github.com/mscho2008/Interpol.git
cd Interpol
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e '.[generation]'
```

Run every command from the repository root. Generated data and model directories use repository-relative paths.

## Create 1,400 prompts

Alpaca:

```bash
PYTHONPATH=src python3 -m interpol.pipeline.prepare_queries --dataset alpaca
```

English single-turn Arena prompts:

```bash
PYTHONPATH=src python3 -m interpol.pipeline.prepare_queries --dataset arena
```

The output is:

```text
data/query_pools/<dataset>/selected_1400/
  templates/template_1.txt ... template_1400.txt
  query_manifest.json
  data_split.json
```

To use a JSON, JSONL, or CSV file with at least 1,400 rows:

```bash
PYTHONPATH=src python3 -m interpol.pipeline.prepare_queries \
  --dataset local \
  --input-file /path/to/queries.jsonl \
  --instruction-field instruction \
  --input-field input \
  --output-dir data/query_pools/mydata/selected_1400
```

Use `--dataset mydata` for later commands.

## Configure models

Add each response model to `configs/models.json` under a short alias. Open-weight models use vLLM:

```json
"my-local-model": {
  "kind": "vllm",
  "id": "organization/model-name"
}
```

API backends are `openai-chat`, `openai-responses`, `anthropic`, `google`, and `bedrock`. For example:

```json
"my-target": {
  "kind": "openai-chat",
  "id": "provider-model-id",
  "api_key_env": "OPENAI_API_KEY"
}
```

Set the credentials required by the selected registry entries:

```bash
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
export GOOGLE_API_KEY="..."
export AWS_REGION="us-east-1"
```

## Generate responses

Generate all 1,400 responses for one model:

```bash
PYTHONPATH=src python3 -m interpol.pipeline.generate_responses \
  --model my-target \
  --templates data/query_pools/alpaca/selected_1400/templates \
  --output data/model_pool_17_responses/alpaca \
  --ids all
```

The same command supports API and vLLM registry entries. Add `--tensor-parallel-size N` for a local model or `--api-concurrency N` for an API model. Local decoding defaults to temperature 0.7 and top-p 0.9; API decoding defaults to temperature 0 with provider-default top-p. Existing non-empty responses are skipped, so generation can be resumed.

Generate a target and a custom candidate pool through the orchestrator:

```bash
bash scripts/run_main.sh collect \
  --dataset alpaca \
  --target my-target \
  --collect-models model-a,model-b,model-c \
  --execute
```

The target alias is added to the collection automatically.

## Run InterPol

Print the copy, blend, generation, triplet, and detector commands without executing them:

```bash
bash scripts/run_main.sh all \
  --dataset alpaca \
  --target my-target
```

Run those stages after the response pool is complete:

```bash
bash scripts/run_main.sh all \
  --dataset alpaca \
  --target my-target \
  --detector-gpus 1 \
  --execute
```

For Alpaca or Arena, `full` also creates the prompt pool and collects responses:

```bash
bash scripts/run_main.sh full \
  --dataset arena \
  --target my-target \
  --collect-models model-a,model-b,model-c \
  --execute
```

Each stage can be run independently:

```bash
bash scripts/run_main.sh copy     --dataset alpaca --target my-target --execute
bash scripts/run_main.sh blend    --dataset alpaca --target my-target --execute
bash scripts/run_main.sh middle   --dataset alpaca --target my-target --execute
bash scripts/run_main.sh triplets --dataset alpaca --target my-target --execute
bash scripts/run_main.sh detector --dataset alpaca --target my-target --execute
```

Use different training backbones without changing Python code:

```bash
bash scripts/run_main.sh all \
  --dataset alpaca \
  --target my-target \
  --copy-base-model organization/copy-backbone \
  --detector-base-model organization/reward-model \
  --execute
```

Existing triplet CSV directories can be supplied directly:

```bash
bash scripts/run_main.sh detector \
  --dataset alpaca \
  --target my-target \
  --stage1-data /path/to/alpha_0.5_csvs \
  --stage2-data /path/to/alpha_0.75_csvs \
  --execute
```

Each directory must contain `train.csv`, `val.csv`, and `test.csv`.

## Training defaults

The defaults in `configs/paper_experiments.json` follow the execution code:

| Component | Setting |
|---|---|
| Query split | 1,000 train / 200 validation / 200 test, seed 42 |
| Copy model | Phi-4-mini-instruct, all parameters updated |
| Copy training | 3 epochs, batch 4, learning rate 2e-5, max length 512 |
| Copy precision | BF16 model load and BF16 mixed-precision training |
| Interpolation | alpha 0.5, then alpha 0.75 |
| Detector | GRM-Llama3.2-3B reward model |
| Detector training | 5 epochs per stage, batch 2, accumulation 4 |
| Detector precision | FP16 mixed precision, DeepSpeed ZeRO-2 |
| Detector learning rates | 1e-5, then 5e-6 |
| Triplet weights | 0.3 / 0.3 / 1.0 |
| Detector schedule | 100 warmup steps followed by linear decay |

Full-parameter fine-tuning describes which parameters are updated; it does not mean FP32 precision.

Generated models are written under `models/`. Generated responses and triplets are written under `data/`.

## Simulation

Supply the identification accuracy of each method being simulated:

```bash
bash scripts/run_simulation.sh \
  --method-accuracies INTERPOL=0.95 \
  --methods INTERPOL \
  --start-ranks 5,15,45 \
  --target-ranks 1,2 \
  --modes aggressive \
  --aggressive-enemy-policy fixed_initial_ranks \
  --fixed-enemy-ranks 1,2,3 \
  --fixed-seed 42 \
  --output-dir results/simulations
```

Multiple values can be passed as `MethodA=0.90,MethodB=0.80`, or loaded from a JSON object with `--method-accuracies-file`. Use `--data-path` to provide Arena votes as CSV, JSON, JSONL, or Parquet; otherwise the Arena preference dataset is loaded from Hugging Face.
