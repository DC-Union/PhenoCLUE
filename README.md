# PhenoCLUE

## Install / 安装

```bash
cd PhenoCLUE
uv sync
```

## Prepare materials / 准备材料

1. **HPO ontology / HPO 本体**: `Data/hp.json`（可用 `--hpo PATH` 指定其他文件）。
2. **Disease master / 疾病主数据**: `Data/disease_clinical_descriptions_with_noise.json`（可用 `--diseases PATH` 指定其他文件）。

If the disease master is missing, prepare `Data/phenotype.hpoa`, `Data/hp.json`, the synonym table under `Data/` and a TeaBERT model, then run:

如果缺少疾病主数据，准备上述文件及 TeaBERT 模型后，在 `PhenoCLUE/` 下依次运行：

```bash
uv sync --extra prepare
uv run python -m phenoclue prepare-clinical-descriptions
uv run python -m phenoclue prepare-synonym-profiles
uv run python -m phenoclue prepare-noise-diseases --model /path/to/teabert
```

## Build benchmarks / 构建基准

```bash
uv run python -m phenoclue build-concept
uv run python -m phenoclue build-disease
```

Add `--limit 20` for a quick run. / 快速试跑可加 `--limit 20`。

## Evaluate / 评测

Use any OpenAI-compatible chat-completions endpoint. Provide the model id with `--model-name`; put the API key in `OPENAI_API_KEY` (or choose another variable with `--api-key-env`); optionally set `OPENAI_BASE_URL` or `--base-url`.

支持任意 OpenAI-compatible 接口：用 `--model-name` 指定模型；API key 放在 `OPENAI_API_KEY`（或通过 `--api-key-env` 指定其他环境变量）；接口地址用 `OPENAI_BASE_URL` 或 `--base-url` 指定。

```bash
# Preview without API calls / 预检（不调用 API）
uv run python -m phenoclue evaluate \
  --benchmark artifacts/benchmarks/concept_understanding.jsonl \
  --model-name <model-id> --dry-run

# Evaluate / 正式评测
uv run python -m phenoclue evaluate \
  --benchmark artifacts/benchmarks/concept_understanding.jsonl \
  --model-name <model-id> \
  --base-url <api-base-url> \
  --output artifacts/results/concept_results.jsonl
```

For provider-specific request options, pass a JSON object via `--request-kwargs`, e.g. `--request-kwargs '{"temperature": 0}'`.
如需传递接口特定参数，可用 `--request-kwargs`，例如 `--request-kwargs '{"temperature": 0}'`。

For the disease benchmark, replace `--benchmark` with `artifacts/benchmarks/phenotype_to_disease.jsonl`.
疾病推断评测只需将 `--benchmark` 换成 `artifacts/benchmarks/phenotype_to_disease.jsonl`。

## Analyze / 分析结果

```bash
uv run python -m phenoclue analyze \
  --results artifacts/results/concept_results.jsonl \
  --output-dir artifacts/reports
```

**Outputs / 输出位置**: `artifacts/benchmarks/`、`artifacts/results/`、`artifacts/reports/`
