# data-designer-retrieval-sdg

Generate synthetic retrieval data with Data Designer through two pipelines:

- **Text QA:** generate question-answer pairs from text documents, deduplicate
  questions, score quality, and convert the result for retrieval training.
- **Multimodal:** generate queries and graded supporting sources from text,
  images, or mixed collections, then export a portable retrieval bundle.

Text QA retains its existing functionality, CLI, and package-root Python API.
Its implementation lives in `text_qa/`; the new pipeline lives in `multimodal/`.

## Installation

### Data Designer 1.2 and later

Use Python 3.11 or later. From the repository root, install the plugin in a
fresh environment and verify both pipelines without model credentials.

```bash
uv venv --python 3.12 .venv-retrieval
source .venv-retrieval/bin/activate
uv pip install ./plugins/data-designer-retrieval-sdg
data-designer-retrieval-sdg convert --seed 7 --print-resolved-config
python -m data_designer_retrieval_sdg.multimodal --help
```

The conversion command should print `seed: 7`. For semantic combinations of
section summaries, install `'./plugins/data-designer-retrieval-sdg[multimodal]'`.

The published 0.3.0 wheel requires Pydantic below 2.14. With Data Designer
1.2.0, an unpinned index install can fall back to 0.2.1, which lacks
`retrieval-structured` and the multimodal API. Use the source install above
until a compatible wheel is available.

### Existing Data Designer 0.9.7 environments

Keep the original environment and checkout for interrupted runs. Multimodal
resume verifies code and dependency versions. After upgrading, use a new
output directory. See [Resume an Interrupted Run](docs/multimodal.md#resume-an-interrupted-run).

To install the previous release in a separate environment, pin both packages.

```bash
uv pip install \
  --default-index https://pypi.org/simple/ \
  --index https://nvidia-nemo.github.io/DataDesignerPlugins/simple/ \
  'data-designer==0.9.7' 'data-designer-retrieval-sdg==0.3.0'
```

### Development

Run `make sync` from the repository root and prefix commands with `uv run`.
Use `make test-retrieval-wheel` to build a wheel and check its installed
entry points and conversion CLI in an isolated Data Designer 1.2.0 environment.

## Choose a Pipeline

Start with the guide for your task:

| Goal | Documentation |
| --- | --- |
| Compare inputs, outputs, and execution models | [Retrieval Synthetic Data Generation](docs/index.md) |
| Generate question-answer pairs from text files | [Generate Text QA Data](docs/text-qa.md) |
| Try multimodal generation with a prepared NVIDIA hardware page | [Create Your First Retrieval Bundle](docs/first-run.md) |
| Generate queries from your own text and images | [Generate Retrieval Data From Text and Images](docs/multimodal.md) |
| Configure multimodal inputs, model roles, and planning | [Multimodal Configuration Reference](docs/multimodal-reference.md) |
| Understand evidence, views, and evaluation limits | [Understand Multimodal Retrieval Data](docs/multimodal-concepts.md) |

Text QA uses `data-designer-retrieval-sdg generate` and `convert`. Multimodal uses
`python -m data_designer_retrieval_sdg.multimodal --config sdg.yaml`.
Both expose Python APIs. The pipelines have different configuration and output
contracts; use the guide for the pipeline you choose.

## Registered Plugins

Installation registers these Data Designer plugins:

| Name | Type | Purpose |
| --- | --- | --- |
| `document-chunker` | Seed reader | Chunk a directory of text files, optionally bundling documents. |
| `embedding-dedup` | Column generator | Deduplicate questions using embedding cosine similarity. |
| `retrieval-structured` | Column generator | Accept one complete bare or JSON-fenced object with schema validation and bounded corrections. |

Source extraction, hard-negative mining, and fine-tuning are separate steps.
Optional sample review against original sources can help improve generation for
your corpus. Model judgments are not independent ground truth.
