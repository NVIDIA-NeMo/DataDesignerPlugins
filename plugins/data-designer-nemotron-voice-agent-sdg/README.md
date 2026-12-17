# data-designer-nemotron-voice-agent-sdg

[NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner) column generators
for **validated generation**, first built for Nemotron voice agent training data:
produce a candidate, check it with your own Python validators, and feed what is
wrong back to the model. Benchmark- and domain-agnostic: the validators, prompts,
tools and rules are yours.

| column type | what it does |
| --- | --- |
| `repair-until-valid` | generate, parse, run validators; on errors re-ask with the errors (fresh repair prompt by default, or Data Designer's own correction loop with `feedback="dd_correction"`) up to `max_attempts`; keep a per-attempt trace |
| `critique-and-rewrite` | a judge (Data Designer `Score` rubrics or a JSON verdict) critiques a candidate; below the bar a rewrite model revises it from the critique; a rewrite must pass the validators before it is judged again; up to `max_rewrites`, optionally sharing one attempt budget with an upstream repair column (`budget_from`) |
| `staged-repair` | generate in ordered stages (e.g. an account, then a caller grounded in it); a stage's own errors retry that stage; failed final checks or a judge critique are routed by your `route_fn` to the stage that owns the fault, and redoing an earlier stage discards and restarts the later ones, under per-stage budgets |
| `simulated-conversation` | a multi-agent conversation (e.g. an agent with tools and a simulated user): each role gets a chat client on Data Designer models (`RoleModel.complete(messages, tools)`), and your `runner` owns the turn logic; a reference `basic_conversation` runner is included; `roles={}` makes a model-free step (replay, checks, admission) |

All four reuse Data Designer's secure Jinja2 prompt rendering, response recipes and
`ModelFacade` (retries, throttling, usage tracking). The validating columns write a
side-effect trace column (`{name}__repair_trace`, `{name}__critique_trace`,
`{name}__staged_trace`).

Requires Python 3.10+ and `data-designer>=0.9.3,<2` (tested with 0.9.3, 0.9.7, 0.10.0 and 1.2.0).

One processor (`PluginType.PROCESSOR`) is included too:

| processor type | what it does |
| --- | --- |
| `dedup-filter` | runs after generation, over the whole dataset. It flags or drops (`action`) rows that repeat (exact match on normalized `fields`), nearly repeat (token Jaccard or `difflib` ratio with no model, or cosine over a Data Designer embedding alias), or match a held-out set (a file or a `module:attr` loader). Your `checks` callables add domain rules. Each row gets a JSON trace of every reason; dropped rows are kept in `processors-files/{name}.parquet` |

```python
from data_designer_nemotron_voice_agent_sdg.config import DedupFilterProcessorConfig

builder.add_processor(
    DedupFilterProcessorConfig(
        name="dedup",
        fields=["question"],
        near={"threshold": 0.8},                       # no model needed
        heldout={"path": "heldout.jsonl"},             # or {"loader": "my_pkg.data:heldout_records"}
        action="drop",
    )
)
```

## Installation

```bash
uv add data-designer data-designer-nemotron-voice-agent-sdg
```

From a checkout of this directory: `uv pip install -e .` (or `pip install -e .`).

Installing registers the four columns and the processor under Data Designer's
`data_designer.plugins` entry point; Data Designer discovers them on import.

## Quick start

A support reply for a made-up online retailer's help desk, repaired until it
passes a rule, then judged:

```python
import data_designer.config as dd
from data_designer.interface import DataDesigner
from data_designer_nemotron_voice_agent_sdg.config import CritiqueAndRewriteColumnConfig, RepairUntilValidColumnConfig


def spoken(reply, row):                     # fn(candidate, row) -> list of error messages
    return ["no markdown: the reply is spoken"] if "*" in reply else []


builder = dd.DataDesignerConfigBuilder()
builder.add_column(
    dd.SamplerColumnConfig(
        name="question",
        sampler_type=dd.SamplerType.CATEGORY,
        params=dd.CategorySamplerParams(values=["Where is my order?", "Can I get a refund?"]),
    )
)
builder.add_column(
    RepairUntilValidColumnConfig(
        name="reply",
        model_alias="openai-text",
        prompt="You are a help desk agent. Answer the caller in one or two spoken sentences: {{ question }}",
        parser=str.strip,                   # callables or "package.module:function" strings
        validators=[spoken],
        max_attempts=3,
    )
)
builder.add_column(
    CritiqueAndRewriteColumnConfig(
        name="reply_final",
        target_column="reply",
        judge_model_alias="openai-text",
        model_alias="openai-text",
        judge_prompt="Rate this help desk reply to '{{ question }}':\n{{ candidate }}",
        scores=[dd.Score(name="Helpful", description="Does it help the caller?", options={1: "no", 3: "partly", 5: "yes"})],
        min_score=4,
        parser=str.strip,
        validators=[spoken],
        budget_from="reply",                # repairs and rewrites share one budget
        max_rewrites=4,
    )
)
results = DataDesigner().create(builder, num_records=5)
```

A validator may also return `(new_candidate, errors)` to complete or normalize the
candidate (e.g. write fields the model must not own), or raise `StopRepair(errors)`
for errors that belong upstream. Prompts given as callables receive a context dict
(row columns plus `prompt`, `errors`, `previous`, `raw`, ...). The full reference
is [docs/index.md](docs/index.md).

## Recipes

Runnable, self-contained recipes on a made-up customer support desk
([catalog](docs/recipes/README.md)):

| recipe | shows |
| --- | --- |
| [validated_scenario_generation.py](docs/recipes/validated_scenario_generation.py) | `repair-until-valid` with policy validators, then a rubric `critique-and-rewrite` |
| [staged_scenarios.py](docs/recipes/staged_scenarios.py) | `staged-repair`: a failure routed back to the stage that owns it |
| [critique_and_rewrite.py](docs/recipes/critique_and_rewrite.py) | a JSON-verdict judge with a shared attempt budget |
| [simulated_conversation_trajectories.py](docs/recipes/simulated_conversation_trajectories.py) | `simulated-conversation` with a user simulator, an agent and tools, then replay, judge and admission |
| [replay_verified_sft_export.py](docs/recipes/replay_verified_sft_export.py) | admitted conversations, replayed again, to SFT JSONL |

```bash
uv run docs/recipes/staged_scenarios.py --model-alias openai-text --num-records 5
```

## Tests

No network or model: the tests run Data Designer against an in-process
OpenAI-compatible stub (`data_designer_nemotron_voice_agent_sdg.testing.StubEndpoint`), including
every recipe end to end with `DataDesigner.create`.

```bash
uv run pytest tests        # or: cd tests && python -m unittest
```

See [CHANGELOG.md](CHANGELOG.md) for releases. For the full plugin authoring guide,
see the [main repository docs](https://nvidia-nemo.github.io/DataDesignerPlugins/authoring/).

## License

Apache License 2.0.
