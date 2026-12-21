# Data Designer Plugins

# Repo Facts

This repo is a `uv` workspace with shared dev tooling in `devtools/` and one independent package per plugin under `plugins/*`.
The minimum supported versions are Python 3.11 and Data Designer 1.2.0.
Use `plugins/data-designer-template/` as the reference implementation before inventing new structure.

Example layout:

```text
devtools/ddp/
plugins/data-designer-template/
plugins/data-designer-my-plugin/
docs/
```

# Creating a New Plugin

If asked to create a new plugin, use this repo's tooling first and refer to `README.md` and `docs/` only as supporting detail.
Prefer the scaffold CLI over hand-creating files.
All plugins should be entirely self-contained and manage themselves.
Plugins should not depend on one another locally, however plugins may depend on publicly released PyPI `data-designer-*` plugins.

Canonical scaffold flow:

```bash
make sync
uv run ddp new my-plugin
```

This creates a package like:

```text
plugins/data-designer-my-plugin/
src/data_designer_my_plugin/
tests/test_plugin.py
CODEOWNERS
```

Naming convention example:

```toml
[project]
name = "data-designer-my-plugin"

[project.entry-points."data_designer.plugins"]
my-plugin = "data_designer_my_plugin.plugin:plugin"
```

# Plugin Architecture

Every plugin follows the same three-file pattern under `src/<pkg>/`, shown in `plugins/data-designer-template/`:

- `config.py` — a Pydantic config class (e.g. subclassing `SingleColumnConfig` from `data_designer.config.base`) declaring the column type literal, fields, `required_columns`, and `side_effect_columns`.
- `impl.py` — the generator/processor implementation (e.g. subclassing `ColumnGeneratorFullColumn[YourConfig]` from `data_designer.engine.column_generators.generators.base`), implementing `generate(self, data: pd.DataFrame) -> pd.DataFrame`.
- `plugin.py` — wires `config.py` and `impl.py` together into a `Plugin(config_qualified_name=..., impl_qualified_name=..., plugin_type=PluginType.COLUMN_GENERATOR)` instance, exposed via the `data_designer.plugins` entry point.

`devtools/ddp/src/ddp/` is the monorepo tooling package (the `ddp` CLI): `scaffold.py` (new plugin scaffolding), `catalog.py`/`catalog_config.py` (catalog registration/validation), `validate_plugins.py`/`validate_release.py` (plugin and release validation), `codeowners.py`, `license_headers.py`, `bump_version.py`, `package_index.py`, `plugin_docs.py`. `cli.py` is the entry point that dispatches to these.

# Understanding DataDesigner

If in doubt, refer to the DataDesigner codebase and implementation over documentation.
Rather than conducting slow review via Github urls, clone the latest (or appropriate) release of DataDesigner to a permission-allowed, accessible tmp directory for exploration.


# Development Workflow

When creating or updating a plugin, make your edits within a worktree.
Prefer the repo's canonical `Makefile` targets over ad hoc substitutes.
Test your changes locally and ensure that you have a locally green CI by running the Makefile CI commands.
Upon completion, submit a pull request using the `gh` cli.

Canonical local workflow:

```bash
make sync
make lint
make test
make validate
make check
make all
```

Notes:

- `make test` installs each plugin in an isolated venv and runs its tests there.
- `make validate` discovers installed `data_designer.plugins` entry points and runs `assert_valid_plugin`.
- `make check` verifies generated metadata and SPDX headers.

If you change plugin metadata or ownership, regenerate the derived files:

```bash
make catalog
make codeowners
make check-license-headers
# or, to fix headers:
make update-license-headers
```

Pull request example:

```bash
gh pr create
```

# Pull Request Style

Pull requests are read by humans and should make the intent of the work clear without requiring a reviewer to reverse-engineer the diff.

Do not prefix PR titles with `[codex]`, `[agent]`, or similar automation labels unless the user explicitly asks for that.
Use a concise, human-readable title that describes the change itself, such as:

```text
Add GitHub repository seed reader plugin
```

Avoid vague titles like `Update plugin`, `Fix things`, or `Add changes`.

PR descriptions should be descriptive enough to explain the change, why it exists, how it works, and how someone uses it.
Use this structure by default:

```markdown
## What

Describe the user-facing or maintainer-facing change in concrete terms.

## Why

Explain the motivation, problem, or workflow this PR enables.

## Usage

Show a realistic usage example, command, configuration snippet, or before/after behavior.
For plugins, include a Data Designer config or Python snippet that demonstrates the new plugin.

## How

Summarize the implementation approach, important design choices, and any tradeoffs.

## Validation

List the exact checks run and any meaningful smoke-test output.
```

Usage is required when the PR adds or changes user-facing behavior.
If the PR is not user-facing, use the section to show the maintainer workflow or operational impact.

# Development Style

Tests should be written around public interfaces.
Use modern Python 3.11+ style type annotations such as `list[str]`, `A | B`, and `X | None`.
Utilize full Google-style docstrings for implemented functionality.
Do not use private helper closures or function-in-function definitions.
Favor reusable, composable functions that can be combined in higher-level functions.
Keep function and method definitions short and legible, deferring to composition rather than nesting.
Use Ruff via the repo targets for linting and formatting.
Relative imports are banned in this repo.

Validation test example:

```python
from data_designer.engine.testing.utils import assert_valid_plugin

from data_designer_my_plugin.plugin import plugin


def test_valid_plugin() -> None:
    assert_valid_plugin(plugin)
```

Import style example:

```python
from data_designer_my_plugin.config import MyPluginColumnConfig
# Avoid:
# from .config import MyPluginColumnConfig
```

# Version Bumps and Releases

Never release or publish a plugin version as a tag or to PyPI without being asked or having express permission from the user.

Use `make bump` to increment the version, then `make release` to tag. Add `PUBLISH=1` only when the user has explicitly authorized publishing the GitHub Release. Do not edit `pyproject.toml` version strings by hand.

```bash
# 1. Bump version (defaults to patch; use PART=minor or PART=major as needed)
make bump PLUGIN=data-designer-my-plugin PART=patch

# 2. Commit the version change
git add plugins/data-designer-my-plugin/pyproject.toml
git commit -m "chore(data-designer-my-plugin): bump version to 0.2.0"

# 3. Tag and release (runs tests, validation, and build)
make release PLUGIN=data-designer-my-plugin

# Optional: when publishing has been explicitly requested, push the tag and
# publish the GitHub Release in the same target invocation.
make release PLUGIN=data-designer-my-plugin PUBLISH=1
```

Release facts:

- Tags are per-plugin: `data-designer-my-plugin/v0.1.0`.
- Release CI expects the tagged commit to be reachable from `main`; `make release` requires a clean worktree and requires `HEAD` to match `origin/main`.
- Release validation requires the plugin `CODEOWNERS` file to include at least one GitHub `@user` or `@org/team` owner.
- Pre-release versions (e.g. `0.2.0a1`) are not supported by `ddp bump`; edit `pyproject.toml` manually for those.

# References

- [DataDesigner GitHub](https://github.com/NVIDIA-NeMo/DataDesigner)
- [DataDesigner Latest Release Notes](https://github.com/NVIDIA-NeMo/DataDesigner/releases/latest)
- [DataDesigner Plugin Authoring Guide](https://nvidia-nemo.github.io/DataDesigner/latest/plugins/overview/)
- [data-designer-plugins authoring guide](docs/authoring.md)
- [data-designer-plugins plugin catalog](catalog/plugins.json)
