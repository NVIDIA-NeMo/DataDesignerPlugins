# Changelog

All notable changes to `data-designer-nemotron-voice-agent-sdg` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - unreleased

First release, tested against `data-designer` 0.9.3, 0.9.7, 0.10.0 and 1.2.0
(`data-designer>=0.9.3,<2`).

### Added

- `repair-until-valid` column: generate, parse, validate and feed errors back, in
  `reprompt` mode (a fresh repair prompt, optionally on a repair model) or
  `dd_correction` mode (Data Designer's correction loop); `StopRepair` for errors
  that belong upstream; `on_failure`; a per-attempt trace.
- `critique-and-rewrite` column: a judge (`Score` rubrics or a `verdict_fn` over a
  JSON judgment) and rewrites that must pass the validators; `budget_from` shares
  one attempt budget with an upstream repair column.
- `staged-repair` column: ordered stages with per-stage validators and budgets,
  final checks, an optional judge, and routing of a fault back to the stage that
  owns it.
- `simulated-conversation` column: multi-role conversations with tools on Data
  Designer models (`chat.RoleModel`), a reference `basic_conversation` runner, and
  model-free steps (`roles={}`).
- `dedup-filter` processor: after generation, flags or drops exact duplicates, near
  duplicates (token Jaccard, sequence ratio or embedding cosine; thresholds in
  config) and held-out leakage, plus custom domain checks; a JSON trace per row.
- `testing.StubEndpoint`: an offline OpenAI-compatible endpoint for tests (chat
  and `/embeddings`).
- Recipes on a made-up customer support desk: validated scenario generation,
  staged scenarios, critique and rewrite, simulated conversation trajectories,
  and a replay-verified SFT export; each runs end to end offline in the tests.

### Fixed

- Callables in `simulated-conversation` `params` (e.g. a tool executor) serialize
  by name, so `create()` can write the config.
- Every column sends text message content as a plain string, as an
  OpenAI-compatible client does (`chat.PlainTextMessage`, `chat.plain_text`).
  Data Designer's `ChatMessage` sends it as a list of text parts, which some
  servers render differently. `StubEndpoint.raw_requests` records requests as sent.
- `StubEndpoint(..., full_request=True)` passes the responder the whole request
  body (model, messages, tools, parameters), e.g. to answer by model name.
