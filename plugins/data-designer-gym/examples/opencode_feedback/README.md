# OpenCode tool feedback demo

This demo pauses an OpenCode 2.3.2 activation after a synthetic `read` tool call. The callback checks that the model has received exactly one request, then returns feedback text or `None`. Both cases use a scripted model inside a Docker sandbox with networking disabled.

Gym acknowledges each reply after OpenCode consumes it. A callback can use another episode client. Calls into the same episode raise immediately, and callback errors propagate to the caller.

## Run

Check out the Gym and DataDesignerPlugins revisions listed in the paired draft PRs. Set `GYM_ROOT` to the absolute path of that Gym checkout. Use Docker with a Linux amd64 or arm64 engine, Python 3.13.14 or newer for Gym, and uv 0.13.4 or newer.

From the Gym checkout, install its locked dependencies.

```bash
uv sync --locked --extra dev
```

From the DataDesignerPlugins checkout, install the workspace and run both cases.

```bash
make sync
make -C plugins/data-designer-gym/examples/opencode_feedback run GYM_ROOT="$GYM_ROOT"
```

The image build downloads OpenCode and checks the release archive digest. The run prints the location of a fresh evidence directory. Open `feedback-model-requests.json` and `noop-model-requests.json` to see the captured messages.

- **Feedback** returns one user message. Model request two contains the tool result and that user message.
- **No-op** returns `None`. Model request two contains the tool result.
- Both requests in each case carry the same activation and OpenCode session identifiers. The demo verifies agent session close and Docker sandbox removal.
