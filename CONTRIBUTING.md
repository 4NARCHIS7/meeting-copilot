# Contributing

Meeting Copilot is a personal project developed in the open. Issues and pull requests are
welcome; for anything larger than a fix, open an issue first so the approach can be agreed.

## Setup

```bash
uv sync --extra gigaam --extra mlx   # speech-to-text; mlx installs only on Apple Silicon
```

Without a Mac or model keys, the fake engines run the whole app: see
[Without a Mac or model keys](README.md#without-a-mac-or-model-keys). The Mac agent is a Swift
package in `agent/` (`swift build`, `swift test`; macOS 15 or newer and Swift 6, see [agent/README.md](agent/README.md)).

## Before a pull request

Run what CI runs; all of it must pass:

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest --cov
npx --yes @biomejs/biome@2.6.11 ci . && node --test tests/web/*.test.mjs
```

The second line is the web UI: Biome formats and lints the `.mjs` modules and `node --test`
runs their unit tests (Node 22 or newer). Python tests are offline (network access is
blocked) and the coverage gate is 88%. A bug fix comes with a test that fails without it.
Changes in `agent/` are built and tested on macOS by their own workflow.

## Conventions

- **Language.** The web UI and the Mac agent speak Russian; code, comments, logs, the `mc`
  CLI and the documentation are English. Text a user reads is worded at the edge, in
  `src/meeting_copilot/ui_text.py`.
- **Decisions.** A choice that changes the architecture, a model or a public interface gets
  an ADR in `docs/decisions/`, with the measurement behind it when there is one.
- **Data.** Never commit recordings, transcripts of real meetings or keys: recordings live in
  `data/` (ignored by git), keys in `.env`.
- **Commits.** One logical change per commit, with a message that says what changed and why.
  Notable changes go into [CHANGELOG.md](CHANGELOG.md) under "Unreleased".
