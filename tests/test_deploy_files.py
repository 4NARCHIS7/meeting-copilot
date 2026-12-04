"""Stage 5: static checks of the deployment files (Docker is not needed to run them).

They pin down the properties the demo's safety depends on: no secrets in the image, an
unprivileged read-only container, the app port reachable only through Caddy, SSE not
buffered, every MC_* name a real setting.
"""

import re
from pathlib import Path

from meeting_copilot.config import allowed_env_names

ROOT = Path(__file__).parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
CADDYFILE = (ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
DOCKERIGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()


def mc_names(text: str) -> set[str]:
    return set(re.findall(r"\b(MC_[A-Z0-9_]+)\b", text))


def service(name: str) -> str:
    """The block of one service in docker-compose.yml (two-space indented keys)."""
    match = re.search(rf"^  {name}:\n((?:    .*\n|\n)+)", COMPOSE, re.M)
    assert match, name
    return match.group(1)


def test_every_mc_variable_in_the_deployment_is_a_real_setting():
    allowed = allowed_env_names()
    for path in ("Dockerfile", "docker-compose.yml", "deploy/app.env.example"):
        names = mc_names((ROOT / path).read_text(encoding="utf-8"))
        assert names, path
        assert names <= allowed, (path, names - allowed)


def test_app_env_example_has_no_values_for_secrets():
    example = (ROOT / "deploy" / "app.env.example").read_text(encoding="utf-8")
    for secret in ("MC_DEMO_SECRET", "MC_OPENROUTER_API_KEY"):
        assert re.search(rf"^{secret}=$", example, re.M), secret


def test_build_context_is_an_allowlist_without_secrets():
    rules = [line for line in DOCKERIGNORE if line and not line.startswith("#")]
    assert rules[0] == "*"  # exclude everything first, then name what may go in
    included = {line[1:].rstrip("/") for line in DOCKERIGNORE if line.startswith("!")}
    assert included == {"pyproject.toml", "uv.lock", "README.md", "src", "bench/kb"}
    for copied in re.findall(r"^COPY (?!--from)(.+?) \S+$", DOCKERFILE, re.M):
        for source in copied.split():
            assert (ROOT / source).exists(), source
            assert source.split("/")[0] in {p.split("/")[0] for p in included}, source


def test_image_runs_unprivileged_offline_in_demo_mode():
    runtime = DOCKERFILE.split("\nFROM ${PYTHON_IMAGE}\n")[1]  # the final stage
    assert re.search(r"^USER mc$", runtime, re.M)
    assert "HF_HUB_OFFLINE=1" in runtime  # the model is baked in, nothing is downloaded
    assert "MC_MODE=demo" in runtime
    assert "uv" not in re.findall(r"^COPY --from=(\S+)", runtime, re.M)  # no build tools
    assert re.search(r'^CMD \["mc", "serve"\]$', runtime, re.M)
    port = re.search(r"MC_API_PORT=(\d+)", runtime).group(1)
    assert f"127.0.0.1:{port}/healthz" in runtime and f"EXPOSE {port}" in runtime


def test_build_uses_the_lock_file_and_the_pinned_model():
    assert DOCKERFILE.count("uv sync --frozen --no-dev") == 2
    assert "E5OnnxEmbedder().load()" in DOCKERFILE  # revision pinned in kb/embeddings.py


def test_app_container_is_locked_down_and_not_published():
    app = service("app")
    assert "read_only: true" in app
    assert "- ALL" in app and "no-new-privileges:true" in app
    assert "ports:" not in app  # only Caddy reaches it
    assert "env_file: deploy/app.env" in app
    assert "mc-data:/data" in app


def test_caddy_publishes_https_and_gets_no_app_secrets():
    caddy = service("caddy")
    assert '"443:443"' in caddy and '"80:80"' in caddy
    assert "deploy/app.env" not in caddy
    assert "./deploy/Caddyfile:/etc/caddy/Caddyfile:ro" in caddy


def test_caddy_streams_events_and_limits_uploads():
    assert "{$SITE_ADDRESS}" in CADDYFILE
    assert re.search(r"reverse_proxy app:(\d+)", CADDYFILE).group(1) == "8000"
    assert re.search(r"flush_interval -1", CADDYFILE)  # SSE without buffering
    assert re.search(r"max_size \d+MB", CADDYFILE)
    assert "Strict-Transport-Security" in CADDYFILE


def test_secret_env_files_are_ignored_by_git():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "deploy/*.env" in gitignore.splitlines()
