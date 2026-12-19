"""Stage 5: static checks of the deployment files (Docker is not needed to run them).

They pin down the properties the demo's safety depends on: no secrets in the image, an
unprivileged read-only container, the app port reachable only through Caddy, SSE not
buffered, every MC_* name a real setting. Stage 6: nothing of the Mac agent or its speech
detector reaches the image, and CI checks the agent on macOS and the image itself.
"""

import json
import re
import tomllib
from pathlib import Path

import yaml

from meeting_copilot.config import allowed_env_names
from meeting_copilot.kb.embeddings import (
    E5_MODEL_FILE,
    E5_SMALL_REPO,
    E5_SMALL_REVISION,
    E5_TOKENIZER_FILE,
)

ROOT = Path(__file__).parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
CADDYFILE = (ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
DOCKERIGNORE = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
DEPLOY_DOC = (ROOT / "docs" / "deploy.md").read_text(encoding="utf-8")
CI = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
AGENT_CI = yaml.safe_load(
    (ROOT / ".github" / "workflows" / "agent.yml").read_text(encoding="utf-8")
)
UPTIME = yaml.safe_load((ROOT / ".github" / "workflows" / "uptime.yml").read_text(encoding="utf-8"))
DEPENDABOT = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")


def mc_names(text: str) -> set[str]:
    return set(re.findall(r"\b(MC_[A-Z0-9_]+)\b", text))


def stage(name: str) -> str:
    """One named build stage of the Dockerfile, up to the next FROM, with every instruction
    on one line (backslash continuations joined)."""
    match = re.search(
        rf"^FROM \S+ AS {name}\n(.*?)(?=^FROM )", DOCKERFILE, re.MULTILINE | re.DOTALL
    )
    assert match, name
    return re.sub(r"\\\n\s*", " ", match.group(1))


def runtime_stage() -> str:
    return DOCKERFILE.split("\nFROM ${PYTHON_IMAGE}\n")[1]  # the final, unnamed stage


def commands(job: str, workflow: dict = CI) -> str:
    """Every shell command of one job of a workflow (ci.yml unless told otherwise)."""
    return "\n".join(step.get("run", "") for step in workflow["jobs"][job]["steps"])


def service(name: str) -> str:
    """The block of one service in docker-compose.yml (two-space indented keys)."""
    match = re.search(rf"^  {name}:\n((?:    .*\n|\n)+)", COMPOSE, re.MULTILINE)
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
        assert re.search(rf"^{secret}=$", example, re.MULTILINE), secret


def test_build_context_is_an_allowlist_without_secrets():
    rules = [line for line in DOCKERIGNORE if line and not line.startswith("#")]
    assert rules[0] == "*"  # exclude everything first, then name what may go in
    included = {line[1:].rstrip("/") for line in DOCKERIGNORE if line.startswith("!")}
    assert included == {"pyproject.toml", "uv.lock", "README.md", "LICENSE", "src", "bench/kb"}
    for copied in re.findall(r"^COPY (?!--from)(.+?) \S+$", DOCKERFILE, re.MULTILINE):
        for source in copied.split():
            assert (ROOT / source).exists(), source
            assert source.split("/")[0] in {p.split("/")[0] for p in included}, source


def test_the_mac_agent_and_model_weights_never_reach_the_image():
    rules = [line for line in DOCKERIGNORE if line and not line.startswith("#")]
    included = {line[1:].rstrip("/").split("/")[0] for line in rules if line.startswith("!")}
    assert "agent" not in included and "data" not in included
    # The last matching rule wins: weights stay out even if a later "!" let a folder in.
    last_include = max(i for i, line in enumerate(rules) if line.startswith("!"))
    assert "**/*.onnx" in rules[last_include + 1 :]
    # The speech detector is downloaded by the first live session on a Mac, never here.
    assert "silero" not in DOCKERFILE.lower()


def test_ci_keeps_the_linux_job_and_checks_the_agent_and_the_demo_image():
    linux = CI["jobs"]["test"]
    assert linux["runs-on"] == "ubuntu-latest"
    checks = ("uv sync --frozen", "ruff check", "ruff format --check", "mypy", "pytest --cov")
    for command in (*checks, "uv build"):
        assert command in commands("test"), command
    assert "swift" not in commands("test")  # the Mac part cannot break the Linux job

    for job in CI["jobs"].values():
        for step in job["steps"]:
            if "uses" in step:
                assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", step["uses"]), step["uses"]

    assert set(CI["jobs"]) == {"test", "web", "demo-image"}  # the agent has its own workflow

    web = commands("web")
    biome = json.loads((ROOT / "biome.json").read_text())["$schema"].split("/")[-2]
    assert f"@biomejs/biome@{biome} ci ." in web  # the version CI runs is the one configured
    assert "node --test tests/web/*.test.mjs" in web

    image = commands("demo-image")
    assert "docker build" in image
    assert "silero" in image and "/app/agent" in image  # nothing of the agent inside
    # a WebSocket upgrade to the agent path on the running demo must get 404
    assert "Upgrade: websocket" in image and "/api/live/agent" in image
    assert 'test "$code" = 404' in image


def test_the_mac_agent_is_built_on_macos_when_it_changes():
    triggers = AGENT_CI[True]  # YAML reads the key "on" as true
    own_files = ["agent/**", ".github/workflows/agent.yml"]
    assert triggers["push"]["paths"] == own_files and triggers["pull_request"]["paths"] == own_files
    assert "workflow_dispatch" in triggers
    agent = AGENT_CI["jobs"]["agent"]
    assert agent["runs-on"].startswith("macos-")
    assert agent["defaults"]["run"]["working-directory"] == "agent"
    for command in ("swift build -c release", "swift test", "mc-agent --help"):
        assert command in commands("agent", AGENT_CI), command


def test_the_public_demo_is_checked_from_outside_every_hour():
    triggers = UPTIME[True]  # YAML reads the key "on" as true
    assert triggers["schedule"][0]["cron"].endswith(" * * * *")  # hourly
    assert "workflow_dispatch" in triggers
    assert UPTIME["permissions"] == {}  # reads a public site, needs no token
    job = UPTIME["jobs"]["demo"]
    assert job["env"]["SITE"] in README  # the demo link the README gives
    checks = "\n".join(step["run"] for step in job["steps"])
    assert "$SITE/healthz" in checks and '.mode == "demo"' in checks
    assert "$SITE/api/live/agent" in checks and 'test "$code" = 404' in checks


def test_dependabot_proposes_python_and_actions_updates_weekly():
    updates = {u["package-ecosystem"]: u for u in DEPENDABOT["updates"]}
    assert set(updates) == {"uv", "github-actions"}
    for update in updates.values():
        assert update["directory"] == "/"
        assert update["schedule"]["interval"] == "weekly"
        assert update["cooldown"]["default-days"] >= 7  # no release younger than a week
    # majors stay out of the group: each comes as its own pull request
    assert updates["uv"]["groups"]["python"]["update-types"] == ["minor", "patch"]


def test_image_runs_unprivileged_offline_in_demo_mode():
    runtime = runtime_stage()
    assert re.search(r"^USER mc$", runtime, re.MULTILINE)
    assert "HF_HUB_OFFLINE=1" in runtime  # the model is baked in, nothing is downloaded
    assert "MC_MODE=demo" in runtime
    assert "uv" not in re.findall(r"^COPY --from=(\S+)", runtime, re.MULTILINE)  # no build tools
    assert re.search(r'^CMD \["mc", "serve"\]$', runtime, re.MULTILINE)
    port = re.search(r"MC_API_PORT=(\d+)", runtime).group(1)
    assert f"127.0.0.1:{port}/healthz" in runtime and f"EXPOSE {port}" in runtime


def test_build_uses_the_lock_file_and_the_pinned_model():
    assert DOCKERFILE.count("uv sync --frozen --no-dev") == 2
    # the code loads the baked-in model with downloads off, or the build fails
    assert re.search(
        r"^RUN HF_HUB_OFFLINE=1 .*E5OnnxEmbedder\(\)\.load\(\)", stage("build"), re.MULTILINE
    )


def test_baked_in_model_is_the_one_the_code_pins():
    deps = stage("deps")
    assert re.search(r"^ARG E5_REPO=(\S+)$", deps, re.MULTILINE).group(1) == E5_SMALL_REPO
    assert re.search(r"^ARG E5_REVISION=(\S+)$", deps, re.MULTILINE).group(1) == E5_SMALL_REVISION
    for name in (E5_MODEL_FILE, E5_TOKENIZER_FILE):
        assert f'"{name}"' in deps, name


def test_code_changes_rebuild_neither_dependencies_nor_the_model():
    deps, build = stage("deps"), stage("build")
    # deps sees only the lock files, so README.md or src/ changes leave its layers cached
    assert re.findall(r"^COPY (?!--from)(.+?) \S+$", deps, re.MULTILINE) == [
        "pyproject.toml uv.lock"
    ]
    assert "--no-install-project" in deps and "hf_hub_download" in deps
    assert re.search(r"^FROM deps AS build$", DOCKERFILE, re.MULTILINE)
    assert re.findall(r"^COPY (?!--from)(.+?) \S+$", build, re.MULTILINE) == [
        "README.md LICENSE",
        "src",
    ]
    # the runtime takes the dependencies and the model from deps and only the project's own
    # files from build: a code update adds one small layer, not a new copy of the venv
    assert re.findall(r"^COPY --from=(\S+) (\S+)", runtime_stage(), re.MULTILINE) == [
        ("deps", "/app/.venv"),
        ("deps", "/opt/hf"),
        ("build", "/project/"),
    ]


def test_build_stage_has_every_file_the_package_metadata_names():
    """uv build fails when the readme or a license file is missing from the context."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    copied = " ".join(
        re.findall(r"^COPY (?!--from)(.+?) \S+$", stage("build"), re.MULTILINE)
    ).split()
    for name in [project["readme"], *project["license-files"]]:
        assert name in copied, name


def test_runtime_gets_the_package_and_every_command():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    package = project["name"].replace("-", "_")
    site = "app/.venv/lib/python3.*/site-packages"  # relative to /
    copy = re.search(
        r"^RUN mkdir /project && cd / && cp -a --parents (.+) /project$",
        stage("build"),
        re.MULTILINE,
    )
    assert set(copy.group(1).split()) == {
        f"{site}/{package}",
        f"{site}/{package}-*.dist-info",
        *(f"app/.venv/bin/{script}" for script in project["scripts"]),
    }
    # the image checks itself: the package imports and the command runs
    assert re.search(
        r"^RUN .*import meeting_copilot\.api.*mc --help", runtime_stage(), re.MULTILINE
    )


def test_updates_bring_the_base_images_security_fixes():
    # The build cache would otherwise keep the first build's Debian, Python and Caddy.
    update = re.search(r"^git pull && (.+?)  #", DEPLOY_DOC, re.MULTILINE).group(1).split(" && ")
    assert update == [
        "docker compose build --pull",  # the newest python:3.12-slim-bookworm
        "docker compose pull caddy",  # the newest caddy:2-alpine
        "docker compose up -d --wait",  # restarts what changed
    ]
    # The base images are tags, not digests: --pull is what moves them.
    assert "\nARG PYTHON_IMAGE=python:3.12-slim-bookworm\n" in DOCKERFILE
    assert "@sha256" not in service("caddy")
    assert "image: caddy:2-alpine" in service("caddy")
    # A build tool brings no security fixes of the image: it is pinned, version and digest.
    assert re.search(r"COPY --from=ghcr\.io/astral-sh/uv:[\d.]+@sha256:[0-9a-f]{64} ", DOCKERFILE)


def test_update_instructions_free_the_disk():
    update = re.search(
        r"^git pull && docker compose build --pull.*\n(.*)$", DEPLOY_DOC, re.MULTILINE
    )
    assert "docker image prune -f" in update.group(1)  # the previous image
    assert re.search(r"docker builder prune -f --max-used-space \d+GB", update.group(1))


def test_update_instructions_reload_a_changed_caddyfile():
    # The Caddyfile is mounted as a single file: Caddy does not see what git pull wrote.
    assert "./deploy/Caddyfile:/etc/caddy/Caddyfile:ro" in service("caddy")
    assert "docker compose restart caddy" in DEPLOY_DOC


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


def test_caddy_drops_slow_and_idle_connections_but_never_long_streams():
    """AUDIT S5: timeouts against slow or idle connections. A write timeout would cut
    answers and live sessions (long SSE streams) and so would read_body on HTTP/1.1,
    where Go keeps the request's read deadline for the whole response."""
    match = re.search(r"^\s*timeouts \{\n(.*?)^\s*\}", CADDYFILE, re.MULTILINE | re.DOTALL)
    assert match, "no timeouts block"
    timeouts = dict(line.split() for line in match.group(1).splitlines() if line.strip())
    assert timeouts == {"read_header": "10s", "idle": "2m"}
    assert CADDYFILE.index("timeouts {") < CADDYFILE.index("{$SITE_ADDRESS}")  # global options
    hsts = re.search(r'Strict-Transport-Security "([^"]+)"', CADDYFILE).group(1)
    assert hsts == "max-age=31536000; includeSubDomains"


def test_secret_env_files_are_ignored_by_git():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "deploy/*.env" in gitignore.splitlines()


def test_tmp_holds_uploads_in_progress_and_runs_nothing():
    """Security audit F08: /tmp is where uploads land; it must neither fill up from a few
    parallel uploads nor let anything written there be executed."""
    options = re.search(r"^\s+- /tmp:(\S+)$", service("app"), re.MULTILINE).group(1).split(",")
    assert {"noexec", "nosuid", "nodev", "mode=1777"} <= set(options)
    size_mb = int(next(o for o in options if o.startswith("size=")).removeprefix("size=")[:-1])
    assert size_mb >= 256


def test_caddy_refuses_bodies_just_above_the_largest_document():
    """Security audit F08: the proxy turns away a body that the app would refuse anyway."""
    example = (ROOT / "deploy" / "app.env.example").read_text(encoding="utf-8")
    document_mb = int(re.search(r"^MC_MAX_DOCUMENT_MB=(\d+)$", example, re.MULTILINE).group(1))
    body_mb = int(re.search(r"max_size (\d+)MB", CADDYFILE).group(1))
    assert document_mb < body_mb <= document_mb + 1  # room for the multipart form only
