"""``mc live-feed``: play a recording into the running server as a live call."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from meeting_copilot.audio import load_tracks
from meeting_copilot.cli.common import open_conn
from meeting_copilot.config import Settings


def cmd_live_feed(settings: Settings, args: argparse.Namespace) -> int:
    from websockets.exceptions import InvalidHandshake, InvalidStatus
    from websockets.sync.client import connect

    from meeting_copilot.bench.metrics import wer
    from meeting_copilot.capture.feed import FeedError, feed_tracks
    from meeting_copilot.capture.protocol import AGENT_CLIENT, AGENT_PATH, MAX_MESSAGE_BYTES
    from meeting_copilot.transcripts import load_segments

    if args.speed is not None and args.speed <= 0:
        raise ValueError("--speed must be above 0")
    tracks = load_tracks(args.file, split_stereo=args.split_stereo)
    url = args.server or f"ws://{settings.api_host}:{settings.api_port}{AGENT_PATH}"
    speed = None if args.fast else (args.speed or 1.0)
    duration = max(t.duration_s for t in tracks)
    print(f"Feeding {args.file.name} ({duration:.0f} s, {len(tracks)} channel(s)) to {url}")

    def started(message: dict) -> None:
        print(
            f"Live session {message['session']} ({message['stt']}, {message['vad']}):"
            f" watch it on the Live screen, http://{settings.api_host}:{settings.api_port}/"
        )

    try:
        # No Origin header (a native client), the agent's own X-MC-Client value.
        with connect(
            url,
            additional_headers={"X-MC-Client": AGENT_CLIENT},
            max_size=MAX_MESSAGE_BYTES,
            open_timeout=10,
        ) as ws:

            class Link:
                send = ws.send

                @staticmethod
                def recv() -> str:
                    return str(ws.recv(timeout=900))  # the last phrases may take a while

            saved = feed_tracks(
                Link(),
                tracks,
                title=args.title or args.file.stem,
                summarize=not args.no_summary,
                speed=speed,
                on_started=started,
            )
    except InvalidStatus as exc:
        status = exc.response.status_code
        print(f"Error: the server refused the connection (HTTP {status})", file=sys.stderr)
        return 1
    except (OSError, InvalidHandshake, TimeoutError) as exc:
        print(f"Error: cannot reach {url}: {exc} (is `mc serve` running?)", file=sys.stderr)
        return 1
    except FeedError as exc:
        print(f"Error from the server: {exc}", file=sys.stderr)
        return 1

    stats = saved["stats"]
    print(
        f"Saved meeting #{saved['meeting_id']}: {saved['segments']} segments,"
        f" {saved['duration_s']:.0f} s of audio"
    )
    print(
        f"Phrases: {stats['finals']} final, {stats['drafts']} drafts,"
        f" {stats['echoes_dropped']} echoes dropped, {stats['failures']} failed"
    )
    if stats.get("finals_ready_early") is not None:  # an older server does not report it
        print(f"Finals transcribed during the pause before them: {stats['finals_ready_early']}")
    if stats.get("engine_passes") is not None:
        print(
            f"Speech engine: {stats['engine_passes']} passes, busy {stats['engine_busy_s']:.1f} s"
        )
    if stats.get("speakers"):
        print(
            f"Voices told apart on the other side: {stats['speakers']},"
            f" phrases cut where another took over: {stats.get('speaker_turns', 0)}"
            f" (voice models busy {stats['speakers_busy_s']:.1f} s)"
        )
    if stats["latency_p50_s"] is not None:
        print(
            f"Latency from end of speech to final text: p50 {stats['latency_p50_s']:.2f} s,"
            f" p95 {stats['latency_p95_s']:.2f} s, max {stats['latency_max_s']:.2f} s"
        )
    if stats.get("engine_wait_max_s") is not None:
        print(
            "Finals and settled drafts waiting for the speech engine:"
            f" p95 {stats['engine_wait_p95_s']:.2f} s, max {stats['engine_wait_max_s']:.2f} s"
        )
    timing = saved.get("timing")
    if timing is not None:
        if speed == 1.0:  # sent faster than real time, the audio is never behind
            print(
                "Audio intake behind real time:"
                f" max {timing['intake_behind_max_s']:.2f} s,"
                f" at the stop {timing['intake_behind_at_stop_s']:.2f} s"
            )
        print(
            f"After the stop: last phrases {timing['last_phrases_s']:.1f} s,"
            f" saving {timing['save_s']:.1f} s, summary {timing['summary_s']:.1f} s"
        )
    if args.reference and saved["meeting_id"] is not None:
        # The same machine and data folder as the server (the agent is local-only).
        segments = load_segments(open_conn(settings), saved["meeting_id"])
        text = " ".join(s.text for s in segments)
        reference = args.reference.read_text(encoding="utf-8")
        print(f"WER against {args.reference.name}: {wer(reference, text):.1%}")
    return 0


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "live-feed",
        help="play a recording into the running server as a live call (tests the agent path)",
    )
    p.add_argument("file", type=Path)
    p.add_argument(
        "--split-stereo",
        action="store_true",
        help="2-channel file: left = me (microphone), right = them (system audio)",
    )
    p.add_argument("--title")
    p.add_argument("--speed", type=float, help="1 = real time (default), 2 = twice as fast")
    p.add_argument("--fast", action="store_true", help="send as fast as possible")
    p.add_argument("--no-summary", action="store_true", help="no rolling summary (no model)")
    p.add_argument(
        "--server", help="agent endpoint, default ws://<MC_API_HOST>:<port>/api/live/agent"
    )
    p.add_argument("--reference", type=Path, help="the true text, to print the word error rate")
    p.set_defaults(func=cmd_live_feed)
