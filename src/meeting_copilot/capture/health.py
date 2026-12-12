"""Is the microphone of a call from the Mac agent really sending sound?

A working microphone always hears some noise, so a stretch of the call in which the "me"
channel delivers no samples, or only exact zeros, means the user's side is being lost (a
Bluetooth headset ScreenCaptureKit does not read, a hardware mute, a disconnected device).
The Live screen says so while the call is on, not after it. The call's own audio is silent
whenever nothing plays, so it is not watched.

The clock is the audio itself: the channel that has delivered the most samples. A call
recorded with the microphone alone therefore has no clock when the microphone sends
nothing; the agent's own warning in the terminal covers that case.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from meeting_copilot.audio import Channel
from meeting_copilot.capture.vad import SAMPLE_RATE

WINDOW_S = 10  # each stretch of the call is judged on its own

NOTHING = (
    f"Микрофон («Я») не присылает звук уже {WINDOW_S} с: ваши реплики не записываются."
    " Проверьте вход в «Системные настройки → Звук → Вход» и строку уровней в терминале"
    " агента (проверка без сервера: mc-agent --test-audio)."
)
SILENCE = (
    f"Микрофон («Я») присылает полную тишину уже {WINDOW_S} с: ваши реплики не записываются."
    " Проверьте, не выключен ли микрофон, и вход в «Системные настройки → Звук → Вход»"
    " (проверка без сервера: mc-agent --test-audio)."
)
BACK = "Микрофон («Я») снова передаёт звук."


class MicWatch:
    def __init__(self, channels: Iterable[Channel], *, window_s: float = WINDOW_S):
        channels = list(channels)
        self.active = Channel.ME in channels
        self.window = int(window_s * SAMPLE_RATE)
        self.received = dict.fromkeys(channels, 0)
        self.audible = 0  # microphone samples that are not exactly zero
        self.next_check = self.window
        self.at_check = (0, 0)  # the microphone's (received, audible) at the last check
        self.faulty = False

    def feed(self, channel: Channel, samples: np.ndarray) -> str | None:
        """A notice for the Live screen when this frame closes a stretch of the call in
        which the microphone went silent or came back; otherwise None."""
        if not self.active or channel not in self.received:
            return None
        self.received[channel] += len(samples)
        if channel is Channel.ME:
            self.audible += int(np.count_nonzero(samples))
        clock = max(self.received.values())
        if clock < self.next_check:
            return None
        self.next_check = clock + self.window
        got = self.received[Channel.ME] - self.at_check[0]
        heard = self.audible - self.at_check[1]
        self.at_check = (self.received[Channel.ME], self.audible)
        fault = NOTHING if got == 0 else SILENCE if heard == 0 else None
        if fault is not None and not self.faulty:
            self.faulty = True
            return fault
        if fault is None and self.faulty:
            self.faulty = False
            return BACK
        return None
