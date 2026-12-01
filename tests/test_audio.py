import numpy as np
import pytest

from meeting_copilot.audio import SAMPLE_RATE, AudioDecodeError, Channel, load_tracks


def test_mono_file_is_resampled_to_16k(mono_wav):
    (track,) = load_tracks(mono_wav)
    assert track.channel is Channel.MIXED
    assert track.samples.dtype == np.float32
    assert abs(track.duration_s - 2.0) < 0.05  # 44.1 kHz source, same duration at 16 kHz


def test_stereo_without_split_is_downmixed(stereo_wav):
    (track,) = load_tracks(stereo_wav)
    assert track.channel is Channel.MIXED
    assert abs(track.duration_s - 12.0) < 0.05


def test_stereo_split_gives_me_and_them(stereo_wav):
    me, them = load_tracks(stereo_wav, split_stereo=True)
    assert (me.channel, them.channel) == (Channel.ME, Channel.THEM)
    half = 8 * SAMPLE_RATE
    # The left channel is silent after 6 s, the right one keeps going.
    assert np.abs(me.samples[half:]).max() < 0.01
    assert np.abs(them.samples[half:]).max() > 0.2


def test_split_on_mono_file_is_an_error(mono_wav):
    with pytest.raises(AudioDecodeError, match="2-channel"):
        load_tracks(mono_wav, split_stereo=True)


def test_garbage_file_is_a_decode_error(tmp_path):
    bad = tmp_path / "bad.m4a"
    bad.write_bytes(b"definitely not audio" * 100)
    with pytest.raises(AudioDecodeError):
        load_tracks(bad)
