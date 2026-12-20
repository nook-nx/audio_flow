from __future__ import annotations

import numpy as np
import soundfile as sf

from audio_agent.domain.stem_check import check_audio, check_stems


def _write(path, amplitude):
    rate = 48000
    t = np.arange(rate) / rate
    data = amplitude * np.sin(2 * np.pi * 220 * t)
    sf.write(str(path), data, rate, subtype="PCM_16")


def test_stem_check_passes_matching_tracks(tmp_path):
    mix, vocal, accomp = (tmp_path / name for name in ("mix.wav", "vocal.wav", "accompaniment.wav"))
    _write(mix, 0.3)
    _write(vocal, 0.2)
    _write(accomp, 0.15)
    report = check_stems(mix, vocal, accomp)
    assert report["status"] == "pass"
    assert report["duration_ok"] is True


def test_stem_check_flags_silent_vocal(tmp_path):
    mix, vocal, accomp = (tmp_path / name for name in ("mix.wav", "vocal.wav", "accompaniment.wav"))
    _write(mix, 0.3)
    _write(vocal, 0.0)
    _write(accomp, 0.15)
    report = check_stems(mix, vocal, accomp)
    assert report["status"] == "warn"
    assert report["silent"] == ["vocal"]


def test_check_audio_flags_short_render_but_allows_outro(tmp_path):
    short = tmp_path / "short.wav"
    _write(short, 0.3)
    report = check_audio(short, expected_seconds=5.0)
    assert report["duration_ok"] is False
    assert report["duration_short"] is True

    long = tmp_path / "long.wav"
    _write(long, 0.3)
    report = check_audio(long, expected_seconds=0.5)
    assert report["duration_ok"] is True
    assert report["duration_short"] is False
