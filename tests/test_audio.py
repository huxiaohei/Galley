import math
from pathlib import Path

import numpy as np
import pytest

from galley import audio
from galley.audio import SR, ProcessParams
from galley.core.errors import InputError


def hit(lead_s: float = 0.005, body_s: float = 0.6, amp: float = 0.5, seed: int = 0) -> audio.Audio:
    """一段"静音 + 衰减的噪声"，像一声打击。"""
    rng = np.random.default_rng(seed)
    n = int(body_s * SR)
    env = np.exp(-np.arange(n) / (0.08 * SR))
    body = rng.uniform(-1, 1, n) * env * amp
    return np.concatenate([np.zeros(int(lead_s * SR)), body]).astype(np.float32)


def test_process_trims_cuts_and_limits() -> None:
    y, info = audio.process(hit(lead_s=0.03), 0.2, ProcessParams())
    qc = audio.measure(y, 0.2)
    assert 0.15 <= len(y) / SR <= 0.25
    assert qc["metrics"]["lead_silence_ms"] <= 5
    assert qc["metrics"]["peak_db"] <= -1 + 0.01
    assert info["trim_head_ms"] == pytest.approx(30, abs=1)
    assert "cut_at_s" in info and qc["ok"], qc["fails"]


def test_process_reaches_loudness_when_peak_allows() -> None:
    quiet = hit(amp=0.02)
    y, info = audio.process(quiet, 0.2, ProcessParams(loudness=-30))
    assert info["loudness_reached"]
    assert audio.loudness(y) == pytest.approx(-30, abs=0.5)


def test_manual_length_gain_and_pitch() -> None:
    base, _ = audio.process(hit(), 0.4, ProcessParams(normalize=False))
    short, info = audio.process(hit(), 0.4, ProcessParams(length=0.1, normalize=False))
    assert len(short) / SR == pytest.approx(0.1, abs=0.06) and info["cut_at_s"] < 0.2
    louder, _ = audio.process(hit(amp=0.05), 0.4, ProcessParams(normalize=False, gain_db=6))
    plain, _ = audio.process(hit(amp=0.05), 0.4, ProcessParams(normalize=False))
    assert audio.db(float(np.abs(louder).max())) - audio.db(float(np.abs(plain).max())) == pytest.approx(6, abs=0.1)
    up, _ = audio.process(hit(body_s=0.3), None, ProcessParams(normalize=False, pitch=12, silence_db=-200))
    assert len(up) == pytest.approx(len(hit(body_s=0.3)) / 2, rel=0.05)
    assert len(base) > 0


def test_silent_input_does_not_crash_and_fails_qc() -> None:
    y, info = audio.process(np.zeros(SR, np.float32), 0.2, ProcessParams())
    assert info.get("silent") and len(y) >= audio.MIN_SAMPLES
    qc = audio.measure(y, 0.2)
    assert not qc["ok"] and any("听不见" in f for f in qc["fails"])


def test_shorter_than_target_is_not_cut() -> None:
    y, info = audio.process(hit(body_s=0.1), 0.4, ProcessParams())
    assert "cut_at_s" not in info
    assert not audio.measure(y, 0.4)["ok"]


def test_measure_reports_clipping_lead_and_length() -> None:
    x = np.concatenate([np.zeros(int(0.02 * SR)), np.ones(int(0.5 * SR))]).astype(np.float32)
    qc = audio.measure(x, 0.2)
    text = "".join(qc["fails"])
    assert "削波" in text and "空当" in text and "长了" in text and "峰值" in text
    assert qc["metrics"]["clipped_samples"] > 0


def test_early_energy_share() -> None:
    qc = audio.measure(hit(lead_s=0, body_s=0.4), 0.4)
    assert qc["metrics"]["early_energy_pct"] > 60
    assert qc["metrics"]["focus_ms"][0] < 20


def test_wav_roundtrip(tmp_path: Path) -> None:
    x = hit(body_s=0.2)
    audio.write_wav(tmp_path / "a.wav", x)
    y = audio.read_wav(tmp_path / "a.wav")
    assert len(y) == len(x) and float(np.abs(y - x).max()) < 1e-4
    import wave
    with wave.open(str(tmp_path / "a.wav")) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 44100, 2)


def test_decode_pcm_and_wav() -> None:
    x = (np.sin(np.arange(2400) / 10) * 0.5).astype(np.float32)
    pcm = np.rint(x * 32767).astype("<i2").tobytes()
    y = audio.decode(pcm, "pcm_24000")
    assert len(y) == pytest.approx(2400 * SR / 24000, abs=1)
    z = audio.decode(audio.to_wav_bytes(x), "mp3_44100_128")  # 实际是 wav 字节时直接读
    assert len(z) == len(x)


def test_decode_mp3_without_ffmpeg(tmp_path: Path) -> None:
    with pytest.raises(InputError) as e:
        audio.decode(b"ID3xxxx", "mp3_44100_128", ffmpeg=str(tmp_path / "nope"))
    assert e.value.code == "no_ffmpeg"


def test_find_ffmpeg_reports_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _n: None)
    monkeypatch.setattr(audio, "FFMPEG_DIRS", ())
    with pytest.raises(InputError) as e:
        audio.find_ffmpeg()
    assert "brew install ffmpeg" in e.value.message


def test_loudness_of_silence_is_inf() -> None:
    assert audio.loudness(np.zeros(100, np.float32)) == -math.inf


def test_preview_and_compare() -> None:
    x, _ = audio.process(hit(), 0.2, ProcessParams())
    im = audio.preview(x, audio.measure(x, 0.2), "hit_1_00001.wav")
    assert im.size == (audio.W, audio.H)
    sheet = audio.compare([im, im], ["a", "b"])
    assert sheet.height == 2 * (audio.H + 24)
    with pytest.raises(InputError):
        audio.compare([], [])


def test_cut_lands_on_target_for_decaying_tail() -> None:
    _y, info = audio.process(hit(lead_s=0), 0.2, ProcessParams())
    assert info["cut_at_s"] == pytest.approx(0.2, abs=0.005)


def test_cut_moves_off_a_second_hit() -> None:
    x = hit(lead_s=0, body_s=0.6, amp=0.3)
    x[int(0.19 * SR): int(0.215 * SR)] += 0.5  # 目标处正好又响了一下
    _, info = audio.process(x, 0.2, ProcessParams())
    assert not 0.19 <= info["cut_at_s"] <= 0.215  # 不截在这一下的中间
