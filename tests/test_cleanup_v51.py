import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pokka.data import cleanup_v51 as cleanup
from pokka.data import cleanup_v51_manifest as manifest
from pokka.data.cache import Sampler

TARGETS = Path(__file__).parents[1] / "training/audit_v51/targets.json"


def fixture_cache():
    a = {
        "split": np.array([0, 0, 1, 1]),
        "frames": np.full(4, 30),
        "voice_frames": np.full(4, 50),
        "origin": np.arange(4),
        "voice_key": np.ones(4, int),
        "language": np.zeros(4, int),
        "variety": np.zeros(4, int),
    }

    def audio(i, field):
        n = 30 if field == "latent" else 50
        return np.repeat(
            (np.arange(n, dtype=np.float32) + 100 * i)[:, None], 32, axis=1
        )

    return SimpleNamespace(
        a=a,
        weights=np.ones(4),
        bucket=np.zeros(4, int),
        bucket_stride=1,
        voices={(0, 1): np.array([0, 1]), (1, 1): np.array([2, 3])},
        root=Path("unused"),
        meta={"languages": ["pl"]},
        audio=audio,
        text=lambda i, rng: np.array([1, i + 2]),
        text_body=lambda i, rng: np.array([i + 2]),
        var_id_set=set(),
        space_token_id=None,
        cjk_lang_ids=set(),
    )


def equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b


@pytest.mark.parametrize("split", [0, 1])
def test_disabled_and_validation_equivalence(split):
    c = fixture_cache()
    opts = {
        "split": split,
        "rank": 2,
        "voice_dropout": 0.25,
        "text_dropout": 0.1,
        "stitch_prob": 1,
    }
    baseline = Sampler(c, **opts)
    options = {"exclude": TARGETS, "voices": ("missing", "bad")} if split else {}
    candidate = cleanup.CleanupSampler(c, **opts, **options)
    for _ in range(5):
        equal(baseline.prepare(8, pin=False), candidate.prepare(8, pin=False))


def test_primary_and_stitch_excluded_but_available_as_reference(monkeypatch):
    c = fixture_cache()
    monkeypatch.setattr(cleanup, "check_root", lambda root: None)
    monkeypatch.setattr(cleanup, "target_ids", lambda *args: frozenset([1]))
    s = cleanup.CleanupSampler(c, exclude=TARGETS, stitch_prob=1, voice_dropout=1)
    ids, refs, _ = s.plan(32)
    assert np.all(ids == 0) and np.all(refs == 1)
    assert np.all(s.prepare(32, pin=False)["stitch_ids"] == -1)
    assert np.all(
        Sampler(c, stitch_prob=1, voice_dropout=1).prepare(32, pin=False)["stitch_ids"]
        >= 0
    )
    assert c.a["split"].tolist() == [0, 0, 1, 1]
    assert c.voices[0, 1].tolist() == [0, 1]


def test_retry_preserves_rng_durations_and_resume(monkeypatch):
    c = fixture_cache()
    monkeypatch.setattr(cleanup, "check_root", lambda root: None)
    monkeypatch.setattr(cleanup, "voice_rows", lambda *args: {1: "0" * 45 + "2" * 5})
    opts = {"voice_crop_max_frames": 25}
    base = Sampler(c, **opts)
    s = cleanup.CleanupSampler(c, voices=("x", "sha"), **opts)
    refs = [1] * 50 + [0, -1]
    state = s.state_dict()
    old = base._pick_voice_crops(refs)
    new = s._pick_voice_crops(refs)
    assert old != new and old[-2:] == new[-2:]
    assert all(length == 25 and start >= 21 for start, length in new[:-2])
    equal(base.state_dict(), s.state_dict())
    s.load_state_dict(state)
    assert new == s._pick_voice_crops(refs)
    equal(base.plan(16), s.plan(16))


def test_activity_fallback_and_boundaries():
    assert cleanup.activity([-60] * 4 + [-50] * 4 + [-40] * 4) == "012"
    with pytest.raises(ValueError):
        cleanup.activity([float("nan")] * 4)
    assert cleanup.retry("0" * 50, 3, 4, 25) == 4
    assert cleanup.retry("0" * 25 + "2", 3, 0, 25) == 0
    assert cleanup.retry("1" + "0" * 24 + "22", 3, 0, 25) == 0
    assert cleanup.retry("0" * 25 + "22", 3, 0, 25) == 2
    assert cleanup.retry("0" * 25 + "22", 3, 0, 27) == 0
    assert cleanup.retry("", -1, 0, 0) == 0


def test_pins_and_row_identity(tmp_path):
    assert manifest.digest(TARGETS) == manifest.TARGETS
    rows = json.loads(TARGETS.read_text())
    a = {
        k: {}
        for k in ["split", "db_id", "language", "frames", "token_length", "variety"]
    }
    # Sparse representation of the original global row positions.
    a["split"] = np.zeros(max(r[0] for r in rows) + 1, dtype=np.int8)
    for i, key, lang, f, t, _ in rows:
        for k, v in [
            ("db_id", key),
            ("language", lang),
            ("frames", f),
            ("token_length", t + 1),
            ("variety", 0),
        ]:
            a[k][i] = v
    languages = {r[2]: r[2] for r in rows}
    assert len(manifest.target_ids(TARGETS, a, languages)) == 154
    a["db_id"][rows[0][0]] += 1
    with pytest.raises(ValueError, match="identity"):
        manifest.target_ids(TARGETS, a, languages)
    bad = tmp_path / "index.npz"
    bad.write_bytes(TARGETS.read_bytes() + b" ")
    with pytest.raises(ValueError, match="hash"):
        manifest.target_ids(bad, a, languages)
    with pytest.raises(ValueError, match="Unrecognized"):
        manifest.check_root(tmp_path)


def test_voice_manifest(tmp_path):
    path = tmp_path / "voices.json"
    row = {"i": 0, "db_id": 42, "mask": "0022"}
    path.write_text(
        json.dumps(
            {"version": "v51-rms-50-40", "index": manifest.ORIGINAL, "voices": [row]}
        )
    )
    a = {"split": [0], "db_id": [42], "voice_frames": [4]}
    sha = manifest.digest(path)
    assert manifest.voice_rows(path, sha, a) == {0: "0022"}
    with pytest.raises(ValueError, match="hash"):
        manifest.voice_rows(path, "bad", a)
    a["voice_frames"][0] = 3
    with pytest.raises(ValueError, match="identity"):
        manifest.voice_rows(path, sha, a)


def test_both_switches(monkeypatch):
    c = fixture_cache()
    monkeypatch.setattr(cleanup, "check_root", lambda root: None)
    monkeypatch.setattr(cleanup, "target_ids", lambda *args: frozenset([1]))
    monkeypatch.setattr(cleanup, "voice_rows", lambda *args: {1: "0" * 45 + "2" * 5})
    s = cleanup.CleanupSampler(
        c, exclude=TARGETS, voices=("x", "sha"), voice_crop_max_frames=25
    )
    plan = s.prepare(16, pin=False)
    assert np.all(plan["ids"] == 0) and np.all(plan["refs"] == 1)
    assert np.all(plan["stitch_ids"] == -1)
    z, mask, _, v, lengths = plan["batches"][0]
    assert torch.all(v[:, 0, 0] >= 121) and torch.all(lengths == 25)
    assert torch.all(mask.sum(dim=1) == 30)
    assert torch.equal(z[0, :30, 0], torch.arange(30, dtype=torch.float32))
