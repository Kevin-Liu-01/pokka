"""Review-gated, training-only histories. Store no new dataset or release files."""

import hashlib
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from pokka.data.cache import collate
from pokka.data.shards import reference_disjoint
from pokka.train_lib.recovery_v51 import K, REENTRY, normalized, rollout


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked_row(cache, row, family):
    a = cache.a
    i, ref = row["target"], row["reference"]
    for index in (i, ref):
        if type(index) is not int or not 0 <= index < len(a["split"]) or a["split"][index] != 0:
            raise ValueError("Only valid training indices are allowed")
    if (i == ref or not a["voice_key"][i] or a["voice_key"][i] != a["voice_key"][ref]
            or not reference_disjoint(a, i, ref) or a["voice_frames"][ref] < 25):
        raise ValueError("Require a separate, disjoint same-speaker reference")
    length = int(a["frames"][i])
    start = row["start"]
    if type(start) is not int or not 6 <= start <= length or length > 300:
        raise ValueError("Invalid causal prefix")
    if family == "stop":
        audit = row.get("acoustic_endpoint", {})
        acoustic = (3*20 <= audit.get("tail_ms", 0) <= 32*20 and audit.get("level", 0) >= .012
                    and audit.get("final_rms", 1) <= min(.008, .15 * audit.get("level", 0))
                    and audit.get("active_fraction", 0) >= .35)
        if start != length or (row.get("verified_complete") is not True and not acoustic):
            raise ValueError("Require audited completion at the original end")
    elif family == "mid":
        if start + K + REENTRY >= length or row.get("verified_interior") is not True:
            raise ValueError("Require an audited speech interior with room for recovery")
    else:
        raise ValueError(family)
    batch = collate(cache, [i], [ref], pin=False,
                    voice_crops=[(0, min(75, int(a["voice_frames"][ref])))])
    raw, _, texts, voice, counts = batch
    if (not torch.isfinite(raw).all() or not torch.isfinite(voice).all()
            or not texts[0].numel() or len(texts[0]) + int(counts[0]) + length + K + 2 > 2048):
        raise ValueError("Invalid or oversized training conditioning")
    return batch


def condition_hash(batch):
    raw, mask, texts, voice, counts = batch
    h = hashlib.sha256()
    for tensor in (raw, mask, *texts, voice, counts):
        h.update(str((tensor.shape, tensor.dtype)).encode())
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or len({row["target"] for row in rows}) != len(rows):
        raise ValueError("Require nonempty unique target indices")
    return rows


@torch.no_grad()
def prepare(cache, model, mimi, family, manifest, output, student_sha, seed):
    from pocket_tts.modules.stateful_module import init_states
    from scipy.io.wavfile import write

    rows = read_rows(manifest)
    device = model.flow_lm.emb_mean.device
    records, tensors = [], {}
    for row in rows:
        batch = checked_row(cache, row, family)
        raw, mask, texts, voice, counts = batch
        start, i = row["start"], row["target"]
        key = str(i)
        draw_seed = seed + i
        clean = normalized(model, raw[:, :start].to(device))
        g, logits = rollout(model, clean, (texts, voice.to(device), counts), draw_seed)
        tensors[key] = g.cpu().contiguous()
        records.append(dict(row=row, seed=draw_seed, condition=condition_hash(batch),
                            language=int(cache.a["language"][i]), logits=logits[0].tolist()))
        if family == "mid":
            # Review the exact normalized-to-raw splice before allowing it into training.
            original = raw[:, :int(mask.sum())]
            spliced = original.clone()
            spliced[:, start:start+K] = (g * model.flow_lm.emb_std + model.flow_lm.emb_mean).cpu()
            for suffix, audio in (("original", original), ("splice", spliced)):
                state = init_states(mimi, batch_size=1, sequence_length=10000)
                wav = mimi.decode_from_latent(audio, state)[0, 0].float().cpu().numpy()
                write(output / f"{i}-{suffix}.wav", 24000, wav)
    path = output / "frames.safetensors"
    save_file(tensors, str(path))
    index = dict(family=family, student=student_sha, seed=seed, frames_sha=digest(path),
                 manifest_sha=digest(manifest), records=records)
    (output / "index.json").write_text(json.dumps(index, indent=2))
    if family == "mid":
        template = dict(index_sha=digest(output / "index.json"),
                        aligned={str(r["target"]): None for r in rows})
        (output / "review-template.json").write_text(json.dumps(template, indent=2))


def open_bank(bank, family, student_sha, seed, review=None):
    index = json.loads((bank / "index.json").read_text())
    frames = bank / "frames.safetensors"
    if (index["family"] != family or index["student"] != student_sha
            or index["seed"] != seed or index["frames_sha"] != digest(frames)):
        raise ValueError("History bank provenance mismatch")
    records = index["records"]
    keys = {str(r["row"]["target"]) for r in records}
    generated = load_file(str(frames))
    if not keys or len(keys) != len(records) or keys != generated.keys():
        raise ValueError("Missing or duplicate histories")
    if family == "mid":
        if review is None:
            raise ValueError("Missing independent splice review")
        decisions = json.loads(Path(review).read_text())
        aligned = decisions["aligned"]
        if (decisions["index_sha"] != digest(bank / "index.json") or aligned.keys() != keys
                or not all(type(x) is bool for x in aligned.values())):
            raise ValueError("Incomplete or mismatched alignment review")
        records = [r for r in records if aligned[str(r["row"]["target"])]]
    elif review is not None:
        raise ValueError("No outcome-based filtering for completed histories")
    for record in records:
        i = record["row"]["target"]
        g = generated[str(i)]
        if record["seed"] != seed + i or g.shape != (1, K, 32) or not torch.isfinite(g).all():
            raise ValueError("Invalid cached history")
    return records, generated


def stratified_order(records, seed):
    """One randomized draw per available language each round, without replacement."""
    rng = random.Random(seed)
    pools = {}
    for record in records:
        pools.setdefault(record["language"], []).append(record)
    for pool in pools.values():
        rng.shuffle(pool)
    while pools:
        languages = sorted(pools)
        rng.shuffle(languages)
        for lang in languages:
            yield pools[lang].pop()
            if not pools[lang]:
                del pools[lang]


def materialize(cache, record, family):
    batch = checked_row(cache, record["row"], family)
    if condition_hash(batch) != record["condition"]:
        raise ValueError("Cached conditioning or original audio changed")
    return batch
