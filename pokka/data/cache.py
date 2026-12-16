"""RAM-efficient Pokka v5 data cache over V5_ROOT token overlay + V4_ROOT Mimi shards.

Supports fast O(1) training-time dropout directly from pre-parsed safetensors spans:
  - EN & FR: 15% word-level + 5% full-sentence raw-BPE dropout
  - RU:      15% word-level + 5% full-sentence unstressed dropout
  - AR-MSA:  80% vocalized / 20% stripped dropout (configurable)
  - Variety: 70% variety-tag keep probability across all 10 varieties
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import resource
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from pokka.constants import (
    CJK_LANGUAGES,
    LANGUAGE_SHARES,
    LANGUAGES,
    V5_ROOT,
    V5_TOKENIZER_PATH,
    VARIETIES,
    compute_temperature_shares,
)
from pokka.data.shards import (
    FRAME_BUCKETS,
    BaseSampler,
    MmapShard,
    _load_shard,
    reference_disjoint,
    to_device,
)

__all__ = ["Cache", "Sampler", "collate", "to_device"]


def _mix_word_spans(
    phon_body: np.ndarray,
    raw_table,
    span_row: int,
    word_drop_prob: float,
    sent_drop_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fast O(1) word-level & sentence-level dropout over pre-parsed EN/FR/RU spans."""
    if sent_drop_prob > 0.0 and rng.random() < sent_drop_prob:
        lo, hi = raw_table["offsets"][span_row : span_row + 2]
        return raw_table["tokens"][lo:hi]
    if word_drop_prob <= 0.0:
        return phon_body

    s_lo, s_hi = raw_table["span_offsets"][span_row : span_row + 2]
    n_spans = int(s_hi - s_lo)
    if n_spans <= 0:
        return phon_body

    droppable = raw_table["droppable"][s_lo:s_hi]
    drops = (droppable != 0) & (rng.random(n_spans) < word_drop_prob)
    if not drops.any():
        return phon_body

    r_lo, r_hi = raw_table["offsets"][span_row : span_row + 2]
    raw_body = raw_table["tokens"][r_lo:r_hi]
    if drops.all():
        return raw_body

    p_lens = raw_table["phon_lens"][s_lo:s_hi]
    r_lens = raw_table["raw_lens"][s_lo:s_hi]
    out_parts = []
    p_cur = 0
    r_cur = 0
    for k in range(n_spans):
        pl = int(p_lens[k])
        rl = int(r_lens[k])
        if drops[k]:
            out_parts.append(raw_body[r_cur : r_cur + rl])
        else:
            out_parts.append(phon_body[p_cur : p_cur + pl])
        p_cur += pl
        r_cur += rl
    return np.concatenate(out_parts) if out_parts else phon_body


class Cache:
    def __init__(
        self,
        root: Path = V5_ROOT,
        load_workers: int = 4,
        rank: int = 0,
        use_mmap: bool = True,
        en_word_drop_prob: float = 0.15,
        en_sent_drop_prob: float = 0.05,
        fr_word_drop_prob: float = 0.15,
        fr_sent_drop_prob: float = 0.05,
        ru_word_drop_prob: float = 0.15,
        ru_sent_drop_prob: float = 0.05,
        arabic_diacritic_keep_prob: float = 0.80,
        arabic_diacritic_strip_prob: float = 0.20,
        arabic_diacritic_partial_prob: float = 0.00,
        variety_tag_keep_prob: float = 0.70,
        temp_alpha: float | None = None,
        prewarm_page_cache: bool = True,
        urdu_share_cap: float = 1.0,
    ):
        self.root = Path(root)
        self.meta = json.loads((self.root / "catalog.json").read_text())
        assert self.meta["languages"] == LANGUAGES
        self.a = dict(np.load(self.root / "index.npz"))
        self._trim_start: np.ndarray | None = None
        self._trim_end: np.ndarray | None = None
        self._orig_frames: np.ndarray | None = None

        frontend = self.meta["frontend"]
        self.lang_ids = [frontend["lang_token_ids"][lang] for lang in LANGUAGES]
        self.var_ids = [0] + [frontend["variety_token_ids"][v] for v in VARIETIES]
        self.var_id_set = frozenset(self.var_ids[1:])
        self.cjk_lang_ids = frozenset(LANGUAGES.index(l) for l in CJK_LANGUAGES)
        self.tokens = _load_shard(self.root / "v5_tokens.safetensors", use_mmap)

        tok_path = Path(frontend.get("tokenizer_path", V5_TOKENIZER_PATH))
        if not tok_path.exists():
            tok_path = V5_TOKENIZER_PATH
        if tok_path.exists():
            _tok = Tokenizer.from_file(str(tok_path))
            self.bpe = _tok.compile() if hasattr(_tok, "compile") else _tok
        else:
            self.bpe = None
        self.space_token_id: int | None = (
            self.bpe.token_to_id("Ġ") if self.bpe is not None else None
        )

        self.en_word_drop = en_word_drop_prob
        self.en_sent_drop = en_sent_drop_prob
        self.fr_word_drop = fr_word_drop_prob
        self.fr_sent_drop = fr_sent_drop_prob
        self.ru_word_drop = ru_word_drop_prob
        self.ru_sent_drop = ru_sent_drop_prob

        self.en_lang = LANGUAGES.index("en")
        self.fr_lang = LANGUAGES.index("fr")
        self.ru_lang = LANGUAGES.index("ru")
        self.arabic = LANGUAGES.index("ar")

        def _opt_shard(name: str):
            p = self.root / name
            return _load_shard(p, use_mmap) if p.exists() else None

        self.en_raw = _opt_shard("v5_en_raw_tokens.safetensors")
        self.fr_raw = _opt_shard("v5_fr_raw_tokens.safetensors")
        self.ru_raw = _opt_shard("v5_ru_unstressed_tokens.safetensors")

        probs = [
            arabic_diacritic_keep_prob,
            arabic_diacritic_strip_prob,
            arabic_diacritic_partial_prob,
        ]
        if (
            min(probs) < 0
            or not np.isclose(sum(probs), 1)
            or not 0 <= variety_tag_keep_prob <= 1
        ):
            raise ValueError("Invalid Arabic or variety dropout probabilities")
        self.keep, self.strip, self.var_keep = probs[0], probs[1], variety_tag_keep_prob
        if np.any(self.a["ar_vocalized_idx"] >= 0):
            if probs[1]:
                self.stripped = _load_shard(
                    self.root / "ar_stripped_tokens.safetensors", use_mmap
                )
            if probs[2]:
                with (self.root / "ar_vocalized.jsonl").open() as rows:
                    self.vocalized = [json.loads(row)["text"] for row in rows]
                if self.bpe is None:
                    raise FileNotFoundError(f"Tokenizer required for partial Arabic diacritic dropout: {tok_path}")

        shard_paths = [s["path"] for s in self.meta["shards"]]
        if use_mmap:
            needed = len(shard_paths) + 4096
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            if soft < needed:
                target = min(needed, hard) if hard != resource.RLIM_INFINITY else needed
                if target >= len(shard_paths) + 512:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
                else:
                    use_mmap = False
        self.use_mmap = use_mmap
        self.shards = [None] * len(shard_paths)
        if load_workers > 1:
            with ThreadPoolExecutor(max_workers=load_workers) as pool:
                for i, sd in enumerate(
                    pool.map(lambda p: _load_shard(p, use_mmap), shard_paths)
                ):
                    self.shards[i] = sd
        else:
            for i, sp in enumerate(shard_paths):
                self.shards[i] = _load_shard(sp, use_mmap)

        if (
            use_mmap
            and prewarm_page_cache
            and rank == 0
            and hasattr(mmap, "MADV_WILLNEED")
        ):
            def _advise(shard: MmapShard) -> None:
                shard._mm.madvise(mmap.MADV_WILLNEED)

            with ThreadPoolExecutor(max_workers=max(2, load_workers)) as pool:
                list(pool.map(_advise, self.shards))

        n = len(self.a["frames"])
        self.recompute_buckets()

        self.weights = np.ones(n, dtype=np.float64)
        if "mosel_voxpopuli" in self.meta["sources"]:
            self.weights[
                self.a["source"] == self.meta["sources"].index("mosel_voxpopuli")
            ] *= 0.5

        train = self.a["split"] == 0
        shares = np.asarray(LANGUAGE_SHARES, dtype=np.float64)
        if temp_alpha is not None:
            hours = (
                np.bincount(
                    self.a["language"][train],
                    self.a["frames"][train],
                    minlength=len(LANGUAGES),
                )
                / 45000
            )
            shares = np.array(
                compute_temperature_shares(
                    dict(zip(LANGUAGES, hours)), alpha=temp_alpha
                )
            )
            ur = LANGUAGES.index("ur")
            if not 0 < urdu_share_cap <= 1:
                raise ValueError("urdu_share_cap must be in (0, 1]")
            if shares[ur] > urdu_share_cap:
                shares *= (1 - urdu_share_cap) / (1 - shares[ur])
                shares[ur] = urdu_share_cap
        self.shares = shares
        assert abs(shares.sum() - 1.0) < 1e-9
        for lang in range(len(LANGUAGES)):
            m = (self.a["language"] == lang) & train
            denom = float(np.sum(self.weights[m] * self.a["frames"][m]))
            assert denom > 0, f"No training frames for language {LANGUAGES[lang]}"
            self.weights[self.a["language"] == lang] *= shares[lang] / denom

        nonzero = np.flatnonzero(self.a["voice_key"] != 0)
        if len(nonzero):
            sp = self.a["split"][nonzero].astype(np.int64)
            vk = self.a["voice_key"][nonzero].astype(np.int64)
            keys = (sp << 32) | (vk & 0xFFFFFFFF)
            order = np.argsort(keys, kind="stable")
            sorted_idx = nonzero[order].astype(np.int64, copy=False)
            sorted_keys = keys[order]
            uniq_keys, starts = np.unique(sorted_keys, return_index=True)
            groups = np.split(sorted_idx, starts[1:])
            self.voices: dict[tuple[int, int], np.ndarray] = {
                (int(k >> 32), int(k & 0xFFFFFFFF)): g
                for k, g in zip(uniq_keys.tolist(), groups, strict=True)
            }
        else:
            self.voices = {}

    def recompute_buckets(self) -> None:
        """Compute joint `(audio_bucket, total_seq_bin)` bucket IDs from current frame counts."""
        frames = self.a["frames"]
        assert int(frames.max()) <= int(FRAME_BUCKETS[-1])
        audio_bucket = np.searchsorted(FRAME_BUCKETS, frames)
        total_length = (
            self.a["token_length"].astype(np.int32)
            + self.a["voice_frames"]
            + frames
        )
        prefix_bins = np.arange(64, 1025, 64)
        self.bucket_stride = len(prefix_bins) + 1
        self.bucket = audio_bucket * self.bucket_stride + np.searchsorted(
            prefix_bins, total_length
        )

    def audio(self, i, field):
        shard = self.shards[self.a["shard"][i]]
        j = self.a["local_idx"][i]
        lo, hi = shard[field + "_offsets"][j : j + 2]
        out = shard[field][lo:hi]
        if field == "latent" and self._trim_start is not None:
            ts = int(self._trim_start[i])
            te = int(self._trim_end[i])
            if ts or te:
                end = len(out) - te if te else len(out)
                return out[ts:end]
        return out

    @staticmethod
    def body(table, idx):
        lo, hi = table["offsets"][idx : idx + 2]
        return table["tokens"][lo:hi]

    def text_body(self, i, rng=None):
        """Return text body tokens (without <|lang|>/<|var|> prefix), applying train-only dropout."""
        lang = int(self.a["language"][i])
        training = self.a["split"][i] == 0 and rng is not None
        body = self.body(self.tokens, self.a["token_idx"][i])

        if training:
            span_cfg = {
                self.en_lang: (self.en_raw, "en_span_idx", self.en_word_drop, self.en_sent_drop),
                self.fr_lang: (self.fr_raw, "fr_span_idx", self.fr_word_drop, self.fr_sent_drop),
                self.ru_lang: (self.ru_raw, "ru_span_idx", self.ru_word_drop, self.ru_sent_drop),
            }.get(lang)
            if span_cfg is not None:
                raw_table, idx_key, w_drop, s_drop = span_cfg
                if raw_table is not None:
                    sr = int(self.a[idx_key][i])
                    if sr >= 0:
                        body = _mix_word_spans(body, raw_table, sr, w_drop, s_drop, rng)
            elif lang == self.arabic:
                ar = int(self.a["ar_vocalized_idx"][i])
                if ar >= 0:
                    draw = rng.random()
                    if draw >= self.keep + self.strip:
                        from pokka.frontend import (
                            clean_text,
                            strip_arabic_diacritics,
                        )

                        text = strip_arabic_diacritics(
                            self.vocalized[ar], drop_prob=0.5, rng=rng
                        )
                        cleaned = clean_text(text, "ar")
                        parts = (
                            re.split("(<)", cleaned)
                            if re.search(r"<(?:\||zh:|ja:|ko:|yue:|en:|fr:)", cleaned)
                            else [cleaned]
                        )
                        body = np.asarray(
                            [
                                token
                                for part in parts
                                if part
                                for token in self.bpe.encode(
                                    part, add_special_tokens=False
                                ).ids
                            ],
                            dtype=np.int64,
                        )
                    elif draw >= self.keep:
                        body = self.body(self.stripped, ar)
        return body

    def text(self, i, rng=None):
        lang = int(self.a["language"][i])
        training = self.a["split"][i] == 0 and rng is not None
        body = self.text_body(i, rng)

        prefix = [self.lang_ids[lang]]
        variety = int(self.a["variety"][i])
        if variety and (not training or rng.random() < self.var_keep):
            prefix.append(self.var_ids[variety])
        return np.concatenate((prefix, body)).astype(np.int64, copy=False)

    def row(self, i, rng=None):
        return self.audio(i, "latent"), self.audio(i, "voice"), self.text(i, rng)

    def moments(self):
        digest = hashlib.sha256((self.root / "catalog.json").read_bytes())
        digest.update(self.weights)
        path = self.root / f"moments-{digest.hexdigest()}.npz"
        if path.exists():
            with np.load(path) as moments:
                return moments["mean"], moments["std"]
        total = 0.0
        summ = np.zeros(32, dtype=np.float64)
        sq = np.zeros(32, dtype=np.float64)
        a = self.a
        frames_arr = self._orig_frames if self._orig_frames is not None else a["frames"]
        train = np.flatnonzero(a["split"] == 0)
        ids_by_shard = train[np.argsort(a["shard"][train], kind="stable")]
        bounds = np.searchsorted(
            a["shard"][ids_by_shard], np.arange(len(self.shards) + 1)
        )
        for si, s in enumerate(self.shards):
            ids = ids_by_shard[bounds[si] : bounds[si + 1]]
            if not len(ids):
                continue
            j = a["local_idx"][ids]
            w = self.weights[ids]
            summ += (s["sum"][j] * w[:, None]).sum(0)
            sq += (s["sumsq"][j] * w[:, None]).sum(0)
            total += float(np.dot(w, frames_arr[ids]))
        mean = summ / total
        std = np.sqrt(np.maximum(sq / total - mean**2, 1e-8))
        mean, std = mean.astype("float32"), std.astype("float32")
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
            np.savez(tmp, mean=mean, std=std)
        os.replace(tmp.name, path)
        return mean, std


def _select_voice_crops(
    a_vframes: np.ndarray,
    refs,
    *,
    do_crop: bool,
    min_frames: int,
    max_frames: int,
    rng: np.random.Generator | None,
    a_split: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    crops: list[tuple[int, int]] = []
    for r in refs:
        ri = int(r)
        if ri < 0:
            crops.append((0, 0))
            continue
        vlen = int(a_vframes[ri])
        can_crop = (
            do_crop
            and rng is not None
            and min_frames > 0
            and vlen > min_frames
            and (a_split is None or a_split[ri] == 0)
        )
        if can_crop:
            hi = min(max_frames, vlen)
            clen = int(rng.integers(min_frames, hi + 1))
            start = int(rng.integers(0, vlen - clen + 1))
            crops.append((start, clen))
        else:
            crops.append((0, vlen))
    return crops


class Sampler(BaseSampler):
    """Length-bucketed sampler with synchronized bucket RNG across DDP ranks."""

    def __init__(
        self,
        cache: Cache,
        seed: int = 470,
        split: int = 0,
        language: int | None = None,
        variety: int | None = None,
        rank: int = 0,
        text_dropout: float = 0,
        voice_dropout: float = 0,
        voice_crop_min_frames: int = 25,
        voice_crop_max_frames: int = 75,
        stitch_prob: float = 0.15,
    ):
        self.split = split
        self.text_dropout = text_dropout if split == 0 else 0
        self.voice_dropout = voice_dropout if split == 0 else 0
        self.voice_crop_min = voice_crop_min_frames if split == 0 else 0
        self.voice_crop_max = voice_crop_max_frames if split == 0 else 0
        self.stitch_prob = stitch_prob if split == 0 else 0.0
        self.c = cache
        self.bucket_rng = np.random.default_rng(seed)
        self.clip_rng = np.random.default_rng(seed + 100003 * (rank + 1))
        a = cache.a
        mask = a["split"] == split
        if language is not None:
            mask &= a["language"] == language
        if variety is not None:
            mask &= a["variety"] == variety
        self.groups = []
        mass = []
        subset = np.flatnonzero(mask)
        ids_by_bucket = subset[np.argsort(cache.bucket[subset], kind="stable")]
        buckets, starts = np.unique(cache.bucket[ids_by_bucket], return_index=True)
        for joint, ids in zip(buckets, np.split(ids_by_bucket, starts[1:])):
            b = joint // cache.bucket_stride
            w = (
                cache.weights[ids]
                if split == 0
                else np.ones(len(ids), dtype=np.float64)
            )
            cdf = np.cumsum(w)
            self.groups.append((b, ids, cdf))
            mass.append(cdf[-1])
        self.mass = np.cumsum(mass)

    def _pick_voice_crops(self, refs: np.ndarray) -> list[tuple[int, int]]:
        """Choose (start, length) voice crops per example; train-only U[min, min(max, full)]."""
        return _select_voice_crops(
            self.c.a["voice_frames"],
            refs,
            do_crop=self.split == 0,
            min_frames=self.voice_crop_min,
            max_frames=self.voice_crop_max,
            rng=self.clip_rng,
        )

    def _stitch_pair(
        self,
        i: int,
        ref: int,
        t1: np.ndarray,
        v_len: int,
        bucket_frames: int,
        frame_budget: int,
    ) -> tuple[int, np.ndarray, int] | None:
        """Pick a length-matched, same-speaker, same-language, same-variety second clip to stitch."""
        a = self.c.a
        vk = int(a["voice_key"][i])
        if vk == 0:
            return None
        pool = self.c.voices.get((0, vk))
        if pool is None or len(pool) < 2:
            return None

        lang_i = int(a["language"][i])
        var_i = int(a["variety"][i])
        f1 = int(a["frames"][i])
        max_audio = int(FRAME_BUCKETS[-1])
        # Cap stitched pair near 2x the current length bucket so all 32 clips in a stitched
        # batch stay tightly length-matched (preventing 60%+ padding blowup in short buckets).
        soft_max_audio = min(max_audio, max(bucket_frames * 2 + 16, f1 + 64))
        t1_prefix_len = 2 if (len(t1) >= 2 and int(t1[1]) in self.c.var_id_set) else 1
        has_body1 = len(t1) > t1_prefix_len

        best_j = -1
        best_diff = 1 << 30
        best_f2 = 0
        for _ in range(16):
            j = int(pool[self.clip_rng.integers(len(pool))])
            if j == i or j == ref:
                continue
            if int(a["language"][j]) != lang_i or int(a["variety"][j]) != var_i:
                continue
            f2 = int(a["frames"][j])
            if f1 + f2 > soft_max_audio:
                continue
            if not reference_disjoint(a, i, j):
                continue
            if ref >= 0 and not reference_disjoint(a, j, ref):
                continue
            diff = abs(f2 - f1)
            if diff < best_diff:
                best_diff = diff
                best_j = j
                best_f2 = f2
                if diff <= 16:
                    break

        if best_j < 0:
            return None

        body2 = self.c.text_body(best_j, self.clip_rng)
        need_space = (
            lang_i not in self.c.cjk_lang_ids
            and self.c.space_token_id is not None
            and has_body1
            and len(body2) > 0
            and int(t1[-1]) != self.c.space_token_id
            and int(body2[0]) != self.c.space_token_id
        )
        if need_space:
            stitched_text = np.concatenate(
                (t1, np.array([self.c.space_token_id], dtype=np.int64), body2)
            ).astype(np.int64, copy=False)
        else:
            stitched_text = np.concatenate((t1, body2)).astype(np.int64, copy=False)

        audio_aligned = math.ceil((f1 + best_f2 + 1) / 16) * 16
        total_seq = 1 + v_len + len(stitched_text) + audio_aligned
        if total_seq > frame_budget or total_seq > 2048:
            return None
        return best_j, stitched_text, f1 + best_f2

    def prepare(self, n: int = 32, frame_budget: int = 65536, pin: bool = True):
        ids, refs, bucket = self.plan(n)
        # Synchronized batch-level stitch decision across DDP ranks (uses bucket_rng):
        # 85% of batches stay pure unstitched (~10% padding, v4 parity); 15% of batches stitch
        # all eligible clips to matched ~2x length across every rank with zero straggler skew.
        stitch_batch = (
            self.split == 0
            and self.stitch_prob > 0.0
            and bool(self.bucket_rng.random() < self.stitch_prob)
        )
        no_ref_frac = float(np.mean(refs < 0))
        if self.voice_dropout:
            refs[self.clip_rng.random(n) < self.voice_dropout] = -1

        voice_crops = self._pick_voice_crops(refs)
        voice_lens = np.array([clen for _, clen in voice_crops], dtype=np.int64)

        texts = [self.c.text(int(i), self.clip_rng) for i in ids]
        clip_frames = self.c.a["frames"][ids].astype(np.int64, copy=True)
        stitch_ids = np.full(n, -1, dtype=np.int64)

        if stitch_batch:
            for k in range(n):
                res = self._stitch_pair(
                    int(ids[k]),
                    int(refs[k]),
                    texts[k],
                    int(voice_lens[k]),
                    bucket,
                    frame_budget,
                )
                if res is not None:
                    j, stitched_text, total_frames = res
                    stitch_ids[k] = j
                    texts[k] = stitched_text
                    clip_frames[k] = total_frames

        if self.text_dropout:
            texts = [
                t[:0] if drop else t
                for t, drop in zip(texts, self.clip_rng.random(n) < self.text_dropout)
            ]

        prefix = np.array(
            [1 + len(t) + int(vl) for t, vl in zip(texts, voice_lens)],
            dtype=np.int64,
        )
        order = np.argsort(-(prefix + clip_frames), kind="stable")
        ids = ids[order]
        stitch_ids = stitch_ids[order]
        refs = refs[order]
        prefix = prefix[order]
        clip_frames = clip_frames[order]
        texts = [texts[i] for i in order]
        voice_crops = [voice_crops[i] for i in order]

        batches = []
        off = 0
        while off < n:
            end = off + 1
            while end < n:
                audio = (
                    math.ceil((int(clip_frames[off : end + 1].max()) + 1) / 16) * 16
                )
                max_prefix = int(prefix[off : end + 1].max())
                if (end + 1 - off) * (audio + max_prefix) > frame_budget:
                    break
                end += 1
            batches.append(
                collate(
                    self.c,
                    ids[off:end],
                    refs[off:end],
                    pin,
                    texts[off:end],
                    stitch_ids=stitch_ids[off:end],
                    voice_crops=voice_crops[off:end],
                )
            )
            off = end
        audio_slots = sum(b[1].numel() for b in batches)
        seq_slots = sum(
            len(b[2])
            * (b[1].shape[1] + 1 + max(len(t) + int(v) for t, v in zip(b[2], b[4])))
            for b in batches
        )
        frames = int(clip_frames.sum())
        used = frames + int(prefix.sum()) + n
        return {
            "no_reference_fraction": no_ref_frac,
            "stitched_fraction": float(np.mean(stitch_ids >= 0)),
            "text_tokens": sum(map(len, texts)),
            "audio_slots": audio_slots,
            "seq_slots": seq_slots,
            "seq_used": used,
            "audio_pad_frac": 1 - frames / audio_slots,
            "total_seq_pad_frac": 1 - used / seq_slots,
            "batches": batches,
            "ids": ids,
            "stitch_ids": stitch_ids,
            "clip_frames": clip_frames,
            "refs": refs,
            "frames": frames,
            "examples": n,
            "state": self.state_dict(),
            "bucket": bucket,
        }


def collate(
    c: Cache,
    ids,
    refs,
    pin: bool = True,
    tokens=None,
    stitch_ids=None,
    voice_crops: list[tuple[int, int]] | None = None,
    crop_voice: bool = False,
    voice_crop_min_frames: int = 25,
    voice_crop_max_frames: int = 75,
    rng: np.random.Generator | None = None,
):
    n = len(ids)
    if stitch_ids is None:
        lengths = c.a["frames"][ids].astype(np.int64, copy=False)
    else:
        lengths = np.array(
            [
                int(c.a["frames"][i]) + (int(c.a["frames"][j]) if int(j) >= 0 else 0)
                for i, j in zip(ids, stitch_ids)
            ],
            dtype=np.int64,
        )
    T = math.ceil((int(lengths.max()) + 1) / 16) * 16

    if voice_crops is None:
        voice_crops = _select_voice_crops(
            c.a["voice_frames"],
            refs,
            do_crop=crop_voice,
            min_frames=voice_crop_min_frames,
            max_frames=voice_crop_max_frames,
            rng=rng,
            a_split=c.a["split"],
        )

    voice_lengths = np.array([clen for _, clen in voice_crops], dtype=np.int64)
    V = max(1, math.ceil(int(voice_lengths.max()) / 8) * 8)
    z = torch.zeros((n, T, 32), dtype=torch.float32, pin_memory=pin)
    v = torch.zeros((n, V, 32), dtype=torch.float32, pin_memory=pin)
    texts = []
    for k, (i, r) in enumerate(zip(ids, refs)):
        target = c.audio(int(i), "latent")
        z[k, : len(target)].copy_(torch.from_numpy(np.array(target, copy=True)))
        if stitch_ids is not None and int(stitch_ids[k]) >= 0:
            target2 = c.audio(int(stitch_ids[k]), "latent")
            z[k, len(target) : len(target) + len(target2)].copy_(
                torch.from_numpy(np.array(target2, copy=True))
            )
        texts.append(torch.from_numpy(tokens[k] if tokens is not None else c.text(int(i))))
        if int(r) >= 0:
            start, clen = voice_crops[k]
            prompt = c.audio(int(r), "voice")[start : start + clen]
            v[k, : len(prompt)].copy_(torch.from_numpy(np.array(prompt, copy=True)))
    mask = torch.arange(T)[None, :] < torch.tensor(lengths[:, None])
    assert (~mask).any(1).all()
    return (
        z,
        mask.pin_memory() if pin else mask,
        texts,
        v,
        torch.tensor(voice_lengths, dtype=torch.long),
    )
