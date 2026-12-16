"""Fixed 25-language EMA listening probes for Pokka v5 (Prefix-LM inference + v5 frontend).

Covers all 25 languages plus v5 stress probes:
  - EN-US / EN-GB / EN-AU varieties + hard EN traps (Worcestershire, quinoa, $1,482.50, 37.5%)
  - FR silent letters, elisions, and liaison
  - RU lexical stress
  - AR-MSA vocalized vs unvocalized vs AR-EG dialect
  - ZH polyphones
  - PT-BR vs PT-PT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pocket_tts.modules.stateful_module import init_states
from safetensors.torch import load_file
from training.checkpointing import export_pocket_safetensors
from training.modules.builders import build_models

from pokka.constants import (
    LANGUAGES,
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_ROOT,
    V5_TOKENIZER_PATH,
    VARIETY_TO_IDX,
)
from pokka.data.shards import atomic_json
from pokka.frontend import PokkaV5Frontend, strip_arabic_diacritics
from pokka.train_lib.pretrain import load_args

V2_PROMPTS = {
    "en": "The morning sunlight filled the room as I opened the window. A gentle breeze moved quietly through the garden.",
    "cs": "Ráno jsem otevřel okno a poslouchal řeku. Petr přinesl čerstvý chléb a vyprávěl mi příběh o starém hradu.",
    "es": "Esta mañana abrí la ventana y escuché a los pájaros. Después preparé un café y salí a caminar por el jardín.",
    "ar": "فتحت النافذة هذا الصباح واستمعت إلى أصوات الطيور. ثم أعددت القهوة وخرجت للمشي في الحديقة.",
    "ru": "Утром я открыл окно и услышал пение птиц. Потом приготовил кофе и вышел прогуляться по тихому саду.",
    "fr": "Ce matin, j'ai ouvert la fenêtre pour écouter les oiseaux. Ensuite, j'ai préparé un café et je suis sorti marcher dans le jardin.",
    "pt": "Esta manhã abri a janela e ouvi o canto dos pássaros. Depois preparei um café e saí para caminhar pelo jardim.",
    "de": "Heute Morgen habe ich das Fenster geöffnet und den Vögeln gelauscht. Danach habe ich Kaffee gekocht und bin im Garten spazieren gegangen.",
    "it": "Stamattina ho aperto la finestra e ho ascoltato gli uccelli. Poi ho preparato un caffè e sono uscito a camminare in giardino.",
    "zh": "今天早上我打开窗户，听见了窗外清脆的鸟鸣。随后我泡了一杯热茶，在安静的花园里慢慢散步。",
    "ja": "今朝、窓を開けると鳥のさえずりが聞こえてきました。それから温かいお茶をいれて、静かな庭を散歩しました。",
    "ko": "오늘 아침 창문을 열자 새소리가 들려왔습니다. 그다음 따뜻한 차를 한 잔 끓여 조용한 정원을 천천히 걸었습니다.",
    "hi": "आज सुबह मैंने खिड़की खोली और पक्षियों की आवाज़ सुनी। फिर मैंने गरम चाय बनाई और शांत बगीचे में टहलने निकल गया।",
    "tr": "Bu sabah pencereyi açtım ve kuşların sesini dinledim. Ardından bir kahve hazırlayıp sessiz bahçede yürüyüşe çıktım.",
    "id": "Pagi ini saya membuka jendela dan mendengarkan kicauan burung. Setelah itu saya menyeduh kopi dan berjalan santai di taman.",
}

PROMPTS = {
    **V2_PROMPTS,
    "zh": "银行行长走过人行道，看见两行整齐的自行车。",
    "ja": "橋の端に立って、箸でお弁当を食べました。",
    "pl": "Rano otworzyłam okno i usłyszałam śpiew ptaków.",
    "nl": "Vanmorgen opende ik het raam en hoorde ik de vogels in de tuin.",
    "vi": "Sáng nay tôi mở cửa sổ và nghe tiếng chim hót trong vườn.",
    "fa": "امروز صبح پنجره را باز کردم و صدای پرندگان را شنیدم.",
    "uk": "Сьогодні вранці я відчинила вікно і почула спів птахів.",
    "yue": "今朝一起身，我就聽到出面啲雀仔喺度叫。",
    "sv": "I morse öppnade jag fönstret och hörde fåglarna sjunga.",
    "ur": "آج صبح میں نے کھڑکی کھولی اور پرندوں کی آواز سنی۔",
    "th": "เช้าวันนี้ฉันเปิดหน้าต่างและได้ยินเสียงนกร้องในสวน",
    "bn": "আজ সকালে জানালা খুলে বাগানে পাখির ডাক শুনলাম।",
    "ar": "فَتَحْتُ النَّافِذَةَ وَسَمِعْتُ صَوْتَ الْعَصَافِيرِ.",
}

PREFERRED_SOURCES = {
    "en": "hifitts2",
    "cs": "parczech",
    "es": "cml",
    "ar": "openbible",
    "ru": "yocpt",
    "fr": "cml",
    "pt": "cml",
    "de": "cml",
    "it": "cml",
    "zh": "emilia-original",
    "ja": "emilia-yodas",
    "ko": "emilia-yodas",
    "hi": "indicvoices-r",
    "tr": "commonvoice17",
    "id": "commonvoice17",
}


def _pick_reference(
    a: dict[str, np.ndarray],
    sources: list[str],
    lang_idx: int,
    pref_source: str = "",
    variety_idx: int | None = None,
) -> int | None:
    """Deterministically pick a clean validation reference clip from index.npz."""
    val_mask = (a["split"] == 1) & (a["language"] == lang_idx)
    if variety_idx is not None:
        val_mask = val_mask & (a["variety"] == variety_idx)
    cand = np.flatnonzero(val_mask)
    if not len(cand):
        return None
    dur = a["duration"][cand]
    good_dur = (dur >= 4.0) & (dur <= 15.0)
    if good_dur.any():
        cand = cand[good_dur]
    pref_id = sources.index(pref_source) if pref_source in sources else -1
    # Sort lexicographically by: (source != pref), (voice_frames < 40), (voice_key == 0), db_id/index
    src_miss = (a["source"][cand] != pref_id).astype(np.int64)
    short_voice = (a["voice_frames"][cand] < 40).astype(np.int64)
    no_vk = (a["voice_key"][cand] == 0).astype(np.int64)
    db_id = a["db_id"][cand] if "db_id" in a else cand
    order = np.lexsort((db_id, no_vk, short_voice, src_miss))
    return int(cand[order[0]])


def make_plan(run: Path, root: Path = V5_ROOT, languages: list[str] | None = None) -> Path:
    path = run / "sample-plan.json"
    if path.exists():
        return path
    catalog = json.loads((root / "catalog.json").read_text())
    a = dict(np.load(root / "index.npz"))
    sources = catalog["sources"]
    shards = catalog["shards"]
    active_set = set(LANGUAGES if languages is None else languages)

    def _entry(
        lang: str,
        text: str,
        idx: int,
        variety: str | None = None,
        label: str | None = None,
    ) -> dict:
        item = {
            "language": lang,
            "text": text,
            "reference_idx": idx,
            "reference_id": int(a["db_id"][idx]) if "db_id" in a else idx,
            "shard": shards[int(a["shard"][idx])]["path"],
            "local_idx": int(a["local_idx"][idx]),
            "source": sources[int(a["source"][idx])],
        }
        if variety is not None:
            item["variety"] = variety
        if label is not None:
            item["label"] = label
        return item

    items = []
    for lang_idx, lang in enumerate(LANGUAGES):
        if lang not in active_set:
            continue
        pref = PREFERRED_SOURCES.get(lang, "")
        idx = _pick_reference(a, sources, lang_idx, pref)
        assert idx is not None, f"No validation reference clip for {lang}"
        base_text = PROMPTS[lang]
        items.append(_entry(lang, base_text, idx))

        if lang == "en":
            en_us_idx = _pick_reference(a, sources, lang_idx, pref, VARIETY_TO_IDX["en-US"]) or idx
            en_gb_idx = _pick_reference(a, sources, lang_idx, pref, VARIETY_TO_IDX["en-GB"]) or idx
            en_au_idx = _pick_reference(a, sources, lang_idx, pref, VARIETY_TO_IDX["en-AU"]) or idx
            items.append(_entry("en", base_text, en_us_idx, variety="en-US", label="en-US"))
            items.append(
                _entry(
                    "en",
                    "The schedule for the aluminium and tomato shipment from Worcestershire was updated on the 19th.",
                    en_gb_idx,
                    variety="en-GB",
                    label="en-GB",
                )
            )
            items.append(
                _entry(
                    "en",
                    "Dr. Smith spent $1,482.50 on quinoa and hors d'oeuvres, up 37.5% from the Q3 forecast.",
                    en_au_idx,
                    variety="en-AU",
                    label="en-AU",
                )
            )
            items.append(
                _entry(
                    "en",
                    "Worcestershire sauce, quinoa, hyperbole, and synecdoche cost $1,482.50 — up 37.5% since 2026 in the API.",
                    en_us_idx,
                    variety="en-US",
                    label="en-traps",
                )
            )
        elif lang == "fr":
            items.append(
                _entry(
                    "fr",
                    "Monsieur a mangé des œufs sous l'averse; qu'est-ce qu'ils en pensent à l'automne?",
                    idx,
                    label="fr-elision",
                )
            )
        elif lang == "ru":
            items.append(
                _entry(
                    "ru",
                    "Утром я открыл окно и увидел старинный замок на берегу реки, где текла прохладная вода.",
                    idx,
                    label="ru-stress",
                )
            )
        elif lang == "pt":
            for variety in ("pt-BR", "pt-PT"):
                v_idx = _pick_reference(a, sources, lang_idx, pref, VARIETY_TO_IDX[variety]) or idx
                items.append(_entry("pt", base_text, v_idx, variety=variety, label=variety))
        elif lang == "ar":
            msa_idx = _pick_reference(a, sources, lang_idx, pref, VARIETY_TO_IDX["ar-MSA"]) or idx
            eg_idx = _pick_reference(a, sources, lang_idx, "", VARIETY_TO_IDX["ar-EG"]) or idx
            items.append(_entry("ar", base_text, msa_idx, variety="ar-MSA", label="ar-MSA"))
            items.append(
                _entry(
                    "ar",
                    strip_arabic_diacritics(base_text),
                    msa_idx,
                    variety="ar-MSA",
                    label="ar-MSA-unvocalized",
                )
            )
            items.append(
                _entry(
                    "ar",
                    "فتحت الشباك الصبح وسمعت صوت العصافير في الجنينة.",
                    eg_idx,
                    variety="ar-EG",
                    label="ar-EG",
                )
            )

    atomic_json(
        path,
        {
            "seed": 470,
            "temperature": 0.3,
            "cfg_coef": 2.0,
            "max_frames": 300,
            "eos_threshold": -1.5,
            "items": items,
        },
    )
    return path


class SampleManager:
    def __init__(self, run, model, mimi, ema, root=V5_ROOT, languages=None):
        self.run, self.model, self.mimi, self.ema = run, model, mimi, ema
        make_plan(run, root, languages=languages)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.jobs = deque()

    def poll(self):
        while self.jobs and self.jobs[0].done():
            self.jobs.popleft().result()

    def submit(self, step, required=False):
        self.poll()
        if len(self.jobs) == 2:
            if not required:
                print("SAMPLE_QUEUE_FULL", step, flush=True)
                return
            self.jobs.popleft().result()
        out = self.run / "samples" / f"step-{step:08d}"
        out.mkdir(parents=True, exist_ok=True)
        weights = out / "ema-input.safetensors"
        export_pocket_safetensors(weights, self.model.flow_lm, self.mimi, self.ema)
        self.jobs.append(self.pool.submit(self.generate, step, weights))

    def generate(self, step, weights):
        with weights.with_name("worker.log").open("a") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "pokka.train_lib.samples",
                    "--run",
                    str(self.run),
                    "--weights",
                    str(weights),
                    "--step",
                    str(step),
                    "--delete-input",
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="4",
                    MKL_NUM_THREADS="4",
                ),
            )

    def finish(self):
        self.pool.shutdown(wait=True)
        self.poll()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--delete-input", action="store_true")
    o = p.parse_args()
    torch.set_num_threads(4)
    run = Path(o.run)
    config = json.loads((run / "config.json").read_text())
    plan = json.loads(
        make_plan(
            run,
            Path(config["options"].get("data_root", V5_ROOT)),
            languages=config.get("active_languages"),
        ).read_text()
    )
    args = load_args(config["options"]["config"])
    if config["options"].get("model_config"):
        args.model_config = config["options"]["model_config"]
    model, mimi, _ = build_models(args)
    state = load_file(o.weights)
    model.flow_lm.load_state_dict(
        {
            k.removeprefix("flow_lm."): v
            for k, v in state.items()
            if k.startswith("flow_lm.")
        },
        strict=True,
    )
    del state
    model.float().eval()
    mimi.float().eval()

    tok_meta = config.get("tokenizer") or {}
    tok_path = tok_meta.get("tokenizer_path")
    pin_path = tok_meta.get("pin_path")
    frontend = PokkaV5Frontend(
        tokenizer_path=Path(tok_path) if tok_path and Path(tok_path).exists() else V5_TOKENIZER_PATH,
        pin_path=Path(pin_path) if pin_path and Path(pin_path).exists() else V5_FRONTEND_PIN_PATH,
        assets_dir=V5_ASSETS_DIR,
        verify_pin=True,
    )
    items = plan["items"][: o.limit] if o.limit else plan["items"]
    tokens = []
    voices = []
    shard_cache: dict[str, dict[str, torch.Tensor]] = {}
    for item in items:
        sp = item["shard"]
        if sp not in shard_cache:
            shard_cache[sp] = load_file(sp)
        shard = shard_cache[sp]
        j = item["local_idx"]
        voices.append(
            shard["voice"][
                int(shard["voice_offsets"][j]) : int(shard["voice_offsets"][j + 1])
            ].clone()
        )
        tokens.append(
            torch.tensor(
                frontend.encode(
                    item["language"],
                    item["text"],
                    variety=item.get("variety"),
                    allow_overrides=True,
                ),
                dtype=torch.long,
            )
        )
    shard_cache.clear()

    torch.manual_seed(plan["seed"])
    cap = o.max_frames or plan["max_frames"]
    latents = model.generate(
        tokens,
        voices,
        temp=plan["temperature"],
        cfg_coef=plan["cfg_coef"],
        max_frames=cap,
        eos_threshold=plan["eos_threshold"],
        eos_countdown=1,
    )
    out = run / "samples" / f"step-{o.step:08d}"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for item, z in zip(items, latents):
        result = {**item, "frames": len(z), "hit_cap": len(z) >= cap}
        if len(z):
            st = init_states(
                mimi, 1, (len(z) + 8) * round(mimi.encoder_frame_rate / mimi.frame_rate)
            )
            audio = mimi.decode_from_latent(z[None], st)[0, 0].numpy()
            assert np.isfinite(audio).all()
            peak = float(np.abs(audio).max())
            gain = min(1.0, 0.98 / max(peak, 1e-8))
            path = out / f"{item.get('label', item['language'])}.wav"
            sf.write(path, audio * gain, mimi.sample_rate, subtype="PCM_16")
            result.update(
                file=str(path),
                seconds=len(audio) / mimi.sample_rate,
                peak_before_gain=peak,
                peak_gain=gain,
            )
        else:
            result["empty_eos"] = True
        results.append(result)
    h = hashlib.sha256()
    with open(o.weights, "rb") as f:
        while b := f.read(8 * 1024**2):
            h.update(b)
    atomic_json(
        out / "samples.json",
        {
            "step": o.step,
            "weights_sha256": h.hexdigest(),
            "ema": True,
            "settings": {k: v for k, v in plan.items() if k != "items"},
            "results": results,
        },
    )
    if o.delete_input:
        Path(o.weights).unlink()
    print(
        "SAMPLES_COMPLETE",
        o.step,
        [(r.get("label", r["language"]), r["frames"]) for r in results],
        flush=True,
    )


if __name__ == "__main__":
    main()
