# Pokka v5 Studio Voice Cast (40 Presets)

All 40 built-in presets are pre-encoded `(62, 32)` `float32` Mimi voice latents (`~8.3 KB` each, `330 KB` total) derived strictly from **real human studio or Miipher-restored recordings** under **commercial-safe permissive licenses** (`CC0-1.0`, `CC-BY-4.0`, `Apache-2.0` — zero `CC-BY-NC`, zero `CC-BY-SA`, zero synthetic voices).

For complete dataset citations and attribution text, see [`voice-attribution.md`](voice-attribution.md).

## Loading Voices in MLX

```python
tts.list_voices()                      # list all bundled preset IDs
tts.load_voice("en-gb-m")              # exact preset ID
tts.load_voice("en", variety="en-AU")  # language + variety default
tts.load_voice("fr")                   # language default
tts.load_voice("/path/to/custom.safetensors")
```

## Full Cast Table (Vocos v2 Q8 UTMOS22)

| Preset ID | Display Name | Lang / Variety | Gender | Models | License | 421M UTMOS | Mini 12L UTMOS |
|---|---|---|---|---|---|---:|---:|
| `en-us-f` | English (US) — Female (Kyutai 3973) | `en-US` | F | Flagship + Mini | `CC0-1.0` | 3.82 | 3.90 |
| `en-us-f2` | English (US) — Female 2 (VCTK p339) | `en-US` | F | Flagship + Mini | `CC-BY-4.0` | 4.17 | 3.93 |
| `en-us-m` | English (US) — Male (LibriSpeech 5105) | `en-US` | M | Flagship + Mini | `CC-BY-4.0` | 4.44 | 3.92 |
| `en-us-m2` | English (US/CA) — Male 2 (VCTK p363) | `en-US` | M | Flagship + Mini | `CC-BY-4.0` | 4.29 | 4.05 |
| `en-gb-m` | English (UK) — Male (VCTK p226) | `en-GB` | M | Flagship + Mini | `CC-BY-4.0` | 4.32 | 3.84 |
| `en-gb-f` | English (UK) — Female (VCTK p229) | `en-GB` | F | Flagship + Mini | `CC-BY-4.0` | 4.28 | 4.10 |
| `en-gb-m2` | English (UK) — Male 2 (Stuart Bell) | `en-GB` | M | Flagship + Mini | `CC0-1.0` | 4.01 | 4.26 |
| `en-gb-m3` | English (UK) — Male 3 (Hi-Fi TTS 9017) | `en-GB` | M | Flagship + Mini | `CC-BY-4.0` | 3.94 | 3.89 |
| `en-au-m` | English (AU) — Male (VCTK p374) | `en-AU` | M | Flagship + Mini | `CC-BY-4.0` | 3.97 | 3.59 |
| `en-intl-f` | English (Intl) — Female (Kyutai 4b70) | `en-US` | F | Flagship + Mini | `CC0-1.0` | 4.06 | 4.10 |
| `en-intl-m` | English (Intl) — Male (Kyutai Jeffrey) | `en-US` | M | Flagship + Mini | `CC0-1.0` | 3.92 | 3.56 |
| `fr` | French — Female (SIWIS) | `fr` | F | Flagship + Mini | `CC-BY-4.0` | 3.47 | 3.24 |
| `de` | German — Male (Thorsten) | `de` | M | Flagship + Mini | `CC-BY-4.0` | 3.19 | 3.22 |
| `es` | Spanish — Female (FLEURS-R 1540) | `es` | F | Flagship + Mini | `CC-BY-4.0` | 3.49 | 2.37 |
| `es-m` | Spanish — Male (FLEURS-R 1551) | `es` | M | Flagship + Mini | `CC-BY-4.0` | 3.03 | 2.95 |
| `it` | Italian — Female (FLEURS-R 1587) | `it` | F | Flagship + Mini | `CC-BY-4.0` | 3.37 | 2.77 |
| `pt` | Portuguese — Male (FLEURS-R 1516) | `pt` | M | Flagship + Mini | `CC-BY-4.0` | 3.80 | 3.07 |
| `ru` | Russian — Male (FLEURS-R 1564) | `ru` | M | Flagship + Mini | `CC-BY-4.0` | 3.08 | 2.95 |
| `ru-f` | Russian — Female (FLEURS-R 1597) | `ru` | F | Flagship + Mini | `CC-BY-4.0` | 2.93 | 2.61 |
| `ar` | Arabic — Female (FLEURS-R 1555) | `ar-MSA` | F | Flagship + Mini | `CC-BY-4.0` | 2.51 | 2.71 |
| `zh` | Mandarin — Female (AISHELL-3) | `zh` | F | Flagship + Mini | `Apache-2.0` | 3.17 | 3.17 |
| `ja` | Japanese — Male (FLEURS-R 1615) | `ja` | M | Flagship + Mini | `CC-BY-4.0` | 3.66 | 3.24 |
| `ja-f` | Japanese — Female (Lux 96kHz Studio) | `ja` | F | Flagship + Mini | `CC-BY-4.0` | 2.82 | 2.48 |
| `ko` | Korean — Male (FLEURS-R 1574) | `ko` | M | Flagship + Mini | `CC-BY-4.0` | 3.87 | 2.85 |
| `ko-f` | Korean — Female (FLEURS-R 1572) | `ko` | F | Flagship + Mini | `CC-BY-4.0` | 3.28 | 3.12 |
| `hi` | Hindi — Female (SYSPIN) | `hi` | F | Flagship + Mini | `CC-BY-4.0` | 3.51 | 3.09 |
| `hi-m` | Hindi — Male (SYSPIN) | `hi` | M | Flagship + Mini | `CC-BY-4.0` | 3.01 | 3.15 |
| `cs` | Czech — Female (Audiobooks) | `cs` | F | Flagship + Mini | `CC-BY-4.0` | 3.00 | 2.81 |
| `uk` | Ukrainian — Female (OpenTTS) | `uk` | F | Flagship + Mini | `Apache-2.0` | 2.89 | 2.77 |
| `fa` | Persian — Female (Mana-TTS) | `fa` | F | Flagship + Mini | `CC0-1.0` | 3.16 | 2.85 |
| `tr` | Turkish — Male (FLEURS-R 1571) | `tr` | M | Flagship | `CC-BY-4.0` | 3.82 | — |
| `id` | Indonesian — Male (FLEURS-R 1792) | `id` | M | Flagship | `CC-BY-4.0` | 3.15 | — |
| `pl` | Polish — Male (FLEURS-R 1634) | `pl` | M | Flagship | `CC-BY-4.0` | 3.58 | — |
| `nl` | Dutch — Male (FLEURS-R 1597) | `nl` | M | Flagship | `CC-BY-4.0` | 3.64 | — |
| `vi` | Vietnamese — Male (FLEURS-R 1559) | `vi` | M | Flagship | `CC-BY-4.0` | 3.32 | — |
| `yue` | Cantonese — Male (FLEURS-R 1608) | `yue` | M | Flagship | `CC-BY-4.0` | 3.44 | — |
| `sv` | Swedish — Male (FLEURS-R 1597) | `sv` | M | Flagship | `CC-BY-4.0` | 3.79 | — |
| `ur` | Urdu — Female (FLEURS-R 1594) | `ur` | F | Flagship | `CC-BY-4.0` | 3.19 | — |
| `th` | Thai — Female (FLEURS-R 1522) | `th` | F | Flagship | `CC-BY-4.0` | 3.54 | — |
| `bn` | Bengali — Female (Rasa) | `bn` | F | Flagship | `CC-BY-4.0` | 3.11 | — |
