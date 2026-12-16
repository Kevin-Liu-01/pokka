# Pokka 1.0 Studio Voice Cast (40 Presets)

All 40 built-in presets are pre-encoded `(<=63, 32)` `float32` Mimi voice latents (`~8.3 KB` each, `330 KB` total) derived strictly from **real human studio or Miipher-restored recordings** under **commercial-safe permissive licenses** (`CC0-1.0`, `CC-BY-4.0`, `Apache-2.0` — zero `CC-BY-NC`, zero `CC-BY-SA`, zero synthetic voices).

For complete dataset citations and attribution text, see [`voice-attribution.md`](voice-attribution.md).

## Loading Voices

```python
tts.list_voices()                      # list all bundled preset IDs
tts.load_voice("en-gb-m")              # exact preset ID
tts.load_voice("en", variety="en-AU")  # language + variety default
tts.load_voice("fr")                   # language default
tts.load_voice("/path/to/custom.safetensors")
```

## Full Cast Table

| Preset ID | Display Name | Lang / Variety | Gender | Models | License |
|---|---|---|---|---|---|
| `en-us-f` | English (US) — Female (Kyutai 3973) | `en-US` | F | Pokka + Mini | `CC0-1.0` |
| `en-us-f2` | English (US) — Female 2 (VCTK p339) | `en-US` | F | Pokka + Mini | `CC-BY-4.0` |
| `en-us-m` | English (US) — Male (LibriSpeech 5105) | `en-US` | M | Pokka + Mini | `CC-BY-4.0` |
| `en-us-m2` | English (US/CA) — Male 2 (VCTK p363) | `en-US` | M | Pokka + Mini | `CC-BY-4.0` |
| `en-gb-m` | English (UK) — Male (VCTK p226) | `en-GB` | M | Pokka + Mini | `CC-BY-4.0` |
| `en-gb-f` | English (UK) — Female (VCTK p229) | `en-GB` | F | Pokka + Mini | `CC-BY-4.0` |
| `en-gb-m2` | English (UK) — Male 2 (Stuart Bell) | `en-GB` | M | Pokka + Mini | `CC0-1.0` |
| `en-gb-m3` | English (UK) — Male 3 (Hi-Fi TTS 9017) | `en-GB` | M | Pokka + Mini | `CC-BY-4.0` |
| `en-au-m` | English (AU) — Male (VCTK p374) | `en-AU` | M | Pokka + Mini | `CC-BY-4.0` |
| `en-intl-f` | English (Intl) — Female (Kyutai 4b70) | `en-US` | F | Pokka + Mini | `CC0-1.0` |
| `en-intl-m` | English (Intl) — Male (Kyutai Jeffrey) | `en-US` | M | Pokka + Mini | `CC0-1.0` |
| `fr` | French — Female (SIWIS) | `fr` | F | Pokka + Mini | `CC-BY-4.0` |
| `de` | German — Male (Thorsten) | `de` | M | Pokka + Mini | `CC-BY-4.0` |
| `es` | Spanish — Female (FLEURS-R 1540) | `es` | F | Pokka + Mini | `CC-BY-4.0` |
| `es-m` | Spanish — Male (FLEURS-R 1551) | `es` | M | Pokka + Mini | `CC-BY-4.0` |
| `it` | Italian — Female (FLEURS-R 1587) | `it` | F | Pokka + Mini | `CC-BY-4.0` |
| `pt` | Portuguese — Male (FLEURS-R 1516) | `pt` | M | Pokka + Mini | `CC-BY-4.0` |
| `ru` | Russian — Male (FLEURS-R 1564) | `ru` | M | Pokka + Mini | `CC-BY-4.0` |
| `ru-f` | Russian — Female (FLEURS-R 1597) | `ru` | F | Pokka + Mini | `CC-BY-4.0` |
| `ar` | Arabic — Female (FLEURS-R 1555) | `ar-MSA` | F | Pokka + Mini | `CC-BY-4.0` |
| `zh` | Mandarin — Female (AISHELL-3) | `zh` | F | Pokka + Mini | `Apache-2.0` |
| `ja` | Japanese — Male (FLEURS-R 1615) | `ja` | M | Pokka + Mini | `CC-BY-4.0` |
| `ja-f` | Japanese — Female (Lux 96kHz Studio) | `ja` | F | Pokka + Mini | `CC-BY-4.0` |
| `ko` | Korean — Male (FLEURS-R 1574) | `ko` | M | Pokka + Mini | `CC-BY-4.0` |
| `ko-f` | Korean — Female (FLEURS-R 1572) | `ko` | F | Pokka + Mini | `CC-BY-4.0` |
| `hi` | Hindi — Female (SYSPIN) | `hi` | F | Pokka + Mini | `CC-BY-4.0` |
| `hi-m` | Hindi — Male (SYSPIN) | `hi` | M | Pokka + Mini | `CC-BY-4.0` |
| `cs` | Czech — Female (Audiobooks b02) | `cs` | F | Pokka + Mini | `CC-BY-4.0` |
| `uk` | Ukrainian — Female (OpenTTS) | `uk` | F | Pokka + Mini | `Apache-2.0` |
| `fa` | Persian — Female (Mana-TTS) | `fa` | F | Pokka + Mini | `CC0-1.0` |
| `tr` | Turkish — Male (FLEURS-R 1571) | `tr` | M | Pokka | `CC-BY-4.0` |
| `id` | Indonesian — Male (FLEURS-R 1792) | `id` | M | Pokka | `CC-BY-4.0` |
| `pl` | Polish — Male (FLEURS-R 1634) | `pl` | M | Pokka | `CC-BY-4.0` |
| `nl` | Dutch — Male (FLEURS-R 1597) | `nl` | M | Pokka | `CC-BY-4.0` |
| `vi` | Vietnamese — Male (FLEURS-R 1559) | `vi` | M | Pokka | `CC-BY-4.0` |
| `yue` | Cantonese — Male (FLEURS-R 1608) | `yue` | M | Pokka | `CC-BY-4.0` |
| `sv` | Swedish — Male (FLEURS-R 1597) | `sv` | M | Pokka | `CC-BY-4.0` |
| `ur` | Urdu — Female (FLEURS-R 1594) | `ur` | F | Pokka | `CC-BY-4.0` |
| `th` | Thai — Female (FLEURS-R 1522) | `th` | F | Pokka | `CC-BY-4.0` |
| `bn` | Bengali — Female (Rasa) | `bn` | F | Pokka | `CC-BY-4.0` |
