//! Pure-Rust Pokka v5 frontend: ByteLevel BPE tokenizer, rule-based normalizer,
//! Misaki EN / FR IPA / RU stress / KO Jamo phonetic routing, and sentence chunking.
//! Compiles cleanly to native CPU and `wasm32-unknown-unknown` with zero Python/C deps.

use flate2::read::GzDecoder;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

// ============================================================================
// Pure-Rust ByteLevel BPE Tokenizer (loads HuggingFace tokenizer-v5.json)
// ============================================================================

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfBpeModel,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct HfBpeModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<serde_json::Value>,
}

/// GPT-2 ByteLevel mapping: maps every byte 0..=255 to a printable Unicode scalar.
fn build_byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b as u32);
    }
    for b in 0xA1u32..=0xACu32 {
        bs.push(b);
    }
    for b in 0xAEu32..=0xFFu32 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        table[b as usize] = char::from_u32(c).unwrap();
    }
    table
}

/// GPT-2 ByteLevel pre-tokenization (pure Rust, zero regex crate needed!):
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn gpt2_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        let rest = &text[i..];

        // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if rest.starts_with('\'') {
            let mut matched = 0usize;
            for pat in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
                if rest.len() >= pat.len() && rest[..pat.len()].eq_ignore_ascii_case(pat) {
                    matched = pat.len();
                    break;
                }
            }
            if matched > 0 {
                out.push(&text[i..i + matched]);
                i += matched;
                continue;
            }
        }

        // Peek first char (and second if first is ASCII space)
        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().unwrap();

        // Optional single leading space before letters / numbers / symbols
        let (has_lead_space, lead_len, first_after) = if c0 == ' ' {
            if let Some((idx1, c1)) = chars.next() {
                if !c1.is_whitespace() {
                    (true, idx1, Some(c1))
                } else {
                    (false, 0, None)
                }
            } else {
                (false, 0, None)
            }
        } else {
            (false, 0, Some(c0))
        };

        if let Some(ch) = first_after {
            let start = i;
            let mut cur = i + lead_len;
            if ch.is_alphabetic() {
                while cur < len {
                    let c = text[cur..].chars().next().unwrap();
                    if c.is_alphabetic() {
                        cur += c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..cur]);
                i = cur;
                continue;
            } else if ch.is_numeric() {
                while cur < len {
                    let c = text[cur..].chars().next().unwrap();
                    if c.is_numeric() {
                        cur += c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..cur]);
                i = cur;
                continue;
            } else if !ch.is_whitespace() {
                while cur < len {
                    let c = text[cur..].chars().next().unwrap();
                    if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                        cur += c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..cur]);
                i = cur;
                continue;
            } else if has_lead_space {
                // unreachable
            }
        }

        // Whitespace run: `\s+(?!\S)|\s+`
        let start = i;
        let mut ws_end = i;
        let mut last_ws_start = i;
        while ws_end < len {
            let c = text[ws_end..].chars().next().unwrap();
            if c.is_whitespace() {
                last_ws_start = ws_end;
                ws_end += c.len_utf8();
            } else {
                break;
            }
        }
        if ws_end < len && last_ws_start > start {
            out.push(&text[start..last_ws_start]);
            i = last_ws_start;
        } else {
            out.push(&text[start..ws_end]);
            i = ws_end;
        }
    }
    out
}

pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    byte_enc: [char; 256],
}

impl BpeTokenizer {
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let raw: HfTokenizerJson =
            serde_json::from_str(json_str).map_err(|e| format!("Invalid tokenizer json: {e}"))?;
        let mut vocab = raw.model.vocab;
        for at in raw.added_tokens {
            vocab.insert(at.content, at.id);
        }
        let mut merges = HashMap::with_capacity(raw.model.merges.len());
        for (rank, m) in raw.model.merges.into_iter().enumerate() {
            if let Some(s) = m.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(arr) = m.as_array() {
                if arr.len() == 2 {
                    if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        Ok(Self {
            vocab,
            merges,
            byte_enc: build_byte_to_unicode(),
        })
    }

    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok).copied()
    }

    fn bpe_word(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let a = word[best_idx].clone();
            let b = word[best_idx + 1].clone();
            let merged = format!("{a}{b}");
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(word[i].clone());
                    i += 1;
                }
            }
            word = next;
            if word.len() <= 1 {
                break;
            }
        }
        word
    }

    /// Encode plain literal text (no special token expansion) into BPE token IDs.
    pub fn encode_literal(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let nfc: String = text.nfc().collect();
        let mut ids = Vec::new();
        for piece in gpt2_pretokenize(&nfc) {
            let encoded: String = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_enc[b as usize])
                .collect();
            for sub in self.bpe_word(&encoded) {
                if let Some(&id) = self.vocab.get(&sub) {
                    ids.push(id);
                }
            }
        }
        ids
    }
}

// ============================================================================
// Dictionaries + Pokka v5 Frontend
// ============================================================================

#[derive(Clone)]
pub enum EnLexEntry {
    Ipa(String),
    Heteronym,
}

pub struct EnDict {
    pub words: HashMap<String, EnLexEntry>,
    pub multi: HashMap<String, String>,
}

impl EnDict {
    pub fn from_gz_bytes(bytes: &[u8]) -> Result<Self, String> {
        let json_str = maybe_gunzip(bytes)?;
        let raw: HashMap<String, serde_json::Value> =
            serde_json::from_str(&json_str).map_err(|e| format!("Invalid EN dict JSON: {e}"))?;
        let mut words = HashMap::with_capacity(raw.len());
        let mut multi = HashMap::new();
        for (k, v) in raw {
            match v {
                serde_json::Value::String(s) => {
                    if k.contains(' ') {
                        multi.insert(k.to_lowercase(), s.clone());
                    }
                    words.insert(k, EnLexEntry::Ipa(s));
                }
                serde_json::Value::Object(_) => {
                    words.insert(k, EnLexEntry::Heteronym);
                }
                _ => {}
            }
        }
        Ok(Self { words, multi })
    }
}

fn maybe_gunzip(bytes: &[u8]) -> Result<String, String> {
    if bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B {
        let mut dec = GzDecoder::new(bytes);
        let mut s = String::new();
        dec.read_to_string(&mut s)
            .map_err(|e| format!("Gzip decode failed: {e}"))?;
        Ok(s)
    } else {
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|e| format!("Invalid UTF-8: {e}"))
    }
}

const EN_IPA_SYMBOLS: &str = "AIOQWYabdfhijklmnpstuvwzæðŋɑɒɔəɛɜɡɪɹɾʃʊʌʒʔʤʧˈˌːθᵊᵻ";
const FR_SKIP: &[&str] = &[
    "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs", "un", "aux", "en", "on",
    "est", "sont", "était", "étaient", "nous", "vous", "ils", "elles", "très", "tout", "tous",
    "dans", "sans", "sous", "chez", "mais", "plus", "moins", "bien", "trop", "quand", "dont",
    "deux", "trois", "six", "dix", "grand", "petit", "bon", "fils", "sens", "os", "but", "soit",
    "as", "vis", "fier", "fiers", "lions", "couvent", "président", "résident", "parent",
    "violent", "négligent", "excellent", "content", "absent", "urgent", "portions", "éditions",
    "mentions", "convient", "affluent", "influent", "équivalent", "coïncident", "expédient",
];
const FR_ELISIONS: &[(&str, &str)] = &[
    ("jusqu'", "ʒysk"),
    ("lorsqu'", "lɔʁsk"),
    ("puisqu'", "pɥisk"),
    ("quelqu'", "kɛlk"),
    ("qu'", "k"),
    ("l'", "l"),
    ("d'", "d"),
    ("j'", "ʒ"),
    ("n'", "n"),
    ("s'", "s"),
    ("c'", "s"),
    ("t'", "t"),
    ("m'", "m"),
];

pub struct PokkaFrontend {
    pub tokenizer: BpeTokenizer,
    pub en_us: Option<EnDict>,
    pub en_gb: Option<EnDict>,
    pub fr_ipa: Option<HashMap<String, String>>,
    pub ru_stress: Option<HashMap<String, usize>>,
    en_ipa_set: HashSet<char>,
    fr_skip_set: HashSet<&'static str>,
}

impl PokkaFrontend {
    pub fn from_tokenizer_json(json_str: &str) -> Result<Self, String> {
        let tokenizer = BpeTokenizer::from_json_str(json_str)?;
        Ok(Self {
            tokenizer,
            en_us: None,
            en_gb: None,
            fr_ipa: None,
            ru_stress: None,
            en_ipa_set: EN_IPA_SYMBOLS.chars().collect(),
            fr_skip_set: FR_SKIP.iter().copied().collect(),
        })
    }

    pub fn from_bundle_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let tok_path = dir.join("tokenizer-v5.json");
        let tok_str = std::fs::read_to_string(&tok_path)
            .map_err(|e| format!("Failed to read {}: {e}", tok_path.display()))?;
        let mut fe = Self::from_tokenizer_json(&tok_str)?;

        let assets = dir.join("assets");
        if assets.is_dir() {
            if let Ok(b) = std::fs::read(assets.join("en_us.json.gz")) {
                fe.load_en_us_bytes(&b)?;
            }
            if let Ok(b) = std::fs::read(assets.join("en_gb.json.gz")) {
                fe.load_en_gb_bytes(&b)?;
            }
            if let Ok(b) = std::fs::read(assets.join("fr_ipa.json.gz")) {
                fe.load_fr_bytes(&b)?;
            }
            if let Ok(b) = std::fs::read(assets.join("ru_stress.json.gz")) {
                fe.load_ru_bytes(&b)?;
            }
        }
        Ok(fe)
    }

    pub fn load_en_us_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.en_us = Some(EnDict::from_gz_bytes(bytes)?);
        Ok(())
    }

    pub fn load_en_gb_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.en_gb = Some(EnDict::from_gz_bytes(bytes)?);
        Ok(())
    }

    pub fn load_fr_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let s = maybe_gunzip(bytes)?;
        let map: HashMap<String, String> =
            serde_json::from_str(&s).map_err(|e| format!("Invalid FR dict: {e}"))?;
        self.fr_ipa = Some(map);
        Ok(())
    }

    pub fn load_ru_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let s = maybe_gunzip(bytes)?;
        let map: HashMap<String, usize> =
            serde_json::from_str(&s).map_err(|e| format!("Invalid RU dict: {e}"))?;
        self.ru_stress = Some(map);
        Ok(())
    }

    fn lookup_en_word(&self, word: &str, lex: &EnDict) -> Option<String> {
        let val = lex.words.get(word);
        let low = word.to_lowercase();
        let low_val = if low != word { lex.words.get(&low) } else { val };

        if matches!(val, Some(EnLexEntry::Heteronym)) || matches!(low_val, Some(EnLexEntry::Heteronym)) {
            return None;
        }
        if let Some(EnLexEntry::Ipa(s)) = val {
            return Some(s.clone());
        }
        if let Some(EnLexEntry::Ipa(s)) = low_val {
            return Some(s.clone());
        }
        // Possessive 's
        if low.ends_with("'s") && word.len() > 2 {
            let stem = &word[..word.len() - 2];
            if let Some(stem_ipa) = self.lookup_en_word(stem, lex) {
                let suf = en_possessive_suffix(&stem_ipa);
                return Some(format!("{stem_ipa}{suf}"));
            }
            return None;
        }
        // Contractions 'll, 'd, 've
        for (suf, phone) in [("'ll", "l"), ("'d", "d"), ("'ve", "v")] {
            if low.ends_with(suf) && word.len() > suf.len() {
                let stem = &word[..word.len() - suf.len()];
                if let Some(stem_ipa) = self.lookup_en_word(stem, lex) {
                    return Some(format!("{stem_ipa}{phone}"));
                }
                return None;
            }
        }
        // Hyphenated compounds
        if word.contains('-') {
            let parts: Vec<&str> = word.split('-').collect();
            if parts.iter().all(|p| !p.is_empty()) {
                let mut sub = Vec::with_capacity(parts.len());
                for p in parts {
                    if let Some(ipa) = self.lookup_en_word(p, lex) {
                        sub.push(ipa);
                    } else {
                        return None;
                    }
                }
                return Some(sub.join(" "));
            }
        }
        None
    }

    fn en_ipa_to_ids(&self, ipa: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut space_ids: Option<Vec<u32>> = None;
        for ch in ipa.chars() {
            if ch == ' ' {
                let sp = space_ids.get_or_insert_with(|| self.tokenizer.encode_literal(" "));
                ids.extend_from_slice(sp);
            } else if self.en_ipa_set.contains(&ch) {
                let key = format!("<en:{ch}>");
                if let Some(id) = self.tokenizer.token_to_id(&key) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    fn encode_en(&self, norm: &str, variety: Option<&str>) -> Vec<u32> {
        let use_gb = matches!(variety, Some("en-GB") | Some("en-AU"));
        let lex_opt = if use_gb {
            self.en_gb.as_ref().or(self.en_us.as_ref())
        } else {
            self.en_us.as_ref()
        };
        let Some(lex) = lex_opt else {
            return self.tokenizer.encode_literal(norm);
        };

        let items = tokenize_latin_items(norm);
        let mut out_ids = Vec::new();
        let mut lit_buf = String::new();
        let n = items.len();
        let mut i = 0;

        let flush_lit = |buf: &mut String, out: &mut Vec<u32>| {
            if !buf.is_empty() {
                out.extend(self.tokenizer.encode_literal(buf));
                buf.clear();
            }
        };

        while i < n {
            let tok = items[i];
            let first_ch = tok.chars().next().unwrap_or(' ');
            if first_ch.is_alphabetic() {
                // Multi-word idiom check (3 words, then 2 words)
                let mut matched_multi = false;
                for kw in [3usize, 2usize] {
                    let end_idx = i + 2 * kw - 1;
                    if end_idx <= n {
                        let span = &items[i..end_idx];
                        let ok = (1..span.len()).step_by(2).all(|j| span[j] == " ")
                            && (0..span.len())
                                .step_by(2)
                                .all(|j| span[j].chars().next().map_or(false, char::is_alphabetic));
                        if ok {
                            let phrase: String = span.concat();
                            if let Some(ipa) = lex.multi.get(&phrase.to_lowercase()) {
                                let p_ids = self.en_ipa_to_ids(ipa);
                                emit_phon_with_space(self, &mut lit_buf, &p_ids, &mut out_ids);
                                i = end_idx;
                                matched_multi = true;
                                break;
                            }
                        }
                    }
                }
                if matched_multi {
                    continue;
                }

                if let Some(ipa) = self.lookup_en_word(tok, lex) {
                    let p_ids = self.en_ipa_to_ids(&ipa);
                    emit_phon_with_space(self, &mut lit_buf, &p_ids, &mut out_ids);
                } else {
                    lit_buf.push_str(tok);
                }
            } else {
                lit_buf.push_str(tok);
            }
            i += 1;
        }
        flush_lit(&mut lit_buf, &mut out_ids);
        out_ids
    }

    fn lookup_fr_word(&self, word: &str, lex: &HashMap<String, String>) -> Option<Vec<String>> {
        if word.chars().count() == 1 {
            return lex.get(word).map(|ipa| split_fr_ipa(ipa));
        }
        let low = word.to_lowercase();
        if self.fr_skip_set.contains(low.as_str()) {
            return None;
        }
        if let Some(ipa) = lex.get(&low) {
            return Some(split_fr_ipa(ipa));
        }
        for &(pref, pref_ipa) in FR_ELISIONS {
            if low.starts_with(pref) && low.len() > pref.len() {
                let stem = &low[pref.len()..];
                if self.fr_skip_set.contains(stem) {
                    return None;
                }
                if let Some(stem_ipa) = lex.get(stem) {
                    let mut syms = split_fr_ipa(pref_ipa);
                    syms.extend(split_fr_ipa(stem_ipa));
                    return Some(syms);
                }
                return None;
            }
        }
        None
    }

    fn encode_fr(&self, norm: &str) -> Vec<u32> {
        let Some(lex) = self.fr_ipa.as_ref() else {
            return self.tokenizer.encode_literal(norm);
        };
        let items = tokenize_latin_items(norm);
        let mut out_ids = Vec::new();
        let mut lit_buf = String::new();
        for tok in items {
            if tok.chars().next().map_or(false, char::is_alphabetic) {
                if let Some(syms) = self.lookup_fr_word(tok, lex) {
                    let mut p_ids = Vec::new();
                    for s in syms {
                        if s == " " {
                            p_ids.extend(self.tokenizer.encode_literal(" "));
                        } else if let Some(id) = self.tokenizer.token_to_id(&format!("<fr:{s}>")) {
                            p_ids.push(id);
                        }
                    }
                    if !p_ids.is_empty() {
                        emit_phon_with_space(self, &mut lit_buf, &p_ids, &mut out_ids);
                        continue;
                    }
                }
            }
            lit_buf.push_str(tok);
        }
        if !lit_buf.is_empty() {
            out_ids.extend(self.tokenizer.encode_literal(&lit_buf));
        }
        out_ids
    }

    fn encode_ru(&self, norm: &str) -> Vec<u32> {
        let Some(stress) = self.ru_stress.as_ref() else {
            return self.tokenizer.encode_literal(norm);
        };
        let mut ids = Vec::new();
        let mut lit = String::new();
        let chars: Vec<char> = norm.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if is_cyrillic(chars[i]) {
                let start = i;
                while i < chars.len() && (is_cyrillic(chars[i]) || chars[i] == '\u{0301}') {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                let low = word.to_lowercase();
                if !word.contains('\u{0301}') && !low.contains('ё') {
                    if let Some(&idx) = stress.get(&low) {
                        let wchars: Vec<char> = word.chars().collect();
                        if idx < wchars.len() {
                            let stressed_vowel = format!("{}\u{0301}", wchars[idx]);
                            if let Some(sv_id) = self.tokenizer.token_to_id(&stressed_vowel) {
                                // Emit prefix (including any preceding space in `lit`) + atomic stressed vowel + suffix
                                for &c in &wchars[..idx] {
                                    lit.push(c);
                                }
                                if !lit.is_empty() {
                                    ids.extend(self.tokenizer.encode_literal(&lit));
                                    lit.clear();
                                }
                                ids.push(sv_id);
                                for &c in &wchars[idx + 1..] {
                                    lit.push(c);
                                }
                                continue;
                            }
                        }
                    }
                }
                lit.push_str(&word);
            } else {
                lit.push(chars[i]);
                i += 1;
            }
        }
        if !lit.is_empty() {
            ids.extend(self.tokenizer.encode_literal(&lit));
        }
        ids
    }

    fn encode_ko(&self, norm: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut lit = String::new();
        for c in norm.nfkd() {
            let role = match c as u32 {
                0x1100..=0x1112 => Some("L"),
                0x1161..=0x1175 => Some("V"),
                0x11A8..=0x11C2 => Some("T"),
                _ => None,
            };
            if let Some(r) = role {
                if !lit.is_empty() {
                    ids.extend(self.tokenizer.encode_literal(&lit));
                    lit.clear();
                }
                if let Some(id) = self.tokenizer.token_to_id(&format!("<ko:{r}:{c}>")) {
                    ids.push(id);
                }
            } else {
                lit.push(c);
            }
        }
        if !lit.is_empty() {
            ids.extend(self.tokenizer.encode_literal(&lit));
        }
        ids
    }

    /// Encode text into Pokka v5 token IDs (`[<|lang:XX|>, optional <|var:YY|>, ...]`).
    pub fn encode(&self, language: &str, text: &str, variety: Option<&str>) -> Vec<u32> {
        let lang = if language == "auto" {
            detect_language(text)
        } else {
            language
        };
        let mut ids = Vec::new();
        if let Some(lid) = self.tokenizer.token_to_id(&format!("<|lang:{lang}|>")) {
            ids.push(lid);
        }
        if let Some(var) = variety {
            if let Some(vid) = self.tokenizer.token_to_id(&format!("<|var:{var}|>")) {
                ids.push(vid);
            }
        }

        let norm = normalize_text(text, lang);
        if norm.is_empty() {
            return ids;
        }

        let body = match lang {
            "en" => self.encode_en(&norm, variety),
            "fr" => self.encode_fr(&norm),
            "ru" => self.encode_ru(&norm),
            "ko" => self.encode_ko(&norm),
            _ => self.tokenizer.encode_literal(&norm),
        };
        ids.extend(body);
        ids
    }

    /// Split long text into natural `<= max_tokens` chunks (sentence-aware, protecting abbreviations).
    pub fn split_text_for_tts(
        &self,
        text: &str,
        language: &str,
        variety: Option<&str>,
        max_tokens: usize,
    ) -> Vec<(String, bool)> {
        let mut chunks = Vec::new();
        let paragraphs: Vec<&str> = text
            .split('\n')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        for (p_idx, para) in paragraphs.iter().enumerate() {
            let is_last_para = p_idx + 1 == paragraphs.len();
            let sents = split_sentences(para);
            let mut cur = String::new();
            let mut para_chunks = Vec::new();
            for s in sents {
                let cand = if cur.is_empty() {
                    s.clone()
                } else {
                    format!("{cur} {s}")
                };
                if !cur.is_empty() && self.encode(language, &cand, variety).len() > max_tokens {
                    para_chunks.push(cur);
                    cur = s;
                } else {
                    cur = cand;
                }
            }
            if !cur.is_empty() {
                para_chunks.push(cur);
            }
            for (ci, c_text) in para_chunks.iter().enumerate() {
                let is_para_end = (ci + 1 == para_chunks.len()) && !is_last_para;
                chunks.push((c_text.clone(), is_para_end));
            }
        }
        chunks
    }
}

fn emit_phon_with_space(
    fe: &PokkaFrontend,
    lit_buf: &mut String,
    p_ids: &[u32],
    out_ids: &mut Vec<u32>,
) {
    if lit_buf == " " {
        lit_buf.clear();
        out_ids.extend(fe.tokenizer.encode_literal(" "));
    } else if lit_buf.ends_with(' ') {
        lit_buf.pop();
        if !lit_buf.is_empty() {
            out_ids.extend(fe.tokenizer.encode_literal(lit_buf));
            lit_buf.clear();
        }
        out_ids.extend(fe.tokenizer.encode_literal(" "));
    } else if !lit_buf.is_empty() {
        out_ids.extend(fe.tokenizer.encode_literal(lit_buf));
        lit_buf.clear();
    }
    out_ids.extend_from_slice(p_ids);
}

fn en_possessive_suffix(stem_ipa: &str) -> &'static str {
    match stem_ipa.chars().last() {
        Some('s' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') => "ɪz",
        Some('p' | 't' | 'k' | 'f' | 'θ') => "s",
        _ => "z",
    }
}

fn split_fr_ipa(ipa: &str) -> Vec<String> {
    let chars: Vec<char> = ipa.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len() && chars[i + 1] == '\u{0303}' {
            out.push(format!("{}{}", chars[i], chars[i + 1]));
            i += 2;
        } else {
            out.push(chars[i].to_string());
            i += 1;
        }
    }
    out
}

fn is_cyrillic(c: char) -> bool {
    matches!(c as u32, 0x0400..=0x04FF)
}

fn tokenize_latin_items(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let len = s.len();
    let mut i = 0;
    while i < len {
        let c = s[i..].chars().next().unwrap();
        if c.is_alphabetic() {
            let start = i;
            i += c.len_utf8();
            while i < len {
                let nc = s[i..].chars().next().unwrap();
                if nc.is_alphabetic() {
                    i += nc.len_utf8();
                } else if (nc == '\'' || nc == '-')
                    && s[i + nc.len_utf8()..]
                        .chars()
                        .next()
                        .map_or(false, char::is_alphabetic)
                {
                    i += nc.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&s[start..i]);
        } else {
            let start = i;
            i += c.len_utf8();
            while i < len {
                let nc = s[i..].chars().next().unwrap();
                if !nc.is_alphabetic() {
                    i += nc.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&s[start..i]);
        }
    }
    out
}

// ============================================================================
// Lightweight text normalizer (EN numbers/abbrevs/currency + multilingual cleanup)
// ============================================================================

pub fn normalize_text(text: &str, lang: &str) -> String {
    let nfc: String = text.nfc().collect();
    let mut cleaned = String::with_capacity(nfc.len());
    let keep_joiners = matches!(lang, "fa" | "ur" | "ar" | "hi" | "bn" | "th");
    let latin_apos = matches!(
        lang,
        "en" | "fr" | "es" | "de" | "it" | "pt" | "nl" | "cs" | "pl" | "sv" | "tr" | "id" | "vi"
    );

    let mut prev_ws = true;
    for ch in nfc.chars() {
        let c = if latin_apos && (ch == '\u{2019}' || ch == '\u{2018}') {
            '\''
        } else if ch == '\u{201C}' || ch == '\u{201D}' {
            '"'
        } else if ch == '\u{2014}' || ch == '\u{2013}' {
            ' '
        } else {
            ch
        };
        if c.is_control() || (matches!(c, '\u{200C}' | '\u{200D}') && !keep_joiners) {
            continue;
        }
        if c.is_whitespace() {
            if !prev_ws {
                cleaned.push(' ');
                prev_ws = true;
            }
        } else {
            cleaned.push(c);
            prev_ws = false;
        }
    }
    let cleaned = cleaned.trim().to_string();
    if lang != "en" {
        return cleaned;
    }
    normalize_english(&cleaned)
}

const EN_INITIALISMS: &[&str] = &[
    "AI", "API", "ATM", "AWS", "BBC", "BGP", "BPM", "BYU", "CBS", "CD", "CDC", "CEO", "CFO",
    "CIA", "CLI", "CNN", "COO", "CPU", "CSS", "CST", "CTO", "CVS", "DC", "DDP", "DIY", "DMV",
    "DNA", "DNS", "DOJ", "DOT", "DVD", "ECG", "EEG", "EKG", "EMA", "EMT", "EPA", "ESPN", "EST",
    "ETA", "EU", "FAA", "FAQ", "FBI", "FCC", "FDA", "FDIC", "FM", "FPS", "FTC", "FYI", "GCP",
    "GDP", "GMT", "GOP", "GPS", "GPU", "GUI", "HBO", "HD", "HDD", "HIV", "HMO", "HR", "HTML",
    "HTTP", "HTTPS", "IBM", "ICU", "ID", "IMF", "IPO", "IQ", "IRA", "IRS", "ISP", "JFK", "KGB",
    "KPI", "KPH", "LCD", "LED", "LGBT", "LLC", "LLM", "LP", "MBA", "MD", "MIT", "ML", "MLB",
    "MLS", "MPH", "MRI", "MST", "MTV", "NAACP", "NBA", "NBC", "NCAA", "NFL", "NGO", "NHL",
    "NIH", "NLP", "NPR", "NSA", "NSF", "NY", "NYC", "NYPD", "NYU", "PBS", "PC", "PCM", "PDF",
    "PGA", "PHD", "PHP", "POW", "PR", "PST", "PTSD", "PVC", "RGB", "RNA", "ROI", "RPM", "RSVP",
    "RTX", "RV", "SDK", "SEC", "SF", "SMS", "SQL", "SSD", "SSH", "SSL", "SUV", "TBA", "TBD",
    "TCP", "TLS", "TMI", "TSA", "TTS", "TV", "UCLA", "UDP", "UFO", "UK", "UN", "UPS", "URL",
    "US", "USA", "USB", "USDA", "USPS", "UTC", "UV", "VA", "VC", "VCR", "VHS", "VIP", "VPN",
    "VS", "WHO", "WTO", "WWII", "XML",
];

fn parse_ampm(tok: &str) -> Option<(&'static str, &str)> {
    let trimmed = tok.trim_end_matches(|c: char| matches!(c, ',' | '!' | '?' | ';' | ':' | ')'));
    let trail = &tok[trimmed.len()..];
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "am" | "a.m." | "a.m" => Some(("A M", trail)),
        "pm" | "p.m." | "p.m" => Some(("P M", trail)),
        "am." => Some(("A M.", trail)),
        "pm." => Some(("P M.", trail)),
        _ => None,
    }
}

fn expand_clock_time(core: &str, ampm: Option<&str>) -> Option<String> {
    let (h_s, m_s) = core.split_once(':')?;
    if h_s.is_empty()
        || h_s.len() > 2
        || m_s.len() != 2
        || !h_s.chars().all(|c| c.is_ascii_digit())
        || !m_s.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let hh: i64 = h_s.parse().ok()?;
    let mm: i64 = m_s.parse().ok()?;
    if hh > 23 || mm > 59 {
        return None;
    }
    let h_words = en_int_to_words(hh);
    let base = if mm == 0 {
        if ampm.is_some() {
            h_words
        } else {
            format!("{h_words} o'clock")
        }
    } else if mm < 10 {
        format!("{h_words} oh {}", en_int_to_words(mm))
    } else {
        format!("{h_words} {}", en_int_to_words(mm))
    };
    Some(match ampm {
        Some(ap) => format!("{base} {ap}"),
        None => base,
    })
}

fn expand_initialism_part(part: &str) -> String {
    if EN_INITIALISMS.contains(&part) {
        let mut s = String::with_capacity(part.len() * 2);
        for (i, ch) in part.chars().enumerate() {
            if i > 0 {
                s.push(' ');
            }
            s.push(ch);
        }
        return s;
    }
    part.to_string()
}

fn normalize_english(s: &str) -> String {
    let raw_toks: Vec<&str> = s.split_whitespace().collect();
    let mut out = Vec::with_capacity(raw_toks.len());
    let mut i = 0;

    while i < raw_toks.len() {
        let raw_tok = raw_toks[i];
        // Common title & standard abbreviations
        let expanded = match raw_tok {
            "Dr." => Some("Doctor".to_string()),
            "Mr." => Some("Mister".to_string()),
            "Mrs." => Some("Missus".to_string()),
            "Ms." => Some("Miz".to_string()),
            "Prof." => Some("Professor".to_string()),
            "Rev." => Some("Reverend".to_string()),
            "Gen." => Some("General".to_string()),
            "Col." => Some("Colonel".to_string()),
            "Capt." => Some("Captain".to_string()),
            "St." => Some("Saint".to_string()),
            "Jr." => Some("Junior".to_string()),
            "Sr." => Some("Senior".to_string()),
            "vs." | "Vs." => Some("versus".to_string()),
            "etc." => Some("et cetera".to_string()),
            "e.g." => Some("for example".to_string()),
            "i.e." => Some("that is".to_string()),
            "Ph.D." => Some("P H D".to_string()),
            _ => None,
        };
        if let Some(e) = expanded {
            out.push(e);
            i += 1;
            continue;
        }

        // Split leading/trailing punctuation
        let trimmed = raw_tok
            .trim_end_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | ')'));
        let trail = &raw_tok[trimmed.len()..];
        let lead_len = trimmed
            .bytes()
            .take_while(|&b| b == b'(' || b == b'"')
            .count();
        let lead = &trimmed[..lead_len];
        let core = &trimmed[lead_len..];

        // 1. Clock time with optional following AM/PM token (e.g. "9:00", "9:00 AM", "3:15 a.m.")
        if core.contains(':') {
            // Check inline AM/PM suffix like "9:00AM" or "2:30pm"
            let (time_core, inline_ap) = {
                let lc = core.to_ascii_lowercase();
                if lc.ends_with("am") {
                    (&core[..core.len() - 2], Some("A M"))
                } else if lc.ends_with("pm") {
                    (&core[..core.len() - 2], Some("P M"))
                } else {
                    (core, None)
                }
            };
            if inline_ap.is_some() {
                if let Some(t) = expand_clock_time(time_core, inline_ap) {
                    out.push(format!("{lead}{t}{trail}"));
                    i += 1;
                    continue;
                }
            }
            if trail.is_empty() && i + 1 < raw_toks.len() {
                if let Some((ap, ap_trail)) = parse_ampm(raw_toks[i + 1]) {
                    if let Some(t) = expand_clock_time(core, Some(ap)) {
                        out.push(format!("{lead}{t}{ap_trail}"));
                        i += 2;
                        continue;
                    }
                }
            }
            if let Some(t) = expand_clock_time(core, None) {
                out.push(format!("{lead}{t}{trail}"));
                i += 1;
                continue;
            }
        }

        // 2. Standalone hour + AM/PM (e.g. "9 AM", "3 p.m.")
        if trail.is_empty()
            && !core.is_empty()
            && core.len() <= 2
            && core.chars().all(|c| c.is_ascii_digit())
            && i + 1 < raw_toks.len()
        {
            if let Ok(hh) = core.parse::<i64>() {
                if (1..=12).contains(&hh) {
                    if let Some((ap, ap_trail)) = parse_ampm(raw_toks[i + 1]) {
                        out.push(format!("{lead}{} {ap}{ap_trail}", en_int_to_words(hh)));
                        i += 2;
                        continue;
                    }
                }
            }
        }

        // 3. Numeric hyphen range (e.g. "10-15")
        if let Some((a, b)) = core.split_once('-') {
            if !a.is_empty()
                && !b.is_empty()
                && a.chars().all(|c| c.is_ascii_digit())
                && b.chars().all(|c| c.is_ascii_digit())
            {
                if let (Some(wa), Some(wb)) = (expand_plain_number(a), expand_plain_number(b)) {
                    out.push(format!("{lead}{wa}-{wb}{trail}"));
                    i += 1;
                    continue;
                }
            }
        }

        // 4. Numbers, currency, percents, ordinals, units
        if let Some(num_w) = expand_en_number_token(core) {
            out.push(format!("{lead}{num_w}{trail}"));
            i += 1;
            continue;
        }

        // 5. Initialisms (including slash-joined like "CPU/GPU")
        if core.contains('/') {
            let parts: Vec<String> = core.split('/').map(expand_initialism_part).collect();
            let joined = parts.join("/");
            if joined != core {
                out.push(format!("{lead}{joined}{trail}"));
                i += 1;
                continue;
            }
        } else if EN_INITIALISMS.contains(&core) {
            out.push(format!("{lead}{}{trail}", expand_initialism_part(core)));
            i += 1;
            continue;
        }

        out.push(raw_tok.to_string());
        i += 1;
    }
    out.join(" ")
}

fn expand_en_number_token(core: &str) -> Option<String> {
    if core.is_empty() {
        return None;
    }
    // Currency: $, €, £, ¥
    let cur_info = if let Some(r) = core.strip_prefix('$') {
        Some((r, "dollar", "dollars", "cent", "cents"))
    } else if let Some(r) = core.strip_prefix('€') {
        Some((r, "euro", "euros", "cent", "cents"))
    } else if let Some(r) = core.strip_prefix('£') {
        Some((r, "pound", "pounds", "penny", "pence"))
    } else if let Some(r) = core.strip_prefix('¥') {
        Some((r, "yen", "yen", "", ""))
    } else {
        None
    };
    if let Some((rest, sing, plur, sub_s, sub_p)) = cur_info {
        let clean = rest.replace(',', "");
        if let Some((d, c)) = clean.split_once('.') {
            if let (Ok(dollars), Ok(cents)) = (d.parse::<i64>(), c.parse::<i64>()) {
                let dw = en_int_to_words(dollars);
                let d_unit = if dollars == 1 { sing } else { plur };
                if cents == 0 || sub_p.is_empty() {
                    return Some(format!("{dw} {d_unit}"));
                }
                let cw = en_int_to_words(cents);
                let c_unit = if cents == 1 { sub_s } else { sub_p };
                return Some(format!("{dw} {d_unit} and {cw} {c_unit}"));
            }
        } else if let Ok(dollars) = clean.parse::<i64>() {
            let dw = en_int_to_words(dollars);
            let d_unit = if dollars == 1 { sing } else { plur };
            return Some(format!("{dw} {d_unit}"));
        }
    }
    // Percent: 42% or 3.5%
    if let Some(rest) = core.strip_suffix('%') {
        if let Some(w) = expand_plain_number(rest) {
            return Some(format!("{w} percent"));
        }
    }
    // Common numeric + unit suffixes (ms, MB, GB, KB, km, kg, kHz, MHz, GHz, Hz, dB, mph)
    for (suf, sing, plur) in [
        ("mph", "mile per hour", "miles per hour"),
        ("kHz", "kilohertz", "kilohertz"),
        ("MHz", "megahertz", "megahertz"),
        ("GHz", "gigahertz", "gigahertz"),
        ("Hz", "hertz", "hertz"),
        ("KB", "kilobyte", "kilobytes"),
        ("MB", "megabyte", "megabytes"),
        ("GB", "gigabyte", "gigabytes"),
        ("TB", "terabyte", "terabytes"),
        ("ms", "millisecond", "milliseconds"),
        ("km", "kilometer", "kilometers"),
        ("cm", "centimeter", "centimeters"),
        ("mm", "millimeter", "millimeters"),
        ("kg", "kilogram", "kilograms"),
        ("dB", "decibel", "decibels"),
        ("°C", "degree Celsius", "degrees Celsius"),
        ("°F", "degree Fahrenheit", "degrees Fahrenheit"),
    ] {
        if let Some(rest) = core.strip_suffix(suf) {
            if let Some(w) = expand_plain_number(rest) {
                let u = if rest == "1" { sing } else { plur };
                return Some(format!("{w} {u}"));
            }
        }
    }
    // Ordinals: 1st, 2nd, 3rd, 4th...
    for suf in ["st", "nd", "rd", "th"] {
        if let Some(rest) = core.strip_suffix(suf) {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(n) = rest.parse::<i64>() {
                    return Some(en_ordinal_to_words(n));
                }
            }
        }
    }
    expand_plain_number(core)
}

fn expand_plain_number(s: &str) -> Option<String> {
    let clean = s.replace(',', "");
    if clean.is_empty() {
        return None;
    }
    if let Some((ip, fp)) = clean.split_once('.') {
        if !ip.is_empty()
            && !fp.is_empty()
            && ip.trim_start_matches('-').chars().all(|c| c.is_ascii_digit())
            && fp.chars().all(|c| c.is_ascii_digit())
        {
            if let Ok(iv) = ip.parse::<i64>() {
                let ones = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
                let digs: Vec<&str> = fp.bytes().map(|b| ones[(b - b'0') as usize]).collect();
                return Some(format!("{} point {}", en_int_to_words(iv), digs.join(" ")));
            }
        }
        return None;
    }
    if clean.trim_start_matches('-').chars().all(|c| c.is_ascii_digit()) {
        if let Ok(n) = clean.parse::<i64>() {
            if (1900..=2099).contains(&n) && !s.contains(',') {
                return Some(en_year_to_words(n));
            }
            return Some(en_int_to_words(n));
        }
    }
    None
}

fn en_int_to_words(n: i64) -> String {
    const ONES: &[&str] = &[
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen",
    ];
    const TENS: &[&str] = &[
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    const SCALES: &[&str] = &["", "thousand", "million", "billion", "trillion"];

    if n < 0 {
        return format!("negative {}", en_int_to_words(-n));
    }
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let (q, r) = (n / 10, n % 10);
        return if r == 0 {
            TENS[q as usize].to_string()
        } else {
            format!("{}-{}", TENS[q as usize], ONES[r as usize])
        };
    }
    if n < 1000 {
        let (q, r) = (n / 100, n % 100);
        return if r == 0 {
            format!("{} hundred", ONES[q as usize])
        } else {
            format!("{} hundred {}", ONES[q as usize], en_int_to_words(r))
        };
    }
    let mut parts = Vec::new();
    let mut rem = n;
    let mut idx = 0;
    while rem > 0 {
        let chunk = rem % 1000;
        rem /= 1000;
        if chunk > 0 {
            let w = en_int_to_words(chunk);
            let sc = SCALES.get(idx).copied().unwrap_or("");
            if sc.is_empty() {
                parts.push(w);
            } else {
                parts.push(format!("{w} {sc}"));
            }
        }
        idx += 1;
    }
    parts.reverse();
    parts.join(" ")
}

fn en_year_to_words(y: i64) -> String {
    if y == 2000 {
        return "two thousand".to_string();
    }
    if (2001..=2009).contains(&y) {
        return format!("two thousand {}", en_int_to_words(y - 2000));
    }
    if (2010..=2099).contains(&y) {
        return format!("twenty {}", en_int_to_words(y - 2000));
    }
    let (hi, lo) = (y / 100, y % 100);
    if lo == 0 {
        format!("{} hundred", en_int_to_words(hi))
    } else if lo < 10 {
        format!("{} oh {}", en_int_to_words(hi), en_int_to_words(lo))
    } else {
        format!("{} {}", en_int_to_words(hi), en_int_to_words(lo))
    }
}

fn en_ordinal_to_words(n: i64) -> String {
    let base = en_int_to_words(n);
    let (prefix, sep, last) = if let Some((p, l)) = base.rsplit_once('-') {
        (p, "-", l)
    } else if let Some((p, l)) = base.rsplit_once(' ') {
        (p, " ", l)
    } else {
        ("", "", base.as_str())
    };
    let ord = match last {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "five" => "fifth".to_string(),
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "twelve" => "twelfth".to_string(),
        _ if last.ends_with('y') => format!("{}ieth", &last[..last.len() - 1]),
        _ => format!("{last}th"),
    };
    if prefix.is_empty() {
        ord
    } else {
        format!("{prefix}{sep}{ord}")
    }
}

pub fn detect_language(text: &str) -> &'static str {
    let mut hangul = 0usize;
    let mut kana = 0usize;
    let mut han = 0usize;
    let mut cyr = 0usize;
    let mut ar = 0usize;
    let mut deva = 0usize;
    for ch in text.chars() {
        let u = ch as u32;
        if (0xAC00..=0xD7AF).contains(&u) || (0x1100..=0x11FF).contains(&u) {
            hangul += 1;
        } else if (0x3040..=0x30FF).contains(&u) {
            kana += 1;
        } else if (0x4E00..=0x9FFF).contains(&u) {
            han += 1;
        } else if (0x0400..=0x04FF).contains(&u) {
            cyr += 1;
        } else if (0x0600..=0x06FF).contains(&u) {
            ar += 1;
        } else if (0x0900..=0x097F).contains(&u) {
            deva += 1;
        }
    }
    if hangul >= 2 { return "ko"; }
    if kana >= 1 { return "ja"; }
    if deva >= 2 { return "hi"; }
    if han >= 2 { return "zh"; }
    if cyr >= 2 {
        return if text.chars().any(|c| "іїєґІЇЄҐ".contains(c)) { "uk" } else { "ru" };
    }
    if ar >= 2 {
        return if text.chars().any(|c| "پچژگکی".contains(c)) { "fa" } else { "ar" };
    }
    "en"
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sents = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        cur.push(c);
        let is_term = matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '؟' | '।');
        if is_term {
            let next_is_space_or_end = i + 1 == n || chars[i + 1].is_whitespace();
            let abbrev = c == '.' && (cur.ends_with("Dr.") || cur.ends_with("Mr.") || cur.ends_with("Mrs.") || cur.ends_with("Ms.") || cur.ends_with("Prof.") || cur.ends_with("St."));
            if next_is_space_or_end && !abbrev {
                let s = cur.trim().to_string();
                if !s.is_empty() {
                    sents.push(s);
                }
                cur.clear();
            }
        }
        i += 1;
    }
    let rem = cur.trim().to_string();
    if !rem.is_empty() {
        sents.push(rem);
    }
    sents
}

/// Apply short half-cosine fade at chunk boundaries to avoid clicks.
pub fn apply_edge_fade(pcm: &mut [f32], fade_samples: usize) {
    let n = pcm.len();
    let k = fade_samples.min(n / 4);
    if k <= 1 {
        return;
    }
    for i in 0..k {
        let ramp = 0.5 - 0.5 * (std::f32::consts::PI * (i as f32) / ((k - 1) as f32)).cos();
        pcm[i] *= ramp;
        pcm[n - 1 - i] *= ramp;
    }
}
