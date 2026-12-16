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

// Unicode Alphabetic includes combining marks. ByteLevel uses General_Category=L.
fn is_letter(c: char) -> bool {
    use unicode_general_category::{get_general_category, GeneralCategory::*};
    matches!(
        get_general_category(c),
        UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
    )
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
                if rest.starts_with(pat) {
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
            if is_letter(ch) {
                while cur < len {
                    let c = text[cur..].chars().next().unwrap();
                    if is_letter(c) {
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
                    if !c.is_whitespace() && !is_letter(c) && !c.is_numeric() {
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
    Heteronym(HashMap<String, Option<String>>),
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
                serde_json::Value::Object(obj) => {
                    let mut map = HashMap::with_capacity(obj.len());
                    for (tk, tv) in obj {
                        let val = match tv {
                            serde_json::Value::String(s) => Some(s),
                            serde_json::Value::Null => None,
                            _ => None,
                        };
                        map.insert(tk, val);
                    }
                    words.insert(k, EnLexEntry::Heteronym(map));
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
    "les",
    "des",
    "ces",
    "mes",
    "tes",
    "ses",
    "nos",
    "vos",
    "leurs",
    "un",
    "aux",
    "en",
    "on",
    "est",
    "sont",
    "était",
    "étaient",
    "nous",
    "vous",
    "ils",
    "elles",
    "très",
    "tout",
    "tous",
    "dans",
    "sans",
    "sous",
    "chez",
    "mais",
    "plus",
    "moins",
    "bien",
    "trop",
    "quand",
    "dont",
    "deux",
    "trois",
    "six",
    "dix",
    "grand",
    "petit",
    "bon",
    "fils",
    "sens",
    "os",
    "but",
    "soit",
    "as",
    "vis",
    "fier",
    "fiers",
    "lions",
    "couvent",
    "président",
    "résident",
    "parent",
    "violent",
    "négligent",
    "excellent",
    "content",
    "absent",
    "urgent",
    "portions",
    "éditions",
    "mentions",
    "convient",
    "affluent",
    "influent",
    "équivalent",
    "coïncident",
    "expédient",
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
    pub en_pos: Option<crate::pos_tagger::EnPosTagger>,
    pub fr_ipa: Option<HashMap<String, String>>,
    pub ru_stress: Option<HashMap<String, usize>>,
    zh_phrases: Option<crate::readings::Phrases>,
    en_ipa_set: HashSet<char>,
    fr_skip_set: HashSet<&'static str>,
}

impl PokkaFrontend {
    pub fn from_tokenizer_json(json_str: &str) -> Result<Self, String> {
        let tokenizer = BpeTokenizer::from_json_str(json_str)?;
        Ok(Self {
            tokenizer,
            zh_phrases: None,
            en_us: None,
            en_gb: None,
            en_pos: None,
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
            if let Ok(b) = std::fs::read(assets.join("en_pos.bin.gz")) {
                fe.load_en_pos_bytes(&b)?;
            }
            if let Ok(b) = std::fs::read(assets.join("fr_ipa.json.gz")) {
                fe.load_fr_bytes(&b)?;
            }
            if let Ok(b) = std::fs::read(assets.join("zh_phrases.json.gz")) {
                fe.load_zh_bytes(&b)?;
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

    pub fn load_en_pos_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.en_pos = Some(crate::pos_tagger::EnPosTagger::from_bytes(bytes)?);
        Ok(())
    }

    pub fn load_fr_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let s = maybe_gunzip(bytes)?;
        let map: HashMap<String, String> =
            serde_json::from_str(&s).map_err(|e| format!("Invalid FR dict: {e}"))?;
        self.fr_ipa = Some(map);
        Ok(())
    }

    pub fn load_zh_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.zh_phrases = Some(crate::readings::Phrases::new(&maybe_gunzip(bytes)?)?);
        Ok(())
    }

    pub fn load_ru_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let s = maybe_gunzip(bytes)?;
        let map: HashMap<String, usize> =
            serde_json::from_str(&s).map_err(|e| format!("Invalid RU dict: {e}"))?;
        self.ru_stress = Some(map);
        Ok(())
    }

    fn has_resolvable_en_heteronym(&self, word: &str, lex: &EnDict) -> bool {
        let val = lex.words.get(word);
        let low = word.to_lowercase();
        let entry = val.or_else(|| if low != word { lex.words.get(&low) } else { None });
        if let Some(e) = entry {
            return match e {
                EnLexEntry::Heteronym(map) => crate::pos_tagger::is_resolvable_heteronym(map),
                EnLexEntry::Ipa(_) => false,
            };
        }
        if low.ends_with("'s") && word.len() > 2 {
            return self.has_resolvable_en_heteronym(&word[..word.len() - 2], lex);
        }
        for suf in ["'ll", "'d", "'ve"] {
            if low.ends_with(suf) && word.len() > suf.len() {
                return self.has_resolvable_en_heteronym(&word[..word.len() - suf.len()], lex);
            }
        }
        if word.contains('-') {
            let parts: Vec<&str> = word.split('-').collect();
            if parts.iter().all(|p| !p.is_empty()) {
                return parts
                    .iter()
                    .any(|p| self.has_resolvable_en_heteronym(p, lex));
            }
        }
        false
    }

    fn lookup_en_word(
        &self,
        word: &str,
        lex: &EnDict,
        pos_tag: Option<&str>,
        next_word: Option<&str>,
    ) -> Option<String> {
        let val = lex.words.get(word);
        let low = word.to_lowercase();
        let entry = val.or_else(|| if low != word { lex.words.get(&low) } else { None });

        match entry {
            Some(EnLexEntry::Ipa(s)) => return Some(s.clone()),
            Some(EnLexEntry::Heteronym(map)) => {
                let tag = pos_tag?;
                return crate::pos_tagger::resolve_en_heteronym(word, map, tag, next_word)
                    .map(|s| s.to_string());
            }
            None => {}
        }
        // Possessive 's
        if low.ends_with("'s") && word.len() > 2 {
            let stem = &word[..word.len() - 2];
            if let Some(stem_ipa) = self.lookup_en_word(stem, lex, pos_tag, None) {
                let suf = en_possessive_suffix(&stem_ipa);
                return Some(format!("{stem_ipa}{suf}"));
            }
            return None;
        }
        // Contractions 'll, 'd, 've
        for (suf, phone) in [("'ll", "l"), ("'d", "d"), ("'ve", "v")] {
            if low.ends_with(suf) && word.len() > suf.len() {
                let stem = &word[..word.len() - suf.len()];
                if let Some(stem_ipa) = self.lookup_en_word(stem, lex, pos_tag, None) {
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
                    if let Some(ipa) = self.lookup_en_word(p, lex, pos_tag, None) {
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

        let items = tokenize_latin_items(norm, false);
        let n = items.len();

        // Lazy POS tagging: ONLY run when `en_pos` is loaded AND at least one token
        // in the sentence has a POS-resolvable heteronym entry (0.00 ms otherwise).
        let (pos_tags, item_to_pos) = if let Some(tagger) = self.en_pos.as_ref() {
            let needs_pos = items.iter().any(|&tok| {
                tok.chars().next().is_some_and(char::is_alphabetic)
                    && self.has_resolvable_en_heteronym(tok, lex)
            });
            if needs_pos {
                let mut pos_tokens: Vec<&str> = Vec::with_capacity(n);
                let mut map = vec![None; n];
                for (idx, &tok) in items.iter().enumerate() {
                    if tok.chars().next().is_some_and(char::is_alphabetic) {
                        map[idx] = Some(pos_tokens.len());
                        pos_tokens.push(tok);
                    } else {
                        for (b_idx, ch) in tok.char_indices() {
                            if !ch.is_whitespace() {
                                pos_tokens.push(&tok[b_idx..b_idx + ch.len_utf8()]);
                            }
                        }
                    }
                }
                (Some(tagger.tag(&pos_tokens)), map)
            } else {
                (None, Vec::new())
            }
        } else {
            (None, Vec::new())
        };

        let mut out_ids = Vec::new();
        let mut lit_buf = String::new();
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

                let pos_tag = pos_tags
                    .as_ref()
                    .and_then(|tags| item_to_pos.get(i).copied().flatten().map(|pi| tags[pi]));
                let next_word = if i + 2 < n
                    && !items[i + 1].is_empty()
                    && items[i + 1].chars().all(char::is_whitespace)
                    && items[i + 2].chars().next().is_some_and(char::is_alphabetic)
                {
                    Some(items[i + 2])
                } else {
                    None
                };

                if let Some(ipa) = self.lookup_en_word(tok, lex, pos_tag, next_word) {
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
        // Hyphenated French compounds (e.g., trente-sept, quatre-vingts, peut-être, a-t-il)
        if low.contains('-') {
            let parts: Vec<&str> = low.split('-').collect();
            if parts.iter().all(|p| !p.is_empty())
                && !parts.iter().any(|p| self.fr_skip_set.contains(p))
            {
                let mut sub: Vec<Vec<String>> = Vec::with_capacity(parts.len());
                for (idx, &p) in parts.iter().enumerate() {
                    if p == "t"
                        && idx > 0
                        && idx + 1 < parts.len()
                        && matches!(parts[idx + 1], "il" | "ils" | "elle" | "elles" | "on")
                    {
                        sub.push(vec!["t".to_string()]);
                    } else if let Some(s) = self.lookup_fr_word(p, lex) {
                        sub.push(s);
                    } else {
                        return None;
                    }
                }
                let mut out = Vec::new();
                for (idx, s) in sub.into_iter().enumerate() {
                    if idx > 0 {
                        out.push(" ".to_string());
                    }
                    out.extend(s);
                }
                return Some(out);
            }
        }
        None
    }

    fn encode_fr(&self, norm: &str) -> Vec<u32> {
        let Some(lex) = self.fr_ipa.as_ref() else {
            return self.tokenizer.encode_literal(norm);
        };
        let items = tokenize_latin_items(norm, true);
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
        static RU_PIECE_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let re = RU_PIECE_RE.get_or_init(|| {
            regex::Regex::new(r"(?: ?[А-Яа-яЁё]+(?:\u{0301}[А-Яа-яЁё]*)*)|(?:[^А-Яа-яЁё]+)")
                .unwrap()
        });
        let mut ids = Vec::new();
        for m in re.find_iter(norm) {
            let piece = m.as_str();
            let (lead, word) = if let Some(rest) = piece.strip_prefix(' ') {
                (" ", rest)
            } else {
                ("", piece)
            };
            if let Some(first) = word.chars().next() {
                if first.is_alphabetic()
                    && !word.contains('\u{0301}')
                    && !word.to_lowercase().contains('ё')
                {
                    let low = word.to_lowercase();
                    if let Some(&idx) = stress.get(&low) {
                        let wchars: Vec<char> = word.chars().collect();
                        if idx < wchars.len() {
                            let stressed_vowel = format!("{}\u{0301}", wchars[idx]);
                            if let Some(sv_id) = self.tokenizer.token_to_id(&stressed_vowel) {
                                let mut pref = String::from(lead);
                                for &c in &wchars[..idx] {
                                    pref.push(c);
                                }
                                if !pref.is_empty() {
                                    ids.extend(self.tokenizer.encode_literal(&pref));
                                }
                                ids.push(sv_id);
                                let suf: String = wchars[idx + 1..].iter().collect();
                                if !suf.is_empty() {
                                    ids.extend(self.tokenizer.encode_literal(&suf));
                                }
                                continue;
                            }
                        }
                    }
                }
            }
            ids.extend(self.tokenizer.encode_literal(piece));
        }
        ids
    }

    fn encode_ko(&self, norm: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut lit = String::new();
        // Decompose only Hangul. NFKD on the whole string also rewrites
        // code-switched Latin text and full-width punctuation.
        for ch in norm.chars() {
            if !matches!(ch, '가'..='힣' | 'ᄀ'..='ᄒ' | 'ᅡ'..='ᅵ' | 'ᆨ'..='ᇂ' | 'ㄱ'..='ㅣ')
            {
                lit.push(ch);
                continue;
            }
            for c in std::iter::once(ch).nfkd() {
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
        }
        if !lit.is_empty() {
            ids.extend(self.tokenizer.encode_literal(&lit));
        }
        ids
    }

    /// Normalize text using the complete Pokka v5 normalizer (1:1 with Python `normalize_text`).
    pub fn normalize(&self, language: &str, text: &str, variety: Option<&str>) -> String {
        let lang = if language == "auto" {
            detect_language(text)
        } else {
            language
        };
        let use_gb = matches!(variety, Some("en-GB") | Some("en-AU"));
        let en_lex = if use_gb {
            self.en_gb.as_ref().or(self.en_us.as_ref())
        } else {
            self.en_us.as_ref()
        };
        crate::normalizer::normalize_text(
            text,
            lang,
            |w| en_lex.map_or(false, |d| d.words.contains_key(w)),
            variety,
            false,
        )
    }

    /// Use the host's contextual pronunciation provider for Japanese.
    pub fn encode_japanese<E>(
        &self,
        text: &str,
        read: impl FnMut(&str) -> Result<Vec<String>, E>,
    ) -> Result<Vec<u32>, E> {
        let norm = self.normalize("ja", text, None);
        let mut ids: Vec<_> = self
            .tokenizer
            .token_to_id("<|lang:ja|>")
            .into_iter()
            .collect();
        ids.extend(crate::readings::japanese(&self.tokenizer, &norm, read)?);
        Ok(ids)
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

        let norm = self.normalize(lang, text, variety);
        if norm.is_empty() {
            return ids;
        }

        let body = match lang {
            "en" => self.encode_en(&norm, variety),
            "fr" => self.encode_fr(&norm),
            "ru" => self.encode_ru(&norm),
            "ko" => self.encode_ko(&norm),
            "zh" => crate::readings::encode(&self.tokenizer, lang, &norm, self.zh_phrases.as_ref()),
            "yue" => crate::readings::encode(&self.tokenizer, lang, &norm, None),
            _ => self.tokenizer.encode_literal(&norm),
        };
        ids.extend(body);
        ids
    }

    /// Split long text into natural per-sentence `<= max_tokens` chunks (protecting abbreviations).
    /// Merges short fragments/interjections (`< 25` tokens, e.g. "Hi.", "Yes.") so the model
    /// avoids short-chunk EOS repetitions while staying inside its single-sentence training distribution.
    pub fn split_text_for_tts(
        &self,
        text: &str,
        language: &str,
        variety: Option<&str>,
        max_tokens: usize,
    ) -> Vec<(String, bool)> {
        crate::chunking::split(text, max_tokens, true, 25, |s| {
            Ok::<_, std::convert::Infallible>(self.encode(language, s, variety).len())
        })
        .unwrap()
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

fn tokenize_latin_items(s: &str, french: bool) -> Vec<&str> {
    // Angle tags and inline pronunciations must remain indivisible literals.
    static EN: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static FR: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = (if french { &FR } else { &EN }).get_or_init(|| {
        let letters = if french { "A-Za-zÀ-ÖØ-öø-ÿŒœ" } else { "A-Za-zÀ-ÖØ-öø-ÿ" };
        regex::Regex::new(&format!(
            r"\[[^\[\]]+\]\(/[^/]+/\)|<[^>\s]{{1,32}}>|[{letters}]+(?:['-][{letters}]+)*|[^{letters}\[<]+|."
        )).unwrap()
    });
    re.find_iter(s).map(|m| m.as_str()).collect()
}

pub fn detect_language(text: &str) -> &'static str {
    crate::language::detect(text).unwrap_or("en")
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

pub fn apply_fade_in(pcm: &mut [f32], fade_samples: usize) {
    let k = fade_samples.min(pcm.len() / 4);
    if k <= 1 {
        return;
    }
    for i in 0..k {
        let ramp = 0.5 - 0.5 * (std::f32::consts::PI * (i as f32) / ((k - 1) as f32)).cos();
        pcm[i] *= ramp;
    }
}

fn apply_fade_out(pcm: &mut [f32], fade_samples: usize) {
    let n = pcm.len();
    let k = fade_samples.min(n / 4);
    if k <= 1 {
        return;
    }
    for i in 0..k {
        let ramp = 0.5 - 0.5 * (std::f32::consts::PI * (i as f32) / ((k - 1) as f32)).cos();
        pcm[n - 1 - i] *= ramp;
    }
}

/// Trim dead leading and trailing silence from a synthesized 24 kHz chunk while keeping soft cushions.
pub fn trim_chunk_silence(pcm: &[f32]) -> Vec<f32> {
    const HOP: usize = 240; // 10 ms at 24 kHz
    const LEAD_PAD: usize = 720; // 30 ms
    const TRAIL_PAD: usize = 1200; // 50 ms
    const ABS_THR: f32 = 0.005;
    const REL_THR: f32 = 0.015;

    let n = pcm.len();
    let n_frames = n / HOP;
    if n_frames == 0 {
        return pcm.to_vec();
    }
    let mut rms = Vec::with_capacity(n_frames);
    let mut peak = 0.0f32;
    for f in 0..n_frames {
        let sl = &pcm[f * HOP..(f + 1) * HOP];
        let mut s = 0.0f32;
        for &x in sl {
            s += x * x;
        }
        let r = (s / HOP as f32).sqrt();
        if r > peak {
            peak = r;
        }
        rms.push(r);
    }
    let thr = ABS_THR.max(peak * REL_THR);
    let first = match rms.iter().position(|&r| r > thr) {
        Some(idx) => idx,
        None => return pcm.to_vec(),
    };
    let last = rms.iter().rposition(|&r| r > thr).unwrap_or(first);
    let start = (first * HOP).saturating_sub(LEAD_PAD);
    let end = ((last + 1) * HOP + TRAIL_PAD).min(n);
    if start >= end {
        return pcm.to_vec();
    }
    pcm[start..end].to_vec()
}

/// Zero-latency streaming silence trimmer for a single synthesized chunk.
/// Drops leading dead air (keeping a 30 ms onset cushion) and holds only trailing silence
/// until either speech resumes (flushed verbatim) or the chunk ends (trimmed to 50 ms + fade-out).
pub struct StreamSilenceTrimmer {
    fade_samples: usize,
    started: bool,
    lead_ring: Vec<f32>,
    pending_tail: Vec<f32>,
}

impl StreamSilenceTrimmer {
    const HOP: usize = 240;
    const LEAD_PAD: usize = 720;
    const TRAIL_PAD: usize = 1200;
    const THR: f32 = 0.005;

    pub fn new(fade_samples: usize) -> Self {
        Self {
            fade_samples,
            started: false,
            lead_ring: Vec::new(),
            pending_tail: Vec::new(),
        }
    }

    pub fn push(&mut self, pcm: &[f32]) -> Option<Vec<f32>> {
        if pcm.is_empty() {
            return None;
        }
        let n_frames = pcm.len() / Self::HOP;
        let mut first_act: Option<usize> = None;
        let mut last_act: Option<usize> = None;
        if n_frames > 0 {
            for f in 0..n_frames {
                let sl = &pcm[f * Self::HOP..(f + 1) * Self::HOP];
                let mut s = 0.0f32;
                for &x in sl {
                    s += x * x;
                }
                if (s / Self::HOP as f32).sqrt() > Self::THR {
                    if first_act.is_none() {
                        first_act = Some(f);
                    }
                    last_act = Some(f);
                }
            }
        } else {
            let s: f32 = pcm.iter().map(|x| x * x).sum();
            if (s / pcm.len() as f32).sqrt() > Self::THR {
                first_act = Some(0);
                last_act = Some(0);
            }
        }

        if !self.started {
            let Some(fa) = first_act else {
                self.lead_ring.extend_from_slice(pcm);
                if self.lead_ring.len() > Self::LEAD_PAD {
                    let drop = self.lead_ring.len() - Self::LEAD_PAD;
                    self.lead_ring.drain(0..drop);
                }
                return None;
            };
            self.started = true;
            let la = last_act.unwrap_or(fa);
            let first_pos = fa * Self::HOP;
            let last_end = if n_frames > 0 {
                ((la + 1) * Self::HOP).min(pcm.len())
            } else {
                pcm.len()
            };
            let mut combined = std::mem::take(&mut self.lead_ring);
            let lead_len = combined.len();
            combined.extend_from_slice(&pcm[..last_end]);
            let start_idx = (lead_len + first_pos).saturating_sub(Self::LEAD_PAD);
            let mut out = combined[start_idx..].to_vec();
            if self.fade_samples > 0 {
                apply_fade_in(&mut out, self.fade_samples);
            }
            self.pending_tail.clear();
            self.pending_tail.extend_from_slice(&pcm[last_end..]);
            return if out.is_empty() { None } else { Some(out) };
        }

        match last_act {
            None => {
                self.pending_tail.extend_from_slice(pcm);
                None
            }
            Some(la) => {
                let last_end = if n_frames > 0 {
                    ((la + 1) * Self::HOP).min(pcm.len())
                } else {
                    pcm.len()
                };
                let mut out = std::mem::take(&mut self.pending_tail);
                out.extend_from_slice(&pcm[..last_end]);
                self.pending_tail.extend_from_slice(&pcm[last_end..]);
                if out.is_empty() {
                    None
                } else {
                    Some(out)
                }
            }
        }
    }

    pub fn finish(mut self) -> Option<Vec<f32>> {
        if self.started {
            if self.pending_tail.is_empty() {
                return None;
            }
            let keep = self.pending_tail.len().min(Self::TRAIL_PAD);
            let mut out = self.pending_tail[..keep].to_vec();
            if self.fade_samples > 0 {
                apply_fade_out(&mut out, self.fade_samples);
            }
            Some(out)
        } else if !self.lead_ring.is_empty() {
            Some(std::mem::take(&mut self.lead_ring))
        } else {
            None
        }
    }
}
