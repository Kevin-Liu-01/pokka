//! Complete 1:1 pure-Rust port of `pokka/frontend/normalizer.py` (NORMALIZER_VERSION = "5.0.2").
//! Covers EN (US/GB/AU), FR, ZH, ES, DE, IT, PT, RU, inline override protection, and Unicode cleanup.

use regex::{Captures, Regex};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

pub const NORMALIZER_VERSION: &str = "5.0.2";

// ============================================================================
// Helper: regex replace with lookbehind / lookahead boundary predicate
// ============================================================================

fn replace_bounded<F, B>(re: &Regex, text: &str, check: B, mut repl: F) -> String
where
    B: Fn(&str, usize, usize) -> bool,
    F: FnMut(&Captures) -> String,
{
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    let mut search_from = 0usize;
    while search_from <= text.len() {
        let Some(caps) = re.captures_at(text, search_from) else {
            break;
        };
        let m = caps.get(0).unwrap();
        if check(text, m.start(), m.end()) {
            out.push_str(&text[last..m.start()]);
            out.push_str(&repl(&caps));
            last = m.end();
            search_from = if m.end() > m.start() {
                m.end()
            } else if m.end() < text.len() {
                m.end() + text[m.end()..].chars().next().unwrap().len_utf8()
            } else {
                break;
            };
        } else if m.start() < text.len() {
            search_from = m.start() + text[m.start()..].chars().next().unwrap().len_utf8();
        } else {
            break;
        }
    }
    out.push_str(&text[last..]);
    out
}

fn prev_char(s: &str, idx: usize) -> Option<char> {
    s[..idx].chars().next_back()
}

fn next_char(s: &str, idx: usize) -> Option<char> {
    s[idx..].chars().next()
}

fn is_ascii_alnum_or_slash(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '/'
}

fn is_fr_alnum_or_slash(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '/' || ('\u{00C0}'..='\u{00FF}').contains(&c)
}

fn is_fr_alnum_dot_comma(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || c == '.'
        || c == ','
        || ('\u{00C0}'..='\u{00FF}').contains(&c)
}

fn is_emoji_scalar(c: char) -> bool {
    let u = c as u32;
    matches!(
        u,
        0x1F300..=0x1FAFF
            | 0x2600..=0x27BF
            | 0x1F1E6..=0x1F1FF
            | 0xFE0E..=0xFE0F
            | 0x20E3
            | 0x0640
    )
}

fn is_control_or_format(c: char) -> bool {
    c.is_control()
        || matches!(
            c as u32,
            0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
        )
}

pub fn clean_text(text: &str, language: &str) -> String {
    let keep_joiners = matches!(language, "fa" | "ur" | "ar" | "hi" | "bn" | "th");
    let latin_apos = matches!(
        language,
        "en" | "fr" | "es" | "de" | "it" | "pt" | "nl" | "cs" | "pl" | "sv" | "tr" | "id" | "vi"
    );
    let nfc: String = text.nfc().collect();
    let mut step1 = String::with_capacity(nfc.len());
    for ch in nfc.chars() {
        if is_emoji_scalar(ch) {
            continue;
        }
        if is_control_or_format(ch) {
            if keep_joiners && matches!(ch, '\u{200C}' | '\u{200D}') {
                step1.push(ch);
            } else if ch.is_whitespace() {
                step1.push(' ');
            }
            continue;
        }
        if latin_apos && (ch == '\u{2019}' || ch == '\u{2018}') {
            step1.push('\'');
        } else {
            step1.push(ch);
        }
    }
    let collapsed = collapse_ws(&step1);
    collapsed.nfc().collect()
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut first = true;
    for part in s.split_whitespace() {
        if !first {
            out.push(' ');
        }
        out.push_str(part);
        first = false;
    }
    out
}

// ============================================================================
// English number-to-words helpers
// ============================================================================

const EN_ONES: &[&str] = &[
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
];
const EN_TENS: &[&str] = &[
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const EN_SCALES: &[&str] = &["", "thousand", "million", "billion", "trillion"];

pub fn en_int_to_words(n: i128, neg_word: &str) -> String {
    if n < 0 {
        return format!("{neg_word} {}", en_int_to_words(-n, neg_word));
    }
    if n < 20 {
        return EN_ONES[n as usize].to_string();
    }
    if n < 100 {
        let (q, r) = (n / 10, n % 10);
        return if r == 0 {
            EN_TENS[q as usize].to_string()
        } else {
            format!("{}-{}", EN_TENS[q as usize], EN_ONES[r as usize])
        };
    }
    if n < 1000 {
        let (q, r) = (n / 100, n % 100);
        return if r == 0 {
            format!("{} hundred", EN_ONES[q as usize])
        } else {
            format!("{} hundred {}", EN_ONES[q as usize], en_int_to_words(r, neg_word))
        };
    }
    let mut parts = Vec::new();
    let mut rem = n;
    let mut idx = 0usize;
    while rem > 0 {
        let chunk = rem % 1000;
        rem /= 1000;
        if chunk > 0 {
            let w = en_int_to_words(chunk, neg_word);
            let sc = EN_SCALES.get(idx).copied().unwrap_or("");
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

pub fn en_ordinal_to_words(n: i128) -> String {
    let base = en_int_to_words(n, "negative");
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

pub fn en_decimal_to_words(num_str: &str, neg_word: &str) -> String {
    let neg = num_str.starts_with('-');
    let pos = num_str.starts_with('+');
    let s = num_str.trim_start_matches(['+', '-']).replace(',', "");
    let val = if let Some((ip, fp)) = s.split_once('.') {
        let head = if ip.is_empty() {
            "zero".to_string()
        } else {
            en_int_to_words(ip.parse::<i128>().unwrap_or(0), neg_word)
        };
        let digits: Vec<&str> = fp
            .bytes()
            .filter(u8::is_ascii_digit)
            .map(|b| EN_ONES[(b - b'0') as usize])
            .collect();
        format!("{head} point {}", digits.join(" "))
    } else {
        en_int_to_words(s.parse::<i128>().unwrap_or(0), neg_word)
    };
    if neg {
        format!("{neg_word} {val}")
    } else if pos {
        format!("plus {val}")
    } else {
        val
    }
}

pub fn en_year_to_words(year: i128) -> String {
    if year == 2000 {
        return "two thousand".to_string();
    }
    if (2001..=2009).contains(&year) {
        return format!("two thousand {}", EN_ONES[(year - 2000) as usize]);
    }
    if (2010..=2099).contains(&year) {
        return format!("twenty {}", en_int_to_words(year - 2000, "negative"));
    }
    let (hi, lo) = (year / 100, year % 100);
    if lo == 0 {
        format!("{} hundred", en_int_to_words(hi, "negative"))
    } else if lo < 10 {
        format!(
            "{} oh {}",
            en_int_to_words(hi, "negative"),
            EN_ONES[lo as usize]
        )
    } else {
        format!(
            "{} {}",
            en_int_to_words(hi, "negative"),
            en_int_to_words(lo, "negative")
        )
    }
}

fn en_digits_to_words(s: &str) -> String {
    s.bytes()
        .filter(u8::is_ascii_digit)
        .map(|b| EN_ONES[(b - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

// ============================================================================
// English Tables & Compiled Regexes
// ============================================================================

struct EnTables {
    initialisms: HashSet<&'static str>,
    pronounceable: HashSet<&'static str>,
    short_caps: HashSet<&'static str>,
    alnum_map: HashMap<&'static str, &'static str>,
    compound_units: HashMap<&'static str, &'static str>,
    units_sp: HashMap<&'static str, (&'static str, &'static str)>,

    re_phone: Regex,
    re_time: Regex,
    re_hour_ampm: Regex,
    re_currency: Regex,
    re_percent: Regex,
    re_ordinal: Regex,
    re_decade: Regex,
    re_num_unit: Regex,
    re_unit_compound: Regex,
    re_alnum: Regex,
    re_fraction: Regex,
    re_number: Regex,
    re_dotted_init: Regex,
    re_allcaps: Regex,
    re_alpha2: Regex,
    re_title_abbrevs: Vec<(Regex, &'static str, TitleCond)>,
}

#[derive(Clone, Copy)]
enum TitleCond {
    Always,
    FollowedByUpper,
    StreetSuffix,
    FollowedByDigit,
    NotFollowedByAlnum,
}

fn en_tables() -> &'static EnTables {
    static T: OnceLock<EnTables> = OnceLock::new();
    T.get_or_init(|| {
        let initialisms: HashSet<&'static str> = [
            "AI", "API", "ATM", "AWS", "BBC", "BGP", "BPM", "BYU", "CBS", "CD", "CDC", "CEO",
            "CFO", "CIA", "CLI", "CNN", "COO", "CPU", "CSS", "CST", "CTO", "CVS", "DC", "DDP",
            "DIY", "DMV", "DNA", "DNS", "DOJ", "DOT", "DVD", "ECG", "EEG", "EKG", "EMA", "EMT",
            "EPA", "ESPN", "EST", "ETA", "EU", "FAA", "FAQ", "FBI", "FCC", "FDA", "FDIC", "FM",
            "FPS", "FTC", "FYI", "GCP", "GDP", "GMT", "GOP", "GPS", "GPU", "GUI", "HBO", "HD",
            "HDD", "HIV", "HMO", "HR", "HTML", "HTTP", "HTTPS", "IBM", "ICU", "ID", "IMF", "IPO",
            "IQ", "IRA", "IRS", "ISP", "JFK", "KGB", "KPI", "KPH", "LCD", "LED", "LGBT", "LLC",
            "LLM", "LP", "MBA", "MD", "MIT", "ML", "MLB", "MLS", "MPH", "MRI", "MST", "MTV",
            "NAACP", "NBA", "NBC", "NCAA", "NFL", "NGO", "NHL", "NIH", "NLP", "NPR", "NSA", "NSF",
            "NY", "NYC", "NYPD", "NYU", "PBS", "PC", "PCM", "PDF", "PGA", "PHD", "PHP", "POW",
            "PR", "PST", "PTSD", "PVC", "RGB", "RNA", "ROI", "RPM", "RSVP", "RTX", "RV", "SDK",
            "SEC", "SF", "SMS", "SQL", "SSD", "SSH", "SSL", "SUV", "TBA", "TBD", "TCP", "TLS",
            "TMI", "TSA", "TTS", "TV", "UCLA", "UDP", "UFO", "UK", "UN", "UPS", "URL", "US", "USA",
            "USB", "USDA", "USPS", "UTC", "UV", "VA", "VC", "VCR", "VHS", "VIP", "VPN", "VS",
            "WHO", "WTO", "WWII", "XML",
        ]
        .into_iter()
        .collect();

        let pronounceable: HashSet<&'static str> = [
            "AIDS", "ASAP", "ASCII", "AWOL", "BASIC", "COBOL", "COVID", "DARPA", "FEMA", "FIFA",
            "FLAC", "FORTRAN", "GIF", "ICANN", "JPEG", "LASER", "NAFTA", "NASA", "NATO", "NORAD",
            "OPEC", "OSHA", "PIN", "POTUS", "RADAR", "RAM", "ROM", "SCOTUS", "SCUBA", "SIM",
            "SONAR", "STEM", "SWAT", "UNESCO", "UNICEF", "YAML", "ZIP",
        ]
        .into_iter()
        .collect();

        let short_caps: HashSet<&'static str> = [
            "A", "I", "AM", "AN", "AS", "AT", "BE", "BY", "DO", "GO", "HE", "HI", "IF", "IN",
            "IS", "IT", "ME", "MY", "NO", "OF", "OH", "OK", "ON", "OR", "SO", "TO", "UP", "WE",
            "ALL", "AND", "ANY", "ARE", "BAD", "BIG", "BUT", "CAN", "DAY", "DID", "END", "FAR",
            "FOR", "GET", "GOD", "GOT", "HAD", "HAS", "HER", "HIM", "HIS", "HOT", "HOW", "ITS",
            "LET", "MAN", "MAY", "NEW", "NOT", "NOW", "OFF", "OLD", "ONE", "OUR", "OUT", "OWN",
            "PUT", "RAN", "RED", "RUN", "SAW", "SAY", "SEA", "SEE", "SET", "SHE", "SIT", "SIX",
            "SUN", "TEN", "THE", "TOO", "TOP", "TRY", "TWO", "USE", "WAR", "WAS", "WAY", "WHO",
            "WHY", "WIN", "WON", "YES", "YET", "YOU", "ACT", "BOOK", "CHAPTER", "PART", "SCENE",
            "STOP", "HELP", "WAIT", "LOOK", "HERE", "THERE", "WHAT", "WHEN", "WHERE", "LOVE",
            "LIVE", "GOOD", "BEST", "FREE", "REAL", "TRUE", "NEWS", "TIME", "LIFE", "WORK", "HOME",
            "BACK", "DOWN", "OVER", "JUST", "ONLY", "VERY", "MUCH", "MORE", "MOST", "SOME", "SUCH",
            "THAN", "THAT", "THEM", "THEN", "THEY", "THIS", "WANT", "WELL", "WERE", "WILL", "WITH",
            "YOUR", "FROM", "HAVE", "BEEN", "INTO", "LIKE", "MAKE", "MADE", "SAID", "SAYS", "TOLD",
            "CALL", "CAME", "COME", "DONE", "EACH", "EVEN", "EVER", "FIND", "FIVE", "FOUR", "GAVE",
            "GIVE", "GOES", "GONE", "HALF", "HAND", "HARD", "HEAD", "HEAR", "HIGH", "HOLD", "KEEP",
            "KIND", "KNEW", "KNOW", "LAST", "LEFT", "LESS", "LONG", "MEAN", "MIND", "MOVE", "MUST",
            "NAME", "NEAR", "NEED", "NEXT", "NINE", "NONE", "ONCE", "OPEN", "PLAY", "READ", "REST",
            "ROOM", "SAME", "SEEM", "SEEN", "SEND", "SENT", "SHOW", "SIDE", "SOON", "SURE", "TAKE",
            "TALK", "TELL", "TOOK", "TURN", "UPON", "USED", "YEAR", "ZERO", "OKAY", "YEAH",
            "HELLO", "PLEASE", "THANKS", "SORRY", "NEVER",
        ]
        .into_iter()
        .collect();

        let alnum_map: HashMap<&'static str, &'static str> = [
            ("Q1", "Q one"), ("Q2", "Q two"), ("Q3", "Q three"), ("Q4", "Q four"),
            ("F1", "F one"), ("MP3", "M P three"), ("MP4", "M P four"),
            ("CO2", "C O two"), ("H2O", "H two O"), ("B2B", "B two B"), ("B2C", "B two C"),
            ("3D", "three D"), ("2D", "two D"), ("4K", "four K"), ("8K", "eight K"),
            ("5G", "five G"), ("4G", "four G"), ("3G", "three G"),
            ("FP16", "F P sixteen"), ("FP32", "F P thirty-two"),
            ("BF16", "B F sixteen"), ("INT8", "int eight"),
        ]
        .into_iter()
        .collect();

        let compound_units: HashMap<&'static str, &'static str> = [
            ("km/h", "kilometers per hour"),
            ("kph", "kilometers per hour"),
            ("mph", "miles per hour"),
            ("mi/h", "miles per hour"),
            ("m/s", "meters per second"),
            ("ft/s", "feet per second"),
            ("g/cm3", "grams per cubic centimeter"),
            ("kg/m3", "kilograms per cubic meter"),
        ]
        .into_iter()
        .collect();

        let units_sp: HashMap<&'static str, (&'static str, &'static str)> = [
            ("°C", ("degree Celsius", "degrees Celsius")),
            ("°F", ("degree Fahrenheit", "degrees Fahrenheit")),
            ("°", ("degree", "degrees")),
            ("km", ("kilometer", "kilometers")),
            ("cm", ("centimeter", "centimeters")),
            ("mm", ("millimeter", "millimeters")),
            ("kg", ("kilogram", "kilograms")),
            ("mg", ("milligram", "milligrams")),
            ("ml", ("milliliter", "milliliters")),
            ("ms", ("millisecond", "milliseconds")),
            ("Hz", ("hertz", "hertz")),
            ("kHz", ("kilohertz", "kilohertz")),
            ("MHz", ("megahertz", "megahertz")),
            ("GHz", ("gigahertz", "gigahertz")),
            ("KB", ("kilobyte", "kilobytes")),
            ("MB", ("megabyte", "megabytes")),
            ("GB", ("gigabyte", "gigabytes")),
            ("TB", ("terabyte", "terabytes")),
            ("kW", ("kilowatt", "kilowatts")),
            ("MW", ("megawatt", "megawatts")),
            ("GW", ("gigawatt", "gigawatts")),
            ("dB", ("decibel", "decibels")),
            ("mph", ("mile per hour", "miles per hour")),
            ("kph", ("kilometer per hour", "kilometers per hour")),
            ("km/h", ("kilometer per hour", "kilometers per hour")),
            ("m/s", ("meter per second", "meters per second")),
        ]
        .into_iter()
        .collect();

        let re_title_abbrevs = vec![
            (Regex::new(r"\bDr\.").unwrap(), "Doctor", TitleCond::FollowedByUpper),
            (Regex::new(r"\bMr\.").unwrap(), "Mister", TitleCond::FollowedByUpper),
            (Regex::new(r"\bMrs\.").unwrap(), "Missus", TitleCond::FollowedByUpper),
            (Regex::new(r"\bMs\.").unwrap(), "Miz", TitleCond::FollowedByUpper),
            (Regex::new(r"\bProf\.").unwrap(), "Professor", TitleCond::FollowedByUpper),
            (Regex::new(r"\bRev\.").unwrap(), "Reverend", TitleCond::FollowedByUpper),
            (Regex::new(r"\bGen\.").unwrap(), "General", TitleCond::FollowedByUpper),
            (Regex::new(r"\bCol\.").unwrap(), "Colonel", TitleCond::FollowedByUpper),
            (Regex::new(r"\bCapt\.").unwrap(), "Captain", TitleCond::FollowedByUpper),
            (Regex::new(r"\bLt\.").unwrap(), "Lieutenant", TitleCond::FollowedByUpper),
            (Regex::new(r"\bSgt\.").unwrap(), "Sergeant", TitleCond::FollowedByUpper),
            (Regex::new(r"\bSen\.").unwrap(), "Senator", TitleCond::FollowedByUpper),
            (Regex::new(r"\bRep\.").unwrap(), "Representative", TitleCond::FollowedByUpper),
            (Regex::new(r"\bGov\.").unwrap(), "Governor", TitleCond::FollowedByUpper),
            (Regex::new(r"\bPres\.").unwrap(), "President", TitleCond::FollowedByUpper),
            (Regex::new(r"\bSt\.").unwrap(), "Saint", TitleCond::FollowedByUpper),
            (Regex::new(r"\s+St\.").unwrap(), " Street", TitleCond::StreetSuffix),
            (Regex::new(r"\s+Ave\.").unwrap(), " Avenue", TitleCond::StreetSuffix),
            (Regex::new(r"\s+Blvd\.").unwrap(), " Boulevard", TitleCond::StreetSuffix),
            (Regex::new(r"\s+Rd\.").unwrap(), " Road", TitleCond::StreetSuffix),
            (Regex::new(r"\bJr\.").unwrap(), "Junior", TitleCond::Always),
            (Regex::new(r"\bSr\.").unwrap(), "Senior", TitleCond::Always),
            (Regex::new(r"(?i)\bvs\.").unwrap(), "versus", TitleCond::Always),
            (Regex::new(r"(?i)\betc\.").unwrap(), "et cetera", TitleCond::Always),
            (Regex::new(r"(?i)\be\.g\.").unwrap(), "for example", TitleCond::Always),
            (Regex::new(r"(?i)\bi\.e\.").unwrap(), "that is", TitleCond::Always),
            (Regex::new(r"(?i)\bapprox\.").unwrap(), "approximately", TitleCond::Always),
            (Regex::new(r"\bNo\.").unwrap(), "Number", TitleCond::FollowedByDigit),
            (Regex::new(r"\bVol\.").unwrap(), "Volume", TitleCond::FollowedByDigit),
            (Regex::new(r"\bFig\.").unwrap(), "Figure", TitleCond::FollowedByDigit),
            (Regex::new(r"\bPh\.D\.").unwrap(), "P H D", TitleCond::NotFollowedByAlnum),
            (Regex::new(r"\bInc\.").unwrap(), "Incorporated", TitleCond::Always),
            (Regex::new(r"\bCorp\.").unwrap(), "Corporation", TitleCond::Always),
            (Regex::new(r"\bLtd\.").unwrap(), "Limited", TitleCond::Always),
        ];

        EnTables {
            initialisms,
            pronounceable,
            short_caps,
            alnum_map,
            compound_units,
            units_sp,
            re_phone: Regex::new(r"\b(\d{3})-(\d{3})-(\d{4})\b").unwrap(),
            re_time: Regex::new(r"(?i)\b([01]?\d|2[0-3]):([0-5]\d)(?:\s*(a\.?m\.?|p\.?m\.?))?").unwrap(),
            re_hour_ampm: Regex::new(r"(?i)\b([1-9]|1[0-2])\s*(a\.?m\.?|p\.?m\.?)").unwrap(),
            re_currency: Regex::new(
                r"(?i)([+-])?([$€£¥])\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s*(million|billion|trillion|thousand))?\b"
            ).unwrap(),
            re_percent: Regex::new(r"([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+)(?:\.(\d+))?\s*%").unwrap(),
            re_ordinal: Regex::new(r"(?i)\b(\d+)(st|nd|rd|th)\b").unwrap(),
            re_decade: Regex::new(r"\b(1[5-9]\d0|20[0-2]0)s\b").unwrap(),
            re_num_unit: Regex::new(
                r"([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+(?:\.\d+)?)\s*(km/h|m/s|mph|kph|°C|°F|°|kHz|MHz|GHz|Hz|KB|MB|GB|TB|kW|MW|GW|dB|km|cm|mm|kg|mg|ml|ms)"
            ).unwrap(),
            re_unit_compound: Regex::new(r"(?i)\b(km/h|kph|mph|m/s|ft/s|mi/h|g/cm3|kg/m3)\b").unwrap(),
            re_alnum: Regex::new(r"\b(Q[1-4]|F1|MP3|MP4|CO2|H2O|B2B|B2C|3D|4K|5G|4G|3G|2D|8K|FP16|FP32|BF16|INT8)\b").unwrap(),
            re_fraction: Regex::new(r"\b([1-9])/(2|3|4|5|6|8|10)\b").unwrap(),
            re_number: Regex::new(r"([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+)(?:\.(\d+))?").unwrap(),
            re_dotted_init: Regex::new(r"\b(?:[A-Z]\.){2,5}").unwrap(),
            re_allcaps: Regex::new(r"\b([A-Z]{2,6})\b").unwrap(),
            re_alpha2: Regex::new(r"[A-Za-z]{2,}").unwrap(),
            re_title_abbrevs,
        }
    })
}

fn spell_out(w: &str) -> String {
    let mut s = String::with_capacity(w.len() * 2);
    for (i, c) in w.chars().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push(c);
    }
    s
}

pub fn normalize_en<F>(text: &str, is_known_word: F, variety: Option<&str>) -> String
where
    F: Fn(&str) -> bool,
{
    let t = en_tables();
    let neg_word = if matches!(variety, Some("en-GB") | Some("en-AU")) {
        "minus"
    } else {
        "negative"
    };

    // 1. Phone numbers
    let s = t
        .re_phone
        .replace_all(text, |c: &Captures| {
            format!(
                "{}, {}, {}",
                en_digits_to_words(&c[1]),
                en_digits_to_words(&c[2]),
                en_digits_to_words(&c[3])
            )
        })
        .into_owned();

    // 2. Times (HH:MM [am/pm] and H AM/PM)
    let s = replace_bounded(
        &t.re_time,
        &s,
        |src, _, end| !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric()),
        |c| {
            let hh: i128 = c[1].parse().unwrap_or(0);
            let mm: i128 = c[2].parse().unwrap_or(0);
            let ampm = c.get(3).map(|m| m.as_str());
            let hw = en_int_to_words(hh, "negative");
            let mut out = if mm == 0 {
                if ampm.is_none() { format!("{hw} o'clock") } else { hw }
            } else if mm < 10 {
                format!("{hw} oh {}", EN_ONES[mm as usize])
            } else {
                format!("{hw} {}", en_int_to_words(mm, "negative"))
            };
            if let Some(ap) = ampm {
                let suf = if ap.to_ascii_lowercase().starts_with('a') { "A M" } else { "P M" };
                out.push(' ');
                out.push_str(suf);
            }
            out
        },
    );
    let s = replace_bounded(
        &t.re_hour_ampm,
        &s,
        |src, _, end| !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric()),
        |c| {
            let hh: i128 = c[1].parse().unwrap_or(0);
            let suf = if c[2].to_ascii_lowercase().starts_with('a') { "A M" } else { "P M" };
            format!("{} {suf}", en_int_to_words(hh, "negative"))
        },
    );

    // 3. Currencies
    let s = replace_bounded(
        &t.re_currency,
        &s,
        |src, start, _| !prev_char(src, start).map_or(false, is_ascii_alnum_or_slash),
        |c| {
            let sign = c.get(1).map(|m| m.as_str());
            let sym = &c[2];
            let int_part = &c[3];
            let frac_part = c.get(4).map(|m| m.as_str());
            let scale = c.get(5).map(|m| m.as_str());
            let prefix = match sign {
                Some("-") => format!("{neg_word} "),
                Some("+") => "plus ".to_string(),
                _ => String::new(),
            };
            let (sing, plur, sub_s, sub_p) = match sym {
                "$" => ("dollar", "dollars", "cent", "cents"),
                "€" => ("euro", "euros", "cent", "cents"),
                "£" => ("pound", "pounds", "penny", "pence"),
                _ => ("yen", "yen", "", ""),
            };
            let n_int: i128 = int_part.replace(',', "").parse().unwrap_or(0);
            if let Some(sc) = scale {
                let num_str = match frac_part {
                    Some(fp) => format!("{int_part}.{fp}"),
                    None => int_part.to_string(),
                };
                return format!(
                    "{prefix}{} {} {plur}",
                    en_decimal_to_words(&num_str, neg_word),
                    sc.to_ascii_lowercase()
                );
            }
            if let Some(fp) = frac_part {
                if !sub_p.is_empty() && fp.len() == 2 {
                    let cents: i128 = fp.parse().unwrap_or(0);
                    let unit = if n_int == 1 { sing } else { plur };
                    if cents == 0 {
                        return format!("{prefix}{} {unit}", en_int_to_words(n_int, neg_word));
                    }
                    let c_unit = if cents == 1 { sub_s } else { sub_p };
                    if n_int == 0 {
                        return format!("{prefix}{} {c_unit}", en_int_to_words(cents, neg_word));
                    }
                    return format!(
                        "{prefix}{} {unit} and {} {c_unit}",
                        en_int_to_words(n_int, neg_word),
                        en_int_to_words(cents, neg_word)
                    );
                }
                return format!(
                    "{prefix}{} {plur}",
                    en_decimal_to_words(&format!("{int_part}.{fp}"), neg_word)
                );
            }
            let unit = if n_int == 1 { sing } else { plur };
            format!("{prefix}{} {unit}", en_int_to_words(n_int, neg_word))
        },
    );

    // 4. Percentages
    let s = replace_bounded(
        &t.re_percent,
        &s,
        |src, start, _| !prev_char(src, start).map_or(false, is_ascii_alnum_or_slash),
        |c| {
            let num = match c.get(2) {
                Some(fp) => format!("{}.{}", &c[1], fp.as_str()),
                None => c[1].to_string(),
            };
            format!("{} percent", en_decimal_to_words(&num, neg_word))
        },
    );

    // 5. Ordinals
    let s = t
        .re_ordinal
        .replace_all(&s, |c: &Captures| {
            let n: i128 = c[1].parse().unwrap_or(0);
            en_ordinal_to_words(n)
        })
        .into_owned();

    // 6. Decades
    let s = t
        .re_decade
        .replace_all(&s, |c: &Captures| {
            let yr: i128 = c[1].parse().unwrap_or(0);
            let (hi, lo) = (yr / 100, yr % 100);
            if lo == 0 {
                format!("{} hundreds", en_int_to_words(hi, "negative"))
            } else {
                let tens = EN_TENS[(lo / 10) as usize];
                let pl = if let Some(stem) = tens.strip_suffix('y') {
                    format!("{stem}ies")
                } else {
                    format!("{tens}s")
                };
                format!("{} {pl}", en_int_to_words(hi, "negative"))
            }
        })
        .into_owned();

    // 7. Number + unit
    let s = replace_bounded(
        &t.re_num_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, is_ascii_alnum_or_slash)
                && !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric())
        },
        |c| {
            let num_s = &c[1];
            let unit = &c[2];
            let &(sing, plur) = t.units_sp.get(unit).unwrap();
            let val_f: f64 = num_s.replace(',', "").parse().unwrap_or(0.0);
            let words = en_decimal_to_words(num_s, neg_word);
            let label = if (val_f.abs() - 1.0).abs() < 1e-9 { sing } else { plur };
            format!("{words} {label}")
        },
    );

    // 8. Standalone compound units
    let s = t
        .re_unit_compound
        .replace_all(&s, |c: &Captures| {
            t.compound_units
                .get(c[1].to_ascii_lowercase().as_str())
                .copied()
                .unwrap_or(&c[1])
                .to_string()
        })
        .into_owned();

    // 9. Contextual abbreviations
    let mut s = s;
    for (re, repl, cond) in &t.re_title_abbrevs {
        s = replace_bounded(
            re,
            &s,
            |src, start, end| match cond {
                TitleCond::Always => true,
                TitleCond::FollowedByUpper => {
                    let rest = &src[end..];
                    let trimmed = rest.trim_start();
                    rest.len() > trimmed.len()
                        && trimmed.chars().next().map_or(false, |c| c.is_ascii_uppercase())
                }
                TitleCond::StreetSuffix => {
                    prev_char(src, start).map_or(false, |c| c.is_ascii_alphanumeric())
                        && match next_char(src, end) {
                            None => true,
                            Some(c) => c.is_whitespace() || matches!(c, ',' | ';' | ':' | ')'),
                        }
                }
                TitleCond::FollowedByDigit => {
                    let rest = src[end..].trim_start();
                    rest.chars().next().map_or(false, |c| c.is_ascii_digit())
                }
                TitleCond::NotFollowedByAlnum => {
                    !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric())
                }
            },
            |_| (*repl).to_string(),
        );
    }

    // 10. Acronyms, dotted initialisms, alphanumeric codes
    let alpha_words: Vec<&str> = t.re_alpha2.find_iter(&s).map(|m| m.as_str()).collect();
    let shouted = alpha_words.len() >= 3
        && (alpha_words
            .iter()
            .filter(|w| w.chars().all(|c| c.is_ascii_uppercase()))
            .count() as f64
            / alpha_words.len() as f64)
            >= 0.6;

    let s = t
        .re_dotted_init
        .replace_all(&s, |c: &Captures| {
            let letters: String = c[0].chars().filter(|&ch| ch != '.').collect();
            spell_out(&letters)
        })
        .into_owned();
    let s = t
        .re_alnum
        .replace_all(&s, |c: &Captures| {
            t.alnum_map.get(&c[1]).copied().unwrap_or(&c[1]).to_string()
        })
        .into_owned();
    let s = t
        .re_allcaps
        .replace_all(&s, |c: &Captures| {
            let w = &c[1];
            if t.pronounceable.contains(w) {
                return w.to_string();
            }
            if t.initialisms.contains(w) {
                if shouted && matches!(w, "ID" | "US" | "VS") {
                    return w.to_string();
                }
                return spell_out(w);
            }
            if shouted || t.short_caps.contains(w) {
                return w.to_string();
            }
            if is_known_word(w) || is_known_word(&w.to_ascii_lowercase()) {
                return w.to_string();
            }
            if !w.chars().any(|ch| matches!(ch, 'A' | 'E' | 'I' | 'O' | 'U' | 'Y')) {
                return spell_out(w);
            }
            w.to_string()
        })
        .into_owned();

    // 11. Simple fractions (1/2, 3/4, ...)
    let s = replace_bounded(
        &t.re_fraction,
        &s,
        |src, start, end| {
            let bad_prev = start >= 2
                && src.as_bytes()[start - 1] == b'/'
                && src.as_bytes()[start - 2].is_ascii_digit();
            let bad_next = next_char(src, end) == Some('/');
            !bad_prev && !bad_next
        },
        |c| {
            let num: i128 = c[1].parse().unwrap_or(1);
            let den: i128 = c[2].parse().unwrap_or(2);
            let (sing, plur) = match den {
                2 => ("half", "halves"),
                3 => ("third", "thirds"),
                4 => ("quarter", "quarters"),
                5 => ("fifth", "fifths"),
                6 => ("sixth", "sixths"),
                8 => ("eighth", "eighths"),
                _ => ("tenth", "tenths"),
            };
            format!(
                "{} {}",
                en_int_to_words(num, "negative"),
                if num == 1 { sing } else { plur }
            )
        },
    );

    // 12. Remaining numbers, decimals, bare years (1500..=2099)
    let s = replace_bounded(
        &t.re_number,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, is_ascii_alnum_or_slash)
                && !next_char(src, end).map_or(false, is_ascii_alnum_or_slash)
        },
        |c| {
            let int_part = &c[1];
            if let Some(fp) = c.get(2) {
                return en_decimal_to_words(&format!("{int_part}.{}", fp.as_str()), neg_word);
            }
            if !int_part.contains(',')
                && !int_part.starts_with(['-', '+'])
                && int_part.len() == 4
            {
                if let Ok(yr) = int_part.parse::<i128>() {
                    if (1500..=2099).contains(&yr) {
                        return en_year_to_words(yr);
                    }
                }
            }
            let pos = int_part.starts_with('+');
            let clean = int_part.replace(',', "");
            let n: i128 = clean.parse().unwrap_or(0);
            if n.abs() >= 1_000_000_000_000_000 {
                return en_digits_to_words(int_part);
            }
            let words = en_int_to_words(n, neg_word);
            if pos {
                format!("plus {words}")
            } else {
                words
            }
        },
    );

    collapse_ws(&s)
}

// ============================================================================
// French normalizer (exact 1:1 port of normalize_fr)
// ============================================================================

const FR_UNITS: &[&str] = &[
    "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf",
    "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize",
    "dix-sept", "dix-huit", "dix-neuf",
];
const FR_TENS: &[&str] = &["", "dix", "vingt", "trente", "quarante", "cinquante", "soixante"];

pub fn fr_int_to_words(n: i128) -> String {
    if n < 0 {
        return format!("moins {}", fr_int_to_words(-n));
    }
    if n < 20 {
        return FR_UNITS[n as usize].to_string();
    }
    if n < 70 {
        let (q, r) = (n / 10, n % 10);
        return match r {
            0 => FR_TENS[q as usize].to_string(),
            1 => format!("{} et un", FR_TENS[q as usize]),
            _ => format!("{}-{}", FR_TENS[q as usize], FR_UNITS[r as usize]),
        };
    }
    if n < 80 {
        let r = n - 60;
        return if r == 11 {
            "soixante et onze".to_string()
        } else {
            format!("soixante-{}", FR_UNITS[r as usize])
        };
    }
    if n < 100 {
        let r = n - 80;
        return if r == 0 {
            "quatre-vingts".to_string()
        } else {
            format!("quatre-vingt-{}", FR_UNITS[r as usize])
        };
    }
    if n < 1000 {
        let (q, r) = (n / 100, n % 100);
        let head = if q == 1 {
            "cent".to_string()
        } else if r == 0 {
            format!("{} cents", FR_UNITS[q as usize])
        } else {
            format!("{} cent", FR_UNITS[q as usize])
        };
        return if r == 0 { head } else { format!("{head} {}", fr_int_to_words(r)) };
    }
    if n < 1_000_000 {
        let (q, r) = (n / 1000, n % 1000);
        let head = if q == 1 {
            "mille".to_string()
        } else {
            format!("{} mille", fr_int_to_words(q))
        };
        return if r == 0 { head } else { format!("{head} {}", fr_int_to_words(r)) };
    }
    if n < 1_000_000_000 {
        let (q, r) = (n / 1_000_000, n % 1_000_000);
        let head = if q == 1 {
            "un million".to_string()
        } else {
            format!("{} millions", fr_int_to_words(q))
        };
        return if r == 0 { head } else { format!("{head} {}", fr_int_to_words(r)) };
    }
    let (q, r) = (n / 1_000_000_000, n % 1_000_000_000);
    let head = if q == 1 {
        "un milliard".to_string()
    } else {
        format!("{} milliards", fr_int_to_words(q))
    };
    if r == 0 { head } else { format!("{head} {}", fr_int_to_words(r)) }
}

fn fr_ordinal_to_words(n: i128, suffix: &str) -> String {
    let suf = suffix.to_lowercase();
    if n == 1 {
        return if matches!(suf.as_str(), "re" | "ère" | "ere") {
            "première".to_string()
        } else {
            "premier".to_string()
        };
    }
    let mut base = fr_int_to_words(n);
    if base.ends_with('e') {
        base.pop();
    } else if base.ends_with('f') {
        base.pop();
        base.push('v');
    } else if base.ends_with("cinq") {
        base.push('u');
    }
    format!("{base}ième")
}

fn fr_strip_spaces(s: &str) -> String {
    s.chars()
        .filter(|&c| !matches!(c, ' ' | '\u{00A0}' | '\u{202F}'))
        .collect()
}

fn fr_decimal_to_words(num_s: &str) -> String {
    let neg = num_s.starts_with('-');
    let s = fr_strip_spaces(num_s.trim_start_matches(['+', '-']));
    let sep = if s.contains(',') { Some(',') } else if s.contains('.') { Some('.') } else { None };
    let val = if let Some(sep_c) = sep {
        let (ip, fp) = s.split_once(sep_c).unwrap();
        let head = if ip.is_empty() {
            "zéro".to_string()
        } else {
            fr_int_to_words(ip.parse::<i128>().unwrap_or(0))
        };
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            fr_int_to_words(fp.parse::<i128>().unwrap_or(0))
        } else {
            fp.bytes()
                .filter(u8::is_ascii_digit)
                .map(|b| FR_UNITS[(b - b'0') as usize])
                .collect::<Vec<_>>()
                .join(" ")
        };
        format!("{head} virgule {tail}")
    } else {
        fr_int_to_words(s.parse::<i128>().unwrap_or(0))
    };
    if neg { format!("moins {val}") } else { val }
}

fn fr_currency_to_words(num_s: &str, sing: &str, plur: &str, sub_s: &str, sub_p: &str) -> String {
    let neg = num_s.starts_with('-');
    let prefix = if neg { "moins " } else { "" };
    let s = fr_strip_spaces(num_s.trim_start_matches(['+', '-']));
    let sep = if s.contains(',') { Some(',') } else if s.contains('.') { Some('.') } else { None };
    if let Some(sep_c) = sep {
        let (ip, fp) = s.split_once(sep_c).unwrap();
        let n_int: i128 = if ip.is_empty() { 0 } else { ip.parse().unwrap_or(0) };
        if fp.len() == 2 {
            let cents: i128 = fp.parse().unwrap_or(0);
            let unit = if n_int == 1 { sing } else { plur };
            if cents == 0 {
                return format!("{prefix}{} {unit}", fr_int_to_words(n_int));
            }
            if n_int == 0 {
                let c_unit = if cents == 1 { sub_s } else { sub_p };
                return format!("{prefix}{} {c_unit}", fr_int_to_words(cents));
            }
            return format!(
                "{prefix}{} {unit} {}",
                fr_int_to_words(n_int),
                fr_int_to_words(cents)
            );
        }
        return format!("{prefix}{} {plur}", fr_decimal_to_words(&s));
    }
    let n_int: i128 = s.parse().unwrap_or(0);
    let unit = if n_int == 1 { sing } else { plur };
    format!("{prefix}{} {unit}", fr_int_to_words(n_int))
}

struct FrTables {
    initialisms: HashSet<&'static str>,
    re_time: Regex,
    re_numero: Regex,
    re_euro: Regex,
    re_dollar: Regex,
    re_percent: Regex,
    re_ordinal: Regex,
    re_unit: Regex,
    re_abbrevs: Vec<(Regex, &'static str)>,
    re_init: Regex,
    re_num: Regex,
}

fn fr_tables() -> &'static FrTables {
    static T: OnceLock<FrTables> = OnceLock::new();
    T.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:[ \u{00a0}\u{202f}]\d{3})+|\d+)";
        FrTables {
            initialisms: [
                "SNCF", "TGV", "RATP", "ONU", "UE", "PDG", "TVA", "PIB", "SMIC", "RSA", "CAF",
                "EDF", "GDF", "AFP", "TF1", "BFM", "FBI", "CIA", "API", "GPU", "CPU", "URL", "PDF",
                "USB", "GPS", "ADN", "IRM", "VIP", "USA", "UK", "AI", "IA", "LLM", "TTS", "TV",
                "CD", "DVD", "SMS",
            ]
            .into_iter()
            .collect(),
            re_time: Regex::new(r"(?i)([01]?\d|2[0-3])\s*h(?:\s*([0-5]\d))?").unwrap(),
            re_numero: Regex::new(r"(?i)\bn°\s*(\d+)\b").unwrap(),
            re_euro: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)\s*€|(-?)€\s*({ip}(?:[,.]\d+)?)"
            ))
            .unwrap(),
            re_dollar: Regex::new(&format!(
                r"(-?)\$\s*({ip}(?:[,.]\d+)?)|(-?{ip}(?:[,.]\d+)?)\s*\$"
            ))
            .unwrap(),
            re_percent: Regex::new(&format!(r"(-?{ip})(?:[,.](\d+))?\s*%")).unwrap(),
            re_ordinal: Regex::new(r"(?i)\b(\d+)(er|re|ère|ere|e|ème|eme)\b").unwrap(),
            re_unit: Regex::new(r"(?i)\b(km/h|m/s)\b").unwrap(),
            re_abbrevs: vec![
                (Regex::new(r"\bM\.").unwrap(), "Monsieur"),
                (Regex::new(r"\bMme\.?").unwrap(), "Madame"),
                (Regex::new(r"\bMlle\.?").unwrap(), "Mademoiselle"),
                (Regex::new(r"\bDr\.").unwrap(), "Docteur"),
                (Regex::new(r"\bProf\.").unwrap(), "Professeur"),
                (Regex::new(r"\bSt\.").unwrap(), "Saint"),
                (Regex::new(r"\bSte\.").unwrap(), "Sainte"),
            ],
            re_init: Regex::new(r"\b([A-Z]{2,5})\b").unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip})(?:[,.](\d+))?")).unwrap(),
        }
    })
}

pub fn normalize_fr(text: &str) -> String {
    let t = fr_tables();
    let s = replace_bounded(
        &t.re_time,
        text,
        |src, start, end| {
            !prev_char(src, start).map_or(false, is_fr_alnum_dot_comma)
                && !next_char(src, end).map_or(false, |c| {
                    c.is_ascii_alphanumeric() || ('\u{00C0}'..='\u{00FF}').contains(&c)
                })
        },
        |c| {
            let hh: i128 = c[1].parse().unwrap_or(0);
            let head = match hh {
                0 => "zéro heure".to_string(),
                1 => "une heure".to_string(),
                _ => format!("{} heures", fr_int_to_words(hh)),
            };
            match c.get(2) {
                None => head,
                Some(m) => {
                    let mm: i128 = m.as_str().parse().unwrap_or(0);
                    if mm == 0 { head } else { format!("{head} {}", fr_int_to_words(mm)) }
                }
            }
        },
    );
    let s = t
        .re_numero
        .replace_all(&s, |c: &Captures| {
            format!("numéro {}", fr_int_to_words(c[1].parse().unwrap_or(0)))
        })
        .into_owned();
    let s = replace_bounded(
        &t.re_euro,
        &s,
        |src, start, _| !prev_char(src, start).map_or(false, is_fr_alnum_or_slash),
        |c| {
            let num = if let Some(m1) = c.get(1) {
                m1.as_str().to_string()
            } else {
                format!("{}{}", &c[2], &c[3])
            };
            fr_currency_to_words(&num, "euro", "euros", "centime", "centimes")
        },
    );
    let s = replace_bounded(
        &t.re_dollar,
        &s,
        |src, start, _| !prev_char(src, start).map_or(false, is_fr_alnum_or_slash),
        |c| {
            let num = if let Some(m2) = c.get(2) {
                format!("{}{}", &c[1], m2.as_str())
            } else {
                c[3].to_string()
            };
            fr_currency_to_words(&num, "dollar", "dollars", "cent", "cents")
        },
    );
    let s = replace_bounded(
        &t.re_percent,
        &s,
        |src, start, _| !prev_char(src, start).map_or(false, is_fr_alnum_or_slash),
        |c| {
            let num = match c.get(2) {
                Some(fp) => format!("{},{}", &c[1], fp.as_str()),
                None => c[1].to_string(),
            };
            format!("{} pour cent", fr_decimal_to_words(&num))
        },
    );
    let s = t
        .re_ordinal
        .replace_all(&s, |c: &Captures| {
            fr_ordinal_to_words(c[1].parse().unwrap_or(0), &c[2])
        })
        .into_owned();
    let s = t
        .re_unit
        .replace_all(&s, |c: &Captures| {
            if c[1].eq_ignore_ascii_case("km/h") {
                "kilomètres par heure".to_string()
            } else {
                "mètres par seconde".to_string()
            }
        })
        .into_owned();
    let mut s = s;
    for (re, repl) in &t.re_abbrevs {
        s = replace_bounded(
            re,
            &s,
            |src, _, end| {
                let rest = &src[end..];
                let trimmed = rest.trim_start();
                rest.len() > trimmed.len()
                    && trimmed.chars().next().map_or(false, |c| {
                        c.is_ascii_uppercase() || ('\u{00C0}'..='\u{00DE}').contains(&c)
                    })
            },
            |_| (*repl).to_string(),
        );
    }
    let s = t
        .re_init
        .replace_all(&s, |c: &Captures| {
            if t.initialisms.contains(&c[1]) {
                spell_out(&c[1])
            } else {
                c[1].to_string()
            }
        })
        .into_owned();
    let s = replace_bounded(
        &t.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, is_fr_alnum_or_slash)
                && !next_char(src, end).map_or(false, is_fr_alnum_or_slash)
        },
        |c| {
            let ip = &c[1];
            if let Some(fp) = c.get(2) {
                return fr_decimal_to_words(&format!("{ip},{}", fp.as_str()));
            }
            let clean = fr_strip_spaces(ip);
            let n: i128 = clean.parse().unwrap_or(0);
            if n.abs() >= 1_000_000_000_000 {
                return clean
                    .bytes()
                    .filter(u8::is_ascii_digit)
                    .map(|b| FR_UNITS[(b - b'0') as usize])
                    .collect::<Vec<_>>()
                    .join(" ");
            }
            fr_int_to_words(n)
        },
    );
    collapse_ws(&s)
}

// ============================================================================
// Mandarin normalizer (exact 1:1 port of normalize_zh)
// ============================================================================

const ZH_DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

pub fn zh_int_to_words(n: i128) -> String {
    if n < 0 {
        return format!("负{}", zh_int_to_words(-n));
    }
    if n < 10 {
        return ZH_DIGITS[n as usize].to_string();
    }
    if n < 20 {
        return if n == 10 {
            "十".to_string()
        } else {
            format!("十{}", ZH_DIGITS[(n - 10) as usize])
        };
    }
    if n < 100 {
        let (q, r) = (n / 10, n % 10);
        return if r == 0 {
            format!("{}十", ZH_DIGITS[q as usize])
        } else {
            format!("{}十{}", ZH_DIGITS[q as usize], ZH_DIGITS[r as usize])
        };
    }
    if n < 1000 {
        let (q, r) = (n / 100, n % 100);
        if r == 0 {
            return format!("{}百", ZH_DIGITS[q as usize]);
        }
        if r < 10 {
            return format!("{}百零{}", ZH_DIGITS[q as usize], ZH_DIGITS[r as usize]);
        }
        if r < 20 {
            let tail = if r > 10 { ZH_DIGITS[(r - 10) as usize].to_string() } else { String::new() };
            return format!("{}百一十{tail}", ZH_DIGITS[q as usize]);
        }
        return format!("{}百{}", ZH_DIGITS[q as usize], zh_int_to_words(r));
    }
    if n < 10_000 {
        let (q, r) = (n / 1000, n % 1000);
        if r == 0 {
            return format!("{}千", ZH_DIGITS[q as usize]);
        }
        if r < 100 {
            return format!("{}千零{}", ZH_DIGITS[q as usize], zh_int_to_words(r));
        }
        return format!("{}千{}", ZH_DIGITS[q as usize], zh_int_to_words(r));
    }
    if n < 100_000_000 {
        let (q, r) = (n / 10_000, n % 10_000);
        let head = format!("{}万", zh_int_to_words(q));
        if r == 0 {
            return head;
        }
        if r < 1000 {
            return format!("{head}零{}", zh_int_to_words(r));
        }
        return format!("{head}{}", zh_int_to_words(r));
    }
    let (q, r) = (n / 100_000_000, n % 100_000_000);
    let head = format!("{}亿", zh_int_to_words(q));
    if r == 0 {
        return head;
    }
    if r < 10_000_000 {
        return format!("{head}零{}", zh_int_to_words(r));
    }
    format!("{head}{}", zh_int_to_words(r))
}

fn zh_decimal(s: &str) -> String {
    let neg = s.starts_with('-');
    let body = s.trim_start_matches(['+', '-']);
    let out = if let Some((ip, fp)) = body.split_once('.') {
        let digs: String = fp
            .bytes()
            .filter(u8::is_ascii_digit)
            .map(|b| ZH_DIGITS[(b - b'0') as usize])
            .collect();
        format!("{}点{digs}", zh_int_to_words(ip.parse().unwrap_or(0)))
    } else {
        zh_int_to_words(body.parse().unwrap_or(0))
    };
    if neg { format!("负{out}") } else { out }
}

pub fn normalize_zh(text: &str) -> String {
    static ZH_RES: OnceLock<(Regex, Regex, Regex, Regex)> = OnceLock::new();
    let (re_yr_range, re_yr, re_pct, re_num) = ZH_RES.get_or_init(|| {
        (
            Regex::new(r"(\d{4})\s*[-–—~]\s*(\d{4})年").unwrap(),
            Regex::new(r"(\d{4})年").unwrap(),
            Regex::new(r"(-?\d+(?:\.\d+)?)\s*%").unwrap(),
            Regex::new(r"(-?\d+(?:\.\d+)?)").unwrap(),
        )
    });
    let digits_str = |s: &str| -> String {
        s.bytes()
            .filter(u8::is_ascii_digit)
            .map(|b| ZH_DIGITS[(b - b'0') as usize])
            .collect()
    };
    let s = re_yr_range
        .replace_all(text, |c: &Captures| {
            format!("{}到{}年", digits_str(&c[1]), digits_str(&c[2]))
        })
        .into_owned();
    let s = re_yr
        .replace_all(&s, |c: &Captures| format!("{}年", digits_str(&c[1])))
        .into_owned();
    let s = re_pct
        .replace_all(&s, |c: &Captures| format!("百分之{}", zh_decimal(&c[1])))
        .into_owned();
    let s = replace_bounded(
        re_num,
        &s,
        |src, start, end| {
            let bad_prev_char = prev_char(src, start)
                .map_or(false, |c| c.is_ascii_alphanumeric() || c == '.');
            let bad_prev_latin_sp = {
                let mut chs = src[..start].chars().rev();
                matches!((chs.next(), chs.next()), (Some(sp), Some(lat)) if sp.is_whitespace() && lat.is_ascii_alphabetic())
            };
            let bad_next_char = next_char(src, end)
                .map_or(false, |c| c.is_ascii_alphanumeric() || c == '.');
            let bad_next_sp_latin = {
                let mut chs = src[end..].chars();
                matches!((chs.next(), chs.next()), (Some(sp), Some(lat)) if sp.is_whitespace() && lat.is_ascii_alphabetic())
            };
            !bad_prev_char && !bad_prev_latin_sp && !bad_next_char && !bad_next_sp_latin
        },
        |c| {
            let raw = &c[1];
            let body = raw.trim_start_matches('-');
            if !raw.contains('.') && ((body.starts_with('0') && body.len() >= 2) || body.len() > 9) {
                let pref = if raw.starts_with('-') { "负" } else { "" };
                format!("{pref}{}", digits_str(body))
            } else {
                zh_decimal(raw)
            }
        },
    );
    collapse_ws(&s)
}

// ============================================================================
// Conservative percent & km/h expansions for ES, DE, IT, PT, RU
// ============================================================================

fn normalize_conservative_percent_units(text: &str, language: &str) -> String {
    static RES: OnceLock<(Regex, Regex, Regex)> = OnceLock::new();
    let (re_kmh, re_ru_kmh, re_pct) = RES.get_or_init(|| {
        (
            Regex::new(r"(?i)\bkm/h\b").unwrap(),
            Regex::new(r"(?i)\b(?:km/h|км/ч)\b").unwrap(),
            Regex::new(r"(\d+(?:[,.]\d+)?)\s*%").unwrap(),
        )
    });
    let s = match language {
        "es" => {
            let a = re_kmh.replace_all(text, "kilómetros por hora");
            re_pct.replace_all(&a, "$1 por ciento").into_owned()
        }
        "de" => {
            let a = re_kmh.replace_all(text, "Kilometer pro Stunde");
            re_pct.replace_all(&a, "$1 Prozent").into_owned()
        }
        "it" => {
            let a = re_kmh.replace_all(text, "chilometri all'ora");
            re_pct.replace_all(&a, "$1 per cento").into_owned()
        }
        "pt" => {
            let a = re_kmh.replace_all(text, "quilômetros por hora");
            re_pct.replace_all(&a, "$1 por cento").into_owned()
        }
        "ru" => re_ru_kmh.replace_all(text, "километров в час").into_owned(),
        _ => text.to_string(),
    };
    collapse_ws(&s)
}

// ============================================================================
// Public entry point: 1:1 match with Python `normalize_text`
// ============================================================================

pub fn normalize_text<F>(
    text: &str,
    language: &str,
    en_is_known: F,
    variety: Option<&str>,
    preserve_overrides: bool,
) -> String
where
    F: Fn(&str) -> bool,
{
    static STASH_RES: OnceLock<(Regex, Regex, Regex)> = OnceLock::new();
    let (re_reserved, re_en_fr_ov, re_cjk_ov) = STASH_RES.get_or_init(|| {
        (
            Regex::new(r"<(?:\||zh:|ja:|ko:|yue:|en:|fr:)[^>\s]{1,32}>").unwrap(),
            Regex::new(r"\[[^\[\]]+\]\(/[^/]+/\)").unwrap(),
            Regex::new(r"\[(?:[a-züê:]+[1-6]|[ぁ-ゖァ-ヺー]+)\]").unwrap(),
        )
    });

    let mut s = clean_text(text, language);
    if s.is_empty() {
        return s;
    }

    // Stash reserved tags & inline overrides behind PUA sentinels
    let mut saved: Vec<(String, String)> = Vec::new();
    let stash = |re: &Regex, input: &str, saved: &mut Vec<(String, String)>| -> String {
        re.replace_all(input, |c: &Captures| {
            let idx = saved.len();
            let mut tag = String::with_capacity(6);
            tag.push('\u{E000}');
            for shift in [12u32, 8, 4, 0] {
                let nib = ((idx >> shift) & 0xF) as u32;
                tag.push(char::from_u32(0xE010 + nib).unwrap());
            }
            tag.push('\u{E001}');
            saved.push((tag.clone(), c[0].to_string()));
            tag
        })
        .into_owned()
    };

    if s.contains('<') {
        s = stash(re_reserved, &s, &mut saved);
    }
    if preserve_overrides {
        let pat = if matches!(language, "en" | "fr") {
            re_en_fr_ov
        } else {
            re_cjk_ov
        };
        s = stash(pat, &s, &mut saved);
    }

    s = match language {
        "en" => normalize_en(&s, en_is_known, variety),
        "fr" => normalize_fr(&s),
        "zh" => normalize_zh(&s),
        "es" | "de" | "it" | "pt" | "ru" => normalize_conservative_percent_units(&s, language),
        _ => s,
    };

    for (tag, orig) in saved {
        s = s.replace(&tag, &orig);
    }
    s
}
