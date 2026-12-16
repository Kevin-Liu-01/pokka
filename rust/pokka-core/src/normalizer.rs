//! Shared multilingual text normalizer (NORMALIZER_VERSION = "5.0.2").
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
    c.is_ascii_alphanumeric() || c == '.' || c == ',' || ('\u{00C0}'..='\u{00FF}').contains(&c)
}

// Unicode decimal digits occur in consecutive groups of ten. Convert them
// only for rules that interpret numbers, leaving other scripts untouched.
fn ascii_decimal(c: char) -> char {
    use unicode_general_category::{get_general_category, GeneralCategory::DecimalNumber};
    if c.is_ascii() || get_general_category(c) != DecimalNumber {
        return c;
    }
    let mut first = c as u32;
    while char::from_u32(first - 1).is_some_and(|prev| get_general_category(prev) == DecimalNumber)
    {
        first -= 1;
    }
    char::from_digit((c as u32 - first) % 10, 10).unwrap()
}

pub fn clean_text(text: &str, language: &str) -> String {
    let keep_joiners = matches!(language, "fa" | "ur" | "ar" | "hi" | "bn" | "th");
    let latin_apos = matches!(
        language,
        "en" | "fr" | "es" | "de" | "it" | "pt" | "nl" | "cs" | "pl" | "sv" | "tr" | "id" | "vi"
    );
    let nfc: String = text.nfc().collect();
    static EMOJI: OnceLock<Regex> = OnceLock::new();
    let emoji = EMOJI.get_or_init(|| Regex::new(concat!(
        r"\p{Extended_Pictographic}[\u{fe0e}\u{fe0f}\p{Emoji_Modifier}]*(?:\u{200d}\p{Extended_Pictographic}[\u{fe0e}\u{fe0f}\p{Emoji_Modifier}]*)+|",
        r"[#*0-9]\u{fe0f}?\u{20e3}|[\p{Extended_Pictographic}\p{Regional_Indicator}\p{Emoji_Modifier}\u{2700}-\u{27bf}\u{fe0e}\u{fe0f}\u{0640}]"
    )).unwrap());
    let nfc = emoji.replace_all(&nfc, "");
    let mut step1 = String::with_capacity(nfc.len());
    for ch in nfc.chars() {
        if ch.is_control()
            || unicode_general_category::get_general_category(ch)
                == unicode_general_category::GeneralCategory::Format
        {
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
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const EN_TENS: &[&str] = &[
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const EN_SCALES: &[&str] = &["", "thousand", "million", "billion", "trillion"];

pub fn en_int_to_words(n: i128, neg_word: &str) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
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
            format!(
                "{} hundred {}",
                EN_ONES[q as usize],
                en_int_to_words(r, neg_word)
            )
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
    if year < 0 {
        return en_int_to_words(year, "negative");
    }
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

pub fn en_digits_to_words(s: &str) -> String {
    s.bytes()
        .filter(u8::is_ascii_digit)
        .map(|b| EN_ONES[(b - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn en_unit_code_digits_to_words(digits: &str) -> String {
    if digits.len() >= 2 && digits.starts_with('0') {
        return digits
            .bytes()
            .filter(u8::is_ascii_digit)
            .map(|b| {
                if b == b'0' {
                    "oh"
                } else {
                    EN_ONES[(b - b'0') as usize]
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
    }
    let n = digits.parse::<i128>().unwrap_or(0);
    if digits.len() <= 2 {
        return en_int_to_words(n, "negative");
    }
    let (hi, lo) = (n / 100, n % 100);
    let hi_words = if digits.len() == 3 {
        EN_ONES[hi as usize].to_string()
    } else if lo == 0 && hi % 10 == 0 {
        return format!("{} thousand", EN_ONES[(hi / 10) as usize]);
    } else {
        en_int_to_words(hi, "negative")
    };
    if lo == 0 {
        format!("{hi_words} hundred")
    } else if lo < 10 {
        format!("{hi_words} oh {}", EN_ONES[lo as usize])
    } else {
        format!("{hi_words} {}", en_int_to_words(lo, "negative"))
    }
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
    re_day_range: Regex,
    re_month_range: Regex,
    re_month_abbrev: Regex,
    re_day_abbrev: Regex,
    re_month_day_ord: Regex,
    re_ordinal: Regex,
    re_decade: Regex,
    re_num_unit: Regex,
    re_unit_compound: Regex,
    re_alnum: Regex,
    re_unit_code_ctx: Regex,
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
            re_day_range: Regex::new(
                r"\b(Mon|Tues?|Wed|Thurs?|Thu|Fri|Sat|Sun)\.?\s*[-–—]\s*(Mon|Tues?|Wed|Thurs?|Thu|Fri|Sat|Sun)(\.?)"
            ).unwrap(),
            re_month_range: Regex::new(
                r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?\s*[-–—]\s*(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)(\.?)"
            ).unwrap(),
            re_month_abbrev: Regex::new(r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)(\.?)").unwrap(),
            re_day_abbrev: Regex::new(r"\b(Mon|Tues?|Wed|Thurs?|Thu|Fri|Sat|Sun)(\.?)").unwrap(),
            re_month_day_ord: Regex::new(
                r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+([1-9]|[12]\d|3[01])\b"
            ).unwrap(),
            re_ordinal: Regex::new(r"(?i)\b(\d+)(st|nd|rd|th)\b").unwrap(),
            re_decade: Regex::new(r"\b(1[5-9]\d0|20[0-2]0)s\b").unwrap(),
            re_num_unit: Regex::new(
                r"([+-]?\d{1,3}(?:,\d{3})+|[+-]?\d+(?:\.\d+)?)\s*(km/h|m/s|mph|kph|°C|°F|°|kHz|MHz|GHz|Hz|KB|MB|GB|TB|kW|MW|GW|dB|km|cm|mm|kg|mg|ml|ms)"
            ).unwrap(),
            re_unit_compound: Regex::new(r"(?i)\b(km/h|kph|mph|m/s|ft/s|mi/h|g/cm3|kg/m3)\b").unwrap(),
            re_alnum: Regex::new(r"\b(Q[1-4]|F1|MP3|MP4|CO2|H2O|B2B|B2C|3D|4K|5G|4G|3G|2D|8K|FP16|FP32|BF16|INT8)\b").unwrap(),
            re_unit_code_ctx: Regex::new(
                r"\b((?i:Suites?|Ste\.?|Apt\.?|Apartments?|Rooms?|Rm\.?|Units?|Gates?|Buildings?|Bldg\.?|Floors?|Fl\.?|Terminals?|Concourses?|Sections?|Sec\.?|Lots?|Box(?:es)?|Numbers?|Flights?|Rows?|Seats?|Aisles?|Bays?|Docks?|Piers?|Tracks?|Platforms?|Cabins?|Wards?|Halls?|Wings?|Blocks?|Towers?|Levels?|Lockers?|Desks?|Exits?|Routes?|Spaces?|Stalls?|Zones?|Doors?))\s+(?:(\d{1,4})([A-Z])|([A-Z])(\d{1,4}))"
            ).unwrap(),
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

fn expand_en_month(abbr: &str) -> &'static str {
    match abbr {
        "Jan" => "January",
        "Feb" => "February",
        "Mar" => "March",
        "Apr" => "April",
        "May" => "May",
        "Jun" => "June",
        "Jul" => "July",
        "Aug" => "August",
        "Sep" | "Sept" => "September",
        "Oct" => "October",
        "Nov" => "November",
        "Dec" => "December",
        _ => "",
    }
}

fn expand_en_day(abbr: &str) -> &'static str {
    match abbr {
        "Mon" => "Monday",
        "Tue" | "Tues" => "Tuesday",
        "Wed" => "Wednesday",
        "Thu" | "Thur" | "Thurs" => "Thursday",
        "Fri" => "Friday",
        "Sat" => "Saturday",
        "Sun" => "Sunday",
        _ => "",
    }
}

fn en_full_month_prefix(s: &str) -> bool {
    const MONTHS: &[&str] = &[
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    MONTHS.iter().any(|m| {
        s.strip_prefix(m)
            .is_some_and(|rest| !rest.chars().next().is_some_and(|c| c.is_ascii_alphanumeric()))
    })
}

fn followed_by_day_or_year(rest: &str) -> bool {
    let trimmed = rest.trim_start();
    if rest.len() == trimmed.len() {
        return false;
    }
    let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len == 0 {
        return false;
    }
    let num_str = &trimmed[..digits_len];
    let after = &trimmed[digits_len..];
    if after.starts_with('.')
        && after
            .as_bytes()
            .get(1)
            .is_some_and(|b| b.is_ascii_digit())
    {
        return false;
    }
    if after.starts_with(['%', ':', '/']) {
        return false;
    }
    if digits_len <= 2 {
        let valid_ord = after.is_empty()
            || !after.as_bytes()[0].is_ascii_alphanumeric()
            || ["st", "nd", "rd", "th"].iter().any(|suf| {
                after.len() >= 2
                    && after[..2].eq_ignore_ascii_case(suf)
                    && !after
                        .as_bytes()
                        .get(2)
                        .is_some_and(|b| b.is_ascii_alphanumeric())
            });
        return valid_ord && num_str.parse::<u32>().is_ok_and(|d| (1..=31).contains(&d));
    }
    if digits_len == 4 {
        let boundary = after.is_empty() || !after.as_bytes()[0].is_ascii_alphanumeric();
        return boundary && num_str.parse::<u32>().is_ok_and(|y| (1500..=2099).contains(&y));
    }
    false
}

fn preceded_by_day_num(prefix: &str) -> bool {
    let mut s = prefix.trim_end();
    if s.len() == prefix.len() {
        return false;
    }
    if let Some(before_of) = s.strip_suffix("of").or_else(|| s.strip_suffix("OF")) {
        if before_of
            .chars()
            .next_back()
            .is_some_and(|c| c.is_whitespace())
        {
            s = before_of.trim_end();
        }
    }
    for suf in ["st", "nd", "rd", "th", "ST", "ND", "RD", "TH"] {
        if let Some(stem) = s.strip_suffix(suf) {
            if stem.as_bytes().last().is_some_and(|b| b.is_ascii_digit()) {
                s = stem;
                break;
            }
        }
    }
    let bytes = s.as_bytes();
    let mut i = bytes.len();
    while i > 0 && bytes[i - 1].is_ascii_digit() {
        i -= 1;
    }
    let digits = &s[i..];
    if digits.is_empty() || digits.len() > 2 {
        return false;
    }
    if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'/' || bytes[i - 1] == b'.') {
        return false;
    }
    digits.parse::<u32>().is_ok_and(|d| (1..=31).contains(&d))
}

fn preceded_by_word_in(prefix: &str, words: &[&str]) -> bool {
    let trimmed = prefix.trim_end();
    if trimmed.len() == prefix.len() {
        return false;
    }
    let bytes = trimmed.as_bytes();
    let mut i = bytes.len();
    while i > 0 && bytes[i - 1].is_ascii_alphabetic() {
        i -= 1;
    }
    if i > 0 && bytes[i - 1].is_ascii_alphanumeric() {
        return false;
    }
    let w = &trimmed[i..];
    words.iter().any(|cand| w.eq_ignore_ascii_case(cand))
}

fn keep_sentence_period(has_dot: bool, rest: &str) -> bool {
    if !has_dot {
        return false;
    }
    let trimmed = rest.trim_start();
    if trimmed.is_empty() {
        return true;
    }
    if rest.len() > trimmed.len() {
        if let Some(ch) = trimmed.chars().next() {
            if ch.is_ascii_uppercase() && !en_full_month_prefix(trimmed) {
                return true;
            }
        }
    }
    false
}

fn followed_by_at_time(rest: &str) -> bool {
    let trimmed = rest.trim_start();
    if trimmed.len() == rest.len() {
        return false;
    }
    let Some(after_at) = trimmed.strip_prefix("at").or_else(|| trimmed.strip_prefix("At")) else {
        return false;
    };
    let after_sp = after_at.trim_start();
    if after_sp.len() == after_at.len() {
        return false;
    }
    if after_sp.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
        return true;
    }
    const TIME_WORDS: &[&str] = &[
        "noon", "midnight", "one", "two", "three", "four", "five", "six", "seven", "eight",
        "nine", "ten", "eleven", "twelve",
    ];
    let w_len = after_sp.bytes().take_while(|b| b.is_ascii_alphabetic()).count();
    let w = &after_sp[..w_len];
    TIME_WORDS.iter().any(|tw| w.eq_ignore_ascii_case(tw))
}

fn expand_en_calendar_abbrevs(input: &str, t: &EnTables) -> String {
    // Pass A: Day & month ranges (Mon-Fri, Jan–Mar, Oct. - Dec.)
    let s = replace_bounded(
        &t.re_day_range,
        input,
        |src, start, end| {
            !prev_char(src, start).map_or(false, is_ascii_alnum_or_slash)
                && !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric())
        },
        |c| {
            let has_dot = !c[3].is_empty();
            let rest = &input[c.get(0).unwrap().end()..];
            let dot = if keep_sentence_period(has_dot, rest) { "." } else { "" };
            format!("{} through {}{dot}", expand_en_day(&c[1]), expand_en_day(&c[2]))
        },
    );
    let s = replace_bounded(
        &t.re_month_range,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, is_ascii_alnum_or_slash)
                && !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric())
        },
        |c| {
            let has_dot = !c[3].is_empty();
            let rest = &s[c.get(0).unwrap().end()..];
            let dot = if keep_sentence_period(has_dot, rest) { "." } else { "" };
            format!(
                "{} through {}{dot}",
                expand_en_month(&c[1]),
                expand_en_month(&c[2])
            )
        },
    );

    // Pass B: Context-gated month abbreviations (Oct 14, Oct. 14, 15 Oct 2026, in Oct.)
    const MONTH_PREPS: &[&str] = &[
        "in", "by", "on", "of", "from", "since", "until", "before", "after", "during", "through",
        "for",
    ];
    let s = replace_bounded(
        &t.re_month_abbrev,
        &s,
        |src, start, end| {
            if prev_char(src, start).map_or(false, is_ascii_alnum_or_slash)
                || next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric())
            {
                return false;
            }
            let matched = &src[start..end];
            let has_dot = matched.ends_with('.');
            let abbr = matched.trim_end_matches('.');
            let prefix = &src[..start];
            let rest = &src[end..];
            if followed_by_day_or_year(rest) || preceded_by_day_num(prefix) {
                return true;
            }
            if has_dot {
                if matches!(abbr, "Jan" | "Jun" | "Mar") {
                    return preceded_by_word_in(prefix, MONTH_PREPS);
                }
                return true;
            }
            false
        },
        |c| {
            let full = expand_en_month(&c[1]);
            let has_dot = !c[2].is_empty();
            let rest = &s[c.get(0).unwrap().end()..];
            if keep_sentence_period(has_dot, rest) {
                format!("{full}.")
            } else {
                full.to_string()
            }
        },
    );

    // Pass C: Context-gated day abbreviations (Mon, October 14; Mon at 3pm; on Fri; Tue.)
    const DAY_PREPS: &[&str] = &[
        "on", "every", "next", "last", "this", "by", "until", "before", "after",
    ];
    let s = replace_bounded(
        &t.re_day_abbrev,
        &s,
        |src, start, end| {
            if prev_char(src, start).map_or(false, is_ascii_alnum_or_slash)
                || next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric())
            {
                return false;
            }
            let matched = &src[start..end];
            let has_dot = matched.ends_with('.');
            let abbr = matched.trim_end_matches('.');
            let prefix = &src[..start];
            let rest = &src[end..];
            let after_comma = rest.strip_prefix(',').unwrap_or(rest);
            let after_sep = after_comma.trim_start();
            let has_sep = after_sep.len() < after_comma.len();
            if has_sep && en_full_month_prefix(after_sep) {
                return true;
            }
            if rest.starts_with(',') && followed_by_day_or_year(after_comma) {
                return true;
            }
            if followed_by_at_time(rest) {
                return true;
            }
            if has_dot && matches!(abbr, "Mon" | "Tue" | "Tues" | "Thu" | "Thur" | "Thurs" | "Fri")
            {
                return true;
            }
            preceded_by_word_in(prefix, DAY_PREPS)
        },
        |c| {
            let full = expand_en_day(&c[1]);
            let has_dot = !c[2].is_empty();
            let rest = &s[c.get(0).unwrap().end()..];
            if keep_sentence_period(has_dot, rest) {
                format!("{full}.")
            } else {
                full.to_string()
            }
        },
    );

    // Pass D: <Month> <1..=31> -> <Month> <ordinal> (October 14, 2026 -> October fourteenth, 2026)
    replace_bounded(
        &t.re_month_day_ord,
        &s,
        |src, _, end| {
            let rest = &src[end..];
            if rest
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '%' | ':' | '/' | '°'))
            {
                return false;
            }
            if rest.starts_with('.')
                && rest
                    .as_bytes()
                    .get(1)
                    .is_some_and(|b| b.is_ascii_digit())
            {
                return false;
            }
            true
        },
        |c| {
            let day: i128 = c[2].parse().unwrap_or(1);
            format!("{} {}", &c[1], en_ordinal_to_words(day))
        },
    )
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
                if ampm.is_none() {
                    format!("{hw} o'clock")
                } else {
                    hw
                }
            } else if mm < 10 {
                format!("{hw} oh {}", EN_ONES[mm as usize])
            } else {
                format!("{hw} {}", en_int_to_words(mm, "negative"))
            };
            if let Some(ap) = ampm {
                let suf = if ap.to_ascii_lowercase().starts_with('a') {
                    "A M"
                } else {
                    "P M"
                };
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
            let suf = if c[2].to_ascii_lowercase().starts_with('a') {
                "A M"
            } else {
                "P M"
            };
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

    // 4.5. Contextual month/day abbreviations and date day ordinals
    let s = expand_en_calendar_abbrevs(&s, t);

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
            let label = if (val_f.abs() - 1.0).abs() < 1e-9 {
                sing
            } else {
                plur
            };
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
                        && trimmed
                            .chars()
                            .next()
                            .map_or(false, |c| c.is_ascii_uppercase())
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
    let s = replace_bounded(
        &t.re_unit_code_ctx,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, is_ascii_alnum_or_slash)
                && !next_char(src, end).map_or(false, is_ascii_alnum_or_slash)
        },
        |c| {
            let label = &c[1];
            if let (Some(digits), Some(letter)) = (c.get(2), c.get(3)) {
                format!(
                    "{label} {} {}",
                    en_unit_code_digits_to_words(digits.as_str()),
                    letter.as_str()
                )
            } else {
                let letter = c.get(4).unwrap().as_str();
                let digits = c.get(5).unwrap().as_str();
                format!(
                    "{label} {letter} {}",
                    en_unit_code_digits_to_words(digits)
                )
            }
        },
    );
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
            if !w
                .chars()
                .any(|ch| matches!(ch, 'A' | 'E' | 'I' | 'O' | 'U' | 'Y'))
            {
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
            if !int_part.contains(',') && !int_part.starts_with(['-', '+']) && int_part.len() == 4 {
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
    "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze",
    "douze", "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf",
];
const FR_TENS: &[&str] = &[
    "",
    "dix",
    "vingt",
    "trente",
    "quarante",
    "cinquante",
    "soixante",
];

pub fn fr_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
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
        return if r == 0 {
            head
        } else {
            format!("{head} {}", fr_int_to_words(r))
        };
    }
    if n < 1_000_000 {
        let (q, r) = (n / 1000, n % 1000);
        let head = if q == 1 {
            "mille".to_string()
        } else {
            format!("{} mille", fr_int_to_words(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", fr_int_to_words(r))
        };
    }
    if n < 1_000_000_000 {
        let (q, r) = (n / 1_000_000, n % 1_000_000);
        let head = if q == 1 {
            "un million".to_string()
        } else {
            format!("{} millions", fr_int_to_words(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", fr_int_to_words(r))
        };
    }
    let (q, r) = (n / 1_000_000_000, n % 1_000_000_000);
    let head = if q == 1 {
        "un milliard".to_string()
    } else {
        format!("{} milliards", fr_int_to_words(q))
    };
    if r == 0 {
        head
    } else {
        format!("{head} {}", fr_int_to_words(r))
    }
}

pub fn fr_ordinal_to_words(n: i128, suffix: &str) -> String {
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

pub fn fr_decimal_to_words(num_s: &str) -> String {
    let neg = num_s.starts_with('-');
    let s = fr_strip_spaces(num_s.trim_start_matches(['+', '-']));
    let sep = if s.contains(',') {
        Some(',')
    } else if s.contains('.') {
        Some('.')
    } else {
        None
    };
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
    if neg {
        format!("moins {val}")
    } else {
        val
    }
}

fn fr_currency_to_words(num_s: &str, sing: &str, plur: &str, sub_s: &str, sub_p: &str) -> String {
    let neg = num_s.starts_with('-');
    let prefix = if neg { "moins " } else { "" };
    let s = fr_strip_spaces(num_s.trim_start_matches(['+', '-']));
    let sep = if s.contains(',') {
        Some(',')
    } else if s.contains('.') {
        Some('.')
    } else {
        None
    };
    if let Some(sep_c) = sep {
        let (ip, fp) = s.split_once(sep_c).unwrap();
        let n_int: i128 = if ip.is_empty() {
            0
        } else {
            ip.parse().unwrap_or(0)
        };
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
                    if mm == 0 {
                        head
                    } else {
                        format!("{head} {}", fr_int_to_words(mm))
                    }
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
            !prev_char(src, start).is_some_and(is_fr_alnum_or_slash)
                && (!next_char(src, end).is_some_and(is_fr_alnum_or_slash)
                    || src[start..end].contains(['.', ',']))
        },
        |c| {
            let ip = &c[1];
            if let Some(fp) = c.get(2) {
                // The original optional decimal group backtracks before an
                // attached unit. Keep the fractional suffix literal in that case.
                if next_char(&s, fp.end()).is_some_and(is_fr_alnum_or_slash) {
                    let number = fr_int_to_words(fr_strip_spaces(ip).parse().unwrap_or(0));
                    return format!("{number}{}", &c[0][ip.len()..]);
                }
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
// Mandarin & Cantonese normalizers (zh / yue)
// ============================================================================

const ZH_DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

fn cjk_int_to_words(n: i128, is_yue: bool) -> String {
    let neg_ch = if is_yue { "負" } else { "负" };
    let wan_ch = if is_yue { "萬" } else { "万" };
    let yi_ch = if is_yue { "億" } else { "亿" };
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("{neg_ch}{}", cjk_int_to_words(-n, is_yue));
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
            let tail = if r > 10 {
                ZH_DIGITS[(r - 10) as usize].to_string()
            } else {
                String::new()
            };
            return format!("{}百一十{tail}", ZH_DIGITS[q as usize]);
        }
        return format!("{}百{}", ZH_DIGITS[q as usize], cjk_int_to_words(r, is_yue));
    }
    if n < 10_000 {
        let (q, r) = (n / 1000, n % 1000);
        if r == 0 {
            return format!("{}千", ZH_DIGITS[q as usize]);
        }
        if r < 100 {
            return format!("{}千零{}", ZH_DIGITS[q as usize], cjk_int_to_words(r, is_yue));
        }
        return format!("{}千{}", ZH_DIGITS[q as usize], cjk_int_to_words(r, is_yue));
    }
    if n < 100_000_000 {
        let (q, r) = (n / 10_000, n % 10_000);
        let head = format!("{}{wan_ch}", cjk_int_to_words(q, is_yue));
        if r == 0 {
            return head;
        }
        if r < 1000 {
            return format!("{head}零{}", cjk_int_to_words(r, is_yue));
        }
        return format!("{head}{}", cjk_int_to_words(r, is_yue));
    }
    let (q, r) = (n / 100_000_000, n % 100_000_000);
    let head = format!("{}{yi_ch}", cjk_int_to_words(q, is_yue));
    if r == 0 {
        return head;
    }
    if r < 10_000_000 {
        return format!("{head}零{}", cjk_int_to_words(r, is_yue));
    }
    format!("{head}{}", cjk_int_to_words(r, is_yue))
}

pub fn zh_int_to_words(n: i128) -> String {
    cjk_int_to_words(n, false)
}

fn cjk_decimal(s: &str, is_yue: bool) -> String {
    let clean = s.replace(',', "");
    let neg = clean.starts_with('-');
    let body = clean.trim_start_matches(['+', '-']);
    let neg_ch = if is_yue { "負" } else { "负" };
    let dot_ch = if is_yue { "點" } else { "点" };
    let out = if let Some((ip, fp)) = body.split_once('.') {
        let digs: String = fp
            .bytes()
            .filter(u8::is_ascii_digit)
            .map(|b| ZH_DIGITS[(b - b'0') as usize])
            .collect();
        format!("{}{dot_ch}{digs}", cjk_int_to_words(ip.parse().unwrap_or(0), is_yue))
    } else {
        cjk_int_to_words(body.parse().unwrap_or(0), is_yue)
    };
    if neg {
        format!("{neg_ch}{out}")
    } else {
        out
    }
}

fn cjk_num_boundary_ok(src: &str, start: usize, end: usize) -> bool {
    let bad_prev_char =
        prev_char(src, start).map_or(false, |c| c.is_ascii_alphanumeric() || c == '.');
    let bad_prev_latin_sp = {
        let mut chs = src[..start].chars().rev();
        matches!((chs.next(), chs.next()), (Some(sp), Some(lat)) if sp.is_whitespace() && lat.is_ascii_alphabetic())
    };
    let bad_next_char =
        next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric() || c == '.');
    let bad_next_sp_latin = {
        let mut chs = src[end..].chars();
        matches!((chs.next(), chs.next()), (Some(sp), Some(lat)) if sp.is_whitespace() && lat.is_ascii_alphabetic())
    };
    !bad_prev_char && !bad_prev_latin_sp && !bad_next_char && !bad_next_sp_latin
}

struct CjkRes {
    yr_range: Regex,
    iso_date: Regex,
    yr: Regex,
    time_hms: Regex,
    time_hm: Regex,
    temp: Regex,
    currency: Regex,
    unit: Regex,
    pct_range: Regex,
    pct: Regex,
    frac: Regex,
    num_range: Regex,
    two_clf: Regex,
    num: Regex,
    yue_d: Regex,
}

fn cjk_res() -> &'static CjkRes {
    static RES: OnceLock<CjkRes> = OnceLock::new();
    RES.get_or_init(|| CjkRes {
        yr_range: Regex::new(r"(\d{4})\s*[-–—~]\s*(\d{4})年").unwrap(),
        iso_date: Regex::new(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})").unwrap(),
        yr: Regex::new(r"(\d{4})年").unwrap(),
        time_hms: Regex::new(r"(\d{1,2}):(\d{2}):(\d{2})").unwrap(),
        time_hm: Regex::new(r"(\d{1,2}):(\d{2})").unwrap(),
        temp: Regex::new(r"(-?\d+(?:\.\d+)?)\s*(°C|℃|°F|℉)").unwrap(),
        currency: Regex::new(r"(HK\$|US\$|¥|￥|\$)(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)").unwrap(),
        unit: Regex::new(r"(-?\d+(?:\.\d+)?)\s*(km/h|km|kg|mg|ml|cm|mm)").unwrap(),
        pct_range: Regex::new(r"(-?\d+(?:\.\d+)?)\s*%\s*[-–—~]\s*(-?\d+(?:\.\d+)?)\s*%").unwrap(),
        pct: Regex::new(r"(-?\d+(?:\.\d+)?)\s*%").unwrap(),
        frac: Regex::new(r"(\d+)/(\d+)").unwrap(),
        num_range: Regex::new(r"(\d+(?:\.\d+)?)\s*[-–—~]\s*(\d+(?:\.\d+)?)").unwrap(),
        two_clf: Regex::new(r"2(个|個|位|名|家|间|間|件|本|张|張|条|條|只|隻|辆|輛|台|臺|部|架|座|栋|棟|棵|朵|杯|瓶|碗|盘|盤|盒|包|袋|箱|块|塊|片|段|次|遍|回|趟|场|場|顿|頓|天|周|週|岁|歲|年|倍|种|種|类|類|项|項|点|點|小时|小時|分钟|分鐘|公里|米|厘米|公斤|斤|克|元|蚊|美元|港元|万|萬|亿|億|千|百)").unwrap(),
        num: Regex::new(r"(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)").unwrap(),
        yue_d: Regex::new(r"([多快好少大細早遲平貴靚近遠高矮長短新舊有呢嗰果邊乜仲慢靜輕重甜淡醒叻])[dD]").unwrap(),
    })
}

fn normalize_cjk_chinese(text: &str, is_yue: bool) -> String {
    let re = cjk_res();
    let dot_ch = if is_yue { "點" } else { "点" };
    let two_ch = if is_yue { "兩" } else { "两" };
    let neg_ch = if is_yue { "負" } else { "负" };
    let digits_str = |s: &str| -> String {
        s.bytes()
            .filter(u8::is_ascii_digit)
            .map(|b| ZH_DIGITS[(b - b'0') as usize])
            .collect()
    };

    // 1. Year ranges & ISO dates & 4-digit years
    let s = re
        .yr_range
        .replace_all(text, |c: &Captures| {
            format!("{}到{}年", digits_str(&c[1]), digits_str(&c[2]))
        })
        .into_owned();
    let s = replace_bounded(
        &re.iso_date,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, |c| c.is_ascii_alphanumeric() || c == '/' || c == '-')
                && !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric() || c == '/' || c == '-')
        },
        |c| {
            let mo: u32 = c[2].parse().unwrap_or(0);
            let dy: u32 = c[3].parse().unwrap_or(0);
            if (1..=12).contains(&mo) && (1..=31).contains(&dy) {
                format!(
                    "{}年{}月{}日",
                    digits_str(&c[1]),
                    cjk_int_to_words(mo as i128, is_yue),
                    cjk_int_to_words(dy as i128, is_yue)
                )
            } else {
                c[0].to_string()
            }
        },
    );
    let s = re
        .yr
        .replace_all(&s, |c: &Captures| format!("{}年", digits_str(&c[1])))
        .into_owned();

    // 2. Clock times (HH:MM:SS and HH:MM)
    let s = replace_bounded(
        &re.time_hms,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, |c| c.is_ascii_alphanumeric() || c == ':')
                && !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric() || c == ':')
        },
        |c| {
            let hh: i128 = c[1].parse().unwrap_or(99);
            let mm: i128 = c[2].parse().unwrap_or(99);
            let ss: i128 = c[3].parse().unwrap_or(99);
            if (0..=23).contains(&hh) && (0..=59).contains(&mm) && (0..=59).contains(&ss) {
                let mm_s = if mm > 0 && mm < 10 {
                    format!("零{}", cjk_int_to_words(mm, is_yue))
                } else {
                    cjk_int_to_words(mm, is_yue)
                };
                let ss_s = if ss > 0 && ss < 10 {
                    format!("零{}", cjk_int_to_words(ss, is_yue))
                } else {
                    cjk_int_to_words(ss, is_yue)
                };
                format!("{}{dot_ch}{mm_s}分{ss_s}秒", cjk_int_to_words(hh, is_yue))
            } else {
                c[0].to_string()
            }
        },
    );
    let s = replace_bounded(
        &re.time_hm,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, |c| c.is_ascii_alphanumeric() || c == ':')
                && !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric() || c == ':')
        },
        |c| {
            let hh: i128 = c[1].parse().unwrap_or(99);
            let mm: i128 = c[2].parse().unwrap_or(99);
            if (0..=23).contains(&hh) && (0..=59).contains(&mm) {
                let h_w = if hh == 2 {
                    two_ch.to_string()
                } else {
                    cjk_int_to_words(hh, is_yue)
                };
                if mm == 0 {
                    format!("{h_w}{dot_ch}整")
                } else if mm < 10 {
                    format!("{h_w}{dot_ch}零{}分", cjk_int_to_words(mm, is_yue))
                } else {
                    format!("{h_w}{dot_ch}{}分", cjk_int_to_words(mm, is_yue))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    // 3. Temperatures (-5°C / 25℃ / 72°F)
    let s = re
        .temp
        .replace_all(&s, |c: &Captures| {
            let raw = &c[1];
            let unit = match &c[2] {
                "°C" | "℃" => if is_yue { "攝氏度" } else { "摄氏度" },
                _ => if is_yue { "華氏度" } else { "华氏度" },
            };
            if let Some(pos) = raw.strip_prefix('-') {
                format!("零下{}{unit}", cjk_decimal(pos, is_yue))
            } else {
                format!("{}{unit}", cjk_decimal(raw, is_yue))
            }
        })
        .into_owned();

    // 4. Currency (HK$, US$, $, ¥, ￥)
    let s = replace_bounded(
        &re.currency,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, |c| c.is_ascii_alphanumeric())
                && !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric())
        },
        |c| {
            let unit = match &c[1] {
                "HK$" => "港元",
                "US$" | "$" => "美元",
                _ => "元",
            };
            format!("{}{unit}", cjk_decimal(&c[2], is_yue))
        },
    );

    // 5. Common metric units attached to numbers (before Latin guard skips them)
    let s = replace_bounded(
        &re.unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, |c| c.is_ascii_alphanumeric() || c == '.')
                && !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric())
        },
        |c| {
            let u = match &c[2] {
                "km/h" => if is_yue { "公里每小時" } else { "公里每小时" },
                "km" => "公里",
                "kg" => "公斤",
                "mg" => "毫克",
                "ml" => "毫升",
                "cm" => "厘米",
                "mm" => "毫米",
                other => other,
            };
            format!("{}{u}", cjk_decimal(&c[1], is_yue))
        },
    );

    // 6. Percentage ranges & percentages
    let s = re
        .pct_range
        .replace_all(&s, |c: &Captures| {
            format!(
                "百分之{}到百分之{}",
                cjk_decimal(&c[1], is_yue),
                cjk_decimal(&c[2], is_yue)
            )
        })
        .into_owned();
    let s = re
        .pct
        .replace_all(&s, |c: &Captures| {
            let raw = &c[1];
            if let Some(pos) = raw.strip_prefix('-') {
                format!("{neg_ch}百分之{}", cjk_decimal(pos, is_yue))
            } else {
                format!("百分之{}", cjk_decimal(raw, is_yue))
            }
        })
        .into_owned();

    // 7. Fractions (a/b -> b分之a)
    let s = replace_bounded(
        &re.frac,
        &s,
        |src, start, end| {
            !prev_char(src, start).map_or(false, |c| c.is_ascii_alphanumeric() || c == '/' || c == '.')
                && !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric() || c == '/' || c == '.')
        },
        |c| {
            format!(
                "{}分之{}",
                cjk_int_to_words(c[2].parse().unwrap_or(0), is_yue),
                cjk_int_to_words(c[1].parse().unwrap_or(0), is_yue)
            )
        },
    );

    // 8. Numeric ranges (10-20 -> 十到二十)
    let s = replace_bounded(
        &re.num_range,
        &s,
        |src, start, end| {
            cjk_num_boundary_ok(src, start, end)
                && !prev_char(src, start).map_or(false, |c| c == '-' || c == '/')
                && !next_char(src, end).map_or(false, |c| c == '-' || c == '/')
        },
        |c| format!("{}到{}", cjk_decimal(&c[1], is_yue), cjk_decimal(&c[2], is_yue)),
    );

    // 9. Standalone "2" before common classifiers -> 两 / 兩 (not 第2, 12, 2.5, etc.)
    let s = replace_bounded(
        &re.two_clf,
        &s,
        |src, start, _end| {
            !prev_char(src, start).map_or(false, |c| {
                c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '第'
            })
        },
        |c| format!("{two_ch}{}", &c[1]),
    );

    // 10. Remaining numbers (including comma-grouped integers like 1,200)
    let s = replace_bounded(
        &re.num,
        &s,
        cjk_num_boundary_ok,
        |c| {
            let raw = &c[1];
            let body = raw.trim_start_matches('-');
            if !raw.contains('.')
                && !raw.contains(',')
                && ((body.starts_with('0') && body.len() >= 2) || body.len() > 9)
            {
                let pref = if raw.starts_with('-') { neg_ch } else { "" };
                format!("{pref}{}", digits_str(body))
            } else {
                cjk_decimal(raw, is_yue)
            }
        },
    );

    // 11. Cantonese colloquial HK shorthand: 多d / 快d / 呢d -> 多啲 / 快啲 / 呢啲
    let s = if is_yue {
        replace_bounded(
            &re.yue_d,
            &s,
            |src, _start, end| !next_char(src, end).map_or(false, |c| c.is_ascii_alphanumeric()),
            |c| format!("{}啲", &c[1]),
        )
    } else {
        s
    };

    collapse_ws(&s)
}

pub fn normalize_zh(text: &str) -> String {
    normalize_cjk_chinese(text, false)
}

pub fn normalize_yue(text: &str) -> String {
    normalize_cjk_chinese(text, true)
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

    if matches!(language, "en" | "fr" | "zh" | "yue") && !s.is_ascii() {
        s = s.chars().map(ascii_decimal).collect();
    }
    s = match language {
        "en" => normalize_en(&s, en_is_known, variety),
        "fr" => normalize_fr(&s),
        "zh" => normalize_zh(&s),
        "yue" => normalize_yue(&s),
        "es" | "de" | "it" | "pt" | "ru" => normalize_conservative_percent_units(&s, language),
        _ => s,
    };

    for (tag, orig) in saved {
        s = s.replace(&tag, &orig);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm_en(s: &str) -> String {
        normalize_text(s, "en", |_| false, Some("en-US"), true)
    }

    #[test]
    fn unit_code_normalization_and_preservations() {
        // Exact en_47 regression case
        assert_eq!(
            norm_en("Dr. Chen scheduled the follow-up at 3:45 PM on Oct. 14, 2026 in Suite 402B."),
            "Doctor Chen scheduled the follow-up at three forty-five P M on October fourteenth, twenty twenty-six in Suite four oh two B."
        );

        // Diverse unit/room/suite/gate/flight codes
        assert_eq!(norm_en("Apt 12A"), "Apt twelve A");
        assert_eq!(norm_en("Apt. 4B"), "Apt. four B");
        assert_eq!(norm_en("Apartment 3C"), "Apartment three C");
        assert_eq!(norm_en("Room 101A"), "Room one oh one A");
        assert_eq!(norm_en("Room 400B"), "Room four hundred B");
        assert_eq!(norm_en("Room 412B"), "Room four twelve B");
        assert_eq!(norm_en("Room 05A"), "Room oh five A");
        assert_eq!(norm_en("Unit 7B"), "Unit seven B");
        assert_eq!(norm_en("Gate 14B"), "Gate fourteen B");
        assert_eq!(norm_en("Gate B14"), "Gate B fourteen");
        assert_eq!(norm_en("Building 4A"), "Building four A");
        assert_eq!(norm_en("Bldg. 2C"), "Bldg. two C");
        assert_eq!(norm_en("Floor 5B"), "Floor five B");
        assert_eq!(norm_en("Terminal 2E"), "Terminal two E");
        assert_eq!(norm_en("Section 108C"), "Section one oh eight C");
        assert_eq!(norm_en("Lot 42A"), "Lot forty-two A");
        assert_eq!(norm_en("Box 19B"), "Box nineteen B");
        assert_eq!(norm_en("No. 402B"), "Number four oh two B");
        assert_eq!(norm_en("Flight 1204B"), "Flight twelve oh four B");
        assert_eq!(norm_en("Flight 1200A"), "Flight twelve hundred A");
        assert_eq!(norm_en("Flight 2000A"), "Flight two thousand A");
        assert_eq!(norm_en("Suite 32B"), "Suite thirty-two B");

        // Strictly preserved tech/media/format tokens
        assert_eq!(norm_en("3D 4K 8K 5G 4G MP3"), "three D four K eight K five G four G M P three");
        assert_eq!(norm_en("1080p 720p H264"), "1080p 720p H264");

        // Strictly preserved ordinals
        assert_eq!(norm_en("1st 2nd 3rd 4th 21st"), "first second third fourth twenty-first");

        // Strictly preserved units, measurements, times, decades, parameter counts
        assert_eq!(
            norm_en("100ms 24kHz 3.5kg 50mg 10km 2GB 16MB 48GB"),
            "one hundred milliseconds twenty-four kilohertz three point five kilograms fifty milligrams ten kilometers two gigabytes sixteen megabytes forty-eight gigabytes"
        );
        assert_eq!(norm_en("a 32B parameter model"), "a 32B parameter model");
        assert_eq!(norm_en("32B"), "32B");
        assert_eq!(norm_en("10am and 3pm in the 2020s"), "ten A M and three P M in the twenty twenties");

        // Strictly preserved currency/quarters/percentages
        assert_eq!(
            norm_en("Q3 revenue was $1,482.50, up 37.5%."),
            "Q three revenue was one thousand four hundred eighty-two dollars and fifty cents, up thirty-seven point five percent."
        );

        // Multi-letter suffixes are not split
        assert_eq!(norm_en("Suite 402BC"), "Suite 402BC");
    }

    #[test]
    fn calendar_abbreviation_and_date_normalization() {
        // Months + day ordinals + years
        assert_eq!(
            norm_en("Meeting on Mon, Oct. 15, 2026 at 3:30 PM."),
            "Meeting on Monday, October fifteenth, twenty twenty-six at three thirty P M"
        );
        assert_eq!(
            norm_en("Meeting on Mon Oct 15 at 3pm."),
            "Meeting on Monday October fifteenth at three P M"
        );
        assert_eq!(
            norm_en("Born Jan 3rd, 1998 and graduated Dec 2026."),
            "Born January third, nineteen ninety-eight and graduated December twenty twenty-six."
        );
        assert_eq!(
            norm_en("Submitted on 15 Oct 2026 and 3rd Jan."),
            "Submitted on fifteen October twenty twenty-six and third January."
        );
        assert_eq!(
            norm_en("See you in Oct. We will review in Jan."),
            "See you in October. We will review in January."
        );
        assert_eq!(
            norm_en("Q4 runs Oct–Dec; Q1 runs Jan-Mar."),
            "Q four runs October through December; Q one runs January through March."
        );

        // Day ranges, prepositional days, and day + time
        assert_eq!(
            norm_en("Open Mon-Fri, 9am to 5pm; closed Sat–Sun."),
            "Open Monday through Friday, nine A M to five P M; closed Saturday through Sunday."
        );
        assert_eq!(
            norm_en("Due by Fri at 5pm; let's meet on Wed or next Sun."),
            "Due by Friday at five P M; let's meet on Wednesday or next Sunday."
        );
        assert_eq!(
            norm_en("Tues. at noon works, or Thurs. morning."),
            "Tuesday at noon works, or Thursday morning."
        );

        // Full month + bare day ordinal, while keeping 4-digit years cardinal
        assert_eq!(
            norm_en("October 1, 2026 and May 2026."),
            "October first, twenty twenty-six and May twenty twenty-six."
        );

        // False-positive guards (MUST NOT expand!)
        assert_eq!(
            norm_en("The Sun rose while Jan Smith and Jun Takahashi sat quietly."),
            "The Sun rose while Jan Smith and Jun Takahashi sat quietly."
        );
        assert_eq!(
            norm_en("Rate is 5.9% APR and do not mar the finish."),
            "Rate is five point nine percent APR and do not mar the finish."
        );
        assert_eq!(
            norm_en("He met Jan. They will wed in the sun."),
            "He met Jan. They will wed in the sun."
        );
    }

    #[test]
    fn mandarin_and_cantonese_normalization() {
        let nzh = |s: &str| normalize_text(s, "zh", |_| false, None, true);
        let nyue = |s: &str| normalize_text(s, "yue", |_| false, None, true);

        // Existing ZH invariants
        assert_eq!(
            nzh("So, it's not as tall as Taipei 101, 高度435公尺。"),
            "So, it's not as tall as Taipei 101, 高度四百三十五公尺。"
        );
        assert_eq!(
            nzh("2020-2025年代码042122"),
            "二零二零到二零二五年代码零四二一二二"
        );

        // Expanded ZH dates, times, temps, currency, units, percents, fractions, ranges, 2->两
        assert_eq!(nzh("2026/05/12 14:30"), "二零二六年五月十二日 十四点三十分");
        assert_eq!(nzh("09:05和09:00"), "九点零五分和九点整");
        assert_eq!(nzh("-5°C到25℃"), "零下五摄氏度到二十五摄氏度");
        assert_eq!(nzh("¥1,200和$50和HK$100"), "一千二百元和五十美元和一百港元");
        assert_eq!(nzh("120km/h和50kg和10cm"), "一百二十公里每小时和五十公斤和十厘米");
        assert_eq!(nzh("15%-20%和-3.5%"), "百分之十五到百分之二十和负百分之三点五");
        assert_eq!(nzh("占比1/3，共10-20人"), "占比三分之一，共十到二十人");
        assert_eq!(nzh("我有2个苹果，第2个很大，共12个"), "我有两个苹果，第二个很大，共十二个");

        // Cantonese (Traditional units, classifiers, HK colloquial d->啲, false-positive guards)
        assert_eq!(
            nyue("展覽吸引咗300幾間參展商，包括11個國家。"),
            "展覽吸引咗三百幾間參展商，包括十一個國家。"
        );
        assert_eq!(
            nyue("仲會鼓勵員工多d搭公共交通工具，快D出發！"),
            "仲會鼓勵員工多啲搭公共交通工具，快啲出發！"
        );
        assert_eq!(
            nyue("有2個選擇，第2個平d，收HK$1,500，跌-2.5%。"),
            "有兩個選擇，第二個平啲，收一千五百港元，跌負百分之二點五。"
        );
        // Must NOT corrupt Latin tech tokens like 3D / HD / COVID-19
        assert_eq!(nyue("3D電影同HD電視"), "3D電影同HD電視");
    }
}
