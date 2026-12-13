use crate::domain::types::PlateScript;

pub const MAX_PLATE_SLOTS: usize = 10;
pub const PAD_CHAR: char = '_';
pub const ALPHABET: [char; 58] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'E', 'H', 'I', 'K', 'M', 'O',
    'P', 'T', 'X', 'D', 'F', 'G', 'J', 'L', 'N', 'Q', 'R', 'S', 'U', 'V', 'W', 'Y', 'Z', 'Б', 'Г',
    'Ґ', 'Д', 'Є', 'Ж', 'З', 'И', 'Ї', 'Й', 'Л', 'П', 'У', 'Ф', 'Ц', 'Ч', 'Ш', 'Щ', 'Ь', 'Ю', 'Я',
    '_',
];

const UA_PREFIXES: &[&str] = &[
    "AK", "KK", "CH", "IH", "AA", "KA", "AI", "KI", "AB", "KB", "AC", "KC", "AE", "KE", "AH", "KH",
    "AM", "KM", "AO", "KO", "AP", "KP", "AT", "KT", "BA", "HA", "BB", "HB", "BC", "HC", "BE", "HE",
    "BH", "HH", "BI", "HI", "BK", "HK", "BM", "HM", "BO", "HO", "AX", "KX", "BT", "HT", "BX", "HX",
    "CA", "IA", "CB", "IB", "CE", "IE", "DI", "ED", "DC", "PD", "II", "OO", "JA", "JB", "XF", "XG",
];

fn cyr_to_lat(c: char) -> char {
    match c {
        'А' => 'A',
        'В' => 'B',
        'С' => 'C',
        'Е' => 'E',
        'Н' => 'H',
        'І' => 'I',
        'К' => 'K',
        'М' => 'M',
        'О' => 'O',
        'Р' => 'P',
        'Т' => 'T',
        'Х' => 'X',
        _ => c,
    }
}

fn lat_to_cyr(c: char) -> char {
    match c {
        'A' => 'А',
        'B' => 'В',
        'C' => 'С',
        'E' => 'Е',
        'H' => 'Н',
        'I' => 'І',
        'K' => 'К',
        'M' => 'М',
        'O' => 'О',
        'P' => 'Р',
        'T' => 'Т',
        'X' => 'Х',
        _ => c,
    }
}

fn is_unique_cyr(c: char) -> bool {
    matches!(
        c,
        'Б' | 'Г'
            | 'Ґ'
            | 'Д'
            | 'Є'
            | 'Ж'
            | 'З'
            | 'И'
            | 'Ї'
            | 'Й'
            | 'Л'
            | 'П'
            | 'У'
            | 'Ф'
            | 'Ц'
            | 'Ч'
            | 'Ш'
            | 'Щ'
            | 'Ь'
            | 'Ю'
            | 'Я'
    )
}

fn is_unique_lat(c: char) -> bool {
    matches!(
        c,
        'D' | 'F' | 'G' | 'J' | 'L' | 'N' | 'Q' | 'R' | 'S' | 'U' | 'V' | 'W' | 'Y' | 'Z'
    )
}

pub fn normalize_canonical(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_uppercase())
        .map(cyr_to_lat)
        .collect()
}

pub fn normalize_fuzzy_key(canonical: &str) -> String {
    normalize_canonical(canonical)
        .chars()
        .map(|c| match c {
            'O' | 'Q' | 'D' => '0',
            'I' => '1',
            'Z' => '2',
            'З' => '3',
            'S' => '5',
            'G' | 'Б' => '6',
            'B' => '8',
            _ => c,
        })
        .collect()
}

fn is_std_lat(c: char) -> bool {
    matches!(
        c,
        'A' | 'B' | 'C' | 'E' | 'H' | 'I' | 'K' | 'M' | 'O' | 'P' | 'T' | 'X'
    )
}

fn is_ev_suf(c: char) -> bool {
    is_std_lat(c) || matches!(c, 'Y' | 'Z' | 'D' | 'F' | 'G' | 'J' | 'V')
}

pub fn is_standard_ua_plate(s: &str) -> bool {
    if !s.is_ascii() {
        return false;
    }
    let b: Vec<char> = s.chars().collect();
    if b.len() == 8
        && UA_PREFIXES.contains(&&s[..2])
        && b[2..6].iter().all(|c| c.is_ascii_digit())
        && is_ev_suf(b[6])
        && is_ev_suf(b[7])
    {
        return true;
    }
    if b.len() == 7
        && b[..5].iter().all(|c| c.is_ascii_digit())
        && is_std_lat(b[5])
        && is_std_lat(b[6])
    {
        return true;
    }
    if b.len() == 7
        && is_std_lat(b[0])
        && is_std_lat(b[1])
        && b[2..6].iter().all(|c| c.is_ascii_digit())
        && is_std_lat(b[6])
    {
        return true;
    }
    if b.len() == 8
        && (b[0] == '0' || b[0] == '1' || b[0] == '2' || b[0] == 'T')
        && b[1].is_ascii_digit()
        && is_std_lat(b[2])
        && is_std_lat(b[3])
        && b[4..8].iter().all(|c| c.is_ascii_digit())
    {
        return true;
    }
    if (b.len() == 6
        && b[..4].iter().all(|c| c.is_ascii_digit())
        && (is_std_lat(b[4]) || b[4] == 'Y')
        && b[5].is_ascii_digit())
        || (s.starts_with("CDP") && b[3..].iter().all(|c| c.is_ascii_digit()))
        || ((s.starts_with("DP") || (s.starts_with('D') && b.len() == 7))
            && b[1..].iter().all(|c| c.is_ascii_digit()))
    {
        return true;
    }
    false
}

/// Strict structural matcher for major European license plate formats (6..=8 ASCII chars,
/// 2..=3 letter/digit runs): e.g. PL/DE/FR/IT/RO/SK/LT/LV/EE/MD/BG/HU/NL/AT/SE, ES (4D+3L), CZ (1D+1L+5D).
pub fn is_standard_eu_plate(s: &str) -> bool {
    let b = s.as_bytes();
    if !(6..=8).contains(&b.len()) || !b.iter().all(u8::is_ascii_alphanumeric) {
        return false;
    }
    // Count contiguous letter/digit segments: real EU formats have 2 or 3 runs, never chaotic alternation.
    let mut runs: [(bool, usize); 4] = [(false, 0); 4];
    let mut n_runs = 0usize;
    for &ch in b {
        let is_alpha = ch.is_ascii_alphabetic();
        if n_runs > 0 && runs[n_runs - 1].0 == is_alpha {
            runs[n_runs - 1].1 += 1;
        } else {
            if n_runs >= 4 {
                return false;
            }
            runs[n_runs] = (is_alpha, 1);
            n_runs += 1;
        }
    }
    match n_runs {
        // Letters + Digits (e.g. DE/LT/LV/EE/MD/SE/PL: 2-3L + 3-5D) or ES (4D + 3L)
        2 => {
            (runs[0].0 && (1..=3).contains(&runs[0].1) && (3..=5).contains(&runs[1].1))
                || (!runs[0].0 && runs[0].1 == 4 && runs[1].1 == 3)
        }
        // Letters + Digits + Letters (FR/IT/RO/SK/PL/BG/NL: 1-3L + 2-4D + 1-3L) or CZ (1D + 1L + 5D)
        3 => {
            (runs[0].0
                && (1..=3).contains(&runs[0].1)
                && (2..=4).contains(&runs[1].1)
                && (1..=3).contains(&runs[2].1))
                || (!runs[0].0 && runs[0].1 == 1 && runs[1].1 == 1 && runs[2].1 == 5)
        }
        _ => false,
    }
}

pub fn disambiguate_plate(raw_ocr: &str) -> (String, String, String, String, PlateScript) {
    let skeleton = normalize_canonical(raw_ocr);
    if skeleton.is_empty() {
        return (
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            PlateScript::AmbiguousHomoglyph,
        );
    }
    let fuzzy = normalize_fuzzy_key(&skeleton);
    if is_standard_ua_plate(&skeleton) {
        let cyr: String = skeleton.chars().map(lat_to_cyr).collect();
        return (
            skeleton.clone(),
            cyr,
            skeleton,
            fuzzy,
            PlateScript::StandardLatin,
        );
    }
    if is_standard_eu_plate(&skeleton) {
        return (
            skeleton.clone(),
            skeleton.clone(),
            skeleton,
            fuzzy,
            PlateScript::StandardLatin,
        );
    }
    let has_cyr = skeleton.chars().any(is_unique_cyr);
    let has_lat = skeleton.chars().any(is_unique_lat);
    if has_cyr && !has_lat {
        let cyr: String = skeleton.chars().map(lat_to_cyr).collect();
        return (cyr.clone(), cyr, skeleton, fuzzy, PlateScript::Cyrillic);
    }
    if has_lat && !has_cyr {
        return (
            skeleton.clone(),
            skeleton.clone(),
            skeleton,
            fuzzy,
            PlateScript::Latin,
        );
    }
    let cyr: String = skeleton.chars().map(lat_to_cyr).collect();
    (
        skeleton.clone(),
        cyr,
        skeleton,
        fuzzy,
        PlateScript::AmbiguousHomoglyph,
    )
}

fn slot_prob(row: &[f32], ch: char) -> f32 {
    ALPHABET
        .iter()
        .position(|&c| c == ch)
        .map(|i| row[i])
        .unwrap_or(0.0)
}

fn best_confusable_digit(row: &[f32], cur: char) -> Option<(char, f32)> {
    let alts: &[char] = match cur {
        'O' | 'Q' | 'D' => &['0'],
        'I' => &['1'],
        'Z' => &['2'],
        'S' => &['5'],
        'G' => &['6'],
        'B' => &['8'],
        _ => return None,
    };
    alts.iter()
        .map(|&d| (d, slot_prob(row, d)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

/// Slot-aware probabilistic DSTU Viterbi decoder over the (10 x 58) softmax matrix.
pub fn viterbi_decode_dstu(probs: &[f32]) -> (String, f32) {
    let vocab = ALPHABET.len();
    if probs.len() < MAX_PLATE_SLOTS * vocab {
        return (String::new(), 0.0);
    }
    let mut chars = Vec::with_capacity(MAX_PLATE_SLOTS);
    let mut confs = Vec::with_capacity(MAX_PLATE_SLOTS);
    for s in 0..MAX_PLATE_SLOTS {
        let row = &probs[s * vocab..(s + 1) * vocab];
        let (best_i, &best_p) = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((vocab - 1, &0.0));
        let ch = ALPHABET[best_i];
        if ch == PAD_CHAR {
            break;
        }
        chars.push(ch);
        confs.push(best_p);
    }
    if chars.len() == 8 {
        let pfx: String = chars[0..2].iter().map(|&c| cyr_to_lat(c)).collect();
        if UA_PREFIXES.contains(&pfx.as_str()) {
            for s in 2..6 {
                if !chars[s].is_ascii_digit() {
                    let row = &probs[s * vocab..(s + 1) * vocab];
                    if let Some((d, dp)) = best_confusable_digit(row, cyr_to_lat(chars[s]))
                        && dp >= 0.05
                        && dp >= confs[s] * 0.15
                    {
                        chars[s] = d;
                        confs[s] = dp;
                    }
                }
            }
        }
    }
    let raw: String = chars.into_iter().collect();
    let mean_conf = if confs.is_empty() {
        0.0
    } else {
        confs.iter().sum::<f32>() / confs.len() as f32
    };
    (raw, mean_conf)
}

/// Joint Anti-FP gate combining detector confidence, OCR confidence, slot entropy, and DSTU/EU mask validity.
pub fn passes_joint_anti_fp_gate(
    det_conf: f32,
    ocr_conf: f32,
    mean_entropy: f32,
    char_len: usize,
    is_std_mask: bool,
) -> bool {
    if char_len < 3 {
        return false;
    }
    if is_std_mask {
        return det_conf >= 0.25 && ocr_conf >= 0.42 && char_len >= 6;
    }
    det_conf >= 0.35 && ocr_conf >= 0.60 && mean_entropy <= 1.25
}

/// Computes mean Shannon entropy across active (non-pad) OCR slots.
pub fn active_slot_entropy(probs: &[f32], active_len: usize) -> f32 {
    let vocab = ALPHABET.len();
    let slots = active_len.min(MAX_PLATE_SLOTS);
    if slots == 0 || probs.len() < slots * vocab {
        return 10.0;
    }
    let mut sum = 0.0f32;
    for s in 0..slots {
        let row = &probs[s * vocab..(s + 1) * vocab];
        let mut h = 0.0f32;
        for &p in row {
            let pc = p.max(1e-7);
            h -= pc * pc.ln();
        }
        sum += h;
    }
    sum / active_len.min(MAX_PLATE_SLOTS) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_ua_cyrillic_and_homoglyphs() {
        let (disp, dstu, canon, fuzzy, script) = disambiguate_plate("КА1234ВВ");
        assert_eq!(
            (disp.as_str(), dstu.as_str(), canon.as_str()),
            ("KA1234BB", "КА1234ВВ", "KA1234BB")
        );
        assert_eq!(fuzzy, "KA123488");
        assert_eq!(script, PlateScript::StandardLatin);

        let (disp_c, _, canon_c, _, script_c) = disambiguate_plate("ДAШA");
        assert_eq!(
            (disp_c.as_str(), canon_c.as_str(), script_c),
            ("ДАША", "ДAШA", PlateScript::Cyrillic)
        );
    }

    #[test]
    fn joint_anti_fp_gate_filters_noisy_non_standard() {
        assert!(passes_joint_anti_fp_gate(0.30, 0.45, 0.9, 8, true));
        assert!(!passes_joint_anti_fp_gate(0.30, 0.45, 1.5, 4, false));
        assert!(passes_joint_anti_fp_gate(0.60, 0.80, 0.5, 4, false));
        // UTF-8 safety regression: 8-char mixed ASCII + Cyrillic must never panic
        assert!(!is_standard_ua_plate("AБ123456"));
        let _ = disambiguate_plate("AБ123456");
        // Truncated OCR tensor safety regression
        assert_eq!(viterbi_decode_dstu(&[]), (String::new(), 0.0));
        assert_eq!(active_slot_entropy(&[], 4), 10.0);
        // Strict EU format validation rejects chaotic / foreign-noise strings
        assert!(is_standard_eu_plate("WX12345"));
        assert!(is_standard_eu_plate("AB123CD"));
        assert!(is_standard_eu_plate("1234BCD"));
        assert!(!is_standard_eu_plate("1A2B3C4"));
        assert!(!is_standard_eu_plate("99AB12345"));
    }
}
