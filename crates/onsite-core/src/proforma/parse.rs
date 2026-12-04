//! Direct PSI ProForma 2.0 and OpenMS peptide sequence parsers [cite:leduc2022_proforma].

use std::borrow::Cow;

use crate::chemistry::{
    formula_mono_mass, glycan_mono_mass, psi_mod_to_unimod, residue_internal_mass, ChemistryError,
    ModDb,
};
use crate::proforma::{
    CvNamespace, GlobalMod, GlobalModTarget, LocalizationTag, ModKind, Modification, Peptidoform,
};

const MAX_UNLOCALIZED_REPEAT: usize = 64;
const MAX_PROFORMA_CHARGE: i32 = 50;

pub(crate) fn parse_any(input: &str) -> Result<Peptidoform, ChemistryError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(ChemistryError::EmptySequence);
    }
    if trimmed.contains('[') || trimmed.contains('{') || trimmed.contains('<') {
        parse_proforma(trimmed)
    } else if trimmed.contains('(') {
        parse_openms(trimmed)
    } else {
        parse_proforma(trimmed)
    }
}

fn find_matching_delim(
    chars: &[char],
    open_idx: usize,
    open_ch: char,
    close_ch: char,
) -> Result<usize, ChemistryError> {
    let mut depth = 0usize;
    let mut j = open_idx;
    while j < chars.len() {
        if chars[j] == open_ch {
            depth += 1;
        } else if chars[j] == close_ch {
            depth -= 1;
            if depth == 0 {
                return Ok(j);
            }
        }
        j += 1;
    }
    Err(ChemistryError::InvalidSyntax(format!(
        "unclosed '{open_ch}' in modification tag"
    )))
}

fn split_outside_brackets(s: &str, delim: char) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '[' | '(' => depth += 1,
            ']' | ')' => depth = depth.saturating_sub(1),
            c if c == delim && depth == 0 => {
                parts.push(&s[start..idx]);
                start = idx + ch.len_utf8();
            }
            _ => {}
        }
    }
    parts.push(&s[start..]);
    parts
}

fn rfind_outside_brackets(s: &str, target: char) -> Option<usize> {
    let mut depth = 0usize;
    let mut found = None;
    for (idx, ch) in s.char_indices() {
        match ch {
            '[' | '(' => depth += 1,
            ']' | ')' => depth = depth.saturating_sub(1),
            c if c == target && depth == 0 => found = Some(idx),
            _ => {}
        }
    }
    found
}

fn strip_charge_suffix(s: &str) -> Result<(&str, Option<i32>), ChemistryError> {
    let Some(slash) = rfind_outside_brackets(s, '/') else {
        return Ok((s, None));
    };
    let tail = s[slash + 1..].trim();
    if tail.is_empty() {
        return Err(ChemistryError::InvalidSyntax(format!(
            "empty charge suffix in '{s}'"
        )));
    }
    let charge_str = tail.strip_prefix('+').unwrap_or(tail);
    let charge: i32 = charge_str.parse().map_err(|_| {
        ChemistryError::InvalidSyntax(format!("invalid ProForma charge suffix '/{tail}' in '{s}'"))
    })?;
    if charge == 0 || charge.unsigned_abs() > MAX_PROFORMA_CHARGE as u32 {
        return Err(ChemistryError::InvalidSyntax(format!(
            "out-of-range ProForma charge '/{tail}' in '{s}'"
        )));
    }
    Ok((&s[..slash], Some(charge)))
}

fn numeric_mass_tolerance(raw: &str) -> f64 {
    let decimals = raw
        .split_once('.')
        .map(|(_, frac)| {
            frac.bytes()
                .take_while(|b| b.is_ascii_digit())
                .count()
                .min(6)
        })
        .unwrap_or(0);
    if decimals == 0 {
        0.55
    } else {
        (10f64.powi(-(decimals as i32)) * 1.5).clamp(1e-4, 0.05)
    }
}

fn parse_localization_suffix(tag: &str) -> Result<(&str, Option<LocalizationTag>), ChemistryError> {
    let Some(hash) = rfind_outside_brackets(tag, '#') else {
        return Ok((tag, None));
    };
    let head = tag[..hash].trim();
    let tail = tag[hash + 1..].trim();
    if tail.is_empty() {
        return Err(ChemistryError::InvalidSyntax(format!(
            "empty localization group after '#' in '{tag}'"
        )));
    }
    if let Some(open) = tail.find('(') {
        if !tail.ends_with(')') {
            return Err(ChemistryError::InvalidSyntax(format!(
                "unclosed localization score in '{tag}'"
            )));
        }
        let group = tail[..open].trim();
        let score_raw = tail[open + 1..tail.len() - 1].trim();
        let score: f64 = score_raw.parse().map_err(|_| {
            ChemistryError::InvalidSyntax(format!(
                "invalid localization score '{score_raw}' in '{tag}'"
            ))
        })?;
        if !score.is_finite() {
            return Err(ChemistryError::InvalidSyntax(format!(
                "non-finite localization score in '{tag}'"
            )));
        }
        if group.is_empty() {
            return Err(ChemistryError::InvalidSyntax(format!(
                "empty localization group name in '{tag}'"
            )));
        }
        return Ok((
            head,
            Some(LocalizationTag {
                group: group.to_string(),
                score: Some(score),
            }),
        ));
    }
    Ok((
        head,
        Some(LocalizationTag {
            group: tail.to_string(),
            score: None,
        }),
    ))
}

fn parse_mass_delta_mod(
    raw: &str,
    delta: f64,
    origin: Option<char>,
    tol: f64,
    localization: Option<LocalizationTag>,
) -> Modification {
    let db = ModDb::global();
    let mut resolved_accession = None;
    let mut resolved_name = None;
    let mut mono_mass = delta;
    if let Some(entry) = db.lookup_by_mass_delta(delta, origin, tol) {
        if entry.unimod_num != Some(99913) {
            if let Some(u) = entry.unimod_num {
                resolved_accession = Some(if u == 21 {
                    Cow::Borrowed("UNIMOD:21")
                } else {
                    Cow::Owned(format!("UNIMOD:{u}"))
                });
            }
            if !entry.short_name.is_empty() {
                resolved_name = Some(if entry.short_name == "Phospho" {
                    Cow::Borrowed("Phospho")
                } else {
                    Cow::Owned(entry.short_name.clone())
                });
            }
            mono_mass = entry.diff_mono;
        }
    }
    Modification {
        kind: ModKind::MassDelta {
            mass: delta,
            raw: raw.to_string(),
            resolved_accession,
            resolved_name,
        },
        mono_mass: Some(mono_mass),
        localization,
    }
}

fn parse_cv_mod(
    cv: CvNamespace,
    id_part: &str,
    origin: Option<char>,
    localization: Option<LocalizationTag>,
) -> Result<Modification, ChemistryError> {
    let trimmed_id = id_part.trim();
    if trimmed_id.is_empty() {
        return Err(ChemistryError::InvalidSyntax(format!(
            "empty accession after '{}:'",
            cv.prefix()
        )));
    }
    if trimmed_id.starts_with('+') || trimmed_id.starts_with('-') {
        let delta: f64 = trimmed_id.parse().map_err(|_| {
            ChemistryError::InvalidSyntax(format!(
                "invalid mass shift '{}:{trimmed_id}'",
                cv.prefix()
            ))
        })?;
        if !delta.is_finite() {
            return Err(ChemistryError::InvalidSyntax(format!(
                "non-finite mass shift '{}:{trimmed_id}'",
                cv.prefix()
            )));
        }
        return Ok(parse_mass_delta_mod(
            trimmed_id,
            delta,
            origin,
            numeric_mass_tolerance(trimmed_id),
            localization,
        ));
    }

    let db = ModDb::global();
    let acc_str = format!("{}:{trimmed_id}", cv.prefix());
    if cv == CvNamespace::Unimod {
        if let Ok(21) = trimmed_id.parse::<u32>() {
            let mut m = Modification::phospho();
            m.localization = localization;
            return Ok(m);
        }
        if let Ok(99913) = trimmed_id.parse::<u32>() {
            let mut m = Modification::phospho_decoy();
            m.localization = localization;
            return Ok(m);
        }
    }

    let lookup_key = match cv {
        CvNamespace::Unimod => Some(acc_str.as_str()),
        CvNamespace::PsiMod => psi_mod_to_unimod(&acc_str),
        _ => None,
    };
    let (name, mono_mass) = if let Some(key) = lookup_key {
        if let Some(entry) = db.lookup(key, origin) {
            let short = if !entry.short_name.is_empty() {
                Some(Cow::Owned(entry.short_name.clone()))
            } else {
                None
            };
            (short, Some(entry.diff_mono))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    Ok(Modification {
        kind: ModKind::Cv {
            cv,
            accession: Cow::Owned(acc_str),
            name,
        },
        mono_mass,
        localization,
    })
}

pub(crate) fn parse_mod_tag(
    raw_tag: &str,
    origin: Option<char>,
) -> Result<Modification, ChemistryError> {
    let trimmed = raw_tag.trim();
    if trimmed.is_empty() {
        return Err(ChemistryError::InvalidSyntax(
            "empty modification tag".to_string(),
        ));
    }

    let segments = split_outside_brackets(trimmed, '|');
    let mut primary: Option<&str> = None;
    let mut pipe_loc: Option<LocalizationTag> = None;
    let mut info_only: Option<&str> = None;

    for seg in segments {
        let s = seg.trim();
        if s.is_empty() {
            continue;
        }
        if let Some(rest) = s
            .strip_prefix("INFO:")
            .or_else(|| s.strip_prefix("info:"))
            .or_else(|| s.strip_prefix("Info:"))
        {
            if info_only.is_none() {
                info_only = Some(rest.trim());
            }
            continue;
        }
        if let Some(score_raw) = s.strip_prefix("score=") {
            if let Ok(sc) = score_raw.trim().parse::<f64>() {
                if sc.is_finite() {
                    pipe_loc = Some(LocalizationTag {
                        group: "score".to_string(),
                        score: Some(sc),
                    });
                }
            }
            continue;
        }
        if primary.is_none() {
            primary = Some(s);
        }
    }

    let Some(primary_raw) = primary else {
        if let Some(info_text) = info_only {
            return Ok(Modification {
                kind: ModKind::Info {
                    text: info_text.to_string(),
                },
                mono_mass: Some(0.0),
                localization: pipe_loc,
            });
        }
        return Err(ChemistryError::InvalidSyntax(format!(
            "empty modification tag '{trimmed}'"
        )));
    };

    let (body, hash_loc) = parse_localization_suffix(primary_raw)?;
    let localization = hash_loc.or(pipe_loc);

    if body.is_empty() {
        return Ok(Modification {
            kind: ModKind::Info {
                text: primary_raw.to_string(),
            },
            mono_mass: Some(0.0),
            localization,
        });
    }

    if let Some((prefix, rest)) = body.split_once(':') {
        if prefix.eq_ignore_ascii_case("Formula") {
            let f = rest.trim();
            let mass = formula_mono_mass(f).ok_or_else(|| {
                ChemistryError::InvalidSyntax(format!("invalid chemical formula '{f}'"))
            })?;
            return Ok(Modification {
                kind: ModKind::Formula {
                    formula: f.to_string(),
                    mass,
                },
                mono_mass: Some(mass),
                localization,
            });
        }
        if prefix.eq_ignore_ascii_case("Glycan") {
            let comp = rest.trim();
            if comp.is_empty() {
                return Err(ChemistryError::InvalidSyntax(
                    "empty Glycan composition".to_string(),
                ));
            }
            let mass = glycan_mono_mass(comp);
            return Ok(Modification {
                kind: ModKind::Glycan {
                    composition: comp.to_string(),
                },
                mono_mass: mass,
                localization,
            });
        }
        if prefix.eq_ignore_ascii_case("Obs") {
            let num = rest.trim();
            let delta: f64 = num.parse().map_err(|_| {
                ChemistryError::InvalidSyntax(format!("invalid observed mass '{body}'"))
            })?;
            if !delta.is_finite() {
                return Err(ChemistryError::InvalidSyntax(format!(
                    "non-finite observed mass '{body}'"
                )));
            }
            return Ok(parse_mass_delta_mod(
                num,
                delta,
                origin,
                numeric_mass_tolerance(num),
                localization,
            ));
        }
        if let Some(cv) = CvNamespace::from_prefix(prefix) {
            return parse_cv_mod(cv, rest, origin, localization);
        }
    }

    if body.starts_with('+') || body.starts_with('-') {
        if let Ok(delta) = body.parse::<f64>() {
            if delta.is_finite() {
                return Ok(parse_mass_delta_mod(
                    body,
                    delta,
                    origin,
                    numeric_mass_tolerance(body),
                    localization,
                ));
            }
        }
    }

    if let Some((base, _)) = body.split_once(" (") {
        if base == "Phospho" {
            let mut m = Modification::phospho();
            m.localization = localization;
            return Ok(m);
        }
        if base == "PhosphoDecoy" {
            let mut m = Modification::phospho_decoy();
            m.localization = localization;
            return Ok(m);
        }
    }
    if body == "Phospho" {
        let mut m = Modification::phospho();
        m.localization = localization;
        return Ok(m);
    }
    if body == "PhosphoDecoy" {
        let mut m = Modification::phospho_decoy();
        m.localization = localization;
        return Ok(m);
    }

    let db = ModDb::global();
    if let Some(entry) = db.lookup(body, origin) {
        let name = if !entry.short_name.is_empty() {
            Cow::Owned(entry.short_name.clone())
        } else {
            Cow::Owned(body.to_string())
        };
        let accession = entry.unimod_num.map(|u| Cow::Owned(format!("UNIMOD:{u}")));
        return Ok(Modification {
            kind: ModKind::Named { name, accession },
            mono_mass: Some(entry.diff_mono),
            localization,
        });
    }

    if let (Some(aa), Ok(abs_mass)) = (origin, body.parse::<f64>()) {
        if abs_mass.is_finite() && abs_mass > 0.0 {
            if let Some(res_mass) = residue_internal_mass(aa as u8) {
                let delta = abs_mass - res_mass;
                let tol = numeric_mass_tolerance(body);
                if let Some(entry) = db.lookup_by_mass_delta(delta, origin, tol) {
                    if entry.unimod_num != Some(99913) {
                        let resolved_accession =
                            entry.unimod_num.map(|u| Cow::Owned(format!("UNIMOD:{u}")));
                        let resolved_name = (!entry.short_name.is_empty())
                            .then(|| Cow::Owned(entry.short_name.clone()));
                        return Ok(Modification {
                            kind: ModKind::MassDelta {
                                mass: delta,
                                raw: body.to_string(),
                                resolved_accession,
                                resolved_name,
                            },
                            mono_mass: Some(entry.diff_mono),
                            localization,
                        });
                    }
                }
            }
        }
    }

    Ok(Modification {
        kind: ModKind::Named {
            name: Cow::Owned(body.to_string()),
            accession: None,
        },
        mono_mass: None,
        localization,
    })
}

fn parse_global_rule(inner: &str) -> Result<Vec<GlobalMod>, ChemistryError> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return Err(ChemistryError::InvalidSyntax(
            "empty global modification '<>'".to_string(),
        ));
    }
    let Some(at_pos) = rfind_outside_brackets(trimmed, '@') else {
        return Ok(vec![GlobalMod {
            modification: None,
            target: GlobalModTarget::Isotope(trimmed.to_string()),
        }]);
    };
    let mod_part = trimmed[..at_pos].trim();
    let target_part = trimmed[at_pos + 1..].trim();
    let tag = mod_part
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| {
            ChemistryError::InvalidSyntax(format!(
                "global modification must use '[Mod]@target' syntax in '<{trimmed}>'"
            ))
        })?;
    if target_part.is_empty() {
        return Err(ChemistryError::InvalidSyntax(format!(
            "missing target after '@' in '<{trimmed}>'"
        )));
    }

    let mut rules = Vec::new();
    let mut residues = Vec::new();
    for raw_t in target_part.split(',') {
        let t = raw_t.trim();
        if t.eq_ignore_ascii_case("N-term") {
            rules.push(GlobalMod {
                modification: Some(parse_mod_tag(tag, None)?),
                target: GlobalModTarget::NTerm(None),
            });
        } else if t.eq_ignore_ascii_case("C-term") {
            rules.push(GlobalMod {
                modification: Some(parse_mod_tag(tag, None)?),
                target: GlobalModTarget::CTerm(None),
            });
        } else if let Some(rest) = t
            .strip_prefix("N-term:")
            .or_else(|| t.strip_prefix("n-term:"))
        {
            let b = single_residue_byte(rest, trimmed)?;
            rules.push(GlobalMod {
                modification: Some(parse_mod_tag(tag, Some(b as char))?),
                target: GlobalModTarget::NTerm(Some(b)),
            });
        } else if let Some(rest) = t
            .strip_prefix("C-term:")
            .or_else(|| t.strip_prefix("c-term:"))
        {
            let b = single_residue_byte(rest, trimmed)?;
            rules.push(GlobalMod {
                modification: Some(parse_mod_tag(tag, Some(b as char))?),
                target: GlobalModTarget::CTerm(Some(b)),
            });
        } else {
            residues.push(single_residue_byte(t, trimmed)?);
        }
    }
    if !residues.is_empty() {
        let origin = (residues.len() == 1).then_some(residues[0] as char);
        let modification = parse_mod_tag(tag, origin)?;
        rules.push(GlobalMod {
            modification: Some(modification),
            target: GlobalModTarget::Residues(residues),
        });
    }
    Ok(rules)
}

fn single_residue_byte(raw: &str, ctx: &str) -> Result<u8, ChemistryError> {
    let t = raw.trim();
    let bytes = t.as_bytes();
    if bytes.len() == 1 && bytes[0].is_ascii_alphabetic() {
        Ok(bytes[0].to_ascii_uppercase())
    } else {
        Err(ChemistryError::InvalidSyntax(format!(
            "invalid global modification target '{t}' in '<{ctx}>'"
        )))
    }
}

fn parse_leading_bracket_blocks(
    chars: &[char],
    start: usize,
    input: &str,
) -> Result<(usize, Vec<Modification>, Vec<Modification>), ChemistryError> {
    let n = chars.len();
    let mut i = start;
    let mut unlocalized = Vec::new();
    let mut nterm = Vec::new();

    while i < n && chars[i] == '[' {
        let mut pending: Vec<(Modification, usize)> = Vec::new();
        while i < n && chars[i] == '[' {
            let close = find_matching_delim(chars, i, '[', ']')?;
            let tag: String = chars[i + 1..close].iter().collect();
            let m = parse_mod_tag(&tag, None)?;
            i = close + 1;
            let mut repeat = 1usize;
            if i < n && chars[i] == '^' {
                let d_start = i + 1;
                let mut d_end = d_start;
                while d_end < n && chars[d_end].is_ascii_digit() {
                    d_end += 1;
                }
                let num_s: String = chars[d_start..d_end].iter().collect();
                let parsed: usize = num_s.parse().map_err(|_| {
                    ChemistryError::InvalidSyntax(format!(
                        "invalid multiplicity '^{num_s}' in '{input}'"
                    ))
                })?;
                if parsed == 0 || parsed > MAX_UNLOCALIZED_REPEAT {
                    return Err(ChemistryError::InvalidSyntax(format!(
                        "multiplicity ^{parsed} out of range 1..={MAX_UNLOCALIZED_REPEAT} in '{input}'"
                    )));
                }
                repeat = parsed;
                i = d_end;
            }
            pending.push((m, repeat));
            if i < n && chars[i] == '?' {
                i += 1;
                for (pm, rep) in pending.drain(..) {
                    for _ in 0..rep {
                        unlocalized.push(pm.clone());
                    }
                }
                break;
            }
            if i < n && chars[i] == '-' {
                i += 1;
                for (pm, rep) in pending.drain(..) {
                    if rep != 1 {
                        return Err(ChemistryError::InvalidSyntax(format!(
                            "N-terminal modification cannot use multiplicity '^{rep}' in '{input}'"
                        )));
                    }
                    nterm.push(pm);
                }
                return Ok((i, unlocalized, nterm));
            }
        }
        if !pending.is_empty() {
            return Err(ChemistryError::InvalidSyntax(format!(
                "leading '[...]' modification must end with '?' (unlocalized) or '-' (N-term) in '{input}'"
            )));
        }
    }

    Ok((i, unlocalized, nterm))
}

pub(crate) fn parse_proforma(input: &str) -> Result<Peptidoform, ChemistryError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(ChemistryError::EmptySequence);
    }
    let (body_str, charge) = strip_charge_suffix(trimmed)?;
    let chars: Vec<char> = body_str.chars().collect();
    let n = chars.len();
    let mut i = 0usize;

    let mut global_mods = Vec::new();
    while i < n && chars[i] == '<' {
        let close = find_matching_delim(&chars, i, '<', '>')?;
        let inner: String = chars[i + 1..close].iter().collect();
        global_mods.extend(parse_global_rule(&inner)?);
        i = close + 1;
    }

    let mut labile_mods = Vec::new();
    while i < n && chars[i] == '{' {
        let close = find_matching_delim(&chars, i, '{', '}')?;
        let inner: String = chars[i + 1..close].iter().collect();
        labile_mods.push(parse_mod_tag(&inner, None)?);
        i = close + 1;
    }

    let (next_i, mut unlocalized_mods, nterm_mods) =
        parse_leading_bracket_blocks(&chars, i, trimmed)?;
    i = next_i;

    let mut residues = Vec::with_capacity(n.saturating_sub(i));
    let mut residue_mods: Vec<Vec<Modification>> = Vec::with_capacity(n.saturating_sub(i));
    let mut cterm_mods = Vec::new();

    while i < n {
        let c = chars[i];
        if c == '-' {
            if i + 1 >= n || chars[i + 1] != '[' {
                return Err(ChemistryError::InvalidSyntax(format!(
                    "expected '[' after C-terminal '-' at pos {i} in '{trimmed}'"
                )));
            }
            i += 1;
            while i < n && chars[i] == '[' {
                let close = find_matching_delim(&chars, i, '[', ']')?;
                let tag: String = chars[i + 1..close].iter().collect();
                cterm_mods.push(parse_mod_tag(&tag, None)?);
                i = close + 1;
            }
            if i != n {
                return Err(ChemistryError::InvalidSyntax(format!(
                    "C-terminal modification must appear at end of '{trimmed}'"
                )));
            }
            break;
        }
        if c == '(' {
            let close = find_matching_delim(&chars, i, '(', ')')?;
            let mut k = i + 1;
            if k < close && chars[k] == '?' {
                k += 1;
            }
            while k < close {
                let rc = chars[k];
                if !rc.is_ascii_alphabetic() {
                    return Err(ChemistryError::InvalidSyntax(format!(
                        "unexpected char '{rc}' inside ProForma range in '{trimmed}'"
                    )));
                }
                let aa = rc.to_ascii_uppercase() as u8;
                residues.push(aa);
                let mut mods_here = Vec::new();
                k += 1;
                while k < close && chars[k] == '[' {
                    let mc = find_matching_delim(&chars, k, '[', ']')?;
                    let tag: String = chars[k + 1..mc].iter().collect();
                    mods_here.push(parse_mod_tag(&tag, Some(aa as char))?);
                    k = mc + 1;
                }
                residue_mods.push(mods_here);
            }
            i = close + 1;
            while i < n && chars[i] == '[' {
                let mc = find_matching_delim(&chars, i, '[', ']')?;
                let tag: String = chars[i + 1..mc].iter().collect();
                unlocalized_mods.push(parse_mod_tag(&tag, None)?);
                i = mc + 1;
            }
            continue;
        }
        if c.is_ascii_alphabetic() {
            let aa = c.to_ascii_uppercase() as u8;
            residues.push(aa);
            let mut mods_here = Vec::new();
            i += 1;
            while i < n && chars[i] == '[' {
                let close = find_matching_delim(&chars, i, '[', ']')?;
                let tag: String = chars[i + 1..close].iter().collect();
                mods_here.push(parse_mod_tag(&tag, Some(aa as char))?);
                i = close + 1;
            }
            residue_mods.push(mods_here);
        } else {
            return Err(ChemistryError::InvalidSyntax(format!(
                "unexpected char '{c}' at pos {i} in '{trimmed}'"
            )));
        }
    }

    if residues.is_empty() {
        return Err(ChemistryError::EmptySequence);
    }

    Ok(Peptidoform {
        residues,
        nterm_mods,
        cterm_mods,
        residue_mods,
        unlocalized_mods,
        labile_mods,
        global_mods,
        charge,
    })
}

pub(crate) fn parse_openms(input: &str) -> Result<Peptidoform, ChemistryError> {
    let s = input.trim();
    if s.is_empty() {
        return Err(ChemistryError::EmptySequence);
    }

    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut nterm_mods = Vec::new();
    let mut cterm_mods = Vec::new();
    let mut residues = Vec::with_capacity(n);
    let mut residue_mods: Vec<Vec<Modification>> = Vec::with_capacity(n);

    if i < n && chars[i] == '.' {
        i += 1;
    }
    while i < n && chars[i] == '(' {
        let close = find_matching_delim(&chars, i, '(', ')')?;
        let tag: String = chars[i + 1..close].iter().collect();
        nterm_mods.push(parse_mod_tag(&tag, None)?);
        i = close + 1;
    }
    if !nterm_mods.is_empty() && i < n && chars[i] == '-' {
        i += 1;
    }

    while i < n {
        let c = chars[i];
        if c == '.' {
            i += 1;
            if i < n && chars[i] == '(' {
                while i < n && chars[i] == '(' {
                    let close = find_matching_delim(&chars, i, '(', ')')?;
                    let tag: String = chars[i + 1..close].iter().collect();
                    cterm_mods.push(parse_mod_tag(&tag, None)?);
                    i = close + 1;
                }
                if i != n {
                    return Err(ChemistryError::InvalidSyntax(format!(
                        "C-terminal modification must appear at end of '{input}'"
                    )));
                }
            } else {
                return Err(ChemistryError::InvalidSyntax(format!(
                    "unexpected '.' at pos {} in '{input}'",
                    i - 1
                )));
            }
            continue;
        }
        if c == '-' && i + 1 < n && chars[i + 1] == '(' {
            i += 1;
            while i < n && chars[i] == '(' {
                let close = find_matching_delim(&chars, i, '(', ')')?;
                let tag: String = chars[i + 1..close].iter().collect();
                cterm_mods.push(parse_mod_tag(&tag, None)?);
                i = close + 1;
            }
            if i != n {
                return Err(ChemistryError::InvalidSyntax(format!(
                    "C-terminal modification must appear at end of '{input}'"
                )));
            }
            continue;
        }
        if c.is_ascii_alphabetic() {
            let aa = c.to_ascii_uppercase() as u8;
            residues.push(aa);
            let mut mods_here = Vec::new();
            i += 1;
            while i < n && chars[i] == '(' {
                let close = find_matching_delim(&chars, i, '(', ')')?;
                let tag: String = chars[i + 1..close].iter().collect();
                mods_here.push(parse_mod_tag(&tag, Some(aa as char))?);
                i = close + 1;
            }
            residue_mods.push(mods_here);
        } else {
            return Err(ChemistryError::InvalidSyntax(format!(
                "unexpected char '{c}' at pos {i} in '{input}'"
            )));
        }
    }

    if residues.is_empty() {
        return Err(ChemistryError::EmptySequence);
    }

    Ok(Peptidoform {
        residues,
        nterm_mods,
        cterm_mods,
        residue_mods,
        unlocalized_mods: Vec::new(),
        labile_mods: Vec::new(),
        global_mods: Vec::new(),
        charge: None,
    })
}
