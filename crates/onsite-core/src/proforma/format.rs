//! ProForma 2.0, canonical ProForma UNIMOD, and OpenMS formatters for [`Peptidoform`]
//! [cite:leduc2022_proforma].

use std::collections::BTreeMap;

use crate::chemistry::ModDb;
use crate::proforma::{GlobalModTarget, LocalizationTag, ModKind, Modification, Peptidoform};

fn append_localization(out: &mut String, loc: &LocalizationTag) {
    if loc.group == "score" {
        if let Some(sc) = loc.score {
            out.push_str(&format!("|score={sc:.4}"));
        }
        return;
    }
    out.push('#');
    out.push_str(&loc.group);
    if let Some(sc) = loc.score {
        out.push_str(&format!("({sc:.4})"));
    }
}

pub(crate) fn format_mod_proforma(m: &Modification) -> String {
    let mut out = match &m.kind {
        ModKind::Cv { accession, .. } => accession.to_string(),
        ModKind::Named { name, .. } => name.to_string(),
        ModKind::MassDelta { raw, .. } => raw.clone(),
        ModKind::Formula { formula, .. } => format!("Formula:{formula}"),
        ModKind::Glycan { composition } => format!("Glycan:{composition}"),
        ModKind::Info { text } => {
            if text.starts_with('#') {
                return text.clone();
            }
            format!("INFO:{text}")
        }
    };
    if let Some(ref loc) = m.localization {
        append_localization(&mut out, loc);
    }
    out
}

pub(crate) fn format_mod_proforma_unimod(m: &Modification) -> String {
    if let Some(u) = m.unimod_accession() {
        return u.to_string();
    }
    match &m.kind {
        ModKind::Cv { accession, .. } => accession.to_string(),
        ModKind::Named { name, .. } => {
            let db = ModDb::global();
            db.openms_name_to_unimod(name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| name.to_string())
        }
        ModKind::MassDelta { raw, .. } => raw.clone(),
        ModKind::Formula { formula, .. } => format!("Formula:{formula}"),
        ModKind::Glycan { composition } => format!("Glycan:{composition}"),
        ModKind::Info { text } => {
            if text.starts_with('#') {
                text.clone()
            } else {
                format!("INFO:{text}")
            }
        }
    }
}

pub(crate) fn format_mod_openms(m: &Modification) -> String {
    match &m.kind {
        ModKind::Cv {
            name, accession, ..
        } => {
            if let Some(n) = name {
                return n.to_string();
            }
            if let Some(u) = m.unimod_accession() {
                if let Some(num) = u
                    .strip_prefix("UNIMOD:")
                    .and_then(|s| s.parse::<u32>().ok())
                {
                    if let Some(short) = ModDb::global().unimod_to_openms_name(num) {
                        return short.to_string();
                    }
                }
            }
            accession.to_string()
        }
        ModKind::Named { name, .. } => name.to_string(),
        ModKind::MassDelta {
            resolved_name, raw, ..
        } => resolved_name.as_deref().unwrap_or(raw.as_str()).to_string(),
        ModKind::Formula { formula, .. } => format!("Formula:{formula}"),
        ModKind::Glycan { composition } => format!("Glycan:{composition}"),
        ModKind::Info { text } => format!("INFO:{text}"),
    }
}

fn push_global_mods(out: &mut String, seq: &Peptidoform, prefer_unimod: bool) {
    for g in &seq.global_mods {
        out.push('<');
        match &g.target {
            GlobalModTarget::Isotope(iso) => out.push_str(iso),
            GlobalModTarget::Residues(res) => {
                if let Some(ref m) = g.modification {
                    out.push('[');
                    out.push_str(&if prefer_unimod {
                        format_mod_proforma_unimod(m)
                    } else {
                        format_mod_proforma(m)
                    });
                    out.push_str("]@");
                    for (idx, &b) in res.iter().enumerate() {
                        if idx > 0 {
                            out.push(',');
                        }
                        out.push(b as char);
                    }
                }
            }
            GlobalModTarget::NTerm(aa) => {
                if let Some(ref m) = g.modification {
                    out.push('[');
                    out.push_str(&if prefer_unimod {
                        format_mod_proforma_unimod(m)
                    } else {
                        format_mod_proforma(m)
                    });
                    out.push_str("]@N-term");
                    if let Some(b) = aa {
                        out.push(':');
                        out.push(*b as char);
                    }
                }
            }
            GlobalModTarget::CTerm(aa) => {
                if let Some(ref m) = g.modification {
                    out.push('[');
                    out.push_str(&if prefer_unimod {
                        format_mod_proforma_unimod(m)
                    } else {
                        format_mod_proforma(m)
                    });
                    out.push_str("]@C-term");
                    if let Some(b) = aa {
                        out.push(':');
                        out.push(*b as char);
                    }
                }
            }
        }
        out.push('>');
    }
}

pub(crate) fn format_peptidoform_proforma(seq: &Peptidoform, prefer_unimod: bool) -> String {
    let mut out = String::with_capacity(seq.residues.len() * 2 + 24);
    let fmt_tag = |m: &Modification| -> String {
        if prefer_unimod {
            format_mod_proforma_unimod(m)
        } else {
            format_mod_proforma(m)
        }
    };

    push_global_mods(&mut out, seq, prefer_unimod);

    for m in &seq.labile_mods {
        out.push('{');
        out.push_str(&fmt_tag(m));
        out.push('}');
    }
    for m in &seq.unlocalized_mods {
        out.push('[');
        out.push_str(&fmt_tag(m));
        out.push_str("]?");
    }
    if !seq.nterm_mods.is_empty() {
        for m in &seq.nterm_mods {
            out.push('[');
            out.push_str(&fmt_tag(m));
            out.push(']');
        }
        out.push('-');
    }
    for (idx, &aa) in seq.residues.iter().enumerate() {
        out.push(aa as char);
        if let Some(mods) = seq.residue_mods.get(idx) {
            for m in mods {
                out.push('[');
                out.push_str(&fmt_tag(m));
                out.push(']');
            }
        }
    }
    if !seq.cterm_mods.is_empty() {
        out.push('-');
        for m in &seq.cterm_mods {
            out.push('[');
            out.push_str(&fmt_tag(m));
            out.push(']');
        }
    }
    if let Some(z) = seq.charge {
        out.push('/');
        out.push_str(&z.to_string());
    }
    out
}

pub(crate) fn format_peptidoform_with_scores(
    seq: &Peptidoform,
    site_scores_0based: &BTreeMap<usize, f64>,
    group_prefix: &str,
) -> String {
    let mut out = String::with_capacity(seq.residues.len() * 3 + 24);
    push_global_mods(&mut out, seq, true);
    for m in &seq.labile_mods {
        out.push('{');
        out.push_str(&format_mod_proforma_unimod(m));
        out.push('}');
    }
    for m in &seq.unlocalized_mods {
        out.push('[');
        out.push_str(&format_mod_proforma_unimod(m));
        out.push_str("]?");
    }
    if !seq.nterm_mods.is_empty() {
        for m in &seq.nterm_mods {
            out.push('[');
            out.push_str(&format_mod_proforma_unimod(m));
            out.push(']');
        }
        out.push('-');
    }
    let mut group_idx = 0usize;
    for (idx, &aa) in seq.residues.iter().enumerate() {
        out.push(aa as char);
        let site_score = site_scores_0based.get(&idx).copied();
        if let Some(mods) = seq.residue_mods.get(idx) {
            for m in mods {
                out.push('[');
                out.push_str(&format_mod_proforma_unimod(m));
                if let Some(sc) = site_score {
                    if m.is_target_phospho(true) {
                        group_idx += 1;
                        out.push_str(&format!("#{group_prefix}{group_idx}({sc:.4})"));
                    }
                }
                out.push(']');
            }
        }
    }
    if !seq.cterm_mods.is_empty() {
        out.push('-');
        for m in &seq.cterm_mods {
            out.push('[');
            out.push_str(&format_mod_proforma_unimod(m));
            out.push(']');
        }
    }
    if let Some(z) = seq.charge {
        out.push('/');
        out.push_str(&z.to_string());
    }
    out
}

pub(crate) fn format_peptidoform_openms(seq: &Peptidoform) -> String {
    let mut out = String::with_capacity(seq.residues.len() * 2 + 16);
    for m in seq.nterm_mods.iter().chain(seq.global_nterm_mods()) {
        if m.is_info_only() {
            continue;
        }
        out.push('(');
        out.push_str(&format_mod_openms(m));
        out.push(')');
    }
    for (idx, &aa) in seq.residues.iter().enumerate() {
        out.push(aa as char);
        let inline = seq
            .residue_mods
            .get(idx)
            .map(|v| v.as_slice())
            .unwrap_or(&[]);
        for m in inline.iter().chain(seq.global_mods_for_residue(aa)) {
            if m.is_info_only() {
                continue;
            }
            out.push('(');
            out.push_str(&format_mod_openms(m));
            out.push(')');
        }
    }
    for m in seq.cterm_mods.iter().chain(seq.global_cterm_mods()) {
        if m.is_info_only() {
            continue;
        }
        out.push_str(".(");
        out.push_str(&format_mod_openms(m));
        out.push(')');
    }
    out
}
