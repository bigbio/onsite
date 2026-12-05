//! Streaming OpenMS `idXML` 1.5 writer.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use onsite_core::chemistry::{unimod_to_openms_notation, PeptideSequence};
use onsite_core::psm::{ProteinRecord, PsmRecord};

use super::{
    clean_xml_escape, create_xml_temp_file, sanitize_flank_token, sanitize_float_str,
    sanitize_xml_float, to_idxml_param_type, IdXmlError,
};

struct ProteinHitEntry {
    id: String,
    accession: String,
    score: f64,
    sequence: String,
    is_decoy: bool,
}

/// Write PSMs and proteins to an OpenMS-compatible `IdXML` 1.5 file atomically.
pub fn write_idxml<P: AsRef<Path>>(
    path: P,
    psms: &[PsmRecord],
    proteins: &[ProteinRecord],
) -> Result<(), IdXmlError> {
    let dest = path.as_ref();
    let (tmp_path, file) = create_xml_temp_file(dest)?;
    let write_res = (|| {
        let mut w = BufWriter::new(file);
        write_idxml_body(&mut w, psms, proteins)?;
        w.flush()?;
        Ok::<(), IdXmlError>(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, dest) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

fn write_idxml_body<W: Write>(
    w: &mut W,
    psms: &[PsmRecord],
    proteins: &[ProteinRecord],
) -> Result<(), IdXmlError> {
    let mut run_order: Vec<String> = Vec::new();
    let mut run_seen: HashSet<String> = HashSet::new();
    let mut psms_by_run: HashMap<String, Vec<&PsmRecord>> = HashMap::new();
    let mut prots_by_run: HashMap<String, Vec<&ProteinRecord>> = HashMap::new();

    for p in proteins {
        let rid = if p.run_identifier.is_empty() {
            "SP_0".to_string()
        } else {
            p.run_identifier.clone()
        };
        if run_seen.insert(rid.clone()) {
            run_order.push(rid.clone());
        }
        prots_by_run.entry(rid).or_default().push(p);
    }
    for psm in psms {
        let rid = if psm.run_identifier.is_empty() {
            "SP_0".to_string()
        } else {
            psm.run_identifier.clone()
        };
        if run_seen.insert(rid.clone()) {
            run_order.push(rid.clone());
        }
        psms_by_run.entry(rid).or_default().push(psm);
    }
    if run_order.is_empty() {
        run_order.push("SP_0".to_string());
    }

    writeln!(w, r#"<?xml version="1.0" encoding="UTF-8"?>"#)?;
    writeln!(
        w,
        r#"<?xml-stylesheet type="text/xsl" href="https://www.openms.de/xml-stylesheet/IdXML.xsl" ?>"#
    )?;
    writeln!(
        w,
        r#"<IdXML version="1.5" xsi:noNamespaceSchemaLocation="https://www.openms.de/xml-schema/IdXML_1_5.xsd" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">"#
    )?;

    let mut sp_ids: Vec<(String, String)> = Vec::with_capacity(run_order.len());
    let mut used_sp_ids: HashSet<String> = HashSet::new();
    for (idx, rid) in run_order.iter().enumerate() {
        let base_sp = if !rid.is_empty()
            && rid
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            && rid.as_bytes()[0].is_ascii_alphabetic()
        {
            rid.clone()
        } else {
            format!("SP_{idx}")
        };
        let sp_id = if used_sp_ids.insert(base_sp.clone()) {
            base_sp
        } else {
            let mut n = idx;
            loop {
                let cand = format!("SP_{n}");
                if used_sp_ids.insert(cand.clone()) {
                    break cand;
                }
                n += 1;
            }
        };
        writeln!(
            w,
            "\t<SearchParameters id=\"{}\" db=\"\" db_version=\"\" taxonomy=\"\" mass_type=\"monoisotopic\" charges=\"\" enzyme=\"unknown_enzyme\" missed_cleavages=\"0\" precursor_peak_tolerance=\"0\" precursor_peak_tolerance_ppm=\"false\" peak_mass_tolerance=\"0\" peak_mass_tolerance_ppm=\"false\" >",
            clean_xml_escape(&sp_id)
        )?;
        writeln!(w, "\t</SearchParameters>")?;
        sp_ids.push((rid.clone(), sp_id));
    }

    let mut next_ph_id = 0usize;
    for (rid, sp_id) in sp_ids {
        let run_psms = psms_by_run.get(&rid).map(Vec::as_slice).unwrap_or(&[]);
        let run_prots = prots_by_run.get(&rid).map(Vec::as_slice).unwrap_or(&[]);
        let main_score_type = run_psms
            .iter()
            .find(|p| !p.score_type.is_empty())
            .map(|p| p.score_type.as_str())
            .unwrap_or("score");
        let main_hsb = run_psms
            .first()
            .map(|p| p.higher_score_better)
            .unwrap_or(false);
        let (acc_to_id, prot_list) = collect_unique_proteins(run_psms, run_prots, &mut next_ph_id);

        write_run_header(w, &sp_id, main_score_type, main_hsb, &prot_list)?;

        let mut groups: BTreeMap<(&str, i32, String), Vec<&PsmRecord>> = BTreeMap::new();
        for &psm in run_psms {
            let eff_spec_ref = if !psm.spectrum_reference.trim().is_empty() {
                psm.spectrum_reference.trim().to_string()
            } else if psm.scan >= 0 {
                format!("scan={}", psm.scan)
            } else {
                String::new()
            };
            groups
                .entry((
                    psm.reference_file_name.as_str(),
                    psm.peptide_identification_index,
                    eff_spec_ref,
                ))
                .or_default()
                .push(psm);
        }

        for (_key, mut hits) in groups {
            hits.sort_by_key(|h| h.hit_index);
            write_peptide_identification(w, &hits, &acc_to_id)?;
        }

        writeln!(w, "\t</IdentificationRun>")?;
    }

    writeln!(w, "</IdXML>")?;
    Ok(())
}

fn collect_unique_proteins(
    psms: &[&PsmRecord],
    proteins: &[&ProteinRecord],
    next_ph_id: &mut usize,
) -> (HashMap<String, String>, Vec<ProteinHitEntry>) {
    let mut acc_to_id: HashMap<String, String> = HashMap::new();
    let mut prot_list: Vec<ProteinHitEntry> = Vec::new();
    for p in proteins {
        if !p.accession.is_empty() && !acc_to_id.contains_key(&p.accession) {
            let id = format!("PH_{}", *next_ph_id);
            *next_ph_id += 1;
            acc_to_id.insert(p.accession.clone(), id.clone());
            prot_list.push(ProteinHitEntry {
                id,
                accession: p.accession.clone(),
                score: sanitize_xml_float(p.score),
                sequence: p.sequence.clone(),
                is_decoy: p.is_decoy,
            });
        }
    }
    for psm in psms {
        for ev in &psm.protein_accessions {
            if !ev.accession.is_empty() && !acc_to_id.contains_key(&ev.accession) {
                let id = format!("PH_{}", *next_ph_id);
                *next_ph_id += 1;
                acc_to_id.insert(ev.accession.clone(), id.clone());
                prot_list.push(ProteinHitEntry {
                    id,
                    accession: ev.accession.clone(),
                    score: 0.0,
                    sequence: String::new(),
                    is_decoy: psm.is_decoy,
                });
            }
        }
    }
    (acc_to_id, prot_list)
}

fn write_run_header<W: Write>(
    w: &mut W,
    sp_id: &str,
    main_score_type: &str,
    main_hsb: bool,
    prot_list: &[ProteinHitEntry],
) -> Result<(), IdXmlError> {
    writeln!(
        w,
        "\t<IdentificationRun date=\"1970-01-01T00:00:00\" search_engine=\"\" search_engine_version=\"\" search_parameters_ref=\"{}\" >",
        clean_xml_escape(sp_id)
    )?;
    writeln!(
        w,
        "\t\t<ProteinIdentification score_type=\"{}\" higher_score_better=\"{}\" significance_threshold=\"0.0\" >",
        clean_xml_escape(main_score_type),
        if main_hsb { "true" } else { "false" }
    )?;
    for p in prot_list {
        writeln!(
            w,
            "\t\t\t<ProteinHit id=\"{}\" accession=\"{}\" score=\"{}\" sequence=\"{}\" >",
            clean_xml_escape(&p.id),
            clean_xml_escape(&p.accession),
            p.score,
            clean_xml_escape(&p.sequence),
        )?;
        if p.is_decoy {
            writeln!(
                w,
                "\t\t\t\t<UserParam type=\"string\" name=\"target_decoy\" value=\"decoy\"/>"
            )?;
        }
        writeln!(w, "\t\t\t</ProteinHit>")?;
    }
    writeln!(w, "\t\t</ProteinIdentification>")?;
    Ok(())
}

fn write_peptide_identification<W: Write>(
    w: &mut W,
    hits: &[&PsmRecord],
    acc_to_id: &HashMap<String, String>,
) -> Result<(), IdXmlError> {
    let first = hits[0];
    let st = if first.score_type.is_empty() {
        "score"
    } else {
        first.score_type.as_str()
    };
    write!(
        w,
        "\t\t<PeptideIdentification score_type=\"{}\" higher_score_better=\"{}\" significance_threshold=\"0.0\"",
        clean_xml_escape(st),
        if first.higher_score_better {
            "true"
        } else {
            "false"
        },
    )?;
    if first.observed_mz.is_finite() {
        write!(w, " MZ=\"{}\"", first.observed_mz)?;
    }
    if first.rt.is_finite() {
        write!(w, " RT=\"{}\"", first.rt)?;
    }
    let spec_ref_owned = if !first.spectrum_reference.trim().is_empty() {
        Some(first.spectrum_reference.trim().to_string())
    } else if first.scan >= 0 {
        Some(format!("scan={}", first.scan))
    } else {
        None
    };
    if let Some(ref sr) = spec_ref_owned {
        write!(w, " spectrum_reference=\"{}\"", clean_xml_escape(sr))?;
    }
    writeln!(w, " >")?;

    for hit in hits {
        write_peptide_hit(w, hit, st, acc_to_id)?;
    }

    let ref_file_trimmed = first.reference_file_name.trim();
    if !ref_file_trimmed.is_empty() {
        writeln!(
            w,
            "\t\t\t<UserParam type=\"string\" name=\"spectra_data\" value=\"{}\"/>",
            clean_xml_escape(ref_file_trimmed),
        )?;
    }

    for mv in &first.spectrum_metavalues {
        if mv.name.is_empty()
            || mv.name == "spectrum_reference"
            || (!ref_file_trimmed.is_empty() && mv.name == "spectra_data")
        {
            continue;
        }
        let xml_type = to_idxml_param_type(&mv.value_type);
        let val_str = if xml_type == "float" {
            sanitize_float_str(&mv.value)
        } else {
            mv.value.clone()
        };
        writeln!(
            w,
            "\t\t\t<UserParam type=\"{}\" name=\"{}\" value=\"{}\"/>",
            xml_type,
            clean_xml_escape(&mv.name),
            clean_xml_escape(&val_str),
        )?;
    }

    writeln!(w, "\t\t</PeptideIdentification>")?;
    Ok(())
}

fn write_peptide_hit<W: Write>(
    w: &mut W,
    hit: &PsmRecord,
    score_type: &str,
    acc_to_id: &HashMap<String, String>,
) -> Result<(), IdXmlError> {
    let openms_seq = match PeptideSequence::parse(&hit.peptidoform) {
        Ok(seq) => seq.to_openms_string(),
        Err(_) => unimod_to_openms_notation(&hit.peptidoform),
    };
    let safe_score = sanitize_xml_float(hit.score);
    write!(
        w,
        "\t\t\t<PeptideHit score=\"{}\" sequence=\"{}\" charge=\"{}\"",
        safe_score,
        clean_xml_escape(&openms_seq),
        hit.precursor_charge,
    )?;

    if !hit.protein_accessions.is_empty() {
        let mut refs = Vec::with_capacity(hit.protein_accessions.len());
        let mut befores = Vec::with_capacity(hit.protein_accessions.len());
        let mut afters = Vec::with_capacity(hit.protein_accessions.len());
        let mut starts = Vec::with_capacity(hit.protein_accessions.len());
        let mut ends = Vec::with_capacity(hit.protein_accessions.len());
        for ev in &hit.protein_accessions {
            if let Some(pid) = acc_to_id.get(&ev.accession) {
                refs.push(pid.as_str());
                befores.push(sanitize_flank_token(&ev.aa_before));
                afters.push(sanitize_flank_token(&ev.aa_after));
                starts.push(ev.start.to_string());
                ends.push(ev.end.to_string());
            }
        }
        if !refs.is_empty() {
            write!(
                w,
                " aa_before=\"{}\" aa_after=\"{}\" start=\"{}\" end=\"{}\" protein_refs=\"{}\"",
                clean_xml_escape(&befores.join(" ")),
                clean_xml_escape(&afters.join(" ")),
                starts.join(" "),
                ends.join(" "),
                clean_xml_escape(&refs.join(" ")),
            )?;
        }
    }
    writeln!(w, " >")?;

    let mut written_names: HashSet<&str> = HashSet::new();
    if score_type != "score" && !score_type.is_empty() {
        writeln!(
            w,
            "\t\t\t\t<UserParam type=\"float\" name=\"{}\" value=\"{}\"/>",
            clean_xml_escape(score_type),
            safe_score,
        )?;
        written_names.insert(score_type);
    }
    let has_finite_meta_pep = hit
        .psm_metavalues
        .iter()
        .rev()
        .find(|m| m.name == "percolator_pep")
        .and_then(|m| m.value.trim().parse::<f64>().ok())
        .is_some_and(|v| v.is_finite());
    if hit.posterior_error_probability.is_finite()
        && !score_type.eq_ignore_ascii_case("Posterior Error Probability")
        && !has_finite_meta_pep
    {
        writeln!(
            w,
            "\t\t\t\t<UserParam type=\"float\" name=\"percolator_pep\" value=\"{}\"/>",
            hit.posterior_error_probability,
        )?;
        written_names.insert("percolator_pep");
    }
    writeln!(
        w,
        "\t\t\t\t<UserParam type=\"string\" name=\"target_decoy\" value=\"{}\"/>",
        if hit.is_decoy { "decoy" } else { "target" },
    )?;
    written_names.insert("target_decoy");

    let mut last_idx: HashMap<&str, usize> = HashMap::new();
    for (idx, mv) in hit.psm_metavalues.iter().enumerate() {
        if !mv.name.is_empty() {
            last_idx.insert(mv.name.as_str(), idx);
        }
    }
    for (idx, mv) in hit.psm_metavalues.iter().enumerate() {
        if mv.name.is_empty()
            || written_names.contains(mv.name.as_str())
            || last_idx.get(mv.name.as_str()) != Some(&idx)
        {
            continue;
        }
        let xml_type = to_idxml_param_type(&mv.value_type);
        let val_str = if xml_type == "float" {
            sanitize_float_str(&mv.value)
        } else {
            mv.value.clone()
        };
        writeln!(
            w,
            "\t\t\t\t<UserParam type=\"{}\" name=\"{}\" value=\"{}\"/>",
            xml_type,
            clean_xml_escape(&mv.name),
            clean_xml_escape(&val_str),
        )?;
        written_names.insert(mv.name.as_str());
    }
    writeln!(w, "\t\t\t</PeptideHit>")?;
    Ok(())
}
