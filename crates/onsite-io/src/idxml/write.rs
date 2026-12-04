//! Streaming OpenMS `idXML` 1.5 writer.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use onsite_core::chemistry::{unimod_to_openms_notation, PeptideSequence};
use onsite_core::psm::{ProteinRecord, PsmRecord};

use super::{
    clean_xml_escape, sanitize_flank_token, sanitize_float_str, sanitize_xml_float,
    to_idxml_param_type, IdXmlError,
};

struct ProteinHitEntry {
    id: String,
    accession: String,
    score: f64,
    sequence: String,
    is_decoy: bool,
}

/// Write PSMs and proteins to an OpenMS-compatible `IdXML` 1.5 file.
pub fn write_idxml<P: AsRef<Path>>(
    path: P,
    psms: &[PsmRecord],
    proteins: &[ProteinRecord],
) -> Result<(), IdXmlError> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path.as_ref())?;
    let mut w = BufWriter::new(file);

    let main_score_type = psms
        .iter()
        .find(|p| !p.score_type.is_empty())
        .map(|p| p.score_type.as_str())
        .unwrap_or("score");
    let main_hsb = psms.first().map(|p| p.higher_score_better).unwrap_or(false);
    let (acc_to_id, prot_list) = collect_unique_proteins(psms, proteins);

    write_header(&mut w, main_score_type, main_hsb, &prot_list)?;

    let mut groups: BTreeMap<(&str, i32), Vec<&PsmRecord>> = BTreeMap::new();
    for psm in psms {
        groups
            .entry((
                psm.run_identifier.as_str(),
                psm.peptide_identification_index,
            ))
            .or_default()
            .push(psm);
    }

    for (_key, mut hits) in groups {
        hits.sort_by_key(|h| h.hit_index);
        write_peptide_identification(&mut w, &hits, &acc_to_id)?;
    }

    writeln!(w, "\t</IdentificationRun>")?;
    writeln!(w, "</IdXML>")?;
    w.flush()?;
    Ok(())
}

fn collect_unique_proteins(
    psms: &[PsmRecord],
    proteins: &[ProteinRecord],
) -> (HashMap<String, String>, Vec<ProteinHitEntry>) {
    let mut acc_to_id: HashMap<String, String> = HashMap::new();
    let mut prot_list: Vec<ProteinHitEntry> = Vec::new();
    for p in proteins {
        if !p.accession.is_empty() && !acc_to_id.contains_key(&p.accession) {
            let id = format!("PH_{}", prot_list.len());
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
                let id = format!("PH_{}", prot_list.len());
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

fn write_header<W: Write>(
    w: &mut W,
    main_score_type: &str,
    main_hsb: bool,
    prot_list: &[ProteinHitEntry],
) -> Result<(), IdXmlError> {
    writeln!(w, r#"<?xml version="1.0" encoding="UTF-8"?>"#)?;
    writeln!(
        w,
        r#"<?xml-stylesheet type="text/xsl" href="https://www.openms.de/xml-stylesheet/IdXML.xsl" ?>"#
    )?;
    writeln!(
        w,
        r#"<IdXML version="1.5" xsi:noNamespaceSchemaLocation="https://www.openms.de/xml-schema/IdXML_1_5.xsd" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">"#
    )?;
    writeln!(
        w,
        "\t<SearchParameters id=\"SP_0\" db=\"\" db_version=\"\" taxonomy=\"\" mass_type=\"monoisotopic\" charges=\"\" enzyme=\"unknown_enzyme\" missed_cleavages=\"0\" precursor_peak_tolerance=\"0\" precursor_peak_tolerance_ppm=\"false\" peak_mass_tolerance=\"0\" peak_mass_tolerance_ppm=\"false\" >"
    )?;
    writeln!(w, "\t</SearchParameters>")?;
    writeln!(
        w,
        "\t<IdentificationRun date=\"1970-01-01T00:00:00\" search_engine=\"\" search_engine_version=\"\" search_parameters_ref=\"SP_0\" >"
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
    if !first.spectrum_reference.trim().is_empty() {
        write!(
            w,
            " spectrum_reference=\"{}\"",
            clean_xml_escape(first.spectrum_reference.trim())
        )?;
    }
    writeln!(w, " >")?;

    for hit in hits {
        write_peptide_hit(w, hit, st, acc_to_id)?;
    }

    for mv in &first.spectrum_metavalues {
        if mv.name.is_empty() || mv.name == "spectrum_reference" {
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
