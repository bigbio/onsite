//! Streaming OpenMS `idXML` 1.5 reader.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use onsite_core::chemistry::{openms_to_unimod_notation, PeptideSequence};
use onsite_core::psm::{MetaValue, ProteinEvidence, ProteinRecord, PsmRecord};
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;

use super::{attr_str, extract_scan_strict, map_idxml_param_type, parse_bool, IdXmlError};

struct PendingPeptideId {
    score_type: String,
    higher_score_better: bool,
    rt: f64,
    observed_mz: f64,
    spectrum_reference: String,
    spectrum_metavalues: Vec<MetaValue>,
    hits: Vec<PendingHit>,
}

struct PendingHit {
    score: f64,
    openms_sequence: String,
    charge: i32,
    aa_before: String,
    aa_after: String,
    start: String,
    end: String,
    protein_refs: String,
    metavalues: Vec<MetaValue>,
}

struct ReadState {
    reference_file_name: String,
    saw_root: bool,
    run_index: usize,
    current_run_id: String,
    seen_run_ids: HashSet<String>,
    prot_id_to_acc: HashMap<String, String>,
    proteins: Vec<ProteinRecord>,
    psms: Vec<PsmRecord>,
    in_protein_hit: Option<ProteinRecord>,
    current_pid: Option<PendingPeptideId>,
    current_hit: Option<PendingHit>,
    pid_idx: i32,
}

impl ReadState {
    fn new(reference_file_name: String) -> Self {
        Self {
            reference_file_name,
            saw_root: false,
            run_index: 0,
            current_run_id: String::from("run0"),
            seen_run_ids: HashSet::new(),
            prot_id_to_acc: HashMap::new(),
            proteins: Vec::new(),
            psms: Vec::new(),
            in_protein_hit: None,
            current_pid: None,
            current_hit: None,
            pid_idx: 0,
        }
    }

    fn handle_user_param(&mut self, e: &BytesStart<'_>) {
        let name = attr_str(e, b"name").unwrap_or_default();
        let value = attr_str(e, b"value").unwrap_or_default();
        let vtype = attr_str(e, b"type")
            .map(|t| map_idxml_param_type(&t))
            .unwrap_or("string");
        if name.is_empty() {
            return;
        }
        if let Some(hit) = self.current_hit.as_mut() {
            hit.metavalues.push(MetaValue {
                name,
                value,
                value_type: vtype.to_string(),
            });
        } else if let Some(pid) = self.current_pid.as_mut() {
            if name == "spectrum_reference" {
                if pid.spectrum_reference.is_empty() {
                    pid.spectrum_reference = value;
                }
            } else {
                pid.spectrum_metavalues.push(MetaValue {
                    name,
                    value,
                    value_type: vtype.to_string(),
                });
            }
        } else if let Some(prot) = self.in_protein_hit.as_mut() {
            if name == "target_decoy" {
                prot.is_decoy = value.trim().eq_ignore_ascii_case("decoy");
            }
        }
    }

    fn start_identification_run(&mut self, e: &BytesStart<'_>) {
        self.run_index += 1;
        self.prot_id_to_acc.clear();
        let base = attr_str(e, b"search_parameters_ref")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("run{}", self.run_index));
        self.current_run_id = if self.seen_run_ids.insert(base.clone()) {
            base
        } else {
            let mut suffix = self.run_index;
            loop {
                let candidate = format!("{base}_run{suffix}");
                if self.seen_run_ids.insert(candidate.clone()) {
                    break candidate;
                }
                suffix += 1;
            }
        };
    }

    fn parse_protein_hit(&mut self, e: &BytesStart<'_>) -> ProteinRecord {
        let id = attr_str(e, b"id").unwrap_or_default();
        let accession = attr_str(e, b"accession").unwrap_or_default();
        let score = attr_str(e, b"score")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let sequence = attr_str(e, b"sequence").unwrap_or_default();
        if !id.is_empty() && !accession.is_empty() {
            self.prot_id_to_acc.insert(id, accession.clone());
        }
        ProteinRecord {
            accession,
            score,
            rank: 0,
            sequence,
            description: String::new(),
            is_decoy: false,
            run_identifier: self.current_run_id.clone(),
        }
    }

    fn parse_peptide_hit(e: &BytesStart<'_>) -> PendingHit {
        PendingHit {
            score: attr_str(e, b"score")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
            openms_sequence: attr_str(e, b"sequence").unwrap_or_default(),
            charge: attr_str(e, b"charge")
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0),
            aa_before: attr_str(e, b"aa_before").unwrap_or_default(),
            aa_after: attr_str(e, b"aa_after").unwrap_or_default(),
            start: attr_str(e, b"start").unwrap_or_default(),
            end: attr_str(e, b"end").unwrap_or_default(),
            protein_refs: attr_str(e, b"protein_refs").unwrap_or_default(),
            metavalues: Vec::new(),
        }
    }

    fn finish_peptide_id(&mut self, pid: PendingPeptideId) {
        let scan = extract_scan_strict(&pid.spectrum_reference);
        for (hit_idx, hit) in pid.hits.into_iter().enumerate() {
            let parsed_seq = PeptideSequence::from_openms(&hit.openms_sequence)
                .or_else(|_| PeptideSequence::parse(&hit.openms_sequence))
                .ok();
            let peptidoform = parsed_seq
                .as_ref()
                .map(|s| s.to_proforma_unimod())
                .unwrap_or_else(|| openms_to_unimod_notation(&hit.openms_sequence));
            let sequence = parsed_seq
                .as_ref()
                .map(|s| s.unmodified_string())
                .unwrap_or_else(|| strip_mods_fallback(&hit.openms_sequence));
            let modifications = parsed_seq
                .as_ref()
                .map(|s| s.to_idparquet_modifications(None))
                .unwrap_or_default();
            let calculated_mz = parsed_seq
                .as_ref()
                .filter(|_| hit.charge > 0)
                .and_then(|s| s.precursor_mz(hit.charge).ok())
                .unwrap_or(f64::NAN);

            let mut is_decoy = false;
            let mut pep_val = f64::NAN;
            for mv in &hit.metavalues {
                if mv.name == "target_decoy" {
                    is_decoy = mv.value.trim().eq_ignore_ascii_case("decoy");
                } else if mv.name == "percolator_pep" {
                    if let Ok(v) = mv.value.trim().parse::<f64>() {
                        if v.is_finite() {
                            pep_val = v;
                        }
                    }
                }
            }
            if !pep_val.is_finite()
                && pid
                    .score_type
                    .eq_ignore_ascii_case("Posterior Error Probability")
            {
                pep_val = hit.score;
            }

            let mut ref_file = self.reference_file_name.clone();
            for mv in &pid.spectrum_metavalues {
                if mv.name == "spectra_data" && !mv.value.trim().is_empty() {
                    ref_file = mv.value.trim().to_string();
                }
            }
            let protein_accessions = resolve_protein_evidences(&hit, &self.prot_id_to_acc);
            let row_index = self.psms.len();
            self.psms.push(PsmRecord {
                row_index,
                sequence,
                peptidoform,
                modifications,
                precursor_charge: hit.charge,
                posterior_error_probability: pep_val,
                is_decoy,
                calculated_mz,
                observed_mz: pid.observed_mz,
                reference_file_name: ref_file,
                scan,
                rt: pid.rt,
                spectrum_reference: pid.spectrum_reference.clone(),
                score: hit.score,
                score_type: pid.score_type.clone(),
                higher_score_better: pid.higher_score_better,
                hit_index: hit_idx as i32,
                search_rank: None,
                peptide_identification_index: self.pid_idx,
                psm_metavalues: hit.metavalues,
                spectrum_metavalues: pid.spectrum_metavalues.clone(),
                run_identifier: self.current_run_id.clone(),
                additional_scores: Vec::new(),
                protein_accessions,
            });
        }
        self.pid_idx += 1;
    }
}

fn resolve_protein_evidences(
    hit: &PendingHit,
    prot_id_to_acc: &HashMap<String, String>,
) -> Vec<ProteinEvidence> {
    let refs: Vec<&str> = hit.protein_refs.split_whitespace().collect();
    let befores: Vec<&str> = hit.aa_before.split_whitespace().collect();
    let afters: Vec<&str> = hit.aa_after.split_whitespace().collect();
    let starts: Vec<&str> = hit.start.split_whitespace().collect();
    let ends: Vec<&str> = hit.end.split_whitespace().collect();
    let mut out = Vec::with_capacity(refs.len());
    for (i, pref) in refs.iter().enumerate() {
        let acc = prot_id_to_acc
            .get(*pref)
            .cloned()
            .unwrap_or_else(|| (*pref).to_string());
        out.push(ProteinEvidence {
            accession: acc,
            aa_before: befores.get(i).copied().unwrap_or("").to_string(),
            aa_after: afters.get(i).copied().unwrap_or("").to_string(),
            start: starts
                .get(i)
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(-1),
            end: ends
                .get(i)
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(-1),
        });
    }
    out
}

fn strip_mods_fallback(openms: &str) -> String {
    let mut out = String::with_capacity(openms.len());
    let mut depth = 0usize;
    for c in openms.chars() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth = depth.saturating_sub(1),
            _ if depth == 0 && c.is_ascii_alphabetic() => out.push(c.to_ascii_uppercase()),
            _ => {}
        }
    }
    out
}

/// Read an OpenMS `idXML` file into `(psms, proteins)`.
pub fn read_idxml<P: AsRef<Path>>(
    path: P,
) -> Result<(Vec<PsmRecord>, Vec<ProteinRecord>), IdXmlError> {
    let path_ref = path.as_ref();
    let reference_file_name = path_ref
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let file = File::open(path_ref)?;
    let mut reader = Reader::from_reader(BufReader::new(file));
    reader.config_mut().trim_text(true);

    let mut buf = Vec::with_capacity(8 * 1024);
    let mut state = ReadState::new(reference_file_name);
    let mut open_depth: usize = 0;
    let mut saw_root_close = false;

    loop {
        buf.clear();
        match reader.read_event_into(&mut buf)? {
            Event::Start(ref e) => {
                open_depth += 1;
                match e.local_name().as_ref() {
                    "IdXML" => state.saw_root = true,
                    "IdentificationRun" => state.start_identification_run(e),
                    "ProteinHit" => state.in_protein_hit = Some(state.parse_protein_hit(e)),
                    "PeptideIdentification" => {
                        state.current_pid = Some(PendingPeptideId {
                            score_type: attr_str(e, b"score_type").unwrap_or_default(),
                            higher_score_better: attr_str(e, b"higher_score_better")
                                .map(|s| parse_bool(&s, true))
                                .unwrap_or(true),
                            rt: attr_str(e, b"RT")
                                .and_then(|s| s.parse::<f64>().ok())
                                .filter(|v| *v > -1e30 && v.is_finite())
                                .unwrap_or(f64::NAN),
                            observed_mz: attr_str(e, b"MZ")
                                .and_then(|s| s.parse::<f64>().ok())
                                .filter(|v| *v > -1e30 && v.is_finite())
                                .unwrap_or(f64::NAN),
                            spectrum_reference: attr_str(e, b"spectrum_reference")
                                .unwrap_or_default(),
                            spectrum_metavalues: Vec::new(),
                            hits: Vec::new(),
                        });
                    }
                    "PeptideHit" => state.current_hit = Some(ReadState::parse_peptide_hit(e)),
                    "UserParam" => state.handle_user_param(e),
                    _ => {}
                }
            }
            Event::Empty(ref e) => match e.local_name().as_ref() {
                "IdXML" => {
                    state.saw_root = true;
                    saw_root_close = true;
                }
                "ProteinHit" => {
                    let prot = state.parse_protein_hit(e);
                    if !prot.accession.is_empty() {
                        state.proteins.push(prot);
                    }
                }
                "PeptideHit" => {
                    let hit = ReadState::parse_peptide_hit(e);
                    if let Some(pid) = state.current_pid.as_mut() {
                        pid.hits.push(hit);
                    }
                }
                "UserParam" => state.handle_user_param(e),
                _ => {}
            },
            Event::End(ref e) => {
                open_depth = open_depth.saturating_sub(1);
                match e.local_name().as_ref() {
                    "IdXML" => {
                        if open_depth == 0 {
                            saw_root_close = true;
                        }
                    }
                    "ProteinHit" => {
                        if let Some(prot) = state.in_protein_hit.take() {
                            if !prot.accession.is_empty() {
                                state.proteins.push(prot);
                            }
                        }
                    }
                    "PeptideHit" => {
                        if let Some(hit) = state.current_hit.take() {
                            if let Some(pid) = state.current_pid.as_mut() {
                                pid.hits.push(hit);
                            }
                        }
                    }
                    "PeptideIdentification" => {
                        if let Some(pid) = state.current_pid.take() {
                            state.finish_peptide_id(pid);
                        }
                    }
                    _ => {}
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }

    if !state.saw_root {
        return Err(IdXmlError::InvalidIdXml(
            "missing <IdXML> root element".to_string(),
        ));
    }
    if !saw_root_close
        || open_depth != 0
        || state.in_protein_hit.is_some()
        || state.current_pid.is_some()
        || state.current_hit.is_some()
    {
        return Err(IdXmlError::InvalidIdXml(
            "unexpected EOF inside unclosed XML element".to_string(),
        ));
    }

    Ok((state.psms, state.proteins))
}
