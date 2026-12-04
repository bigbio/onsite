//! Streaming PSI `mzIdentML` (1.1 / 1.2) reader.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use onsite_core::chemistry::{ModDb, PeptideSequence, PHOSPHO_MASS};
use onsite_core::psm::{
    AdditionalScore, MetaValue, ModPosition, ModificationEntry, ProteinEvidence, ProteinRecord,
    PsmRecord,
};
use quick_xml::escape::unescape;
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;

use crate::idxml::extract_scan_strict;

use super::{
    attr_str, classify_score_cv, map_mzid_userparam_type, parse_bool, parse_rt_seconds, MzidError,
    META_HSB_HINT, META_SCORE_TYPE_HINT,
};

#[derive(Debug, Clone)]
struct ParsedMod {
    /// `None` = unlocalized, `0` = N-term, `1..=len` = residue, `len+1` = C-term.
    location: Option<usize>,
    residue: Option<char>,
    mass_delta: Option<f64>,
    unimod_acc: Option<String>,
    mod_name: Option<String>,
}

#[derive(Debug, Clone)]
struct ParsedPeptide {
    sequence: String,
    peptidoform: String,
    modifications: Vec<ModificationEntry>,
}

#[derive(Debug, Clone)]
struct ParsedPev {
    accession: String,
    aa_before: String,
    aa_after: String,
    start: i32,
    end: i32,
    is_decoy: bool,
}

struct PendingSii {
    charge: i32,
    experimental_mz: f64,
    calculated_mz: f64,
    peptide_ref: String,
    rank: i32,
    rt_override: f64,
    pev_refs: Vec<String>,
    best_score: Option<(u8, String, f64, bool)>,
    pep_value: f64,
    score_type_hint: Option<String>,
    hsb_hint: Option<bool>,
    additional_scores: Vec<AdditionalScore>,
    metavalues: Vec<MetaValue>,
}

struct PendingSir {
    spectrum_id: String,
    spectra_data_ref: String,
    spectrum_title: String,
    rt: f64,
    items: Vec<PendingSii>,
}

struct MzidReadState {
    reference_file_name: String,
    saw_root: bool,
    saw_root_close: bool,
    open_depth: usize,
    spectra_data_locations: HashMap<String, String>,
    dbseq_to_acc: HashMap<String, String>,
    dbseq_to_prot_idx: HashMap<String, usize>,
    proteins: Vec<ProteinRecord>,
    peptides: HashMap<String, ParsedPeptide>,
    pevs: HashMap<String, ParsedPev>,
    psms: Vec<PsmRecord>,
    cur_dbseq: Option<(String, ProteinRecord)>,
    in_dbseq_seq: bool,
    cur_pep_id: Option<String>,
    cur_pep_seq: String,
    cur_pep_mods: Vec<ParsedMod>,
    in_pep_seq: bool,
    cur_mod: Option<ParsedMod>,
    cur_sir: Option<PendingSir>,
    cur_sii: Option<PendingSii>,
    pid_idx: i32,
}

impl MzidReadState {
    fn new(reference_file_name: String) -> Self {
        Self {
            reference_file_name,
            saw_root: false,
            saw_root_close: false,
            open_depth: 0,
            spectra_data_locations: HashMap::new(),
            dbseq_to_acc: HashMap::new(),
            dbseq_to_prot_idx: HashMap::new(),
            proteins: Vec::new(),
            peptides: HashMap::new(),
            pevs: HashMap::new(),
            psms: Vec::new(),
            cur_dbseq: None,
            in_dbseq_seq: false,
            cur_pep_id: None,
            cur_pep_seq: String::new(),
            cur_pep_mods: Vec::new(),
            in_pep_seq: false,
            cur_mod: None,
            cur_sir: None,
            cur_sii: None,
            pid_idx: 0,
        }
    }

    fn register_spectra_data(&mut self, e: &BytesStart<'_>) {
        if let Some(id) = attr_str(e, b"id").filter(|s| !s.is_empty()) {
            let loc = attr_str(e, b"location")
                .or_else(|| attr_str(e, b"name"))
                .unwrap_or_default();
            if !loc.is_empty() && loc != "UNKNOWN" {
                self.spectra_data_locations.insert(id, loc);
            }
        }
    }

    fn handle_cv_param(&mut self, e: &BytesStart<'_>) {
        let acc = attr_str(e, b"accession").unwrap_or_default();
        let name = attr_str(e, b"name").unwrap_or_default();
        let value = attr_str(e, b"value").unwrap_or_default();
        let unit_acc = attr_str(e, b"unitAccession").unwrap_or_default();
        let unit_name = attr_str(e, b"unitName").unwrap_or_default();

        if let Some(m) = self.cur_mod.as_mut() {
            if acc == "MS:1001524" || acc == "MS:1000336" {
                return;
            }
            if acc.to_ascii_uppercase().starts_with("UNIMOD:") {
                m.unimod_acc = Some(acc.to_ascii_uppercase());
            } else if acc == "MS:1001460" && !value.is_empty() {
                m.mod_name = Some(value);
            } else if m.mod_name.is_none()
                && !name.is_empty()
                && !name.eq_ignore_ascii_case("unknown modification")
            {
                m.mod_name = Some(name);
            }
            return;
        }

        if let Some(sii) = self.cur_sii.as_mut() {
            apply_sii_cv_param(sii, acc, value, &unit_acc, &unit_name);
            return;
        }

        if let Some(sir) = self.cur_sir.as_mut() {
            if acc == "MS:1000894" || acc == "MS:1000016" {
                if let Some(rt) = parse_rt_seconds(&value, &unit_acc, &unit_name) {
                    sir.rt = rt;
                }
            } else if acc == "MS:1000796" && !value.is_empty() {
                sir.spectrum_title = value;
            }
            return;
        }

        if let Some((_, ref mut prot)) = self.cur_dbseq.as_mut() {
            if acc == "MS:1001088" && !value.is_empty() {
                prot.description = value;
            }
        }
    }

    fn handle_user_param(&mut self, e: &BytesStart<'_>) {
        let name = attr_str(e, b"name").unwrap_or_default();
        let value = attr_str(e, b"value").unwrap_or_default();
        let explicit_type = attr_str(e, b"type");
        let legacy_type = attr_str(e, b"unitName").filter(|u| {
            let lc = u.trim().to_ascii_lowercase();
            lc.starts_with("xsd:")
                || matches!(
                    lc.as_str(),
                    "double" | "float" | "int" | "integer" | "string"
                )
        });
        let unit_or_type = explicit_type.or(legacy_type);
        if name.is_empty() {
            return;
        }
        if let Some(m) = self.cur_mod.as_mut() {
            if m.mod_name.is_none() {
                m.mod_name = Some(name);
            }
            return;
        }
        if let Some(sii) = self.cur_sii.as_mut() {
            if name == META_SCORE_TYPE_HINT {
                sii.score_type_hint = Some(value);
                return;
            }
            if name == META_HSB_HINT {
                sii.hsb_hint = Some(parse_bool(&value, true));
                return;
            }
            let vtype = map_mzid_userparam_type(unit_or_type.as_deref());
            if name == "percolator_pep" && !sii.pep_value.is_finite() {
                if let Ok(v) = value.parse::<f64>() {
                    if v.is_finite() {
                        sii.pep_value = v;
                    }
                }
            }
            sii.metavalues.push(MetaValue {
                name,
                value,
                value_type: vtype.to_string(),
            });
        }
    }

    fn handle_start(&mut self, e: &BytesStart<'_>) {
        self.open_depth += 1;
        match e.local_name().as_ref() {
            "MzIdentML" => self.saw_root = true,
            "SpectraData" => self.register_spectra_data(e),
            "DBSequence" => {
                let id = attr_str(e, b"id").unwrap_or_default();
                let accession = attr_str(e, b"accession").unwrap_or_default();
                if !id.is_empty() && !accession.is_empty() {
                    self.dbseq_to_acc.insert(id.clone(), accession.clone());
                }
                self.cur_dbseq = Some((
                    id,
                    ProteinRecord {
                        accession,
                        score: 0.0,
                        rank: 0,
                        sequence: String::new(),
                        description: String::new(),
                        is_decoy: false,
                        run_identifier: "run1".to_string(),
                    },
                ));
            }
            "Seq" if self.cur_dbseq.is_some() => self.in_dbseq_seq = true,
            "Peptide" => {
                self.cur_pep_id = attr_str(e, b"id");
                self.cur_pep_seq.clear();
                self.cur_pep_mods.clear();
            }
            "PeptideSequence" if self.cur_pep_id.is_some() => self.in_pep_seq = true,
            "Modification" if self.cur_pep_id.is_some() => {
                self.cur_mod = Some(parse_mod_attrs(e));
            }
            "PeptideEvidence" => {
                register_pev(
                    e,
                    &self.dbseq_to_acc,
                    &mut self.pevs,
                    &self.dbseq_to_prot_idx,
                    &mut self.proteins,
                );
            }
            "SpectrumIdentificationResult" => {
                self.cur_sir = Some(PendingSir {
                    spectrum_id: attr_str(e, b"spectrumID").unwrap_or_default(),
                    spectra_data_ref: attr_str(e, b"spectraData_ref").unwrap_or_default(),
                    spectrum_title: String::new(),
                    rt: f64::NAN,
                    items: Vec::new(),
                });
            }
            "SpectrumIdentificationItem" if self.cur_sir.is_some() => {
                self.cur_sii = Some(parse_sii_attrs(e));
            }
            "PeptideEvidenceRef" => {
                if let Some(sii) = self.cur_sii.as_mut() {
                    if let Some(r) = attr_str(e, b"peptideEvidence_ref") {
                        sii.pev_refs.push(r);
                    }
                }
            }
            "cvParam" => self.handle_cv_param(e),
            "userParam" => self.handle_user_param(e),
            _ => {}
        }
    }

    fn handle_empty(&mut self, e: &BytesStart<'_>) {
        match e.local_name().as_ref() {
            "MzIdentML" => {
                self.saw_root = true;
                self.saw_root_close = true;
            }
            "SpectraData" => self.register_spectra_data(e),
            "DBSequence" => {
                let id = attr_str(e, b"id").unwrap_or_default();
                let accession = attr_str(e, b"accession").unwrap_or_default();
                if !id.is_empty() && !accession.is_empty() {
                    self.dbseq_to_acc.insert(id.clone(), accession.clone());
                }
                if !accession.is_empty() && accession != "UNKNOWN" {
                    let idx = self.proteins.len();
                    if !id.is_empty() {
                        self.dbseq_to_prot_idx.insert(id, idx);
                    }
                    self.proteins.push(ProteinRecord {
                        accession,
                        score: 0.0,
                        rank: 0,
                        sequence: String::new(),
                        description: String::new(),
                        is_decoy: false,
                        run_identifier: "run1".to_string(),
                    });
                }
            }
            "Modification" if self.cur_pep_id.is_some() => {
                self.cur_pep_mods.push(parse_mod_attrs(e));
            }
            "PeptideEvidence" => {
                register_pev(
                    e,
                    &self.dbseq_to_acc,
                    &mut self.pevs,
                    &self.dbseq_to_prot_idx,
                    &mut self.proteins,
                );
            }
            "PeptideEvidenceRef" => {
                if let Some(sii) = self.cur_sii.as_mut() {
                    if let Some(r) = attr_str(e, b"peptideEvidence_ref") {
                        sii.pev_refs.push(r);
                    }
                }
            }
            "cvParam" => self.handle_cv_param(e),
            "userParam" => self.handle_user_param(e),
            _ => {}
        }
    }

    fn handle_end(&mut self, name: &str) {
        self.open_depth = self.open_depth.saturating_sub(1);
        match name {
            "MzIdentML" => {
                if self.open_depth == 0 {
                    self.saw_root_close = true;
                }
            }
            "Seq" => self.in_dbseq_seq = false,
            "DBSequence" => {
                if let Some((dbseq_id, prot)) = self.cur_dbseq.take() {
                    if !prot.accession.is_empty() && prot.accession != "UNKNOWN" {
                        let idx = self.proteins.len();
                        if !dbseq_id.is_empty() {
                            self.dbseq_to_prot_idx.insert(dbseq_id, idx);
                        }
                        self.proteins.push(prot);
                    }
                }
            }
            "PeptideSequence" => self.in_pep_seq = false,
            "Modification" => {
                if let Some(m) = self.cur_mod.take() {
                    self.cur_pep_mods.push(m);
                }
            }
            "Peptide" => {
                if let Some(pid) = self.cur_pep_id.take() {
                    let (pf, mods) =
                        build_peptidoform_and_mods(&self.cur_pep_seq, &self.cur_pep_mods);
                    self.peptides.insert(
                        pid,
                        ParsedPeptide {
                            sequence: self.cur_pep_seq.clone(),
                            peptidoform: pf,
                            modifications: mods,
                        },
                    );
                }
            }
            "SpectrumIdentificationItem" => {
                if let Some(sii) = self.cur_sii.take() {
                    if let Some(sir) = self.cur_sir.as_mut() {
                        sir.items.push(sii);
                    }
                }
            }
            "SpectrumIdentificationResult" => {
                if let Some(sir) = self.cur_sir.take() {
                    self.finish_sir(sir);
                }
            }
            _ => {}
        }
    }

    fn finish_sir(&mut self, sir: PendingSir) {
        let ref_file = self
            .spectra_data_locations
            .get(&sir.spectra_data_ref)
            .cloned()
            .unwrap_or_else(|| self.reference_file_name.clone());

        let mut spectrum_reference = sir.spectrum_id.clone();
        let mut scan = extract_scan_strict(&spectrum_reference);
        if scan < 0 && !sir.spectrum_title.is_empty() {
            let title_scan = extract_scan_strict(&sir.spectrum_title);
            if title_scan >= 0 {
                scan = title_scan;
                if spectrum_reference.is_empty() {
                    spectrum_reference = sir.spectrum_title.clone();
                }
            }
        }

        let mut used_hit_indices: HashSet<i32> = HashSet::new();
        for (hit_pos, sii) in sir.items.into_iter().enumerate() {
            let (sequence, peptidoform, parsed_mods) = self
                .peptides
                .get(&sii.peptide_ref)
                .map(|p| {
                    (
                        p.sequence.clone(),
                        p.peptidoform.clone(),
                        p.modifications.clone(),
                    )
                })
                .unwrap_or_default();

            let parsed_seq = PeptideSequence::parse(&peptidoform).ok();
            let modifications = if !parsed_mods.is_empty() {
                parsed_mods
            } else {
                parsed_seq
                    .as_ref()
                    .map(|s| s.to_idparquet_modifications(None))
                    .unwrap_or_default()
            };
            let calculated_mz = if sii.calculated_mz.is_finite() {
                sii.calculated_mz
            } else {
                parsed_seq
                    .as_ref()
                    .filter(|_| sii.charge > 0)
                    .and_then(|s| s.precursor_mz(sii.charge).ok())
                    .unwrap_or(f64::NAN)
            };

            let (protein_accessions, has_resolved_evidence, mut is_decoy) =
                resolve_sii_evidences(&sii.pev_refs, &self.pevs);
            let mut meta_by_name: HashMap<&str, &str> = HashMap::new();
            for mv in &sii.metavalues {
                meta_by_name.insert(mv.name.as_str(), mv.value.as_str());
                if mv.name == "target_decoy" && !has_resolved_evidence {
                    is_decoy = mv.value.trim().eq_ignore_ascii_case("decoy");
                }
            }

            let (score_type, score, higher_score_better) = resolve_sii_score(&sii, &meta_by_name);
            let pep = if sii.pep_value.is_finite() {
                sii.pep_value
            } else if score_type.eq_ignore_ascii_case("Posterior Error Probability") {
                score
            } else {
                f64::NAN
            };
            let rt = if sir.rt.is_finite() {
                sir.rt
            } else {
                sii.rt_override
            };
            let mut hit_idx = if sii.rank > 0 {
                sii.rank - 1
            } else {
                hit_pos as i32
            };
            while !used_hit_indices.insert(hit_idx) {
                hit_idx += 1;
            }

            let row_index = self.psms.len();
            self.psms.push(PsmRecord {
                row_index,
                sequence,
                peptidoform,
                modifications,
                precursor_charge: sii.charge,
                posterior_error_probability: pep,
                is_decoy,
                calculated_mz,
                observed_mz: sii.experimental_mz,
                reference_file_name: ref_file.clone(),
                scan,
                rt,
                spectrum_reference: spectrum_reference.clone(),
                score,
                score_type,
                higher_score_better,
                hit_index: hit_idx,
                search_rank: (sii.rank > 0).then_some(sii.rank),
                peptide_identification_index: self.pid_idx,
                psm_metavalues: sii.metavalues,
                spectrum_metavalues: Vec::new(),
                run_identifier: "run1".to_string(),
                additional_scores: sii.additional_scores,
                protein_accessions,
            });
        }
        self.pid_idx += 1;
    }
}

fn apply_sii_cv_param(
    sii: &mut PendingSii,
    acc: String,
    value: String,
    unit_acc: &str,
    unit_name: &str,
) {
    if acc == "MS:1000894" || acc == "MS:1000016" {
        if let Some(rt) = parse_rt_seconds(&value, unit_acc, unit_name) {
            sii.rt_override = rt;
        }
        return;
    }
    if let Some((canon_name, hsb, prio, is_pep)) = classify_score_cv(&acc) {
        if let Ok(val) = value.parse::<f64>() {
            if val.is_finite() {
                if is_pep && !sii.pep_value.is_finite() {
                    sii.pep_value = val;
                }
                sii.additional_scores.push(AdditionalScore {
                    score_name: canon_name.to_string(),
                    score_value: val,
                    higher_better: Some(hsb),
                });
                if sii
                    .best_score
                    .as_ref()
                    .is_none_or(|(bp, _, _, _)| prio < *bp)
                {
                    sii.best_score = Some((prio, canon_name.to_string(), val, hsb));
                }
            }
        }
    }
    if !acc.is_empty() && !value.is_empty() {
        let vtype = if value.parse::<f64>().is_ok()
            && matches!(
                acc.as_str(),
                "MS:1002252"
                    | "MS:1002253"
                    | "MS:1002255"
                    | "MS:1002256"
                    | "MS:1001493"
                    | "MS:1001491"
                    | "MS:1002056"
            ) {
            "double"
        } else {
            "string"
        };
        sii.metavalues.push(MetaValue {
            name: acc,
            value,
            value_type: vtype.to_string(),
        });
    }
}

fn parse_mod_attrs(e: &BytesStart<'_>) -> ParsedMod {
    ParsedMod {
        location: attr_str(e, b"location").and_then(|s| s.parse::<usize>().ok()),
        residue: attr_str(e, b"residues").and_then(|s| s.chars().next()),
        mass_delta: attr_str(e, b"monoisotopicMassDelta")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite()),
        unimod_acc: None,
        mod_name: None,
    }
}

fn parse_sii_attrs(e: &BytesStart<'_>) -> PendingSii {
    PendingSii {
        charge: attr_str(e, b"chargeState")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0),
        experimental_mz: attr_str(e, b"experimentalMassToCharge")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(f64::NAN),
        calculated_mz: attr_str(e, b"calculatedMassToCharge")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(f64::NAN),
        peptide_ref: attr_str(e, b"peptide_ref").unwrap_or_default(),
        rank: attr_str(e, b"rank")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(1),
        rt_override: f64::NAN,
        pev_refs: Vec::new(),
        best_score: None,
        pep_value: f64::NAN,
        score_type_hint: None,
        hsb_hint: None,
        additional_scores: Vec::new(),
        metavalues: Vec::new(),
    }
}

/// Apply the PSI-mzIdentML target/decoy rule: a PSM is a decoy only if all resolved
/// `PeptideEvidence` entries are decoys (shared target + decoy is a target).
fn resolve_sii_evidences(
    pev_refs: &[String],
    pevs: &HashMap<String, ParsedPev>,
) -> (Vec<ProteinEvidence>, bool, bool) {
    let mut saw_target = false;
    let mut saw_decoy = false;
    let mut protein_accessions = Vec::with_capacity(pev_refs.len());
    for pref in pev_refs {
        if let Some(pev) = pevs.get(pref) {
            if pev.is_decoy {
                saw_decoy = true;
            } else {
                saw_target = true;
            }
            if !pev.accession.is_empty() && pev.accession != "UNKNOWN" {
                protein_accessions.push(ProteinEvidence {
                    accession: pev.accession.clone(),
                    aa_before: pev.aa_before.clone(),
                    aa_after: pev.aa_after.clone(),
                    start: pev.start,
                    end: pev.end,
                });
            }
        }
    }
    (
        protein_accessions,
        saw_target || saw_decoy,
        saw_decoy && !saw_target,
    )
}

fn resolve_sii_score(sii: &PendingSii, meta_by_name: &HashMap<&str, &str>) -> (String, f64, bool) {
    let had_cv_score = sii.best_score.is_some();
    let (mut score_type, mut score, mut higher_score_better) =
        if let Some((_, ref st, sc, hsb)) = sii.best_score {
            (st.clone(), sc, hsb)
        } else if let Some(&v) = meta_by_name.get("Posterior Error Probability") {
            (
                "Posterior Error Probability".to_string(),
                v.parse::<f64>().unwrap_or(0.0),
                false,
            )
        } else {
            (
                "PSM-level search engine specific statistic".to_string(),
                0.0,
                true,
            )
        };

    if let Some(ref hint_st) = sii.score_type_hint {
        if !hint_st.is_empty() {
            score_type = hint_st.clone();
            if let Some(add) = sii
                .additional_scores
                .iter()
                .find(|a| a.score_name.eq_ignore_ascii_case(hint_st))
            {
                score = add.score_value;
            } else if let Some(&raw) = meta_by_name.get(hint_st.as_str()) {
                if let Ok(v) = raw.parse::<f64>() {
                    if v.is_finite() {
                        score = v;
                    }
                }
            }
        }
    } else if score_type == "PSM-level search engine specific statistic" {
        if meta_by_name.contains_key("PhosphoScore") {
            score_type = "PhosphoScore".to_string();
            higher_score_better = false;
        } else if meta_by_name.contains_key("PhosphoRSScore") {
            score_type = "PhosphoRSScore".to_string();
            higher_score_better = false;
        } else if meta_by_name.contains_key("onsite_combined_score") {
            score_type = "onsite_combined_score".to_string();
            higher_score_better = true;
        }
    }
    if let Some(hint_hsb) = sii.hsb_hint {
        higher_score_better = hint_hsb;
    }

    if !had_cv_score && score == 0.0 {
        if let Some(&raw) = meta_by_name.get(score_type.as_str()) {
            if let Ok(v) = raw.parse::<f64>() {
                if v.is_finite() {
                    score = v;
                }
            }
        }
    }
    if score_type.is_empty() {
        score_type = "score".to_string();
    }
    (score_type, score, higher_score_better)
}

fn resolve_mod_tag_and_name(db: &ModDb, m: &ParsedMod, aa: Option<char>) -> (String, String) {
    if let Some(ref acc) = m.unimod_acc {
        let name = acc
            .strip_prefix("UNIMOD:")
            .and_then(|n| n.parse::<u32>().ok())
            .and_then(|u| db.unimod_to_openms_name(u))
            .map(str::to_string)
            .or_else(|| m.mod_name.clone())
            .unwrap_or_else(|| acc.clone());
        return (acc.clone(), name);
    }
    if let Some(ref name) = m.mod_name {
        if name.eq_ignore_ascii_case("PhosphoDecoy") {
            return ("UNIMOD:99913".to_string(), "PhosphoDecoy".to_string());
        }
        if let Some(u) = db.openms_name_to_unimod(name) {
            return (u.to_string(), name.clone());
        }
    }
    if let Some(delta) = m.mass_delta {
        if aa == Some('A') && (delta - PHOSPHO_MASS).abs() < 0.01 {
            return ("UNIMOD:99913".to_string(), "PhosphoDecoy".to_string());
        }
        if let Some(entry) = db.lookup_by_mass_delta(delta, aa, 0.01) {
            if let Some(u) = entry.unimod_num {
                return (format!("UNIMOD:{u}"), entry.short_name.clone());
            }
            return (entry.short_name.clone(), entry.short_name.clone());
        }
        let s = format!("{delta:+.4}");
        return (s.clone(), s);
    }
    let fallback = m.mod_name.clone().unwrap_or_else(|| "Unknown".to_string());
    (fallback.clone(), fallback)
}

fn build_peptidoform_and_mods(
    sequence: &str,
    mods: &[ParsedMod],
) -> (String, Vec<ModificationEntry>) {
    let db = ModDb::global();
    let seq_bytes = sequence.as_bytes();
    let len = seq_bytes.len();

    let mut unlocalized: Vec<String> = Vec::new();
    let mut nterm_tags: Vec<String> = Vec::new();
    let mut cterm_tags: Vec<String> = Vec::new();
    let mut per_res: HashMap<usize, Vec<String>> = HashMap::new();

    let mut mod_order: Vec<String> = Vec::new();
    let mut mod_names: HashMap<String, String> = HashMap::new();
    let mut mod_positions: HashMap<String, Vec<ModPosition>> = HashMap::new();

    let mut push_mod_entry = |acc: &str, name: &str, pos_label: String| {
        if !mod_positions.contains_key(acc) {
            mod_order.push(acc.to_string());
            mod_names.insert(acc.to_string(), name.to_string());
        }
        mod_positions
            .entry(acc.to_string())
            .or_default()
            .push(ModPosition {
                position: pos_label,
                scores: None,
            });
    };

    for m in mods {
        match m.location {
            None => {
                let (tag, name) = resolve_mod_tag_and_name(db, m, m.residue);
                unlocalized.push(tag.clone());
                push_mod_entry(&tag, &name, "Unknown.0".to_string());
            }
            Some(0) => {
                let (tag, name) = resolve_mod_tag_and_name(db, m, None);
                nterm_tags.push(tag.clone());
                push_mod_entry(&tag, &name, "N-term.0".to_string());
            }
            Some(loc) if loc > len => {
                let (tag, name) = resolve_mod_tag_and_name(db, m, None);
                cterm_tags.push(tag.clone());
                push_mod_entry(&tag, &name, format!("C-term.{}", len + 1));
            }
            Some(loc) => {
                let idx = loc - 1;
                let aa = m.residue.or_else(|| Some(seq_bytes[idx] as char));
                let (tag, name) = resolve_mod_tag_and_name(db, m, aa);
                per_res.entry(idx).or_default().push(tag.clone());
                let res_ch = seq_bytes[idx] as char;
                push_mod_entry(&tag, &name, format!("{res_ch}.{loc}"));
            }
        }
    }

    let mut out = String::with_capacity(len + mods.len() * 14);
    for tag in &unlocalized {
        out.push('[');
        out.push_str(tag);
        out.push_str("]?");
    }
    if !nterm_tags.is_empty() {
        for tag in &nterm_tags {
            out.push('[');
            out.push_str(tag);
            out.push(']');
        }
        out.push('-');
    }
    for (i, &b) in seq_bytes.iter().enumerate() {
        out.push(b as char);
        if let Some(tags) = per_res.get(&i) {
            for tag in tags {
                out.push('[');
                out.push_str(tag);
                out.push(']');
            }
        }
    }
    if !cterm_tags.is_empty() {
        out.push('-');
        for tag in &cterm_tags {
            out.push('[');
            out.push_str(tag);
            out.push(']');
        }
    }

    let mod_entries: Vec<ModificationEntry> = mod_order
        .into_iter()
        .map(|acc| ModificationEntry {
            name: mod_names.remove(&acc).unwrap_or_else(|| acc.clone()),
            positions: mod_positions.remove(&acc).unwrap_or_default(),
            accession: acc,
        })
        .collect();

    (out, mod_entries)
}

fn register_pev(
    e: &BytesStart<'_>,
    dbseq_to_acc: &HashMap<String, String>,
    pevs: &mut HashMap<String, ParsedPev>,
    dbseq_to_prot_idx: &HashMap<String, usize>,
    proteins: &mut [ProteinRecord],
) {
    let id = match attr_str(e, b"id") {
        Some(v) if !v.is_empty() => v,
        _ => return,
    };
    let db_ref = attr_str(e, b"dBSequence_ref").unwrap_or_default();
    let accession = dbseq_to_acc
        .get(&db_ref)
        .cloned()
        .unwrap_or_else(|| db_ref.clone());
    let pre = attr_str(e, b"pre").unwrap_or_default();
    let post = attr_str(e, b"post").unwrap_or_default();
    let aa_before = match pre.as_str() {
        "-" => "[".to_string(),
        "?" => String::new(),
        other => other.to_string(),
    };
    let aa_after = match post.as_str() {
        "-" => "]".to_string(),
        "?" => String::new(),
        other => other.to_string(),
    };
    let start = attr_str(e, b"start")
        .and_then(|s| s.parse::<i32>().ok())
        .map(|v| if v > 0 { v - 1 } else { v })
        .unwrap_or(-1);
    let end = attr_str(e, b"end")
        .and_then(|s| s.parse::<i32>().ok())
        .map(|v| if v > 0 { v - 1 } else { v })
        .unwrap_or(-1);
    let is_decoy = attr_str(e, b"isDecoy")
        .map(|s| parse_bool(&s, false))
        .unwrap_or(false);
    if is_decoy {
        if let Some(&pidx) = dbseq_to_prot_idx.get(&db_ref) {
            proteins[pidx].is_decoy = true;
        }
    }
    pevs.insert(
        id,
        ParsedPev {
            accession,
            aa_before,
            aa_after,
            start,
            end,
            is_decoy,
        },
    );
}

fn append_seq_text(state: &mut MzidReadState, raw: &str) {
    let trimmed = raw.trim();
    if state.in_pep_seq {
        state.cur_pep_seq.push_str(trimmed);
    } else if state.in_dbseq_seq {
        if let Some((_, ref mut prot)) = state.cur_dbseq.as_mut() {
            prot.sequence.push_str(trimmed);
        }
    }
}

/// Read a PSI `mzIdentML` (1.1 / 1.2) file into `(psms, proteins)`.
pub fn read_mzid<P: AsRef<Path>>(
    path: P,
) -> Result<(Vec<PsmRecord>, Vec<ProteinRecord>), MzidError> {
    let path_ref = path.as_ref();
    let reference_file_name = path_ref
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let file = File::open(path_ref)?;
    let mut reader = Reader::from_reader(BufReader::new(file));
    reader.config_mut().trim_text(true);

    let mut buf = Vec::with_capacity(8 * 1024);
    let mut state = MzidReadState::new(reference_file_name);

    loop {
        buf.clear();
        match reader.read_event_into(&mut buf)? {
            Event::Start(ref e) => state.handle_start(e),
            Event::Empty(ref e) => state.handle_empty(e),
            Event::Text(e) => {
                if state.in_pep_seq || state.in_dbseq_seq {
                    let raw = e.as_ref();
                    let decoded = unescape(raw).unwrap_or(std::borrow::Cow::Borrowed(raw));
                    append_seq_text(&mut state, &decoded);
                }
            }
            Event::GeneralRef(e) => {
                if state.in_pep_seq || state.in_dbseq_seq {
                    if let Ok(Some(ch)) = e.resolve_char_ref() {
                        let mut char_buf = [0u8; 4];
                        append_seq_text(&mut state, ch.encode_utf8(&mut char_buf));
                    } else if let Some(ent) = quick_xml::escape::resolve_xml_entity(e.as_ref()) {
                        append_seq_text(&mut state, ent);
                    }
                }
            }
            Event::CData(e) => {
                if state.in_pep_seq || state.in_dbseq_seq {
                    append_seq_text(&mut state, e.as_ref());
                }
            }
            Event::End(ref e) => state.handle_end(e.local_name().as_ref()),
            Event::Eof => break,
            _ => {}
        }
    }

    if !state.saw_root {
        return Err(MzidError::InvalidMzid(
            "missing <MzIdentML> root element".to_string(),
        ));
    }
    if !state.saw_root_close
        || state.open_depth != 0
        || state.cur_dbseq.is_some()
        || state.cur_pep_id.is_some()
        || state.cur_mod.is_some()
        || state.cur_sir.is_some()
        || state.cur_sii.is_some()
    {
        return Err(MzidError::InvalidMzid(
            "unexpected EOF inside unclosed XML element".to_string(),
        ));
    }

    Ok((state.psms, state.proteins))
}
