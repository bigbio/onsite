//! Streaming PSI `mzIdentML` 1.1.0 writer interoperable with OpenMS `MzIdentMLFile`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use onsite_core::chemistry::{ModDb, Modification, PeptideSequence};
use onsite_core::psm::{ProteinRecord, PsmRecord};

use crate::idxml::{
    clean_xml_escape, create_xml_temp_file, sanitize_float_str, sanitize_xml_float,
};

use super::{
    classify_score_cv, score_type_to_cv, to_mzid_xsd_type, MzidError, META_HSB_HINT,
    META_SCORE_TYPE_HINT,
};

struct DbSeqEntry {
    id: String,
    accession: String,
    description: String,
    sequence: String,
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct PevKey {
    pep_id: String,
    db_id: String,
    pre: String,
    post: String,
    start: Option<i32>,
    end: Option<i32>,
    is_decoy: bool,
}

struct SpectraDataEntry {
    id: String,
    location: String,
    id_format_acc: &'static str,
    id_format_name: &'static str,
}

type SearchModKey = (u32, String, i64, char, u8);
type PeptideEntry = (String, String, Option<PeptideSequence>, Vec<String>);
type CollectedPeptides = (
    HashMap<String, String>,
    Vec<PeptideEntry>,
    BTreeSet<SearchModKey>,
);

struct CollectedMzid {
    db_seqs: Vec<DbSeqEntry>,
    pf_to_pepid: HashMap<String, String>,
    pep_entries: Vec<PeptideEntry>,
    search_mods: BTreeSet<SearchModKey>,
    pev_list: Vec<(String, PevKey)>,
    psm_pev_ids: Vec<Vec<String>>,
    spectra_data: Vec<SpectraDataEntry>,
    ref_file_to_sdat: HashMap<String, String>,
}

fn mzid_flank(s: &str) -> &str {
    let t = s.trim();
    if t == "[" || t == "]" || t == "-" {
        "-"
    } else if t.len() == 1 && t.as_bytes()[0].is_ascii_uppercase() {
        t
    } else {
        "?"
    }
}

fn detect_spectrum_id_format(spec_id: &str) -> (&'static str, &'static str) {
    if spec_id.contains("controllerType=") || spec_id.starts_with("scan=") {
        ("MS:1000768", "Thermo nativeID format")
    } else if spec_id.starts_with("index=") {
        ("MS:1000774", "multiple peak list nativeID format")
    } else {
        ("MS:1001530", "mzML unique identifier")
    }
}

/// Write PSMs and proteins to a PSI `mzIdentML` 1.1.0 file atomically.
pub fn write_mzid<P: AsRef<Path>>(
    path: P,
    psms: &[PsmRecord],
    proteins: &[ProteinRecord],
) -> Result<(), MzidError> {
    if psms.is_empty() {
        return Err(MzidError::InvalidMzid(
            "cannot write empty mzIdentML: at least one SpectrumIdentificationResult is required"
                .to_string(),
        ));
    }
    let dest = path.as_ref();
    let (tmp_path, file) = create_xml_temp_file(dest)?;
    let write_res = (|| {
        let mut w = BufWriter::new(file);
        let db = ModDb::global();
        let data = collect_mzid_entities(psms, proteins, db);

        write_mzid_preamble(&mut w)?;
        write_sequence_collection(&mut w, db, &data)?;
        write_protocol_sections(&mut w, &data)?;
        write_analysis_data(&mut w, psms, &data)?;

        writeln!(w, "</MzIdentML>")?;
        w.flush()?;
        Ok::<(), MzidError>(())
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

fn collect_mzid_entities(
    psms: &[PsmRecord],
    proteins: &[ProteinRecord],
    db: &ModDb,
) -> CollectedMzid {
    let (acc_to_dbid, acc_decoy_known, db_seqs) = collect_db_seqs(psms, proteins);
    let (pf_to_pepid, pep_entries, search_mods) = collect_peptides(psms, db);
    let (pev_list, psm_pev_ids) = collect_pevs(psms, &acc_to_dbid, &acc_decoy_known, &pf_to_pepid);
    let (spectra_data, ref_file_to_sdat) = collect_spectra_data(psms);

    CollectedMzid {
        db_seqs,
        pf_to_pepid,
        pep_entries,
        search_mods,
        pev_list,
        psm_pev_ids,
        spectra_data,
        ref_file_to_sdat,
    }
}

fn collect_spectra_data(psms: &[PsmRecord]) -> (Vec<SpectraDataEntry>, HashMap<String, String>) {
    let mut ref_file_to_sdat: HashMap<String, String> = HashMap::new();
    let mut entries: Vec<SpectraDataEntry> = Vec::new();

    for psm in psms {
        let key = if psm.reference_file_name.trim().is_empty() {
            "UNKNOWN".to_string()
        } else {
            psm.reference_file_name.trim().to_string()
        };
        if !ref_file_to_sdat.contains_key(&key) {
            let id = format!("SDAT_{}", entries.len());
            let sample_spec_id = if !psm.spectrum_reference.trim().is_empty() {
                psm.spectrum_reference.trim().to_string()
            } else if psm.scan >= 0 {
                format!("scan={}", psm.scan)
            } else {
                "spectrum=0".to_string()
            };
            let (acc, name) = detect_spectrum_id_format(&sample_spec_id);
            ref_file_to_sdat.insert(key.clone(), id.clone());
            entries.push(SpectraDataEntry {
                id,
                location: key,
                id_format_acc: acc,
                id_format_name: name,
            });
        }
    }
    if entries.is_empty() {
        ref_file_to_sdat.insert("UNKNOWN".to_string(), "SDAT_0".to_string());
        entries.push(SpectraDataEntry {
            id: "SDAT_0".to_string(),
            location: "UNKNOWN".to_string(),
            id_format_acc: "MS:1001530",
            id_format_name: "mzML unique identifier",
        });
    }
    (entries, ref_file_to_sdat)
}

fn collect_db_seqs(
    psms: &[PsmRecord],
    proteins: &[ProteinRecord],
) -> (
    HashMap<String, String>,
    HashMap<String, bool>,
    Vec<DbSeqEntry>,
) {
    let mut acc_to_dbid: HashMap<String, String> = HashMap::new();
    let mut acc_decoy_known: HashMap<String, bool> = HashMap::new();
    let mut db_seqs: Vec<DbSeqEntry> = Vec::new();

    for p in proteins {
        if !p.accession.is_empty() && !acc_to_dbid.contains_key(&p.accession) {
            let id = format!("PROT_{}", db_seqs.len());
            acc_to_dbid.insert(p.accession.clone(), id.clone());
            acc_decoy_known.insert(p.accession.clone(), p.is_decoy);
            let desc = if p.description.is_empty() {
                p.accession.clone()
            } else {
                p.description.clone()
            };
            db_seqs.push(DbSeqEntry {
                id,
                accession: p.accession.clone(),
                description: desc,
                sequence: p.sequence.clone(),
            });
        }
    }

    let mut needs_unknown_prot = false;
    for psm in psms {
        let has_valid_acc = psm
            .protein_accessions
            .iter()
            .any(|ev| !ev.accession.is_empty());
        if !has_valid_acc {
            needs_unknown_prot = true;
        }
        for ev in &psm.protein_accessions {
            if !ev.accession.is_empty() && !acc_to_dbid.contains_key(&ev.accession) {
                let id = format!("PROT_{}", db_seqs.len());
                acc_to_dbid.insert(ev.accession.clone(), id.clone());
                db_seqs.push(DbSeqEntry {
                    id,
                    accession: ev.accession.clone(),
                    description: ev.accession.clone(),
                    sequence: String::new(),
                });
            }
        }
    }
    if needs_unknown_prot && !acc_to_dbid.contains_key("UNKNOWN") {
        let id = format!("PROT_{}", db_seqs.len());
        acc_to_dbid.insert("UNKNOWN".to_string(), id.clone());
        db_seqs.push(DbSeqEntry {
            id,
            accession: "UNKNOWN".to_string(),
            description: "UNKNOWN".to_string(),
            sequence: String::new(),
        });
    }
    (acc_to_dbid, acc_decoy_known, db_seqs)
}

fn register_search_mod(
    db: &ModDb,
    modification: &Modification,
    residue: Option<char>,
    term_kind: u8,
    search_mods: &mut BTreeSet<SearchModKey>,
) {
    if modification.is_info_only() || modification.is_phospho_decoy() {
        return;
    }
    let key = modification
        .unimod_accession()
        .unwrap_or_else(|| modification.canonical_name());
    if let Some(entry) = db.lookup(key, residue) {
        if let Some(u) = entry.unimod_num {
            if u != 99913 && !entry.short_name.contains("PhosphoDecoy") {
                search_mods.insert((
                    u,
                    entry.short_name.clone(),
                    (entry.diff_mono * 1e6).round() as i64,
                    residue.unwrap_or('.'),
                    term_kind,
                ));
            }
        }
    }
}

fn collect_peptides(psms: &[PsmRecord], db: &ModDb) -> CollectedPeptides {
    let mut pf_to_pepid: HashMap<String, String> = HashMap::new();
    let mut pep_entries: Vec<PeptideEntry> = Vec::new();
    let mut search_mods: BTreeSet<SearchModKey> = BTreeSet::new();

    for psm in psms {
        if !pf_to_pepid.contains_key(&psm.peptidoform) {
            let pep_id = format!("PEP_{}", pep_entries.len());
            let parsed = PeptideSequence::parse(&psm.peptidoform).ok();
            let has_proforma_unloc = parsed
                .as_ref()
                .is_some_and(|s| !s.unlocalized_mods.is_empty());
            if let Some(ref seq) = parsed {
                for m in seq.nterm_mods.iter().chain(seq.global_nterm_mods()) {
                    register_search_mod(db, m, None, 1, &mut search_mods);
                }
                for m in seq.cterm_mods.iter().chain(seq.global_cterm_mods()) {
                    register_search_mod(db, m, None, 2, &mut search_mods);
                }
                for (i, mods) in seq.residue_mods.iter().enumerate() {
                    let aa = seq.residues[i];
                    for m in mods.iter().chain(seq.global_mods_for_residue(aa)) {
                        register_search_mod(db, m, Some(aa as char), 0, &mut search_mods);
                    }
                }
                for m in &seq.unlocalized_mods {
                    register_search_mod(db, m, None, 0, &mut search_mods);
                }
            }
            let unlocalized: Vec<String> = if has_proforma_unloc {
                Vec::new()
            } else {
                psm.modifications
                    .iter()
                    .flat_map(|m| {
                        let label =
                            if !m.accession.is_empty() && db.lookup(&m.accession, None).is_some() {
                                m.accession.clone()
                            } else if !m.name.is_empty() {
                                m.name.clone()
                            } else {
                                m.accession.clone()
                            };
                        m.positions
                            .iter()
                            .filter(|pos| pos.position.eq_ignore_ascii_case("Unknown.0"))
                            .map(move |_| label.clone())
                    })
                    .collect()
            };
            pf_to_pepid.insert(psm.peptidoform.clone(), pep_id.clone());
            pep_entries.push((pep_id, psm.sequence.clone(), parsed, unlocalized));
        }
    }
    (pf_to_pepid, pep_entries, search_mods)
}

fn collect_pevs(
    psms: &[PsmRecord],
    acc_to_dbid: &HashMap<String, String>,
    acc_decoy_known: &HashMap<String, bool>,
    pf_to_pepid: &HashMap<String, String>,
) -> (Vec<(String, PevKey)>, Vec<Vec<String>>) {
    let mut pev_map: HashMap<PevKey, String> = HashMap::new();
    let mut pev_list: Vec<(String, PevKey)> = Vec::new();
    let mut psm_pev_ids: Vec<Vec<String>> = Vec::with_capacity(psms.len());

    for psm in psms {
        let pep_id = pf_to_pepid[&psm.peptidoform].clone();
        let mut refs = Vec::new();
        for ev in &psm.protein_accessions {
            let Some(db_id) = acc_to_dbid.get(&ev.accession) else {
                continue;
            };
            let key = PevKey {
                pep_id: pep_id.clone(),
                db_id: db_id.clone(),
                pre: mzid_flank(&ev.aa_before).to_string(),
                post: mzid_flank(&ev.aa_after).to_string(),
                start: (ev.start >= 0).then(|| ev.start.saturating_add(1)),
                end: (ev.end >= 0).then(|| ev.end.saturating_add(1)),
                is_decoy: acc_decoy_known
                    .get(&ev.accession)
                    .copied()
                    .unwrap_or(psm.is_decoy),
            };
            let id = pev_map.entry(key.clone()).or_insert_with(|| {
                let id = format!("PEV_{}", pev_list.len());
                pev_list.push((id.clone(), key));
                id
            });
            refs.push(id.clone());
        }
        if refs.is_empty() {
            let db_id = acc_to_dbid["UNKNOWN"].clone();
            let key = PevKey {
                pep_id: pep_id.clone(),
                db_id,
                pre: "?".to_string(),
                post: "?".to_string(),
                start: None,
                end: None,
                is_decoy: psm.is_decoy,
            };
            let id = pev_map.entry(key.clone()).or_insert_with(|| {
                let id = format!("PEV_{}", pev_list.len());
                pev_list.push((id.clone(), key));
                id
            });
            refs.push(id.clone());
        }
        psm_pev_ids.push(refs);
    }
    (pev_list, psm_pev_ids)
}

fn write_mzid_preamble<W: Write>(w: &mut W) -> Result<(), MzidError> {
    writeln!(w, r#"<?xml version="1.0" encoding="UTF-8"?>"#)?;
    writeln!(
        w,
        r#"<MzIdentML xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://psidev.info/psi/pi/mzIdentML/1.1 https://raw.githubusercontent.com/HUPO-PSI/mzIdentML/master/schema/mzIdentML1.1.0.xsd" xmlns="http://psidev.info/psi/pi/mzIdentML/1.1" version="1.1.0" id="ONSITE_RS_1">"#
    )?;
    writeln!(w, "<cvList>")?;
    writeln!(
        w,
        "\t<cv id=\"PSI-MS\" fullName=\"Proteomics Standards Initiative Mass Spectrometry Vocabularies\" uri=\"http://purl.obolibrary.org/obo/ms/psi-ms.obo\" version=\"3.15.0\"/>"
    )?;
    writeln!(
        w,
        "\t<cv id=\"UNIMOD\" fullName=\"UNIMOD\" uri=\"http://www.unimod.org/obo/unimod.obo\"/>"
    )?;
    writeln!(
        w,
        "\t<cv id=\"UO\" fullName=\"UNIT-ONTOLOGY\" uri=\"https://raw.githubusercontent.com/bio-ontology-research-group/unit-ontology/master/unit.obo\"/>"
    )?;
    writeln!(w, "</cvList>")?;
    writeln!(w, "<AnalysisSoftwareList>")?;
    writeln!(
        w,
        "\t<AnalysisSoftware version=\"0.1.0\" name=\"onsite-rs\" id=\"SOF_0\">"
    )?;
    writeln!(w, "\t\t<SoftwareName>")?;
    writeln!(
        w,
        "\t\t\t<cvParam accession=\"MS:1001456\" cvRef=\"PSI-MS\" name=\"analysis software\"/>"
    )?;
    writeln!(w, "\t\t</SoftwareName>")?;
    writeln!(w, "\t</AnalysisSoftware>")?;
    writeln!(w, "</AnalysisSoftwareList>")?;
    Ok(())
}

fn write_sequence_collection<W: Write>(
    w: &mut W,
    db: &ModDb,
    data: &CollectedMzid,
) -> Result<(), MzidError> {
    if data.db_seqs.is_empty() {
        return Ok(());
    }
    writeln!(w, "<SequenceCollection>")?;
    for entry in &data.db_seqs {
        writeln!(
            w,
            "\t<DBSequence accession=\"{}\" searchDatabase_ref=\"SDB_0\" id=\"{}\">",
            clean_xml_escape(&entry.accession),
            clean_xml_escape(&entry.id),
        )?;
        if !entry.sequence.is_empty() {
            writeln!(w, "\t\t<Seq>{}</Seq>", clean_xml_escape(&entry.sequence))?;
        }
        writeln!(
            w,
            "\t\t<cvParam accession=\"MS:1001088\" cvRef=\"PSI-MS\" name=\"protein description\" value=\"{}\"/>",
            clean_xml_escape(&entry.description),
        )?;
        writeln!(w, "\t</DBSequence>")?;
    }

    for (pep_id, fallback_seq, parsed_opt, unlocalized) in &data.pep_entries {
        let unmod = parsed_opt
            .as_ref()
            .map(|s| s.unmodified_string())
            .unwrap_or_else(|| fallback_seq.clone());
        writeln!(w, "\t<Peptide id=\"{}\">", clean_xml_escape(pep_id))?;
        writeln!(
            w,
            "\t\t<PeptideSequence>{}</PeptideSequence>",
            clean_xml_escape(&unmod)
        )?;
        if let Some(seq) = parsed_opt {
            for m in seq.nterm_mods.iter().chain(seq.global_nterm_mods()) {
                write_mzid_typed_mod(w, db, Some(0), None, m)?;
            }
            for (idx, mods) in seq.residue_mods.iter().enumerate() {
                let aa = seq.residues[idx];
                for m in mods.iter().chain(seq.global_mods_for_residue(aa)) {
                    write_mzid_typed_mod(w, db, Some(idx + 1), Some(aa as char), m)?;
                }
            }
            for m in seq.cterm_mods.iter().chain(seq.global_cterm_mods()) {
                write_mzid_typed_mod(w, db, Some(seq.residues.len() + 1), None, m)?;
            }
            for m in &seq.unlocalized_mods {
                write_mzid_typed_mod(w, db, None, None, m)?;
            }
        }
        for m in unlocalized {
            write_mzid_mod(w, db, None, None, m)?;
        }
        writeln!(w, "\t</Peptide>")?;
    }

    for (pev_id, key) in &data.pev_list {
        write!(
            w,
            "\t<PeptideEvidence id=\"{}\" peptide_ref=\"{}\" dBSequence_ref=\"{}\" pre=\"{}\" post=\"{}\"",
            clean_xml_escape(pev_id),
            clean_xml_escape(&key.pep_id),
            clean_xml_escape(&key.db_id),
            clean_xml_escape(&key.pre),
            clean_xml_escape(&key.post),
        )?;
        if let Some(st) = key.start {
            write!(w, " start=\"{}\"", st)?;
        }
        if let Some(en) = key.end {
            write!(w, " end=\"{}\"", en)?;
        }
        writeln!(
            w,
            " isDecoy=\"{}\"/>",
            if key.is_decoy { "true" } else { "false" }
        )?;
    }
    writeln!(w, "</SequenceCollection>")?;
    Ok(())
}

fn write_protocol_sections<W: Write>(w: &mut W, data: &CollectedMzid) -> Result<(), MzidError> {
    writeln!(w, "<AnalysisCollection>")?;
    writeln!(
        w,
        "\t<SpectrumIdentification id=\"SI_1\" spectrumIdentificationProtocol_ref=\"SIP_1\" spectrumIdentificationList_ref=\"SIL_1\">"
    )?;
    for sd in &data.spectra_data {
        writeln!(
            w,
            "\t\t<InputSpectra spectraData_ref=\"{}\"/>",
            clean_xml_escape(&sd.id)
        )?;
    }
    writeln!(w, "\t\t<SearchDatabaseRef searchDatabase_ref=\"SDB_0\"/>")?;
    writeln!(w, "\t</SpectrumIdentification>")?;
    writeln!(w, "</AnalysisCollection>")?;

    writeln!(w, "<AnalysisProtocolCollection>")?;
    writeln!(
        w,
        "\t<SpectrumIdentificationProtocol id=\"SIP_1\" analysisSoftware_ref=\"SOF_0\">"
    )?;
    writeln!(w, "\t\t<SearchType>")?;
    writeln!(
        w,
        "\t\t\t<cvParam accession=\"MS:1001083\" cvRef=\"PSI-MS\" name=\"ms-ms search\"/>"
    )?;
    writeln!(w, "\t\t</SearchType>")?;
    if !data.search_mods.is_empty() {
        writeln!(w, "\t\t<ModificationParams>")?;
        for (u, name, mass_micro, res, term_kind) in &data.search_mods {
            let delta = sanitize_xml_float((*mass_micro as f64) / 1e6);
            writeln!(
                w,
                "\t\t\t<SearchModification fixedMod=\"false\" massDelta=\"{:.6}\" residues=\"{}\">",
                delta, res
            )?;
            if *term_kind == 1 {
                writeln!(w, "\t\t\t\t<SpecificityRules>")?;
                writeln!(
                    w,
                    "\t\t\t\t\t<cvParam accession=\"MS:1001189\" cvRef=\"PSI-MS\" name=\"modification specificity peptide N-term\"/>"
                )?;
                writeln!(w, "\t\t\t\t</SpecificityRules>")?;
            } else if *term_kind == 2 {
                writeln!(w, "\t\t\t\t<SpecificityRules>")?;
                writeln!(
                    w,
                    "\t\t\t\t\t<cvParam accession=\"MS:1001190\" cvRef=\"PSI-MS\" name=\"modification specificity peptide C-term\"/>"
                )?;
                writeln!(w, "\t\t\t\t</SpecificityRules>")?;
            }
            writeln!(
                w,
                "\t\t\t\t<cvParam accession=\"UNIMOD:{}\" cvRef=\"UNIMOD\" name=\"{}\"/>",
                u,
                clean_xml_escape(name)
            )?;
            writeln!(w, "\t\t\t</SearchModification>")?;
        }
        writeln!(w, "\t\t</ModificationParams>")?;
    }
    writeln!(w, "\t\t<Enzymes independent=\"false\">")?;
    writeln!(w, "\t\t\t<Enzyme missedCleavages=\"0\" id=\"ENZ_0\">")?;
    writeln!(w, "\t\t\t\t<EnzymeName>")?;
    writeln!(
        w,
        "\t\t\t\t\t<cvParam accession=\"MS:1001044\" cvRef=\"PSI-MS\" name=\"cleavage agent details\"/>"
    )?;
    writeln!(w, "\t\t\t\t</EnzymeName>")?;
    writeln!(w, "\t\t\t</Enzyme>")?;
    writeln!(w, "\t\t</Enzymes>")?;
    writeln!(w, "\t\t<Threshold>")?;
    writeln!(
        w,
        "\t\t\t<cvParam accession=\"MS:1001494\" cvRef=\"PSI-MS\" name=\"no threshold\"/>"
    )?;
    writeln!(w, "\t\t</Threshold>")?;
    writeln!(w, "\t</SpectrumIdentificationProtocol>")?;
    writeln!(w, "</AnalysisProtocolCollection>")?;
    Ok(())
}

fn write_analysis_data<W: Write>(
    w: &mut W,
    psms: &[PsmRecord],
    data: &CollectedMzid,
) -> Result<(), MzidError> {
    writeln!(w, "<DataCollection>")?;
    writeln!(w, "\t<Inputs>")?;
    writeln!(w, "\t\t<SearchDatabase location=\"\" id=\"SDB_0\">")?;
    writeln!(w, "\t\t\t<FileFormat>")?;
    writeln!(
        w,
        "\t\t\t\t<cvParam accession=\"MS:1001348\" cvRef=\"PSI-MS\" name=\"FASTA format\"/>"
    )?;
    writeln!(w, "\t\t\t</FileFormat>")?;
    writeln!(
        w,
        "\t\t\t<DatabaseName><userParam name=\"database\"/></DatabaseName>"
    )?;
    writeln!(w, "\t\t</SearchDatabase>")?;
    for sd in &data.spectra_data {
        writeln!(
            w,
            "\t\t<SpectraData location=\"{}\" id=\"{}\">",
            clean_xml_escape(&sd.location),
            clean_xml_escape(&sd.id)
        )?;
        writeln!(w, "\t\t\t<FileFormat>")?;
        writeln!(
            w,
            "\t\t\t\t<cvParam accession=\"MS:1000584\" cvRef=\"PSI-MS\" name=\"mzML format\"/>"
        )?;
        writeln!(w, "\t\t\t</FileFormat>")?;
        writeln!(w, "\t\t\t<SpectrumIDFormat>")?;
        writeln!(
            w,
            "\t\t\t\t<cvParam accession=\"{}\" cvRef=\"PSI-MS\" name=\"{}\"/>",
            sd.id_format_acc, sd.id_format_name
        )?;
        writeln!(w, "\t\t\t</SpectrumIDFormat>")?;
        writeln!(w, "\t\t</SpectraData>")?;
    }
    writeln!(w, "\t</Inputs>")?;
    writeln!(w, "\t<AnalysisData>")?;
    writeln!(w, "\t\t<SpectrumIdentificationList id=\"SIL_1\">")?;

    let mut groups: BTreeMap<(&str, &str, i32), Vec<usize>> = BTreeMap::new();
    for (idx, psm) in psms.iter().enumerate() {
        groups
            .entry((
                psm.run_identifier.as_str(),
                psm.reference_file_name.as_str(),
                psm.peptide_identification_index,
            ))
            .or_default()
            .push(idx);
    }

    let mut sii_counter = 0usize;
    for (sir_counter, (_key, mut idxs)) in groups.into_iter().enumerate() {
        idxs.sort_by_key(|&i| psms[i].hit_index);
        let first = &psms[idxs[0]];
        let ref_key = if first.reference_file_name.trim().is_empty() {
            "UNKNOWN"
        } else {
            first.reference_file_name.trim()
        };
        let sdat_ref = data
            .ref_file_to_sdat
            .get(ref_key)
            .map(String::as_str)
            .unwrap_or("SDAT_0");
        let spec_id = if !first.spectrum_reference.trim().is_empty() {
            first.spectrum_reference.trim().to_string()
        } else if first.scan >= 0 {
            format!("scan={}", first.scan)
        } else {
            format!("spectrum={sir_counter}")
        };

        writeln!(
            w,
            "\t\t\t<SpectrumIdentificationResult spectraData_ref=\"{}\" spectrumID=\"{}\" id=\"SIR_{}\">",
            clean_xml_escape(sdat_ref),
            clean_xml_escape(&spec_id),
            sir_counter,
        )?;

        for (rank0, &i) in idxs.iter().enumerate() {
            let rank = psms[i]
                .search_rank
                .filter(|&r| r > 0)
                .map(|r| r as usize)
                .unwrap_or(rank0 + 1);
            write_sii_item(
                w,
                &psms[i],
                &data.pf_to_pepid[&psms[i].peptidoform],
                &data.psm_pev_ids[i],
                rank,
                sii_counter,
            )?;
            sii_counter += 1;
        }

        if first.rt.is_finite() {
            writeln!(
                w,
                "\t\t\t\t<cvParam accession=\"MS:1000894\" cvRef=\"PSI-MS\" name=\"retention time\" value=\"{}\" unitAccession=\"UO:0000010\" unitCvRef=\"UO\"/>",
                first.rt
            )?;
        }
        writeln!(w, "\t\t\t</SpectrumIdentificationResult>")?;
    }

    writeln!(w, "\t\t</SpectrumIdentificationList>")?;
    writeln!(w, "\t</AnalysisData>")?;
    writeln!(w, "</DataCollection>")?;
    Ok(())
}

fn write_sii_item<W: Write>(
    w: &mut W,
    psm: &PsmRecord,
    pep_id: &str,
    pev_ids: &[String],
    rank: usize,
    sii_counter: usize,
) -> Result<(), MzidError> {
    let calc_mz = sanitize_xml_float(if psm.calculated_mz.is_finite() {
        psm.calculated_mz
    } else if psm.precursor_charge > 0 {
        PeptideSequence::parse(&psm.peptidoform)
            .ok()
            .and_then(|s| s.precursor_mz(psm.precursor_charge).ok())
            .unwrap_or(0.0)
    } else {
        0.0
    });
    let exp_mz = sanitize_xml_float(if psm.observed_mz.is_finite() {
        psm.observed_mz
    } else {
        calc_mz
    });
    let safe_score = sanitize_xml_float(psm.score);
    let charge_out = if psm.precursor_charge == 0 {
        1
    } else {
        psm.precursor_charge
    };

    writeln!(
        w,
        "\t\t\t\t<SpectrumIdentificationItem passThreshold=\"true\" rank=\"{}\" peptide_ref=\"{}\" calculatedMassToCharge=\"{}\" experimentalMassToCharge=\"{}\" chargeState=\"{}\" id=\"SII_{}\">",
        rank,
        clean_xml_escape(pep_id),
        calc_mz,
        exp_mz,
        charge_out,
        sii_counter,
    )?;

    for pev_id in pev_ids {
        writeln!(
            w,
            "\t\t\t\t\t<PeptideEvidenceRef peptideEvidence_ref=\"{}\"/>",
            clean_xml_escape(pev_id)
        )?;
    }

    let st = if psm.score_type.is_empty() {
        "score"
    } else {
        psm.score_type.as_str()
    };
    let (cv_acc, cv_name) = score_type_to_cv(st);
    writeln!(
        w,
        "\t\t\t\t\t<cvParam accession=\"{}\" cvRef=\"PSI-MS\" name=\"{}\" value=\"{}\"/>",
        cv_acc, cv_name, safe_score
    )?;

    let mut emitted_cv_accs: HashSet<&str> = HashSet::new();
    emitted_cv_accs.insert(cv_acc);
    for add in &psm.additional_scores {
        if !add.score_value.is_finite() {
            continue;
        }
        let (acc, name) = score_type_to_cv(&add.score_name);
        if acc != "MS:1001143" && emitted_cv_accs.insert(acc) {
            writeln!(
                w,
                "\t\t\t\t\t<cvParam accession=\"{}\" cvRef=\"PSI-MS\" name=\"{}\" value=\"{}\"/>",
                acc, name, add.score_value
            )?;
        }
    }

    let cv_default_hsb = classify_score_cv(cv_acc).map(|(_, hsb, _, _)| hsb);
    let hsb_differs = cv_default_hsb.is_some_and(|def| def != psm.higher_score_better);
    let need_primary_hint = (cv_acc == "MS:1001143"
        && st != "PSM-level search engine specific statistic")
        || emitted_cv_accs.len() > 1
        || hsb_differs;
    if need_primary_hint {
        writeln!(
            w,
            "\t\t\t\t\t<userParam name=\"{}\" type=\"xsd:string\" value=\"{}\"/>",
            META_SCORE_TYPE_HINT,
            clean_xml_escape(st)
        )?;
        writeln!(
            w,
            "\t\t\t\t\t<userParam name=\"{}\" type=\"xsd:string\" value=\"{}\"/>",
            META_HSB_HINT,
            if psm.higher_score_better {
                "true"
            } else {
                "false"
            }
        )?;
    }

    let mut written_names: HashSet<&str> = HashSet::new();
    if st != "score" {
        writeln!(
            w,
            "\t\t\t\t\t<userParam name=\"{}\" type=\"xsd:double\" value=\"{}\"/>",
            clean_xml_escape(st),
            safe_score
        )?;
        written_names.insert(st);
    }
    let has_finite_meta_pep = psm
        .psm_metavalues
        .iter()
        .rev()
        .find(|m| m.name == "percolator_pep")
        .and_then(|m| m.value.trim().parse::<f64>().ok())
        .is_some_and(|v| v.is_finite());
    if psm.posterior_error_probability.is_finite() && cv_acc != "MS:1001493" && !has_finite_meta_pep
    {
        writeln!(
            w,
            "\t\t\t\t\t<userParam name=\"percolator_pep\" type=\"xsd:double\" value=\"{}\"/>",
            psm.posterior_error_probability
        )?;
        written_names.insert("percolator_pep");
    }
    writeln!(
        w,
        "\t\t\t\t\t<userParam name=\"target_decoy\" type=\"xsd:string\" value=\"{}\"/>",
        if psm.is_decoy { "decoy" } else { "target" }
    )?;
    written_names.insert("target_decoy");

    let mut last_idx: HashMap<&str, usize> = HashMap::new();
    for (idx_m, mv) in psm.psm_metavalues.iter().enumerate() {
        if !mv.name.is_empty() {
            last_idx.insert(mv.name.as_str(), idx_m);
        }
    }
    for (idx_m, mv) in psm.psm_metavalues.iter().enumerate() {
        if mv.name.is_empty()
            || emitted_cv_accs.contains(mv.name.as_str())
            || mv.name == META_SCORE_TYPE_HINT
            || mv.name == META_HSB_HINT
            || written_names.contains(mv.name.as_str())
            || last_idx.get(mv.name.as_str()) != Some(&idx_m)
        {
            continue;
        }
        let xsd = to_mzid_xsd_type(&mv.value_type);
        let val_str = if xsd == "xsd:double" {
            sanitize_float_str(&mv.value)
        } else {
            mv.value.clone()
        };
        writeln!(
            w,
            "\t\t\t\t\t<userParam name=\"{}\" type=\"{}\" value=\"{}\"/>",
            clean_xml_escape(&mv.name),
            xsd,
            clean_xml_escape(&val_str),
        )?;
        written_names.insert(mv.name.as_str());
    }
    writeln!(w, "\t\t\t\t</SpectrumIdentificationItem>")?;
    Ok(())
}

fn write_mzid_typed_mod<W: Write>(
    w: &mut W,
    db: &ModDb,
    location: Option<usize>,
    residue: Option<char>,
    modification: &Modification,
) -> Result<(), std::io::Error> {
    if modification.is_info_only() {
        return Ok(());
    }
    let is_decoy_mod = modification.is_phospho_decoy();
    let entry = modification
        .unimod_accession()
        .or_else(|| Some(modification.canonical_name()))
        .and_then(|key| db.lookup(key, residue));
    let delta = sanitize_xml_float(
        modification
            .mono_mass_for(residue)
            .or_else(|| entry.map(|e| e.diff_mono))
            .unwrap_or(0.0),
    );

    write!(w, "\t\t<Modification")?;
    if let Some(loc) = location {
        write!(w, " location=\"{loc}\"")?;
    }
    if let Some(aa) = residue {
        write!(w, " residues=\"{}\"", aa)?;
    }
    writeln!(w, " monoisotopicMassDelta=\"{:.6}\">", delta)?;

    if !is_decoy_mod {
        if let Some(e) = entry {
            if let Some(u) = e.unimod_num {
                writeln!(
                    w,
                    "\t\t\t<cvParam accession=\"UNIMOD:{}\" name=\"{}\" cvRef=\"UNIMOD\"/>",
                    u,
                    clean_xml_escape(&e.short_name)
                )?;
                writeln!(w, "\t\t</Modification>")?;
                return Ok(());
            }
        }
    }
    let label = if is_decoy_mod {
        "PhosphoDecoy".to_string()
    } else {
        modification.to_proforma_tag()
    };
    writeln!(
        w,
        "\t\t\t<cvParam accession=\"MS:1001460\" cvRef=\"PSI-MS\" name=\"unknown modification\" value=\"{}\"/>",
        clean_xml_escape(&label)
    )?;
    writeln!(w, "\t\t</Modification>")?;
    Ok(())
}

fn write_mzid_mod<W: Write>(
    w: &mut W,
    db: &ModDb,
    location: Option<usize>,
    residue: Option<char>,
    mod_name: &str,
) -> Result<(), std::io::Error> {
    let entry = db.lookup(mod_name, residue);
    let delta = sanitize_xml_float(
        entry
            .map(|e| e.diff_mono)
            .or_else(|| db.diff_mono_mass(mod_name, residue))
            .unwrap_or(0.0),
    );
    let is_decoy_mod = mod_name.contains("PhosphoDecoy")
        || entry.is_some_and(|e| e.unimod_num == Some(99913) || e.short_name == "PhosphoDecoy");

    write!(w, "\t\t<Modification")?;
    if let Some(loc) = location {
        write!(w, " location=\"{loc}\"")?;
    }
    if let Some(aa) = residue {
        write!(w, " residues=\"{}\"", aa)?;
    }
    writeln!(w, " monoisotopicMassDelta=\"{:.6}\">", delta)?;

    if !is_decoy_mod {
        if let Some(e) = entry {
            if let Some(u) = e.unimod_num {
                writeln!(
                    w,
                    "\t\t\t<cvParam accession=\"UNIMOD:{}\" name=\"{}\" cvRef=\"UNIMOD\"/>",
                    u,
                    clean_xml_escape(&e.short_name)
                )?;
                writeln!(w, "\t\t</Modification>")?;
                return Ok(());
            }
        }
    }
    let label = if is_decoy_mod {
        "PhosphoDecoy"
    } else {
        mod_name
    };
    writeln!(
        w,
        "\t\t\t<cvParam accession=\"MS:1001460\" cvRef=\"PSI-MS\" name=\"unknown modification\" value=\"{}\"/>",
        clean_xml_escape(label)
    )?;
    writeln!(w, "\t\t</Modification>")?;
    Ok(())
}
