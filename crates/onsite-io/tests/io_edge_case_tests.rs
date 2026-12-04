//! Adversarial & fuzz-style edge-case tests for `onsite-io` (`mzML`, `idParquet`, `idXML`, `mzid`).

use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::array::{
    Array, BooleanArray, Float32Array, Float64Builder, Int64Array, LargeListBuilder,
    LargeStringArray, LargeStringBuilder, ListArray, ListBuilder, StringArray, StringBuilder,
    StructArray, StructBuilder,
};
use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow::record_batch::RecordBatch;
use base64::Engine;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use onsite_core::chemistry::PeptideSequence;
use onsite_core::psm::{MetaValue, ProteinEvidence, ProteinRecord, PsmRecord};
use onsite_io::mzml::MzmlError;
use onsite_io::{
    read_identifications, read_idparquet, write_identifications, IdDataset, IdFormat, SpectrumStore,
};
use parquet::arrow::ArrowWriter;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("onsite_io_adv_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_inplace_idparquet_update_does_not_truncate_companions() {
    let dir = temp_dir("inplace");
    let pq_dir = dir.join("sample.idparquet");
    let seq = PeptideSequence::parse("ESKS[UNIMOD:21]SPRPTAEK").unwrap();
    let psm = PsmRecord {
        row_index: 0,
        sequence: seq.unmodified_string(),
        peptidoform: seq.to_proforma_unimod(),
        modifications: seq.to_idparquet_modifications(None),
        precursor_charge: 2,
        posterior_error_probability: 0.01,
        is_decoy: false,
        calculated_mz: seq.precursor_mz(2).unwrap(),
        observed_mz: seq.precursor_mz(2).unwrap(),
        reference_file_name: "s.mzML".to_string(),
        scan: 1,
        rt: 100.0,
        spectrum_reference: "scan=1".to_string(),
        score: 0.01,
        score_type: "PEP".to_string(),
        higher_score_better: false,
        hit_index: 0,
        search_rank: None,
        peptide_identification_index: 0,
        psm_metavalues: Vec::new(),
        spectrum_metavalues: Vec::new(),
        run_identifier: "run1".to_string(),
        additional_scores: Vec::new(),
        protein_accessions: vec![ProteinEvidence {
            accession: "P12345".to_string(),
            aa_before: "K".to_string(),
            aa_after: "R".to_string(),
            start: 10,
            end: 21,
        }],
    };
    let ds = IdDataset {
        format: IdFormat::IdParquet,
        source_path: pq_dir.clone(),
        psms: vec![psm.clone()],
        proteins: vec![ProteinRecord {
            accession: "P12345".to_string(),
            score: 0.0,
            rank: 0,
            sequence: String::new(),
            description: "Kinase".to_string(),
            is_decoy: false,
            run_identifier: "run1".to_string(),
        }],
        source_idparquet: None,
    };
    write_identifications(&pq_dir, &ds, &ds.psms).unwrap();
    let orig_prot_len = fs::metadata(pq_dir.join("proteins.parquet")).unwrap().len();
    assert!(orig_prot_len > 0);

    // Reload and update IN PLACE (with trailing slash too!)
    let loaded = read_identifications(&pq_dir).unwrap();
    let slash_path = PathBuf::from(format!("{}/", pq_dir.display()));
    let written = write_identifications(&slash_path, &loaded, &loaded.psms).unwrap();
    assert_eq!(
        written, pq_dir,
        "trailing slash must not create nested .idparquet/.idparquet"
    );
    let after_prot_len = fs::metadata(pq_dir.join("proteins.parquet")).unwrap().len();
    assert_eq!(
        after_prot_len, orig_prot_len,
        "in-place update must not truncate proteins.parquet!"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_polars_large_utf8_large_list_int64_float32_idparquet_no_panic() {
    let dir = temp_dir("polars_schema");
    let pq_dir = dir.join("polars.idparquet");
    fs::create_dir_all(&pq_dir).unwrap();

    // Build a Polars-style schema: LargeUtf8, Int64, Float32, LargeList with reordered struct fields
    let mv_fields = Fields::from(vec![
        Field::new("value", DataType::LargeUtf8, true),
        Field::new("name", DataType::LargeUtf8, true),
        Field::new("value_type", DataType::LargeUtf8, true),
    ]);
    let mv_elem = Arc::new(Field::new(
        "item",
        DataType::Struct(mv_fields.clone()),
        true,
    ));
    let mv_field = Field::new("psm_metavalues", DataType::LargeList(mv_elem.clone()), true);

    let pos_fields = Fields::from(vec![
        Field::new("scores", DataType::Float32, true),
        Field::new("position", DataType::LargeUtf8, true),
    ]);
    let pos_elem = Arc::new(Field::new(
        "item",
        DataType::Struct(pos_fields.clone()),
        true,
    ));
    let mod_fields = Fields::from(vec![
        Field::new("accession", DataType::LargeUtf8, true),
        Field::new("positions", DataType::LargeList(pos_elem.clone()), true),
        Field::new("name", DataType::LargeUtf8, true),
    ]);
    let mod_elem = Arc::new(Field::new(
        "item",
        DataType::Struct(mod_fields.clone()),
        true,
    ));
    let mod_field = Field::new("modifications", DataType::LargeList(mod_elem.clone()), true);

    let schema = Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::LargeUtf8, true),
        Field::new("peptidoform", DataType::LargeUtf8, true),
        mod_field,
        Field::new("precursor_charge", DataType::Int64, true),
        Field::new("scan", DataType::Int64, true),
        Field::new("score", DataType::Float32, true),
        Field::new("is_decoy", DataType::Boolean, true),
        Field::new("spectrum_reference", DataType::LargeUtf8, true),
        mv_field,
    ]));

    let mut mv_sb = StructBuilder::new(
        mv_fields,
        vec![
            Box::new(LargeStringBuilder::new()),
            Box::new(LargeStringBuilder::new()),
            Box::new(LargeStringBuilder::new()),
        ],
    );
    mv_sb
        .field_builder::<LargeStringBuilder>(0)
        .unwrap()
        .append_value("0.002");
    mv_sb
        .field_builder::<LargeStringBuilder>(1)
        .unwrap()
        .append_value("percolator_q_value");
    mv_sb
        .field_builder::<LargeStringBuilder>(2)
        .unwrap()
        .append_value("double");
    mv_sb.append(true);
    let mut mv_lb = LargeListBuilder::new(mv_sb).with_field(mv_elem);
    mv_lb.append(true);

    let pos_sb = StructBuilder::new(
        pos_fields,
        vec![
            Box::new(arrow::array::Float32Builder::new()),
            Box::new(LargeStringBuilder::new()),
        ],
    );
    let pos_lb = LargeListBuilder::new(pos_sb).with_field(pos_elem);
    let mod_sb = StructBuilder::new(
        mod_fields,
        vec![
            Box::new(LargeStringBuilder::new()),
            Box::new(pos_lb),
            Box::new(LargeStringBuilder::new()),
        ],
    );
    let mut mod_lb = LargeListBuilder::new(mod_sb).with_field(mod_elem);
    mod_lb.append(true);

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(LargeStringArray::from(vec![Some("ESKSSPRPTAEK")])),
            Arc::new(LargeStringArray::from(vec![Some(
                "ESKS[UNIMOD:21]SPRPTAEK",
            )])),
            Arc::new(mod_lb.finish()),
            Arc::new(Int64Array::from(vec![Some(2)])),
            Arc::new(Int64Array::from(vec![Some(1910)])),
            Arc::new(Float32Array::from(vec![Some(0.01f32)])),
            Arc::new(BooleanArray::from(vec![Some(false)])),
            Arc::new(LargeStringArray::from(vec![Some("scan=1910")])),
            Arc::new(mv_lb.finish()),
        ],
    )
    .unwrap();

    let f = File::create(pq_dir.join("psms.parquet")).unwrap();
    let mut w = ArrowWriter::try_new(f, schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();

    let loaded = read_identifications(&pq_dir).unwrap();
    assert_eq!(loaded.psms.len(), 1);
    assert_eq!(loaded.psms[0].peptidoform, "ESKS[UNIMOD:21]SPRPTAEK");
    assert_eq!(loaded.psms[0].precursor_charge, 2);
    assert_eq!(loaded.psms[0].scan, 1910);
    assert_eq!(loaded.psms[0].get_meta("percolator_q_value"), Some("0.002"));

    // Updating back to Polars schema must NOT panic!
    let mut updated = loaded.psms.clone();
    updated[0].peptidoform = "ES[UNIMOD:21]KSSPRPTAEK".to_string();
    updated[0]
        .psm_metavalues
        .push(MetaValue::double("AScore_1", 25.0));
    updated[0]
        .psm_metavalues
        .push(MetaValue::string("AScore_site_scores", "{2: 25.0}"));
    let out_dir = dir.join("polars_out.idparquet");
    write_identifications(&out_dir, &loaded, &updated).unwrap();

    let reloaded = read_idparquet(&out_dir).unwrap();
    assert_eq!(reloaded.psms[0].peptidoform, "ES[UNIMOD:21]KSSPRPTAEK");
    assert_eq!(reloaded.psms[0].get_meta("AScore_1"), Some("25.0"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_mzid_target_decoy_shared_peptide_and_phosphors_direction_and_sentinels() {
    let dir = temp_dir("mzid_adv");

    // 1. Shared target+decoy peptide must be read as TARGET (is_decoy == false)
    let shared_mzid = dir.join("shared.mzid");
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<MzIdentML xmlns="http://psidev.info/psi/pi/mzIdentML/1.1" version="1.1.0" id="T1">
<SequenceCollection>
  <DBSequence id="DB1" accession="SP_TARGET"/>
  <DBSequence id="DB2" accession="DECOY_SP"/>
  <Peptide id="P1">
    <PeptideSequence>ESKSSPR</PeptideSequence>
    <Modification location="4" residues="S" monoisotopicMassDelta="79.966331">
      <cvParam accession="MS:1001460" cvRef="PSI-MS" name="unknown modification" value="PhosphoDecoy"/>
      <cvParam accession="MS:1001524" cvRef="PSI-MS" name="fragment neutral loss" value="97.976896"/>
    </Modification>
  </Peptide>
  <PeptideEvidence id="PE1" dBSequence_ref="DB1" peptide_ref="P1" isDecoy="false"/>
  <PeptideEvidence id="PE2" dBSequence_ref="DB2" peptide_ref="P1" isDecoy="true"/>
</SequenceCollection>
<DataCollection><AnalysisData><SpectrumIdentificationList id="SIL1">
  <SpectrumIdentificationResult id="SIR1" spectrumID="scan=55">
    <SpectrumIdentificationItem id="SII1" rank="1" chargeState="2" experimentalMassToCharge="450.2" peptide_ref="P1" passThreshold="true">
      <PeptideEvidenceRef peptideEvidence_ref="PE1"/>
      <PeptideEvidenceRef peptideEvidence_ref="PE2"/>
      <cvParam accession="MS:1001493" cvRef="PSI-MS" name="percolator:PEP" value="0.005"/>
    </SpectrumIdentificationItem>
  </SpectrumIdentificationResult>
</SpectrumIdentificationList></AnalysisData></DataCollection>
</MzIdentML>"#;
    fs::write(&shared_mzid, xml).unwrap();
    let loaded = read_identifications(&shared_mzid).unwrap();
    assert_eq!(loaded.psms.len(), 1);
    assert!(
        !loaded.psms[0].is_decoy,
        "target+decoy shared peptide must be TARGET!"
    );
    assert_eq!(
        loaded.psms[0].peptidoform, "ESKS[UNIMOD:99913]SPR",
        "neutral-loss CV must not overwrite PhosphoDecoy mod_name!"
    );
    // Missing start/end must stay -1 (not fabricated as 0)
    assert_eq!(loaded.psms[0].protein_accessions[0].start, -1);

    // 2. Round-trip PhosphoRS (higher_score_better = false) + start=-1 + NaN score sanitization
    let mut psm = loaded.psms[0].clone();
    psm.peptidoform = "ESKS[UNIMOD:21]SPR".to_string();
    psm.score = 0.0;
    psm.score_type = "PhosphoRSScore".to_string();
    psm.higher_score_better = false;
    psm.psm_metavalues
        .push(MetaValue::double("PhosphoRS_pep_score", f64::NAN));
    let out_mzid = dir.join("nested/sub/out.mzid");
    write_identifications(&out_mzid, &loaded, &[psm]).unwrap();
    let raw = fs::read_to_string(&out_mzid).unwrap();
    assert!(!raw.contains("\"nan\"") && !raw.contains("\"NaN\""));
    let rt = read_identifications(&out_mzid).unwrap();
    assert_eq!(rt.psms[0].score_type, "PhosphoRSScore");
    assert!(
        !rt.psms[0].higher_score_better,
        "PhosphoRS higher_score_better must stay false!"
    );
    assert_eq!(
        rt.psms[0].protein_accessions[0].start, -1,
        "unknown start=-1 must survive round-trip!"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_idxml_multi_run_ph_scoping_and_truncated_xml_errors() {
    let dir = temp_dir("idxml_adv");
    let multi_idxml = dir.join("multi.idXML");
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<IdXML version="1.5">
  <SearchParameters id="SP_0" db="" db_version="" taxonomy="" mass_type="monoisotopic" charges="" enzyme="unknown_enzyme" missed_cleavages="0" precursor_peak_tolerance="0" precursor_peak_tolerance_ppm="false" peak_mass_tolerance="0" peak_mass_tolerance_ppm="false"/>
  <IdentificationRun date="2026-01-01T00:00:00" search_engine="" search_engine_version="" search_parameters_ref="SP_0">
    <ProteinIdentification score_type="PEP" higher_score_better="false" significance_threshold="0.0">
      <ProteinHit id="PH_0" accession="RUN1_PROT" score="0.0" sequence=""/>
      <ProteinHit id="PH_1" accession="RUN1_EXTRA" score="0.0" sequence=""/>
    </ProteinIdentification>
    <PeptideIdentification score_type="PEP" higher_score_better="false" MZ="500.0" RT="10.0" spectrum_reference="scan=1">
      <PeptideHit score="0.01" sequence="ESKS(Phospho)SPR" charge="2" aa_before="K" aa_after="R" start="0" end="6" protein_refs="PH_0"/>
    </PeptideIdentification>
  </IdentificationRun>
  <IdentificationRun date="2026-01-01T00:00:00" search_engine="" search_engine_version="" search_parameters_ref="SP_0">
    <ProteinIdentification score_type="PEP" higher_score_better="false" significance_threshold="0.0">
      <ProteinHit id="PH_0" accession="RUN2_PROT" score="0.0" sequence=""/>
    </ProteinIdentification>
    <PeptideIdentification score_type="PEP" higher_score_better="false" MZ="600.0" RT="20.0" spectrum_reference="scan=2">
      <PeptideHit score="0.02" sequence="GT(Phospho)ELVK" charge="2" aa_before="R" aa_after="K" start="0" end="5" protein_refs="PH_0 PH_1"/>
    </PeptideIdentification>
  </IdentificationRun>
</IdXML>"#;
    fs::write(&multi_idxml, xml).unwrap();
    let loaded = read_identifications(&multi_idxml).unwrap();
    assert_eq!(loaded.psms.len(), 2);
    assert_ne!(loaded.psms[0].run_identifier, loaded.psms[1].run_identifier);
    assert_eq!(loaded.psms[0].protein_accessions[0].accession, "RUN1_PROT");
    assert_eq!(loaded.psms[1].protein_accessions[0].accession, "RUN2_PROT");
    // PH_1 did NOT exist in Run 2 -> must NOT leak RUN1_EXTRA!
    assert_ne!(loaded.psms[1].protein_accessions[1].accession, "RUN1_EXTRA");

    // Truncated / non-XML files must return Err, not Ok(empty)!
    let bad_xml = dir.join("broken.idXML");
    fs::write(&bad_xml, "not xml at all").unwrap();
    assert!(read_identifications(&bad_xml).is_err());

    let trunc_mzid = dir.join("trunc.mzid");
    fs::write(
        &trunc_mzid,
        "<MzIdentML><SequenceCollection><DBSequence id=\"1\"",
    )
    .unwrap();
    assert!(read_identifications(&trunc_mzid).is_err());

    // Truncated between complete tags (missing closing </IdentificationRun></IdXML>) must fail!
    let trunc_idxml = dir.join("trunc_between_tags.idXML");
    fs::write(
        &trunc_idxml,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<IdXML version="1.5">
  <IdentificationRun date="2026-01-01T00:00:00" search_engine="" search_engine_version="" search_parameters_ref="SP_0">
    <PeptideIdentification score_type="PEP" higher_score_better="false" MZ="500.0" RT="10.0" spectrum_reference="scan=1">
      <PeptideHit score="0.01" sequence="ESKS(Phospho)SPR" charge="2"/>
    </PeptideIdentification>"#,
    )
    .unwrap();
    assert!(
        read_identifications(&trunc_idxml).is_err(),
        "idXML cut between complete tags must fail"
    );

    // Truncated mzIdentML between complete tags must also fail!
    let trunc_mzid_tags = dir.join("trunc_between_tags.mzid");
    fs::write(
        &trunc_mzid_tags,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<MzIdentML xmlns="http://psidev.info/psi/pi/mzIdentML/1.1" version="1.1.0" id="T1">
  <SequenceCollection>
    <DBSequence id="DB1" accession="SP_TARGET"/>
  </SequenceCollection>"#,
    )
    .unwrap();
    assert!(
        read_identifications(&trunc_mzid_tags).is_err(),
        "mzIdentML cut between complete tags must fail"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_mzml_param_groups_wrapped_base64_numpress_and_zip_bomb() {
    let dir = temp_dir("mzml_adv");

    // 1. Valid mzML using referenceableParamGroupRef + 76-col wrapped base64 + MS1/MS2 scan=10 collision
    let mzs = [200.0f64, 350.5, 500.25];
    let ints = [100.0f64, 500.0, 250.0];
    let encode_wrapped = |vals: &[f64]| -> String {
        let mut raw = Vec::new();
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw).unwrap();
        let compressed = enc.finish().unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&compressed);
        // Insert internal newlines & spaces (RFC 2045 wrapping)
        b64.as_bytes()
            .chunks(8)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect::<Vec<_>>()
            .join("\n  ")
    };
    let mz_b64 = encode_wrapped(&mzs);
    let int_b64 = encode_wrapped(&ints);

    let mzml_path = dir.join("param_groups.mzML");
    let xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml">
  <referenceableParamGroupList count="2">
    <referenceableParamGroup id="mz_pg">
      <cvParam accession="MS:1000523" name="64-bit float"/>
      <cvParam accession="MS:1000574" name="zlib compression"/>
      <cvParam accession="MS:1000514" name="m/z array"/>
    </referenceableParamGroup>
    <referenceableParamGroup id="int_pg">
      <cvParam accession="MS:1000523" name="64-bit float"/>
      <cvParam accession="MS:1000574" name="zlib compression"/>
      <cvParam accession="MS:1000515" name="intensity array"/>
    </referenceableParamGroup>
  </referenceableParamGroupList>
  <run>
    <spectrumList count="2">
      <spectrum index="0" id="controllerType=4 scan=10" defaultArrayLength="0">
        <cvParam accession="MS:1000511" name="ms level" value="1"/>
      </spectrum>
      <spectrum index="1" id="controllerType=0 scan=10" defaultArrayLength="3">
        <cvParam accession="MS:1000511" name="ms level" value="2"/>
        <binaryDataArrayList count="2">
          <binaryDataArray><referenceableParamGroupRef ref="mz_pg"/><binary>{mz_b64}</binary></binaryDataArray>
          <binaryDataArray><referenceableParamGroupRef ref="int_pg"/><binary>{int_b64}</binary></binaryDataArray>
        </binaryDataArrayList>
      </spectrum>
    </spectrumList>
  </run>
</mzML>"#
    );
    fs::write(&mzml_path, xml).unwrap();
    let store = SpectrumStore::from_mzml(&mzml_path, Some(2)).unwrap();
    // MS1 scan=10 must NOT shadow MS2 scan=10!
    let s = store.find_by_scan(10).expect("must find MS2 scan=10");
    assert_eq!(s.ms_level, 2);
    assert_eq!(s.peaks.len(), 3);
    assert!((s.peaks[1].mz - 350.5).abs() < 1e-12);

    // 2. MS-Numpress must return Err(MzmlError::UnsupportedEncoding(_)), with both arrays present,
    //    and an equivalent supported-encoding fixture must load cleanly.
    let valid_two_array_path = dir.join("supported_two_array.mzML");
    let supported_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<mzML>
  <run><spectrumList count="1">
    <spectrum index="0" id="scan=1" defaultArrayLength="3">
      <cvParam accession="MS:1000511" name="ms level" value="2"/>
      <binaryDataArrayList count="3">
        <binaryDataArray>
          <cvParam accession="MS:1000523" name="64-bit float"/>
          <cvParam accession="MS:1000574" name="zlib compression"/>
          <cvParam accession="MS:1000514" name="m/z array"/>
          <binary>{mz_b64}</binary>
        </binaryDataArray>
        <binaryDataArray>
          <cvParam accession="MS:1000523" name="64-bit float"/>
          <cvParam accession="MS:1000574" name="zlib compression"/>
          <cvParam accession="MS:1000515" name="intensity array"/>
          <binary>{int_b64}</binary>
        </binaryDataArray>
        <binaryDataArray>
          <cvParam accession="MS:1000519" name="32-bit integer"/>
          <cvParam accession="MS:1000516" name="charge array"/>
          <binary>AQAAAAIAAAADAAAA</binary>
        </binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
  </spectrumList></run>
</mzML>"#
    );
    fs::write(&valid_two_array_path, &supported_xml).unwrap();
    let valid_store = SpectrumStore::from_mzml(&valid_two_array_path, Some(2)).unwrap();
    assert_eq!(valid_store.find_by_scan(1).unwrap().peaks.len(), 3);

    let numpress_path = dir.join("numpress.mzML");
    let np_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<mzML>
  <run><spectrumList count="1">
    <spectrum index="0" id="scan=1" defaultArrayLength="3">
      <cvParam accession="MS:1000511" name="ms level" value="2"/>
      <binaryDataArrayList count="2">
        <binaryDataArray>
          <cvParam accession="MS:1002312" name="MS-Numpress linear prediction compression"/>
          <cvParam accession="MS:1000514" name="m/z array"/>
          <binary>{mz_b64}</binary>
        </binaryDataArray>
        <binaryDataArray>
          <cvParam accession="MS:1000523" name="64-bit float"/>
          <cvParam accession="MS:1000574" name="zlib compression"/>
          <cvParam accession="MS:1000515" name="intensity array"/>
          <binary>{int_b64}</binary>
        </binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
  </spectrumList></run>
</mzML>"#
    );
    fs::write(&numpress_path, np_xml).unwrap();
    let err = SpectrumStore::from_mzml(&numpress_path, Some(2)).unwrap_err();
    assert!(
        matches!(err, MzmlError::UnsupportedEncoding(_)),
        "MS-Numpress must fail cleanly with UnsupportedEncoding, got {err:?}"
    );

    // 3. Truncated / non-XML mzML (including cut between complete <spectrum> tags) must fail cleanly
    let bad_mzml = dir.join("bad.mzML");
    fs::write(&bad_mzml, "hello world").unwrap();
    assert!(SpectrumStore::from_mzml(&bad_mzml, Some(2)).is_err());

    let trunc_mzml = dir.join("trunc_between_tags.mzML");
    fs::write(
        &trunc_mzml,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<mzML>
  <run><spectrumList count="1">
    <spectrum index="0" id="scan=1" defaultArrayLength="0">
      <cvParam accession="MS:1000511" name="ms level" value="2"/>
    </spectrum>"#,
    )
    .unwrap();
    assert!(
        SpectrumStore::from_mzml(&trunc_mzml, Some(2)).is_err(),
        "mzML cut between complete tags must fail"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_idparquet_extension_fields_companion_snapshot_and_minimal_schema() {
    let dir = temp_dir("idpq_ext_snap_min");

    // 1. Nested extension fields in psm_metavalues and modifications survive updates.
    let ext_dir = dir.join("ext.idparquet");
    fs::create_dir_all(&ext_dir).unwrap();
    let mv_fields = Fields::from(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("value", DataType::Utf8, true),
        Field::new("value_type", DataType::Utf8, true),
        Field::new("source", DataType::Utf8, true),
    ]);
    let mv_elem = Arc::new(Field::new(
        "element",
        DataType::Struct(mv_fields.clone()),
        true,
    ));
    let pos_fields = Fields::from(vec![
        Field::new("position", DataType::Utf8, true),
        Field::new("scores", DataType::Float64, true),
        Field::new("pos_tag", DataType::Utf8, true),
    ]);
    let pos_elem = Arc::new(Field::new(
        "element",
        DataType::Struct(pos_fields.clone()),
        true,
    ));
    let mod_fields = Fields::from(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("accession", DataType::Utf8, true),
        Field::new("positions", DataType::List(pos_elem.clone()), true),
        Field::new("origin", DataType::Utf8, true),
    ]);
    let mod_elem = Arc::new(Field::new(
        "element",
        DataType::Struct(mod_fields.clone()),
        true,
    ));
    let ext_schema = Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::Utf8, true),
        Field::new("peptidoform", DataType::Utf8, true),
        Field::new("modifications", DataType::List(mod_elem.clone()), true),
        Field::new("psm_metavalues", DataType::List(mv_elem.clone()), true),
    ]));

    let mut mv_sb = StructBuilder::new(
        mv_fields,
        vec![
            Box::new(StringBuilder::new()),
            Box::new(StringBuilder::new()),
            Box::new(StringBuilder::new()),
            Box::new(StringBuilder::new()),
        ],
    );
    mv_sb
        .field_builder::<StringBuilder>(0)
        .unwrap()
        .append_value("percolator_q_value");
    mv_sb
        .field_builder::<StringBuilder>(1)
        .unwrap()
        .append_value("0.002");
    mv_sb
        .field_builder::<StringBuilder>(2)
        .unwrap()
        .append_value("double");
    mv_sb
        .field_builder::<StringBuilder>(3)
        .unwrap()
        .append_value("search-engine");
    mv_sb.append(true);
    let mut mv_lb = ListBuilder::new(mv_sb).with_field(mv_elem);
    mv_lb.append(true);

    let mut pos_sb = StructBuilder::new(
        pos_fields,
        vec![
            Box::new(StringBuilder::new()),
            Box::new(Float64Builder::new()),
            Box::new(StringBuilder::new()),
        ],
    );
    pos_sb
        .field_builder::<StringBuilder>(0)
        .unwrap()
        .append_value("S.4");
    pos_sb
        .field_builder::<Float64Builder>(1)
        .unwrap()
        .append_value(10.0);
    pos_sb
        .field_builder::<StringBuilder>(2)
        .unwrap()
        .append_value("orig-pos");
    pos_sb.append(true);
    let mut pos_lb = ListBuilder::new(pos_sb).with_field(pos_elem);
    pos_lb.append(true);
    let mut mod_sb = StructBuilder::new(
        mod_fields,
        vec![
            Box::new(StringBuilder::new()),
            Box::new(StringBuilder::new()),
            Box::new(pos_lb),
            Box::new(StringBuilder::new()),
        ],
    );
    mod_sb
        .field_builder::<StringBuilder>(0)
        .unwrap()
        .append_value("Phospho");
    mod_sb
        .field_builder::<StringBuilder>(1)
        .unwrap()
        .append_value("UNIMOD:21");
    mod_sb
        .field_builder::<StringBuilder>(3)
        .unwrap()
        .append_value("comet");
    mod_sb.append(true);
    let mut mod_lb = ListBuilder::new(mod_sb).with_field(mod_elem);
    mod_lb.append(true);

    let ext_batch = RecordBatch::try_new(
        ext_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some("ESKSSPR")])),
            Arc::new(StringArray::from(vec![Some("ESKS[UNIMOD:21]SPR")])),
            Arc::new(mod_lb.finish()),
            Arc::new(mv_lb.finish()),
        ],
    )
    .unwrap();
    let f = File::create(ext_dir.join("psms.parquet")).unwrap();
    let mut w = ArrowWriter::try_new(f, ext_schema, None).unwrap();
    w.write(&ext_batch).unwrap();
    w.close().unwrap();

    let loaded_ext = read_identifications(&ext_dir).unwrap();
    let mut upd = loaded_ext.psms.clone();
    upd[0]
        .psm_metavalues
        .push(MetaValue::double("AScore_1", 42.0));
    upd[0]
        .psm_metavalues
        .push(MetaValue::string("AScore_site_scores", "{4: 42.0}"));
    let ext_out = dir.join("ext_out.idparquet");
    write_identifications(&ext_out, &loaded_ext, &upd).unwrap();

    let reloaded_ext = read_idparquet(&ext_out).unwrap();
    let mv_list = reloaded_ext
        .batch
        .column_by_name("psm_metavalues")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    let mv_st = mv_list.value(0);
    let mv_st = mv_st.as_any().downcast_ref::<StructArray>().unwrap();
    let src_col = mv_st
        .column_by_name("source")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(src_col.value(0), "search-engine");
    assert!(
        src_col.is_null(1),
        "new metavalue must have null extension field"
    );

    let mod_list = reloaded_ext
        .batch
        .column_by_name("modifications")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    let mod_st = mod_list.value(0);
    let mod_st = mod_st.as_any().downcast_ref::<StructArray>().unwrap();
    let origin_col = mod_st
        .column_by_name("origin")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(origin_col.value(0), "comet");
    let pos_list = mod_st
        .column_by_name("positions")
        .unwrap()
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    let pos_st = pos_list.value(0);
    let pos_st = pos_st.as_any().downcast_ref::<StructArray>().unwrap();
    let pos_tag_col = pos_st
        .column_by_name("pos_tag")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(pos_tag_col.value(0), "orig-pos");

    // 2. Companion snapshot binds proteins.parquet to the generation read by read_identifications.
    let gen_dir = dir.join("gen_src.idparquet");
    let seq = PeptideSequence::parse("ESKS[UNIMOD:21]SPR").unwrap();
    let base_psm = PsmRecord {
        row_index: 0,
        sequence: seq.unmodified_string(),
        peptidoform: seq.to_proforma_unimod(),
        modifications: seq.to_idparquet_modifications(None),
        precursor_charge: 2,
        posterior_error_probability: 0.01,
        is_decoy: false,
        calculated_mz: seq.precursor_mz(2).unwrap(),
        observed_mz: seq.precursor_mz(2).unwrap(),
        reference_file_name: "s.mzML".to_string(),
        scan: 1,
        rt: 100.0,
        spectrum_reference: "scan=1".to_string(),
        score: 0.01,
        score_type: "PEP".to_string(),
        higher_score_better: false,
        hit_index: 0,
        search_rank: None,
        peptide_identification_index: 0,
        psm_metavalues: Vec::new(),
        spectrum_metavalues: Vec::new(),
        run_identifier: "run1".to_string(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    };
    let ds_a = IdDataset {
        format: IdFormat::IdParquet,
        source_path: gen_dir.clone(),
        psms: vec![base_psm.clone()],
        proteins: vec![ProteinRecord {
            accession: "PROT_GEN_A".to_string(),
            score: 0.0,
            rank: 0,
            sequence: String::new(),
            description: String::new(),
            is_decoy: false,
            run_identifier: "run1".to_string(),
        }],
        source_idparquet: None,
    };
    write_identifications(&gen_dir, &ds_a, &ds_a.psms).unwrap();
    let snap_loaded = read_identifications(&gen_dir).unwrap();
    // Overwrite source directory on disk with generation B before publishing snap_loaded.
    let ds_b = IdDataset {
        proteins: vec![ProteinRecord {
            accession: "PROT_GEN_B".to_string(),
            score: 0.0,
            rank: 0,
            sequence: String::new(),
            description: String::new(),
            is_decoy: false,
            run_identifier: "run1".to_string(),
        }],
        ..ds_a
    };
    write_identifications(&gen_dir, &ds_b, &ds_b.psms).unwrap();
    let gen_out = dir.join("gen_out.idparquet");
    write_identifications(&gen_out, &snap_loaded, &snap_loaded.psms).unwrap();
    let gen_reloaded = read_identifications(&gen_out).unwrap();
    assert_eq!(gen_reloaded.proteins[0].accession, "PROT_GEN_A");

    // 3. Minimal sequence-only psms.parquet appends missing result columns and keeps custom columns.
    let min_dir = dir.join("min_seq.idparquet");
    fs::create_dir_all(&min_dir).unwrap();
    let min_schema = Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::Utf8, true),
        Field::new("custom_tag", DataType::Utf8, true),
    ]));
    let min_batch = RecordBatch::try_new(
        min_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some("ESKSSPR")])),
            Arc::new(StringArray::from(vec![Some("keep-me")])),
        ],
    )
    .unwrap();
    let mf = File::create(min_dir.join("psms.parquet")).unwrap();
    let mut mw = ArrowWriter::try_new(mf, min_schema, None).unwrap();
    mw.write(&min_batch).unwrap();
    mw.close().unwrap();

    let min_loaded = read_identifications(&min_dir).unwrap();
    let mut min_upd = min_loaded.psms.clone();
    min_upd[0].peptidoform = "ESKS[UNIMOD:21]SPR".to_string();
    min_upd[0]
        .psm_metavalues
        .push(MetaValue::double("AScore_1", 19.5));
    let min_out = dir.join("min_out.idparquet");
    write_identifications(&min_out, &min_loaded, &min_upd).unwrap();

    let min_reloaded = read_idparquet(&min_out).unwrap();
    assert_eq!(min_reloaded.psms[0].peptidoform, "ESKS[UNIMOD:21]SPR");
    assert_eq!(min_reloaded.psms[0].get_meta("AScore_1"), Some("19.5"));
    let custom_col = min_reloaded
        .batch
        .column_by_name("custom_tag")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(custom_col.value(0), "keep-me");

    let _ = fs::remove_dir_all(&dir);
}
