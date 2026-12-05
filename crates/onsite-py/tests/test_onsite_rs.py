"""End-to-end pytest suite for the ``onsite_rs`` PyO3 bindings (zero PyOpenMS)."""

import os
import sys
from pathlib import Path

import pytest

import onsite_rs


def test_zero_pyopenms_dependency():
    assert "pyopenms" not in sys.modules
    assert onsite_rs.__version__ == "0.1.0"


def test_chemistry_and_theoretical_spectrum():
    pf = "[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK"
    oms_str = onsite_rs.unimod_to_openms(pf)
    assert oms_str == "(Acetyl)ESKS(Phospho)SPRPTAEK"
    assert onsite_rs.openms_to_unimod(oms_str) == pf

    ions = onsite_rs.theoretical_spectrum("ESKS[UNIMOD:21]SPRPTAEK", max_charge=1, add_losses=True)
    assert len(ions) > 20
    # Ensure sorted by m/z and includes phospho neutral loss
    mzs = [mz for mz, _, _ in ions]
    assert mzs == sorted(mzs)
    assert any("H3O4P1" in name or "H3PO4" in name for _, name, _ in ions)

    # Charge 3+ ions must use OpenMS "+++" suffix rather than "+3"
    ions3 = onsite_rs.theoretical_spectrum("ESKS[UNIMOD:21]SPRPTAEK", max_charge=3, add_losses=False)
    assert any(name.endswith("+++") for _, name, _ in ions3)
    assert not any("+3" in name for _, name, _ in ions3)

    # Mass-delta phospho notation must resolve and score identically to UNIMOD:21
    ions_ref = onsite_rs.theoretical_spectrum("ASPEPTIDES[UNIMOD:21]K", max_charge=1, add_losses=False)
    a_delta = onsite_rs.score_ascore(
        "AS[+79.966331]PEPTIDESK",
        2,
        [m for m, _, _ in ions_ref],
        [1000.0] * len(ions_ref),
    )
    assert a_delta["scored"] is True
    assert a_delta["localized_peptidoform"] == "ASPEPTIDES[UNIMOD:21]K"

    # ProForma 2.0 PSI-MOD, chemical formula, and global fixed modifications
    a_psimod = onsite_rs.score_ascore(
        "AS[MOD:00046]PEPTIDESK",
        2,
        [m for m, _, _ in ions_ref],
        [1000.0] * len(ions_ref),
    )
    assert a_psimod["scored"] is True
    assert a_psimod["localized_peptidoform"] == "ASPEPTIDES[UNIMOD:21]K"

    ions_global = onsite_rs.theoretical_spectrum("<[UNIMOD:4]@C>PEPCK", max_charge=1, add_losses=False)
    ions_inline = onsite_rs.theoretical_spectrum("PEPC[UNIMOD:4]K", max_charge=1, add_losses=False)
    assert len(ions_global) == len(ions_inline)
    assert all(abs(a[0] - b[0]) < 1e-9 for a, b in zip(ions_global, ions_inline))


def test_in_memory_ascore_and_phosphors():
    true_pf = "ASPEPTIDES[UNIMOD:21]K"
    wrong_pf = "AS[UNIMOD:21]PEPTIDESK"
    ions = onsite_rs.theoretical_spectrum(true_pf, max_charge=1, add_losses=False)
    mz = [m for m, _, _ in ions]
    intensity = [1000.0] * len(mz)

    a_res = onsite_rs.score_ascore(wrong_pf, 2, mz, intensity)
    assert a_res["scored"] is True
    assert a_res["localized_peptidoform"] == true_pf
    assert a_res["best_ascore"] > 20.0
    assert 10 in a_res["site_scores"]

    p_res = onsite_rs.score_phosphors(wrong_pf, 2, mz, intensity)
    assert p_res["scored"] is True
    assert p_res["localized_peptidoform"] == true_pf
    assert p_res["site_probabilities"][10] > 95.0


def test_in_memory_scoring_against_independent_reference_mz():
    # Independently calculated monoisotopic b/y +1 ion m/z values for ASAT[UNIMOD:21]K
    # using IUPAC monoisotopic residue masses (A=71.037114, S=87.032028, T=101.047678,
    # K=128.094963, Phospho=79.966331, H2O=18.010565, H+=1.007276).
    expected_mzs = [
        72.044390,   # b1+ (A)
        147.112804,  # y1+ (K)
        159.076419,  # b2+ (AS) - site-determining for T4 over S2
        230.113532,  # b3+ (ASA) - site-determining for T4 over S2
        328.126813,  # y2+ (T[Phospho]K) - site-determining for T4 over S2
        399.163927,  # y3+ (AT[Phospho]K) - site-determining for T4 over S2
        411.127541,  # b4+ (ASAT[Phospho])
        486.195955,  # y4+ (SAT[Phospho]K)
    ]
    intensities = [1000.0] * len(expected_mzs)

    a_res = onsite_rs.score_ascore("AS[UNIMOD:21]ATK", 2, expected_mzs, intensities)
    assert a_res["scored"] is True
    assert a_res["localized_peptidoform"] == "ASAT[UNIMOD:21]K"
    assert a_res["best_ascore"] > 20.0
    assert 4 in a_res["site_scores"]

    p_res = onsite_rs.score_phosphors("AS[UNIMOD:21]ATK", 2, expected_mzs, intensities)
    assert p_res["scored"] is True
    assert p_res["localized_peptidoform"] == "ASAT[UNIMOD:21]K"
    assert p_res["site_probabilities"][4] > 95.0


def test_detect_format():
    assert onsite_rs.detect_format("sample.idparquet") == "idparquet"
    assert onsite_rs.detect_format("sample.idXML") == "idxml"
    assert onsite_rs.detect_format("sample.mzid") == "mzid"
    assert onsite_rs.detect_format("sample.mzIdentML") == "mzid"
    with pytest.raises(ValueError):
        onsite_rs.detect_format("sample.tsv")


@pytest.mark.skipif(
    not os.environ.get("ONSITE_TEST_DATA"),
    reason="Set ONSITE_TEST_DATA to directory containing rep1 mzML and idparquet",
)
def test_end_to_end_pipelines_and_cross_format_conversion(tmp_path: Path):
    data_dir = Path(os.environ["ONSITE_TEST_DATA"])
    mzml = str(data_dir / "SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep1.mzML")
    idpq = str(data_dir / "SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep1_comet_perc.idparquet")

    # Convert idparquet -> idXML and mzid purely in Rust
    idxml_in = str(tmp_path / "rep1.idXML")
    mzid_in = str(tmp_path / "rep1.mzid")
    c1 = onsite_rs.convert_identifications(idpq, idxml_in)
    c2 = onsite_rs.convert_identifications(idpq, mzid_in)
    assert c1["num_psms"] == 152 and c1["out_format"] == "idxml"
    assert c2["num_psms"] == 152 and c2["out_format"] == "mzid"

    # Run AScore on idparquet, idXML, and mzid
    a_pq = onsite_rs.run_ascore(mzml, idpq, str(tmp_path / "a.idparquet"), threads=2)
    a_xml = onsite_rs.run_ascore(mzml, idxml_in, str(tmp_path / "a.idXML"), threads=2)
    a_mz = onsite_rs.run_ascore(mzml, mzid_in, str(tmp_path / "a.mzid"), threads=2)
    assert a_pq["relocated"] == a_xml["relocated"] == a_mz["relocated"] == 15

    # Run PhosphoRS and LucXor with decoys, then compute decoy-AA global FLR
    a_dec = onsite_rs.run_ascore(
        mzml, idpq, str(tmp_path / "a_dec.idXML"), threads=2, add_decoys=True
    )
    p_dec = onsite_rs.run_phosphors(
        mzml, idpq, str(tmp_path / "p_dec.mzid"), threads=2, add_decoys=True
    )
    l_dec = onsite_rs.run_lucxor(
        mzml,
        idpq,
        str(tmp_path / "l_dec.idparquet"),
        threads=2,
        add_decoys=True,
        modeling_score_threshold=0.5,
    )
    assert a_dec["errors"] == 0 and p_dec["errors"] == 0 and l_dec["errors"] == 0

    flr = onsite_rs.compute_decoy_flr(
        ascore=a_dec["out_path"],
        phosphors=p_dec["out_path"],
        lucxor=l_dec["out_path"],
        q_value_threshold=0.01,
        flr_threshold=0.05,
        out_prefix=str(tmp_path / "flr"),
    )
    assert set(flr.keys()) == {"ascore", "phosphors", "lucxor"}
    assert flr["ascore"]["n_in_intersection"] > 0
    assert (tmp_path / "flr_ascore_flr.csv").is_file()

    # Run all-in-one merged pipeline
    merged = onsite_rs.run_all(
        mzml,
        mzid_in,
        str(tmp_path / "merged.idparquet"),
        threads=2,
        modeling_score_threshold=0.5,
    )
    assert merged["merged"] == 152 and merged["seq_mismatch"] == 0

    # Confirm pyopenms was NEVER imported!
    assert "pyopenms" not in sys.modules


def test_invalid_inputs_raise_clean_errors(tmp_path):
    # NaN / Inf / extreme m/z / negative intensities must raise ValueError cleanly (no panic/OOM/hang)
    for bad_mz, bad_int in [
        ([100.0, float("nan")], [10.0, 10.0]),
        ([100.0, float("inf")], [10.0, 10.0]),
        ([100.0, 1e18], [10.0, 10.0]),
        ([100.0, -5.0], [10.0, 10.0]),
        ([100.0, 200.0], [10.0, float("nan")]),
        ([100.0, 200.0], [10.0, -1.0]),
    ]:
        with pytest.raises(ValueError):
            onsite_rs.score_ascore("AS[UNIMOD:21]PEPTIDESK", 2, bad_mz, bad_int)
        with pytest.raises(ValueError):
            onsite_rs.score_phosphors("AS[UNIMOD:21]PEPTIDESK", 2, bad_mz, bad_int)

    # Negative/zero/NaN tolerances & absurd charge
    for bad_tol in [0.0, -0.05, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            onsite_rs.score_ascore("AS[UNIMOD:21]PEPTIDESK", 2, [200.0], [10.0], fragment_mass_tolerance=bad_tol)
        with pytest.raises(ValueError):
            onsite_rs.score_phosphors("AS[UNIMOD:21]PEPTIDESK", 2, [200.0], [10.0], fragment_tolerance=bad_tol)

    with pytest.raises(ValueError):
        onsite_rs.theoretical_spectrum("PEPTIDE", min_charge=1, max_charge=100_000_000)

    # Bad output extension fails fast (ValueError) BEFORE trying to open missing mzML!
    with pytest.raises(ValueError):
        onsite_rs.run_ascore("nonexistent.mzML", "nonexistent.idXML", "bad_out.csv")

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        onsite_rs.run_ascore("/no/such/file.mzML", "/no/such/ids.idXML", str(tmp_path / "out.idXML"))

