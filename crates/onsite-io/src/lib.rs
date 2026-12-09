//! Pure-Rust mzML, idParquet, idXML, and mzIdentML I/O for `onsite`.

pub mod id_io;
pub mod idparquet;
pub mod idxml;
pub mod mzid;
pub mod mzml;
pub mod qpx;

pub use id_io::{
    detect_format, detect_output_format, read_identifications, write_identifications, IdDataset,
    IdFormat, IdIoError,
};
pub use idparquet::{
    read_idparquet, resolve_idparquet_path, write_idparquet_from_scratch, write_idparquet_updated,
    IdParquetDataset,
};
pub use idxml::{read_idxml, write_idxml, IdXmlError};
pub use mzid::{read_mzid, write_mzid, MzidError};
pub use mzml::{extract_scan_number, SpectrumStore};
pub use qpx::{
    is_qpx_psm_path, merge_candidates, read_qpx_psms, run_stem, write_qpx_with_candidates,
    QpxError, QpxPsmTable,
};
