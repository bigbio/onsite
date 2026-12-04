# onsite-rs

Pure-Rust Python bindings (via PyO3) for `onsite`: PTM site localization using AScore, PhosphoRS, LucXor (LuciPHOr2), and decoy-amino-acid global FLR with zero PyOpenMS dependency.

## Installation

```bash
pip install maturin
maturin develop --release --manifest-path crates/onsite-py/Cargo.toml
```

## Features

- Native `mzML`, `idParquet`, `idXML`, and `mzIdentML` readers and writers.
- GIL-released batch and single-PSM scoring for AScore, PhosphoRS, LucXor, and decoy-AA FLR.
- Compatible with Python `>= 3.9` via `abi3`.
