# syntax=docker/dockerfile:1

FROM rust:1.88-bookworm AS builder

WORKDIR /build

COPY Cargo.toml Cargo.lock ./
COPY crates/onsite-core crates/onsite-core
COPY crates/onsite-io crates/onsite-io
COPY crates/onsite-cli crates/onsite-cli

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target \
    cargo build --release --locked -p onsite-cli \
    && cp target/release/onsite /usr/local/bin/onsite \
    && strip /usr/local/bin/onsite

FROM debian:bookworm-slim

LABEL org.opencontainers.image.title="onsite"
LABEL org.opencontainers.image.description="Fast pure-Rust PTM site localization (LucXor/LuciPHOr2, AScore, PhosphoRS, decoy-AA FLR)"
LABEL org.opencontainers.image.source="https://github.com/bigbio/onsite"
LABEL org.opencontainers.image.documentation="https://onsite.quantms.org"
LABEL org.opencontainers.image.licenses="MIT"
LABEL maintainer="Yasset Perez-Riverol <ypriverol@gmail.com>"

ENV DEBIAN_FRONTEND=noninteractive

# procps is required by Nextflow to collect task metrics (ps)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        procps \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/onsite /usr/local/bin/onsite

RUN set -e; \
    onsite --version; \
    onsite --help >/dev/null; \
    onsite lucxor --help >/dev/null; \
    onsite ascore --help >/dev/null; \
    onsite phosphors --help >/dev/null; \
    onsite all --help >/dev/null; \
    onsite decoy-flr --help >/dev/null

WORKDIR /data

# Keep shell entrypoint so Nextflow and Singularity execute task scripts normally
ENTRYPOINT []
CMD ["/bin/bash"]
