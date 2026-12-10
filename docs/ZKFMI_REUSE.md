# zkFMI asset reuse

The original browser prototype adapts `FieldElement::random` and the OS-randomness default from zkpi.
The new `spdz_trial` candidate additionally runs the existing pinned zkFMI
MP-SPDZ image. The legacy comparison uses seven malicious-Shamir parties;
the current user-approved target uses three SPDZ-wise parties tolerating one
malicious party, in an isolated Docker network.
The randomness Rust source is translated narrowly
to NumPy array sampling over Umbra's existing field. Source and license bytes
were checked against the pinned Git revision before adaptation.

- Source: https://github.com/zkFMI/zkpi/blob/181a86e8e89dc97bd3e623c9dd601da0f557b501/rust/zkpi-committee/src/wire.rs
- Revision: `181a86e8e89dc97bd3e623c9dd601da0f557b501`
- Source SHA-256: `ebc0ffa531edec04e89fabf978e19a286082512dce22e7a76bd5a9ee2d037b43`
- License: MIT, Copyright (c) 2026 Shumpei Kobayashi
- License SHA-256: `4d5caff4fa784682c020587c61b2ac3530c768911650149743946ece201f3ada`
- Included license: `third-party/zkpi-LICENSE`
- Destination: `app/mpc/randomness.py`

## Adaptation

Use Python `secrets.token_bytes` instead of Rust `OsRng`. Mask random words to
the range's bit width, reject values outside `[0, span)`, then add the lower
bound. Unlike modulo reduction, rejection introduces no range bias. NumPy
only converts and filters bytes. No deterministic RNG is used by the review
pipeline; an explicit seed remains available only for development checks.
Entropy-source errors propagate without falling back to a predictable RNG.

## Boundary

This removes the public-case-seed reconstruction defect. It does not establish
security of the custom bounded-mask truncation, isolate the dealer, separate
operators, authenticate banks, or implement a secret argmax. MP-SPDZ migration
requires compiling the actual Gemma operators and preserving the intended
input/output policy; zkpi's settlement circuits are not drop-in Gemma circuits.

## Native MP-SPDZ candidate

`app/mpc/umbra_gemma.mpc` composes the existing Gemma-derived graph using upstream
`sfix`, RMS normalization, exp/softmax, tanh/GeLU, comparison and `reveal_to`.
The circuit opens only the final class to party 0. No replacement cryptographic
protocol, dealer or truncation is implemented by Umbra in this path.

The engine is the already-built zkFMI `qomm-optimistic:published-mpc-r6` image,
addressed by immutable image ID
`sha256:ab89c2961944c71c86bde362dec0cf23849a8a872145c3deb897a4f01686a587`.
`spdz_trial.py` verifies its `.pqc-tls.sha256` before compiling or running:

| Artifact | SHA-256 |
| --- | --- |
| Networking/ssl_sockets.h | ccc7d6a496423ead58a3fc44f66a17f7fc692928395821bc546add38cefe58aa |
| libSPDZ.so | 80432ac9740e7e3e4e7589ef86f4ce3bd77871e734405ed9099d90053515f8c3 |
| malicious-shamir-party.x | b1639ee395bb9dc55c2e99695dd57c1685ab6e32e8a082ec1d0388563ae7ebf9 |

Engine policy reference: `zkpi/rust/qomm-mpc/src/engine_policy.rs` at the
revision above. Node-local input mounting follows
`zkpi/rust/zkpi-committee/src/resident_mpc.rs`; its settlement circuit and
production node-store are application-specific and are not imported.
The runner checks the inherited adapter bytes; this alone does not prove
the cipher negotiated by a particular new connection.

The minimal outcome-first runner adapts the contract hash, sealed manifest,
atomic run-directory claim, receipt and append-only ledger pattern from
`zkfmi-crypto/research/cosnark-trial/src/main.rs` at revision
`9f95ffc0bb3206517ffadb70223f2ebbcad5e908`. That trial cannot run a Gemma circuit
directly. The imported reference bytes were verified against that revision:
`main.rs` SHA-256 `ba5ee7d72586defd54d512f5549973c666d957306c8b664036e50cb36257dc50`;
license SHA-256 `a73b5ebf7c508beb6fe5656541c95894ddd3ee7b222c4a2d88dfb77ce5cff3a2`.
Its MIT license is retained in `third-party/zkfmi-crypto-LICENSE`.
Run via `python -m app.mpc.spdz_trial experiment.json`; the contract and
source/image hashes must match. Export, compile and all declared parties run as
one closed candidate. A failed run never switches protocol or model.

Current evidence is a synthetic, single-host trial. Each party mounts only its
own input directory and TLS private key; the host orchestrator still prepares
all synthetic inputs and has host-level access. Demo certificates are inherited
from the pinned image. This is not independent bank operation or production
credential provisioning. The existing transformed Gemma weights and trained
classification head are retained; this is not an unchanged official Gemma
language-model inference. The browser path remains the explicitly limited
original prototype until a complete native result and integration are verified.

## Three-party and original-model target

`docker/Dockerfile.spdz-wise` builds upstream `sy-rep-ring-party.x` on that same
pinned image, preserving its hybrid-TLS adapter and `libSPDZ.so`. The resulting
image is `sha256:9f6282843e7633e5cee0c5949deca713712a319d17a900af4d0d8aefeb976287`;
upstream MP-SPDZ revision is `9d809599ea6ce627216a389ca7d984fbb75d0cb9`.
The new binary SHA-256 is
`7269affa2020b496ed4994b094098d04a9c6c1f7d177fd0e8297f4a89942df1b`.
The launcher checks both the inherited and new receipts before executing.
See [upstream protocol selection](https://github.com/data61/MP-SPDZ#finding-the-most-efficient-protocol).
Malicious security is an upstream protocol property under its assumptions;
these single-host runs do not establish independent-operator security.

`app/mpc/official_spdz_export.py` and `app/mpc/gemma_official.mpc` implement the
new target: the original cached `google/gemma-3-270m-it` checkpoint, all 18
layers, original embedding scaling, 1+weight RMSNorm, half-rotation RoPE,
causal/sliding masks, unscaled residuals and the tied LM-head rows for the four
authorized labels. No custom trained head or reduced layer count is used.
Public projection matrices use upstream mixed public/secret products; secret
attention and nonlinear operators remain inside MP-SPDZ. The declared first
quantization is uniform fixed point, f24/k48 in a 128-bit ring. This is not an
INT8/INT4 benchmark. Secret input embeddings are encoded by upstream `sfix`.

The exact evidence prompt has 584 tokens split [207, 148, 229] across the three
owners. The circuit accepts up to 1024 tokens; local attention still uses the
official 512-token window. Inputs are never truncated to meet the limit.
The export pins the cached checkpoint and records input IDs, weights, runtime
versions and hashes. Export/reference execution, compilation and native MPC
form one sealed candidate under contract v4. No final original-model MPC
outcome is claimed until its receipt exists.

The public synthetic conformance mode also returns maximum absolute error
against the already-public reference logits to party 0. This experiment-only
aggregate is excluded from the production output contract. Quantization is
user-authorized; class agreement and numerical error remain separate gates.

Umbra is intended as an aemeth product alongside zkFMI and Aethel. Reuse here
means pinned engine/transport bytes, standard cryptographic operators and
adapted evidence conventions. It does not mean the Rust qomm production
adapter, independent bank identity, key provisioning or Aethel financial
workflow has been integrated into this Python research application.
