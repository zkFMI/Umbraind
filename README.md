# Umbraind

Umbraind is a research implementation of confidential credit review using fictional banks and synthetic ledgers. Three participants contribute a query, policy inputs and ledger features. A frozen Gemma 3 270M encoder produces local features. The native MP-SPDZ circuit computes monetary comparisons in integer yen and releases a four-way decision and five reason bits to party 0.

## Run the synthetic inspector

Use Python 3.12. In a virtual environment, install the web dependencies and start the application.

```sh
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` to inspect the eight authored cases. The review action requires a native worker. The inspector displays the current execution result, and reports an unavailable worker with HTTP 503.

## Run native reviews

The worker requires the pinned zkFMI MP-SPDZ engine, its three-party SPDZ-wise binary and the original model. Obtain the model through your own authorized access to [Google's checkpoint](https://huggingface.co/google/gemma-3-270m-it). The loader checks revision `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3` and the SHA-256 of `model.safetensors`. Point `UMBRA_MODEL_SNAPSHOT` at a local snapshot directory named for that revision, or use the corresponding local Hugging Face cache.

The [engine provenance](docs/ZKFMI_REUSE.md) and [build recipe](docker/Dockerfile.spdz-wise) identify the original base image and TLS adapter. The worker enforces its engine pin. A compatible, provisioned engine is required for a native review. Each request creates fresh party inputs, runs all three parties and records the input and receipt digests. The first run reconstructs the local projections from the included 64 synthetic training rows. Keep private task inputs, party material and generated receipts outside version control.

```sh
python -m pip install -r requirements-gemma.txt
python -m uvicorn app.native_worker:app --host 127.0.0.1 --port 8766
# In a second terminal
UMBRA_NATIVE_URL=http://127.0.0.1:8766 python -m uvicorn app.main:app --host 127.0.0.1 --port 8080
```

The inspector and native worker share one host in this research configuration. The inspector exposes its synthetic inputs. Independent bank operators, authentication of real financial records and decision accuracy on real borrowers require separate validation.

## Development checks

```sh
python -m pytest
node --test tests/test_ui_state.cjs
```

The retained legacy token model maps the four one-yen boundary examples to the same token sequence. Its historical all-cases oracle comparison currently fails. The native review circuit receives integer-yen amounts directly. Its source is [gemma_confidential_credit_yen.mpc](app/mpc/gemma_confidential_credit_yen.mpc).

## Distribution

This source release includes the application, circuits, tests, synthetic training examples and trained fusion classifier. Operators acquire the original checkpoint and provision their own MP-SPDZ runtime. Generated projections and historical execution archives are maintained separately. The Gemma terms and use restrictions apply to Gemma and its derivatives. The included upstream components retain their original licenses. See [notices](NOTICE.txt) and the [third-party agreements](docs/third-party).
