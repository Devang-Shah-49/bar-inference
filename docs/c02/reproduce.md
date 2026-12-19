# Run the BAR decision parity checks

Replays fixed recorded sequences through the training pass and the served KV-cache path and checks that they make the same decisions. It also checks per-game history in a small serving loop.

## Setup and inputs

C02 uses the C01 environment and Devang's shared input bundle (`hpml-c04-b04-frozen-inputs.zip`). Do not rebuild the weights. See [C01 reproduction](../c01/reproduce.md).

```sh
python -m pip install torch==2.11.0
python -m pip install -r scripts/c01/requirements-bar.txt
unzip hpml-c04-b04-frozen-inputs.zip -d tmp
```

## Run

```sh
python scripts/c02/check_parity.py --inputs tmp/c01-inputs --devices cpu cuda:0 --output-dir tmp/c02-full
```

This takes about 1.5 minutes. The exit code is 0 only if everything passes. Use `--devices cpu` without a GPU.

To check another backend against existing fixtures, add a class to `BACKENDS` in `parity_reference.py` and run:

```sh
python scripts/c02/check_parity.py --inputs tmp/c01-inputs --fixtures tmp/c02-full/fixtures \
  --backend <name> --devices cuda:0 --skip-controls --output-dir tmp/c02-<name>
```

Reference endpoint for Team D (`--once MATCH DECISION` prints one answer instead):

```sh
python scripts/c02/serve_reference.py --inputs tmp/c01-inputs --port 8765
curl 'http://127.0.0.1:8765/decision?match=d2b6b16a453a0b1db4c263d5aa0bc683&decision=640'
```

On Colab, use a T4 runtime and upload the bundle zip. Colab's notebook plotting backend does not work in scripts, hence `MPLBACKEND=Agg`:

```sh
!git clone -b team-c/c02-parity-checks https://github.com/Na00s/hpml.git
%cd hpml
!pip install -q -r scripts/c01/requirements-bar.txt
!unzip -q /content/hpml-c04-b04-frozen-inputs.zip -d tmp
!MPLBACKEND=Agg python scripts/c02/check_parity.py --inputs tmp/c01-inputs --devices cpu cuda:0 --output-dir tmp/c02-colab
```

## Code and outputs

- `check_parity.py`: CLI and step order.
- `parity_study.py`: settings, cases, checkpoints.
- `parity_reference.py`: training and served paths, sampling.
- `parity_fixtures.py`: replay loops and saved reference fixtures.
- `parity_checks.py`: comparisons and negative controls.
- `parity_service.py`: per-game serving loop and its checks.
- `parity_results.py`: summary and figure.
- `serve_reference.py`: Team D endpoint.

Outputs go to the output directory and a ZIP: fixtures, per-decision and per-case CSVs, controls, service checks, the figure and `completion.json`.

[Measured results](results.md).
