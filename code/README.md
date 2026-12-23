# Talking Cells

Source code for the Communicative Resource Lattice and the experiments in
*Talking Cells: Qualifying a Spatial Commons So That Restraint Can Be Measured
in Language-Model Societies* by János Abonyi and András Darányi.

The package contains the spatial model, rule-based reference experiments,
Gemini policy interface, a standalone experiment notebook, figure generators,
paired analysis and offline verification tests. Resource and agent energy use
the same unit. Measurement definitions and timing are in
[docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

## Environment

Use Python 3.12 and install the pinned dependencies:

```text
python -m pip install -r requirements.txt
```

Prepare the local text tokenizer once:

```text
python -c "from google.genai.local_tokenizer import LocalTokenizer; LocalTokenizer('gemini-2.5-flash')"
```

The first tokenizer use may download a public model file. Subsequent token
counting is local and requires no API credential or text generation. The
tokenizer is configured independently of the generation client and must match
the model family used in an experiment.

## Verify the model

Run from this directory:

```text
python regression_tests.py
python -m unittest discover -s tests -v
```

Tests cover energy and resource balances, stopping, information and token
limits, admissible actions, outcome feedback, communication estimators and
experimental control flow. They use local responses and block network access;
they do not establish live provider compatibility or empirical model capability.

## Reproduce rule-based reference experiments

```text
python reproduce.py --suite all --output results/reference_run
```

The output directory must be new. This runs 540 episodes at world-seeds 0, 1
and 2: 18 qualification episodes, 6 behavioural reference-band episodes,
12 reference-ladder episodes, 216 commons-sweep episodes and 288 aid-sweep
episodes. It makes no language-model calls. Every episode retains its effective
configuration, stopping reason and compressed event tables; the manifest
identifies source files and dependency versions.

Generate figures from that output:

```text
python make_sweep_figs.py --results results/reference_run
python make_gate_fig.py
```

The sweep figures are written below the selected results directory. The gate
figure runs its rule-based qualification trajectories and writes to `figures/`.
The optional `crl.experiments` module provides additional scarcity, topology and
hazard-speed controls, separate from the 540-episode primary suite.

## Run language-model experiments

Open `Talking_Cells_primary_run_v4.ipynb` in Jupyter, VS Code or Colab. The
notebook embeds the same runtime source distributed in this package and creates
a separate experiment directory on each setup. Preserve that directory.

Part A evaluates rule-based references. Part B sends requests to the Gemini API
and consumes the account's quota or budget. Supply `GEMINI_API_KEY` through the
process environment, or Colab's secret store, outside the source package.
Credentials must not be written into the notebook, logs or result archives.

The default `SMOKE=True` is a short single-seed interface rehearsal. It is not
confirmatory evidence. With `SMOKE=False`, the fixed horizons are 40/300/60/60
steps and each reached model/condition uses world-seeds 0, 1 and 2. The declared
models are `gemini-2.5-flash-lite` and `gemini-2.5-flash`, temperature 0.7,
total output limit 2048 tokens and thinking budget zero. Stored memory remains
limited to 256 tokens, inherited notes to 64 tokens and teaching texts to
64 tokens per recipient; these capacities are applied independently of the
total response limit. Availability and complete
structured replies must be checked with the account before scientific collection.

The qualification gate must pass before model calls. Each model stops after a
rung with no successful seed. Reached commons and natural-language aid blocks
have nested adaptation arms none, W, W+G and W+G+T, with independent caches.
An episode with provider failures above 2% suspends continuation. Its explicit
run ID may be selected for replacement; both attempts and their linkage remain
in the export. A scientific failure does not trigger a repeated episode.

The export contains effective configurations, responses, main and probe
decisions, actions, states, events, failure/cache counters and source hashes.
The detailed frames are saved when an episode completes; response traces and
caches are also saved on a handled interruption. A forcefully terminated process
has no automatic state-resume facility.

## Analyse exported model results

Unpack an exported primary experiment and run:

```text
python analyse_results.py path/to/exported/results path/to/new_analysis
```

The analysis resamples matched world-seed pairs 5000 times and reports 95%
percentile intervals and between-seed spread. Three complete world pairs are
required. Smoke and explicitly marked integration data are rejected. The
script enumerates available contrasts; their registered or exploratory role
must be specified in the study's analysis plan. Unreached higher rungs are not
imputed.

## Source identity and data

`SOURCE_MANIFEST.json` lists the distributed files and their SHA-256 hashes.
The notebook's embedded runtime is a fixed source snapshot. A source edit does
not automatically update an existing notebook; both must describe the same
implementation before a new experiment.

This source archive contains no empirical model outputs or credentials.
Experiment data and the manuscript are separate research artifacts.
