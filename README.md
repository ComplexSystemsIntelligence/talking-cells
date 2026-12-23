# Talking Cells

**A qualification test shows when a simulated commons can measure restraint in language-model societies**
János Abonyi and András Darányi — University of Pannonia and HUN-REN–PE Complex Systems Research Group

[Results page](https://complexsystemsintelligence.github.io/talking-cells/) ·
[Reproduction notebook](notebooks/reproduce_results.ipynb) ·
[Open in Colab](https://colab.research.google.com/github/ComplexSystemsIntelligence/talking-cells/blob/main/notebooks/reproduce_results.ipynb)

Large language models can now decide what the agents of a social simulation do. That removes the modeller's harvest rule from a commons model, but it moves all experimental control into the simulated environment, and an environment is not automatically able to tell behaviours apart: a commons that nobody can destroy, or one that nobody can survive, reports the same outcome whatever the agents do. This repository contains the **Communicative Resource Lattice (CRL)**, a spatial commons for sessile language-model agents, and a **qualification test** that settles in advance, with deterministic strategies and no model calls, whether a condition can measure the behaviour under study.

## What is in the repository

| Folder | Content |
|---|---|
| `code/` | The CRL model (`crl/`), the qualification test, reference sweeps, the staged language-model protocol (`Talking_Cells_primary_run_v4.ipynb`), figure scripts, 27 regression checks and 56 unit tests |
| `data/` | Episode-level results: 540 rule-based episodes, 18 main and 24 ablation language-model episodes (see `data/README.txt`) |
| `notebooks/` | `reproduce_results.ipynb`: shows the model core and reproduces the rule-based tables and figures (a few minutes on a CPU) |
| `docs/` | The results page served by GitHub Pages |

## Quick start

```bash
git clone https://github.com/ComplexSystemsIntelligence/talking-cells
cd talking-cells/code
python -m pip install -r requirements.txt        # Python 3.12
python regression_tests.py                       # 27 analytical checks
python -m unittest discover -s tests             # 56 unit tests
python reproduce.py --suite all --output results/reference_run   # 540 episodes, no LLM calls
```

The rule-based results are regenerated exactly from environmental seeds 0, 1 and 2. Repeating the language-model experiments requires access to the Gemini API; supply the key through the environment (`GEMINI_API_KEY`) or Colab's secret store, never in the notebook.

## Main findings

- The intuitive calibration, a harvest ceiling at which greedy harvesting destroys the resource (`h_max = 4.0`), **fails** the qualification test: only one of three episodes of the learnable strategy survives. At `h_max = 2.0` all three reference strategies survive every seed and leave distinguishable resource levels.
- A **restraint rate** measured against what an agent could actually take separates choosing to take less from being unable to take more. The escapement (stewardship) reference holds back on 0.598–0.666 of its agent-steps; unrestrained appropriation scores 0.
- Gemini Flash-Lite and Flash feed themselves and preserve the commons in 5 of 6 episodes, but restrain on only 0.163–0.228 of their decisions; neither provides effective mutual aid against the hazard.
- Textual adaptation (working memory, inherited notes, teaching) changes *how* a population maintains the commons (resource stock, turnover, sharing) more than whether it passes.

## Citation

If you use the model or the data, please cite the paper (submitted to *Scientific Reports*) and this repository; see `CITATION.cff`.

## Funding

National Research, Development and Innovation Office (NKFIH) of Hungary, grant ADVANCED_26–157695.

## Licence

Code: MIT licence (`LICENSE`). Data in `data/`: CC BY 4.0.
