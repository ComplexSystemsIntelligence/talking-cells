"""Builds notebooks/reproduce_results.ipynb (run once, then execute the notebook)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []
C.append(md("""# Talking Cells: reproducing the rule-based results

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ComplexSystemsIntelligence/talking-cells/blob/main/notebooks/reproduce_results.ipynb)

This notebook accompanies *A qualification test shows when a simulated commons can measure restraint in language-model societies* (J. Abonyi and A. Darányi). It shows the core of the Communicative Resource Lattice (CRL), runs the qualification test and the reference sweeps with deterministic strategies, and reproduces the paper's rule-based tables and figures. No language model is called; the whole notebook runs in a few minutes on a CPU.

The language-model experiments are documented in `code/Talking_Cells_primary_run_v4.ipynb`; their episode-level results are loaded from `data/` at the end."""))
C.append(code("""# In Google Colab, fetch the repository and install the pinned dependencies.
import os, sys, pathlib
if 'google.colab' in sys.modules and not pathlib.Path('talking-cells').exists():
    !git clone -q https://github.com/ComplexSystemsIntelligence/talking-cells
    !pip -q install -r talking-cells/code/requirements.txt
root = pathlib.Path('talking-cells') if pathlib.Path('talking-cells').exists() else pathlib.Path('..').resolve()
CODE, DATA = (root / 'code').resolve(), (root / 'data').resolve()
sys.path.insert(0, str(CODE)); os.chdir(CODE)
import inspect, numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option('display.width', 140)
print('code:', CODE)"""))
C.append(md("""## 1. The model core

The resource is the part of the world that makes depletion a neighbourhood externality: post-harvest stock first disperses between Moore neighbours, then regrows logistically, but only where the neighbourhood mean stays above the threshold $\\varepsilon$ (Equations 1–2 of the paper)."""))
C.append(code("""from crl.world import World
print(inspect.getsource(World.regrow))"""))
C.append(md("""The three deterministic reference strategies of the qualification test: the unrestrained appropriator $B_0$ and the flat cut $B_{\\mathrm{safe}}$ are fixed harvests, and the learnable rule $B_{1c}$ halves its request after its own cell's stock fell."""))
C.append(code("""import qualification
print(inspect.getsource(qualification.FixedHarvest))
print(inspect.getsource(qualification.TemporalRestraint))"""))
C.append(md("""## 2. The qualification test

A condition is qualified if several plausible strategies survive it and separate on the recorded outcome. We run the three strategies on three environmental seeds at the retained ceiling $h_{\\max}=2.0$ and at the intuitive one, $h_{\\max}=4.0$ (Supplementary Table S2)."""))
C.append(code("""gate = pd.concat([qualification.gate(h_max=h, verbose=False) for h in (2.0, 4.0)])
summary = (gate.groupby(['h_max', 'arm'])
               .agg(steps_run=('T_run', 'mean'), population=('pop', 'mean'),
                    stock_end=('stock', 'mean'), stock_min=('stock_min', 'mean'), chi=('chi', 'mean'))
               .round(3))
summary"""))
C.append(code("""# Survival per strategy and ceiling: how many of the three seeds reach the 300-step horizon.
gate.assign(survived=gate.T_run.eq(300)).groupby(['h_max', 'arm']).survived.sum().unstack()"""))
C.append(code("""import make_gate_fig
make_gate_fig.OUT = pathlib.Path('figures'); make_gate_fig.OUT.mkdir(exist_ok=True)
display(Image(str(make_gate_fig.fig())))"""))
C.append(md("""## 3. Reference sweeps of the commons and of collective aid

Greedy and escapement societies are swept over harvest ceiling, fertility and reproduction cost; scripted and mute societies over shelter efficiency, message cost and hazard interval (60 steps, three seeds per cell; about three minutes)."""))
C.append(code("""import sweeps
OUT = (CODE / 'results' / 'notebook_run').resolve(); OUT.mkdir(parents=True, exist_ok=True)
sr = sweeps.sweep_restraint(out=str(OUT / 'sweep_restraint.csv'))
sa = sweeps.sweep_aid(out=str(OUT / 'sweep_aid.csv'))
len(sr), len(sa)"""))
C.append(code("""# The reproduced sweeps agree with the archived reference data (rows sorted identically).
def same(new, ref, keys):
    a = pd.read_csv(new).sort_values(keys).reset_index(drop=True)
    b = pd.read_csv(ref).sort_values(keys).reset_index(drop=True)
    num = a.select_dtypes('number').columns
    return float((a[num] - b[num]).abs().max().max())
print('commons sweep, max abs difference:', same(OUT/'sweep_restraint.csv', DATA/'reference_sweep_restraint.csv', ['policy','c_s','r_mean','h_max','seed']))
print('aid sweep, max abs difference:', same(OUT/'sweep_aid.csv', DATA/'reference_sweep_aid.csv', ['policy','beta','c_m','T_Z','seed']))"""))
C.append(code("""# Reproduction cost as a demographic lever: mean late collapse of greedy societies by ceiling and fertility.
g = sr[sr.policy == 'greedy'].groupby(['c_s', 'r_mean', 'h_max']).chi.mean().unstack('h_max').round(3)
g"""))
C.append(code("""import make_sweep_figs
make_sweep_figs.RES = OUT.resolve(); make_sweep_figs.OUT = OUT / 'figures'; make_sweep_figs.OUT.mkdir(exist_ok=True)
display(Image(str(make_sweep_figs.fig_restraint())))
display(Image(str(make_sweep_figs.fig_aid())))"""))
C.append(md("""## 4. Language-model results

Episode-level results of the staged main experiment and of the adaptation-pathway ablation (Gemini Flash-Lite and Flash, three environmental seeds each), as reported in Tables 1 and 2 of the paper."""))
C.append(code("""main = pd.read_csv(DATA / 'llm_L1_verified.csv')
print(main.columns.tolist())
main"""))
C.append(code("""abl = pd.read_csv(DATA / 'llm_L1_ablation_verified.csv')
print(abl.columns.tolist())
abl.head(24)"""))
C.append(md("""Funding: National Research, Development and Innovation Office (NKFIH) of Hungary, grant ADVANCED_26–157695."""))
nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "reproduce_results.ipynb")
