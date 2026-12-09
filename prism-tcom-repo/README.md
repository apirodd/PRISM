# PRISM: A Physically Interpretable and Noise-Portable Descriptor of Channel Dynamics

Code and result files for the paper

> A. Piroddi, A. Kanakis, M. Opoku Agyeman, "PRISM: A Physically Interpretable and Noise-Portable
> Descriptor of Channel Dynamics for Motion Sensing and Zone-Type Inference", submitted to
> *IEEE Transactions on Communications*, 2026.

PRISM maps a window of W channel estimates to ten coefficients through a fixed computation
(shape, dynamics and an embedded Wiener–Hopf predictor), with a noise compensation that needs only a
noise floor estimated from the window. This repository reproduces every table and figure of the paper.

## Contents

```
src/          Python modules and command-line scripts (flat: modules import each other by name)
notebooks/    Google Colab notebooks for the Matterport3D benchmark (ray tracing needs a GPU runtime)
results/      The numbers behind every table and figure, as CSV/JSON, and the logs of the reproductions
```

| Module | Role |
|---|---|
| `exp_axis1.py` (`feats`) | shape and dynamic coefficients κ, ρ_eff, ζ, δ, μ, η |
| `wh_features.py` (`wh_features`) | Wiener–Hopf coefficients PE, ρ(W\*), r, mean\|λ\| |
| `prism_denoise.py` (`compensated`) | noise compensation of Section V (Proposition 4) |
| `prism_theory.py` | closed forms of Propositions 1–3 and their numerical checks |
| `sionna_semantic.py` (`synth_csi_window`) | window synthesis from traced paths, eq. (2) |
| `mp3d_recon.py`, `download_mp3.py` | survey of the Matterport3D buildings and download (see Data) |
| `mp3d_to_sionna.py` | mesh → Sionna RT scene with ITU-R P.2040 materials, anchors, AP positions |
| `mp3d_generate.py` | ray tracing at the anchors and window synthesis |
| `mp3d_paths.py`, `mp3d_eval.py`, `mp3d_robust.py`, `mp3d_motion.py` | path cache, evaluation, robustness, motion models |
| `rail5g_speed.py`, `rail5g_headtohead.py`, `rail5g_prism.py`, `rail5g_all_takes.py` | RAIL-5G experiments |
| `atc_speeds.py`, `atc_reproduce.py` | pedestrian speeds on ATC |
| `prop4_montecarlo.py` | Monte Carlo check of Proposition 4 at W = 32 |
| `dichasus_validation.py` | propagation-only test on DICHASUS cf0x |

## Installation

Analysis (everything except ray tracing), Python 3.11 or later:

```
pip install -r requirements.txt
```

Ray tracing on Google Colab (GPU runtime): the first block of each notebook installs
`requirements-colab.txt`. The benchmark was generated with sionna-rt 2.2.1, mitsuba 3.9.1 and numpy 2.4.6.

## Data

None of the datasets is redistributed here. Each must be obtained from its source under its own terms.

| Dataset | Source | Terms | Used for |
|---|---|---|---|
| Matterport3D | <https://niessner.github.io/Matterport/> | Terms of Use to be signed; they give the download URL, which `download_mp3.py` reads from the environment variable `MP3D_BASE_URL` | ray-traced benchmark |
| RAIL-5G, takes 1–8 | <https://www.iis.fraunhofer.de/rail-5g> | CC BY-SA 4.0 | speed on real 5G |
| ATC, sample day `atc-20121114` | <https://dil.atr.jp/crest2010_HRI/ATC_dataset/> | research use only | measured pedestrian speeds |
| DICHASUS cf0x | <https://doi.org/10.18419/darus-2854> | see the dataset page | propagation-only test |

## Reproducing the paper

Scripts are run from `src/`. Times are on one CPU core unless stated.

| Paper item | How to reproduce | Result files |
|---|---|---|
| Table II, Fig. 2 | `python3 -I prism_theory.py` (synthetic part); Matterport3D part: `notebooks/PRISM_MP3D_robustness.ipynb`, Block 5 (GPU) | `results/table2_theory_check.csv`, `results/theory_mp3d_paths.csv`, `results/fig2_*.csv`, `results/theory_data/` |
| Fig. 3 | `prism_theory.py` | `results/fig3_wh_bbp.csv`, `results/theory_data/theory_snr_threshold.csv` |
| Monte Carlo table of Prop. 4 | `python3 -I prop4_montecarlo.py OUT` (seconds) | `results/prop4_mc_white.csv`, `results/prop4_mc_coloured.csv` |
| Matterport3D scenes and windows, Fig. 4 | `notebooks/PRISM_MP3D_pilota.ipynb`, `PRISM_MP3D_multi.ipynb`, `PRISM_MP3D_velocity_control.ipynb` (GPU) | `results/fig4_*.csv` |
| Accuracy on unseen buildings, controls | `PRISM_MP3D_velocity_control.ipynb`, `PRISM_MP3D_robustness.ipynb` Block 4 | `results/motion_phi_plus.csv`, `results/robustness_dose.csv` |
| Table IV (robustness) | `PRISM_MP3D_robustness.ipynb` Blocks 2–3, `PRISM_MP3D_noise_compensation.ipynb` | `results/robustness_*.csv` |
| Table V (motion models, measured speeds) | `PRISM_MP3D_motion_patterns.ipynb`, `PRISM_MP3D_ATC_speeds.ipynb` | `results/motion_*.csv` |
| Section VI, Table III, Figs. 5–6 (RAIL-5G) | `python3 -I rail5g_speed.py TAKES CACHE`, then `rail5g_headtohead.py TAKES CACHE`, then `rail5g_all_takes.py TAKES CACHE OUT`; corridor vs open: `rail5g_prism.main(TAKES, takes=(1,2,3,4,5,6))` (about 10 min in total) | `results/rail5g_*`, `results/table3_rail5g_headtohead.csv`, `results/fig5_take*.csv`, `results/fig6_rail5g_snr.csv`, `results/rail5g_logs/` |
| Table VI, Fig. 7 (ATC) | `python3 -I atc_reproduce.py atc-20121114.csv OUT` (about 1 min) | `results/atc_*`, `results/fig7_atc_speed_density.csv`, `results/atc_logs/` |
| DICHASUS paragraph | `dichasus_validation.py` | |

`TAKES` is the folder with `take1.h5` … `take8.h5`; `CACHE` and `OUT` are any writable folders.
The ATC histogram written by `atc_reproduce.py` is identical, byte for byte, to
`results/atc_speed_hist.csv`, which the Matterport3D run with measured speeds reads.

The notebooks were written for Google Colab with the code in a Drive folder (`prism_code/`) and the
data in Drive folders set in their first cells; change those paths to run them elsewhere.

## Benchmark parameters

Appendix E of the paper lists every parameter of the Matterport3D benchmark. The sixteen buildings are
D7N2EKCX4Sj, E9uDoFAP3SH, PuKPg4mmafe, SN83YJsR3w2, TbHJrupSAjP, VFuaQ6m2Qom, VLzqgDo317F,
Vt2qJdWjCF2, VzqfbhrpDEA, XcA2TqTSSAj, fzynW3qQPVF, gTV8FGcVJC9, rPc6DW4iMge (pilot), rqfALeAoiTq,
s8pcmisQ38h and wc2JMjhGNzB.

## Citation

See `CITATION.cff`.

## Licence

Code: MIT licence (`LICENSE`). The files in `results/` are derived numbers; the datasets they come
from keep their own terms (see Data).
