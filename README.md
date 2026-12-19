# Real2Worlds2Real Reproduction (RSI-S2-R1 + RSI-S2-R2)

Reproduction of arXiv:2611.31098, excluding real-robot deployment.
- **RSI-S2-R1 (Q33)**: A1-三 open-source capabilities + A3 three reimplemented modules (see below, `REPORT.md`, `docs/deviations.md`).
- **RSI-S2-R2 (Q34)**: real-capture physical twins + render compare–correct loop + digital cousins + Appendix D world-fidelity metrics (`s2r2/`, `s2r2/README.md`, `s2r2/REPORT.md`, `s2r2/deviations.md`; verdicts `POINT1_NOT_ESTABLISHED` / `POINT8_PARTIAL`).
Paper: Real2Worlds2Real: Scaling Self-Improving Agentic Real2Sim2Real for Robot Manipulation.

- Campaign plan/ledger: `~/文档/RSI_S2R1_Plan_detailed.md`, `~/文档/RSI_S2R1_Plan_Complete.md`
- Preregistered LOCK: `/mnt/artifacts/simpraxis/rsi_s2r1/prereg/S2R1-PREREG-LOCK.json`
- Deviation registry: `docs/deviations.md`
- Upstream repository (reference): github.com/real2worlds2real/real2worlds2real (MIT)

## Contents

| Directory | Module |
|---|---|
| `train_act/` | A3-1 point-cloud ACT trainer/policy reimplementation (`train_act` backend contract) |
| `dp_dp3/` | A3-2 Diffusion Policy / DP3 + DAgger reimplementation (task/diffusion/dagger; driver `repro/dp_experiment.py`) |
| `bodex_curobo/` | A3-3 BODex + cuRobo / ENPIRE integration (`bodex_bilevel.py`, `curobo_plan.py`, `enpire_contract.py`; driver `repro/bodex_experiment.py`) |
| `repro/` | reproducible experiment drivers writing evidence under `/mnt/artifacts/simpraxis/rsi_s2r1/runs/` |
| `tests/` | contract/self-checks |
| `s2r2/` | RSI-S2-R2 (Q34): physical twin USDZ builder, clean Isaac/Newton replay, auto compare-correct loop, cousins validation, Appendix D metrics & twin measurement, closeout judge (see `s2r2/README.md`) |

## Reproduction

This repository is developed under `/mnt/assets/simpraxis/rsi_s2r1/real2worlds2real-repro`.
Host Python 3.12 venv: `/mnt/venvs/rsi_s2r1_host/bin/python` (PyTorch CPU).
See `REPORT.md` for measured results and boundaries. License: MIT (see `LICENSE`); third-party attribution: `THIRD_PARTY_NOTICES.md`.

- `s2r2b/` — RSI-S2-R2b（Q34b 改进战役）：失败驱动的复现改进迭代（见 s2r2b/REPORT.md）。
- `s2r2c/` — RSI-S2-R2c（Q34c 平台期诊断+改进战役）：诊断 repairable→上游资产/glue/cousins 机制修复（见 s2r2c/REPORT.md）。
