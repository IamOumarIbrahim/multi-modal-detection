<div align="center">

# Causal Temporal Filtering for Reliable Alerts in Dual-Stream UAV Search and Rescue Detection

**Oumar Ibrahim**, **Mohamad Khairi bin Ishak** — University of Sharjah

![Status](https://img.shields.io/badge/Status-Research-black)
![Venue](https://img.shields.io/badge/ICSPIS-2026-black)
![Python](https://img.shields.io/badge/Python-3.11%2B-black)
![License](https://img.shields.io/badge/License-Apache%202.0-black)

<p>Causal temporal post-processing suppresses false drone search and rescue alerts by up to 77% with sub-millisecond decision latency.</p>

<img src="figures/render_uav.png" alt="UAV search and rescue camera footprint split into dual 640x640 tiles" width="800">

*Figure 1: Dual-stream unmanned aerial vehicle search and rescue pipeline splitting high-resolution video into 640×640 tiles for lightweight YOLO11n object detection.*

</div>

## Summary

Unmanned aerial vehicle (UAV) search and rescue missions suffer from detector flicker where transient false alarms trigger costly hover maneuvers and drain battery reserves. This project evaluates six causal temporal filtering strategies on synchronized visible red-green-blue (RGB) and pseudo-thermal infrared video streams across desert, forest, and alpine biomes. Dual lightweight You Only Look Once (YOLO11n) detectors feed a late-fusion maximum gate and a five-frame causal window spanning 166.7 milliseconds at 24 frames per second. Causal filtering reduces false alerts from 9.0 down to 1.7 per minute while preserving over 87% alert recall with sub-millisecond decision latency.

## Key results

Evaluation across 24 held-out test sequences (5,570 frames) demonstrates that causal post-processing suppresses up to 77% of false alerts with negligible computation overhead.

| Decision Method | Threshold $\tau^*$ | Tile Recall / % | False Alerts / min | Frame F1 | Alert Latency / ms |
|---|---:|---:|---:|---:|---:|
| M1: Raw Thresholding | 0.43 | **92.3** | 9.0 | 0.813 | **188.9** |
| M2: Five-Frame Moving Average | 0.57 | 84.6 | 2.1 | 0.781 | 592.3 |
| M3: Five-Frame Median Filter | 0.49 | **92.3** | 3.6 | 0.805 | 291.7 |
| M4: Five-Frame History Consensus | 0.49 | **92.3** | 3.6 | 0.802 | 313.9 |
| M5: Learned Mamba-SSSM | 0.73 | 87.7 | **1.7** | 0.717 | 587.5 |
| M6: Learned GRU Baseline | 0.50 | 86.2 | 3.7 | **0.822** | 577.3 |

## Figures

<p align="center">
  <img src="figures/fig_tradeoff.png" alt="False alerts versus recall trade-off for six decision methods" width="750"><br>
  <em>Figure 2: Alert recall versus false-alert rate across decision strategies, showing the Pareto frontier formed by median filtering and Mamba selective state-space models.</em>
</p>

<p align="center">
  <img src="figures/fig_raster.png" alt="Alert raster across all 24 held-out test sequences" width="750"><br>
  <em>Figure 3: Temporal alert raster across 24 test tiles comparing raw thresholding against moving-average filtering, where grey bands indicate ground-truth target visibility.</em>
</p>

<p align="center">
  <img src="figures/fig_biomes.png" alt="Multi-modal synthetic dataset across desert, forest, and snow biomes" width="750"><br>
  <em>Figure 4: Dual-stream visible and pseudo-thermal representations across desert, forest, and alpine wilderness environments with person bounding boxes.</em>
</p>

## Reproduce

The benchmark runs on standard central processing unit (CPU) hardware using precomputed confidences stored in `runs/detect/unified_confidences_cache.json`.

```bash
git clone https://github.com/IamOumarIbrahim/multi-modal-detection.git
cd multi-modal-detection
pip install -e ".[dev,figures]"

# Run unit tests
pytest

# Evaluate locked thresholds and print paper tables
python scripts/evaluate_locked_thresholds.py

# Full reproduction including tables, figures, and manuscript verification
python scripts/reproduce.py --verify
```

<details>
<summary>Repository layout</summary>

```text
├── configs/     # YOLO detector training configurations
├── data/        # Annotation exports and episode split manifests
├── figures/     # Manuscript plots, architecture diagrams, and demos
├── manuscript/  # LaTeX source files and compiled IEEE conference paper
├── runs/        # Precomputed detector confidence caches and evaluation logs
├── scripts/     # Training, evaluation, figure rendering, and reproduction pipelines
├── src/mmsar/   # Core library for causal filters, sequence models, and metrics
└── tests/       # Unit test suite verifying filters, metrics, and causality
```

</details>

## Citation

```bibtex
@inproceedings{ibrahim2026causal,
  title     = {Causal Temporal Filtering for Reliable Alerts in Dual-Stream {UAV} Search and Rescue Detection},
  author    = {Ibrahim, Oumar Mamoun and bin Ishak, Mohamad Khairi},
  booktitle = {Proc. 9th International Conference on Signal Processing and Information Security (ICSPIS)},
  address   = {Dubai, United Arab Emirates},
  year      = {2026}
}
```

## Affiliation & License

Oumar Ibrahim and Mohamad Khairi bin Ishak, University of Sharjah. Released under the [Apache License 2.0](LICENSE).
