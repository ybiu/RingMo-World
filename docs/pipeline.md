# Pipeline

The project follows the same separation used by model repositories: data preparation, inference, and result packaging are independent stages.

`scripts/run_all.sh` drives all stages end to end (`--dry-run` prints the plan without
executing anything). The two links that used to be manual are now scripted:
staging anchors from `work/` into `src/`, and picking monthly frames from `out/` into `gen/`.

## Chengdu demo (temporal interpolation)

```text
raw GeoTIFF
   │
   ├─ scripts/preprocess/step1_downsample.py     → work/<date>_1024.png, work/<date>_2048.png
   ├─ scripts/preprocess/step2_diagnose.py       → work/report_diagnose.txt
   └─ scripts/preprocess/step3_harmonize.py      → work/<date>_2048h.png
          │
          ├─ (run_all.sh) copy work/<date>_1024.png → src/<date>.png   [anchor staging]
          │
          └─ scripts/inference/run_months.py   →  out/<seg>/f00…f44.png
                    │
                    ├─ scripts/postprocess/select_frames.py   →  gen/<seg>_<idx>.png
                    │     idx = floor((m-m0)/(m1-m0)*(n-1) + 0.5), plan in configs/months_plan.json
                    │     `--verify-step4` cross-checks against step4_assemble.py
                    │
                    ├─ scripts/postprocess/step4_assemble.py   →  outputs/monthly_optical/2024-XX.png
                    ├─ scripts/postprocess/step5_video.py      →  outputs/月度序列_2024.mp4
                    └─ scripts/postprocess/step6_raw.py        →  outputs/月度序列_2024_原片.mp4
```

`step4_assemble.py` reads anchor files named `<date>_2048h.png`, so `WORK_SIZE` must stay
`1024` (step3 writes `2 × WORK_SIZE`). `run_all.sh` rejects other values during preflight.

## Paper evaluation — video prediction

```text
dataset/
  SOSB_512/<seq_id>/{1..32}.jpg
  DOSB_512/<seq_id>/{1..32}.jpg
  DODB_512/<seq_id>/{1..32}.jpg
   │
   └─ scripts/inference/run_prediction.py
         4 condition frames → 5 predicted frames
         expert selected by regime directory (SOSB / DOSB / DODB)
         output: pred/<tag>/<regime>/<seq_id>/predict_{0..3}.mp4
```

## Paper evaluation — urban expansion (interpolation)

The Chengdu multi-anchor demo in `run_months.py` follows the same inpainting
protocol as the urban expansion frame interpolation experiment (Section IV-D).
The dataset used in the paper (300 Chinese cities, 1984–2020) is not publicly
released; `run_months.py` can be used as a drop-in with any pair of anchor images.

The repository contains orchestration code only. Model checkpoints, LoRA weights, source imagery, logs, and generated media are external artifacts.
