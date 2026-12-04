# Anchor images

Place your observed (real) anchor frames here before running
`scripts/inference/run_months.py`. Each anchor is a square PNG named by its
acquisition date, for example:

```
src/
  20200229.png
  20220116.png
  20231127.png
  20250113.png
  20250525.png
```

For the Chengdu demo the five images above are the inputs. They are not
included in this repository (see docs/datasets.md for their source and
licensing status).

Alternatively, point the `DATA_DIR` environment variable at any directory
containing your own anchor PNGs.
