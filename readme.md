# QuickDraw stroke-boundary robustness

Can a classifier change its prediction when a stroke is split at a shared endpoint and the drawing looks identical? This project compares an ordinary stroke-sequence LSTM with duplication-only augmentation, boundary augmentation, canonical preprocessing, and a raster CNN on ten QuickDraw categories.


## Deliverables

| P1 Deliverables            | Behavior and files                                                                                                                                                                                                                                                                          |
|----------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Data download and cleaning | Downloads the simplified drawings, validates stroke coordinates, and removes duplicates. The exclusion table records 181 exclusions among 1,516,243 loaded records. [Preparation script](scripts/prepare_data.py) · [Cleaning code](qdrobust/data.py) · [Exclusions](results/exclusions.md) |
| Dataset splits             | Assigns drawings to splits by ID and records the selected originals in manifests covering 40,000 training, 5,000 validation, and 5,000 test drawings. [Manifests](splits/)                                                                                                                  |
| Feature representation     | Encodes each point as its horizontal and vertical displacement divided by 255, plus a stroke-end flag. [Encoder](qdrobust/transforms.py)                                                                                                                                                    |
| Exploratory data analysis  | Summarizes point counts, stroke counts, and eligible split locations across all 40,000 training drawings. [EDA results](results/eda_4000.json) · [EDA figure](figures/eda_4000.png)                                                                                                         |
| Verification               | Checks split sizes, ID uniqueness, agreement with the manifests, and reconstruction of coordinates from the encoded displacements. [Data checks](scripts/check_data.py)                                                                                                                     |

| P2 Deliverables                 | Behavior and files                                                                                                                                                                                                                                                                                                                              |
|---------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Shared LSTM                     | Two packed, forward LSTM layers, 128 hidden units each, and a ten-class head using each drawing's last valid state. [Model](qdrobust/lstm.py) · [Architecture figure](figures/lstm_architecture.svg)                                                                                                                                            |
| Shared training pipeline        | A single trainer handles all four LSTM conditions and the existing raster CNN. It controls seeded initialization, minibatch order, condition-specific views, clean validation, bias-exempt AdamW decay, gradient clipping, early stopping, and best checkpoints. [Trainer](qdrobust/training.py) · [Command-line entry point](scripts/train.py) |
| Pilot tuning                    | Four ordinary-LSTM fits used the same class-balanced subset, seed 16, and ten-epoch budget. Each processed 2,560 training originals per epoch and was scored on 1,000 clean validation originals. The winning cross-entropy was 1.8940. [Frozen selection and all 40 epoch records](results/lstm_pilot.json)                                    |
| Training curves and report text | Loss and accuracy curves cover training and clean validation for every candidate. The plotting script also accepts full-run histories. [Curves](figures/lstm_pilot_curves.png) · [Plotting script](scripts/plot_training.py) · [Report section](report/lstm.md)                                                                                 |
| Verification                    | Checks cover parameter count, optimizer groups, padding invariance, unsorted batch order, transformed sequences longer than 512 points, and reloading pilot checkpoints. [LSTM checks](scripts/check_lstm.py)                                                                                                                                   |

| P3 Deliverables        | Behavior and files                                                                                                                                                                                                                                             |
|------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Paired transformations | Duplicates the same interior points in both variants. Fragmentation also marks the first copy as a stroke end, giving the pair identical coordinates and lengths. [Transforms](qdrobust/transforms.py)                                                         |
| Canonicalization       | Joins consecutive strokes that share an endpoint and collapses repeated coordinates within a stroke. [Canonicalization code](qdrobust/transforms.py)                                                                                                           |
| Training views         | Uses the run seed, epoch, and drawing index to give duplication and boundary augmentation the same point mask and the same decision about whether to transform the drawing. [Training views](qdrobust/variants.py)                                             |
| Evaluation masks       | Shares point masks across models and seeds. Increasing the selection rate retains the points selected at lower rates. [Evaluation variants](qdrobust/variants.py)                                                                                              |
| Verification           | Checks on hand-built and real drawings confirm that the variants preserve drawn segments and rasters and produce identical sequences after canonicalization. [Transform checks](scripts/check_transforms.py) · [Paired-view checks](scripts/check_variants.py) |

| P4 Deliverables | Behavior and files                                                                                                                                                                                                                                                     |
|-----------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Rasterization   | Draws each stroke on a binary 256 x 256 canvas and averages 4 x 4 blocks to produce the CNN’s 64 x 64 input. [Rasterizer](qdrobust/raster.py)                                                                                                                          |
| Raster examples | Shows one rasterized drawing from each of the ten categories. [Example figure](figures/raster_examples.png)                                                                                                                                                            |
| CNN baseline    | Uses three convolutional layers, global average pooling, dropout, and a ten-class head with 93,962 trainable parameters in total. [CNN](qdrobust/cnn.py)                                                                                                               |
| Verification    | Checks that paired transformations produce identical rasters. Model checks cover layer shapes, parameter count, dropout behavior, and identical evaluation logits for identical rasters. [Raster checks](scripts/check_raster.py) · [CNN checks](scripts/check_cnn.py) |

## Data

40,000 training, 5,000 validation and 5,000 test drawings were used for the dataset across the 10 categories, after cleaning.

### Cleaning and Exclusions

| Exclusion reason | Count |
|---|---:|
| Too long (> 512 points) | 92 |
| Same-label duplicate | 74 |
| Conflicting-label duplicate | 15 |
| Empty, malformed or out-of-range | 0 |
| **Total excluded** | **181 of 1,516,243 (0.012%)** |

Per-category counts: [results/exclusions.md](results/exclusions.md) · Raw counts: [splits/filter_counts.json](splits/filter_counts.json) · Code: [qdrobust/data.py](qdrobust/data.py)

### Train/validation/test split

The identifier was hashed with MD5, taken modulo 10, with groups 0-7 for training, 8 for validation, and 9 for testing. Raw ids are even, so plain modulo 10 leaves the test set empty. The first 4,000 / 500 / 500 per category was selected in order of key_id.

Implemented in `split_of` and `build_dataset` in [qdrobust/data.py](qdrobust/data.py). Selected ids: [splits/](splits/) · Checks: [scripts/check_data.py](scripts/check_data.py)

### Summary statistics (40,000 training drawings)

| Quantity | Mean | Median | 95th percentile | Range |
|---|---:|---:|---:|---:|
| Points per drawing | 47.70 | 45 | 83 | 2–485 |
| Strokes per drawing | 5.68 | 5 | 13 | 1–144 |
| Eligible split locations | 36.34 | 34 | 65 | 0–481 |

| airplane | apple | bicycle | bird | car | cat | chair | dog | fish | flower |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 3 | 7 | 6 | 4 | 10 | 5 | 7 | 3 | 3 |

*Median strokes per drawing, by category.*

Median stroke counts vary across categories, from 3 for apple, flower and fish to 10 for cat. 10 of the 40,000 drawings have no eligible split location, so they stay untouched and are counted separately.

![Sequence lengths and stroke counts by category for the 40,000 training drawings](figures/eda_4000.png)

The left panel showcases number of drawings with a specific number of points per drawing, the right gives a boxplot with the quartiles for the strokes per drawing based on the 10 categories.

Full statistics: [results/eda_4000.json](results/eda_4000.json)

### Representation

Each point becomes (Δx/255, Δy/255, stroke-end flag), with displacements kept across pen lifts. Encoder: [qdrobust/transforms.py](qdrobust/transforms.py)


## Reproduce from the repository root

The recorded pilot used Python 3.12, PyTorch 2.5.1, and two CPU threads. The prepared data and model weights are stored locally in Git-ignored directories. A fresh checkout can rebuild the data from Google's simplified vectors, then verify the result against the committed split manifests.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_data.py --download
python scripts/check_data.py
git diff --exit-code -- splits
```

Reproduce the pilot into a fresh directory to preserve the recorded selection. The sampling rule ranks each split's drawing IDs within class by the SHA-256 digest of the UTF-8 string `16/<key_id>` and takes the lowest ranks. The JSON includes a digest of the ordered IDs for each pilot subset.

```sh
python scripts/train.py pilot --runs-dir runs/reproduction --selection runs/reproduction/pilot.json
python scripts/check_lstm.py --checkpoints --runs-dir runs/reproduction --selection runs/reproduction/pilot.json
python scripts/plot_training.py results/lstm_pilot.json --output figures/lstm_pilot_curves.png
```


## Run the full comparisons

`main` uses all 40,000 training and 5,000 validation drawings. LSTM conditions read the frozen selection from `results/lstm_pilot.json`. The CNN uses the proposal's initial settings. Each command runs seeds 16, 18, and 20 by default. Use `--seeds 16` for one seed or `--device cuda` on a CUDA machine.

```sh
python scripts/train.py main --condition ordinary
python scripts/train.py main --condition duplication
python scripts/train.py main --condition boundary
python scripts/train.py main --condition canonical
python scripts/train.py main --condition cnn
for c in ordinary duplication boundary canonical cnn; do
  python scripts/plot_training.py runs/$c/seed*/summary.json --output figures/main_${c}_curves.png
done
```

Each run writes `best.pt`, `history.csv`, and `summary.json` under `runs/<condition>/seed<seed>/`. The summary records actual epochs, optimizer updates, runtime, and sample counts. Use a fresh `--runs-dir` when repeating a run.

The reported main runs (all five conditions, seeds 16, 18, and 20) used Python 3.14.4, PyTorch 2.15.0+cu132, NumPy 2.5.4, and an NVIDIA GeForce RTX 5090 with `--device cuda`. These differ from the pilot environment above and from the versions pinned in `requirements.txt`, so a rerun may not match them exactly. All three CNN runs reached the 50-epoch cap.

Training curves: [ordinary](figures/main_ordinary_curves.png) · [duplication](figures/main_duplication_curves.png) · [boundary](figures/main_boundary_curves.png) · [canonical](figures/main_canonical_curves.png) · [CNN](figures/main_cnn_curves.png)


## Evaluate the trained models

Evaluation reads every finished run under `runs/` and scores it on the original drawings and on paired duplication and added-boundary variants at q = 0.10, 0.25, 0.50, and 1.00. It reports accuracy, macro-F1, accuracy drop, prediction flips, new-error rate, and the duplication/boundary disagreement B(q), with the mean and sample standard deviation across seeds.

```sh
python scripts/check_evaluate.py
python scripts/evaluate.py --split val     # while debugging
python scripts/evaluate.py --split test    # final numbers
```

Per-drawing predictions go to `results/predictions/<split>/`, which Git ignores. Recorded results: test [table](results/eval_test.md) · [all metrics](results/eval_test.json), validation [table](results/eval_val.md) · [all metrics](results/eval_val.json). [Evaluation code](qdrobust/evaluate.py) · [Command-line entry point](scripts/evaluate.py) · [Checks](scripts/check_evaluate.py)


## Analyze the test results

Run these after the test evaluation. The bootstrap, breakdown, and error scripts read the per-drawing predictions in `results/predictions/test/`.

```sh
python scripts/bootstrap.py       # paired 95% intervals for differences between conditions
python scripts/breakdown.py       # accuracy by category, point-count bin, and stroke-count bin
python scripts/plot_errors.py     # confusion matrices and error examples
python scripts/plot_results.py    # accuracy against the selection rate q
python scripts/split_counts.py    # realized split counts and unchanged-drawing fractions
```

| Script | Output |
|---|---|
| [bootstrap.py](scripts/bootstrap.py) | [Bootstrap intervals](results/bootstrap_test.md), from 10,000 resamples of the test drawings |
| [breakdown.py](scripts/breakdown.py) | [Accuracy by group](results/breakdown_test.md) |
| [plot_errors.py](scripts/plot_errors.py) | [Confusion matrices](figures/confusion_test.png) · [Error examples](figures/error_examples.png), chosen to show failures rather than sampled at random |
| [plot_results.py](scripts/plot_results.py) | [Accuracy against q](figures/accuracy_vs_q.png) |
| [split_counts.py](scripts/split_counts.py) | [Split counts](results/split_counts_test.md) |


## Dataset from Google Creative Lab

Drawings come from Google Creative Lab's Quick, Draw! Dataset under CC BY 4.0. The project filters and partitions simplified strokes, encodes normalized displacements, and constructs paired boundary and duplication variants and raster inputs. [Dataset](https://github.com/googlecreativelab/quickdraw-dataset) · [License](https://creativecommons.org/licenses/by/4.0/)
