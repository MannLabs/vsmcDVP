# VSMC Atlas–DVP DA-CVAE

This pipeline prepares protein abundance profiles from the VSMC secretome atlas and DVP, then trains a domain-adversarial conditional variational autoencoder (DA-CVAE) to embed samples from both datasets.

## Set up uv

Run the commands below from the `cvae/` directory, which contains `pyproject.toml` and `uv.lock`. If you already have uv, start with `uv --version`. To install it on macOS or Linux, run the command below. For Windows and other installation methods, see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal if needed so `uv` is on your `PATH`. The project requires Python 3.13 or newer. These examples use Python 3.13, which uv can install for you.

```sh
uv --version
uv python install 3.13
```

## Run the first preprocessing steps

The scripts expect these workbooks in `data/input/` under their original filenames.

- `VSMC_atlas_global_secretome_merged_filtered_imputed.xlsx`
- `DVP_PG_matrix_filtered_imputed_log.xlsx`

The two expansion scripts can run directly from these workbooks. Use uv to run them with the versions of pandas and openpyxl recorded in `uv.lock`.

```sh
uv run --no-project --python 3.13 --with pandas==3.1.2 --with openpyxl==3.1.5 python 00_expand_secretome_genes.py
uv run --no-project --python 3.13 --with pandas==3.1.2 --with openpyxl==3.1.5 python 10_expand_dvp_genes.py
```

Both scripts split semicolon-delimited gene IDs into individual rows and write `*_genes_expanded.tsv` files to `data/interim/`.

## Run the full pipeline

The remaining workflow requires the local `ek_vsmc` package. If `uv sync` reports that it expected `src/ek_vsmc/__init__.py`, obtain a copy of the project that includes the package source before continuing.

Install the local package and the locked dependencies into `.venv`.

```sh
uv sync --locked --python 3.13
```

Run the preprocessing scripts in the order shown. Steps 00 and 10 can be skipped if you already generated their TSVs above.

```sh
uv run --locked python 00_expand_secretome_genes.py
uv run --locked python 01_select_genes_by_f_statistic.py
uv run --locked python 02_correct_atlas_baselines.py
uv run --locked python 10_expand_dvp_genes.py
uv run --locked python 20_filter_shared_genes.py
uv run --locked python 21_protein_selection.py
uv run --locked python 30_quantile_normalize_dvp_atlas.py
uv run --locked python 31_standardize_dvp_atlas.py
```

Step 21 writes the selected protein panels to `data/interim/network_feature_selection/`. Step 30 uses the panel from the top-1,000 cutoff, augments the atlas, and quantile-normalizes both datasets. Step 31 writes `data/interim/31_synthetic_atlas_dvp_zscored.tsv`, the default input to the model.

Train the model on CPU and export the embeddings and reports.

```sh
uv run --locked python 40_run_da_cvae.py
```

The first default run writes to `data/final/cvae/step31_zscore/`. Look there for `model.pt`, `inference_embeddings.tsv`, `pca_embeddings.pdf`, and `training_evaluation.pdf`. Step 40 also calls the downstream Random Forest treatment classifier. Run `uv run --locked python 40_run_da_cvae.py --help` to see options for the training budget, device, and output directory.
