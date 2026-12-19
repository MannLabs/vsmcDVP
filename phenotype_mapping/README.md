# VSMC phenotype mapping with a random forest

A random forest is trained on an in vitro atlas of five VSMC phenotypes and applied to ACTA2+ tissue neighborhoods from carotid plaques (Deep Visual Proteomics). The output is five phenotype probabilities per neighborhood, which describe relative similarity to the culture phenotypes.

## Notebooks

| Notebook | Content | Main outputs in `results/` |
|---|---|---|
| `01_inputs_and_reference.ipynb` | Input matrices at gene level, shared proteins, log2 fold changes (treated minus vehicle), scaling | `01_reference_info.tsv` (class labels of the reference profiles), `01_tissue_metadata.tsv` |
| `02_model_and_culture_check.ipynb` | Random forest, leave-replicate-out check on the cultures, label permutation | `02_forests.joblib`, `02_culture_check_*.tsv`, `02_label_permutation_null.tsv` |
| `03_tissue_probabilities.ipynb` | Phenotype probabilities per neighborhood, baseline, goodness of fit | `03_phenotype_probabilities.tsv`, `03_baseline.tsv` |

Run them in this order. All settings and functions are in `vsmc_rf.py`; figures are written to `results/figures/`. Notebooks 01 and 02 also write intermediate files (`results/*.npz`, `results/02_forests.joblib`), which are not part of the repository.

## Input data

The input files are provided in `data/`:

- `DVP_PG_matrix_filtered_imputed_log.xlsx`: tissue, protein groups × 535 neighborhoods, log2, imputed
- `DVP_metadata.xlsx`: plaque, stability and subregion of each neighborhood
- `VSMC_atlas_global_secretome_merged_filtered_imputed.xlsx`: in vitro atlas, 50 cultures, log2, imputed

The matrices are used exactly as provided, without additional filtering, normalization or imputation.

## Settings

| Step | Setting |
|---|---|
| Gene level | First gene name of a protein group; tissue duplicates: higher median intensity; atlas duplicates: larger absolute log2 fold change |
| Proteins | All genes shared by tissue and atlas |
| Reference | log2 fold change, treated minus vehicle of the same treatment, all 5 × 5 pairs (125 profiles) |
| Scaling | z-score per protein, separately for reference and tissue |
| Classifier | `RandomForestClassifier`, 500 trees, seeds 0–9 averaged, all other parameters scikit-learn defaults |
| Culture check | Treated and vehicle culture *k* removed together; scaling refitted per fold; 200 label permutations |
| Tissue baseline | Protein labels shuffled 20 times |
| Goodness of fit | Non-negative combination of the five culture centroids; 1,000 shuffles per neighborhood |

## Software

Python 3.13 with the packages in `requirements.txt`. Results can differ slightly with other scikit-learn versions.

Run time on two CPU cores: notebook 01 about 1 minute, notebook 02 about 15 minutes (label permutations; stored after the first run), notebook 03 about 2 minutes.
