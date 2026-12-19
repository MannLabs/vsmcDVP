# Deep Visual Proteomics maps vascular smooth muscle cell phenotypes in human atherosclerotic plaques

Elena Kratz, Lars Maegdefessel, and Matthias Mann · [bioRxiv preprint](https://www.biorxiv.org/content/10.64898/2026.07.17.738909v1)

This repository contains the code for the analysis of vascular smooth muscle cell (VSMC) neighborhoods in human carotid plaques by Deep Visual Proteomics.

| Component | Purpose |
| --- | --- |
| [cellNeighbourhoods/](cellNeighbourhoods/) | Groups segmented ACTA2+ shapes into neighborhoods around manually placed centroids |
| [Luminal_Periphery_Score_Atherosclerosis_Proteomics.ipynb](Luminal_Periphery_Score_Atherosclerosis_Proteomics.ipynb) | Calculates the spatial score (luminal-to-periphery score) of each neighborhood |
| [phenotype_mapping/](phenotype_mapping/) | Random forest that maps the in vitro reference phenotypes onto tissue neighborhoods |

## Data availability

- **Mass spectrometry proteomics data:** [PRIDE PXD079843](https://www.ebi.ac.uk/pride/archive/projects/PXD079843)
- **Image annotations (XML) and immunofluorescence images:** [BioImage Archive S-BIAD3625](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3625)
- **Processed matrices for the phenotype mapping:** [phenotype_mapping/data/](phenotype_mapping/data/)

The XML files are organized in one folder per plaque. Each folder contains all segmented ACTA2+ shapes of the plaque (`EK{n}_All.xml`) and one file per neighborhood (`EK{n}_Niche{k}.xml`).

```text
xml/
├── EK1/
│   ├── EK1_All.xml
│   ├── EK1_Niche1.xml
│   └── ...
├── ...
└── EK24/
```

### Sample names

File names use the identifiers from data acquisition: `EK{n}` is plaque n (1–24) and `Niche{k}` is neighborhood k of that plaque. `EK1_Niche2` is neighborhood 2 of plaque 1 and corresponds to `ID1_Neighborhood2` in Supplementary Table 2 of the manuscript.

## Python environment for the spatial analyses

Neighborhood clustering and the spatial score run with Python 3.11 or 3.12. From the repository root, with conda:

```bash
conda env create -f cellNeighbourhoods/environment.yml
conda activate vsmc-spatial
```

or with pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r cellNeighbourhoods/requirements.txt
```

The phenotype mapping uses its own package versions, see below.

## Neighborhood clustering

The [Streamlit app](cellNeighbourhoods/st_spatialvsmc.py) groups ACTA2+ shapes into neighborhoods around manually placed centroids. The centroids used in the study are provided in [centroids_all_plaques.csv](cellNeighbourhoods/centroids/centroids_all_plaques.csv). The table lists 548 neighborhoods, of which 545 were acquired (column `acquired`).

```bash
streamlit run cellNeighbourhoods/st_spatialvsmc.py
```

1. Upload the slide-level XML file of a plaque, for example `EK1_All.xml`.
2. Select the rows of this plaque in `centroids_all_plaques.csv` and paste the columns `neighborhood, x, y` into the centroid field, one row per line without a header. The first row for EK1 is `1, -100000, 690000`.
3. Keep **Number of shapes in each cluster** at 400, the value used in the study.
4. Select **Process**, then **Download results** to save the neighborhoods as XML files in a ZIP archive.

## Spatial score

The [notebook](Luminal_Periphery_Score_Atherosclerosis_Proteomics.ipynb) reads the XML folders from the BioImage Archive directly. Neighborhood clustering does not need to be repeated.

```bash
pip install jupyterlab
jupyter lab Luminal_Periphery_Score_Atherosclerosis_Proteomics.ipynb
```

1. In the second code cell, set `DATA_DIR` to the folder that contains `EK1/` to `EK24/`.
2. Run all cells.

The score ranges from 0 (innermost ACTA2+ shape of an angular sector) to 1 (outermost shape of that sector). The notebook writes the mean and median score of each neighborhood to `Niche_statistics_luminal_periphery_scores.csv` and two plots per plaque to `Luminal_Periphery_Score.pdf`. The mean scores are the spatial scores in Supplementary Table 2.

## Phenotype mapping

The folder [phenotype_mapping/](phenotype_mapping/) contains the random forest that is trained on the in vitro reference atlas of five VSMC phenotypes and applied to the 535 ACTA2+ neighborhoods. The output is five phenotype probabilities per neighborhood, which describe the similarity to each in vitro phenotype relative to the other four.

```bash
python -m venv .venv-mapping
source .venv-mapping/bin/activate
pip install -r phenotype_mapping/requirements.txt jupyterlab
jupyter lab phenotype_mapping
```

Run the three notebooks in order. Settings, input data and outputs are described in the [README of the folder](phenotype_mapping/README.md).

| File | Content |
| --- | --- |
| `01_inputs_and_reference.ipynb` | Input matrices at gene level, shared proteins, treatment effects of the reference, scaling |
| `02_model_and_culture_check.ipynb` | Random forest and validation in held-out cultures |
| `03_tissue_probabilities.ipynb` | Phenotype probabilities of all neighborhoods, baseline and goodness of fit |
| `vsmc_rf.py` | All settings and functions |
| `results/01_reference_info.tsv` | Class labels of the 125 reference profiles |
| `results/03_phenotype_probabilities.tsv` | Phenotype probabilities of the 535 neighborhoods |

## License

The code is available under the [MIT License](LICENSE).
