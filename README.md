# Global data-centre water exposure

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://github.com/amobiamanambu/global-data-centre-water-exposure/actions/workflows/tests.yml/badge.svg)](https://github.com/amobiamanambu/global-data-centre-water-exposure/actions/workflows/tests.yml)
[![Data archive](https://img.shields.io/badge/Data-Zenodo%20draft-1682D4)](https://zenodo.org/uploads/25504680)

Code supporting a global analysis of data centres, recent terrestrial water-storage change, water stress and population exposure.

This repository contains the scientific analysis and figure code. It deliberately excludes the manuscript-writing workflow, private working files, the full facility inventory and extracted hydrological datasets. The analytical dataset is staged in an [unpublished Zenodo draft](https://zenodo.org/uploads/25504680) and will be linked here by its public DOI when released, subject to the redistribution conditions of the original sources.

## What is here

- `src/datacentre_water/` contains a small, reusable implementation of the primary facility classification.
- `data/sample/` contains synthetic records that do not represent real data centres.
- `examples/` provides an immediately runnable example.
- `workflow/` contains the complete numbered analysis and figure scripts in dependency order.
- `tests/` checks the public example and its expected classifications.

```mermaid
flowchart LR
    A[Facility locations] --> D[Spatial assignment]
    B[Water-storage products] --> D
    C[Water-stress layers] --> D
    D --> E[Lower-storage classification]
    D --> F[High-stress classification]
    E --> G[Joint hydrological classification]
    F --> G
    G --> H[Spatial robustness]
    G --> I[Population analysis]
    G --> J[Figures and tables]
```

## Quick start

The example uses only synthetic data and can be run without the restricted or large research datasets.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python examples/run_sample_analysis.py
```

The example writes four CSV files and a prevalence graphic to `outputs/sample/`.

Run the tests with:

```bash
pytest
```

or use:

```bash
make sample
make test
```

## Primary classification

Each facility is evaluated against three satellite water-storage products. A facility is classified as having lower recent storage when at least two products show a statistically significant negative recent-minus-reference difference. High water stress follows the high or extremely high annual classes. Their intersection defines facilities meeting both conditions; the remaining lower-storage facilities identify locations not classified as high stress.

The synthetic example implements this rule directly. The complete workflow adds land-cell assignment, time-window and magnitude tests, campus aggregation, spatial-block uncertainty, host-city matching, WaterGAP comparison, population calculations and publication figures.

## Full workflow

The scripts in `workflow/` are numbered from `01_` to `47_`. Their order and roles are documented in [`workflow/README.md`](workflow/README.md) and [`workflow/script_index.csv`](workflow/script_index.csv).

The full workflow is not run in continuous integration because it requires the archival facility and hydrological inputs. After the Zenodo release, set `DCW_PROJECT_ROOT` to the extracted archive root and follow the numbered workflow instructions.

## Data policy

No research facility coordinates or extracted water values are stored in this GitHub repository. The only committed CSV is synthetic and is clearly marked as such. Large rasters, NetCDF files, shapefiles, derived facility tables and analysis outputs are blocked by `.gitignore`.

See [`docs/data-release.md`](docs/data-release.md) for the planned archive structure and [`docs/data-dictionary.md`](docs/data-dictionary.md) for the synthetic example fields.

## Keywords

Data centers; data centres; terrestrial water storage; water stress; water security; GRACE and GRACE-FO; remote sensing; groundwater; hydrology; spatial analysis; population exposure; Aqueduct; WaterGAP; reproducible research.

## Citation

Citation metadata are supplied in [`CITATION.cff`](CITATION.cff). A versioned software citation and Zenodo DOI will be added with the public data release.

## Repository status

The repository is private while the manuscript and data archive are being prepared. The scientific code is present; data-access instructions and the permanent DOI remain forthcoming.
