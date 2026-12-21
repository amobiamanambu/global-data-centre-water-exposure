# Complete scientific workflow

The numbered scripts reproduce the research analysis once the archival data package is available. They do not contain manuscript-writing, Word-formatting or LaTeX-editing utilities.

Set the project root before running the full workflow:

```bash
export DCW_PROJECT_ROOT=/path/to/extracted/archive
```

The Zenodo archive will supply the directory manifest and checksums expected by these scripts. Until that deposit is released, use the synthetic example in the repository root to verify the public classification code.

## Stages

| Scripts | Stage |
|---|---|
| `01`–`07` | Facility-source audit, harmonization, deduplication and environmental assignment |
| `08`–`14` | Urban controls, host-city matching, water-stress and population analysis |
| `15`–`16` | WaterGAP sensitivity analysis |
| `17`–`24` | Recent storage, magnitude, robustness and supporting analyses |
| `25`–`27` | Figure-source preparation and validation |
| `28`–`35` | Main figures |
| `36`–`45` | Supplementary figures |
| `46`–`47` | Analytical data-release tables and workbook |

`script_index.csv` gives the purpose and provenance of every script. Files marked as helpers are imported by later plotting or analysis scripts and are not normally run directly.

## Reproducibility boundary

The complete workflow depends on source datasets whose sizes and redistribution conditions make them unsuitable for GitHub. The code is retained here so every analytical operation is visible; the data deposit will make the permitted parts executable from the numbered sequence.
