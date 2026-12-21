# Data release plan

The research data are intentionally separated from the GitHub code repository.

## GitHub

GitHub contains source code, tests, documentation and a synthetic example. It does not contain the harmonized facility inventory, real facility coordinates, extracted water-storage values, water-stress assignments, population rasters or large geospatial source files.

## Zenodo

The planned Zenodo record will provide versioned derived data that can be redistributed, checksums, a data dictionary and instructions for obtaining any source files that cannot be republished. The deposit is expected to include:

- the harmonized analytical facility table, subject to source terms;
- facility-to-campus and facility-to-hydrological-area links;
- extracted CSR, Goddard and JPL storage values used by the analysis;
- derived water-stress classifications;
- analysis-ready population summaries;
- figure source tables;
- a manifest mapping archive paths to the numbered workflow scripts.

Restricted source records will not be republished. Instead, the archive will retain source identifiers and reconstruction instructions.

After publication, this page and `CITATION.cff` will be updated with the permanent Zenodo DOI.
