# Synthetic data dictionary

| Field | Meaning |
|---|---|
| `facility_id` | Unique synthetic facility identifier |
| `campus_id` | Synthetic one-kilometre campus identifier |
| `country` | Illustrative country label |
| `region` | Continental region used for summaries |
| `longitude`, `latitude` | Invented example coordinates |
| `annual_stress_class` | Illustrative annual water-stress class |
| `<product>_difference_cm` | Invented recent-minus-reference storage difference for CSR, GSFC or JPL |
| `<product>_pvalue` | Invented two-sided P value for the period difference |

The code adds product-specific significance columns, the number of products showing significant reduction and Boolean columns for lower storage, high water stress, both conditions and lower storage without high stress.
