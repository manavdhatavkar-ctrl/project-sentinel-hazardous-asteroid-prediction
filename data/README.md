# Dataset Information

## Dataset provenance

The Near-Earth Object (NEO) dataset used in Project Sentinel was
obtained during the Machine Learning internship at Internship Studio
(iStudio).

The exact upstream source and redistribution terms have not yet been
independently confirmed.

## Dataset details

- Observations: 90,836
- Columns: 10
- Target variable: `hazardous`
- Unique NEO identifiers: 27,423
- Hazardous observations: 8,840 (9.73%)
- Non-hazardous observations: 81,996 (90.27%)

## Dataset availability

The original dataset is intentionally not included in this repository
while its redistribution permission remains unverified.

To run the notebook, obtain an authorized copy of the dataset and place
it in this directory using the following filename:

`neo.csv`

Expected path:

`data/neo.csv`

Do not redistribute the dataset without confirming permission from
the appropriate data owner or provider.

## Expected columns

- `id`
- `name`
- `est_diameter_min`
- `est_diameter_max`
- `relative_velocity`
- `miss_distance`
- `orbiting_body`
- `sentry_object`
- `absolute_magnitude`
- `hazardous`
