# Jupiter drift-shell atlas

[atlas.csv](atlas.csv) lists 800 reference conditions. The rotational-equator crossing radius ranges from 1.1 to 9.0 Jupiter radii in steps of 0.1. Each radius has ten pitch angles at the magnetic field minimum (5°, 11°, 21°, 31°, 41°, 51°, 61°, 71°, 81° and 89°).

| Survey category | Conditions |
|---|---:|
| Certified trapped | 719 |
| Complete with atmospheric loss | 53 |
| Incomplete | 27 |
| Unresolved | 1 |

Coverage takes precedence in the classification. The 39,670 selected points with atmospheric loss span 78 conditions, including some incomplete branches.

## Looking up a shell

Filter `atlas.csv` by `row_id`. For example, `r1p7_a21` starts at 1.7 Jupiter radii and 21°. Its category is `loss_cone`, so `Lstar` is blank.

The detailed tables are CSV files compressed with XZ. The integer part of the starting radius gives the file number. For this example, open [branch/r1.csv.xz](branch/r1.csv.xz) and select the same `row_id`. Use `state = accepted` for the selected roots. To inspect other solutions, filter [candidates/r1.csv.xz](candidates/r1.csv.xz) by `row_id` and starting longitude `west_deg`.

| Directory | Contents |
|---|---|
| [branch](branch/) | Selected points, adaptive nodes and gaps |
| [candidates](candidates/) | Solver attempts, including failed and repeated attempts |
| [table](table/) | Preliminary longitude searches and roots |
| [staged](staged/) | Additional records from the direct searches |
| [examples](examples/) | Branches used in Figures 1–3 and their fluxes |

For the values reported in the paper, use [paper_survey.csv](paper_survey.csv). The source digests differ for 54 rows. See [Data conventions](DATA.md) for the coordinates, selection flags and differences between versions.

## Check the tables

From the repository root, run `python3 atlas/check.py`. The script reads the compressed files directly and checks the counts and links between selected points and solver records. It uses only the Python standard library.
