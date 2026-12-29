# Data conventions

## Coordinates and invariants

The reference field line crosses the rotational equator at `r0_ref_RJ` and 0° System III west. The reference pitch angle `alpha_ref_deg` applies at the field minimum. Distances and K are in Jupiter radii, fields in gauss and angles in degrees. Cartesian y increases eastward. The integrand for K is √(1 − B/Bm).

| Fields | Meaning |
|---|---|
| `r_eq_ref_RJ`, `eq_ref_west_deg` | Field minimum on the reference line |
| `r_eq_zero_RJ`, `alpha_eq_zero_deg` | Magnetic-equator radius and pitch interpolated to physical west longitude 0° along a complete, ordered branch |
| `r0_RJ`, `west_deg` | Local rotational-equator crossing. Longitude is rounded to ten decimal places |
| `r_eq_RJ`, `eq_west_deg` | Selected field minimum |
| `F1`, `F2` | Signed invariant residuals, expressed as log ratios for positive targets |

The reference minimum and the interpolated point at 0° can differ. Incomplete or nonmonotone grids have no interpolated values. The repeated samples for `r7p4_a89` do not bracket 0°.

Blank cells denote missing or inapplicable values. Flags use 1/0 or True/False. Invariant targets can change between stages. Use the stored acceptance flags rather than applying thresholds to rounded residuals.

## Searches and branch selection

- **Preliminary table.** The 567,360 searches yielded 559,410 roots. Count each `(row_id, phi_index)` once. Each root has a local `root_id`. An empty search has `root_count = 0` and a blank ID. Twelve reference pairs lie outside the table domain. The graph selection in `on_best_branch` precedes direct certification.
- **Candidates.** The 986,078 records are keyed by `(row_id, attempt_id)`. Seed coordinates are initial guesses. Several attempts can converge to one root. For accepted records, join `(row_id, matched_point_id)` to `(row_id, point_id)` in the branch table. The match includes longitude, radius and pitch angle.
- **Branches.** The survey contains 578,180 accepted points and 1,294 nodes without a selection. The latter have no point ID. The fallback in `r4p2_a5` failed acceptance. At a given longitude, `exact_accepted_pairs` counts distinct stored radius–pitch pairs, which may include numerical duplicates. Counts repeat at identical longitudes. For `r7p4_a89`, `n_phi` counts 860 entries and `branch_nodes` counts 720 distinct longitudes.
- **Staged searches.** Candidate IDs are local to `(row_id, stage_id)` and blank when the search recovered no candidate. These records overlap the candidate table. Count them separately.

## Atmospheric loss and geometry

The coordinates and hemispheric flags come from the corrected loss-cone sample cache, checked against all 800 seeded source files. A matching sample sets `sample_match`. A matching shell geometry also requires agreement in longitude, crossing radius and pitch, with tolerances of 1e-10 Jupiter radii and 1e-8 degrees. Only rows with `geometry_match` supply Cartesian positions, `B_eq_G`, footprints and mirror coordinates.

Use `sample_loss` to count atmospheric intersections. Both `north_loss` and `south_loss` can be set for one sample. A formal mirror alone does not establish particle survival. Incomplete recovery or failed certification leaves the existence of a root open. The original solver label is `seed_label`. Use `category` for the survey classification.

## Flux and comparison quantities

For certified trapped branches, `Lstar` is the mean of the northern and southern flux coordinates. The `flux_source` field distinguishes embedded, recovered and separate calculations. For separate calculations, use `flux_Bm_G` and `flux_K_RJ`. Three trapped rows lack verified fluxes and have blank `Lstar` values (`r5p9_a5`, `r5p9_a89` and `r6_a89`). Formal fluxes and the preliminary `table_Mstar` are separate quantities.

The constant-M comparison gives `M_status` and `M_loss_cone_deg`. Curvature and Coriolis thresholds are in MeV at a gyroradius-to-curvature-radius ratio of 0.1 and a drift ratio of 1%, respectively. These comparisons are keyed by row ID and cover subsets of the survey.

## Paper and survey versions

The paper summary retains its historical category names. Its display classification excludes the 1.1 Jupiter radii series. In `atlas.csv`, `paper_same_source = 0` marks a different source digest from the archived paper summary. Keep the two versions of a row separate when counting roots. For Figure 2, use [the archived branch](examples/branch_2.csv).
