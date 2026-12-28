# Data conventions

- `branch_N.csv` and `mshell_N.csv` give the minimum-field positions for figure N.
  `bounce_N.npz` keys are `root_i_j`: zero-based branch row i, leg j (0 or 1).
  Columns: arc length (RJ), radius (RJ), colatitude (rad), west longitude (rad),
  field strength (G). Figure 1 uses retraced legs.
  Figure 2 reads `bounce_2.npz.part1` through `.part4` as a single NPZ archive. Figure 2 uses the archived
  741-point loss-cone branch and its matching traces. Its L* is formal.
- `electron.csv` lists minimum-field events, not uniform time steps. Figure 3
  matches each event to the nearest branch point in three dimensions.
- `transition.json` links each particle and launch direction to its final
  trajectory segment. `profiles.json` contains the two pairs of field profiles
  and local zooms. The continuation below the atmosphere is formal.
- `classification.csv` retains the original category keys. The only
  `loss_cone_non_smooth` row, `r1p2_a89`, exhibits a drift-orbit bifurcation
  in local 1 MeV electron and proton traces. `unresolved` denotes incomplete root recovery.
  Blank flux fields are not zeros.
- `equators.npz` holds Cartesian (x, y, z) positions in RJ, keyed by row ID.
  Figure 7 uses 463 shells with flux and geometry in (a) and 718 with
  longitude coverage in (b). Figure 11 interpolates two tracks at 1° intervals.
- `loss_cone_root_samples.csv` contains one record per sampled loss root.
  A condition counts once per 10° bin in (a) and per 30° bin in (b).
  Both hemispheres may contribute in (c). `bin_coverage.csv` includes
  classified samples with no atmospheric intersection.
- `curvature.csv` and `coriolis.csv` share the numerical reference coordinates.
  The two plot-edge columns in `curvature.csv` preserve the horizontal cell
  boundaries read from the draft's vector artwork. They are not root estimates.
- `well_crossings.npz` contains the 89° branch at a seed radius of 1.2 RJ.
  Positions are Cartesian (x, y, z) in RJ. `selected` and `lines` give the
  minima and sampled mirror pairs. The inner and outer arrays give minima
  (`eq`), bounce arcs and west longitudes in degrees. `index` marks the
  start of continuation; `join` indexes the selected branch.
  Each species has a crossing half bounce (`segment`), crossing position
  and field profile (`s` in RJ from the rotational equator, `B_G` in G).
  The plot centers each profile on its intervening peak. `before` and
  `after` are K/K_ref on the initial and final field lines, respectively.
