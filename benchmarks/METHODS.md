# Benchmark methods

| Paper | Scripts | Calculation |
|---|---|---|
| Appendix B.2 | meridians, midpoints | Cyclic minimization from six starting meridians; residuals and mirror clearance at 64 additional longitudes. |
| Appendix B.3 | flux_spacing | Integrate northern and southern polar-cap flux at 0.5 and 1 degree spacing. |
| Fig. 3, Appendix C | electron, protons | Maximum and RMS equator-event residuals. The electron table distinguishes matching west longitude from the nearest 3D point used in the figure. |
| Figs. 4, 5 | interception, mirror_access | Intersect each saved impact bracket with the oblate boundary; compare the northern field maximum with the mirror field. |
| Fig. 6, Appendix A.2 | crossings, bounce_resolution | Locate the transition on each of nine tracks; recover the occupied well and integrate K before and after passage. |
| Appendix A.2 | local_field, retrace | Compare peak and mirror fields on interpolated and native field lines. Only retrace invokes the native integral. |
| Appendix A.2 | field_accuracy, field_derivatives | Reconstruct the flux spline; compare fields and derivatives with native samples. |
| Figs. 7, 8 | mshell, mapping | Compare trapping classifications; compute shell offsets, radial RMS and the log-log fit as the upper cutoff increases. |
| Fig. 9 | loss_counts | Check the 10-degree weights and count branches and hemispheres in 30-degree bins. |
| Figs. 10, 11 | curvature, coriolis | Convert archived geometry coefficients to energies at rho/Rc = 0.1 and a 1% Coriolis contribution. |
| Fig. 12 | shell_splitting | Compare the 21 and 71 degree shells at a common west longitude. |

## Inputs

The data directory contains numerical extracts from the invariant atlas, the
global robustness audit and the paper's figure tables. These scripts analyze
saved roots, footprint curves, field samples and guiding-center trajectories.
They do not rebuild the atlas, repeat the particle integrations or draw figures.

Distances are in Jupiter radii and longitudes in System III west degrees unless
marked otherwise. In midpoints.csv, phi is in radians. F1 and F2 are signed
logarithmic residuals. K is the length integral of sqrt(1-B/Bm).
Row IDs encode the rotational-equator seed radius and reference pitch angle;
r1p7_a21 denotes 1.7 Jupiter radii and 21 degrees.

- The meridian test fixes the Figure 2 candidates. Candidate and predictor
  minimum-B radii were retraced with degree-13 JRM33 and analytic CON2020.
  The test changes the order of the search, not the reference invariants.
- The flux check uses an independently selected set of seven archived
  footprints spanning 1.7 to 9 Jupiter radii. The original seven IDs were not
  recorded with the result. Both grids use the same historical surface field
  (degree-13 JRM33 and analytic CON2020), 64 colatitudes and a 4.280 G dipole.
- Protons are grouped by row, start and longitude span. Branch arrays contain
  x, y, z and pitch angle; event arrays contain x, y, z, B and Bm in gauss.
  The passages and tracks archives share an index. The step cap is taken
  from the track or recovered from the integrator's equal-distance rule.
- Disk samples are cylindrical vectors in nT. The exterior relative error uses
  the smallest combined field magnitude at eight disk azimuths. The derivative
  reference uses centered differences at h and h/2 with Richardson extrapolation.
- The survey checks retain their respective sample selections. Angular
  averages use only rows with the required data. A missing comparison is not
  a trapped or lost outcome.
