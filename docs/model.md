# Numerical model and assumptions

The original solver is retained rather than replaced by a simplified surrogate.
`source/line_models.py` assembles axial trusses and coincident ground nodes;
`tools/material.py` defines constitutive laws; `tools/spring.py` defines axial
soil resistance; `tools/analysis.py` advances the displacement-imposed analysis.

- Steel and OT: E = 206,000 MPa; for nominal 50 mm pipe, outer diameter 60.5 mm
  and wall thickness 3.8 mm. OT shares the steel idealization.
- PE: E = 666.7 MPa, yield strain 0.03; outer diameter 60.0 mm and wall thickness
  5.5 mm. Elastic-perfectly-plastic response.
- SS joints: OpenSees MultiLinear material through (strain, stress) points
  (0.00083, 110 MPa) and (0.06434, 260 MPa). The damage assessment threshold
  0.022 is separate from those constitutive points.
- Axial soil springs: stiffness per contact area 0.6 kgf/cm³ = 0.005886 N/mm³,
  yield displacement 3 mm. Contact area depends on diameter and unit length.
- Traveling displacement is delayed by distance/velocity, rounded down to whole
  samples. Internal length/force units are mm and N; input conversion is explicit.
- Default analysis uses Newton line search and Newmark (0.5, 0.25), starting at
  0.01 s and reducing time steps on nonconvergence; minimum step 1e-6 s.

The implementation uses OpenSees' transient analysis machinery but assigns no
pipeline inertia or viscous damping. It represents the displacement-driven axial
approximation described in the paper. It does not include bending, branches,
permanent ground deformation, internal pressure, corrosion, or installation defects.

The synthetic demonstration is a windowed 1 Hz displacement sinusoid sampled
at 0.01 s for 8 s. Its peak multipliers are 0.02 cm and 25 cm, and apparent wave
speed is 175 m/s. It validates execution and contrasting damage outcomes; it
is not a reconstruction of any historical record or the paper's figures.
