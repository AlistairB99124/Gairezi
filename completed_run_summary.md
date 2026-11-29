# Completed run executive summary

## Executive conclusion

Job `c1e4f338c6cb420bbbf8b4540702b564` is the first end-to-end completed
Code_Aster cohesive run. The intact preload completed at 27.0 m, all thirteen
reservoir-filling steps from 27.0 m to 33.0 m were accepted, and the final
post-processing completed with `status: succeeded`.

However, a subsequent load-path audit found that the run is **not physically
valid for cracking or stress comparison**. The native wall's reservoir surfaces
were QUAD4 faces, while the reservoir loader read only TRI3 faces. The nonlinear
solve therefore received zero upstream reservoir force and zero upstream/tail
water change at every depth. Gravity and the configured support state were
solved, but the water-loading path was absent.

The recorded result therefore says:

- 0 initiated, opened or separated cohesive faces;
- 0 m² measured crack surface;
- maximum recorded joint opening was effectively numerical zero
  (`1.63e-19 m`);
- final wall tensile stress was 0.208 MPa, below the configured 0.500 MPa
  tensile criterion; and
- no wall cell exceeded the residual tensile-stress target.

This is a successful workflow and solver run, **not an engineering validation
or a conclusion that the dam cannot crack**. The reported “no crack” state is
superseded because the specified hydraulic load was not applied. In particular, the final model
replaces the full bedrock volume with foundation springs, and its reported
stresses and displacements differ substantially from the intact full-volume
baseline even though no joint opens. The before/after difference therefore
must not be attributed to cracking alone.

## Run identification and outcome

| Item | Result |
| --- | --- |
| Job | `c1e4f338c6cb420bbbf8b4540702b564` |
| Overall status | Succeeded |
| Authoritative solver | Native Code_Aster |
| Analysis | Full-model elastic baseline, followed by wall-only discrete cohesive cracking |
| Intact preload | Completed at 27.0 m reservoir depth |
| Final reservoir depth | 33.0 m |
| Accepted depth steps | 13 of 13 |
| Accepted adaptive rounds | 13 |
| Final cracking state | No initiated, open or separated faces |
| Engineering validated | No |
| Hydraulic load audit | Failed: native QUAD4 reservoir faces were not converted to pressure faces |
| Total job runtime | 2,656.5 s (44.3 min) |
| Nonlinear workflow report runtime | 2,538.5 s (42.3 min) |

## Model setup

### Geometry and mesh

| Setup item | Configuration/result |
| --- | --- |
| Wall height / radial thickness | 30 m / 4 m |
| Wall contour | Upstream radius 80 m, centreline 78 m, downstream 76 m |
| Wall thickness steps | None in this run; smooth 4 m wall |
| Target wall cells | 20,000 HEXA8 |
| Achieved wall cells | 19,940 HEXA8 |
| Foundation | 5,510 native HEXA8 cells |
| Foundation depth / side margin | 1.0 m / 0.0 m |
| Full-volume bedrock | 45,947 TETRA4 cells |
| Full-model nodes | 42,612 |
| Trench cells removed from bedrock | 14,032 |
| Wall/bedrock shared faces | 0 |
| Wall/foundation spring pairs | 2,322 |
| Wall/foundation contact faces | 2,540 |
| Foundation/bedrock contact faces | 8,844 |

The authoritative baseline retained the wall, foundation and bedrock volumes.
The nonlinear cracking submodel used native wall and foundation HEXA8 cells,
but removed the bedrock volume and replaced its local restraint with
distributed springs at the foundation/rock interface. This is why bedrock
does not appear in the final cracking ParaView result: the nonlinear result
contains only the bodies actually solved in that submodel. The full bedrock
remains visible in the separate whole-model elastic baseline topology/result.
It was not ignored there.

### Materials and interfaces

| Property | Concrete wall/foundation | Bedrock |
| --- | ---: | ---: |
| Density | 2,400 kg/m³ | 2,700 kg/m³ |
| Young's modulus | 35.0 GPa | 50.0 GPa |
| Poisson ratio | 0.20 | 0.25 |
| Tensile strength | 0.500 MPa | 25.0 MPa |
| Cohesive fracture energy | 150 J/m² | Not used for cracking |

The wall/foundation interface used spring support. In the cracking submodel,
the 45,947 bedrock TETRA4 cells were removed and represented by 4,714 support
nodes over 4,726 foundation/rock interface faces. This preserves a support
model for the local concrete analysis but is not mechanically identical to
the full-volume bedrock baseline.

## Loads and cracking procedure

### Load definition

- Self-weight was included and held at its full value.
- Reservoir depth was raised from 27.0 m to 33.0 m.
- Depth increment: 0.5 m.
- Water density: 1,000 kg/m³.
- Hydrostatic gradient: 9,810 Pa/m.
- Tailwater head remained configured.
- Overflow/crest surcharge began when the reservoir surface rose above the
  crest: 0 Pa at a 30.0 m depth and 29.43 kPa at 33.0 m.
- Base uplift was disabled.
- Opened crack faces were configured to receive reservoir-connected crack
  water pressure, but no face opened in this run.
- **The completed run did not actually apply the upstream water force.**
  The native wall is QUAD4-based, but this run's pressure loader consumed only
  TRI3 surface arrays. Consequently its force vectors for 27–33 m were zero.

### Cohesive model

The candidate bank contained 19,074 QUAD4 wall faces. Splitting created:

- 8,049 split source nodes;
- 50,220 added nodes;
- 9,451 temporary crack-tip tie pairs;
- 19,074 native HEXA8 cohesive joint cells;
- no P1 interpolation nodes.

The cohesive law was `CZM_LIN_REG` with:

- tensile strength 0.500 MPa;
- fracture energy 150 J/m²;
- critical opening 0.600 mm;
- elastic-limit opening approximately 14.43 nm;
- initial intrinsic stiffness approximately 34.66 TPa/m;
- fully integrated FPG4 treatment, one HEXA8 joint per native QUAD4 face.

At the start of each reservoir step, the existing accepted nonlinear state was
preserved. Inactive interfaces were restrained; fracture eligibility was
reassessed at the completed depth; and accepted history was carried to the
next step. The procedure used a relative residual tolerance of `5e-6`, up to
60 Newton iterations and 12 line-search iterations per step.

### Load-stepping sequence

All steps were accepted. The reported stress, displacement and joint opening
were effectively unchanged between depths 27.0 m and 33.0 m. The identical
values are now explained by the omitted QUAD4 reservoir load; they are not a
credible physical load-response result.

After correcting the loader, the same cracking-submodel mesh produces these
upstream water resultants:

| Reservoir depth | Upstream resultant magnitude |
| ---: | ---: |
| 27.0 m | 247.0 MN |
| 33.0 m | 400.2 MN |

The old run applied none of this force.

| Depth (m) | Surface elevation (m) | Crest surcharge (kPa) | Max wall tension (MPa) | Max displacement (mm) | Open faces | Step time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27.0 | -3.0 | 0.000 | 0.208 | 1.781 | 0 | 137.3 |
| 27.5 | -2.5 | 0.000 | 0.208 | 1.781 | 0 | 136.5 |
| 28.0 | -2.0 | 0.000 | 0.208 | 1.781 | 0 | 139.4 |
| 28.5 | -1.5 | 0.000 | 0.208 | 1.781 | 0 | 137.0 |
| 29.0 | -1.0 | 0.000 | 0.208 | 1.781 | 0 | 143.1 |
| 29.5 | -0.5 | 0.000 | 0.208 | 1.781 | 0 | 138.0 |
| 30.0 | 0.0 | 0.000 | 0.208 | 1.781 | 0 | 146.5 |
| 30.5 | 0.5 | 4.905 | 0.208 | 1.781 | 0 | 141.3 |
| 31.0 | 1.0 | 9.810 | 0.208 | 1.781 | 0 | 140.1 |
| 31.5 | 1.5 | 14.715 | 0.208 | 1.781 | 0 | 139.5 |
| 32.0 | 2.0 | 19.620 | 0.208 | 1.781 | 0 | 139.4 |
| 32.5 | 2.5 | 24.525 | 0.208 | 1.781 | 0 | 138.8 |
| 33.0 | 3.0 | 29.430 | 0.208 | 1.781 | 0 | 143.6 |

## Before and after

The table below uses the report's matched constant-cell stress/recovery
comparison where possible. The separate elastic baseline report gives a
nodal/recovered wall tensile peak of 2.629 MPa; that value uses a different
stress recovery convention and is not interchangeable with the 2.004 MPa
constant-cell “intact” value below.

| Measure | Full-volume intact elastic baseline | Final nonlinear cracking model at 33.0 m | Change |
| --- | ---: | ---: | ---: |
| Maximum wall principal tension | 2.004 MPa | 0.208 MPa | -1.796 MPa (-89.6%) |
| Maximum wall principal compression | -3.639 MPa | -1.024 MPa | magnitude -71.9% |
| Maximum wall displacement | 15.146 mm | 1.781 mm | -13.365 mm (-88.2%) at the global peak locations |
| Cells above 0.500 MPa target | Baseline: present in the design-load screening bank | 0 | Cleared in final report |
| Initiated cohesive faces | Not applicable | 0 | No initiation |
| Opened cohesive faces | Not applicable | 0 | No opening |
| Separated cohesive faces | Not applicable | 0 | No separation |
| Crack surface area | Not applicable | 0 m² | No crack |
| Peak joint opening | Not applicable | `1.63e-19 m` | Numerical zero |

The final peak wall tension was near the downstream central/lower part of the
wall, about 3.8 m above the toe. The intact comparison peak was higher, about
10.9 m above the toe. The report's nodewise maximum change in displacement was
16.09 mm; this is not the same quantity as the difference between the two
global peak displacements.

## Interpretation

What completed successfully:

1. The native mixed-topology full-volume model was generated and solved.
2. The 27 m intact nonlinear preload was accepted.
3. The discrete cohesive model advanced through all reservoir depths to 33 m.
4. No active-set, nonlinear-convergence or result-export error remained.
5. Final MED, NPZ and ParaView artifacts were generated.

What the result says:

- The solver workflow, split topology, nonlinear state handling and reporting
  pipeline now complete.
- The recorded 0.208 MPa state is dominated by gravity/support response, not
  the requested 27–33 m water loading.
- No cracking conclusion may be drawn from this run until it is repeated with
  the corrected QUAD4 pressure loader.

What it does not say:

- It does not validate dam safety.
- It does not prove the wall cannot crack outside the 19,074-facet candidate
  bank or under loads/material assumptions not represented here.
- It does not show a cracking-induced stiffness reduction, because no joint
  opened.
- It cannot attribute the large baseline-to-final reduction to cracking.
- It does not independently corroborate the result with FEniCSx; FEniCSx was
  skipped and the report marks corroboration unavailable.

The historical run is retained as the first workflow-completion milestone,
but its stress, displacement and no-cracking results are superseded as a
physical assessment. The corrected run must be repeated from the cohesive
stage with verified, non-zero upstream and tailwater load resultants.

## Performance summary

| Stage | Runtime |
| --- | ---: |
| Mesh/model preparation and supporting Elmer work | 41.1 s |
| Authoritative Code_Aster elastic baseline | 75.0 s |
| Intact 27 m preload | 251.5 s |
| Cohesive workflow, including 13 nonlinear depths and output | 2,081.5 s |
| Sum of the 13 recorded accepted depth solves | 1,820.5 s |

## Outputs and recommended next step

The completed run produced:

- an accepted native Code_Aster cohesive report;
- accepted preload and 13 depth/round MED/NPZ states;
- final wall/foundation/bedrock ParaView geometry;
- cohesive-joint and joint-history ParaView outputs; and
- an accepted job status with `engineering_validated: false`.

The QUAD4 pressure-loader defect has now been corrected and covered by a
focused force-resultant test. The immediate next step is to rerun the cohesive
stage and verify:

1. the water-load resultant rises from approximately 247 MN at 27 m to
   400 MN at 33 m;
2. stress and displacement respond to each 0.5 m depth increment;
3. force equilibrium and support reactions are archived; and
4. only then assess crack initiation/opening.