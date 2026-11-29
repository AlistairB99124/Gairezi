# 100,000-target TETRA4 versus current HEXA8 wall comparison

## Conclusion

The HEXA8 wall **has simplified the discrete cohesive preparation model, but
not the complete elastic model**.

Compared with the last preserved 100,000-target all-TETRA4 wall run:

- the wall uses 24,384 fewer source/solver cells (21.4% fewer);
- the native cohesive preparation has 241,469 fewer nodes (41.3% fewer);
- the cohesive joint representation has 147,214 fewer joint cells (65.0%
  fewer) and no interpolation nodes;
- but the complete elastic model has 103,409 more global nodes (270.3% more)
  and its Code_Aster baseline took 1.36 times as long.

HEXA8 is therefore a net simplification for the wall cracking workflow that
was intended to avoid tetrahedral subdivision and its PENTA6/interpolation
overhead. The current evidence does **not** show that it simplified the full
elastic solve.

This is an observational comparison, not a controlled topology-only
experiment. The two jobs also differ in foundation geometry, support
stiffness, trench treatment, and solver implementation details. Stress and
displacement differences must not be attributed to TETRA4 versus HEXA8 alone.

## Compared jobs

| Role | Job ID | Wall topology | Mesh/support scope |
| --- | --- | --- | --- |
| Latest 100,000-target TETRA4 wall mesh | `dde9f64d86a641deac1368c3571d490b` | 118,560 TETRA4 cells | Concrete volume plus elastic-layer base support |
| Last full-volume, prepared TETRA4 cracking reference | `852976359e054d50bd1e629bbf2afbe0` | 118,560 TETRA4 cells | Concrete and bedrock volumes; prepared cracking arrays preserved |
| Current HEXA8 representative | `7547a2a8ef3b4153babfc37be54baf49` | 93,176 HEXA8 cells | Concrete and bedrock volumes |

The latest TETRA4 reference was selected by submission time and successful
wall mesh/baseline completion. It requested 100,000 wall tetrahedra and
achieved 118,560 (an 18.56% overshoot). Its discrete cracking stage failed
before a prepared split model was created, so the later cracking-preparation
comparison uses the last preserved full-volume TETRA4 job
`852976359e054d50bd1e629bbf2afbe0`.

The HEXA8 current job requested 100,000 wall cells and achieved 93,176 (a
6.82% undershoot). “100,000” is a target in both cases, not an identical
achieved discretisation.

## Source elastic model

Values were taken directly from each job's Aster baseline
`three_body_mesh_arrays.npz`, `mesh_manifest.json`, and `run_manifest.json`.

| Measure | Latest TETRA4 reference | HEXA8 current | HEXA8 change |
| --- | ---: | ---: | ---: |
| Wall cells | 118,560 TETRA4 | 93,176 HEXA8 | -24,384 (-21.4%) |
| Foundation cells | 7,980 TETRA4 | 12,104 HEXA8 | +4,124 (+51.7%) |
| Bedrock volume cells | 0 (elastic-layer support) | 90,504 TETRA4 | +90,504 |
| Total volume cells | 126,540 | 195,784 | +69,244 (+54.7%) |
| Wall unique nodes | 24,852 | 108,198 | +83,346 (+335.4%) |
| Global nodes in Aster arrays | 38,252 | 141,661 | +103,409 (+270.3%) |
| Estimated linear 3-DOF unknowns | 114,756 | 424,983 | +310,227 (+270.3%) |
| Wall volume | 11,654.634 m³ | 11,355.751 m³ | -298.883 m³ (-2.6%) |
| Foundation volume | 591.395 m³ | 626.711 m³ | +35.316 m³ (+6.0%) |
| Bedrock volume | not meshed | 3,186,828.184 m³ | not comparable |
| Mesh arrays NPZ | 1.23 MB | 3.47 MB | +181% |
| Aster MED result | 14.74 MB | 33.58 MB | +128% |
| Aster baseline elapsed | 101.943 s | 138.827 s | +36.884 s (+36.2%) |
| Wall/foundation spring pairs | 1,952 | 6,021 | +4,069 |
| Spring tributary area | 719.129 m² | 848.296 m² | +129.167 m² (+18.0%) |

The reduction in **cell** count does not imply a reduction in finite-element
unknowns. HEXA8 walls retain many more distinct source nodes than the
corresponding TETRA4 wall in these meshes. The observed baseline slowdown is
consistent with the much larger complete node/DOF count, although the changed
foundation, support, bedrock trench, and export details can also affect timing.

The last full-volume, prepared TETRA4 job provides an additional perspective.
It had 46,206 global nodes and a 62.853 s Aster baseline while using 87,016
bedrock TETRA4 cells. That is a 206.6% node increase and 120.9% elapsed-time
increase for the current HEXA8 job. Because both runs retained full bedrock
volume, this comparison is closer in scope than the latest elastic-layer
TETRA4 run, but it is still not topology-only.

## Prepared cohesive-wall model

The nonlinear cracking job removes the bedrock volume and represents the
candidate wall interfaces explicitly. The comparison below is the first
prepared adaptive bank in each job.

| Prepared cracking measure | TETRA4 reference | HEXA8 current | HEXA8 change |
| --- | ---: | ---: | ---: |
| Candidate wall faces | 75,460 | 79,166 | +3,706 (+4.9%) |
| Split nodes | 9,878 | 31,160 | +21,282 |
| Nodes added by splitting | 138,780 | 201,352 | +62,572 (+45.1%) |
| Interpolation nodes | 396,449 | 0 | -396,449 (-100%) |
| Native cohesive joint cells | 226,380 PENTA6 | 79,166 HEXA8 | -147,214 (-65.0%) |
| Total nodes in split arrays | 584,482 | 343,013 | -241,469 (-41.3%) |
| Split mesh NPZ | 69.98 MB | 34.54 MB | -35.45 MB (-50.6%) |

For each TETRA4 candidate face, the legacy path created three PENTA6 joint
cells and 396,449 interpolation nodes. The current native HEXA8 path creates
one HEXA8 cohesive cell per QUAD4 candidate face and has no interpolation
nodes. It therefore removes the major multiplication of interface cells and
nodes that made the legacy TETRA4 cracking model unnecessarily large.

The current adjacency-indexed splitting path also addressed an independent
performance defect. The directly timed exact 79,166-face preparation completed
in 52.6 seconds after that fix; an earlier version had made no visible
progress for hours. This is an implementation improvement and should not be
mistaken for a pure TETRA4-versus-HEXA8 advantage.

## Baseline result differences

| Aster result | TETRA4 reference | HEXA8 current |
| --- | ---: | ---: |
| Maximum wall displacement | 9.978 mm | 15.061 mm |
| Peak wall principal tension | 2.100 MPa | 2.616 MPa |
| Peak wall principal compression | -3.177 MPa | -3.860 MPa |

These differences are useful observations, but they are **not evidence that
HEXA8 is more or less accurate**. The jobs are not like-for-like:

- foundation depth changed from 0.5 m to 1.0 m;
- foundation side margin changed from 0.5 m to 0.0 m;
- foundation support spring stiffnesses changed from 1.25/1.25/3.00 GPa/m to
  0.3125/0.3125/0.75 GPa/m;
- the old foundation/bedrock mesh had no excavated trench, while the current
  Aster export removed 26,144 bedrock cells from the foundation trench;
- the wall/foundation contact and tributary spring discretisation changed;
- the wall discretisation target setting changed from
  `target_wall_tetrahedral_elements` to `target_wall_elements`;
- the source wall volume differs by 2.6%, so the meshes do not represent
  exactly the same concrete volume;
- later changes made Code_Aster authoritative and changed native cracking
  preparation, result export, and validation/reporting paths.

## Simplification by workflow stage

| Workflow stage | Result from the available evidence |
| --- | --- |
| Wall meshing | Simpler wall cell inventory: 21.4% fewer wall cells |
| Complete elastic Aster solve | Not simpler: 270.3% more global nodes and 36.2% longer baseline runtime against the latest TETRA4 job |
| Discrete cohesive preparation | Simpler: 41.3% fewer prepared nodes, 65.0% fewer joint cells, no interpolation nodes |
| Result interpretation | Not directly comparable: geometry and supports changed as well as topology |
| Engineering validation | Not established by either job |

## Recommendation

Keep the native HEXA8 wall/cracking path because the intended cracking
topology is substantially smaller and avoids the legacy PENTA6/interpolation
expansion. Do not describe HEXA8 as a reduction in overall solve cost yet.

If a defensible mesh-topology performance and accuracy conclusion is needed,
run a controlled pair using:

1. the same current configuration, material parameters, loads, supports,
   foundation trench, and Code_Aster revision;
2. the same wall element edge scale or a calibrated equal-DOF criterion;
3. either a TETRA4 or HEXA8 wall as the only changed variable;
4. the same post-processing locations and principal-stress recovery method;
5. repeated baseline timings with equivalent machine load;
6. the same candidate-face screening and preparation scope; and
7. comparison of matching-location displacement and stress, not only global
   peaks.

That controlled pair is required before treating the observed speed or result
difference as caused by element topology.

## Run-status limitation

The latest 100,000-target TETRA4 job completed its Elmer and Aster elastic
baselines, then failed before its discrete cracking model was prepared. The
older full-volume TETRA4 job completed its baselines and preserved cohesive
preparation, but its later intact and cracking stages were cancelled. The
current HEXA8 reference completed its Aster elastic baseline; its long-running
cracking stage was not used here as a completed nonlinear result. All figures
above are mesh, baseline, screening, and preparation statistics. No compared
job is engineering validation.