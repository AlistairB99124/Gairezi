# Gairedzi Dam Structural Model

This repository is the clean v2 working copy for the Gairedzi dam study.

The purpose of this repo is to separate the newer surveyed-foundation geometry work from the earlier baseline model and keep the design assumptions explicit.

There is no plinth. The structural model contains a curved wall (1), bedrock
(2), foundation (3), and a separate concrete crest body (5). The crest is one
effective wall element high and extends one element beyond each chainage end;
its main volume is HEXA8 with TETRA4 transition/gap fill. The checked-in configuration enables
this foundation; omitting `geometry.foundation` retains the historical two-body
wall-on-bedrock model's foundation behavior, while newly built production models
still include the crest. Historical `three_body` filenames remain compatible.
Foundation-aware API/WPF and FEniCSx integration is not included in this Elmer change.

## Integrated wall/foundation/bedrock solver

This is now the canonical **WPF app/API** model as well as the CLI model.
New app submissions use the existing isolated job directories, preserve all
configured domain/mesh/spring data, and run `Elmer.three_body_solver`
through its `--config-root`, `--output-dir`, `--report-path` job adapter.
The desktop opens the 5 m reporting VTU by default, retains a full-domain
ParaView action, and shows separate wall/near-field rock principal
stresses. Bedrock is read-only in the editor. Historical jobs retain their
old result paths; legacy FEniCSx baseline/fracture is explicitly blocked for
new three-body jobs, not silently run with incompatible joints. Restart the
updated API and rebuild/relaunch the desktop. See the parent app README.

**Elmer: Run solver** (the default build task) and **Elmer: Run combined solver**
now run the wall and bedrock, including the approved graded 2H bedrock domain.
Equivalent PowerShell command:

```powershell
.\.venv\Scripts\python.exe -m Elmer.three_body_solver
```

Each invocation snapshots `config.json` and creates a fresh run under
`%LOCALAPPDATA%\Lamb\three-body-solver\<timestamp-and-unique-id>\`.
The command prints the run directory before preparation and the solved result
path after verification. `run.json` records preparing/prepared/solving/succeeded
or failed status, and errors propagate as a failed command. `latest-run.json`
in the output root points only to the last successfully verified run; check the
current run's status, not that pointer, to establish whether a new run succeeded.

The graded rock mesher represents the flat domain bottom as one planar surface,
without a centre-point triangle fan. This avoids artificial bottom seams that
can produce zero-volume tetrahedra and a native Netgen optimizer access violation
with some thickness-step configurations (observed with Gmsh 4.15.2 on Windows).
Bottom mesh connectivity may change; physical geometry, configured mesh sizes,
locked interface triangles, and the volume/conformity/quality checks are retained.
Low scaled-Jacobian warnings still require mesh-quality inspection; completing.

Open the printed `model\results\three_body_results_t0001.pvtu` in ParaView.
Keep its adjacent VTU pieces. Colour by cell `GeometryIds`: **1 = wall,
2 = bedrock, 3 = foundation (when configured)**, or select displacement and stress fields. These are
solved fields, unlike the geometry-only preview below.

### Spring-interface projector

Generated spring boundary conditions explicitly select both
`Galerkin Projector = Logical True` and `Normal Projector = Logical True`.
This uses Elmer's normal-based Galerkin integration instead of the legacy
weighted-projector fallback that warns `Use "Normal Projector" or "Level
Projector" instead!`. "Normal" describes the interface projection search;
it does not change the directional spring coefficients to normal-only
restraints or rotate the global X/Y/Z displacement components.

The connected near-planar interface groups, independent group elimination,
spring coefficients and bonded interfaces remain unchanged. Existing saved
SIFs/results are not rewritten; start a fresh run to use the new projector,
and repeat full-model projector/parity checks before relying on new results.
The tilted two-block benchmark on Elmer 26.2 reproduces the warning with the
old projector and removes it with the normal projector. Its analytical gap
error is below 1.3e-7 relative, with unchanged serial displacement fields to
floating-point precision. MPI verification uses the canonical connected
mortar partition options.

### Optional concrete foundation trench

```json
"foundation": {"depth_m": 0.5, "side_margin_m": 0.5, "support": {"model": "bonded"}}
```

`geometry.foundation.support` controls the **wall/foundation** connection,
independently of the wall's internal thickness-block joints:

```json
"support": {"model": "bonded"}
```

Bonded means **zero relative displacement**, `u_wall = u_foundation`, implemented
with shared interface nodes. Neither body is fixed to ground at this interface;
both can deform together and transfer tension, compression and shear. The bodies
retain separate IDs (wall 1, foundation 3). At a wall-joint/seat intersection,
both wall-block node copies follow the same foundation node; internal wall-joint
springs remain active away from that seat line. This is a perfect bond, not
opening/sliding contact.

Alternatively use `"support": {"model": "spring", "spring_n_per_m3":
{"x": 1.25e9, "y": 1.25e9, "z": 3e9}}` for finite directional compliance in
global axes (N/m3). `support` is required whenever a foundation is configured;
missing support is a validation error, never an inheritance from
`geometry.wall.joint_support`. Older foundation configurations must explicitly
copy their intended spring coefficients into `geometry.foundation.support`
or select bonded support.
With a foundation present, `geometry.bedrock.support.model` independently
selects the **foundation/bedrock** connection. `"bonded"` shares interface
nodes and enforces zero relative displacement without grounding either body;
`"distributed_elastic_granite"` retains the configured directional mortar
springs. The checked-in configuration bonds wall/foundation and foundation/bedrock.
Explicit directional wall/foundation spring values are only supplied for
separate compliant-seat sensitivity configurations.
Its `geometry.bedrock.support.spring_n_per_m3` values are
inactive for that bonded interface. Rock outer-boundary restraints are separate
and remain controlled by `material.bedrock.support`. Without
`geometry.foundation`, the same bedrock setting applies directly to the
wall/bedrock seat.
The wall's internal joints remain controlled by `geometry.wall.joint_support`.
`"model": "displacement"` is not supported here: an absolute zero-displacement
condition would ground an internal interface instead of bonding two deformable
bodies. The historical spring-case results below are not results for the
checked-in bonded-interface configuration.

The checked-in `geometry.wall.element_joints` block defines the post-baseline
cracking capability. The accepted Code_Aster elastic baseline itself remains
fully intact: it has normal shared-node wall/crest cells, no element-body
springs, and no damaged material. After that baseline succeeds, WPF displays
the native Aster Z–Y principal-stress map. A user clicks the damaged-region
center and supplies a radius. The first two native wall courses above the
foundation receive `DAMAGED_CONCRETE`; the Y–Z disk selects matching cells
through the full radial thickness. Only interfaces with both owner cells in
the disk are split and represented as `3D_JOINT` elements with `CZM_LIN_REG`.
The first two base courses are material-damaged only; the retained
wall/foundation interface is converted to one cohesive `3D_JOINT` facet per
matched contact triangle after the intact baseline. These facets start
dormant and become active from current normal traction using the same adaptive
batch rule as the selected internal wall interfaces. Every selected interface is
eligible and the report identifies the largest positive normal opening.
Spring stiffness values used during initial topology preparation are quantized
to five significant digits to keep MED characteristic groups bounded; the
measured relative change is below 0.005%. This remains an experimental
Code_Aster interface network, not an Elmer/FEniCSx joint model or engineering
validation.

#### Condensed foundation for wall cracking

Set `bedrock_analysis.condense_foundation` to `true` to replace the linear
foundation volume in the Code_Aster cohesive solve with an equivalent coupled
spring network and its gravity load. The elastic baseline still contains the
foundation. The network is derived from that baseline after crack nodes are
split; it is not a set of independent fitted springs. Some foundation nodes
remain as linear support degrees of freedom to keep the network sparse.

This requires `bedrock_analysis.mode: "elastic_layer"`, `wall_only_body: false`,
a spring-connected wall/foundation interface and a bonded foundation/bedrock
seat. The spring coefficients are unchanged. Bedrock or mortar volumes, bonded
wall/foundation nodes, foundation cracking, support degradation and base uplift
are not supported by this reduction and are rejected. The native network has a
20,000-link limit; larger meshes can fail preparation rather than silently
substituting a different support. The reduction can add substantial preparation
and solver startup time. It preserves the linear foundation response of the
discretized Code_Aster model, but is not an engineering validation or a guarantee
that nonlinear cracking converges.

`cohesive_selected_target_lower_pa` and
`cohesive_selected_target_upper_pa` are inclusive bounds on wall-cell maximum
principal tensile stress for fixed cohesive-bank eligibility. Reservoir-
filling runs use the final intact reservoir-depth Code_Aster screen. Selection
does not force a joint to open, and cells above the upper bound remain outside
the fixed bank.

`residual_target_tensile_stress_pa` is a separate whole-wall completion target.
It requires the accepted converged full-load result's maximum principal tensile
stress over **all** wall cells, including unselected cells, to be at or below
the target. `cracked_baseline_target_tensile_stress_pa` is the intermediate
gravity-stage target. If intact gravity-only stress is already at or below that
target, the cracked gravity solve is recorded as skipped and the workflow goes
directly to preload. Material tensile strength and fracture energy remain
unchanged.

Set `damage_selection.use_compression_only: true` to replace the discrete
cohesive stage with a full-volume compression/displacement assessment. The
wall, crest, foundation, and bedrock keep their existing mesh and support
topology. `compression_constitutive_law` defaults to `ENDO_LOCA_TC`, which uses
a 100 kPa practical tensile cutoff and a configured compression limit.

The opt-in `ENDO_ORTH_BETON` prototype uses anisotropic tensile damage, scalar
compression damage and crack closure. It is configured with an explicitly
calibrated `damage_selection.endo_orth_beton` block in SI units rather than
hard-coded test values. The checked-in parameters were fitted with native
Code_Aster 17.4 single-element curves to reproduce the configured 2 MPa tensile
peak, 0.8 MPa post-peak tension at the fracture-energy-derived strain, and
30 MPa compressive strength. Recalibrate after any
change to Young's modulus, Poisson's ratio, or either target strength:

```powershell
.\.venv\Scripts\python.exe -m Aster.endo_orth_beton --config .\config.json --output <calibration-directory>
```

The optional upstream-heel crack is a client-proposed mechanism, recorded here
as a modelling requirement rather than a crack inferred by this implementation.
The downstream bulk-wall mode includes the separate concrete crest body and
creates a full lattice from fixed anchors: chainage 97 m for vertical lines and
z = -20 m for horizontal lines. It uses
`downstream_crack_spacing_m` to repeat through the full wall chainage/elevation
extent and `downstream_crack_radial_depth_m` to control penetration from the
downstream face. The WPF exposes the enable switch, mode selector, spacing or
requested Z, and depth.

The Z-contour mode is the single-interface simplification of the lattice:
`downstream_crack_z_m` is the requested elevation at the reference 97 m
chainage (default -20 m). It is converted to a fraction of the local wall
height there, and that same native-course fraction is selected in every
downstream chainage/radial column. The resulting interface therefore climbs
the sloping/stepped wall contour instead of remaining at one global elevation.
It uses the same radial-depth control and is mutually exclusive with lattice and all-edge
selection; the independent wall/foundation heel crack can remain enabled.

The fixed six-region wall mode creates five full-width native elevation
contours and labels the wall/crest cells `WALL_REGION_1` through
`WALL_REGION_6` in MED and ParaView. The reference contours are z =
`-25/-20/-15/-10/-5 m` at the central 95–100 m section and follow native
courses toward the banks until they terminate at the crest.
`wall_region_joints_to_crack` is a five-item boolean array ordered from lowest
to highest reference elevation. Checked contours become unilateral joint
interfaces; unchecked contours remain bonded/dormant metadata. Every checked
contour spans the full wall width, while
`downstream_crack_radial_depth_m` controls how far inward from the downstream
face each joint is active.

An additional experimental checkbox, `use_all_downstream_element_edges`,
selects every shared interior facet in the wall and separate crest body reached
from the downstream face instead of the regular lattice. It uses the same
radial-depth control and is selected with the downstream mode slider, so
lattice spacing is disabled while all-edge mode is active. On the 20k prototype
a 2 m all-edge band contains about 28,464 facets / 205,000 node-pair springs,
including interfaces inside the crest, so conversion and solve time are
substantially higher than the regular lattice. The topology and compact MED
conversion are verified; a complete native all-edge 20k solve may exceed the
agent verification limit. Downstream wall/crest faces now use native
`JOINT_MECA_FROT` 3D joint elements: near-zero tensile adhesion, unilateral
normal contact in compression, and Coulomb shear friction. Hydraulic pressure
is ramped over the joint solve rather than applied as an instantaneous full
load. For unilateral-joint runs, gravity/contact preload is established
elastically; the selected wall joints are configurable vertical,
chainage-aligned planes and use the same contact mechanism as the upstream
wall/foundation interface. `damage_selection.damaged_downstream_joints_m`
contains five nullable integer entries, `joint_1` through `joint_5`; a null
entry removes that joint and the numbering is independent of chainage order.
Every configured plane snaps to a distinct native radial element face and is
extended through the wall, crest, and foundation. Each active joint receives
`wall_region_crack_opening_m`, while
`damaged_downstream_depth_m` independently controls how far the opening extends
from the downstream face toward the upstream face. The configured opening is a
physical formation displacement: selected slave faces are opened, the imposed
opening is released in smaller increments, and hydraulic loading begins after
release. Open points carry no normal tension; closed points carry compression
through `JOINT_MECA_FROT`. The same unilateral staging is used for the selected
upstream wall/foundation heel. Final reporting uses solved opening and contact
traction rather than a synthetic opening offset.
The checked-in default uses the regular 10 m lattice at 2 m radial depth rather
than the experimental all-edge mode. Unilateral gravity and hydraulic loads are
both ramped for contact stability. Controlled-crack formation/release uses 40
increments so compression can recover progressively; crack water pressure is
off by default because that pressure law is not assigned to these controlled
joints.

Vertical lines, including the five regional joints, snap to exact native radial
interfaces. The regional requested and actual chainages, snap errors and
selected radial depth are recorded for every line, and duplicate snapped
vertical planes are rejected.

The shipped default enables the upstream-heel crack and downstream lattice
together. In `result.vtu`, `Crack_Interface_Id = 1` identifies the heel
interface and IDs 2 onward identify downstream lattice lines; the report maps
each ID to its orientation, index, requested location, and actual geometry.
Legacy `vertical_crack_*` settings remain readable for old jobs but are not
exposed in the active WPF lattice controls.

The retained `upstream_heel_depth` mode selects matching wall/foundation base
faces across the full heel along the dam axis, from the upstream face inward
through the wall thickness. `heel_crack_depth_m` is the only geometric crack
control: zero selects no crack, and the maximum is the configured radial wall
width. Mesh faces crossed by the depth boundary belong to the crack. Remaining
base contacts retain their original springs, and the report includes maximum
heel opening.
Code_Aster 17.4 does not support `PRED_ELAS` with contact, so the contact route
applies the complete reservoir load using a stepped fixed load with automatic
subdivision.

The geometric wall/foundation heel prototype is initialized with a uniform
12.5 mm gap at every selected base node pair. The downstream unilateral-joint
modes begin coincident and calculate opening or closure in the solve; they do
not receive a prescribed downstream gap. The report records prescribed heel
opening, final minimum, final maximum, and per-interface opening separately.

The legacy `tensile_band` and `single_peak_face` modes remain readable for old
configs but are no longer exposed in the WPF workflow. The heel-only spring
route uses an elastic concrete continuum and reduces selected interface springs
because Code_Aster 17.4 cannot orient the coincident full-base contact faces
reliably. When downstream `JOINT_MECA_FROT` interfaces are present, the concrete
continues to use the selected `ENDO_ORTH_BETON` constitutive law; the report also
records joint normal traction separately from wall principal stress. Legacy
narrow-band modes continue to use unilateral contact.

The primary crack sensitivity measures are final peak principal tension, final
peak principal compression, crest displacement (magnitude and DX/DY/DZ), and
final controlled-crack opening. A full 33 m state is not accepted unless its
residual tensile stress also meets the configured target.

The compression-only stage writes `result.med` with `DEPL`, `SIGM_NOEU`, and
`SIEQ_NOEU`, plus a single combined `result.vtu`. The VTU contains the full
volume, displacement, nodal stress components/principal stresses, and the
selected crack triangles with `Crack_Opening_M`,
`Crack_Opening_Vector_M`, `Crack_Opening_Direction`, and
`Controlled_Crack_Interface`. In the app, **Open
Stress + Crack in ParaView** prefers this combined VTU. Select
`Controlled_Crack_Interface`, threshold it to 1 to isolate the interface,
colour by `Crack_Opening_M`. Apply **Glyph** to the unit
`Crack_Opening_Direction` field for uniformly visible orientation arrows, or
use `Crack_Opening_Vector_M` when the physical opening magnitude must be
preserved. Older runs fall back to opening `result.med` and
`controlled_crack.vtk` together.

`Crack_Opening_Vector_M` is the solved relative displacement jump between
each paired crack node, including the initial prescribed opening. It is not
constructed from a scalar opening multiplied by a global X/Y/Z axis. This
keeps the displayed vector direction tied to the local split face and permits
non-axis-aligned normal and tangential components on the wall curvature.

The calibrated prototype first converges gravity and crest surcharge, then
pilots reservoir pressure with one `FIXE_PILO` load and `PRED_ELAS`. Gravity
and crest surcharge remain fixed. A report is accepted only when
`ETA_PILOTAGE` reaches 1 (the complete 33 m state). It includes principal
compression/tension, displacement, compression utilization, the reached
physical load multiplier, and maxima for the six tensile-damage tensor
components plus scalar compression damage. The law is local, its damage is
mesh-dependent, and the non-symmetric tangent can be more expensive than the
legacy route. This mode does not report crack paths, openings, or crack area.
Unchecked/default continues to run the existing cohesive workflow unchanged.

Thus 0/2,000,000 Pa selects every cell in that inclusive interval, while
500,000 Pa requires the final whole-wall maximum to fall to 500,000 Pa or less.
WPF preserves these file-configured properties on load and submission.
Configurations without this property retain the legacy
`fracture_debug.aster.whole_wall_tension_tolerance_pa` assessment value (1 Pa
when omitted). Legacy configured-selection tools retain their original
strength-based selection, as do production configurations without the new
property. Missing full load or the residual target is reported
as an incomplete cracking stage, not an engineering success.

`Load Default` starts with a target of 20,000 native wall construction cells for a lower-cost
initial check. The mesher's actual cell count may differ. Geometry, supports,
material properties and residual target are unchanged; coarse-mesh completion
is not mesh independence or proof that finer meshes will converge.

App-submitted wall-cracking jobs have no external wall-clock timeout and can
still be cancelled. The wall workflow CLI omits `--time-limit-s` for the same
behaviour; supply a positive value for bounded verification runs. Code_Aster's
launcher still requires a numeric CPU budget: unbounded jobs use
2,147,483,647 CPU-seconds (about 68 CPU-years), rather than the former two-hour
fallback. This is not a guarantee of convergence. Restart the API after updating
this launcher; existing archived results are not nonlinear restart checkpoints.

New wall-cracking runs prepare a fixed bank of critical interior wall facets.
Initially unselected facets are held closed by independent constraints. After
the gravity-only cracked baseline and preload, updated wall-cell principal
stresses select additional facets; their constraints
are released and a fresh `STAT_NON_LINE` trial starts from the accepted native
`EVOL_NOLI`. The mesh and cohesive integration points never change, so damage
and dissipated energy are retained, with Gauss-point irreversibility checks.
Foundation and bedrock are not crack candidates.
The wall is mixed by default: the central span remains HEXA8 while the first
and last `geometry.wall.end_tetrahedral_band_m` (10 m by default) split the
same smooth wall lattice into conforming TETRA4. This changes element type,
not body/material. Set the length to zero to retain an all-HEXA8 wall.

`geometry.concrete_hexahedral_order` is an opt-in experiment switch. Its
default is 8. Setting 20 elevates the selected wall and foundation hexahedra
to quadratic HEXA20 at the Aster export boundary and writes QUAD8 wall faces;
end-band TETRA4 and bedrock TETRA4 remain linear. The first experimental
baseline is intentionally separate from the production cohesive contract:
quadratic mixed-order constraints and a quadratic `3D_JOINT` cracking path
still require their own acceptance checks.

The authoritative bedrock profile is straight in arc-length chainage on the
80 m reference radius: left grade `-35/101` to the 95 m toe, flat through
100 m, then right grade `35/73` to the 173 m bank. The contour list in
`config.json` remains authoritative; the wall and terrain consumers interpolate
those values piecewise linearly.

### Gravity-only cracked baseline, reservoir filling and cracked preload

New defaults explicitly select `fracture_debug.aster.loading_mode =
"reservoir_filling"` with `water_depth_start_m = 27` and
`water_depth_increment_m = 0.5`. Full self-weight and the source workflow's
configured tailwater remain constant. Upstream pressure follows the actual
water surface, with exact clipped-triangle integration; crest pressure begins
only above the crest. Connected open cracks use the current reservoir head,
without an additional proportional multiplier. Neither full-load elastic
baseline is changed.

The first nonlinear stage applies self-weight only and activates the critical
facet bank until wall principal tension is at or below
`cracked_baseline_target_tensile_stress_pa` (500000 Pa by default, or 0.5 MPa).
This accepted native damaged state is then loaded to the configured starting
reservoir depth without activating any new facet. For the current surveyed
wall-seat datum -30 m, the sequence is therefore gravity cracked equilibrium,
preloaded cracked equilibrium at 27 m, then incremental cracking through
27.5, 28, ..., 33 m.
Depth 28 m is 2 m below crest; 30 m reaches crest and 33 m includes the full
3 m surcharge. Solver instants are independent numerical labels, not metres
or elapsed physical time. Reports store accepted depths separately.
The filling configuration rejects a final depth inconsistent with configured
wall height plus surcharge or the source upstream pressure metadata.
Tailwater retains the source workflow's existing foundation-based datum.
At the accepted final depth, the stress comparison and Investigation use
the unchanged full-depth Aster baseline field. The starting-depth displacement
is never scaled into an artificial full-depth reference. Partial filling
results without a same-depth reference explicitly report that limitation.

Under **Configuration > Loads > Code_Aster cracking load steps**, starting
depth spans zero to wall height plus surcharge with 1 m slider steps. The
separate water-rise slider uses metres with 0.5 m steps; numeric editors
preserve finer/off-grid file values until deliberately changed.
Start zero skips only the external-load preload; it retains the completed
gravity-only cracked baseline. Starting at full depth applies that load to the
cracked state before subsequent activation only.

Facet screening and activation occur at every accepted water level on the
fixed bank, preserving native V3/V5 history. `adaptive_rounds` is the limit
per level. Reaching that cap at an intermediate depth advances with persistent
unresolved-activation warnings and `activation_history_complete = false`;
an unresolved final activation cap remains partial. Failed rising intervals
can be bisected in actual depth, but same-depth releases cannot.
Preload preserves the gravity-established crack history and records dormant
facets that became eligible; those facets are not activated until incremental
cracking. It warns when tension reaches material strength. These are
quasi-static numerical checks, not creep,
material calibration, guaranteed convergence, or engineering validation.
Small native tests cover moving-waterline equilibrium, surcharge and constant
tailwater parity, retained damage/energy, failed-rise subdivision, preload failure
and resource/archive failures preserving the last accepted depth.

Rebuild/relaunch WPF and restart the local API before using **Load Default**.
No existing job snapshot is changed.

### Legacy proportional loading

Absent `loading_mode`, or explicit `"proportional"`, preserves the old meaning.
`fracture_debug.aster.load_factor_start` accepts 0 through 1. Its legacy default is
0, which skips external-load preload and continues from the gravity cracked
baseline at the existing first wet target 0.01. A positive value applies that
load to the already cracked native state with newly eligible facets still held
closed, then advances the incremental sequence,
before `load_increment` steps advance to exactly 1. Both operations share the
same native process and `EVOL_NOLI`; neither existing full-load elastic baseline
is changed. Load factor scales proportional gravity, reservoir/surcharge and
other loads, not reservoir height alone.

Screening warns, but allows the run, if preload wall tension reaches material
strength. It is not an automatic crack-initiation detector or a guarantee of
convergence. Start 1 preloads the cracked state at full design load; subsequent
activation rounds keep that load constant. Failed first release retains preload
evidence without claiming a successful cracking solution.

WPF provides start and increment sliders under **Configuration > Loads >
Code_Aster cracking load steps**, and in the stage rerun editor. Tick **Enable
fracture settings** if the controls are disabled. The increment slider spans 0.005
through 1 with 0.005 steps; finer/off-grid positive file values are preserved
until the slider is moved. Zero increment is invalid. The checked-in increment
is separate from the new metre-based default. Larger increments can make nonlinear convergence harder.
The pipeline separately displays the gravity-only cracked baseline and the
preloaded cracked baseline, including skipped external preload at start 0,
warnings and evidence under `solve_round_1/run/cracked_baseline` and
`solve_round_1/run/preload`. These phases cannot
be independently restarted: rerunning cracking recreates both stages.
Progress polling does not impose a timeout on user jobs. Restart the local API
and rebuild/relaunch WPF before testing these changes.

The post-baseline stage assigns `DAMAGED_CONCRETE` to the wall/crest cells
incident to the selected element interfaces. The checked-in properties are
Young's modulus 7.5 GPa and tensile strength 0.8 MPa; density, Poisson ratio,
compressive strength and fracture energy remain inherited from the supplied
damaged-material block. Foundation, bedrock and concrete outside the selected
joint region keep their baseline materials.
The named bulk material is weakened elastic (`ELAS`); the 0.8 MPa tensile
limit drives `CZM_LIN_REG` at interfaces rather than an implicit continuum
damage law.

Every selected wall/crest interface is a potential cohesive joint. The old
frozen 1,024-face baseline ranking is retained only as audit data; activation
is recomputed after every accepted equilibrium from current native normal
traction on the complete selected bank. `jointing_activation_batch_size`
releases four facets per round, while
`jointing_maximum_rounds` bounds the Jointing phase independently of other
cracking workflows. The active ceiling covers the complete physical selected
bank rather than a 64-joint subset. A Newton nonconvergence halves an
oversized batch and retries at the accepted load level. Numerical instants above 1 are
continuation labels: reservoir, surcharge, gravity and crack-water loads remain
at their design levels. Accepted rounds have separate `run/round_0001`, etc.,
directories containing stress/activation summaries, Gauss-point damage/energy
arrays. Full native MED fields (`DEPL`, `SIEF_ELGA`, `VARI_ELGA`) are archived
at the configured `jointing_med_archive_interval` and on the terminal round;
the checked-in interval is 16 rounds. Lightweight accepted-state NPZ and JSON
evidence is still written after every round.
Later solver failure preserves the previous accepted result. No new eligible
facets, the round limit, resource limits and failure remain explicit non-success
stops unless the residual target was achieved.

Crack-water is monotonic within a non-decreasing reservoir filling path. Once
an eligible face is wetted in an accepted state, that face remains in the
retained wet mask for later hydraulic iterations and the next load level. The
mechanical trial can still grow the wet set through newly opened, connected
faces, but a face whose trial opening falls marginally below the wetting
threshold cannot toggle the pressure load on and off. Force updates remain
under-relaxed and must meet the hydraulic residual tolerance before a trial is
accepted.

The bank can be considerably larger than the initial candidate set; the facet
resource limit applies to the entire bank without truncation. Native small
dry/wet fixtures verify continuation, dormant-bank elastic parity and native
field archives with condensed foundation supports; full-dam
target achievement and mesh independence remain unverified. A target below
intact strength does not force calibrated cohesive material to crack. Previously
archived jobs lack the required fixed topology/native history and cannot be
resumed by this change. Cross-process restart from the new MED archives is not
implemented; continuation occurs within the new job's native solver process.

WSL solver scratch is explicitly allocated below `~/.cache/lamb/code_aster`
on disk-backed storage, rather than the RAM-backed `/tmp` filesystem. A 12 GiB
`/tmp` limit is independent of a 24 GiB WSL RAM allocation. Each launch rejects
`tmpfs`/`ramfs` scratch and requires at least 16 GiB free disk space before
starting; this is minimum headroom, not a prediction of the full model's size.
The launcher records the filesystem/free-space metadata and cleans only its
owned working directory after success, failure or client disconnection.
Job logs and accepted field archives remain in the job directory.

Accepted fresh trials release superseded native results and temporary hydraulic
loads after their replacement is accepted. This limits unnecessary JEVEUX
database growth without resetting retained cohesive history. Native storage,
database-capacity and allocation errors stop the workflow as resource failures,
not hydraulic load-step subdivision or a successful result. The original
diagnostic is retained; native resource failure after an accepted step exports
the cached accepted displacement without accessing the damaged native database.
Python archives have one MPI writer, with filesystem errors propagated to every
rank; native MED exports remain collective. Relocated MPI runtimes receive
explicit OpenMPI/PRTE/PMIx prefixes. Small four-rank native fixtures verify these
paths, not the full-dam runtime or residual-target achievement. Restart the API
after existing jobs have finished to use the corrected launcher in new jobs.

The production cohesive solve uses one MPI rank with eight OpenMP threads and
a 16,384 MiB Code_Aster memory budget. The budget is per rank, not a shared WSL
limit; four ranks each requesting 24 GiB can exhaust a 24 GiB WSL allocation.
One rank avoids that memory replication while retaining threaded factorization.
The budget leaves headroom but does not cap total process RSS or guarantee a
full-dam solve. Native exit 137 is reported as an OS kill, not nonconvergence;
the WSL kernel journal is needed to distinguish OOM from an external SIGKILL.
An OS kill cannot execute the final-output handler or create a restart archive.

`maximum_candidate_facets` (default 20,000) rejects oversized candidate sets
without truncating them. `maximum_condensation_memory_mb` (default 4,096 MiB)
limits a conservative estimate of dense condensation allocations. When this
limit is exceeded, disabling condensation retains the original foundation and
its support rather than substituting a fixed boundary. These are resource
limits, not material parameters, and increasing them does not ensure a solve.

The cohesive report includes `open_face_traction` for all candidate facets
that have opened beyond their elastic branch. It reports the maximum positive
effective normal traction and, when facet means are available, area-weighted
mean and 95th-percentile positive facet-mean traction. A facet counted as open
may only be partly open; water pressure is an external load, not included in
the cohesive traction. Empty open-face sets have null traction values.
These diagnostics do not identify a near-base crack or establish dam safety.
The separate 0.5 MPa near-base assessment is `incomplete` before full load and
otherwise `scenario_not_specified`: no crack geometry or face identities are
inferred. The existing whole-wall zero-tension acceptance gate remains
unchanged.

For an explicitly specified pre-existing crack, Code_Aster's
[cohesive-model guidance](https://code-aster.org/doc/v17/manuals/man_u/u2/u2.05.07/Conseils_sur_le_maillage.html)
describes distinct initial-crack and potential-growth facets and an initial
internal-variable field. It also recommends resolving the cohesive zone with
several elements. The current automatic wall workflow does not implement that
initial state; placing intact cohesive candidates alone is not a pre-existing
crack. A base-interface scenario additionally needs a support/contact and
uplift formulation that permits the intended motion.

New cohesive solver status files also record `step_timings` for accepted load
factors. `mechanical_s` covers the Code_Aster nonlinear calls, including wet
active-set trials; `step_s` covers the step up to completion of field extraction.
`archive_s` measures writing the accumulated mechanical history after that step.
The remaining difference is not a breakdown of assembly and factorization.
Historical runs do not have these timings.

Place this optional block under `geometry`. Dimensions must be finite, positive
and at most 5 m. The trench follows the complete valley-floor and abutment seat,
with **constant width** derived from the largest `geometry.wall.radial_width_m`
or `thickness_steps[*].radial_width_m`, plus twice `side_margin_m`.
The current width is 5.0 + 2*0.5 = **6.0 m**, radially **74.5 to 80.5 m**
along the whole seat, with no thickness-band corners in the trench outline.
With the foundation block present, the wall seat is an **excavation-only
staircase**, not linear interpolation between stations: each chainage column
uses the **lower of its two adjacent excavated station courses**. Treads are
horizontal on the existing 0.5 m courses (including thickness-step courses);
vertical risers lie on the radial station planes. The wall construction mesh
contains only hexahedra. Horizontal courses, stepped downstream thickness and
spring-separated blocks at -10/-20 m are retained. Removing the foundation
block restores the original linear seat and mixed hex/prism wall exactly.

The foundation is built from structured hexahedra on the same station/radial/
course lattice, with nominal 0.5 m radial cells and the exact wall radial nodes.
Its floor is at least `depth_m` below each tread, rounded down to whole courses.
The excavation is also dilated along chainage by at least `depth_m` at the
innermost radius: neighboring lower treads extend beneath higher columns,
providing a full station/course of backing behind wall risers, not a diagonal
normal offset. This intentionally makes the lining locally thicker than 0.5 m.
One extra station extends beyond each wall end by at least `depth_m` (and one
element size), at crest level, eliminating the former zero-area crest wall/rock
coincidences. Outside the constant-width trench the surveyed terrain is kept;
exposed vertical rock excavation walls connect it to the foundation treads.
The exposed 0.5--1.5 m radial shoulders follow the same staircase.

**Rock-only lip excavation shaping (benched iteration):** rather than introduce
a new fixed-width terrace and move the same fractional-height wedges to its
outer edge, snap the rock terrain nodes on each trench lip **down to the higher
of the two incident tread courses**. This is never above the surveyed terrain,
retains the whole foundation/rock contact surface, and replaces fractional-course
lip wedges by course-sized triangles. Exterior terrain triangles interpolate
from this lowered lip back to the original surveyed terrain anchors. There is
no new configurable band/parameter; the interpolation footprint is defined by
the existing exterior triangulation, **not** guaranteed to be only 0.5 m wide.
Wall, foundation, loads, materials, far-field sizes and spring coefficients are
unchanged. Exact cell-coordinate audits compare all 633450 wall and 40896
foundation tets with the prior staircase mesh. This is an explicit excavation-
shaping assumption, not a change to the survey data in config.json. The maximum
lip lowering is **0.483871 m**. The full Elmer suite after this change passed
**119 tests and 61 subtests** in 426.99 s, under the enforced 540 s cap.

Foundation construction and solver cells remain the same native HEXA8 blocks;
they are not tetrahedralized and multiplied. Bedrock remains a conforming graded
TETRA4 volume because the irregular stepped cavity cannot be converted to an
all-HEXA mesh with the current topology without a 4x-to-24x cell explosion. The
saved source/solver mesh exports wall and foundation as native HEXA8 and bedrock
as graded TETRA4. The locked foundation/bedrock coordinates, complete outer
domain, near distance and far grading remain unchanged.

The wall/foundation mortar springs use `geometry.wall.joint_support` (model must
be `spring`); foundation/rock uses `geometry.bedrock.support`. The foundation
requires the configured graded rock mesh. Bonded foundation/rock is explicitly
rejected; removing the block preserves the legacy bonded path. All three bodies
have separate displacement node IDs. Exact wall coordinates and matching quad
diagonals are preserved before tetrahedral splitting; all cut floor/side
triangles also match the rock one-to-one.
The geometry-only legacy preview still shows the two-body seat; use the solved
three-body source mesh/PVTU to inspect the trench. The FEniCSx adapter accepts the
same saved foundation mesh and interface contract, with concrete material on body
3 but damage restricted to wall body 1. The local API checks foundation metadata
and spring-pair consistency before accepting a baseline/fracture report. The WPF
configuration editor preserves optional foundation dimensions and exposes its
per-body stress peaks separately from the wall-only headline extrema. An elastic
comparison must still pass the unchanged numerical parity/equilibrium gates
before the API allows fracture; successful convergence alone is insufficient.

**Diagnostic/report contract:** body IDs, boundary IDs, spring-pair names and
stress fields are unchanged from the smooth 6 m foundation. The `foundation`
object retains `present`, `depth_m`, `side_margin_m`, `material`, `region_id`,
`volume_m3`, `width_m`, `radial_limits_m`, `width_definition`,
`outline_radial_step_edges` (zero: no radial width changes), `element_size_m`,
`crest_end_definition`, and `wall_seat_node_snap` (`wall_nodes`, `matched_nodes`,
`unmatched_nodes`, `maximum_coincidence_distance_m`, `tolerance_m`, `matched_faces`).
It adds `seat_definition`, `construction_cell_type` (`hexahedron`),
`construction_hexahedra`, `solver_cell_type` (`tetrahedron`),
`minimum_vertical_thickness_m`, `minimum_riser_backing_m`, and
`open_excavation_volume_m3` (reference terrain cap to staircase top, excluded
from rock; the snapped-lip variant uses its lowered cap rather than the original
surveyed cap).
The rock-lip iteration additionally exposes `rock_bench_definition` and
`rock_lip_maximum_lowering_m`; that iteration did not change IDs/pair fields.
The subsequent exact-plane mortar split changes foundation pair entries as
specified below; historical runs retain their original contracts.
`depth_definition` now describes course/station backing, not smooth-seat normals.
The obsolete `maximum_normal_depth_error_m`,
`maximum_profile_normal_constraint_error_m`, and `faceted_normal_depth_range_m`
are removed; consumers must not interpret the staircase as a normal-offset
smooth surface. `wall_underside.profile` (diagnostic only) becomes
`excavated_course_staircase`, with `elevation_quantization: true`. Without a
foundation these fields retain their legacy values. Definition/assumption text
now states the stepped seat and protected crest ends.
`solver_body_ids` adds `foundation: 3`; `cells_by_body` (diagnostic) / `regions`
(report) adds key `3`. `stress_bodies.foundation` has the same recovered nodal
peak/coordinate/cell-count fields as wall. `wall_bedrock_connection` becomes
`not_in_contact`; `wall_foundation_connection` and `foundation_bedrock_connection`
are `spring`. `wall_connection: spring_jointed_blocks` and `wall_joints` stay
unchanged. Historical unsplit `spring_pairs` used semantic/source tags:

| Pair | Slave/master tags | Coefficients |
|---|---|---|
| `wall_foundation` | 17 / 18 | wall joint support |
| `foundation_bedrock` | 11 / 12 | bedrock seat support |
| `wall_joint_1` | 21 / 22 | wall joint support |
| `wall_joint_2` | 23 / 24 | wall joint support |

`boundary_id_map` maps these source tags to actual mesh/SIF tags. For the historical unsplit run,
11/12 -> 5/6, 17/18 -> 11/12, 21/22 -> 13/14, 23/24 -> 15/16.
Both reports now expose `spring_pairs`, `solver_body_ids`, `boundary_id_map`,
and `joint_gaps` (per-body maximum displacement and per-pair gap summary).
Gap samples include both wall-block copies at wall/seat joint intersections.
There is no `wall_bedrock` spring pair with a foundation. Spring coefficients
remain global Cartesian N/m3, not normal/tangent or compression-only contact.

Prior trials are preserved in `Thickness_tests\foundation_trench` (local-width),
`Thickness_tests\foundation_trench_6m` (smooth constant-width), and
`Thickness_tests\stepped_blocks_springs` (no foundation). Their near-wall rock
quality (centroid to nearest wall vertex <2 m) is respectively 1.643 degrees /
27 tets below 5 degrees, 1.279 / 29, and 1.684 / 26. The smooth 6 m run took
398.14 s Elmer time / 492.85 s pipeline time; its worst rock tet was at the
right-bank crest termination (62.350797,-43.047677,-0.162632) m.
The staircase trial is isolated in `Thickness_tests\foundation_stepped`.
It completed on four ranks in **306.97 s Elmer time / 385.75 s total pipeline**
(420 s solver timeout inside the 540 s process cap), leaving 154 s pipeline
headroom. Its separate `report.json`, `mesh_quality.json`, and
`interface_audit.json` preserve numerical results and reproducible source audits.

| Body | Peak tension MPa @ reference XYZ m | Peak compression magnitude MPa @ reference XYZ m | Max displacement m |
|---|---|---|---:|
| Wall | 2.998241 @ (74.742848,28.522038,-29.000000) | 4.872866 @ (74.699505,6.707003,-29.000000) | 0.009676128 |
| Foundation | 3.598852 @ (74.275705,28.343775,-28.500000) | 5.177789 @ (70.538563,26.917673,-28.500000) | 0.001674118 |
| Near rock (5 m reporting region) | 2.653205 @ (61.639040,-43.164699,0.223714) | 4.957956 @ (61.564967,-43.126951,-0.300205) | 0.001913291 |

Maximum vector spring gaps: wall/foundation **0.001111429 m**,
foundation/rock **0.000548652 m**, wall joint 1 **0.000369143 m**, and wall joint 2
**0.000588691 m**. These are linear spring relative displacements, not unilateral
contact openings. Independent source-mesh auditing confirms **4642/4642 wall
seat nodes matched**, zero unmatched, zero maximum coincidence distance, and
zero wall/rock coordinate coincidences. Wall/foundation has **8282 matching
triangles per side**, area **1012.700568 m2** each; foundation/rock has **13216**,
area **1612.038554 m2** each. Spring node IDs remain duplicated, not shared.
The repeatable quality tool is `Elmer\mesh_quality.py` (meshio/NumPy/SciPy,
available in WSL), with a mesh path and required `--output` JSON path.
All runs/tests have an enforced 540 s wall-clock cap. The staircase Elmer suite
passed **118 tests and 61 subtests** in 428.22 s. The construction foundation has
6816 hexes, converted to 40896 tets (versus 58022 smooth-foundation tets), without
Gmsh foundation remeshing. The wall has 633450 tets and rock 263344 tets.

| Seat/trench | Wall minimum angle | Foundation minimum angle | Rock minimum near wall | Rock count <5 degrees near wall |
|---|---:|---:|---:|---:|
| No foundation | 34.328 | -- | 1.684 | 26 |
| Local-width smooth seat | 34.328 | 12.800 | 1.643 | 27 |
| 6 m smooth seat | 34.328 | 12.068 | 1.279 | 29 |
| 6 m staircase seat | 34.245 | 33.242 | 0.842 | 197 |
| 6 m staircase, snapped rock lip | 34.245 | 33.242 | 0.945 | 53 |
| Same mesh, exact-plane mortar split | 34.245 | 33.242 | 0.945 | 53 |

Angles are internal tetrahedral dihedrals in degrees. All wall/foundation rows
have zero tets below 5 degrees. The staircase foundation is substantially better
shaped, and no wall/rock geometric coincidences remain. **The rock quality goal
is not achieved:** exposed excavation/unchanged surveyed-terrain transitions
create thin rock features (smallest near-wall edge 0.008065 m), despite the
right-angle concrete interlock. The worst near-wall rock tet is at
(61.330321,-42.949652,0.219138) m, 1.254 m from the nearest wall vertex. The prior
worst locations were (50.343099,55.562645,-20.107540),
(50.192535,54.932116,-19.916577), and
(62.350797,-43.047677,-0.162632) m, respectively. Far-field slivers are still out
of scope. The rock-only snapped-lip variant cuts the sub-5-degree count by
**73.1%**, but does not meet a 5-degree minimum: its worst near-wall rock tet is
(61.176443,-42.841979,-0.185502) m. The smallest near-wall edge improves from
0.008065 to **0.014044 m**. Remaining crest/terrain transition issues still need
investigation. The design deliberately does not broaden or coarsen the terrain
or change far-field sizes; only the documented lip lowering/interpolation is
introduced.

#### Benched/snapped-lip solve

The fresh `Thickness_tests\foundation_stepped_benched` run completed on four
ranks in **234.53 s Elmer time / 317.94 s total pipeline**, within a 400 s solver
timeout and enforced 540 s pipeline cap. `report.json`, `mesh_quality.json`,
`interface_audit.json`, and `unchanged_concrete_audit.json` preserve evidence.
The final mesh is byte-identical to the geometry/quality probe used before the
solve. Wall and foundation tetrahedra match the unbenched staircase geometry
exactly. No loads, materials, spring coefficients, partitions, configuration
values or far-field sizes changed.

| Body | Peak tension MPa @ XYZ m | Peak compression magnitude MPa @ XYZ m | Max displacement m |
|---|---|---|---:|
| Wall | 2.998774 @ (74.742848,28.522038,-29) | 4.868157 @ (74.699505,6.707003,-29) | 0.009674339 |
| Foundation | 3.595406 @ (74.275705,28.343775,-28.5) | 5.178524 @ (70.538563,26.917673,-28.5) | 0.001670422 |
| Near rock (5 m reporting region) | 2.280506 @ (79.916123,3.662426,-28.5) | 4.477040 @ (61.222120,-42.877650,-0.242007) | 0.001911936 |

Maximum vector gaps: wall/foundation **0.001111929 m**, foundation/rock
**0.000548667 m**, wall joint 1 **0.000369145 m**, wall joint 2
**0.000589097 m**. The source audit retains **4642/4642 matched wall seat nodes**,
zero unmatched, zero maximum coincidence distance, and identical spring faces:
8282 triangles/1012.700568 m2 per wall/foundation side, and
13216 triangles/1612.038554 m2 per foundation/rock side. Relative spring
displacements are not unilateral contact openings.

#### Exact-plane staircase mortar split

Elmer's Galerkin master-face search can project a tread Gaussian point onto a
riser face across the nonplanar staircase. The unsplit exported projectors differ
from the exact coincident triangle `[M,-M]` operator by relative Frobenius errors
**0.0174046354 wall/foundation** and **0.0146434544 foundation/rock** (largest entry
errors 0.009230264 and 0.009288134 m2 respectively). These are coupling errors,
not material changes. Both interfaces therefore now have **one mortar sub-pair
per exact plane** (normal AND offset): all horizontal treads at one elevation
may share a group; distinct riser station planes and the faceted radial side
planes cannot. Merely collecting every vertical face together is insufficient.
Wall joints at -10/-20 m are already planar and unchanged. Geometry, stiffness
coefficients, loads, materials, node numbering and mesh quality are unchanged by
retagging. Galerkin elimination is now independent for each plane: assemble and
sum `Bp.T @ diag(k/wp) @ Bp`, where `wp` is that plane's slave row-sum. Do **not**
pool all plane projectors before elimination: shared edge nodes have separate
plane dual fields. This is part of the adapter contract and can change local
responses even after fixing off-plane search.

**New precise contract** in diagnostic.json and report.json:

```json
"spring_pairs": {
  "wall_foundation": {
    "grouping": "exact_plane",
    "legacy_tags": [17, 18],
    "faces": {"vertical_0000": [17, 18], "tread_NNNN": [1000, 1001]},
    "planes": {"vertical_0000": {
      "unit_normal": [0, 1, 0], "offset_m": 0,
      "triangles_per_side": 16
    }}
  },
  "foundation_bedrock": {"grouping": "exact_plane", "legacy_tags": [11, 12],
    "faces": {}, "planes": {}},
  "wall_joint_1": [21, 22], "wall_joint_2": [23, 24]
}
```

The example is schematic, not a fixed geometry/tag inventory. Consume the saved
`faces` dictionaries: each value is a semantic slave/master tag pair, and `planes`
has the same keys. `tread_` denotes a horizontal plane; `vertical_` includes
risers, radial side facets and end caps. Four-decimal-digit suffixes are sorted
plane indices, not wall station numbers. The first plane retains 11/12 or 17/18;
**those tags no longer denote the complete interface**. All additional paired
tags start at 1000, allocated first for foundation/rock then wall/foundation,
well above wall-joint IDs 21..60; allocation depends on actual plane geometry.
`boundary_id_map` remains authoritative for actual dense mesh/SIF boundary IDs.
`interface_stiffness_n_per_m3` and `interface_stiffness_sources` remain keyed by
logical pair name, with unchanged values/sources. `Elmer.mortar_interfaces.
expand_spring_pairs` flattens the contract to `logical/part -> (slave,master)`.
Both sides of all sub-pairs are still kept on one MPI rank for Elmer mortar.
For large inventories, a **partition-only copy** of the Gmsh mesh coalesces all
mortar faces to one temporary boundary tag. After ElmerGrid partitioning, all
original boundary labels (including non-mortar labels) are restored by exact
source-node face keys, **before** ownership checks or solver launch. Unknown or
altered face keys fail explicitly. The authoritative `three_body.msh` and SIF
retain the complete plane inventory throughout. This avoids ElmerGrid's fixed
explicit-connect list limit without changing its interface-node constraints,
physical surfaces, four-rank count or final boundary tags. Diagnostic-only
`partition_boundary_restoration` records restored record/file counts and method.
The installed ElmerGrid also failed a tested `-connectall` sentinel path; that
workaround is **not used**. Failed conversion evidence is preserved under
`conversion_failed_output` and `sentinel_failed_output`; neither launched a
solver. A bounded full-mesh partition probe verified all 1025 spring ownerships
with the coalesced-copy/restoration method before the successful solve attempt.

`joint_gaps.joints.wall_foundation` and `.foundation_bedrock` retain their
original aggregate summaries (unique coincident node/displacement copies).
Each adds `faces: {part: <same gap-summary fields>}`; a node on two planes occurs
in both detail summaries, so sub-pair sample counts must not be summed to infer
the aggregate. Wall-joint summaries are unchanged. Body IDs remain wall=1,
rock=2, foundation=3; config.json and all materials/loads remain unchanged.

The split implementation passes **122 Elmer tests and 1082 subtests** in
322.95 s under the enforced 540 s cap. The configured geometry creates **174
wall/foundation planes and 849 foundation/rock planes** (1023 foundation
sub-pairs, plus the two unchanged wall joints). Focused topology checks verify
identical opposing triangles/areas and that every sub-pair fits one actual
plane to better than 1e-7 m. This count depends on geometry, not a fixed schema.

All new sub-pair BCs export local-numbered `p<slaveBC>_part<rank>.dat` projectors.
`Elmer\mortar_projector_audit.py` compares them to exact consistent triangle mass
and checks all exported stencil nodes lie on the group's actual plane. Run with
meshio/NumPy/SciPy (WSL), `--model`, optional `--projectors`, and `--output`.
The fresh `Thickness_tests\foundation_stepped_split\projector_audit.json`
passes all **1023** foundation sub-pairs: maximum relative Frobenius error
**1.9541e-14**, maximum exported stencil-node distance to its actual plane
**1.0566e-9 m**, and **zero nodes** above 1e-7 m. Exact `[M,-M]` agreement also
checks the integrated coupling, not just nodal coplanarity. All **192372 source
nodes and 931083 volume tets** are unchanged from the benched mesh; only boundary
labels/operators change. Local indices map through partition node-file **row
order**, not source/global DOF numbering. Plane metadata uses normals rounded to seven decimals; validation
fits actual face coordinates to avoid interpreting that rounding as a gap.

The fresh split-interface four-rank run completed in **303.59 s Elmer time /
385.45 s total pipeline**, with 400 s solver timeout inside the enforced 540 s
pipeline cap. All displacement/stress fields are finite. The two earlier
conversion failures launched no solver; their diagnostics are retained. No
solver/test run exceeded its cap. The split source has unchanged wall/foundation
node snapping: **4642/4642 matched**, zero unmatched, zero coincidence distance.
The same mesh-quality limitation remains: rock minimum 0.945 degrees / 53 tets
below 5 degrees within 2 m of wall, worst at (61.176443,-42.841979,-0.185502) m;
wall/foundation minima 34.245/33.242 degrees, neither has any tets below 5 degrees.

| Split-run body | Peak tension MPa @ XYZ m | Peak compression magnitude MPa @ XYZ m | Max displacement m |
|---|---|---|---:|
| Wall | 3.031125 @ (74.742848,28.522038,-29) | 4.911093 @ (74.699505,6.707003,-29) | 0.009673885 |
| Foundation | 3.591785 @ (74.275705,28.343775,-28.5) | 5.205300 @ (70.538563,26.917673,-28.5) | 0.001670412 |
| Near rock (5 m reporting region) | 2.285141 @ (79.916123,3.662426,-28.5) | 4.455439 @ (61.222120,-42.877650,-0.242007) | 0.001911935 |

Maximum logical vector spring gaps: wall/foundation **0.001111026 m**,
foundation/rock **0.000548423 m**, wall joint 1 **0.000369104 m**, wall joint 2
**0.000587948 m**. Per-plane gap details are saved in report.json and diagnostic.json.
The paired source areas remain 1012.700568 m2 wall/foundation (8282 triangles per
side) and 1612.038554 m2 foundation/rock (13216 per side). All plane-side source
coordinates and areas match; spring node IDs remain duplicated. Downstream
FEniCSx/API consumers must adapt to the nested contract and independent plane
elimination; this Elmer-only change does not claim a new downstream parity run.

#### Localisation and staircase wall corner sensitivity

Read-only diagnostics for the unbenched staircase run are saved as
`Thickness_tests\foundation_stepped\sliver_localisation.json` and
`wall_corner_diagnostic.json`. Their diagnostic-only script is in the Copilot
session files (`bench_diagnostics.py`), not application source. Of 197 near-wall
rock tets below 5 degrees, **80** are at the upstream lip, **54** downstream,
**63** at crest extensions, **0** on floor/risers and **0** elsewhere. These are
exclusive proximity classes: first within 1.5 m chainage of a wall crest end;
then within 0.75 m radial distance of a lip; then within 0.75 m of a contact-face
centroid; otherwise other. Thus the classification localises features rather
than claiming exact surface incidence of every tetrahedron.

Chainage histogram (10 m bins; unlisted bins are zero):
0--10:17, 10--20:2, 20--30:17, 40--50:14, 50--60:14, 60--70:8,
70--80:14, 80--90:9, 90--100:6, 100--110:2, 130--140:16,
140--150:1, 150--160:7, 160--170:9, 170--180:61.

The staircase wall tension peak is at chainage **96.5 m**, upstream radius
**80 m**, z=-29 m; compression is at chainage **118.5 m**, downstream radius
**75 m**, z=-29 m. Both lie on the **convex 90-degree foot of a riser**, at its
intersection with a radial exterior face; **neither is the re-entrant
270-degree riser head** (which is at z=-28.5 m). Their distances from the radial
riser-foot edges are below 4e-11 m in recovered source coordinates.

Excluding any wall tet with at least one vertex within 0.5 m of a tread/riser
intersection edge removes **25578 / 633450 cells** (4.04%). Using the existing
recovered nodal tensors without re-solving or re-recovering stress, the retained
peak tension is **1.277270 MPa** at (77.346125,20.434701,-29) m; compression is
**2.922728 MPa** at (78.057869,17.520535,-10) m. This supports a local corner/
restraint concentration explanation for the change from the smooth-seat
1.62 MPa tension to 3.00 MPa, and compression to 4.87 MPa. Added vertical spring
faces and the thicker interlocking backing change local restraint and load
transfer, even though materials/loads/spring coefficients are unchanged.
It does **not** prove an elastic singularity, establish mesh convergence, or
justify excluding corners from an engineering assessment.

### Stress reporting region: concrete only

Three-body runs also generate `model\reporting\structure.vtu`
and `model\reporting\stress_summary.json`. **Use this VTU for stress review**:
it contains only wall and optional concrete foundation cells. Wall and foundation peaks
are separate; headline stress/utilization remains wall-only. All solved fields
are retained. Rescale ParaView's colour map to this filtered dataset; do not
reuse the full-domain colour range.

The full-domain PVTU is preserved and remains `result` in the run manifest.
`reporting_result` and `stress_summary` identify the filtered deliverables.
This is post-processing only: it does not change the analysis domain,
restraints or solver. Engineering reports, stress summaries, comparison peaks
and default ParaView exports are concrete-only.

The VTU also carries `DistanceToSharpEdge_m`: the undeformed distance to the
nearest sharp wall/foundation surface edge (faces meeting at 60 degrees or
more: thickness-step corners, joint and interface perimeters, rims; 45-degree
seat chamfers are not sharp). Each body in `stress_summary.json` keeps its raw
peaks and adds `away_from_sharp_edges` peaks, ignoring points closer than
`--edge-exclusion-m` (default 0.5 m, one wall element). Raw peaks on such edges
are mesh-dependent in linear elasticity. The headline/API stresses still use
the raw peaks; the edge-excluded view is extra, not a design stress.

On run `20261023-171602` (1.25e9 springs), the wall peak tension stays near
the -25 m joint/seat crossings (chainage 79--81 and 131--133): 1.95, 1.57 and
1.37 MPa at 0.5, 1.0 and 1.5 m exclusion. This slow decay points to a real
local concentration where the 7 m band starts in plan, not only an edge
singularity. Reassigning the joint-level seat wedges to the band above (a
square stop end) was tried and rejected: it raised the peaks to 2.29 MPa
tension and 6.28 MPa compression. `geometry.wall.step_end_taper_ratio` (see
Stepped wall thickness) removes this concentration instead.

Surface distance is computed at rock vertices; the 5 m boundary is clipped
using linearly interpolated distances within cells. Boundary fields are
interpolated too, and principal stresses are recomputed from the interpolated
stress tensor. This is a mesh-dependent approximation to the exact distance
offset, not a bounding-box or centroid selection. Mesh refinement is needed
if a more exact offset is required. The summary records these limitations and
reports each body's tensile/compressive principal stress peaks and locations.

For an existing attributed result, use ParaView's Python (PowerShell):

```powershell
& "C:\Program Files\ParaView 6.2.0\bin\pvpython.exe" .\Elmer\stress_reporting_region.py --result "C:\path\to\model\results\three_body_results_t0001.pvtu" --output "C:\path\to\new-reporting-folder"
```

The output directory must be new or empty; source results are never rewritten.
`--distance-m` defaults to 5. Run the focused VTK tests using
`pvpython.exe -m unittest Elmer.test_stress_reporting_region` from the repository.

The analysis uses the same 80 m survey reference, seat and graded rock mesh as
the approved preview. Concrete cells are subdivided into conforming linear
tetrahedra without adding or moving nodes, following the legacy solver's concrete
element formulation; rock uses conforming distance-graded linear tetrahedra.
The shared wall builder is used by both this solver and the geometry preview.
It uses each body's configured density, Young's modulus
and Poisson ratio and applies self-weight to both bodies. With a spring seat, the wall/rock
interface uses the directional support values with separate coincident nodes:

| Joint | Configuration source | Current x / y / z stiffness (N/m³) |
|---|---|---|
| Wall / bedrock | `geometry.bedrock.support.spring_n_per_m3` | 1.25e9 / 1.25e9 / 3e9 |

Without `geometry.foundation`, `geometry.bedrock.support` controls the
wall/bedrock seat shown above. With a foundation, it controls the
foundation/bedrock interface instead; the wall/foundation interface is
configured independently by `geometry.foundation.support`. Either interface
can be bonded with shared nodes or spring-connected as configured. Spring
coefficients are inactive for a bonded interface.

Directions are **global Cartesian x/y/z**, not local normal/tangential axes.
For each component, traction = configured stiffness times the relative
displacement between the two bodies. Zero stiffness releases that component;
an inadequately restrained model can fail to solve. No stiffness is inferred
from Young's modulus. These coefficients are applied only between bodies:
the old grounded foundation springs are **not also applied**.
The temporary top-level `interfaces` section has been removed and is rejected
by validation rather than silently overriding the support values. Remove that
obsolete section from older input configurations before starting new runs.
Each new run snapshots its directional values and records their source paths
in `diagnostic.json`; already-running jobs keep their original snapshots/SIFs.
The gap plausibility check uses the corresponding directional stiffness
and rejects any component implying traction above 100 MPa. This is not a design
acceptance criterion. Interface springs carry tension; they are not a
compression-only, frictional or opening/sliding contact law.

Initial boundary/load assumptions retained from the three-body diagnostic:

- Outer rock support from `material.bedrock.support`. With `model: rollers`
  (the approved default), the rock bottom (-87 m) and the four vertical rock
  sides carry normal-only penalty springs `k n n` (`spring_n_per_m3` x = bank
  faces, y = upstream/downstream faces, z = bottom). Tangential motion is free,
  so the rock can expand laterally under its own weight instead of being
  artificially clamped. If the block is absent, the historical fixed bottom
  (all components zero) with free sides is used.
- Exposed rock top traction-free.
- Existing upstream/downstream concrete water loads, preserving the concrete
  tailwater datum rather than lowering it to the new rock bottom.
- Gravity and water loads applied simultaneously; no geostatic initialization.
- Zero uplift and no direct hydrostatic pressure on exposed rock.

`model\diagnostic.json` records these assumptions, mesh dimensions, cell/body
counts, joint stiffnesses and checks. Its historical filename is retained because
the integrated solver reuses that preparation/verification implementation.
`model\solver.log` contains the MPI solver output. The task relays new log output
and prints an elapsed-time heartbeat every 30 seconds while solving; a heartbeat
means the process is still running, not that assembly or convergence is advancing.
Ctrl+C in the task terminal stops that run's MPI process tree and records
`cancelled` in `run.json`. Successful runs require solver
success, complete source-cell coverage, finite displacement/stress fields, and
both spring joints passing the existing gap plausibility checks. These checks
are not equilibrium, mesh-convergence or dam-safety certification.

Install Python meshing dependencies with `pip install -r client_requirements.txt`
(including Gmsh 4.15.x). ElmerGrid, MPI-enabled ElmerSolver, Microsoft MPI and ParaView's `pvpython` must
be installed. Spring partitioning keeps both sides of the joints on the same
rank; this may limit parallel scaling. The integrated solve retains the legacy
BiCGStabl method and 1e-10 convergence tolerance, but uses **ILU1** with
`Linear System ILU Factor = 0.01`. This relaxes the preconditioner diagonal only,
not the physical stiffness matrix or spring values. Fixed-level ILU fill replaces
the previous 1e-8 ILUT threshold: that threshold caused severe memory pressure
on the approved rock mesh (about 83 GiB committed on a 32 GiB machine).
ILU1 limits graph-level fill, not absolute RAM usage, and full-resolution
convergence must still be checked. Residuals are printed every 20 iterations.
The selected settings are recorded in `model\diagnostic.json`.
`--partitions 1` uses an unpartitioned
mesh and wraps serial output in a labelled PVTU.
The configured graded mesh contains approximately
215,000 rock tetrahedra (rather than the former 6.56 million layered cells).
It can still require substantial RAM and runtime. User runs
have **no automatic ten-minute cap**. `--timeout-s` explicitly requests a solver
timeout; agent development checks remain separately limited to ten minutes.
Other options are `--root`, `--output-root`, `--partitions` and `--prepare-only`.
Preparation-only runs never advertise a solved result.

If an older run is already paging heavily, cancel it before restarting with the
new task; source changes do not update an already-loaded SIF. Do not run two
full-resolution jobs concurrently. Check RAM, committed memory and the latest
residuals rather than assuming that an active CPU means useful progress.

The prior two-body CLI `Elmer\structure_assembly.py combined-solve` and its
defaults remain unchanged, available as **Elmer: Run legacy wall-only
foundation-spring solver**. Legacy client reports and the existing FEniCSx
tasks still consume that two-body result; they are not three-body post-processing.
Use the labelled ParaView fields for the new analysis, not the legacy
concrete-only report generator.

### Wall underside on the bedrock

There is no plinth. The wall **underside** follows straight sloping segments
between the unchanged `geometry.bedrock.contours` elevations, across the full
wall thickness. It is not rounded to horizontal courses and is not spline
smoothed. Survey breakpoints and the flat valley-bottom segment remain. The wall
spans the chainages where the rock lies below the crest (z = 0; about 6 to 174 m
for the supplied contours) and tapers to zero height at both ends.
Standalone preview and solver meshes use the same linear seat profile. The rock
mesher locks its seat to those exact wall-underside triangles; a bonded seat
shares displacement nodes, while a spring seat keeps coincident but separate
wall and rock nodes (boundary tags 11 = wall side, 12 = rock side).
`geometry.wall.height_m` is nominal metadata; the contours set the real height.

### Stepped wall thickness

The wall radii describe the crest section. Optional
`geometry.wall.thickness_steps` thicken the wall **downstream** below given
elevations; the upstream face stays at `upstream_radius_m`:

```json
"thickness_steps": [
  { "top_z_m": -10.0, "radial_width_m": 4.5 },
  { "top_z_m": -20.0, "radial_width_m": 5.0 }
]
```

With the 80 m upstream radius this gives downstream faces at 76 m (crest to
z = -10), 75.5 m (z = -10 to -20) and 75 m (below z = -20). Steps must go
down and must not thin the wall. Each step elevation is a mesh course, so the
horizontal treads are flat; they are tagged as downstream faces and receive the
tailwater load where submerged. Omit the list for a constant-thickness wall.
The `centerline_radius_m` (78 m) remains the chainage reference radius.

Optional `"step_end_taper_ratio"` (positive, needs `thickness_steps` and
`geometry.foundation`) tapers each step where it ends against the abutment.
In each seat column, a step adds at most `ratio x (step top_z_m - seat z)` of
extra width, so the thicker band grows in plan with seat depth instead of
starting at full width on a one-course shelf. Ratio 1.0 gives about a 45-degree
plan taper, built in whole 0.5 m columns. The foundation roof left uncovered
becomes an exposed margin. Omitting the key keeps the full step widths.

On the 1.25e9 spring configuration of run `20261023-191733`, ratio 1.0 moved
the wall peak tension away from the step ends:

| Wall peak | Without taper (MPa) | Ratio 1.0 (MPa) |
| --- | --- | --- |
| Tension | 1.95 | 0.90 |
| Compression | 3.46 | 2.69 |

The new tension peak is at the valley bottom (chainage about 106, z -29).
Foundation and bedrock peaks were unchanged. This is a single linear-elastic
comparison, not a mesh-convergence study or design verification.

### Mortar fill on the steps

Optional `material.mortar` puts a sloped fill on each ledge a thickness step
leaves on the downstream face, so a stepped wall looks smooth. It is for
appearance; the wall and its steps are unchanged.

```json
"material": {
  "mortar": {
    "density": 2200.0,
    "youngs_modulus": 3.5e8,
    "poisson_ratio": 0.2,
    "bond_spring_n_per_m3": { "x": 1.25e9, "y": 1.25e9, "z": 1.25e9 },
    "slope_run_per_rise": 0.1
  }
}
```

These values are placeholders, not data for a mortar. `slope_run_per_rise`
is optional (default 0.1, 1 horizontal in 10 vertical): a 0.5 m step gets a
fill rising 5 m against the wall face above it.

- **What it is in the model.** A body of its own (tag 4 in `three_body.msh`;
  wall 1, bedrock 2, foundation 3) with its own material and weight. Its cells
  sit on the wall's mesh courses, so the wall mesh is the same with and
  without it. The top of the fill snaps down to a mesh course; the built slope
  is in `diagnostic.json` (`mortar_fill.steps[].built_slope_run_per_rise`).
- **How it is held.** It has its own nodes and is tied to the wall face and
  ledge it covers by springs of `bond_spring_n_per_m3` (spring pair
  `wall_mortar`, boundary tags 19 wall side and 20 fill side). It does not
  share nodes with the wall, so wall stresses are not averaged with the
  fill's. The springs hold tension: the fill cannot come away.
- **Loads.** The sloped face takes over as downstream face (tailwater where
  submerged); the faces it covers are no longer loaded.
- **Reporting.** Wall peaks, wall displacement and the concrete volume exclude
  the fill. Its volume is reported apart (`mortar_fill.volume_m3`).
- **Solvers.** Elmer, the Code_Aster elastic baseline (group `MORTAR`,
  material `MORTAR_MAT`), the Code_Aster contact-joint stage (the tie springs
  are kept as linear springs) and FEniCSx read the same body and tie.
- **Refused.** `material.mortar` with spring wall joints
  (`joint_support.model: "spring"`), with `step_end_taper_ratio`, without a
  foundation, with a bedrock mode other than `elastic_layer`, or with a slope
  so flat that the fill would pass the step above or the crest. On a wall
  without thickness steps it is accepted with a warning and has no effect.
- **Not modelled.** Cracking or debonding of the fill, temperature, durability.

Pictures of the downstream face and a section, without and with the fill:

```powershell
.\.venv\Scripts\python.exe -m Elmer.mortar_fill_pictures --config <config.json> --output <folder> --name option5 --label "Option 5"
```

Check on option 5 of the sweep (4 m wall, 4.5 m below z = -20, 5 m below
z = -25) at a coarse mesh (40,000 wall elements, about 1.7 m), without and
with the fill (172.9 m3):

| Wall figure | Without | With | Change |
| --- | --- | --- | --- |
| Elmer peak tension (MPa) | 1.418 | 1.414 | -0.3% |
| Elmer peak compression (MPa) | 3.185 | 3.192 | +0.2% |
| Elmer peak displacement (mm) | 9.903 | 9.913 | +0.1% |
| Code_Aster elastic peak tension (MPa) | 0.898 | 0.895 | -0.3% |
| Contact joint, largest opening, dry (mm) | 0.940 | 0.927 | -1.4% |
| Contact joint, largest opening, water in joint (mm) | 1.272 | 1.261 | -0.9% |

The Code_Aster vertical support reaction rose by the fill's weight
(3,731.9 kN) to five figures. FEniCSx reproduced Elmer's displacements to
0.009% with the fill, as without it. This is one coarse comparison, not a
mesh-convergence study or design verification. Not verified: the same at the
default mesh. On this coarse mesh FEniCSx's stress-agreement gate (0.01%)
fails with and without the fill (0.016%); default-mesh jobs without a fill
pass it at about 0.006%. Elmer took 168 s with the fill against 50 s without
it at this mesh, so expect a longer Elmer stage.

## Three-body bedrock geometry review (Elmer scope)

**The legacy combined solver result contains only the wall.** Its
bedrock support is a spring boundary condition, not a visible rock volume.
Changing the bedrock contours does not add a rock body to that solve or its
stress CSV. Do not use the geometry preview as a bedrock stress result.

Run **Elmer: Preview wall and bedrock (geometry only)** from VS Code,
or generate the standalone ParaView geometry preview in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m Elmer.bedrock_preview --output "$env:LOCALAPPDATA\Lamb\bedrock-preview"
```

Open `three_body_geometry.pvtu` and colour by cell `RegionId`: 1 = wall,
2 = bedrock. Both adjacent VTU files are required. Concrete
uses `material.concrete`; rock uses `material.bedrock` from `config.json`.
The rock starts from the approved 80 m-survey chord section, extruded through
the concrete's upstream/downstream bounds. Its top
matches the wall underside exactly at the seat, with a triangulated
transition to the projected canyon profile at the outer perimeter. By default
the rock uses `geometry.bedrock.domain` from `config.json`:

| Domain setting | Current 2H candidate |
|---|---:|
| `stream_margin_m` | 58 m upstream and downstream of the concrete's projected depth bounds |
| `bank_margin_m` | 58 m beyond each end of the survey/concrete cross-valley span |
| `bottom_z_m` | -87 m: 58 m below the deepest contact at -29 m |

These are explicit dimensions based on H = 29 m (crest to deepest dam/rock
contact), not a claim of compliance with a universal design rule. They do not
automatically change if the contours are edited. A domain-size and boundary-condition
sensitivity study is still required. Beyond the survey endpoints, the bank terrain
is assumed flat at the end survey heights; no additional site geology is implied.
The canyon section is held constant upstream/downstream outside the seat transition.
The current bedrock profile reaches z = +5 m
at chainages 0 and 180, above the z = +3 m surcharge water surface, while the
wall ends where the rock reaches the crest (chainages 6 and 174). The diagnostic below accepts the same
options. `--stream-margin-m`, `--bank-margin-m` and `--bottom-z-m` override the
configured dimensions for either command without rewriting the configuration.
Configurations without the optional `domain` section retain the legacy 20 m
stream margins, 5 m bank margins and -31 m bottom.

**The preview is geometry only, not an Elmer solution.**
Both preview and three-body solver now use the same Gmsh **conforming 3-D
tetrahedral rock mesh**, controlled by `geometry.bedrock.mesh`:

| Setting | Default | Meaning |
|---|---:|---|
| `near_size_m` | 0.5 | Starting near-interface size; the prepared bedrock mesh follows the effective wall size |
| `far_size_m` | 15 | Nominal remote-rock element length |
| `near_distance_m` | 2 | Fine buffer from the wall underside |
| `far_distance_m` | 50 | Distance at which the far-field target is reached |

A Gmsh `Distance` field samples the actual triangulated wall-seat **surfaces**
(`SurfacesList`, not `VolumesList`); a `Threshold` field grades linearly between
these distances in all three dimensions. Existing seat nodes and all seat
triangles are locked, including their diagonals. The rock exterior retains the
underlying faceted terrain/control profile instead of resampling it onto a
tensor-product grid. No terrain-smoothing filter is applied.
The wall's computed size is also applied to the concrete foundation spacing and
the bedrock near-seat target in both the geometry preview and solver
preparation; exact seat facets and node coordinates are shared. Bedrock remains
independently graded toward its configured far-field size. Only native wall HEXA8 cells
count toward the 150,000-element cap.
Fine surface nodes no longer force fine columns all the way down to the bottom.
The volume is generated from a closed discrete shell to avoid artificial CAD
seams trapping flat tetrahedra. Mesh generation verifies exact seat faces, positive
cell volumes, nondegenerate scaled Jacobians, total volume, paired interior faces
and a closed exterior matching the generated surface mesh.

These are **nominal lengths, not cell volumes or maximum-edge guarantees**:
tetrahedron diagonals and locked seat edges can be longer. The surface/internal
mesh is unstructured, so the old parallel-row appearance is intentionally not
retained. Configurations without `geometry.bedrock.mesh` retain the previous
layered-mesh policy for compatibility.
For the current configuration, a full preview and integrated preparation produced
**215,042 rock tetrahedra**, versus 6,561,612 old layered cells (96.7% fewer).
All **6,600 seat triangles** matched; sampled near/far median edge lengths were
approximately **0.70 m / 15.0 m**. The minimum scaled Jacobian was about **0.0108**;
positive quality is not a mesh-convergence study or engineering acceptance.
`geometry_review.json` records the counts, quality and deterministic spacing
sample (centroid distance to nearest seat vertex, an approximation to surface
distance). Full four-rank ElmerGrid conversion and spring partition checks passed;
this does not establish convergence of the full dam solve.
A small flat-terrain, reduced-load fixture also passed the complete four-rank
solve, source-cell attribution, finite stress/displacement and spring-gap checks.
The preview uses the confirmed 80 m
survey reference to convert chainage to angle for concrete, retaining configured
physical radii, thicknesses, elevations and topology. This differs from the legacy
production builder's 78 m chainage reference. Review `geometry_review.json` for
the exact seat-match error, body counts, volume and extent. A matching geometric
surface alone does not assign a contact/bond law. The integrated solver assigns
the configured spring laws and the bottom restraint described above.
The optional `bedrock_top_cross_section` draft is
validated and retained, but not used as a second source of survey data.
No API, FEniCSx, existing support or solver changes are made by this
preview command.

### Isolated bonded three-body static diagnostic

```powershell
.\.venv\Scripts\python.exe -m Elmer.three_body_diagnostic --output "$env:LOCALAPPDATA\Lamb\three-body-diagnostic-new"
```

Use a new empty directory. This runs four MPI ranks of Elmer with concrete
and rock self-weight and the existing concrete water loads. The wall/rock
seat is bonded for this diagnostic only; the rock bottom
(currently z = -87 m) and rock sides use the `material.bedrock.support` model
(normal-only roller springs by default; fixed bottom and free sides if absent),
and uplift is zero. Existing
grounded springs are not active. The concrete tailwater datum is preserved.
The rock uses the same configured domain and graded mesh as the preview, rather
than four coarse vertical layers. Enlarging the domain does not validate the
outer rock support assumptions. This is not a mesh-converged engineering result.
It does not implement the selected opening/sliding law.

The solved PVTU is `results/three_body_diagnostic_t0001.pvtu`.
ParaView's `pvpython` must be available on PATH or in its standard Windows
installation directory for body attribution. That step uses VTK to preserve
Elmer field arrays, removes auxiliary surface cells, and matches volume cells
to the source mesh after subtracting displacement from Elmer's deformed output
coordinates. Displacement and stress values are not recomputed.
Its cell `GeometryIds` identifies 1 = wall, 2 = bedrock.
Unlike the preview's region 6, solver body IDs are contiguous to prevent
ElmerGrid renumbering. `diagnostic.json`, the configuration snapshot, SIF,
mesh and `solver.log` record the run. The development solve has a 480-second
limit and terminates its own process tree if exceeded; this does not set an
app/API timeout or change the production workflow.

## Python environment setup

The local environment needs NumPy, Matplotlib, and meshio. It does not require
`h5py`: Code_Aster MED files are read and written using MEDCoupling inside the
existing Code_Aster Docker container, independently of the local Python version.

### Windows (PowerShell)

Create the repository virtual environment and install the Python dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r client_requirements.txt
```

If a previous install failed while building `h5py`, activate your existing
environment and rerun the install with the updated requirements:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r client_requirements.txt
python -c "import numpy, matplotlib, meshio; print('Dependencies OK')"
```

If PowerShell blocks activation scripts, allow them for the current user, then activate the environment:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\.venv\Scripts\Activate.ps1
```

Activate the environment in each new PowerShell session before running Python workflows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r client_requirements.txt
```

Activate the environment in each new shell before running the Python workflows:

```bash
source .venv/bin/activate
```

### Code_Aster MED result conversion

Start Docker Desktop before running Code_Aster or converting its MED output.
The existing `CODE_ASTER_IMAGE` setting selects the solver image (default:
`jesusbill/code_aster:latest`); it must provide Python, NumPy, and MEDCoupling.
If Docker is not on PATH, set `DOCKER_BIN` to the full path of its executable.

```powershell
python Aster\convert_med_to_vtu.py Aster\results --overwrite
```

Conversion leaves the MED source unchanged and exports the top-dimensional mesh
and the last stored iteration of every nodal field. Original field names, including
`result__DEPL` and `result__SIGM_NOEU`, are preserved, with six stress components
and principal stresses added for ParaView and the crack-sweep analysis.
Non-nodal fields are reported and omitted; MED remains the authoritative source
for groups, lower-dimensional mesh levels, and other result data.
Temporary export files are cleaned up, and an existing VTU is replaced only after
conversion succeeds.

### Elmer combined MPI solve

The combined solve requires an MPI-enabled Elmer installation (`ElmerSolver_mpi`
and `ElmerGrid` on PATH) and an MPI launcher. On Windows, install Microsoft MPI:
the launcher is `mpiexec.exe`, not `mpirun`. The script searches PATH, `MSMPI_BIN`,
and the standard `C:\Program Files\Microsoft MPI\Bin` location. On Unix, it prefers
`mpirun` and also supports `mpiexec`.

```powershell
python Elmer\structure_assembly.py combined-solve
```

The solve uses four MPI processes. `ELMER_HOME` is preserved if set; otherwise
it defaults to the installation directory above the selected solver's `bin`
directory. Missing solver or launcher errors are reported before rebuilding the
mesh.

## FEniCSx migration and configurable scenarios

The new [FEniCSx workflow](FEniCSx/README.md) runs in Ubuntu/WSL2 and reads
[cracking.json](FEniCSx/cracking.json) for task-driven scenario updates.
It provides environment checks, a dam migration inventory, an exact elastic
benchmark, a checked tetrahedral dam import and a provisional elastic comparison
against Elmer, an exact two-bar normal-contact benchmark, and a staggered hybrid
AT2 phase-field fracture solver. Explicit 3-D crack-face contact remains
unimplemented; the phase-field solver therefore does not prevent crack-face
interpenetration under compression.

## Root dam configuration

[config.json](config.json) supplies the dam properties for the combined Elmer
solver and shared Code_Aster/FEniCSx mesh. Neither the deleted `Data` inputs nor
the deleted `Elmer/load_cases.json` is read by these workflows.

| Section | Meaning |
|---|---|
| `geometry.global_element_size_m` | Starting size suggestion; the wall analysis mesh is adjusted to stay at or below `geometry.target_wall_elements` native HEXA8 cells, and LEGO foundation/near-seat bedrock adapt to the effective size |
| `geometry.target_wall_elements` | Optional integer ≥ 1,000: maximum native wall HEXA8 cells. Historical files may still contain `target_wall_tetrahedral_elements`; it is accepted only as a legacy alias. |
| `geometry.local_element_size_m` | Corner refinement for standalone geometry generators |
| `geometry.wall` | Wall face radii, radial width and centreline (crest section); optional downstream `thickness_steps`, `joint_support`, `step_end_taper_ratio` |
| `geometry.bedrock` | Signed bedrock contour elevations (the wall seat) and wall/rock seat support |
| `material.concrete` | Density, Young's modulus, Poisson ratio and tensile-strength reporting threshold |
| `material.bedrock` | Rock material data; no rock volume is currently meshed |
| `loads` | Gravity, water density, reference water depth, overflow and tailwater heads |
| `outputs` | Requested result metadata; the existing solver/post-processor still writes its standard result fields |
| `crack_simulations` | Optional; declared phase-field cracks consumed by [FEniCSx/crack_field.py](FEniCSx/crack_field.py) |
| `fracture_debug` | Optional; per-job overrides of the fracture defaults (see the cracking section below) |

Contour `height` is a signed elevation relative to crest z = 0, not a positive
wall height. Bedrock stations must be strictly increasing and must dip below
the crest so the wall has a seat. A `geometry.plinth` section is rejected as an
unknown field. The mesh follows these contours; `geometry.wall.height_m` is nominal metadata,
not a second instruction to shift their elevations. Changing dam height means
updating the contour elevations. There is no implicit crest raise or chainage
rescaling. Radial width must equal upstream minus downstream radius, and each
centreline must lie midway between its own faces.

The shared validator in [Elmer/model_config.py](Elmer/model_config.py) accepts
either a configuration file or a parsed JSON object. It rejects missing or
unknown fields, non-numeric/nonfinite values, invalid geometry and material
values, mismatched contour stations, incorrect support mappings, and invalid
output-flag types. Validation errors include JSON-style field paths.

### Crack simulations

`crack_simulations` is an optional array describing pre-existing cracks. Each
entry declares `type` (`phase_field`), `shape` (`rectangular`),
`central_crack_pos_m`, `size_m`, an `orientation` normal,
`phase_field_parameters`, loading increments and explicit solver/refinement
controls. `model` may be `AT2` or `AT1`, and only `energy_split:
volumetric_deviatoric` is currently supported; unsupported alternatives fail
validation. AT1 (`w = alpha`) is linear elastic until its homogeneous strength
`sqrt(3 E Gc / (8 l))`; AT2 (`w = alpha^2`) starts damaging at any tensile energy.

`size_m.x` and `size_m.y` span the crack plane while `size_m.z` is the opening
measured **along the orientation normal**, so a crack is a thin rectangular box
rather than a zero-thickness surface. The crack axes come from the shortest-arc
rotation carrying global +z onto the configured normal, so the default normal
`(0, 0, 1)` leaves `size_m.x`/`size_m.y` aligned with the global axes.

[FEniCSx/crack_field.py](FEniCSx/crack_field.py) turns these entries into a
`dolfinx.fem.Function` holding the regularised damage of the crack, built from
the exact signed distance to that box. **Damage is 1 for fully cracked material
and 0 for intact material**, the usual AT1/AT2 convention and the opposite of a
stiffness-retention factor. The field is an *initial condition* representing a
declared crack: it is neither a computed crack path nor a physical crack opening
displacement, and producing it asserts nothing about dam safety.

The initial field saturates at 1 inside the crack box and uses the optimal
profile of the selected model outside it: `exp(-d / l)` for AT2 and
`(1 - d / (2 l))^2` (support `2 l`) for AT1. Overlapping cracks combine by maximum damage.
The solver locally refines the diffuse band until the configured minimum
elements per `length_scale_m` is reached or fails after the configured maximum
levels. It preserves cell and exterior-facet tags through refinement.

The checked-in serial WSL example targets `0.9` length scales per maximum
tetrahedron diameter and at most three refinements. This produces a runnable
preliminary mesh (`h_max` about `0.109 m` near this crack) but does **not**
resolve `l=0.1 m` to the recommended 2-4 elements. Raising the target to `2.0`
requires five refinements and generated approximately 12.5 million crack-band
tetrahedra plus a 1.8 GB mesh in testing; that exceeded the available serial WSL
memory. Use parallel/distributed meshing and solve resources for that target,
then perform a mesh/length-scale convergence study. The app workflow instead
pauses after the elastic baseline and asks the user to click the crack location
on a Z-Y plot of baseline wall stress (no automatic placement), then
seeds a horizontal crack at that elevation running along the wall to within
the configured `cracking[0].buffer_m` (default 1 m) of the foundation contour at each end, or for a
centred `cracking[0].length_m` when `full_width` is false (opened `depth_m`, default 3 m, from the
configured `face`, default upstream, with a Z thickness of `opening_m`, default 2 mm; a config
without `cracking` uses these defaults; clicks within the buffer of the foundation are
snapped to the nearest valid point and the snap is logged and shown) so that the wall (but not bedrock) can damage, with an AT1 model whose length scale is calibrated to the
configured concrete tensile strength (`l = 3 E Gc / (8 ft^2)`, Tanné et al.
2018; 0.656 m for E = 35 GPa, Gc = 200 J/m2, ft = 2 MPa) and a 4,000,000-cell
refinement budget; see [FEniCSx/README.md](FEniCSx/README.md). Refinement
bisects only the wall edges longer than `l / target` near the crack, so a
101 m crack at z = -15.7 m reaches 2.15 elements per length scale with
3.25 million cells (whole-cell refinement predicted over 7 million). After
FEniCSx cracking ends, app jobs run Code_Aster cracking on the whole three-body
model with the same
wall-length seed (`Aster.whole_model_crack`, Linux Code_Aster in WSL;
only the wall can damage, foundation and bedrock respond elastically); see
[Aster_Porting.md](Aster_Porting.md). Both solvers load the crack with the
full hydrostatic head of the seeded face at the crack elevation (reservoir or
tailwater, the Elmer datums, no drainage), stored in the shared prepared seed;
seeds prepared earlier carry 0 Pa and must be selected again. Uplift on the
wall-foundation interface is still not modelled. The earlier AT2
default `l = 0.25 m` implied only about 1.72 MPa and had no elastic phase.

For process-of-elimination debugging, an optional top-level `fracture_debug`
block (Configuration > Cracking > Debug in the app) overrides, per job, the
values in [FEniCSx/fracture_defaults.json](FEniCSx/fracture_defaults.json) and
[Aster/fracture_defaults.json](Aster/fracture_defaults.json) without editing
them: `model` (AT1/AT2), `critical_energy_release_rate_j_m2` (both solvers),
`length_scale_m` (null = calibrate to the tensile strength, otherwise fixed; the
report records the implied strength), `residual_stiffness`,
`crack_water_pressure_factor` (0 = dry crack, 1 = full head; both solvers),
FEniCSx `load_steps`, the ten `solver` fields of `PhaseFieldSolverOptions`, and
`aster.band_width_m`/`aster.softening_p`. Any subset may be given; validation is
in `Elmer/model_config.py` `validate_fracture_debug`. The block is nullable:
`"fracture_debug": null` (or omitting it) means the solvers use the shipped
defaults files unchanged. [config.json](config.json) ships the block with
Friday's working values, so the API's `/config/default` (config.json returned
unchanged) and the app's Load Default show them: AT2, Gc 2700 J/m2, fixed
`l = 0.25 m`, residual stiffness 1e-8, factor 0 (dry crack) and 10 load steps
(implied strength about 6.3 MPa). Friday also used hybrid mechanics (the Amor
checkbox) and a local 4 m seed, which are set separately. In the app, unticking
Override solver defaults sends null; ticking it loads the shipped defaults from
`/config/fracture-defaults` for editing. The block is part of the job's frozen
config.

The staggered solve alternates degraded linear mechanics and a PETSc TAO
bound-constrained AT1/AT2 damage minimisation. The lower bound is the damage from
the previous converged load step, enforcing irreversibility. Mechanics uses
GMRES with GAMG; if that fails (for example the stiffness contrast of fully
damaged zones), the same solve is retried once with a MUMPS LU preconditioner,
which is then kept for the rest of the run. The switch is recorded as a
`direct_solver_fallback` event in `mechanics_diagnostics.jsonl` and as
`mechanics_solver.direct_fallback_used` in the report; a MUMPS failure still
fails the run. MUMPS needs considerably more memory than GAMG, so the fallback
factorises out-of-core (ICNTL(22)=1): factors are written to a per-process
directory under `$MUMPS_OOC_TMPDIR`, defaulting to `~/.cache/lamb/mumps_ooc`
(WSL `/tmp` is RAM-backed tmpfs). Directories left by killed runs are removed
the next time the fallback starts. Gravity,
hydrostatic boundary pressure and the existing directional support springs are
included. Nonzero internal crack pressure uses the regularised force
`-p*grad(alpha)`; this is not an explicit face traction. Outputs include
displacement, damage, tensile-energy history, degraded stress, strain,
crack-surface density, energies, convergence histories, reactions and force
balance.

`solver.field_output_interval` controls expensive ParaView field snapshots;
JSON convergence and energy diagnostics are still recorded at every load step.
The default `10` writes the final fields for the current ten-step run and avoids
multi-gigabyte per-step output.

The configured central horizontal crack uses the existing scenario location at
chainage `108.5 m`, elevation `-25 m`, mapped to the wall centreline by
`(x, y) = (r sin(s/r), r cos(s/r))`. For `r=78 m` this is Cartesian centre
`(76.743008, 13.946709, -25) m`. Placement validation confirms that centre and
the diffuse band lie in concrete-wall region 2. Crack coordinates in this
section are always global Cartesian coordinates, not chainage/radius values.

| Field/capability | Combined Elmer workflow |
|---|---|
| `geometry.global_element_size_m` | Active as a starting suggestion; the wall body's effective target size is calculated from its 150,000-tetrahedron budget |
| `geometry.local_element_size_m` | Validated, but does not refine the combined mesh |
| Wall radii and bedrock contour elevations | Active; define the mesh geometry |
| `geometry.wall.height_m` | Nominal metadata; contour elevations define actual geometry |
| Directional support springs | Active; explicit X/Y/Z stiffnesses are used as configured |
| Bedrock material properties | Retained and validated; no bedrock volume is currently meshed |
| `loads.water_height`, `loads.overflow_head`, gravity and water density | Active in hydrostatic loading |
| `loads.overflow_water_level` | Reservoir depth above the deepest seat; must equal `water_height + overflow_head` |
| `outputs.*` flags | Validated metadata only; the current solver still writes its standard fields and reports. The app fixes `max_displacement`/`max_tensile_stress` to true and sets `cracking_risk` to whether `cracking` defines a crack (no Outputs tab) |
| `outputs.cracking_risk` | Must be true when `cracking` defines a crack and false for an empty `cracking` array (no crack: app jobs run baselines only); the elastic Elmer model itself does not implement crack propagation |
| `crack_simulations[*]` | Active in the FEniCSx `run-fracture` action; placement, refinement, load stepping and solver controls are validated |

The supplied model has a **4 m wall** at radii **76-80 m** (centreline 78 m)
seated directly on the bedrock. The deepest wall/rock seat is z = -29 m.
Support stiffness uses the explicit directional `spring_n_per_m3` values;
rock/concrete elastic moduli do not silently recalculate these springs.

### Reservoir overflow head and pressure

The reservoir depth is measured from the deepest wall seat (the lowest
bedrock contour, z = -29 m; crest z = 0). The upstream water surface is at
`z_s = z_seat + water_height + overflow_head` and
`p(z) = water_density * abs(gravity) * max(z_s - z, 0)`.
The crest surcharge is `water_density * abs(gravity) * max(z_s, 0)`, so it is
zero when the reservoir is below the crest. `overflow_water_level` must equal
`water_height + overflow_head`.

With the supplied 29 m water height and 3 m overflow head, z_s = +3 m: the
pressure at the deepest seat is **313920 Pa** and at the crest **29430 Pa**.
Setting `water_height` and `overflow_head` to 0 empties the reservoir
(gravity-only upstream face); tailwater is controlled separately by
`tailwater_head`.

Run **Elmer: Run combined solver**, or in PowerShell:

```powershell
.\.venv\Scripts\python.exe -B Elmer\structure_assembly.py combined-solve
```

Then run **Elmer: Regenerate combined client results** to refresh plots/reports.
Directly running an existing SIF does not reload JSON. Code_Aster's
`build_med_mesh.py` derives mesh and generated `case_inputs.json` from the same
root configuration. Rebuild existing Code_Aster cases and FEniCSx imports before
comparing new results; archived results are not automatically migrated.
The separate calibration and crack/scenario JSONs remain scenario-specific
inputs, not additional sources for the shared baseline dam properties.

## Background: v1 baseline

> Historical notes. The v2 plinth-and-wedge interpretation described below was
> later superseded; on this branch the wall sits directly on the bedrock.

The original v1 model was a straightforward curved dam wall built directly from the general base contour data in Data/Dam_Base_Contours.json.

Key characteristics of v1:

- dam wall represented as a curved wall section generated from the base contour profile
- wall thickness treated as a fixed nominal value of 4.0 m
- crest elevation effectively taken as the dam height level above the local ground profile
- no explicit plinth profile in the geometry generator
- no separate wedge transition from ground to dam body
- the geometry was developed as a general curved wall approximation rather than a plinth-and-wedge foundation detail

So v1 is best thought of as a baseline structural model for the dam body itself.

## v2 design intent

The v2 model is intended to represent the updated client geometry more faithfully, using the information in:

- Data/plinth.json
- Data/plinth.png
- Data/Dam_Base_Contours_clean.json

The design change is not just a cosmetic adjustment. It represents a change in geometry logic:

- the dam body should sit above a plinth line
- the plinth is interpreted as the top-of-plinth elevation above datum, not as a thickness value
- the rise above ground is calculated as plinth minus groundLevel
- a wedge transition is introduced between the plinth and the wall body
- the wall is built above the plinth instead of directly from the original generic contour profile

This matches the visual cross-section in Data/plinth.png: the wall height, the wedge, and the plinth are separate geometric features that should be captured in the model.

## Current v2 assumptions and parameters

The v2 workflow is controlled via the config file at v2/config.json.

Current values:

- geometry_mode: v2
- wall_thickness_m: 5.0
- wall_height_above_plinth_m: 29.0
- wedge_angle_deg: 60.0

These values should be treated as editable design inputs for the v2 geometry.

## What is changing from v1 to v2

### 1. Wall thickness

In v1, thickness is effectively an embedded constant in the mesh generator.

In v2, thickness is parameterized so it can be changed without editing the geometry script itself.

This is the purpose of the config file in v2/config.json.

### 2. Plinth

In v1, the model does not explicitly include a plinth profile. In v2, the plinth is treated as a real top-of-plinth elevation profile along the dam chainage.

Interpretation:

- chainage = distance along the dam
- groundLevel = existing ground level at that station
- plinth = top of plinth elevation at that station
- riseAboveGround = plinth - groundLevel

### 3. Wedge

The wedge is the sloped transition between the plinth and the dam wall profile.

The design sketch implies a wedge angle of 60 degrees, and the horizontal offset of the wedge is governed by:

- wedge horizontal offset = (plinth rise) / tan(60°)

This is intended to create the stepped transition seen in the section drawing.

### 4. Wall height above plinth

The wall is not simply taken as a fixed 30 m crest above the original baseline profile.

In v2 the wall sits above the plinth:

- crest elevation = plinth elevation + wall_height_above_plinth_m

This is the geometric change that is currently intended for the updated design model.

## Repository layout

```text
Data/
  Computational_Grid_Controls.json
  Dam_Base_Contours.json
  Dam_Base_Contours_clean.json
  plinth.json
  plinth.png
  ...

Elmer/
  build_curved_dam_geometry.py
  dam_model.sif
  analyze_stress.py
  curved_dam_mesh.msh
  results/

v2/
  build_plinth_geometry.py
  config.json
  README.md
  validate_client_profile.py
```

## Current working intent

This repo is intended to be the clean v2 branch, with the original v1 model left in the earlier project and not mixed into the active workflow.

The immediate goal is:

1. validate the v2 plinth interpretation against the client data
2. keep wall thickness and geometric assumptions configurable
3. generate the v2 mesh from the plinth-based profile
4. run the Elmer solve on the new geometry and compare against v1

## Notes

- v1 should be considered the baseline engineering approximation
- v2 should be considered the revised client design geometry
- the current state is intentionally a transition from one geometry basis to another
- any final design comparison should be made between the v1 and v2 outputs rather than mixing them into a single model

## Practical next step

Run the geometry validation script:

```bash
source .venv/bin/activate
python3 v2/build_plinth_geometry.py
```

Then, once the geometry assumptions are accepted, regenerate the Elmer mesh and solve with the v2 config applied.

- linear elastic concrete
- surrogate crest detailing
- simplified foundation/abutment interaction
- no explicit galleries, contraction joints, fillets, uplift modeling, thermal loading, or nonlinear cracking/damage

These simplifications are expected to affect compressive stress distribution and peak values.

## Recommended Next Steps

1. Align a formal load-combination matrix with the client for the target compression benchmark.
2. Upgrade support/foundation representation beyond spring surrogates.
3. Add additional load mechanisms (uplift, thermal, silt/operational variants as required).
4. Perform mesh-convergence checks specifically on principal stress peaks.
5. Progress to nonlinear material/damage modeling for cracking risk studies.

## Additional Documentation

- `Elmer/ENGINEERING_SUMMARY.md` for current conclusions and recorded next moves.


### Smooth wall courses and conforming foundation

When `geometry.foundation` is present, wall rows follow the smooth surveyed
seat using a common vertical course spacing. A row is capped at crest without
adding interpolated stations, so higher rows contain fewer station intervals
and terminate in jagged, station-aligned crest teeth. A configured radial
thickness step snaps to the nearest active row contour; its joint therefore
follows the wall lattice rather than a horizontal z plane. The wall remains
central HEXA8 with conforming TETRA4 only in the configured end bands, and the
foundation follows the exact seat as native HEXA8. Generated diagnostics
record the effective course spacing plus the requested and snapped step
contours.

The cut wedges transfer **62.188918 m3** from foundation to wall, independently
checked against the wall prism-cell volumes. The exposed margins follow the
same profile. Trench radii are 74.0--80.5 m for the configured maximum 5.5 m
wall thickness and 0.5 m side margin; **3490/3490** wall seat nodes snap
exactly to duplicated foundation nodes. The lining uses two structured hex
layers, deterministically split into tets. Its floor follows the same chamfered
profile with a conservative common vertical offset derived as
`depth_m*sqrt(1+maximum_inner_radius_slope**2)`. Normal thickness is at least
the configured 1.0 m, with extra thickness on flat treads. The floor is deeper
than the old stepped trench; exterior terrain is only lowered, never filled.
The lip follows the chamfered top and exterior triangles reconnect to
unchanged survey anchors (maximum lowering 0.947427 m). Crest-end extensions
retain the adjacent lowered wall-end top, not z=0.

HXT generated coplanar, numerically zero-volume rock tets on the new cut side
walls (minimum scaled Jacobian 1.98e-14), correctly rejected by the existing
quality gate. Foundation-present rock therefore uses Gmsh Delaunay (algorithm 1)
instead; no near/far size or distance configuration was changed. Legacy meshes
retain HXT. The final full suite passed **124 tests / 5285 subtests in 229.11 s**,
with the expected rock-quality warning (minimum scaled Jacobian 0.00517965).

| Geometry | Wall min deg | Foundation min deg | Rock near wall min deg | Rock near wall <5 deg |
|---|---:|---:|---:|---:|
| No foundation | 34.328 | -- | 1.684 | 26 |
| Local-width trench | 34.328 | 12.800 | 1.643 | 27 |
| Smooth 6 m trench | 34.328 | 12.068 | 1.279 | 29 |
| Staircase | 34.245 | 33.242 | 0.842 | 197 |
| Benched staircase / exact-plane split | 34.245 | 33.242 | 0.945 | 53 |
| Chamfered | 34.328 | 14.558 | 0.478 | 47 |

Near-wall rock uses centroid-to-nearest-wall-node distance <2 m. Its worst cell
is at (61.663303,-43.185814,-0.742138) m. Smallest near-wall rock edge is 28.620 mm;
wall/foundation have no cells below 5 degrees. The sliver count improves slightly
but the minimum angle worsens: this is not a resolved rock-quality issue.

Exact-plane spring contract shape, region IDs, legacy tags and per-plane
independent elimination are unchanged. Actual inventory becomes **1963
wall_foundation / 3263 foundation_bedrock planes**, because curved-arch inclined
quads resolve to separate true triangular planes; consumers must discover them
from `faces`, not hardcode counts/tags. New `foundation` metadata includes
`seat_definition="stepped_45deg_chamfer"`, `chamfer_definition`, `chamfer_count`,
`chamfer_angle_range_deg`, `transferred_foundation_to_wall_volume_m3`,
`cut_wedge_wall_gain_m3`, `cut_wedge_foundation_loss_m3`,
`minimum_normal_thickness_m`, `riser_course_height_m`,
`risers_more_than_one_course`, and `wall_joint_chamfer_definition`.
`wall_underside.profile` is also `stepped_45deg_chamfer`. Per-plane audit uses a
pair-local sparse index space (including unexpected exported nodes) to avoid
O(global_nodes * plane_count) allocations; the previous global-size audit hit its
400 s limit. All **5226** exported projectors then passed: maximum relative error
**4.824558e-14**, maximum off-plane distance **4.260632e-10 m**, zero nodes above
1e-7 m. Audit source is `eight_rank_timeout_output/model`; its Gmsh source hash is
identical to the final attempt. This verifies the operator, not equilibrium.

**No converged chamfered solve exists.** Fresh complete pipeline attempts, each
with enforced <=540 s wall clock, failed at their solver limit:

| Changed attempt | Solver cap s | Pipeline s | Last logged iteration / relative residual |
|---|---:|---:|---|
| 4 ranks BiCGStabl/ILU1 | 400 | 470.39 | 540 / 2.544e-4 |
| 4 ranks BiCGStabl/ILU2 | 400 | 468.57 | 180 / 1.583e-5 |
| 4 ranks GMRES(200)/ILU1 | 400 | 465.97 | No iteration output before timeout |
| 8 ranks BiCGStabl/ILU1 | 440 | 504.19 | 260 / 2.451e-3 |
| 4 ranks BiCGStabl/ILUT(1e-3) | 440 | 517.42 | No iteration output before timeout |
| 1 rank BiCGStabl/ILU1 | 440 | 500.05 | 360 / 9.796e-4 |

Each retry changed the numerical strategy/decomposition; no unchanged retry,
time-limit extension above 540 s, run continuation, or relaxed convergence gate
was used. Failed preconditioner experiments are not production defaults: source
retains the prior BiCGStabl/ILU1/tolerance 1e-10. Failure archives retain mesh,
SIF, config and residual histories. `Thickness_tests/foundation_chamfered` holds
`geometry_verified.json`, `mesh_quality.json`, `projector_audit.json` and
`verification_summary.json`, but deliberately **no report.json**. Stress peaks,
displacements, gap maxima, Elmer completion time and chamfer-edge-excluded wall
peaks are unavailable; prior split-case values (wall tension/compression
3.031/4.911 MPa, earlier corner-excluded 1.28/2.92 MPa) must not be presented as
chamfer results. Downstream integration has been notified not to consume this
unconverged reference. Next work must address solver conditioning/cost without
weakening the accuracy gate or silently changing mesh/material/load semantics.


### Near-planar chamfer mortar groups: audit passed, equilibrium still blocked

This supersedes **exact-plane grouping for foundation-present source generation**,
not the historical split-case results above. `geometry.foundation` and all
physical dimensions, meshes, loads, material constants and spring stiffnesses
are unchanged. Full source mesh comparison confirmed identical **196557 nodes /
961696 tets / volume-body labels** against the exact-plane chamfer mesh.

Cheap diagnosis (`Thickness_tests/near_planar_diagnosis.json`) found substantial
fragmentation, but does **not** prove it is the sole cause of slow convergence:

| Reference/interface | Groups | One-triangle groups | Shared slave nodes | Maximum groups per slave node |
|---|---:|---:|---:|---:|
| Converged staircase split, wall/foundation | 174 | 0 | 2252 | 2 |
| Converged staircase split, foundation/rock | 849 | 0 | 4324 | 4 |
| Exact-plane chamfer, wall/foundation | 1963 | 1762 | 2090 | 5 |
| Exact-plane chamfer, foundation/rock | 3263 | 2318 | 4355 | 5 |
| Near-planar chamfer, wall/foundation | 280 | 0 | 1979 | 4 |
| Near-planar chamfer, foundation/rock | 503 | 0 | 3292 | 4 |

Full triangle-count and node-membership histograms are saved in the diagnosis
and grouped `verification_summary.json`. Shared edge nodes are legitimate FE
nodes; independent elimination changes when groups merge. Arbitrarily assigning
each node to one face group would discard portions of its spring-support area
and was not implemented. The converged staircase itself also has shared rows,
so their presence alone cannot establish a failure mechanism.

Grouping is a deterministic edge-connected flood, using coincident geometric
edges, not vertex proximity. Each group has one orientation class: `tread`
(horizontal), `chamfer` (inclined), `side_wall` (vertical radial side), or `riser`
(other vertical faces, including trench end caps). A candidate is accepted only
if all face-normal pairs differ by <=**3 degrees** (ignoring normal sign), and
all group vertices are within **0.005 m** of an SVD-fitted plane. Both constraints
are rechecked for the proposed whole group, so incremental angular drift is
not allowed. No tread/chamfer/side/end orientation changes are pooled.
Actual maximum normal spread is **1.518795 degrees**. Class inventories:
wall/foundation 95 tread +185 chamfer; foundation/rock 96 tread +226 chamfer
+179 side_wall +2 vertical end-cap groups. The previous exact-pair helper name
`split_planar_interfaces` is retained, but now produces the bounded near-planar
contract below.

Logical names, nested `faces`/`planes`, independent group elimination, region IDs
and gap aggregation remain structurally unchanged. Each foundation entry now
has `grouping="near_planar"`, `tolerance_m=0.005`, `max_angle_deg=3.0`,
`continuity="edge_connected; single orientation class"`. Each `planes[part]`
retains fitted `unit_normal`, `offset_m`, `triangles_per_side` and adds
`orientation_class`, `maximum_off_plane_distance_m`, `normal_spread_deg`.
Part names use the four class prefixes above, plus deterministic traversal
indices. First groups retain 11/12 and 17/18; extra semantic tags are currently
**1000--2561**. Consume inventory and `boundary_id_map`, not fixed counts/tags.
The no-foundation legacy contract is unchanged. Existing downstream strict
`exact_plane`/coplanarity gates require a separately authorized adaptation;
structural similarity is **not** verified downstream compatibility.

`mortar_projector_audit` now independently checks fitted-plane distance against
the declared tolerance, actual normal spread, single orientation class and
absence of exported nodes outside that group's slave/master inventory. It also
**retains** the strict exact matching-triangle mass comparison (relative 1e-8
limit), and returns a failing exit status for any failed gate. All **783**
exported groups pass: maximum exact-mass relative error **2.845610e-14**;
maximum exported-stencil distance to fitted plane **0.004992395 m**; zero nodes
outside 0.005 m; zero orientation-class violations. This fitted-plane distance
is the permitted curvature, **not** evidence of a wrong orientation projection;
the independently assembled exact triangle operator matches to roundoff.
Run `python -m Elmer.mortar_projector_audit --model <model> --output <json>` in the
SciPy environment (WSL here), inside the enforced wall-clock cap.

Full suite: **126 passed / 842 subtests passed in 238.65 s**, one unchanged rock
mesh-quality warning. Tests cover connectedness, no cross-orientation merging,
whole-group tolerance/normal bounds, matching pairs, snapping, wedge volumes,
and absent-foundation behavior. Fewer subtests reflect fewer groups, not lost
logical coverage.

The user-authorized fresh run `Thickness_tests/foundation_chamfered_grouped`
remains **NOT_CONVERGED**. Group reduction alone improved iteration throughput
but did not meet the unchanged 1e-10 convergence gate:

| Attempt | Solver cap s | Pipeline s | Last logged iteration | Last relative residual |
|---|---:|---:|---:|---:|
| Grouped, four-rank BiCGStabl/ILU1 | 440 | 509.023 | 840 | 1.954e-5 |
| Sole permitted follow-up: same model, ILU2 | 440 | 511.639 | 360 | 6.222e-9 |

Both attempts failed at their limits; neither was continued or split to evade
the 540 s rule. No further solver attempt was made. Source defaults retain
BiCGStabl/ILU1 rather than persisting an unsuccessful solver experiment; the
final run's saved SIF/diagnostic records ILU2 accurately. No accuracy gate was
relaxed. Raw logs/SIFs/exports and timings are retained; `ilu1_timeout_output`
contains the first attempt. There is deliberately **no report.json**, solved
stress/displacement/gap table, completed Elmer time, or chamfer-edge-excluded
wall peak. The prior split-case 3.031/4.911 MPa and 1.28/2.92 MPa excluded peaks
are not results for this model. No solved downstream reference was announced.

Geometry/quality is unchanged by grouping: wall/foundation minimum dihedrals
34.328/14.558 degrees, zero below 5 degrees; near-wall rock minimum **0.477558
degrees**, **47** below 5 degrees, minimum edge 28.620 mm, worst centroid
(61.663303,-43.185814,-0.742138) m. Earlier no-foundation/local-width/smooth6m/
staircase/benched-split minima and counts remain 1.684/26, 1.643/27, 1.279/29,
0.842/197, 0.945/53, respectively. `mesh_quality.json` records the exact array
comparison supporting reuse of the measured chamfer quality, rather than
claiming a new mesh measurement. Diagnostic, audit, validation and source
snapshots are retained in the fresh run.


### Installed solver capability check and final bounded AMG attempt

The installed `C:\Program Files\Elmer 26.2-Release` binaries/libraries were
inspected, then tested on a tiny clamped 3D elastic cube (125 nodes / 384 tets).
No MUMPS, Pardiso or HYPRE dependency libraries were found. Their actual fixture
runs each exited 1 with explicit `CheckLinearSolverOptions` errors:
`MUMPS solver has not been installed`, `Pardiso solver has not been installed`,
and `Hypre requested but not compiled with`. Thus neither a MUMPS full solve nor
BoomerAMG was attempted speculatively. Internal algebraic multigrid did solve
the serial fixture (exit 0, 0.15 s solver time); its MPI fixture failed explicitly
with `AMGSolve: This algebraic multigrid is not parallel`.

The one authorized full attempt therefore used serial Elmer internal AMG with
BiCGStabl, the unchanged relative tolerance 1e-10, `MG Method=algebraic`,
`MG Levels=10`, block symmetric Gauss-Seidel (`bsgs`), one pre/post smoothing
sweep, determining component 1, strong connection limit .06, projection limit
.6 and non-direct interpolation. Settings follow the upstream Elmer elasticity
fixture `fem/tests/amultg2/stress_amg.sif`; production source defaults were not
changed. The fresh output is `foundation_chamfered_grouped/internal_amg_output`.
The serial experiment changes only solver/decomposition settings, not physical
or geometric inputs, and is reproducible via the saved `solver_capabilities/
run_internal_amg.py` within an enforced 540 s wrapper.

**The full AMG attempt failed, not by timeout or memory pressure:** Elmer exited
1 while building coarse interpolation, with
`InterpolateFineToCoarse: There are more neighbours than expected` (reported
neighbour counter 1001). Hierarchy coarse-node counts were 77244, 25496, 12294,
then 9604 before failure. There was no iterative residual history or completed
solution. Total pipeline time was **155.42 s**; the memory-sampled solver interval
was approximately **48.13 s** (not a completed Elmer solve time). No further full
solver attempts were made.

Because this is a shared 32 GB machine, global committed memory was already
**44.11 GB** before launch (pagefile-backed commit is not resident physical RAM).
The user-mentioned 24 GB total-commit threshold was therefore already exceeded;
MUMPS was unavailable regardless. The AMG attempt used more conservative
process-specific safety limits: solver private commit <=8 GB and physical RAM
available >=2.5 GB, checked every second. Observed solver private peak was
**3.872 GB**, global commit peak **47.858 GB**, minimum physical available
**7.975 GB**. Neither guard triggered. No unrelated process was stopped. Solver
limit 440 s, whole-pipeline internal guard 515 s and outer enforced 540 s remained
in place; useful logs/telemetry were retained.

`solver_capabilities/availability.json`, fixture logs, `binary_evidence.txt`,
`internal_amg_attempt.json` and `internal_amg_output/model/solver.log` record the
findings. No source behavior changed, so the previous **126 tests / 842
subtests** result remains the applicable full-suite baseline; this iteration
added capability fixtures, not another full suite. No solved report.json,
new stress/displacement/gap values, corner-excluded peaks or downstream parity
exists. Previous successful projector audit and unchanged mesh-quality evidence
remain construction checks only. Production BiCGStabl/ILU1 is retained; the
prior grouped ILU2 residual 6.222e-9 versus required 1e-10 remains the best logged
bounded iterative progress. A user-submitted app job may run without the
agent-development cap, but the verified internal-AMG implementation failure
will not be fixed merely by allowing more time. No FEniCSx/API/WPF/config edits,
no contract change, no commits.
