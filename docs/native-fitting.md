# Native GNM fitting

PersonaLab uses one shared native identity and independent expression, joint
rotation and supported camera coordinates per observation. The pinned Head
asset defines the ordering of the 253 identity coordinates, 383 expression
coordinates and the four joints. Coefficient selections accept native names,
metadata group names or the explicit selection of all coefficients. The full
vectors are retained in fitting results.

## Fitting configuration

The production entry point is persona_lab.fit. Use the explicit FP64
square-root protocol with --dtype float64 and --fp64-qr. Select exact AD rows
or columns with the corresponding batch option. Observation batching is
independent. Set lm.row_compression in a FitConfig when QR compression is
wanted. The two FP64 modes use the same native mesh, objective, parameter
chart and LM trial acceptance.

Use --train-joints with native joint names. An empty explicit list fixes all
joints. Historical configurations without this field retain train_head
semantics. Head and neck are native articulations. Left and right eye rotations
are independent native controls for ocular geometry. Mouth opening is expressed
through the lower face basis because this Head variant has no jaw joint. These
controls do not imply that a particular detector observes them.

Expression boxes are application settings. Use --unbounded-expression or set
expression_limit to JSON null for an unconstrained coefficient protocol.
The historical limit of 3 remains the default in existing fitting
configurations. Optional identity_region_weights and expression_region_weights
override the scalar prior strength at the selected coordinates of named
metadata groups. The denominator remains the total number of coordinates in
the corresponding optimization block. These weights define a quadratic
penalty and carry no interpretation as an official statistical population
prior. Set all four fitting weights to zero for a data-only fitting objective.

The data objective uses the squared raster residual divided by the squared
short edge of its image. Observation weights are divided by the total weight
of the selected data over the subject. Masks and weights are fixed for every
trial. The configured geometric projectability check applies to the mapped
points. The FP64 protocol disables autocast. All floating-point linearization
and solve tensors are FP64. QR compression forms the R factor of [J | r] per
view and preserves the whole augmented residual norm, including its constant
component. The fitter eliminates local coordinates with orthogonal transforms.
Shared priors and damping are added once.

Known-camera mode uses explicitly supplied camera records. Estimated weak
perspective learns an XY image offset and a positive scale ratio. Estimated
perspective learns metric XY offsets in the original depth-scaled chart and
a positive log-depth ratio. Focal length can be fixed or use an explicitly
selected shared or independent positive ratio. Camera rotation, principal
point and aspect are fixed in the perspective chart. Root translation is
fixed when cameras are estimated. All camera errors are reported in the
declared chart or in named physical units. SO(3) pose errors use the shortest
relative rotation angle.

## Observability

Select identity-local for streamed shared-identity and independent view
diagnostics. Select joint explicitly for the complete joint spectrum, subject
to the requested coordinate limit. The joint option records the original
row count even after QR compression. Diagnostics use the exact existing
weighted data Jacobian without prior or damping rows and without column
equilibration. The optimized scope records the coordinates used by the fit.
The hypothetical scope expands the identity and expression selections
explicitly.

The reported relative cutoffs are 1e-4, 1e-6, 1e-8, 1e-10 and 1e-12. The
machine cutoff multiplies FP64 epsilon by the greater of the original row
and parameter counts. Singular values strictly above the cutoff times the
declared reference are retained. Identity spectra after nuisance elimination
use the largest fixed-nuisance singular value as reference. Independent local
nuisances are eliminated before shared nuisances. A shared focal coordinate
is eliminated jointly across views. The historical dense absolute-cutoff
diagnostic retains its own scaling and threshold.

Wide factors retain the complete right basis. Observable error is the
projection onto the retained right singular vectors. The remaining error
forms the numerical-nullspace component. The squared norms, orthogonality
and residual sensitivity are evaluated in the native chart at the named
state. Joint finite perturbations use the same nonlinear production residual.
Neither convergence nor local rank establishes real-world recovery accuracy.

## Measurements and evaluation

The benchmark selects DFL68, the authenticated Facepoints620 correspondence
definition, Oracle620 or Oracle2048. Oracle620 is the verified prefix of the
same deterministic Oracle2048 construction. Its points and anatomical support
differ from Facepoints620. Complete oracle controls can contain hidden surface
points. Fixed-surface measurements use two-sided mesh intersections in camera
space, positive perspective depth and half-open true raster bounds. For
published decimal triangle weights, a separate on-surface anchor is used
for visibility. The measurement uses the published coefficients unchanged.
The two multi-vertex iris proxies have no physical surface anchor.

Visibility uses projected tile bounds and exact ray intersections with the
candidate triangles. It tests near-plane-spanning triangles in every
occupied tile. Degenerate and ray-coplanar triangles have no unique hit.
Both triangle orientations can occlude. Hits coincident with the query
within the configured depth tolerance are excluded from occlusion. Work is
bounded by the number of occupied tiles times the number of triangles for
the broad phase plus the tested query/triangle pairs. The implementation
batches queries and never builds the full all-query/all-triangle array.
The published visibility mask is fixed at truth in synthetic experiments.

Training reprojection scores the actual fixed fitting mask. The noiseless
training reference uses the same mask and clean targets. Full-mesh error uses
all homologous native vertices with valid projections in both cameras, with
off-raster projections included. Visible and occluded mesh scores use
truth-raster visibility. Held-out vertex scores exclude the union of active
training vertex support. Oracle evaluation records overlap with that support.
Full neutral, expression-deformed and posed mesh errors are measured without
alignment, in metres and millimetres. Undefined quantities are serialized
as null. Historical Phase 1 archives retain their original interpretation.
The Phase 1 field full_mesh_reprojection meant fitting correspondences.

## Benchmark execution

Use persona_lab.benchmark.fitting_study with --protocol native-recovery
and an explicit --native-action. Actions plan, run and resume use the same
study arguments. The plan prepares deterministic inputs and prints unique
fits and diagnostics, equivalent rows, independent repetitions and missing
requirements before optimization. The fixed-nuisance and joint clean
controls use a native Gaussian numerical probe with standard deviation 0.15.
Study names select smoke, defects, scalability, mandatory, jacobian-pilot,
extended or configured. The configured suite accepts a JSON object with
a cases list and records the effective configuration for each row.

A fit is published before diagnostics. Receipts bind scientific inputs,
source and numeric configuration to verified hashes. Resume verifies its
original source, inputs and plan, retains earlier attempt manifests, and
reuses only compatible completed calculations. Fit, diagnosis and evaluation
statuses remain independently readable. Signals terminate the active study.
The report and package actions read saved outputs. Result archives omit model
weights and include a checksum manifest. Runs use explicit destinations.

Experiment F records an unavailable constrained comparison. The available
GNM source specifies geometry, groups and deformation, with no released
optimizer-ready contact pairs, permitted contact definitions, orientation or
closure requirements, residual construction or margins. The component has
no configured anatomical penalty. Synthetic generation is a numerical
protocol and does not assert a verified anatomical population distribution.

## Authenticated Facepoints

Use the existing audited Facepoints input, mapping, pinned release and
original aligned rasters with persona_lab.fit. The --facepoints-native
option chooses native fitting through the regular production interface.
Specify FP64 QR and a supported camera model or explicitly supplied camera
records. Use --native-observability for initial and final spectra. A
--facepoints-weights JSON file maps each selected observation ID to an
object with a boolean validity array and a numeric weights array in the
published 620-slot order. The uncertainty sidecar remains a separate
measurement. It does not set weights automatically.

The output includes a neutral mesh, numerical fit status and optional
projection overlays with region reprojection summaries. Explicit
--initialization-repetition seeds publish separate fit records and report
coefficient and neutral-mesh variability relative to the primary fit.
The authenticated
dataset does not provide native ground truth or measured physical visibility.
See the [Facepoints audit](facepoints.md) for the provider and correspondence
requirements.
