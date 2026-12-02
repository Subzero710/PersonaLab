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
the corresponding optimization block. Multiple named overrides covering a
common coefficient are rejected. Set all four fitting weights to zero and
omit region overrides for a data-only objective.

For N observations with P selected identity and Q selected expression
coordinates, the identity loss is sum_i(w_i * identity_i²) / P and the
expression loss is sum_v sum_j(w_j * expression_vj²) / (N * Q). An empty
selection contributes zero. Each residual uses the square root of its
coefficient's strength divided by the block size. Identity rows occur once
per subject. Expression rows belong to individual views, with the full
dataset size in each denominator. Observation batching does not affect
either term. Duplicating equally weighted observations preserves the data
and mean expression contributions and leaves the shared identity term
unchanged. Individual views contribute data in proportion to their eligible
weight, and expression regularization gives each view the same weight.
Pose and root translation, when selected, are regularized separately around
their initialization. The camera penalty is applied to camera offsets in
the fitted chart. Focal coordinates have zero penalty.

The historical strengths 1e-6 and 2e-5 are PersonaLab settings. The
[GNM Head report §4.2, Eq. (6)](https://arxiv.org/html/2607.23687v3#S4.SS2)
documents coefficient L2 in its fitting objective. The public Head release
does not specify native population covariance, the original fitting
normalization, or the original fitting strengths. PersonaLab records its
numerical L2 definition and never scales the already native bases again.

Use an empty anatomical_constraints mapping in FitConfig or the fitting CLI
JSON to explicitly disable the anatomy term. A nonempty request fails
configuration validation. The objective reports anatomy as zero when no
constraint is enabled. The validity record reports unsupported, with null
violation metrics for available states.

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

## Rank-aware FP64 convergence

Set lm.rank_aware to true in FitConfig or pass --native-rank-aware to the
native study's plan, run or resume command. This mode requires an explicit
displacement tolerance, FP64 square-root LM and a data-only objective with
zero strengths. L2 studies can use the regular FP64 configuration.

Let J be the weighted data Jacobian in the current free native chart. The
existing diagonal scale D maps an equilibrated step y to the native step
δ = D y. Within the shared block and each local block, a column's squared
norm is floored at the block maximum squared norm times diagonal_floor,
with a lower bound of FP64 epsilon squared. D is the reciprocal square
root. The damped step minimizes ‖r + J D y‖² + λ‖y‖². Damping operates on
the increment and the trial objective uses the original residual.

The rank check takes an SVD of each free equilibrated local block Bᵢ and
eliminates its retained left space from the shared block Aᵢ and residual.
QR accumulates the projected shared rows. An SVD on that reduced shared
factor gives a shared particular solution a₀ and a shared null basis Z.
For a given a, the least-squares local step of minimum norm is
bᵢ(a) = −Bᵢ⁺(rᵢ + Aᵢa). The coupled null directions have shared part Z
and local parts −Bᵢ⁺AᵢZ. An orthogonal projection through a thin QR of
these directions removes the coupled null from [a₀, b₁(a₀), …].
The result is the joint minimum-equilibrated-norm increment for the
resolved block system. This metric concerns the step from the current
point. The production algorithm factors per-view rows, a shared factor
and a skinny coupled-null basis. [LAPACK least-squares reference](https://netlib.org/lapack/lug/node27.html)

The default solver relative cutoff is FP64 epsilon times the larger of
the original number of rows and free columns in the factor. Local factors
use their largest singular value as reference. The shared factor uses the
unprojected equilibrated shared Frobenius norm to account for rounding
during local projection. An explicit lm.rank_relative_tolerance or
--native-rank-rtol overrides the relative rule. Ranks, nullities, reference
norms, cutoffs and retained condition numbers are recorded per block.
These cutoffs govern the numerical step. Existing scientific rank
thresholds continue to apply to the native observation-only spectrum.

The projected gradient and the configured displacement checks must both
pass. The minimum-damping probe is measured on its observable component,
and the undamped minimum-displacement correction must independently be
small. This second check exposes resolvable directions whose step is
strongly attenuated by damping. A significant undamped correction is
eligible for the first trial after the gradient check. The same rounded,
bound-constrained step, predicted reduction and actual data objective
determine acceptance. A rejected candidate consumes one trial. The
ordinary positive-damping schedule controls the remaining trials.
An explicitly measured FP64 rounding stop, budget exhaustion and failed
trials have different termination records from observable stationarity.

Trial and probe diagnostics report total, observable and numerical-null
displacements. The orthogonal split is in y coordinates. Native norms are
computed after applying D and are therefore generally nonorthogonal.
The weak-block norm measures retained local and reduced-shared components
whose singular values are at most √minimum_damping. Those components
remain eligible for the step. The data residual change uses the original
linearization and the actual rounded step. An accepted or rejected trial
reports the evaluated objective reduction when available. The minimum-
damping probe has its own objective evaluation record. The unrounded
undamped correction records linearized quantities before the trial.

### Evaluation-resolution termination and rank cost

By default rank-aware local/shared factorizations run only when the projected
gradient gate is ready. `lm.rank_diagnostics_every_linearization=true` (study
flag `--native-rank-diagnostics-every-linearization`) explicitly requests the
previous per-linearization diagnostics. The rank record states whether the
factorization ran and why. No stale factors cross an accepted step. Both modes
use the same damped square-root solve, numerical rank policy and scientific
observability thresholds.

The native FP64 projection computes a focal-scaled coordinate p and adds the
principal point c, then subtracts the stored observation o. Under finite normal
round-to-nearest arithmetic, TwoSum gives the exact rounding remainders e1
and e2 of these two additions: fl(p+c)+e1=p+c and
fl(fl(p+c)-o)+e2=fl(p+c)-o. Consequently the exact residual of these stored
operands equals the native raster residual plus e1+e2. The diagnostic evaluates
that corrected expression in FP64, normalizes by the short edge, and applies
the original square-root weights and eligible mask. Neither the trial objective
nor the differentiated residual is replaced. No alternate precision, model,
solver or device is selected.

Let eta=||r_native-r_compensated||. This is a measured raster-only discrepancy,
not a conservative end-to-end bound. Conditional on a true residual bound eta,
the squared objective lies between max(0,||r||-eta)^2 and (||r||+eta)^2;
subtracting the candidate interval from the current interval bounds reduction.
Here those formulas yield empirical intervals only. For fixed J and actual
step d, the residual perturbation contribution to predicted reduction has
magnitude at most 2 eta ||Jd|| if eta bounds the perturbation. Stored-factor
roundoff estimates use gamma_n = n*u/(1-n*u), u=2^-53, and absolute products;
these do not bound AD, QR, rank-factor or nonlinear geometry error.

At the ordinary rejection limit after a significant undamped trial, the
precision check replays the original objective and tests the minimum-damping
probe and every rejected candidate. It requires valid rejection reasons,
exact agreement of replayed native objectives, positive measured resolution,
all observed and linearized motion within the combined measured discrepancy,
and predicted and actual reduction within empirical uncertainty. At least the
undamped candidate must exhibit a change in the reduction verdict between
native and compensated arithmetic, beyond the conditional accumulation
allowance. Otherwise retain `no_acceptable_step`. No accepted trial is
suppressed. This is an empirical witness of arithmetic sensitivity for the
tested corrections, not proof of global stationarity or a forward-error
certificate. A precision stop is `stopped` with machine-readable reason
`precision_limited_raster_roundoff`; exact parameter rounding has its separate
reason `precision_limited_parameter_rounding`. Strict convergence and
rank-deficient observable stationarity retain `converged` with distinct rank
reason codes. An independent geometric recovery gate remains necessary.

For fixed retained block factors, let C stack B_i^+ A_i, let beta be the
largest retained local inverse singular value, and let s be the smallest
retained shared singular value. The idealized equilibrated residual-to-step
gain is at most beta + sqrt(1+||C||_F^2)/s (omit absent rank terms): solve the
projected shared problem, apply local pseudoinverses, then orthogonally remove
the coupled null. Multiplying by max(D) converts this to a conditional native
gain. The stored-factor estimates and their products with eta are recorded;
these are not total parameter-recovery error bounds. In particular, scientific
rank and solver rank do not change with evaluation resolution.

The actual native path accumulates template and identity/expression bases,
constructs hierarchical joint transforms, performs weighted skinning, gathers
sparse triangle vertices and barycentrically combines them. The camera applies
its axis conversion and rotation/translation, divides by depth, scales by focal
length, adds its principal point, subtracts the observed pixel, normalizes and
weights the residual before accumulating squares. The synthetic full-mesh
oracle and sparse fitting paths use different tensor shapes and contractions;
rounding at any of these operations can differ. The exact AD uses the same
mathematical residual as LM, not an AD of the rounding map. QR compression
preserves the least-squares objective in exact arithmetic, not necessarily bit
for bit. A rigorous end-to-end error bound would need the actual contraction
and transcendental implementation errors, input uncertainty, depth bounds,
and AD/QR error bounds on both supported devices. Those are not established
here. The diagnostic deliberately measures only the final two raster operations.

Native study run/resume with `--native-archive` packages finalized evidence on
success, numerical failure and interruption. Archive integrity is checked;
the scientific exit code is recorded separately in the manifest and is not
replaced by archive success. An empty study cannot be packaged.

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
Joint scope reports the prior diagonal and the spectrum of data plus prior
rows separately. It uses the data spectrum's reference scale when positive
and measures prior sensitivity on the data null space and weakest retained
direction at 1e-8. The observation-only spectrum and its cutoffs remain the
source of image-based rank and error decomposition.
In rank-aware runs, the explicitly selected joint diagnostic includes the
equilibrated data spectrum and divides the error coordinates by D before
projecting in that metric. The per-stage convergence factors additionally
account for the active bound mask. A stationary fit can have unresolved
anatomy wherever the data have a numerical null space.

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
The report and package actions read saved outputs. Native study packaging
requires a new .tar.gz path. It verifies the TAR entries, gzip integrity and
SHA256SUMS before publishing. Result archives omit model weights. Runs use
explicit destinations.

Experiment F is a configured study. Use a JSON object with one
experiment_f field containing matrix (pilot or full), identity_weight and
expression_weight. Supply seed 42 for the pilot or seeds 42, 43 and 44 for
the full matrix. The pilot exercises complete Oracle620 with known perspective
cameras and physically visible Facepoints620 with estimated perspective
cameras. The full matrix crosses all three dense representations, both
visibility protocols, both perspective camera modes and all three seeds.
Each condition uses three observations and declares these four cells.

| Cell | Native coefficient L2 | Anatomical constraints | Execution |
| --- | --- | --- | --- |
| F00 | Disabled | Disabled | Supported |
| F10 | Explicit strengths | Disabled | Supported |
| F01 | Disabled | Requested | Blocked by missing official resources |
| F11 | Explicit strengths | Requested | Blocked by missing official resources |

The plan checks that both runnable cells have identical input hashes,
initialization and effective solver settings after accounting for the two
strengths. The report publishes geometry and coefficient deltas for
converged pairs and retains blocked and failed cells. The mandatory matrix
retains the original experiment identifiers and conditions. Its constrained
row records the missing authority. F uses the existing numerical generator,
whose sampling protocol makes no statement about human population
statistics or synthetic anatomical validity.

The paper cites [Wood et al., ECCV 2022 supplement §2](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136730162-supp.pdf)
for skin versus fixed eye spheres and dental hulls. The current public
GNM Head geometry and group release does not establish the collision-specific
vertex masks, posed reference geometry or valid-contact conventions for
that model. The report's tongue convex hull discussion lacks a reproducible
GNM fitting definition. Optimizer collision residuals and physical violation
metrics are unsupported for eye, dental, gum, oral and tongue contacts.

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
projection overlays with region reprojection summaries. The result includes
the anatomical validity status independent of reprojection. Explicit
--initialization-repetition seeds publish separate fit records and report
coefficient and neutral-mesh variability relative to the primary fit.
The authenticated
dataset does not provide native ground truth or measured physical visibility.
See the [Facepoints audit](facepoints.md) for the provider and correspondence
requirements.
