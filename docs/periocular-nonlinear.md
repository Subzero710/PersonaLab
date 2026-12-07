# Contraintes périoculaires non linéaires

Le mode empirique s’active avec `periocular_reference` et `periocular_reference_sha256` dans une configuration du SQP natif. Il exige l’actif GNM Head v3.0 authentifié, l’enveloppe dentaire d’origine, les domaines oculaires natifs et le calcul GNM en CUDA FP64. Le mode consomme toutes les observations Facepoints. La fonction objectif reste la somme des résidus de reprojection du fit d’origine. IPC Toolkit `1.5.0` opère sur CPU pour ses prédicats et la détection continue. Le maillage natif, les Jacobiennes et le SQP sont calculés en CUDA. [API IPC](https://ipctk.xyz/python-api/ccd.html) · [Licence MIT et version 1.5.0](https://github.com/ipc-sim/ipc-toolkit/tree/v1.5.0)

## Mode de contact strict sans référentiel empirique

Le mode explicite `--periocular-contact-only` (configuration `periocular_contact_only: true`)
active les contrôles peau/globe, les vérifications de validité des triangles cutanés et
des coques oculaires déjà présentes dans `ContactDomain`, la restauration et la CCD
existantes, sans aucune exception de pénétration. Il est incompatible avec
`--periocular-reference` et `--periocular-reference-sha256`. Il n'existe aucun basculement
automatique vers ce mode quand une référence est absente, invalide ou inaccessible.

Ce mode ne contraint pas les étirements ni les dièdres sur une enveloppe physiologique.
L'audit indépendant continue à les mesurer et indique `shape_bounds_enforced: false`.
Les rapports distinguent le mode `strict_contact` du mode `empirical_reference`. Le
champ `feasible_for_enabled_constraints` désigne la faisabilité des contraintes
effectivement activées ; `feasible_for_reviewed_constraints` vaut `null` en mode strict
sans référence. Ce n'est pas une validation anatomique intégrale, ni une certification
d'absence d'auto-intersections de toute la peau. Les contraintes dentaires et oculaires
restent obligatoires et inchangées.

Pour reprendre le checkpoint historique 320 en mode contact strict, reprendre la
commande `sqp_continue` ci-dessous et remplacer **les deux** options de référence
périoculaire par `--periocular-contact-only`, en conservant tous les fichiers, empreintes,
options CUDA et `--seed-*` existants. Pour l'audit indépendant, remplacer
`--reference "$REFERENCE" --reference-sha256 "$REFERENCE_SHA"` par
`--periocular-contact-only`. Utiliser un nouveau dossier de sortie. Le changement de
mode n'est pas autorisé pour la reprise normale d'un checkpoint déjà périoculaire.

Un test CUDA de contact strict est disponible avec `PERSONALAB_GNM_MODEL_FILE` seul.
Le test CUDA du mode empirique conserve ses trois entrées obligatoires.

## Définition des inégalités

| Propriété | Référence et calcul |
| --- | --- |
| Morphologie neutre | Gradient de déformation $F$ dans le plan orthonormé du triangle homologue du gabarit. Enveloppe mesurée en recalant le groupe neutre de la population sur ces mêmes identifiants. |
| Déformation articulée | Même calcul sur le maillage natif posé en prenant le neutre de l’identité courante comme domaine matériel. Les dérivées passent par les deux maillages. |
| Étirement | $F^\top F-L^2I\succeq 0$ et $U^2I-F^\top F\succeq 0$. La séparation du QP diagonalise les matrices linéarisées, puis différencie uniquement les formes quadratiques des directions bloquantes. La vérification exacte diagonalise les matrices de tous les triangles. Aux valeurs propres répétées, les directions actives servent au QP et les multiplicateurs de branche sont signalés à la certification. |
| Courbure | Charnières orientées par l’arête native et ses deux faces. Écart de dièdre signé mesuré avec `atan2`. Le QP emploie le cosinus de l’écart à l’arc de référence, ce qui traverse la coupure de phase. Les faces dégénérées et les orientations incohérentes produisent un échec explicite. |
| Contacts | Surface cutanée triangulée complète et deux composantes externes fermées. Le BVH considère chaque paire qui se recouvre dans l’espace balayé. Les identifiants enregistrent l’œil, la vue et les sommets, arêtes ou faces natifs. |
| Non-pénétration | Les intersections IPC, le support signé de faces et le nombre d’enroulement distinguent traversées et inclusions. Les témoins sommet–face, arête–arête et supports de faces alimentent les corrections. Le bord d’un contact peut être tangent. Toute exception est limitée aux indices et à la convention de profondeur du dossier revu. |

Le modèle articule réellement les points interrogés par les primitives de détection continue d’IPC. Pour un point de vitesse bornée par $V$, son écart à la corde sur un intervalle de durée $h$ est borné par $Vh/2$. Les bornes de vitesse proviennent des dérivées en identité, expression, rotation, correctifs de pose et transformations de la chaîne articulaire. La preuve par support orienté admet notamment le glissement avec un plan séparateur commun et un mouvement affine. Une trajectoire courbe proche d’une tangence peut rester indécidable avec les bornes actuelles. L’échec de la preuve rejette le pas. La restauration vérifie les nouvelles collisions sur le trajet et surveille les contacts traversants présents au départ avec une borne de support qui préserve ou améliore leur marge de départ.

Dans l’ensemble actif, un contact à support non unique ou une valeur propre répétée avec multiplicateur non nul laisse la certification KKT au statut de branche. Le rapport distingue stationnarité, complémentarité, signe dual, faisabilité exacte et conventions de contact. L’audit recalcule les dix maillages à partir des coefficients et compare le BVH à toutes les paires de boîtes qui se recouvrent.

## Qualifier une référence

Le générateur consomme un manifeste de revue et des acquisitions recalées sur des **homologies revues à la résolution de mesure**. Chaque visage doit fournir les coordonnées GNM correspondantes pour toutes les faces et charnières évaluées de l’œil concerné. Mesurer l’incertitude de capture, d’annotation et de recalage. Identifier les ambiguïtés de topologie, les membranes, les régions occluses et les surfaces de substitution dans les preuves associées. Noter le motif et la preuve de chaque exclusion de frame ou de surface. Une frame manquante est documentée et reste absente. Les séparations calibration/validation s’appliquent aux sujets, aux deux yeux et aux deux phases. Une observation de validation incompatible avec l’enveloppe fait échouer le générateur.

| Source | Données et action de qualification |
| --- | --- |
| Detailed Eye Region Capture and Animation, 2022 | L’étude capture 36 poses sur la région gauche et utilise un recalage sur un morceau de topologie ICT-FaceKit. Contacter les auteurs pour les scans, alignements et incertitudes de recalage pertinents. Le globe générique est ajusté pour compléter l’image de la zone. [Publication](https://doi.org/10.1111/cgf.14642) |
| Eyelashes Dataset, InterDigital | La description de la diffusion concerne le neutre gauche de 56 sujets. L’accès exige de fournir l’usage prévu au détenteur et la licence d’évaluation encadre l’usage et la redistribution. Demander précisément les séquences 2022 et l’autorisation requise si elles sont nécessaires. [Données et licence](https://www.interdigital.com/data_sets/eyelashes-dataset) |
| High-Quality Capture of Eyes | La publication décrit des reconstructions des surfaces visibles de la sclère, de la cornée et de l’iris. La diffusion vise la recherche savante sous ses conditions de redistribution. Les acquisitions publiées permettent d’étudier le globe visible. Une qualification peau–globe exige de conserver les deux interfaces observées et leurs incertitudes dans le même référentiel. [Publication et diffusion](https://studios.disneyresearch.com/2014/11/19/high-quality-capture-of-eyes/) |
| Detailed Spatio-Temporal Reconstruction of Eyelids | La publication décrit des séquences d’ouverture et de fermeture avec replis et auto-occlusions. La page ETH propose article et vidéo. Demander aux auteurs l’accès et la licence des séquences géométriques correspondantes. [Publication](https://cgl.ethz.ch/publications/papers/paperber15a.php) |
| Ava-256 | Maillages enregistrés et code de téléchargement disponibles selon les conditions Ava-256. L’archive qualifiée du projet est nécessaire pour réexaminer ses captures, les frames manquantes et l’alignement des identités. Les extrema fournis dans le dossier ne peuvent être utilisés directement comme bornes. [Données et licence](https://github.com/facebookresearch/ava-256) |
| Facepoints 1.0.0 | Les fichiers `points_ava.npz` et `points_gnm.json` fournissent des homologies ponctuelles. `labels.py` identifie certains triangles qui pontent les yeux et la bouche par une règle de proximité et de longueurs UV, puis les retire du calcul de visibilité. Traiter ces triangles comme des candidats à contrôler sur les maillages et vérifier la couverture de leur annotation. Le code est sous Apache-2.0 et les fichiers de correspondance sous CC BY-NC 4.0. [Version](https://huggingface.co/myned-ai/facepoints/commit/88607d8400e2fce5d429dd0bf8e5db9404f852b7) |

Les preuves doivent documenter séparément les recouvrements natifs de construction GNM, les contacts de bord et les pénétrations interdites. Deux champs d’exception sont possibles pour chaque côté. `crossings` contient des couples exacts `skin_face`, `globe_face`, le champ obligatoire `metric: sat_support_overlap_v1` et un `maximum_support_overlap_m` strictement positif, mesuré et justifié. La mesure est `max(0, -g)` où `g` est le plus grand écart signé de support sur les axes SAT des deux triangles (normales et produits vectoriels des arêtes). C’est une mesure de recouvrement local, pas une profondeur d’inclusion dans un globe ni une limite anatomique universelle. `interior` contient un `skin_vertex` et un `maximum_depth_m` mesuré. Chaque entrée porte `anatomical_reason` et `evidence_sha256`. Une ancienne exception binaire est rejetée. Un groupe de sommets entier n’est jamais une exception. Les indices sont à base zéro.

Les couples revus ne sont plus ignorés par la CCD : leur recouvrement est borné au moyen d’un certificat continu de support. Pour des triangles qui se recouvrent, le meilleur support SAT domine le support suivant une direction fixe quelconque (distance à la frontière du polytope différence de Minkowski). Pour un déplacement affine, le minimum de la marge sur l’intervalle est borné par les marges aux extrémités. Pour un déplacement courbe, la borne de vitesse permet une subdivision certifiée. Les sommets de peau de ces couples, les sommets associés à une exception d’inclusion et les sommets initialement intérieurs sont également contrôlés sur la trajectoire, par la distance signée à la coque complète. La borne relative de vitesse est la somme des vitesses du sommet et de la coque, ou la vitesse relative exacte maximale des sommets de la coque en mouvement affine. Les cônes de Lipschitz majorent la profondeur sur chaque sous-intervalle ; une preuve affine par un point matériel convexe de la coque est aussi admissible. La restauration n’autorise pas d’aggravation au-delà du recouvrement ou de la profondeur initiale non conforme, à la tolérance numérique près. Une preuve indécidable rejette le pas, sans élargir les limites. Ces certificats sont conditionnés à la validité de la trajectoire native et de la borne de vitesse ; ils ne constituent pas une certification générale de l’absence d’auto-intersections du globe à tous les instants.

Le manifeste JSON du générateur respecte ce contrat.

| Champ | Contenu |
| --- | --- |
| `schema_version`, `reviewer`, `homologation_protocol`, `uncertainty_protocol` | Version 1 et méthode de revue qui identifie les correspondances, limites et incertitudes. |
| `evidence[]` | `path` relatif au manifeste, `sha256`, `source`, `license`, `kind`, `description`. |
| `samples[]` | `path`, `sha256`, `subject`, `side`, `frame`, `phase` neutre `neutral` ou articulé `posed`, `split` `calibration` ou `validation`, `protocol`, `mapping_sha256`, `source_sha256`. Le champ `neutral_frame` est obligatoire pour `posed`. |
| Fichier NPZ de chaque sample | `vertices_m` FP64 (V\times3), `uncertainty_m` FP64 (V), `qualified_vertices` booléen (V), `qualified_faces` booléen (F). Les tableaux sont indexés dans la topologie GNM authentifiée. Les incertitudes sont des rayons euclidiens supérieurs, pas des écarts-types. |
| `exclusions[]` | `frame`, `side`, `reason`, `evidence_sha256`. |
| `contact` | `reviewer`, `protocol`, `evidence_sha256`, `boundary: nonpenetration_with_tangency`, `by_side.left` et `by_side.right`, chacune avec `crossings` et `interior`. |

```bash
python -m persona_lab.periocular.reference \
  --model-file "$MODEL" --review "$REVIEW" --review-sha256 "$REVIEW_SHA" \
  --output "$REFERENCE"
sha256sum "$REFERENCE"
```

## Exécuter sur le protocole à neuf vues

Les noms utilisés ci-dessous désignent des fichiers existants. `ORIGINAL_FIT` est le fit SQP oculaire à partir duquel le checkpoint 320 a été produit. `AUDIT` contient le manifeste et les observations Facepoints d’origine. `IMAGES` est le ZIP d’images correspondant, `MAPPING` les correspondances validées et `RELEASE` la version Facepoints correspondante. `DENTAL` doit avoir l’empreinte enregistrée dans le fit d’origine. La reprise vérifie ces preuves et reconstruit l’objectif avant tout mouvement.

```bash
docker compose build personalab-cuda

docker compose --profile cuda run --rm personalab-cuda \
  python -m pytest -q tests/test_periocular_nonlinear_geometry.py \
  tests/test_periocular_nonlinear_sqp.py tests/test_dental_constraints.py \
  tests/test_sqp_boundaries.py tests/test_sqp_checkpoint.py

docker compose --profile cuda run --rm personalab-cuda \
  python -m persona_lab.fitting.sqp_continue \
  --fit "$ORIGINAL_FIT" --model-file "$MODEL" --audit "$AUDIT" \
  --images "$IMAGES" --correspondences "$MAPPING" --release "$RELEASE" \
  --dental-envelope "$DENTAL" --periocular-reference "$REFERENCE" \
  --periocular-reference-sha256 "$REFERENCE_SHA" --restoration-iterations 60 \
  --seed-checkpoint "$CHECKPOINT_320" --seed-sha256 "$CHECKPOINT_320_SHA" \
  --device cuda:0 --iterations 300 --output "$OUTPUT"
```

Pour reprendre une exécution de ce correctif, remplacer les deux arguments `--seed-*` par `--resume-checkpoint` et `--resume-sha256` en utilisant un checkpoint et son empreinte du même contexte. L’argument de sortie désigne alors un nouveau dossier. La restauration écrit ses checkpoints sous `restoration/`. Les pas de reprojection écrivent leurs checkpoints et linéarisations sous `checkpoints/` et `linearizations/`. Le fichier `continuation.json` contient les diagnostics d’acceptation, les familles actives, les durées, la mémoire CUDA, la RMS et le statut du solveur. Un état réalisable dont le KKT reste incomplet est marqué par un code retour d’échec en qualification.

Pour exécuter le test CUDA natif dans la suite, transmettre explicitement `PERSONALAB_GNM_MODEL_FILE`, `PERSONALAB_PERIOCULAR_REFERENCE` et `PERSONALAB_PERIOCULAR_REFERENCE_SHA256` au conteneur. Le test exige la disponibilité du GPU si ces entrées sont présentes.

```bash
docker compose --profile cuda run --rm personalab-cuda \
  python -m persona_lab.fitting.periocular_audit \
  --model-file "$MODEL" --native-state "$OUTPUT/final-native.npz" \
  --native-sha256 "$FINAL_NATIVE_SHA" --observations "$OUTPUT/observation-ids.json" \
  --observations-sha256 "$OBSERVATIONS_SHA" --dental-envelope "$DENTAL" \
  --dental-sha256 "$DENTAL_SHA" --reference "$REFERENCE" \
  --reference-sha256 "$REFERENCE_SHA" --device cuda:0 --output "$OUTPUT/final-audit.json"
```

Les maillages `neutral.obj` et `posed-01.obj` à `posed-09.obj` sont des exports en mètres. `posed-meshes.json` les associe aux identifiants sources. `final-kkt.json` indique le statut des multiplicateurs au dernier itéré. Rapport des résultats réussi lorsque les deux commandes de qualification retournent zéro, les 5 580 observations sont présentes, et l’audit exact valide l’ensemble des contraintes revues. La portée du résultat reste celle de l’enveloppe empirique et de son protocole.

### GPU epigraph restoration

The initial infeasible state is restored by one sparse linear program per
origin and working-set update. All native dental and ocular rows remain
hard; each existing nonlinear witness satisfies `s + J*d + t >= 0`,
with `0 <= t <= max(-s, 0)`. Additional hard contact rows protect unique
interior closest-face depth branches and newly separated contacts.
A frozen SAT witness is not itself a physical depth; tied closest-face
branches are not treated as a conjunction of no-worsening inequalities.

`cuopt-cu12==26.8.0` is installed in `/opt/cuopt` only for the CUDA image,
isolating the CUDA 12.9 userspace from PyTorch cu128. The sparse matrix is
assembled in FP64 on CUDA; it is transferred once through a temporary
host file to an isolated PDLP GPU process. PDLP double precision is explicit,
CPU simplex, presolve, and crossover are not selected. There is no CPU
solver fallback. The zero step with the initial epigraph debt is supplied as a known feasible starting point. Solver status is not an exact infeasibility certificate.

The old QR-metric minimum-displacement tie-break is not retained in
restoration: this LP minimizes the worst linearized violation only.
The SQP used after restoration is unchanged. All original exact dental,
ocular, endpoint, non-aggravation and continuous contact checks must pass
before a step is committed. A solver time/iteration limit only supplies
a candidate if it passes the independent linear verification and strictly
improves the linearized merit. The GPU LP time budget is 300 seconds;
non-improvement, a failed certificate or missing GPU solver is explicit.
An optional `PERSONALAB_RESTORATION_LP_EXPORT` directory receives the
actual sparse problems as unique NPZ files for offline qualification.
