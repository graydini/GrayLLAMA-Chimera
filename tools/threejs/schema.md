# Three.js system-one reaction: scene schema (v2)

Fixed compact description predicted in one pass from the backbone hidden state.
The same layout is used by:

- `tools/threejs/dump_code_primitives.py` (execute each dataset three.js page in headless Chrome and dump exact primitives)
- `tools/threejs/extract_scenes.py` (ground truth targets, schema v2)
- `tools/threejs/train_head.py` (head targets / normalization / metrics)
- `tools/threejs/render_scene.py` (decode to three.js HTML + render)
- `GrayLLAMA-Chimera/tools/threejs/scene_head.cpp` (native head in GrayLLAMA-Chimera, router `/generate` task `threejs_scene`)

## Per object slot (N_OBJECTS = 12)

| field | count | type | source / meaning |
|---|---|---|---|
| present | 1 | binary | slot occupied |
| type | 8 | class | `box, cylinder, cone, sphere, torus, polyhedron, flat, other` |
| position | 3 | float | world bbox centre in canonical asset frame |
| size | 3 | float | world bbox extents in canonical asset frame |
| rotation | 3 | float | three.js Euler `XYZ` rad from world matrix (0 for aggregated parts) |
| color | 3 | float | material colour in sRGB 0..1 |
| metalness | 1 | float | material metalness 0..1 |
| roughness | 1 | float | material roughness 0..1 |

`OBJ_DIM = 1 + 8 + 14 = 23`.

### Shape classes (classified, never regressed)

Shape comes from the three.js geometry constructor in the executed page
(`geometry.type`), not from a loose geometric fit:

| class | three.js geometry types |
|---|---|
| box | `BoxGeometry`, `RoundedBoxGeometry` |
| cylinder | `CylinderGeometry` |
| cone | `ConeGeometry` |
| sphere | `SphereGeometry` |
| torus | `TorusGeometry` |
| polyhedron | `IcosahedronGeometry`, `OctahedronGeometry`, `DodecahedronGeometry`, `TetrahedronGeometry`, `PolyhedronGeometry` |
| flat | `PlaneGeometry`, `CircleGeometry`, `RingGeometry`, `ShapeGeometry` |
| other | `ExtrudeGeometry`, `TubeGeometry`, `LatheGeometry`, `CapsuleGeometry`, `BufferGeometry`, `ConvexGeometry` |

### Canonical frame

The asset AABB (over all code primitives, using rotated world boxes) defines a
canonical frame: x/z centred on the AABB, base at y = 0, largest AABB dimension
scaled to 1. Positions, sizes, camera target and camera distance are stored in
this frame. This removes global scale/translation variance; the renderer and
reference preview are scale/translation invariant to it.

### Which 12 parts are kept

The live scene root passed to `GLTFExporter.parse/parseAsync` contains on
average ~116 meshes (median ~96, max ~674). To keep the slots on the parts that
matter:

1. Repeated identical primitives (`>= 3` copies with the same shape, geometry
   parameters, colour and material) are merged into one part with their union
   AABB. This collapses loops of planks, leaves, cobbles, rivets, etc. into one
   structural part instead of filling the schema with copies. Pairs (count 2)
   are kept as two parts.
2. The 12 largest remaining parts by AABB volume are selected.
3. Selected parts are sorted **top-to-bottom by world y centre** (ties by x, z).
   Slot index is therefore an explicit canonical part rank: slot 0 is the
   highest part, the next slot the next one down, etc. The learned query for
   each slot index has a stable spatial role (e.g. top parts are hat/roof/head
   in most assets, lower parts are torso/base/legs). Empty slots are at the end
   with present = 0.

Validation v2 slot shape counts: box 1630, cylinder 1313, cone 75, sphere 225,
torus 285, polyhedron 505, flat 28, other 786 (4847 filled slots over 417
examples; 2375 of the kept slots are merged repeated-part groups).

## Scene fields (21)

| field | count | meaning |
|---|---|---|
| background | 3 | sRGB 0..1 |
| camera azimuth, elevation, distance, fov | 4 | rad, rad, canonical units, deg |
| camera target | 3 | canonical asset frame |
| directional light direction | 3 | unit vector of main light position |
| directional light color | 3 | sRGB 0..1 |
| directional light intensity | 1 | |
| ambient light color | 3 | sRGB 0..1 |
| ambient light intensity | 1 | |

`SCENE_DIM = 21`, `TARGET_DIM = 12 * 23 + 21 = 297`.

## What changed from v1

- **Targets from executed three.js code, not only GLB mesh fits.**
  `dump_code_primitives.py` runs each dataset page in headless Chrome with the
  real three@0.160.0 module (local copy; `WebGLRenderer`/`PMREMGenerator`
  stubbed so no GPU is needed), traverses the same asset root passed to
  `GLTFExporter`, and records exact geometry type + numeric parameters, world
  transform and material. Validation: 415/417 pages dumped; 2 fall back to GLB
  with a corrected geometric classifier (cylinders/cones handled before torus;
  torus rejects two-level cylinders; polyhedra separated from smooth spheres
  using normals). Train+validation failures are handled the same way and
  counted in `scenes.meta.json`.
- **Shape classes fixed.** v1 had 6 classes and mapped cylinders/polyhedra to
  sphere or torus (torus over-triggered on cylinders/rings). v2 uses 8 classes
  from the constructor. Shape is a classification target (cross entropy).
- **Part selection fixed.** v1 kept the 12 largest GLB primitives, so repeated
  loop primitives crowded out other components. v2 aggregates repeated code
  primitives (>=3) into union-AABB parts before taking the top 12.
- **Slot order fixed.** v1 sorted by descending volume (arbitrary spatial
  order). v2 sorts top-to-bottom by y centre; slot index is a canonical part
  rank, giving the head an explicit slot encoding instead of a permutation
  problem.
- **Frame normalization added.** v1 stored raw world coordinates (assets varied
  in position and scale). v2 stores canonical frame coordinates (x/z centred,
  base y=0, max dim=1) for parts and camera target/distance.
- **Scene fields exact from the live page graph** where available (camera,
  main directional/ambient or hemisphere light, background); camera look-at
  target still comes from code regexes (`controls.target`, `camera.lookAt`)
  because the page uses OrbitControls; fallback defaults apply only if absent.
- **Schema vector size** changed from 273 (12 x 21 + 21) to 297 (12 x 23 + 21).
- **Head changed** from a pooled MLP with one regression vector to a
  cross-attention slot decoder with 13 learned queries (12 slots + 1 global),
  fixed random token projection (stored in the GGUF), and separate per-field
  classification/regression heads (presence, shape class, pos, size, rot, color,
  metal, rough, and each scene field). Continuous loss is SmoothL1 on
  train-standardized fields; shape is cross entropy. See `train_head.py`.

## Exact vs approximate

- Exact: mesh geometry constructor type/params, world transforms, material
  colour/metal/roughness, part aggregation math, canonical frame, selected
  parts, slot ordering, background/camera fov/camera position/light
  colour/intensity from the live page dump.
- Approximate: camera target (code regex); only one directional + one
  ambient/hemisphere light are kept (extra fill/point/rim lights are dropped);
  geometry size uses local bbox extents times world scale and rotation as Euler;
  the 12-slot projection itself is lossy; merged repeated parts use the union
  AABB with zero rotation.
- Rendering approximation (`render_scene.py`): schema parts decode to simple
  three.js primitives (box, cylinder, cone, sphere scaled to size, icosahedron
  polyhedron, torus, plane, or box for other); one directional + one ambient
  light, no shadows, ACES tone mapping + sRGB output to approximate the dataset
  preview look. It is a schematic view of the predicted scene, not a match of
  the original page.


## Head architecture: from slot decoder to scene prototype memory

Schema v2 was first trained with a cross-attention slot decoder
(`train_head.py`: fixed random token projection, 12 object queries + 1 global
query, separate presence/shape/pos/size/rot/color/metal/rough/scene heads,
SmoothL1 + cross entropy, best checkpoint chosen on an internal 300-row tune
split).  Result on validation (`head-report-decoder.json`): shape accuracy
0.436, pos MAE 0.080, color MAE 0.219, camera azimuth MAE 7.4 deg, camera
distance relative MAE 0.692, background MAE 0.166; but the renders were still
pale vertical stacks that barely depended on the prompt.  The cause is in the
hidden state: linear probes from mean-pooled hidden show the asset domain is
93% decodable, while per-slot shape (12%) is below the per-slot majority
baseline (35.7%), per-slot colour regression is worse than the median baseline
(0.269 vs 0.230 MAE), and a mean-colour MLP probe only reaches 0.113 MAE vs
0.133 baseline.  Almost all part-level information is a conditional prior,
so any deterministic per-field regressor collapses toward the mean.

The deployed head is therefore a deterministic scene prototype memory
(`prototype_head.py`, GGUF mode 2; `scene_head.cpp`):

1. one backbone pass -> mean-pool the token hidden rows -> standardize with
   train-split mean/std;
2. learned linear domain classifier (40 domains, train split only) -> softmax
   probabilities;
3. frozen random 256-d projection of the standardized hidden -> unit vector;
4. score each training-split scene prototype by
   `cosine(projected_hidden, proto_emb) + dot(domain_probs, proto_dom)`;
5. decode the winning prototype's schema-v2 vector to scene fields.

Training prototypes with object/background colour contrast below 0.12 are
excluded (13 of 3501), because those schemas render blank white-on-white.
The remaining 3488 training-split prototypes are the memory; validation is
never used for fitting or selection.  This is one path, deterministic, no routing to
another model, no fallback generation, no per-prompt rules, no sampling.  It is
a non-parametric head (stored memory: 10.83 MiB GGUF), and it trades exact
per-field regression scores for coherent, category/palette-specific scenes.

Validation metrics (417 held-out prompts, slot-wise, present target slots):

| metric | slot decoder | prototype head |
|---|---|---|
| shape accuracy (present) | 0.436 | 0.357 |
| presence accuracy | 0.970 | 0.962 |
| position MAE (canonical units) | 0.080 | 0.115 |
| size MAE | 0.182 | 0.239 |
| rotation MAE (rad) | 0.084 | 0.140 |
| colour MAE | 0.219 | 0.284 |
| metalness MAE | 0.210 | 0.247 |
| roughness MAE | 0.170 | 0.215 |
| background MAE | 0.166 | 0.183 |
| camera azimuth MAE | 7.4 deg | 15.6 deg |
| camera elevation MAE | 0.068 | 0.089 |
| camera distance relative MAE | 0.692 | 0.732 |
| camera fov MAE | 2.42 deg | 2.84 deg |
| domain match of prototype | - | 0.933 |

The prototype head's regression metrics are slightly worse than the decoder's
mean-collapsed fields, but its renders have varied colours and recognizable
category-level forms (tree, delivery van, sword, airship, animal, chest,
guitar-like instrument) instead of identical pale columns.  It still picks a
same-domain neighbour rather than the exact unseen asset: e.g. bed -> stool,
minotaur -> werewolf, harp -> guitar, dragon -> bat, and one tree prompt
retrieved a white-on-white prototype.  The remaining gap is that prompt-only
hidden states do not encode instance-specific part layout/palette beyond the
asset domain; closing it needs a richer signal than a deterministic per-field
head over this hidden state (see report/README for next steps).
