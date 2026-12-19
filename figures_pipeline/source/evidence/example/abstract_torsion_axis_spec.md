# Abstract Torsion Axis & Synthetic Example Specification (`example/`)

> **Data Licensing Note**: Raw THEMol 3D geometries (CC BY-NC 4.0) are **not** redistributed in this evidence bundle. Instead, this folder provides:
> 1. The exact graph-theoretic specification of the 0-based 4-atom torsion axis `(i, j, k, l)` and `split_rotor_sides` partition (`benchmark_70k/02_src_models_and_training/v2_3dlite/extract_3dlite_cache.py:L64-L100`).
> 2. A 100% synthetic textbook chiral example (`(2R)-butan-2-ol`, `synthetic_demo_molecule.json` + `synthetic_demo_schematic.svg`) demonstrating every atom role, rotor cut, and rigid-rotation step without redistributing any external dataset geometry.

## 1. Four-Atom Torsion Axis & Side Partition
- **Input indexing**: 0-based atom indices `(ti, tj, tk, tl)` corresponding to torsion path `i - j - k - l`, where `(j, k)` is the central rotatable bond.
- **Bond cut (`split_rotor_sides`)**:
  1. Remove undirected bond `(j, k)` from molecular adjacency list.
  2. Run BFS from `j` -> `j_side`. If `k in j_side` (bond lies inside a ring/macrocycle), return `split_valid = 0, side_a = [], side_b = []` (triggers exact 2D fallback in `GrappaGPS3DLite` and `GrappaGPS3DLiteQFHDynAmp`).
  3. Otherwise run BFS from `k` -> `k_side`.
  4. Define `Side-A = sorted(j_side \ {j})` and `Side-B = sorted(k_side \ {k})`. Excluding `j` and `k` ensures every cross-side pair `(a, b) in Side-A x Side-B` is a **1-4 or longer** non-bonded interaction whose interatomic distance varies with dihedral rotation around `(j, k)`.
- **Rodrigues rigid rotation (`rodrigues_rotate_batch`, L103-L122)**:
  - Measure initial dihedral `phi_0` from the single RDKit ETKDGv3 conformer (`rdMolTransforms.GetDihedralRad(conf, ti, tj, tk, tl)`).
  - For each target query angle `phi_m` (`m = 0..M-1`), rotate `Side-B` by `delta_m = phi_m - phi_0` around unit axis `u = (r_k - r_j) / ||r_k - r_j||` passing through `origin = r_j`.
  - Compute 19 strictly axis-reversal-invariant cross-side features (`Side-A <-> Side-B` symmetric: 6 soft steric repulsion/overlap, 2 inverse min-distance, 8 Gaussian RBF bins in `[1.5, 5.5] A`, 2 signed Gasteiger Coulomb rep/att, 1 smooth N/O/F H-bond proximity) + 19 per-molecule zero-gauge relative channels = 38 features.
- **Axis-reversal invariance `(i, j, k, l) <-> (l, k, j, i)`**:
  - Under reversal, `Side-A` and `Side-B` swap, `u -> -u`, `phi_0` is preserved (IUPAC dihedral is axis-reversal invariant), rotating `Side-A` by `delta_m` around `-u` produces the exact rigid-body equivalent relative distances to rotating `Side-B` by `delta_m` around `+u`, and every feature channel aggregates symmetrically over `Side-A x Side-B`.
