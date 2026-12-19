"""Map source topology and keep DFT targets separate from structural inputs."""
import csv
import hashlib
import json
import math
import re
import struct
import sys
import zlib
from collections import defaultdict

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolTransforms
from rdkit.Geometry import Point3D

from source import CONSTRAINT, FIELDS, UUID, digest, require

POINT = struct.Struct("<iddfB")  # constraint, degrees, raw energy, relative energy, mask
FINITE, ANGLE, VALID, RAW64, BOND_LENGTH = 1, 2, 4, 8, 16
FATAL = {"group_missing", "hdf_metadata_missing", "smiles_disagree", "torsion_disagrees",
         "mapping_failed", "nonisomeric_mapping_failed", "point_count_disagrees", "constraint_name",
         "coordinate_shape", "energy_not_float64", "coordinate_mapping_suspect", "bad_torsion", "torsion_off_graph"}
PT = Chem.GetPeriodicTable()


def pack(value):
    return zlib.compress(json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode(), 3)


def unpack(value):
    return json.loads(zlib.decompress(value))


def hash_text(value):
    return hashlib.sha256(value.encode()).digest()


def mapped(text):
    # Preserve explicit H and put atoms in Stage 7's map-minus-one source order.
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(text, parser)
    require(mol is not None, "cannot parse mapped SMILES")
    numbers = [a.GetAtomMapNum() for a in mol.GetAtoms()]
    require(sorted(numbers) == list(range(1, len(numbers)+1)), "atom maps are not bijective")
    return Chem.RenumberAtoms(mol, sorted(range(len(numbers)), key=numbers.__getitem__))


def bare(m):
    result = Chem.Mol(m)
    for atom in result.GetAtoms():
        atom.SetAtomMapNum(0)
    return result


def graph_ids(m, q):
    clean = bare(m)
    stereo = Chem.MolToSmiles(Chem.RemoveHs(clean), isomericSmiles=True)
    Chem.RemoveStereochemistry(clean)
    graph = Chem.MolToSmiles(Chem.RemoveHs(clean), isomericSmiles=True)
    axis = None
    if q is not None:
        marked = bare(m)
        for i in q[1:3]:
            marked.GetAtomWithIdx(i).SetAtomMapNum(1)
        axis = Chem.MolToSmiles(marked, isomericSmiles=True)
    return hash_text(graph), hash_text(stereo), hash_text(axis) if axis else None, graph


def skeleton(m):
    # Only use this conservative key against unresolved A2 graphs.
    z = [a.GetAtomicNum() for a in m.GetAtoms()]
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    return skeleton_from(z, edges)


def skeleton_from(z, edges):
    graph = Chem.RWMol()
    keep = {}
    for i, number in enumerate(z):
        if number != 1:
            atom = Chem.Atom(number)
            atom.SetNoImplicit(True)
            keep[i] = graph.AddAtom(atom)
    for i, j in edges:
        if i in keep and j in keep:
            graph.AddBond(keep[i], keep[j], Chem.BondType.SINGLE)
    return hash_text(Chem.MolToSmiles(graph))


def a2_inputs(db, root):
    # Restore the exact roster from the study DB, including row order used by A2Index.
    path = root / "THEMol_Torsion_Master/reference/a2_reference.json"
    require(digest(path) == "84e0875d518dea7e149a971fc9cc9f38c7fbc184698de63d1465372ceb47e63e", "reference digest differs")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    rows = frozen["rows"]
    for row in rows:
        for col in range(6, 10):
            if row[col] is not None:
                row[col] = bytes.fromhex(row[col])
    require(len(rows) == 1371 and sum(r[4] is not None for r in rows) == 406, "A2 roster coverage")
    with db:
        db.executemany("INSERT INTO a2_reference VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
        db.execute("INSERT INTO metadata VALUES ('a2_frozen_sources',?)", (frozen["metadata"],))


class A2Index:
    def __init__(self, db):
        self.graphs = defaultdict(list)
        self.possible = defaultdict(list)
        for number, graph, stereo, axis, skeleton_key in db.execute(
                "SELECT rowid,graph_key,stereo_key,axis_key,possible_key FROM a2_reference"):
            if graph:
                self.graphs[graph].append((number, stereo, axis))
            if skeleton_key:
                self.possible[skeleton_key].append(number)

    def hits(self, mol, graph, stereo, axis):
        exact = self.graphs.get(graph, ())
        possible = self.possible.get(skeleton(mol), ()) if self.possible else ()
        return {"graph": [r[0] for r in exact], "stereo": [r[0] for r in exact if r[1] == stereo],
                "axis": [r[0] for r in exact if axis and r[2] == axis], "possible": list(possible)}


def dihedrals(xyz):
    """Vectorized form of the Stage 7 signed coordinate dihedral."""
    a, b, c, d = xyz.transpose(1, 0, 2)
    axis = c-b
    norm = np.linalg.norm(axis, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        axis = axis/norm[:, None]
        left, right = a-b, d-c
        left -= np.sum(left*axis, axis=1)[:, None]*axis
        right -= np.sum(right*axis, axis=1)[:, None]*axis
        result = np.degrees(np.arctan2(np.sum(np.cross(axis, left)*right, axis=1),
                                       np.sum(left*right, axis=1)))
    good = (norm > 1e-12) & (np.linalg.norm(left, axis=1) > 1e-9) & (np.linalg.norm(right, axis=1) > 1e-9)
    return np.where(good & np.isfinite(result), (result+180) % 360-180, np.nan)


def circular_difference(a, b):
    return (a-b+180) % 360-180


def phase_metrics(angles):
    angles = np.asarray(angles)
    if not len(angles):
        return {}
    gap = np.diff(np.r_[np.sort(angles), np.min(angles)+360])
    phase = float(np.angle(np.exp(angles*(2j*np.pi/15)).mean(), deg=True)/24)
    error = float(np.max(np.abs((angles-phase+7.5) % 15-7.5)))
    return dict(phase_deg=phase, grid_error_deg=error, maximum_gap_deg=float(gap.max()),
                maximum_15_degree_gap_error=float(np.max(np.abs(gap-15))),
                duplicate_angle=bool(gap.min() < 0.1))


def extract(meta, record, frames, reference, check_angle=False):
    uid = meta["uuid"]
    require(UUID.fullmatch(uid), "invalid UUID")
    n_expected = int(meta["num_constraints"])
    flags = set()
    if not record:
        flags.add("group_missing")
    if any(k not in record for k in FIELDS+("atomic_numbers", "torsion_atom_indices")):
        flags.add("hdf_metadata_missing")
    if any(record.get(k) != meta[k] for k in FIELDS if k in record):
        flags.add("smiles_disagree")
    try:
        idx_q = json.loads(meta["torsion_indices"])
    except (TypeError, ValueError):
        idx_q = None
        flags.add("bad_torsion")
    hdf_q = record.get("torsion_atom_indices")
    if hdf_q is not None and idx_q != hdf_q:
        flags.add("torsion_disagrees")
    q = hdf_q if hdf_q is not None else idx_q
    z_raw = record.get("atomic_numbers")
    if not (isinstance(q,list) and len(q) == 4 and all(type(i) is int and i >= 0 for i in q) and len(set(q)) == 4):
        flags.add("bad_torsion")
        q = None
    if len(frames) != n_expected:
        flags.add("point_count_disagrees")
    info = dict(index_mapped_smiles={k: meta[k] for k in FIELDS},
                hdf_smiles_differences={k: record.get(k) for k in FIELDS if record.get(k) != meta[k]},
                index_torsion=idx_q, index_torsion_raw=meta["torsion_indices"],
                hdf_torsion=hdf_q, ordered_torsion=q, atomic_numbers=z_raw)
    graph = stereo = axis_id = ring = bond_order = None
    edges = []
    overlaps = None
    graph_mol = None
    try:
        mol = mapped(record.get(FIELDS[0], meta[FIELDS[0]]))
        atoms = list(mol.GetAtoms())
        zs = [a.GetAtomicNum() for a in atoms]
        require(z_raw is None or zs == z_raw, "atom order or atomic numbers disagree")
        require(q is None or max(q) < len(zs), "torsion index out of bounds")
        graph_mol = mol
        edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble(), int(b.GetStereo()),
                  [int(a) for a in b.GetStereoAtoms()], int(b.GetBondDir())) for b in mol.GetBonds()]
        info.update(atom_maps=[a.GetAtomMapNum() for a in atoms], parsed_atomic_numbers=zs,
                    formal_charges=[a.GetFormalCharge() for a in atoms], charge=Chem.GetFormalCharge(mol),
                    isotopes=[a.GetIsotope() for a in atoms], chiral_tags=[int(a.GetChiralTag()) for a in atoms],
                    radicals=[a.GetNumRadicalElectrons() for a in atoms], bonds=edges)
        other = mapped(record.get(FIELDS[1], meta[FIELDS[1]]))
        other_edges = {(*sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())), b.GetBondTypeAsDouble()) for b in other.GetBonds()}
        if ([a.GetAtomicNum() for a in other.GetAtoms()] != zs
                or [a.GetFormalCharge() for a in other.GetAtoms()] != info["formal_charges"]
                or [a.GetIsotope() for a in other.GetAtoms()] != info["isotopes"]
                or other_edges != {(*sorted(b[:2]), b[2]) for b in edges}):
            flags.add("nonisomeric_mapping_failed")
        if q is not None and all(mol.GetBondBetweenAtoms(a, b) is not None for a,b in zip(q,q[1:])):
            bond = mol.GetBondBetweenAtoms(q[1], q[2])
            ring, bond_order = bond.IsInRing(), bond.GetBondTypeAsDouble()
            info.update(central_bond=q[1:3], central_order=bond_order)
        else:
            flags.add("torsion_off_graph")
        graph, stereo, axis_id, info["protected_graph"] = graph_ids(mol, q if ring is not None else None)
        overlaps = reference.hits(mol, graph, stereo, axis_id)
    except (ValueError, RuntimeError, OverflowError) as exc:
        flags.add("mapping_failed")
        info["mapping_error"] = str(exc)
    if graph_mol is not None:
        info["unspecified_stereo"] = any(str(s.specified) == "Unspecified"
            for s in Chem.FindPotentialStereo(bare(graph_mol), flagPossible=True))
        info["fragments"] = len(Chem.GetMolFrags(graph_mol))
    if edges:
        e0, e1 = (np.asarray([b[i] for b in edges]) for i in (0, 1))
        radii = np.asarray([PT.GetRcovalent(z) for z in info["parsed_atomic_numbers"]])
        diameter = radii[e0]+radii[e1]

    ordered = []
    coords_at = []
    selected_xyz = []
    bond_ratios = []
    count_atoms = len(z_raw) if z_raw else len(info.get("parsed_atomic_numbers", []))
    for name, energy, coords in frames:
        match = CONSTRAINT.fullmatch(name)
        cid = int(match[1]) if match else -1
        if cid == -1:
            flags.add("constraint_name")
        mask = 0
        absolute = math.nan
        raw = np.asarray(energy)
        if raw.size == 1 and raw.dtype.kind in "fiu":
            absolute = float(raw.item())
            if raw.dtype.kind == "f" and raw.dtype.itemsize == 8:
                mask |= RAW64
        if not mask & RAW64:
            flags.add("energy_not_float64")
        if math.isfinite(absolute):
            mask |= FINITE
        else:
            flags.add("energy_missing_or_nonfinite")
        coords = np.asarray(coords)
        if q is not None and coords.shape == (count_atoms, 3) and coords.dtype.kind in "fiu" and max(q) < count_atoms:
            if np.isfinite(coords).all():
                coords_at.append(len(ordered))
                selected_xyz.append(coords[q].astype(np.float64, copy=False))
                if edges:
                    ratios = np.linalg.norm(coords[e0]-coords[e1], axis=1)/diameter
                    bond_ratios.extend(ratios.tolist())
                    if np.all((ratios >= .55) & (ratios <= 1.55)):
                        mask |= BOND_LENGTH
                    else:
                        flags.add("coordinate_mapping_suspect")
        elif coords.shape != (count_atoms, 3) or coords.dtype.kind not in "fiu":
            flags.add("coordinate_shape")
        ordered.append([cid, math.nan, absolute, math.nan, mask, name])
    if selected_xyz:
        angles = dihedrals(np.stack(selected_xyz))
        if check_angle:
            for angle, xyz in zip(angles, selected_xyz):
                if math.isfinite(angle):
                    conf = Chem.Conformer(4)
                    for i, row in enumerate(xyz):
                        conf.SetAtomPosition(i, Point3D(*row))
                    require(abs(circular_difference(angle, rdMolTransforms.GetDihedralDeg(conf, 0, 1, 2, 3))) < 1e-8,
                            "coordinate angle disagrees with RDKit")
        for at, angle in zip(coords_at, angles):
            if math.isfinite(angle):
                ordered[at][1] = float(angle)
                ordered[at][4] |= ANGLE
    finite = [p[2] for p in ordered if p[4] & FINITE]
    min_e = min(finite, default=math.nan)
    energy_valid = 0
    for p in ordered:
        if p[4] & FINITE:
            p[3] = float(np.float32(np.float64(p[2])-np.float64(min_e)))
        if p[4] & (FINITE | ANGLE | RAW64) == FINITE | ANGLE | RAW64 and p[0] >= 0 and math.isfinite(p[3]):
            p[4] |= VALID
            energy_valid += 1
    ordered.sort(key=lambda p: (p[0], p[5]))
    ids = [p[0] for p in ordered]
    if len(set(ids)) != len(ids):
        flags.add("duplicate_constraint_id")
    if any(not p[4] & ANGLE for p in ordered):
        flags.add("angle_missing_or_undefined")
    pm = phase_metrics([p[1] for p in ordered if p[4] & ANGLE])
    if pm.get("duplicate_angle"):
        flags.add("near_duplicate_angle")
    if n_expected < 24 or len(ordered) < 24:
        flags.add("fewer_than_24_points")
    complete = (n_expected == len(ordered) == energy_valid == len(set(ids)) == 24
                and not pm.get("duplicate_angle", True))
    phase_info = dict(pm, observed_missing_from_0_to_23=sorted(set(range(24))-set(ids)),
                      other_constraint_names={str(i): p[5] for i,p in enumerate(ordered)
                                              if p[5] != f"constraint {p[0]}"})
    if bond_ratios:
        phase_info["median_bond_length_ratio"] = float(np.median(bond_ratios))
    compatible = bool(complete and ring is False and bond_order == 1 and info.get("fragments") == 1
                      and not info.get("unspecified_stereo", True) and not flags.intersection(FATAL)
                      and pm["grid_error_deg"] <= 1 and pm["maximum_15_degree_gap_error"] <= 2)
    relation = "unknown"
    if overlaps is not None and not flags.intersection({"mapping_failed", "smiles_disagree",
                                                         "nonisomeric_mapping_failed", "group_missing"}):
        relation = "exact" if overlaps["graph"] else "possible" if overlaps["possible"] else "novel"
    raw_points = b"".join(POINT.pack(*p[:5]) for p in ordered)
    return ((uid, ring, graph, stereo, axis_id, relation, pack(info), pack(overlaps)),
            (n_expected, len(ordered), len(finite), energy_valid, complete, compatible,
             pack(sorted(flags)), pack(phase_info), zlib.compress(raw_points, 3)))
