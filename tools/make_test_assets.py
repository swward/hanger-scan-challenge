"""Generate STAND-IN test assets: a hangar approximating the published description
(80x72 m floor, 24 m eaves, 31 m ridge, catwalks, crane runways) and a rough
787-sized aircraft. Replace with the real hangar STL for the actual evaluation.

    python tools/make_test_assets.py          # writes assets/hangar_standin.stl, aircraft_standin.stl
"""
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix as rot, translation_matrix as tr

OUT = Path(__file__).resolve().parent.parent / "assets"


def box(ext, c):
    return trimesh.creation.box(extents=ext, transform=tr(c))


def gable(x, thick, y_half=36.5, z0=24.0, z1=31.0):
    """Triangular end-wall gable prism, thickness along x."""
    tri = np.array([[-y_half, z0], [y_half, z0], [0, z1]])
    v = [[x - thick / 2, y, z] for y, z in tri] + [[x + thick / 2, y, z] for y, z in tri]
    f = [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]]
    return trimesh.Trimesh(v, f, process=True)


def hangar():
    P = [box((81, 73, 0.5), (0, 0, -0.25))]                               # floor
    for sx in (-1, 1):
        P.append(box((0.5, 73, 24.5), (sx * 40.25, 0, 11.75)))             # end walls
        P.append(gable(sx * 40.25, 0.5))
    for sy in (-1, 1):
        P.append(box((81, 0.5, 24.5), (0, sy * 36.25, 11.75)))             # side walls
        ang = np.arctan2(7, 36.5)
        slab = trimesh.creation.box(extents=(81, np.hypot(36.5, 7) + 0.4, 0.5))
        slab.apply_transform(rot(-sy * ang, [1, 0, 0]))
        slab.apply_translation((0, sy * 18.25, 27.6))
        P.append(slab)                                                    # roof slabs
        for z in (6.0, 12.0):                                             # catwalk decks
            P.append(box((80, 1.5, 0.15), (0, sy * 35.25, z - 0.075)))
        P.append(box((80, 0.4, 0.9), (0, sy * 35.8, 19.55)))              # crane runway
    for sx in (-1, 1):
        for z in (6.0, 12.0):
            P.append(box((1.5, 69, 0.15), (sx * 39.25, 0, z - 0.075)))
    for x in (-13, -11):
        P.append(box((0.4, 71, 1.2), (x, 0, 19.4)))                       # crane bridge girders
    P.append(box((0.8, 0.8, 1.2), (-12, 6, 18.2)))                        # hook block
    return trimesh.util.concatenate(P)


def aircraft():
    P = [trimesh.creation.capsule(height=62, radius=3.0,
                                  transform=tr((0, 0, 4.5)) @ rot(np.pi / 2, [0, 1, 0]))]
    P.append(box((8, 60.1, 0.8), (2, 0, 3.0)))                            # wing
    P.append(box((4, 20, 0.5), (-30, 0, 6.0)))                            # h-stab
    P.append(box((7, 0.6, 10), (-29, 0, 12.0)))                           # fin (top at z=17)
    for y in (-11, 11):
        P.append(trimesh.creation.cylinder(radius=1.4, height=4.5,
                 transform=tr((4, y, 1.8)) @ rot(np.pi / 2, [0, 1, 0])))   # engines
    m = trimesh.util.concatenate(P)
    m.apply_translation((0, 0, -m.bounds[0][2]))                          # sit on floor
    return m


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    h, a = hangar(), aircraft()
    h.export(OUT / "hangar_standin.stl")
    a.export(OUT / "aircraft_standin.stl")
    print("hangar bounds", h.bounds.round(1).tolist())
    print("aircraft extents", a.extents.round(1).tolist())
