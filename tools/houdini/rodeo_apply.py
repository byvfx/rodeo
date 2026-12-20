# RODEO: drive packed primitives from an exported rollout (.npz), matched by `name`.
#
# Use: Python SOP whose input is packed geometry (one packed primitive per piece, with a `name`
# primitive or point attribute). Paste this file into the Python Code parameter and add a String
# spare parameter `npz`. Optional Integer spare parameter `frame_offset` (default 1: Houdini frame 1
# shows stored frame 0). Set the scene FPS to the file's `fps` (printed in the node info below).
#
# Convention (see rodeo/io/export.py): the file stores x = p + A (x_rest - com_rest) with column
# vectors. Houdini packed primitives use row vectors, x = P + (x_rest - pivot) * M, so
#     M = transpose(A),   P = p + A (pivot - com_rest),   pivot = the packed point's rest position.
# The input must be the un-transformed rest pose (straight from Assemble/Pack).
import os

import numpy as np

node = hou.pwd()
geo = node.geometry()

_cache = hou.session.__dict__.setdefault("_rodeo_npz", {})
path = node.evalParm("npz")
if not os.path.isfile(path):
    raise hou.NodeWarning("not solved yet: no rollout at %s" % (path or "(no path)"))       # shows the rest pose
key = (path, os.stat(path).st_mtime_ns)          # solving again writes the same path
if key not in _cache:
    with np.load(path, allow_pickle=False) as stored:         # closed again, so that it can be replaced on Windows
        loaded = {k: stored[k] for k in stored.files}
    _cache.clear()
    _cache[key] = loaded
data = _cache[key]

offset_parm = node.parm("frame_offset")
offset = offset_parm.eval() if offset_parm is not None else 1
frame = int(round(hou.frame())) - offset
frame = max(0, min(frame, len(data["p"]) - 1))

index = {str(n): i for i, n in enumerate(data["names"])}
A_all, p_all, com = data["A"][frame], data["p"][frame], data["com_rest"]

prim_name = geo.findPrimAttrib("name")
point_name = geo.findPointAttrib("name")
missing = 0
for prim in geo.prims():
    if not isinstance(prim, hou.PackedPrim):
        continue
    point = prim.vertex(0).point()
    name = prim.attribValue(prim_name) if prim_name is not None else ""
    if not name and point_name is not None:      # Assemble names the packed points, Pack by name the primitives
        name = point.attribValue(point_name)
    b = index.get(name)
    if b is None:
        missing += 1
        continue
    A = A_all[b]
    # The input is the rest pose (identity packed transform), so the packed point sits at the world-space
    # rest position of the pivot whatever the `pivot` intrinsic is.
    pivot = np.array(point.position())
    P = p_all[b] + A @ (pivot - com[b])
    # Row-vector convention: M = A^T, written row by row. (PackedPrim.setTransform takes a Matrix4 and
    # is not used here; the intrinsic is the 3x3 itself.)
    prim.setIntrinsicValue("transform", [float(v) for v in A.T.ravel()])
    point.setPosition(hou.Vector3(*map(float, P)))
if missing:
    raise hou.NodeWarning("%d packed primitives have no matching name in %s" % (missing, path))
