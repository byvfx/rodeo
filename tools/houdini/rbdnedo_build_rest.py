# RBD-NeDO: build the rest geometry of an exported rollout.
#
# Use: put down a Python SOP (no input), paste this file into its Python Code parameter, add a
# String spare parameter named `npz` pointing at the exported .npz. Each piece gets a primitive
# `name` attribute. Follow with an Assemble SOP ("Create Packed Geometry" on, name attribute = name)
# or a Pack SOP with Name Attribute = name, then the rbdnedo_apply.py Python SOP.
import numpy as np

node = hou.pwd()
geo = node.geometry()
data = np.load(node.evalParm("npz"), allow_pickle=False)

pts = data["rest_points"]
faces = data["faces"]
names = [str(n) for n in data["names"]]
face_body = data["vertex_body"][faces[:, 0]]

geo.createPoints([hou.Vector3(*map(float, p)) for p in pts])
points = geo.points()
name_attrib = geo.addAttrib(hou.attribType.Prim, "name", "")
for tri, body in zip(faces, face_body):
    poly = geo.createPolygon()
    # Houdini polygons are wound clockwise seen from outside; the file stores counter-clockwise.
    for v in tri[::-1]:
        poly.addVertex(points[int(v)])
    poly.setAttribValue(name_attrib, names[int(body)])
