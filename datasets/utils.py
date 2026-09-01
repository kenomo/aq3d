import numpy as np
import open3d as o3d
from plyfile import PlyData
from pathlib import Path


def save_data(processed_filepath, sample, key, data):
    filepath = processed_filepath / f"{key}.npy"
    np.save(filepath, data)
    sample[f"filepath_{key}"] = str(Path(*filepath.parts[-3:]))
    return sample

def face_normal(vertex, face):
    v01 = vertex[face[:, 1]] - vertex[face[:, 0]]
    v02 = vertex[face[:, 2]] - vertex[face[:, 0]]
    vec = np.cross(v01, v02)
    length = np.sqrt(np.sum(vec**2, axis=1, keepdims=True)) + 1.0e-8
    nf = vec / length
    area = length * 0.5
    return nf, area

def vertex_normal(vertex, face):
    nf, area = face_normal(vertex, face)
    nf = nf * area

    nv = np.zeros_like(vertex)
    for i in range(face.shape[0]):
        nv[face[i]] += nf[i]

    length = np.sqrt(np.sum(nv**2, axis=1, keepdims=True)) + 1.0e-8
    nv = nv / length
    return nv

def load_ply_with_plydata(filepath):
    with open(filepath, "rb") as f:
        plydata = PlyData.read(f)
    data = plydata.elements[0].data
    coords = np.array([data["x"], data["y"], data["z"]], dtype=np.float32).T
    rgb = None
    labels = None
    if ({"red", "green", "blue"} - set(data.dtype.names)) == set():
        rgb = np.array([data["red"], data["green"], data["blue"]], dtype=np.float32).T / 255.0
    if "label" in data.dtype.names:
        labels = np.array(data["label"], dtype=np.int32)
    return coords, rgb, labels

def load_ply(filepath):
    mesh = o3d.io.read_triangle_mesh(str(filepath))
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles, dtype=np.uint32)
    
    if not mesh.has_vertex_normals():
        normals = vertex_normal(vertices, faces).astype(np.float32)
    else:
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)

    coords, rgb, labels = load_ply_with_plydata(filepath)
    if not np.allclose(coords, vertices):
        raise ValueError("Coordinates in PLY file do not match vertices in mesh.")

    return coords, faces, rgb, normals, labels