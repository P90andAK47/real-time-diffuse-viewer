import contextlib
import base64
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

import pyglet
from pyglet.gl import (
    GL_CULL_FACE,
    GL_DEPTH_TEST,
    GL_TRIANGLES,
    glClearColor,
    glDisable,
    glEnable,
)
from pyglet.graphics.shader import Shader, ShaderProgram
from pyglet.math import Mat4, Vec3


SUPPORTED_EXTENSIONS = {".gltf", ".glb"}
TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}
COMPONENT_TYPES = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}
VERTEX_SHADER = """#version 330 core
in vec3 position;
in vec3 normal;

uniform mat4 projection;
uniform mat4 view;
uniform mat4 model;

out vec3 vertex_normal;
out vec3 world_position;

void main()
{
    vec4 world = model * vec4(position, 1.0);
    world_position = world.xyz;
    vertex_normal = mat3(transpose(inverse(model))) * normal;
    gl_Position = projection * view * world;
}
"""
FRAGMENT_SHADER = """#version 330 core
in vec3 vertex_normal;
in vec3 world_position;

uniform vec3 base_color;
uniform vec3 light_direction;

out vec4 final_color;

void main()
{
    vec3 normal = normalize(vertex_normal);
    float diffuse = max(dot(normal, normalize(-light_direction)), 0.0);
    vec3 color = base_color * (0.28 + diffuse * 0.72);
    final_color = vec4(color, 1.0);
}
"""


@dataclass
class PrimitiveData:
    positions: list[float]
    normals: list[float] | None
    indices: list[int] | None
    mode: int

    @property
    def vertex_count(self):
        return len(self.positions) // 3


def find_gltf_files(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def choose_gltf_path(raw_path):
    path = Path(raw_path.strip().strip('"')).expanduser()

    if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
        return path

    if path.is_dir():
        gltf_files = find_gltf_files(path)
        if not gltf_files:
            print("No .gltf or .glb files found in that directory.")
            return None

        if len(gltf_files) == 1:
            return gltf_files[0]

        print("Found multiple model files:")
        for index, file_path in enumerate(gltf_files, start=1):
            print(f"{index}. {file_path.name}")

        selection = input("Choose a file number to open: ").strip()
        if not selection.isdigit():
            print("Please enter a valid number.")
            return None

        index = int(selection) - 1
        if 0 <= index < len(gltf_files):
            return gltf_files[index]

        print("Selection is out of range.")
        return None

    print("Enter a valid .gltf/.glb file path or a directory containing one.")
    return None


def make_default_normals(vertex_count):
    return [0.0, 1.0, 0.0] * vertex_count


def collect_positions(primitives):
    positions = []
    for primitive in primitives:
        positions.extend(primitive.positions)
    return positions


def calculate_center_and_scale(positions):
    if not positions:
        return Vec3(0.0, 0.0, 0.0), 1.0

    xs = positions[0::3]
    ys = positions[1::3]
    zs = positions[2::3]
    minimum = Vec3(min(xs), min(ys), min(zs))
    maximum = Vec3(max(xs), max(ys), max(zs))
    center = (minimum + maximum) * 0.5
    largest_dimension = max(maximum.x - minimum.x, maximum.y - minimum.y, maximum.z - minimum.z)
    scale = 2.0 / largest_dimension if largest_dimension else 1.0
    return center, scale


def read_glb(path):
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise ValueError("Invalid .glb header.")

    version, _total_length = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ValueError("Only glTF 2.0 files are supported.")

    offset = 12
    json_chunk = None
    binary_chunk = None
    while offset < len(data):
        chunk_length, chunk_type = struct.unpack_from("<I4s", data, offset)
        offset += 8
        chunk_data = data[offset:offset + chunk_length]
        offset += chunk_length

        if chunk_type == b"JSON":
            json_chunk = chunk_data
        elif chunk_type == b"BIN\x00":
            binary_chunk = chunk_data

    if json_chunk is None:
        raise ValueError("Missing .glb JSON chunk.")

    return json.loads(json_chunk.decode("utf-8")), binary_chunk


def read_gltf(path):
    return json.loads(path.read_text(encoding="utf-8")), None


def read_data_uri(uri):
    _header, encoded = uri.split(",", 1)
    return base64.b64decode(encoded)


def read_buffer(uri, model_path):
    if uri.startswith("data:"):
        return read_data_uri(uri)

    parsed = urlparse(uri)
    buffer_path = model_path.parent / unquote(parsed.path)
    return buffer_path.read_bytes()


def load_buffers(gltf, binary_chunk, model_path):
    buffers = []
    for index, buffer in enumerate(gltf.get("buffers", [])):
        uri = buffer.get("uri")
        if uri is None:
            if index == 0 and binary_chunk is not None:
                buffers.append(binary_chunk)
                continue
            raise ValueError("Buffer is missing a URI.")
        buffers.append(read_buffer(uri, model_path))
    return buffers


def read_accessor(gltf, buffers, accessor_index):
    accessor = gltf["accessors"][accessor_index]
    buffer_view = gltf["bufferViews"][accessor["bufferView"]]
    buffer = buffers[buffer_view["buffer"]]

    component_format, component_size = COMPONENT_TYPES[accessor["componentType"]]
    component_count = TYPE_COUNTS[accessor["type"]]
    item_size = component_size * component_count
    count = accessor["count"]
    offset = buffer_view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = buffer_view.get("byteStride", item_size)
    values = []
    format_string = "<" + component_format * component_count

    for item_index in range(count):
        item_offset = offset + item_index * stride
        values.extend(struct.unpack_from(format_string, buffer, item_offset))

    return values


def load_primitives(model_path):
    if model_path.suffix.lower() == ".glb":
        gltf, binary_chunk = read_glb(model_path)
    else:
        gltf, binary_chunk = read_gltf(model_path)

    if float(gltf.get("asset", {}).get("version", 0)) < 2.0:
        raise ValueError("Only glTF 2.0 files are supported.")

    buffers = load_buffers(gltf, binary_chunk, model_path)
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    scene_index = gltf.get("scene", 0)
    scene = gltf.get("scenes", [{}])[scene_index]
    primitives = []

    def visit_node(node_index):
        node = nodes[node_index]
        mesh_index = node.get("mesh")
        if mesh_index is not None:
            for primitive in meshes[mesh_index].get("primitives", []):
                attributes = primitive.get("attributes", {})
                position_index = attributes.get("POSITION")
                if position_index is None:
                    continue

                normal_index = attributes.get("NORMAL")
                primitives.append(
                    PrimitiveData(
                        positions=read_accessor(gltf, buffers, position_index),
                        normals=read_accessor(gltf, buffers, normal_index) if normal_index is not None else None,
                        indices=read_accessor(gltf, buffers, primitive["indices"]) if "indices" in primitive else None,
                        mode=primitive.get("mode", GL_TRIANGLES),
                    )
                )

        for child_index in node.get("children", []):
            visit_node(child_index)

    for node_index in scene.get("nodes", []):
        visit_node(node_index)

    return primitives


class ModelViewport(pyglet.window.Window):
    def __init__(self, model_path):
        super().__init__(1280, 720, caption=f"Live Model Updater - {model_path.name}", resizable=True)
        self.model_path = model_path
        self.batch = pyglet.graphics.Batch()
        self.program = ShaderProgram(
            Shader(VERTEX_SHADER, "vertex"),
            Shader(FRAGMENT_SHADER, "fragment"),
        )
        self.group = pyglet.graphics.ShaderGroup(self.program)
        self.rotation_x = 25.0
        self.rotation_y = -35.0
        self.zoom = 6.0

        glEnable(GL_DEPTH_TEST)
        glDisable(GL_CULL_FACE)
        glClearColor(0.08, 0.09, 0.10, 1.0)

        with contextlib.suppress(Exception):
            pyglet.resource.path = [str(model_path.parent)]
            pyglet.resource.reindex()

        primitives = load_primitives(model_path)
        self.center, self.model_scale = calculate_center_and_scale(collect_positions(primitives))
        self.vertex_lists = []
        self.create_vertex_lists(primitives)
        self.update_projection()

        pyglet.clock.schedule_interval(lambda _dt: None, 1 / 60)

    def create_vertex_lists(self, primitives):
        for primitive in primitives:
            if primitive.mode != GL_TRIANGLES:
                continue

            normals = primitive.normals or make_default_normals(primitive.vertex_count)
            vertex_data = {
                "position": ("f", primitive.positions),
                "normal": ("f", normals),
            }

            if primitive.indices is None:
                vertex_list = self.program.vertex_list(
                    primitive.vertex_count,
                    GL_TRIANGLES,
                    batch=self.batch,
                    group=self.group,
                    **vertex_data,
                )
            else:
                vertex_list = self.program.vertex_list_indexed(
                    primitive.vertex_count,
                    GL_TRIANGLES,
                    primitive.indices,
                    batch=self.batch,
                    group=self.group,
                    **vertex_data,
                )

            self.vertex_lists.append(vertex_list)

    def update_projection(self):
        aspect_ratio = self.width / max(self.height, 1)
        self.projection = Mat4.perspective_projection(aspect_ratio, 0.1, 100.0, fov=60)

    def get_model_matrix(self):
        return (
            Mat4.from_scale(Vec3(self.model_scale, self.model_scale, self.model_scale))
            @ Mat4.from_translation(-self.center)
        )

    def get_camera_position(self):
        pitch = math.radians(self.rotation_x)
        yaw = math.radians(self.rotation_y)
        return Vec3(
            self.zoom * math.cos(pitch) * math.sin(yaw),
            self.zoom * math.sin(pitch),
            self.zoom * math.cos(pitch) * math.cos(yaw),
        )

    def get_view_matrix(self):
        eye = self.get_camera_position()
        return Mat4.look_at(eye, Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0))

    def get_camera_light_direction(self):
        camera_position = self.get_camera_position()
        return (-camera_position).normalize()

    def on_resize(self, width, height):
        super().on_resize(width, height)
        self.update_projection()

    def on_mouse_drag(self, _x, _y, dx, dy, buttons, _modifiers):
        if buttons & pyglet.window.mouse.LEFT:
            self.rotation_y += dx * 0.4
            self.rotation_x = max(-89.0, min(89.0, self.rotation_x + dy * 0.4))

    def on_mouse_scroll(self, _x, _y, _scroll_x, scroll_y):
        self.zoom = max(1.5, min(50.0, self.zoom - scroll_y * 0.35))

    def on_draw(self):
        self.clear()
        self.program["projection"] = self.projection
        self.program["view"] = self.get_view_matrix()
        self.program["model"] = self.get_model_matrix()
        self.program["base_color"] = (0.74, 0.78, 0.82)
        self.program["light_direction"] = self.get_camera_light_direction()
        self.batch.draw()


def main():
    raw_path = input("Enter a .gltf/.glb file path or directory: ")
    gltf_path = choose_gltf_path(raw_path)

    if gltf_path is None:
        return

    print(f"Loading {gltf_path}")
    ModelViewport(gltf_path)
    pyglet.app.run()


if __name__ == "__main__":
    main()
