"""Blender 2.93 script: renders every job of a JSON list in ONE Blender process (adapted from render_clevr_style.py).

Each job is one CLEVR-style object on a gray floor. Before every job the scene is emptied and rebuilt, and
random.seed(job seed) draws the object's size, position and rotation, so an image depends only on its own job, exactly
as when every image had its own Blender process. Cycles and the device are initialized once. With --device GPU only the
first CUDA device is used.
One scene setting for all of Experiment 10: world strength 1.2, metal roughness 0.35, 96 samples, 512 px.
Usage: blender --background --python render_clevr_kaggle.py -- --jobs jobs.json --root OUT --device GPU
Job: {"color", "shape", "material", "seed", "file"}; jobs whose file already exists are skipped.
"""
import bpy, sys, math, random, os, argparse, json, time
import mathutils

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
p = argparse.ArgumentParser()
p.add_argument("--jobs", required=True)
p.add_argument("--root", required=True)
p.add_argument("--device", default="GPU")
p.add_argument("--world_strength", type=float, default=1.2)
p.add_argument("--metal_roughness", type=float, default=0.35)
p.add_argument("--samples", type=int, default=96)
p.add_argument("--res", type=int, default=512)
args = p.parse_args(argv)

COLORS = {"red": (0.65, 0.05, 0.05), "blue": (0.05, 0.10, 0.65), "green": (0.05, 0.50, 0.10),
          "yellow": (0.80, 0.75, 0.05), "purple": (0.45, 0.10, 0.60), "cyan": (0.10, 0.65, 0.65),
          "brown": (0.45, 0.25, 0.10), "gray": (0.35, 0.35, 0.35)}

# ---- renderer and device: once ----
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
if args.device == "GPU":
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'CUDA'
    prefs.get_devices()
    cuda = [d for d in prefs.devices if d.type == 'CUDA']
    assert cuda, "no CUDA device visible to Blender"
    for d in prefs.devices:
        d.use = False
    cuda[0].use = True
    scene.cycles.device = 'GPU'
    print(f"DEVICE GPU: {cuda[0].name} (1 of {len(cuda)} CUDA devices)", flush=True)
else:
    scene.cycles.device = 'CPU'
    print("DEVICE CPU", flush=True)
scene.cycles.samples = args.samples
scene.render.resolution_x = scene.render.resolution_y = args.res
scene.render.film_transparent = False
world = bpy.data.worlds['World'] if 'World' in bpy.data.worlds else bpy.data.worlds.new("World")
scene.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = args.world_strength


def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for blk in list(coll):
            coll.remove(blk)


def add_light(loc, energy):
    ld = bpy.data.lights.new("L", type='AREA'); ld.energy = energy; ld.size = 5
    lo = bpy.data.objects.new("L", ld); lo.location = loc
    scene.collection.objects.link(lo)


def build(job):
    random.seed(job["seed"])
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, 0))
    plane = bpy.context.active_object
    mat_g = bpy.data.materials.new("ground"); mat_g.use_nodes = True
    bsdf_g = mat_g.node_tree.nodes.get("Principled BSDF")
    bsdf_g.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1.0)
    bsdf_g.inputs["Roughness"].default_value = 1.0
    plane.data.materials.append(mat_g)

    size = random.uniform(0.7, 1.1)
    x = random.uniform(-2.0, 2.0); y = random.uniform(-2.0, 2.0)
    rot = random.uniform(0, 2 * math.pi)
    if job["shape"] == "cube":
        bpy.ops.mesh.primitive_cube_add(size=size * 2, location=(x, y, size))
    elif job["shape"] == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=size, location=(x, y, size))
    elif job["shape"] == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(radius=size * 0.7, depth=size * 2, location=(x, y, size))
    else:
        raise ValueError(job["shape"])
    obj = bpy.context.active_object
    obj.rotation_euler = (0, 0, rot)
    try:
        bpy.ops.object.shade_smooth()
    except Exception:
        pass

    r, g, b = COLORS[job["color"]]
    mat = bpy.data.materials.new("obj"); mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    if job["material"] == "metal":
        bsdf.inputs["Roughness"].default_value = args.metal_roughness
        bsdf.inputs["Specular"].default_value = 0.5
        bsdf.inputs["Metallic"].default_value = 1.0
    elif job["material"] == "rubber":
        bsdf.inputs["Roughness"].default_value = 1.0
        bsdf.inputs["Specular"].default_value = 0.0
        bsdf.inputs["Metallic"].default_value = 0.0
    else:
        raise ValueError(job["material"])
    obj.data.materials.append(mat)

    cam_data = bpy.data.cameras.new("cam"); cam_obj = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam_obj); scene.camera = cam_obj
    cam_obj.location = (7.5, -7.5, 5.5)
    direction = mathutils.Vector((0, 0, 0.5)) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    add_light((4, -4, 8), 800)
    add_light((-5, -2, 6), 400)
    add_light((0, 6, 7), 400)


jobs = json.load(open(args.jobs))
todo = [j for j in jobs if not os.path.exists(os.path.join(args.root, j["file"]))]
print(f"JOBS {len(jobs)}, to render {len(todo)}", flush=True)
t0 = time.time()
for i, job in enumerate(todo):
    t1 = time.time()
    clear_scene()
    build(job)
    out = os.path.join(args.root, job["file"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    eta = (time.time() - t0) / (i + 1) * (len(todo) - i - 1)
    print(f"RENDERED {i + 1}/{len(todo)} {job['file']}  {time.time() - t1:.1f}s  "
          f"(elapsed {time.time() - t0:.0f}s, about {eta / 60:.0f} min left)", flush=True)
print("DONE", flush=True)
