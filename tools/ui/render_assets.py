# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only

"""
LustreOpto: photoreal UI assets, rendered headless with Blender 4.5 (Cycles).

Run (from the repo root):
  "$BLENDER" -b --factory-startup --python tools/ui/render_assets.py -- \
      --out Resources/ui [--only knob|switch|toggle|vu|plate] [--preview]

The approach and the shared helpers (PNG io, scene, lights, materials, lathe, oblique shear, screws, rack panel) come
from LustreTX's Tools/ui/render_assets.py. Everything is procedural: no external textures.

Conventions: orthographic camera looking down -Z (image right = +X, image up = +Y), 100 px per Blender unit
(1 BU = 10 mm), key light from the image's upper left, so shadows fall to the lower right. Raised parts are drawn in a
slight oblique view: every mesh is sheared y' = y + OBLIQUE_K * z, so a sliver of side wall shows below each top face
while top faces stay true circles. A point at height z appears 100 * K * z px above where it stands.

The editor is 1100 x 420 units; images are rendered at 2 px per unit.

Assets (straight alpha, 8-bit):
  knob.png        640 x 640. Black phenolic knob: fluted cap on a skirt, no pointer (the editor draws it). The cap's
                  360 px outline (the chamfer's outer edge) is centred in the frame; the skirt and base sit lower.
  switch_<a>.png  320 x 320, a = -60 -45 -20 0 20 45 60 (degrees clockwise from up). Chicken-head selector with a
                  white index line, rotated to a. The axis (at the panel) is the frame centre; skirt 156 px across.
  toggle_up.png / toggle_down.png  288 x 288. Chrome bat toggle on a nickel hex nut and washer (washer 88 px), the
                  axis at the frame centre.
  vu_body.png     720 x 448. VU meter: black bezel (640 x 368 px at the panel, 4 screws) and a backlit cream face,
                  no scale or needle (the editor draws them). Face rectangle in the frame, see VU_* below.
  vu_glass.png    720 x 448. Sheen of the cover glass, drawn over the needle.
  faceplate.png   2200 x 840 (.jpg if the PNG is over 3 MB). Champagne 19" panel with ears, slots and screws.
  contact_sheet.png  every part on the panel colour, for review (not embedded).
"""
import bpy, bmesh, sys, os, math, time, struct, zlib, tempfile, argparse, shutil
import numpy as np
from mathutils import Vector, Matrix

# ----------------------------------------------------------------------------- constants
PPU = 100.0
OBLIQUE_K = 0.25
KEY_ELEV = 52.0
KEY_DIR = Vector((-1.0, 1.0, 0.0))

PANEL_HEX = '#c9bda4'          # champagne enamel
PHENOLIC_HEX = '#141415'

KNOB_FRAME = 640
KNOB_FACE_PX = 360
SWITCH_FRAME = 320
SWITCH_ANGLES = (-60, -45, -20, 0, 20, 45, 60)
SWITCH_SKIRT_PX = 156
TOGGLE_FRAME = 288
TOGGLE_WASHER_PX = 88

VU_W, VU_H = 720, 448                     # frame
VU_OUT_W, VU_OUT_H, VU_OUT_R = 640, 368, 26     # bezel outline at the panel (px)
VU_WIN_W, VU_WIN_H, VU_WIN_R = 568, 288, 14     # window (px)
VU_TOP = 0.30                             # bezel top above the face (BU); the face is at z = 0

PLATE_W, PLATE_H = 2200, 840
EAR_W = 34
SLOT_W, SLOT_H = 14, 26
SLOTS = [(17, 52), (17, 368), (1083, 52), (1083, 368)]
RACK_SCREW_DIA, RACK_SCREW_DY = 13, 3


def srgb_to_lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def lin_to_srgb(l):
    return 12.92 * l if l <= 0.0031308 else 1.055 * l ** (1 / 2.4) - 0.055


def hex_lin(h, mult=1.0):
    h = h.lstrip('#')
    return tuple(srgb_to_lin(int(h[i:i + 2], 16) / 255.0) * mult for i in (0, 2, 4)) + (1.0,)


def hex_rgb8(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float64)


# ----------------------------------------------------------------------------- PNG io (no PIL in Blender's Python)
def png_read(path):
    data = open(path, 'rb').read()
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    pos, idat, w = 8, b'', 0
    while pos < len(data):
        ln, = struct.unpack('>I', data[pos:pos + 4]); typ = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]; pos += 12 + ln
        if typ == b'IHDR':
            w, h, bd, ct = struct.unpack('>IIBB', body[:10]); assert bd == 8 and ct in (2, 6) and body[12] == 0
        elif typ == b'IDAT':
            idat += body
    ch = 4 if ct == 6 else 3
    raw = np.frombuffer(zlib.decompress(idat), np.uint8)
    stride = w * ch
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        row = raw[y * (stride + 1):(y + 1) * (stride + 1)]
        f = row[0]; cur = row[1:].astype(np.int32)
        if f == 1:
            for i in range(ch, stride):
                cur[i] = (cur[i] + cur[i - ch]) & 255
        elif f == 2:
            cur = (cur + prev) & 255
        elif f == 3:
            for i in range(stride):
                l = cur[i - ch] if i >= ch else 0
                cur[i] = (cur[i] + ((l + prev[i]) >> 1)) & 255
        elif f == 4:
            for i in range(stride):
                a = cur[i - ch] if i >= ch else 0; b = prev[i]; c = prev[i - ch] if i >= ch else 0
                p = a + b - c; pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 255
        out[y] = cur; prev = cur
    img = out.reshape(h, w, ch)
    if ch == 3:
        img = np.concatenate([img, np.full((h, w, 1), 255, np.uint8)], axis=2)
    return img


def png_write(path, img):
    h, w, ch = img.shape
    ct = 6 if ch == 4 else 2
    raw = b''.join(b'\x00' + img[y].tobytes() for y in range(h))
    def chunk(t, b):
        c = struct.pack('>I', len(b)) + t + b
        return c + struct.pack('>I', zlib.crc32(t + b) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, ct, 0, 0, 0)) +
                chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))


# ----------------------------------------------------------------------------- scene
def new_scene(w, h, samples, transparent, ortho_w_bu):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    cy = sc.cycles
    cy.device = 'CPU'
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'METAL'
        prefs.get_devices()
        for d in prefs.devices:
            d.use = (d.type != 'CPU')
        if any(d.use for d in prefs.devices):
            cy.device = 'GPU'
    except Exception as e:
        print('GPU setup failed, using CPU:', e)
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.004
    cy.use_denoising = True
    cy.denoiser = 'OPENIMAGEDENOISE'
    cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    cy.max_bounces = 8
    cy.sample_clamp_indirect = 4.0
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = transparent
    sc.render.filter_size = 1.2
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.look = 'None'
    sc.display_settings.display_device = 'sRGB'
    sc.render.dither_intensity = 0.0
    st = sc.render.image_settings
    st.file_format = 'PNG'; st.color_mode = 'RGBA' if transparent else 'RGB'; st.color_depth = '8'; st.compression = 15
    cam = bpy.data.cameras.new('cam'); cam.type = 'ORTHO'; cam.ortho_scale = ortho_w_bu
    cam.clip_start = 0.1; cam.clip_end = 100
    co = bpy.data.objects.new('cam', cam); co.location = (0, 0, 20)
    sc.collection.objects.link(co); sc.camera = co
    add_lights(sc)
    add_world(sc)
    return sc


def add_area(sc, name, direction, power, size, dist=30.0):
    d = Vector(direction).normalized()
    ld = bpy.data.lights.new(name, 'AREA'); ld.shape = 'SQUARE'; ld.size = size; ld.energy = power
    ob = bpy.data.objects.new(name, ld); ob.location = d * dist
    ob.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    sc.collection.objects.link(ob)
    return ob


def add_lights(sc):
    e = math.radians(KEY_ELEV)
    k = KEY_DIR.normalized() * math.cos(e); k.z = math.sin(e)
    add_area(sc, 'key', k, 7000, 15)
    f = Vector((0.9, -0.6, 0.0)).normalized() * math.cos(math.radians(40)); f.z = math.sin(math.radians(40))
    add_area(sc, 'fill', f, 450, 22)
    add_area(sc, 'top', Vector((0.2, 0.9, 1.0)), 300, 30)


def add_world(sc):
    w = bpy.data.worlds.new('w'); w.use_nodes = True; sc.world = w
    nt = w.node_tree; nt.nodes.clear()
    tc = nt.nodes.new('ShaderNodeTexCoord')
    nrm = nt.nodes.new('ShaderNodeVectorMath'); nrm.operation = 'NORMALIZE'
    sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = -1; mr.inputs['From Max'].default_value = 1
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    el = ramp.color_ramp.elements
    el[0].position = 0.0; el[0].color = (0.02, 0.02, 0.022, 1)
    el[1].position = 1.0; el[1].color = (0.6, 0.6, 0.62, 1)
    for p, c in ((0.5, 0.18), (0.62, 0.3), (0.8, 0.42)):
        e = el.new(p); e.color = (c, c, c * 1.02, 1)
    bg = nt.nodes.new('ShaderNodeBackground'); out = nt.nodes.new('ShaderNodeOutputWorld')
    L = nt.links.new
    L(tc.outputs['Generated'], nrm.inputs[0]); L(nrm.outputs[0], sep.inputs[0]); L(sep.outputs['Z'], mr.inputs['Value'])
    L(mr.outputs['Result'], ramp.inputs['Fac']); L(ramp.outputs['Color'], bg.inputs['Color']); L(bg.outputs[0], out.inputs[0])


def render_to(sc, path):
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


# ----------------------------------------------------------------------------- materials
def new_mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != 'OUTPUT_MATERIAL':
            nt.nodes.remove(n)
    return m, nt, nt.nodes['Material Output']


def principled(nt):
    return nt.nodes.new('ShaderNodeBsdfPrincipled')


def phenolic_material(name, rough, bump=0.03, hexcol=PHENOLIC_HEX, spec=0.5):
    """Moulded black phenolic: a dielectric with a fine, faint surface texture."""
    m, nt, out = new_mat(name)
    b = principled(nt)
    b.inputs['Base Color'].default_value = hex_lin(hexcol)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Specular IOR Level'].default_value = spec
    tc = nt.nodes.new('ShaderNodeTexCoord')
    n = nt.nodes.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 60; n.inputs['Detail'].default_value = 4
    nt.links.new(tc.outputs['Object'], n.inputs['Vector'])
    bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = bump; bp.inputs['Distance'].default_value = 0.01
    nt.links.new(n.outputs['Fac'], bp.inputs['Height']); nt.links.new(bp.outputs['Normal'], b.inputs['Normal'])
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['To Min'].default_value = rough - 0.04
    mr.inputs['To Max'].default_value = rough + 0.04
    nt.links.new(n.outputs['Fac'], mr.inputs['Value']); nt.links.new(mr.outputs['Result'], b.inputs['Roughness'])
    nt.links.new(b.outputs[0], out.inputs[0])
    return m


def paint_material(name, hex_col, rough=0.55, bump=0.12, gradient=None, spec=0.15, grain=0.0):
    """Enamel / powder coat: orange peel bump and a little albedo grain, optional soft light gradient."""
    m, nt, out = new_mat(name)
    b = principled(nt)
    b.inputs['Metallic'].default_value = 0.0; b.inputs['Roughness'].default_value = rough
    b.inputs['Specular IOR Level'].default_value = spec
    base = hex_lin(hex_col)
    colsock = None
    if gradient:   # (x half-width, y half-height, amplitude x, amplitude y)
        tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
        nt.links.new(tc.outputs['Object'], sep.inputs[0])
        hw, hh, ax, ay = gradient
        mx = nt.nodes.new('ShaderNodeMath'); mx.operation = 'MULTIPLY_ADD'
        mx.inputs[1].default_value = -ax / hw; mx.inputs[2].default_value = 1.0
        nt.links.new(sep.outputs['X'], mx.inputs[0])
        my = nt.nodes.new('ShaderNodeMath'); my.operation = 'MULTIPLY_ADD'
        my.inputs[1].default_value = ay / hh
        nt.links.new(sep.outputs['Y'], my.inputs[0]); nt.links.new(mx.outputs[0], my.inputs[2])
        comb = nt.nodes.new('ShaderNodeCombineColor')
        for k in ('Red', 'Green', 'Blue'):
            nt.links.new(my.outputs[0], comb.inputs[k])
        mul = nt.nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'
        mul.inputs['Factor'].default_value = 1.0; mul.inputs['A'].default_value = base
        nt.links.new(comb.outputs[0], mul.inputs['B'])
        colsock = mul.outputs['Result']
    tc2 = nt.nodes.new('ShaderNodeTexCoord')
    n1 = nt.nodes.new('ShaderNodeTexNoise'); n1.inputs['Scale'].default_value = 38; n1.inputs['Detail'].default_value = 4
    n1.inputs['Roughness'].default_value = 0.6
    n2 = nt.nodes.new('ShaderNodeTexNoise'); n2.inputs['Scale'].default_value = 190; n2.inputs['Detail'].default_value = 2
    n2.inputs['Roughness'].default_value = 0.5
    nt.links.new(tc2.outputs['Object'], n1.inputs['Vector']); nt.links.new(tc2.outputs['Object'], n2.inputs['Vector'])
    add = nt.nodes.new('ShaderNodeMath'); add.operation = 'ADD'
    nt.links.new(n1.outputs['Fac'], add.inputs[0]); nt.links.new(n2.outputs['Fac'], add.inputs[1])
    bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = bump; bp.inputs['Distance'].default_value = 0.02
    nt.links.new(add.outputs[0], bp.inputs['Height']); nt.links.new(bp.outputs['Normal'], b.inputs['Normal'])
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = 0.85; mr.inputs['From Max'].default_value = 1.15
    mr.inputs['To Min'].default_value = 1.0 - grain; mr.inputs['To Max'].default_value = 1.0 + grain
    nt.links.new(add.outputs[0], mr.inputs['Value'])
    gc = nt.nodes.new('ShaderNodeCombineColor')
    for k in ('Red', 'Green', 'Blue'):
        nt.links.new(mr.outputs['Result'], gc.inputs[k])
    gm = nt.nodes.new('ShaderNodeMix'); gm.data_type = 'RGBA'; gm.blend_type = 'MULTIPLY'; gm.inputs['Factor'].default_value = 1.0
    if colsock is not None:
        nt.links.new(colsock, gm.inputs['A'])
    else:
        gm.inputs['A'].default_value = base
    nt.links.new(gc.outputs[0], gm.inputs['B']); nt.links.new(gm.outputs['Result'], b.inputs['Base Color'])
    nt.links.new(b.outputs[0], out.inputs[0])
    return m


def flat_mat(name, rgba, rough=0.8, spec=0.0):
    m, nt, out = new_mat(name); b = principled(nt); b.inputs['Base Color'].default_value = rgba
    b.inputs['Roughness'].default_value = rough; b.inputs['Specular IOR Level'].default_value = spec
    nt.links.new(b.outputs[0], out.inputs[0]); return m


def metal_mat(name, lin, rough, metallic=1.0):
    m, nt, out = new_mat(name); b = principled(nt); b.inputs['Base Color'].default_value = (lin[0], lin[1], lin[2], 1)
    b.inputs['Metallic'].default_value = metallic; b.inputs['Roughness'].default_value = rough
    nt.links.new(b.outputs[0], out.inputs[0]); return m


def emission_material(col=(1, 1, 1, 1)):
    m, nt, out = new_mat('emit'); e = nt.nodes.new('ShaderNodeEmission'); e.inputs['Color'].default_value = col
    nt.links.new(e.outputs[0], out.inputs[0]); return m


def holdout_material():
    m, nt, out = new_mat('holdout'); h = nt.nodes.new('ShaderNodeHoldout'); nt.links.new(h.outputs[0], out.inputs[0]); return m


def vu_face_material():
    """Cream meter face, lit from behind by a warm lamp low in the middle: emission strongest near the bottom
    centre, plus a faint paper texture."""
    m, nt, out = new_mat('vu_face')
    b = principled(nt)
    b.inputs['Base Color'].default_value = hex_lin('#eee2c3')
    b.inputs['Roughness'].default_value = 0.75
    b.inputs['Specular IOR Level'].default_value = 0.2
    b.inputs['Emission Color'].default_value = hex_lin('#ffd08a')
    N = nt.nodes.new; L = nt.links.new
    tc = N('ShaderNodeTexCoord'); sp = N('ShaderNodeSeparateXYZ'); L(tc.outputs['Object'], sp.inputs[0])
    def mathop(op, a, bval=None, c=None):
        n = N('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, bval, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]
    dx = mathop('DIVIDE', sp.outputs['X'], 2.6)
    dy = mathop('DIVIDE', mathop('ADD', sp.outputs['Y'], 1.9), 1.8)
    r2 = mathop('ADD', mathop('MULTIPLY', dx, dx), mathop('MULTIPLY', dy, dy))
    glow = mathop('EXPONENT', mathop('MULTIPLY', r2, -1.0))
    L(mathop('MULTIPLY_ADD', glow, 0.46, 0.10), b.inputs['Emission Strength'])
    n = N('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 140; n.inputs['Detail'].default_value = 6
    L(tc.outputs['Object'], n.inputs['Vector'])
    bp = N('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.05; bp.inputs['Distance'].default_value = 0.005
    L(n.outputs['Fac'], bp.inputs['Height']); L(bp.outputs['Normal'], b.inputs['Normal'])
    L(b.outputs[0], out.inputs[0])
    return m


# ----------------------------------------------------------------------------- geometry
def lathe(name, profile, mat_ids, nseg=360, sharp_rings=True, smooth_rings=()):
    """Solid of revolution about Z. profile = [(r, z), ...]; mat_ids[i] for the band from point i to i + 1."""
    verts, rings = [], []
    for (r, z) in profile:
        if r < 1e-9:
            rings.append([len(verts)]); verts.append((0.0, 0.0, z))
        else:
            idx = []
            for j in range(nseg):
                a = 2 * math.pi * j / nseg; idx.append(len(verts)); verts.append((r * math.cos(a), r * math.sin(a), z))
            rings.append(idx)
    faces, fm = [], []
    for i in range(len(profile) - 1):
        A, B = rings[i], rings[i + 1]
        for j in range(nseg):
            j1 = (j + 1) % nseg
            if len(A) == 1:
                faces.append((A[0], B[j], B[j1]))
            elif len(B) == 1:
                faces.append((A[j], B[0], A[j1]))
            else:
                faces.append((A[j], B[j], B[j1], A[j1]))
            fm.append(mat_ids[i])
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces)
    me.update()
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    me.polygons.foreach_set('material_index', fm)
    if sharp_rings:
        ringof = {}
        for ri, idx in enumerate(rings):
            for v in idx:
                ringof[v] = ri
        for e in me.edges:
            a, b = e.vertices
            if ringof[a] == ringof[b] and len(rings[ringof[a]]) > 1 and ringof[a] not in smooth_rings:
                e.use_edge_sharp = True
    me.update()
    return me, rings


def link(sc, name, me, loc=(0, 0, 0), mats=()):
    ob = bpy.data.objects.new(name, me); ob.location = loc
    for m in mats:
        me.materials.append(m)
    sc.collection.objects.link(ob)
    return ob


def box_mesh(name, x0, x1, y0, y1, z0, z1):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name); me.from_pydata(v, [], f); me.update(); return me


def prism_mesh(name, poly, z0, z1):
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, z0)) for x, y in poly]
    fc = bm.faces.new(vs)
    r = bmesh.ops.extrude_face_region(bm, geom=[fc])
    for ve in [e for e in r['geom'] if isinstance(e, bmesh.types.BMVert)]:
        ve.co.z = z1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); return me


def stadium_poly(w, h, n=24):
    r = w / 2; ly = h / 2 - r
    pts = []
    for i in range(n + 1):
        a = math.pi * i / n; pts.append((r * math.cos(a), ly + r * math.sin(a)))
    for i in range(n + 1):
        a = math.pi + math.pi * i / n; pts.append((r * math.cos(a), -ly + r * math.sin(a)))
    return pts


def rounded_rect_poly(w, h, r, n=12):
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180),
                       (w / 2 - r, -h / 2 + r, 270)):
        for i in range(n + 1):
            a = math.radians(a0 + 90.0 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def convex_hull(points):
    pts = sorted(set(points))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def screw_head_mesh(sc, name, dia, mat):
    """Pan-head cross-recess screw, base at z = 0: built, cross cut with a boolean, baked."""
    R = dia / 2; H = 0.42 * dia; zw = 0.22 * H; n = 2.6
    prof = [(0, H)]
    for k in range(1, 22):
        t = k / 21.0
        prof.append((R * t, zw + (H - zw) * (1 - t ** n) ** (1 / n)))
    prof.append((R, 0.0))
    me, _ = lathe(name, prof, [0] * (len(prof) - 1), nseg=48, sharp_rings=False)
    ob = link(sc, name, me, mats=[mat])
    cut = bpy.data.collections.new('cross_' + name); sc.collection.children.link(cut)
    L = 0.64 * dia; W = 0.15 * dia
    for i, (sx, sy) in enumerate(((L, W), (W, L))):
        bm = box_mesh('c%d' % i, -sx / 2, sx / 2, -sy / 2, sy / 2, H * 0.5, H + 0.1)
        co = bpy.data.objects.new('c%d' % i, bm); cut.objects.link(co); co.hide_render = True
    md = ob.modifiers.new('cross', 'BOOLEAN'); md.operation = 'DIFFERENCE'; md.operand_type = 'COLLECTION'
    md.collection = cut; md.solver = 'EXACT'
    dg = bpy.context.evaluated_depsgraph_get()
    baked = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    for o in list(cut.objects):
        bpy.data.objects.remove(o)
    bpy.data.collections.remove(cut)
    bpy.data.objects.remove(ob)
    baked.name = name + '_baked'
    return baked


def shadow_catcher(sc, size=8.0, z=-0.002):
    """The panel around a part: transparent but for the part's shadow; in the panel's colour, so it bounces like the panel."""
    pl = bpy.data.meshes.new('catcher')
    pl.from_pydata([(-size, -size, z), (size, -size, z), (size, size, z), (-size, size, z)], [], [(0, 1, 2, 3)])
    pl.materials.append(flat_mat('catcher_paint', hex_lin(PANEL_HEX), 0.45, 0.2))
    po = bpy.data.objects.new('catcher', pl); po.is_shadow_catcher = True; po['catcher'] = True
    sc.collection.objects.link(po)
    return po


def shear_scene(sc):
    """Oblique projection: world y' = y + OBLIQUE_K * z for every mesh (via the parent inverse, so Object texture
    coordinates stay unsheared, and after each object's own rotation)."""
    em = bpy.data.objects.new('shear', None); sc.collection.objects.link(em)
    S = Matrix.Identity(4); S[1][2] = OBLIQUE_K
    for ob in list(sc.objects):
        if ob.type == 'MESH':
            ob.parent = em; ob.matrix_parent_inverse = S


def fade_edges(img, margin=40):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)).astype(np.float64)
    t = np.clip(d / margin, 0, 1); f = t * t * (3 - 2 * t)
    out = img.copy(); out[..., 3] = np.round(img[..., 3] * f).astype(np.uint8)
    return out


def setup_mask(sc):
    """Geometry check: objects tagged 'cap' become white emission, everything else holdout; catchers hidden."""
    for ob in sc.objects:
        if ob.type != 'MESH':
            continue
        if ob.get('catcher'):
            ob.hide_render = True
            continue
        mat = emission_material() if ob.get('cap') else holdout_material()
        for i in range(max(1, len(ob.data.materials))):
            if len(ob.data.materials) == 0:
                ob.data.materials.append(mat)
            else:
                ob.data.materials[i] = mat
    sc.cycles.use_denoising = False; sc.cycles.samples = 32
    sc.world = bpy.data.worlds.new('black'); sc.world.use_nodes = True
    sc.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.0


def measure_mask(img):
    a = img[..., 3].astype(np.float64) / 255.0
    ys, xs = np.nonzero(a > 0.5)
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cx = (a * (xx + 0.5)).sum() / a.sum(); cy = (a * (yy + 0.5)).sum() / a.sum()
    return dict(centroid=(cx, cy), eq_diam=2 * math.sqrt(a.sum() / math.pi),
                bbox=(int(xs.min()), int(xs.max() + 1), int(ys.min()), int(ys.max() + 1)))


def outdir_for(args):
    d = os.path.join(args.out, '_preview') if args.preview else args.out
    os.makedirs(d, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- knob
def build_knob(sc, shadow=True):
    R = KNOB_FACE_PX / 2 / PPU          # cap radius (outer edge of the chamfer)
    hs = 0.16                           # skirt height
    h = hs + 0.50 * R                   # cap top
    c = 0.06 * R                        # chamfer
    Rs, cs = 1.22 * R, 0.05
    ph = phenolic_material('phen_top', 0.30, 0.02)
    pc = phenolic_material('phen_chamfer', 0.16, 0.0)
    pside = phenolic_material('phen_side', 0.36, 0.04)
    # cap: flat top, a rounded chamfer, the fluted wall down to the skirt
    prof = [(0, h), (R - c, h)]
    prof += [(R - c + c * math.sin(math.radians(t)), h - c + c * math.cos(math.radians(t))) for t in (18, 36, 54, 72)]
    prof += [(R, h - c), (R, hs)]
    me, rings = lathe('cap', prof, [0] + [1] * 5 + [2], smooth_rings=set(range(2, 6)))
    nflute, depth = 32, 0.045
    for ri in (len(prof) - 2, len(prof) - 1):
        for vi in rings[ri]:
            v = me.vertices[vi].co
            a = math.atan2(v.y, v.x)
            f = (0.5 + 0.5 * math.cos(nflute * a)) ** 1.6
            r = R - depth * f
            v.x, v.y = r * math.cos(a), r * math.sin(a)
    me.update()
    cap = link(sc, 'cap', me, mats=[ph, pc, pside]); cap['cap'] = True
    # skirt
    sk, _ = lathe('skirt', [(R * 0.98, hs), (Rs - cs, hs), (Rs - cs * 0.3, hs - cs * 0.7), (Rs, hs - cs), (Rs, 0.0)],
                  [0, 1, 1, 2], smooth_rings={2})
    link(sc, 'skirt', sk, mats=[phenolic_material('phen_skirt', 0.28, 0.02), pc, pside])
    if shadow:
        shadow_catcher(sc)
    shear_scene(sc)
    sc.camera.location.y = OBLIQUE_K * (h - c)   # centre the 360 px outline in the frame


def do_knob(args, tmp, report):
    samples = 24 if args.preview else 320
    out = outdir_for(args)
    sc = new_scene(KNOB_FRAME, KNOB_FRAME, samples, True, KNOB_FRAME / PPU)
    build_knob(sc)
    p = os.path.join(tmp, 'knob.png'); render_to(sc, p)
    png_write(os.path.join(out, 'knob.png'), fade_edges(png_read(p)))
    if not args.preview:
        sc = new_scene(KNOB_FRAME, KNOB_FRAME, 32, True, KNOB_FRAME / PPU)
        build_knob(sc, shadow=False)
        for ob in sc.objects:
            if ob.name.startswith('skirt'):
                ob.hide_render = True
        setup_mask(sc)
        p = os.path.join(tmp, 'mask_knob.png'); render_to(sc, p)
        report['knob cap (whole cap)'] = (KNOB_FRAME, measure_mask(png_read(p)))


# ----------------------------------------------------------------------------- chicken-head switch
def build_switch(sc, angle_deg, shadow=True):
    rs, hs, cs = SWITCH_SKIRT_PX / 2 / PPU, 0.12, 0.03
    z0, z1 = hs, hs + 0.52
    sk, _ = lathe('skirt', [(0, hs), (rs - cs, hs), (rs - cs * 0.3, hs - cs * 0.7), (rs, hs - cs), (rs, 0.0)],
                  [0, 1, 1, 2], smooth_rings={2})
    skirt = link(sc, 'skirt', sk, mats=[phenolic_material('phen_skirt', 0.28, 0.02),
                                        phenolic_material('phen_ch', 0.16, 0.0),
                                        phenolic_material('phen_side', 0.36, 0.03)])
    pts = []
    for (cx, cy, r) in ((0.0, 0.0, 0.50), (0.0, 1.06, 0.11), (0.0, -0.66, 0.27)):
        for i in range(96):
            a = 2 * math.pi * i / 96
            pts.append((round(cx + r * math.cos(a), 6), round(cy + r * math.sin(a), 6)))
    body = link(sc, 'body', prism_mesh('body', convex_hull(pts), z0, z1), mats=[phenolic_material('phen_body', 0.26, 0.02)])
    bv = body.modifiers.new('bevel', 'BEVEL'); bv.width = 0.07; bv.segments = 4; bv.limit_method = 'ANGLE'
    bv.angle_limit = math.radians(30)
    body.data.polygons.foreach_set('use_smooth', [True] * len(body.data.polygons))
    body.modifiers.new('wn', 'WEIGHTED_NORMAL')
    line = link(sc, 'line', box_mesh('line', -0.028, 0.028, 0.18, 0.98, z1 - 0.002, z1 + 0.004),
                mats=[flat_mat('ink', hex_lin('#f4f1e8'), 0.5, 0.3)])
    for ob in (skirt, body, line):
        ob.rotation_euler = (0.0, 0.0, -math.radians(angle_deg))
        ob['cap'] = True
    if shadow:
        shadow_catcher(sc)
    shear_scene(sc)


def do_switch(args, tmp, report):
    samples = 24 if args.preview else 256
    out = outdir_for(args)
    for a in SWITCH_ANGLES:
        sc = new_scene(SWITCH_FRAME, SWITCH_FRAME, samples, True, SWITCH_FRAME / PPU)
        build_switch(sc, a)
        nm = 'switch_%d.png' % a
        p = os.path.join(tmp, nm); render_to(sc, p)
        png_write(os.path.join(out, nm), fade_edges(png_read(p), 24))


# ----------------------------------------------------------------------------- toggle
def build_toggle(sc, up, shadow=True):
    nickel = metal_mat('nickel', (0.62, 0.60, 0.56), 0.22)
    chrome = metal_mat('chrome', (0.90, 0.90, 0.92), 0.06)
    rw = TOGGLE_WASHER_PX / 2 / PPU
    wm, _ = lathe('washer', [(0.2, 0.035), (rw - 0.01, 0.035), (rw, 0.025), (rw, 0.0)], [0, 0, 0])
    link(sc, 'washer', wm, mats=[nickel])
    hexr = 0.31 / math.cos(math.radians(30))
    hexp = [(hexr * math.cos(math.radians(30 + 60 * i)), hexr * math.sin(math.radians(30 + 60 * i))) for i in range(6)]
    nut = link(sc, 'nut', prism_mesh('nut', hexp, 0.035, 0.22), mats=[nickel])
    bv = nut.modifiers.new('bevel', 'BEVEL'); bv.width = 0.03; bv.segments = 2; bv.limit_method = 'ANGLE'
    bm, _ = lathe('bush', [(0, 0.32), (0.17, 0.32), (0.19, 0.30), (0.19, 0.22)], [0, 0, 0])
    link(sc, 'bush', bm, mats=[nickel])
    # bat: tapered from the pivot, ball end
    L, r0, r1, rb = 0.84, 0.10, 0.15, 0.17
    prof = [(0, -0.02), (r0, -0.02)]
    prof += [(r0 + (r1 - r0) * t, L * t) for t in (0.25, 0.5, 0.75, 1.0)]
    zc = L + rb * 0.5                     # ball centre: the ball meets the taper at 30 degrees below its equator
    for k in range(1, 13):
        th = math.radians(-30 + 120 * k / 12)
        prof.append((max(0.0, rb * math.cos(th)), zc + rb * math.sin(th)))
    prof[-1] = (0.0, prof[-1][1])
    bat_me, _ = lathe('bat', prof, [0] * (len(prof) - 1), sharp_rings=False, nseg=96)
    bat = link(sc, 'bat', bat_me, loc=(0, 0, 0.30), mats=[chrome])
    tilt = math.radians(24)
    bat.rotation_euler = (-tilt if up else tilt, 0.0, 0.0)
    for ob in sc.objects:
        if ob.type == 'MESH':
            ob['cap'] = True
    if shadow:
        shadow_catcher(sc)
    shear_scene(sc)


def do_toggle(args, tmp, report):
    samples = 24 if args.preview else 320
    out = outdir_for(args)
    for up in (True, False):
        sc = new_scene(TOGGLE_FRAME, TOGGLE_FRAME, samples, True, TOGGLE_FRAME / PPU)
        build_toggle(sc, up)
        nm = 'toggle_up.png' if up else 'toggle_down.png'
        p = os.path.join(tmp, nm); render_to(sc, p)
        png_write(os.path.join(out, nm), fade_edges(png_read(p), 40))


# ----------------------------------------------------------------------------- VU meter
def build_vu(sc, shadow=True):
    ow, oh, orr = VU_OUT_W / PPU, VU_OUT_H / PPU, VU_OUT_R / PPU
    ww, wh, wr = VU_WIN_W / PPU, VU_WIN_H / PPU, VU_WIN_R / PPU
    face = link(sc, 'face', prism_mesh('face', rounded_rect_poly(ow - 0.1, oh - 0.1, orr), -0.05, 0.0),
                mats=[vu_face_material()])
    face['face'] = True
    bez = link(sc, 'bezel', prism_mesh('bezel', rounded_rect_poly(ow, oh, orr), 0.0, VU_TOP),
               mats=[phenolic_material('bezel', 0.34, 0.03)])
    cut = bpy.data.collections.new('win'); sc.collection.children.link(cut)
    wco = bpy.data.objects.new('win', prism_mesh('win', rounded_rect_poly(ww, wh, wr), -0.5, 1.0))
    cut.objects.link(wco); wco.hide_render = True
    md = bez.modifiers.new('win', 'BOOLEAN'); md.operation = 'DIFFERENCE'; md.operand_type = 'COLLECTION'
    md.collection = cut; md.solver = 'EXACT'
    bv = bez.modifiers.new('bevel', 'BEVEL'); bv.width = 0.03; bv.segments = 3; bv.limit_method = 'ANGLE'
    bv.angle_limit = math.radians(35)
    steel = metal_mat('steel', (0.55, 0.55, 0.56), 0.28)
    sh = screw_head_mesh(sc, 'bezelscrew', 0.15, steel)
    sx, sy = (ow / 2 + ww / 2) / 2 + 0.005, (oh / 2 + wh / 2) / 2 + 0.005
    for i, (x, y) in enumerate(((-sx, sy), (sx, sy), (-sx, -sy), (sx, -sy))):
        s = link(sc, 'screw%d' % i, sh, loc=(x, y, VU_TOP))
        s.rotation_euler = (0, 0, math.radians(17 + 41 * i))
    if shadow:
        shadow_catcher(sc, 10.0)
    shear_scene(sc)


def vu_face_rect_px():
    """The face's visible rectangle in the frame (x0, y0, x1, y1, px, y down): the window's top edge shows the
    face up to the inner top wall; at the bottom the bezel top (VU_TOP higher, so shifted up) covers a strip."""
    cx, cy = VU_W / 2, VU_H / 2
    shift = OBLIQUE_K * VU_TOP * PPU
    return (cx - VU_WIN_W / 2, cy - VU_WIN_H / 2, cx + VU_WIN_W / 2, cy + VU_WIN_H / 2 - shift)


def vu_glass(h, w, rect):
    """Cover-glass sheen as a white overlay (straight alpha): a soft diagonal band from the top left, a faint
    overall haze, and a thin bright line along the window's top edge."""
    x0, y0, x1, y1 = rect
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u = (xx - x0) / (x1 - x0); v = (yy - y0) / (y1 - y0)
    inside = ((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)).astype(np.float64)
    d = (u * 0.62 + v * 1.0) - 0.46                           # distance across the band (diagonal)
    band = np.exp(-(d / 0.11) ** 2) * (1.0 - 0.6 * u)
    band2 = 0.35 * np.exp(-((d - 0.33) / 0.05) ** 2) * (1.0 - 0.7 * u)
    haze = 0.035 * (1.0 - v)
    top = 0.10 * np.exp(-((yy - y0 - 2.0) / 2.0) ** 2)
    a = np.clip((0.085 * band + 0.06 * band2 + haze + top) * inside, 0, 1)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = 255
    rng = np.random.default_rng(3)
    out[..., 3] = np.floor(a * 255.0 + rng.random(a.shape)).clip(0, 255).astype(np.uint8)
    return out


def do_vu(args, tmp, report):
    samples = 24 if args.preview else 384
    out = outdir_for(args)
    sc = new_scene(VU_W, VU_H, samples, True, VU_W / PPU)
    build_vu(sc)
    p = os.path.join(tmp, 'vu_body.png'); render_to(sc, p)
    png_write(os.path.join(out, 'vu_body.png'), fade_edges(png_read(p), 28))
    png_write(os.path.join(out, 'vu_glass.png'), vu_glass(VU_H, VU_W, vu_face_rect_px()))
    if not args.preview:   # where the face shows: emission mask of the face alone, bezel as holdout
        sc = new_scene(VU_W, VU_H, 32, True, VU_W / PPU)
        build_vu(sc, shadow=False)
        for ob in sc.objects:
            if ob.get('face'):
                ob['cap'] = True
        setup_mask(sc)
        p = os.path.join(tmp, 'mask_vu.png'); render_to(sc, p)
        report['vu face (visible)'] = (VU_W, measure_mask(png_read(p)))


# ----------------------------------------------------------------------------- faceplate
def u2b(ux, uy):
    return ((ux * 2 - PLATE_W / 2) / PPU, (PLATE_H / 2 - uy * 2) / PPU)


def do_plate(args, tmp, report):
    f = 0.5 if args.preview else 1.0
    W, H = int(PLATE_W * f), int(PLATE_H * f)
    samples = 24 if args.preview else 256
    sc = new_scene(W, H, samples, False, PLATE_W / PPU)
    out = outdir_for(args)
    hw, hh = PLATE_W / PPU / 2, PLATE_H / PPU / 2
    t = 0.3
    paint = paint_material('enamel', PANEL_HEX, rough=0.38, bump=0.45, gradient=(hw, hh, 0.05, 0.07), spec=0.25,
                           grain=0.035)
    gap = 0.012
    ex0, ex1 = u2b(EAR_W, 0)[0], u2b(1100 - EAR_W, 0)[0]
    cut = bpy.data.collections.new('slots'); sc.collection.children.link(cut)
    for (ux, uy) in SLOTS:
        x, y = u2b(ux, uy)
        pm = prism_mesh('slot', stadium_poly(SLOT_W * 2 / PPU, SLOT_H * 2 / PPU), -t - 0.5, 0.5)
        co = bpy.data.objects.new('slot', pm); co.location = (x, y, 0); cut.objects.link(co); co.hide_render = True
    def plate(name, x0, x1, slots):
        ob = link(sc, name, box_mesh(name, x0, x1, -hh, hh, -t, 0.0), mats=[paint])
        if slots:
            md = ob.modifiers.new('slots', 'BOOLEAN'); md.operation = 'DIFFERENCE'; md.operand_type = 'COLLECTION'
            md.collection = cut; md.solver = 'EXACT'
        bv = ob.modifiers.new('bevel', 'BEVEL'); bv.width = 0.022; bv.segments = 2; bv.limit_method = 'ANGLE'
        bv.angle_limit = math.radians(35)
        return ob
    plate('ear_l', -hw, ex0 - gap / 2, True)
    plate('ear_r', ex1 + gap / 2, hw, True)
    plate('face', ex0 + gap / 2, ex1 - gap / 2, False)
    pl = bpy.data.meshes.new('cavity')
    pl.from_pydata([(-14, -8, -1.2), (14, -8, -1.2), (14, 8, -1.2), (-14, 8, -1.2)], [], [(0, 1, 2, 3)])
    link(sc, 'cavity', pl, mats=[flat_mat('cavity', (0.0015, 0.0015, 0.0015, 1))])
    zinc = metal_mat('zinc', (0.62, 0.62, 0.63), 0.24)
    rk = screw_head_mesh(sc, 'rack', RACK_SCREW_DIA * 2 / PPU, zinc)
    for (ux, uy) in SLOTS:
        x, y = u2b(ux, uy + RACK_SCREW_DY)
        link(sc, 'rackscrew', rk, loc=(x, y, 0.0))
    p = os.path.join(tmp, 'faceplate.png'); render_to(sc, p)
    png_p = os.path.join(out, 'faceplate.png')
    shutil.copy(p, png_p)
    if os.path.getsize(png_p) > 3 * 1024 * 1024 and not args.preview:
        img = bpy.data.images['Render Result']
        sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 92
        jp = os.path.join(out, 'faceplate.jpg'); img.save_render(jp, scene=sc)
        os.remove(png_p); report['plate_file'] = jp
    else:
        report['plate_file'] = png_p


# ----------------------------------------------------------------------------- review
def over(base, img, x0, y0):
    f = img.astype(np.float64) / 255.0
    h, w = img.shape[:2]
    a = f[..., 3:4]
    base[y0:y0 + h, x0:x0 + w] = f[..., :3] * 255.0 * a + base[y0:y0 + h, x0:x0 + w] * (1 - a)


def do_sheet(args):
    d = args.out
    need = ['knob.png', 'vu_body.png', 'vu_glass.png', 'toggle_up.png', 'toggle_down.png'] + \
           ['switch_%d.png' % a for a in SWITCH_ANGLES]
    if not all(os.path.exists(os.path.join(d, n)) for n in need):
        return
    sheet = np.zeros((KNOB_FRAME + SWITCH_FRAME, 2400, 3)); sheet[:] = hex_rgb8(PANEL_HEX)
    over(sheet, png_read(os.path.join(d, 'knob.png')), 0, 0)
    over(sheet, png_read(os.path.join(d, 'vu_body.png')), 680, 40)
    over(sheet, png_read(os.path.join(d, 'vu_glass.png')), 680, 40)
    over(sheet, png_read(os.path.join(d, 'toggle_up.png')), 1460, 80)
    over(sheet, png_read(os.path.join(d, 'toggle_down.png')), 1700, 80)
    for i, a in enumerate(SWITCH_ANGLES):
        over(sheet, png_read(os.path.join(d, 'switch_%d.png' % a)), 20 + i * 330, KNOB_FRAME)
    png_write(os.path.join(d, 'contact_sheet.png'), np.round(np.clip(sheet, 0, 255)).astype(np.uint8))


def checks(args, report):
    print('\n==== GEOMETRY CHECKS ====')
    for label, value in report.items():
        if label == 'plate_file':
            continue
        frame, m = value
        print('%s: eq.diam %.2f px, centroid (%.2f, %.2f), bbox x%s y%s (frame %d)'
              % (label, m['eq_diam'], m['centroid'][0], m['centroid'][1], m['bbox'][0:2], m['bbox'][2:4], frame))
    print('vu face rect by construction (x0, y0, x1, y1):', vu_face_rect_px())
    pf = report.get('plate_file')
    if pf:
        print('faceplate: %s, %d bytes' % (os.path.basename(pf), os.path.getsize(pf)))


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='Resources/ui')
    ap.add_argument('--only', choices=['knob', 'switch', 'toggle', 'vu', 'plate'])
    ap.add_argument('--preview', action='store_true')
    args = ap.parse_args(argv)
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time(); report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, fn in (('knob', do_knob), ('switch', do_switch), ('toggle', do_toggle), ('vu', do_vu),
                         ('plate', do_plate)):
            if args.only in (None, name):
                fn(args, tmp, report); print('%s done %.1fs' % (name, time.time() - t0))
    if not args.preview:
        do_sheet(args)
        checks(args, report)
    print('TOTAL RENDER TIME %.1f s' % (time.time() - t0))


main()
