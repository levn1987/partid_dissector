# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Leandro Ezequiel Allende

import colorsys
import json
import math
import os
import time
import uuid
from contextlib import contextmanager

import bmesh
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    IntVectorProperty,
    StringProperty,
)
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Color
from mathutils.bvhtree import BVHTree

ATTR_AUTO, ATTR_UV, ATTR_GRP, ATTR_REV = "pid_auto", "pid_uv", "pid_grp", "pid_rev"
COL_AUTO, COL_GRP = "PartID_AutoID", "PartID_Groups"
PALETTE_KEY = "pid_palette"
TOOL_ID = "partid.dissector_tool"

UNASSIGNED_LIN = (0.20, 0.20, 0.22, 1.0)
WELD_PRECISION = 1e5
BASE_CONCAV_SIN = math.sin(math.radians(0.5))
DEFAULT_CREASE_DEG = 95.74
DEFAULT_FILLET_DEG = 0.5
DEFAULT_MIN_FACES = 4
MAX_HISTORY_REVS = 50
CACHE_SAMPLE_COUNT = 128

BASE_PALETTE = (
    (0.92, 0.12, 0.20), (0.06, 0.52, 0.94), (0.14, 0.78, 0.28), (0.98, 0.78, 0.06),
    (0.76, 0.18, 0.88), (0.05, 0.84, 0.84), (0.96, 0.44, 0.08), (0.96, 0.34, 0.68),
    (0.56, 0.90, 0.12), (0.30, 0.22, 0.88), (0.06, 0.50, 0.44), (0.72, 0.40, 0.16),
    (0.45, 0.94, 0.65), (0.82, 0.58, 0.98), (0.98, 0.65, 0.48), (0.48, 0.58, 0.16),
    (0.95, 0.16, 0.48), (0.22, 0.74, 0.98), (0.58, 0.08, 0.26), (0.88, 0.88, 0.35),
    (0.18, 0.36, 0.65), (0.85, 0.28, 0.32), (0.12, 0.65, 0.55), (0.55, 0.32, 0.62),
    (0.98, 0.58, 0.82), (0.62, 0.74, 0.95), (0.80, 0.54, 0.06), (0.32, 0.82, 0.48),
)

GROUP_PALETTE_SRGB = (
    (0.92, 0.15, 0.22), (0.08, 0.55, 0.95), (0.15, 0.80, 0.32), (0.98, 0.78, 0.08),
    (0.78, 0.22, 0.90), (0.06, 0.85, 0.85), (0.96, 0.45, 0.10), (0.96, 0.38, 0.70),
    (0.55, 0.90, 0.15), (0.12, 0.60, 0.52), (0.75, 0.45, 0.20), (0.60, 0.75, 0.98),
)

_GROUP_COUNTS, _HISTORY, _BVH_CACHE = {}, {}, {}
_BUSY = False
_MERGE_ENUM_CACHE = []


# ---------------------------------------------------------------- Viewport & Helpers

def _apply_viewport(context, vivid_view=True):
    if context is None:
        return
    if vivid_view:
        vs = context.scene.view_settings
        try:
            if vs.view_transform != 'Standard':
                vs.view_transform = 'Standard'
            if vs.look != 'None':
                vs.look = 'None'
        except (AttributeError, TypeError, ValueError):
            pass

    if context.area is not None and context.area.type == 'VIEW_3D':
        sp = context.space_data
        if sp is not None and sp.type == 'VIEW_3D':
            sp.shading.type = 'SOLID'
            sp.shading.color_type = 'VERTEX'
            return

    win = context.window
    for a in (win.screen.areas if (win and win.screen) else ()):
        if a.type == 'VIEW_3D':
            for sp in a.spaces:
                if sp.type == 'VIEW_3D':
                    sp.shading.type = 'SOLID'
                    sp.shading.color_type = 'VERTEX'
                    return


def _mesh_object(context):
    obj = context.active_object if context is not None else None
    return obj if obj is not None and obj.type == 'MESH' else None


def _is_editable_mesh(mesh):
    return mesh is not None and (mesh.library is None or mesh.override_library is not None)


def _mesh_key(mesh):
    return mesh.pid_mesh_uid or mesh.name_full


def _ensure_mesh_uid(mesh):
    uid = mesh.pid_mesh_uid
    if not uid or any(m != mesh and m.pid_mesh_uid == uid for m in bpy.data.meshes):
        old_key = _mesh_key(mesh)
        uid = uuid.uuid4().hex
        mesh.pid_mesh_uid = uid
        if not old_key or old_key == mesh.name_full:
            for store in (_GROUP_COUNTS, _HISTORY, _BVH_CACHE):
                if old_key in store and uid not in store:
                    store[uid] = store.pop(old_key)
    return uid


def _find_group(mesh, uid):
    return next((g for g in mesh.pid_groups if g.uid == uid), None)


def _hue_dist(h1, h2):
    d = abs(h1 - h2) % 1.0
    return min(d, 1.0 - d)


def _load_palette(mesh):
    try:
        return [tuple(c) for c in json.loads(mesh.get(PALETTE_KEY, "[]"))]
    except (TypeError, ValueError):
        return []


def _srgb_to_linear(rgb):
    return tuple(Color(rgb).from_srgb_to_scene_linear())


def _linear_to_srgb_rgba(rgba):
    return (*Color(rgba[:3]).from_scene_linear_to_srgb(), rgba[3])


def _next_group_name(mesh, prefix="Group"):
    existing = {g.name for g in mesh.pid_groups}
    n = max(1, mesh.pid_next_uid)
    while f"{prefix} {n}" in existing:
        n += 1
    return f"{prefix} {n}"


def _next_group_color(mesh):
    """Pick a linear RGB color distinct from existing groups and ideally from Auto-ID parts."""
    used_srgb = [tuple(Color(g.color).from_scene_linear_to_srgb()) for g in mesh.pid_groups]
    used_hues = [colorsys.rgb_to_hsv(*c)[0] for c in used_srgb]
    auto_srgb = [tuple(Color(c[:3]).from_scene_linear_to_srgb()) for c in _load_palette(mesh)]
    auto_hues = [colorsys.rgb_to_hsv(*c)[0] for c in auto_srgb]

    def _rgb_dist(a, b):
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    def _min_grp_dist(c):
        return min((_rgb_dist(c, u) for u in used_srgb), default=2.0)

    def _min_hue_dist(h, hues):
        return min((_hue_dist(h, oh) for oh in hues), default=1.0)

    best_c, best_score = None, -1.0
    for c in GROUP_PALETTE_SRGB:
        gd = _min_grp_dist(c)
        if gd < 0.08:
            continue
        score = gd + 0.15 * _min_hue_dist(colorsys.rgb_to_hsv(*c)[0], auto_hues)
        if score > best_score:
            best_score, best_c = score, c
    if best_c is not None:
        return _srgb_to_linear(best_c)

    seq = max(len(mesh.pid_groups), mesh.pid_next_uid)
    best_c, best_score = None, -1.0
    for step in range(96):
        h = ((seq * 0.61803398875) + step * 0.38196601125) % 1.0
        s = 0.72 + 0.26 * (((seq + step) % 4) / 3.0)
        v = 0.65 + 0.33 * ((((seq + step) // 4) % 3) / 2.0)
        c = colorsys.hsv_to_rgb(h, s, v)
        gd = _min_grp_dist(c)
        if gd < 0.08:
            continue
        gh = _min_hue_dist(h, used_hues)
        ah = _min_hue_dist(h, auto_hues)
        score = gd + 0.5 * gh + 0.15 * ah
        if score > best_score:
            best_score, best_c = score, c
            if gd >= 0.25 and gh >= 0.08:
                break
    if best_c is None:
        best_c, best_gd = colorsys.hsv_to_rgb((seq * 0.61803398875) % 1.0, 0.80, 0.88), -1.0
        for step in range(256):
            c = colorsys.hsv_to_rgb(((seq * 0.61803398875) + step * 0.137) % 1.0, 0.78, 0.86)
            gd = _min_grp_dist(c)
            if gd > best_gd:
                best_gd, best_c = gd, c
                if gd >= 0.04:
                    break
    return _srgb_to_linear(best_c)


def _target_collection(context, src_obj):
    """Return an active, non-excluded collection in the current View Layer."""
    vl = context.view_layer

    def _find_lc(layer_col, target_col):
        if layer_col.collection == target_col:
            return layer_col
        for child in layer_col.children:
            hit = _find_lc(child, target_col)
            if hit is not None:
                return hit
        return None

    candidates = [context.collection, *src_obj.users_collection, context.scene.collection]
    for col in candidates:
        if col is None:
            continue
        lc = _find_lc(vl.layer_collection, col)
        if lc is not None and not lc.exclude:
            return col
    return context.scene.collection


def _unhide_mesh_data(mesh):
    if mesh.polygons:
        mesh.polygons.foreach_set("hide", np.zeros(len(mesh.polygons), dtype=bool))
    if mesh.edges:
        mesh.edges.foreach_set("hide", np.zeros(len(mesh.edges), dtype=bool))
    if mesh.vertices:
        mesh.vertices.foreach_set("hide", np.zeros(len(mesh.vertices), dtype=bool))


def _strip_internal_data(mesh):
    for attr_name in (ATTR_AUTO, ATTR_UV, ATTR_GRP, ATTR_REV):
        attr = mesh.attributes.get(attr_name)
        if attr is not None:
            mesh.attributes.remove(attr)
    if PALETTE_KEY in mesh:
        del mesh[PALETTE_KEY]
    mesh.pid_groups.clear()
    mesh.pid_mesh_uid = ""
    mesh.pid_prep_sig = (0, 0, 0)


def _is_prepared(mesh):
    return (
        all(mesh.attributes.get(n) is not None for n in (ATTR_AUTO, ATTR_UV, ATTR_GRP))
        and all(mesh.color_attributes.get(n) is not None for n in (COL_AUTO, COL_GRP))
    )


def _topology_stale(obj, mesh):
    sig = mesh.pid_prep_sig
    if sig[2] <= 0:
        return False
    if obj.mode == 'EDIT':
        bm = bmesh.from_edit_mesh(mesh)
        return (len(bm.verts), len(bm.edges), len(bm.faces)) != (sig[0], sig[1], sig[2])
    return (len(mesh.vertices), len(mesh.edges), len(mesh.polygons)) != (sig[0], sig[1], sig[2])


def _tag_redraw(context):
    wm = context.window_manager if context is not None else bpy.context.window_manager
    for w in (wm.windows if wm else ()):
        for a in w.screen.areas:
            if a.type == 'VIEW_3D':
                a.tag_redraw()


@contextmanager
def _object_mode(obj):
    prev = obj.mode
    if prev != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    try:
        yield
    finally:
        if prev != 'OBJECT' and obj.name in bpy.data.objects and not obj.hide_get():
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode=prev)


def _ensure_edit(obj):
    if obj.mode != 'EDIT':
        bpy.ops.object.mode_set(mode='EDIT')


def _update_edit(mesh):
    bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)


def _flush_update(bm, mesh):
    bm.select_mode = {'FACE'}
    bm.select_flush_mode()
    _update_edit(mesh)
    _refresh_counts_from_bm(mesh, bm)


def _deselect_all(bm):
    for f in bm.faces:
        f.select_set(False)


def _refresh_counts_from_bm(mesh, bm):
    layer = bm.faces.layers.int.get(ATTR_GRP)
    counts = {}
    if layer is not None:
        for f in bm.faces:
            gid = f[layer]
            if gid > 0:
                counts[gid] = counts.get(gid, 0) + 1
    _GROUP_COUNTS[_mesh_key(mesh)] = counts


def _refresh_counts_from_mesh(mesh):
    key = _mesh_key(mesh)
    if mesh.attributes.get(ATTR_GRP) is None or not mesh.polygons:
        _GROUP_COUNTS[key] = {}
        return
    gids = np.empty(len(mesh.polygons), np.int32)
    mesh.attributes[ATTR_GRP].data.foreach_get("value", gids)
    vals, cnts = np.unique(gids[gids > 0], return_counts=True)
    _GROUP_COUNTS[key] = {int(v): int(c) for v, c in zip(vals, cnts)}


def _get_group_count(mesh, uid):
    key = _mesh_key(mesh)
    if key not in _GROUP_COUNTS:
        if mesh.is_editmode:
            _refresh_counts_from_bm(mesh, bmesh.from_edit_mesh(mesh))
        else:
            _refresh_counts_from_mesh(mesh)
    return _GROUP_COUNTS.get(key, {}).get(uid, 0)


def _sample_indices(n):
    return np.linspace(0, n - 1, min(n, CACHE_SAMPLE_COUNT), dtype=np.int64).tolist() if n > 0 else []


# ---------------------------------------------------------------- Vectorized Math Engine

def _unique_int_rows(q):
    n = int(q.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if n == 1:
        return np.zeros(1, dtype=np.int64)

    ncols = int(q.shape[1])
    if ncols == 1:
        key = q[:, 0]
        order = np.argsort(key)
        sk = key[order]
        diff = np.empty(n, dtype=bool)
        diff[0] = True
        diff[1:] = sk[1:] != sk[:-1]
        inv = np.empty(n, dtype=np.int64)
        inv[order] = np.cumsum(diff, dtype=np.int64) - 1
        return inv

    q_min, q_max = q.min(axis=0), q.max(axis=0)
    spans = [int(q_max[j]) - int(q_min[j]) + 1 for j in range(ncols)]
    total_span, fits_int64 = 1, True
    for sp in spans:
        total_span *= sp
        if total_span >= (1 << 63):
            fits_int64 = False
            break

    if fits_int64:
        key = q[:, 0] - np.int64(q_min[0])
        for j in range(1, ncols):
            key = key * np.int64(spans[j]) + (q[:, j] - np.int64(q_min[j]))
        order = np.argsort(key)
        sk = key[order]
        diff = np.empty(n, dtype=bool)
        diff[0] = True
        diff[1:] = sk[1:] != sk[:-1]
    else:
        order = np.lexsort(tuple(q[:, j] for j in range(ncols - 1, -1, -1)))
        sq = q[order]
        diff = np.empty(n, dtype=bool)
        diff[0] = True
        neq = sq[1:, 0] != sq[:-1, 0]
        for j in range(1, ncols):
            neq |= sq[1:, j] != sq[:-1, j]
        diff[1:] = neq

    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.cumsum(diff, dtype=np.int64) - 1
    return inv


def _weld_values(values, precision):
    if values.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    q = np.rint(np.ascontiguousarray(values, dtype=np.float64) * precision).astype(np.int64)
    return _unique_int_rows(q)


def _grouped_edges(keys, next_loop):
    other = keys[next_loop]
    loops = np.flatnonzero(keys != other).astype(np.int64, copy=False)
    n_edges = int(loops.shape[0])
    if n_edges == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty

    k0, k1 = keys[loops], other[loops]
    lo, hi = np.minimum(k0, k1), np.maximum(k0, k1)
    max_key = int(keys.max())

    if max_key < (1 << 31) - 1:
        edge = lo * np.int64(max_key + 1) + hi
        order = np.argsort(edge, kind="stable")
        s_edge = edge[order]
        change = np.empty(n_edges, dtype=bool)
        change[0] = True
        if n_edges > 1:
            change[1:] = s_edge[1:] != s_edge[:-1]
    else:
        order = np.lexsort((hi, lo))
        slo, shi = lo[order], hi[order]
        change = np.empty(n_edges, dtype=bool)
        change[0] = True
        if n_edges > 1:
            change[1:] = (slo[1:] != slo[:-1]) | (shi[1:] != shi[:-1])

    starts = np.flatnonzero(change).astype(np.int64, copy=False)
    counts = np.empty(starts.shape[0], dtype=np.int64)
    if starts.shape[0] > 1:
        counts[:-1] = starts[1:] - starts[:-1]
    counts[-1] = n_edges - starts[-1]
    return np.ascontiguousarray(loops[order], dtype=np.int64), np.ascontiguousarray(starts, dtype=np.int64), counts


def _star_pairs(faces, starts, counts):
    if starts.size == 0 or faces.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    first = np.repeat(faces[starts], counts)
    mask = first != faces
    if not np.any(mask):
        return np.empty((0, 2), dtype=np.int64)
    return np.ascontiguousarray(np.stack((first[mask], faces[mask]), axis=1), dtype=np.int64)


def _label_components(count, pair_arr):
    if count == 0:
        return np.empty(0, dtype=np.int64)
    if pair_arr.size == 0:
        return np.arange(count, dtype=np.int64)

    parent = np.arange(count, dtype=np.int64)
    u = np.ascontiguousarray(pair_arr[:, 0], dtype=np.int64)
    v = np.ascontiguousarray(pair_arr[:, 1], dtype=np.int64)

    while u.size > 0:
        pu, pv = parent[u], parent[v]
        active = pu != pv
        if not np.any(active):
            break
        u, v, pu, pv = u[active], v[active], pu[active], pv[active]
        lo, hi = np.minimum(pu, pv), np.maximum(pu, pv)
        prev_n = int(u.size)

        parent[hi] = lo
        while True:
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt

        if prev_n > 1024:
            rem = parent[u] != parent[v]
            if int(np.count_nonzero(rem)) * 4 > prev_n * 3:
                u, v = u[rem], v[rem]
                np.minimum.at(parent, np.maximum(parent[u], parent[v]), np.minimum(parent[u], parent[v]))
                while True:
                    nxt = parent[parent]
                    if np.array_equal(nxt, parent):
                        break
                    parent = nxt

    _, inverse = np.unique(parent, return_inverse=True)
    return np.ascontiguousarray(inverse, dtype=np.int64).ravel()


def _deduplicate_adjacency(raw_pairs, num_pieces):
    if raw_pairs.size == 0 or num_pieces < 2:
        return np.empty((0, 2), dtype=np.int64)
    diff = raw_pairs[:, 0] != raw_pairs[:, 1]
    if not np.any(diff):
        return np.empty((0, 2), dtype=np.int64)
    valid = raw_pairs[diff]
    lo, hi = np.minimum(valid[:, 0], valid[:, 1]), np.maximum(valid[:, 0], valid[:, 1])
    if num_pieces < (1 << 31):
        uniq = np.unique((lo << 32) | hi)
        return np.ascontiguousarray(np.column_stack((uniq >> 32, uniq & 0xFFFFFFFF)), dtype=np.int64)
    return np.ascontiguousarray(np.unique(np.column_stack((lo, hi)), axis=0), dtype=np.int64)


def _absorb_tiny_pieces(auto_ids, touch_pairs, min_faces):
    """Absorb attached fragments (<= min_faces) into dominant neighbor; protect degree-0 floating parts."""
    if min_faces <= 0 or auto_ids.size == 0 or touch_pairs.size == 0:
        return auto_ids

    num_p = int(auto_ids.max()) + 1
    sizes = np.bincount(auto_ids, minlength=num_p)
    p0, p1 = auto_ids[touch_pairs[:, 0]], auto_ids[touch_pairs[:, 1]]
    diff = p0 != p1
    if not np.any(diff):
        return auto_ids

    neighbors = {}
    for a, b in zip(p0[diff].tolist(), p1[diff].tolist()):
        neighbors.setdefault(a, {})[b] = neighbors.get(a, {}).get(b, 0) + 1
        neighbors.setdefault(b, {})[a] = neighbors.get(b, {}).get(a, 0) + 1

    tiny_ids = [pid for pid in np.flatnonzero((sizes > 0) & (sizes <= min_faces)).tolist() if pid in neighbors]
    if not tiny_ids:
        return auto_ids
    tiny_ids.sort(key=lambda pid: (int(sizes[pid]), pid))

    remap = np.arange(num_p, dtype=np.int64)

    def _resolve(x):
        while remap[x] != x:
            remap[x] = remap[remap[x]]
            x = int(remap[x])
        return x

    for pid in tiny_ids:
        cur = _resolve(pid)
        if sizes[cur] > min_faces:
            continue
        nb_weights = {}
        for raw_nb, w in neighbors.get(cur, {}).items():
            nb = _resolve(raw_nb)
            if nb != cur and sizes[nb] > 0:
                nb_weights[nb] = nb_weights.get(nb, 0) + w
        if not nb_weights:
            continue
        target = max(nb_weights, key=lambda nb: (1 if sizes[nb] > sizes[cur] else 0, nb_weights[nb], int(sizes[nb]), -nb))
        if sizes[target] < sizes[cur]:
            continue
        remap[cur] = target
        sizes[target] += sizes[cur]
        sizes[cur] = 0
        t_nb = neighbors.setdefault(target, {})
        for raw_k, w in neighbors.get(cur, {}).items():
            rk = _resolve(raw_k)
            if rk != target:
                t_nb[rk] = t_nb.get(rk, 0) + w

    resolved = np.array([_resolve(i) for i in range(num_p)], dtype=np.int64)
    _, compact = np.unique(resolved[auto_ids], return_inverse=True)
    return np.ascontiguousarray(compact, dtype=np.int64).ravel()


def _read_uv_array(mesh):
    uv_layer = mesh.uv_layers.active
    n_loops = len(mesh.loops)
    if uv_layer is None or n_loops == 0:
        return None
    uv = np.empty(n_loops * 2, np.float32)
    if hasattr(uv_layer, "uv") and len(uv_layer.uv) == n_loops:
        uv_layer.uv.foreach_get("vector", uv)
    elif hasattr(uv_layer, "data") and len(uv_layer.data) == n_loops:
        uv_layer.data.foreach_get("uv", uv)
    else:
        return None
    return uv.reshape(-1, 2)


def _compute_uv_keys(uv, pos_key):
    uv_f64 = np.asarray(uv, dtype=np.float64)
    valid_uv = np.all(np.isfinite(uv_f64) & (np.abs(uv_f64) < 1e10), axis=1)
    if not np.any(valid_uv):
        return None
    if np.all(valid_uv):
        q_all = np.empty((uv_f64.shape[0], 3), dtype=np.int64)
        q_all[:, :2] = np.rint(uv_f64 * WELD_PRECISION).astype(np.int64)
        q_all[:, 2] = pos_key
        return _unique_int_rows(q_all)

    q_valid = np.empty((int(np.count_nonzero(valid_uv)), 3), dtype=np.int64)
    q_valid[:, :2] = np.rint(uv_f64[valid_uv] * WELD_PRECISION).astype(np.int64)
    q_valid[:, 2] = pos_key[valid_uv]
    valid_keys = _unique_int_rows(q_valid)

    uv_key = np.empty(uv_f64.shape[0], dtype=np.int64)
    uv_key[valid_uv] = valid_keys
    base = int(valid_keys.max()) + 1
    uv_key[~valid_uv] = np.arange(base, base + uv_f64.shape[0] - q_valid.shape[0], dtype=np.int64)
    return uv_key


def _compute_pos_and_uv(mesh, scale):
    n_faces, n_loops, n_verts = len(mesh.polygons), len(mesh.loops), len(mesh.vertices)
    loop_vert = np.empty(n_loops, np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vert)
    loop_vert = loop_vert.astype(np.int64)

    co_f32 = np.empty(n_verts * 3, np.float32)
    mesh.vertices.foreach_get("co", co_f32)
    abs_scale = np.abs(np.array(scale, dtype=np.float64))
    abs_scale[abs_scale < 1e-8] = 1.0
    co = co_f32.reshape(-1, 3).astype(np.float64) * abs_scale

    weld_prec = WELD_PRECISION
    if co.shape[0] > 0:
        diag = float(np.linalg.norm(co.max(axis=0) - co.min(axis=0)))
        if diag > 0.0:
            weld_prec = WELD_PRECISION / diag

    start, total = np.empty(n_faces, np.int32), np.empty(n_faces, np.int32)
    mesh.polygons.foreach_get("loop_start", start)
    mesh.polygons.foreach_get("loop_total", total)
    start, total = start.astype(np.int64), total.astype(np.int64)

    loop_face = np.repeat(np.arange(n_faces, dtype=np.int64), total)
    next_loop = np.arange(n_loops, dtype=np.int64) + 1
    next_loop[start + total - 1] = start

    if n_verts <= n_loops:
        v_used = np.zeros(n_verts, dtype=bool)
        v_used[loop_vert] = True
        if np.all(v_used):
            pos_key = np.ascontiguousarray(_weld_values(co, weld_prec)[loop_vert], dtype=np.int64)
        else:
            remap = np.empty(n_verts, dtype=np.int64)
            remap[v_used] = _weld_values(co[v_used], weld_prec)
            pos_key = np.ascontiguousarray(remap[loop_vert], dtype=np.int64)
    else:
        pos_key = _weld_values(co[loop_vert], weld_prec)

    uv_arr = _read_uv_array(mesh)
    uv_key = _compute_uv_keys(uv_arr, pos_key) if uv_arr is not None else None
    if uv_key is not None:
        uv_loops, uv_starts, uv_counts = _grouped_edges(uv_key, next_loop)
        uv_ids = _label_components(n_faces, _star_pairs(loop_face[uv_loops], uv_starts, uv_counts))
    else:
        uv_ids = None
    return n_faces, abs_scale, loop_face, next_loop, pos_key, uv_ids


def _compute_uv_only_ids(obj):
    with _object_mode(obj):
        mesh = obj.data
        if not mesh.polygons or mesh.uv_layers.active is None:
            return None
        uv_ids = _compute_pos_and_uv(mesh, obj.matrix_world.to_scale())[5]
        return np.ascontiguousarray(uv_ids, dtype=np.int32) if uv_ids is not None else None


def _compute_islands(mesh, scale=(1.0, 1.0, 1.0), crease_deg=DEFAULT_CREASE_DEG, fillet_deg=DEFAULT_FILLET_DEG, use_uv=True, min_faces=DEFAULT_MIN_FACES):
    n_faces, abs_scale, loop_face, next_loop, pos_key, uv_ids = _compute_pos_and_uv(mesh, scale)
    has_uv = uv_ids is not None
    use_uv_eff = bool(use_uv and has_uv)
    min_dot = math.cos(math.radians(float(crease_deg)))

    pos_loops, pos_starts, pos_counts = _grouped_edges(pos_key, next_loop)
    touch_pairs = _star_pairs(loop_face[pos_loops], pos_starts, pos_counts)
    two_face_edges = pos_starts[pos_counts == 2]
    convex_pairs = np.empty((0, 2), dtype=np.int64)

    if two_face_edges.size > 0:
        l1, l2 = pos_loops[two_face_edges], pos_loops[two_face_edges + 1]
        f1, f2 = loop_face[l1], loop_face[l2]
        if use_uv_eff:
            cross_uv = uv_ids[f1] != uv_ids[f2]
            l1, l2, f1, f2 = l1[cross_uv], l2[cross_uv], f1[cross_uv], f2[cross_uv]

        if f1.size > 0:
            opp = (pos_key[l1] < pos_key[next_loop[l1]]) != (pos_key[l2] < pos_key[next_loop[l2]])
            if np.any(opp):
                n_f32, c_f32 = np.empty(n_faces * 3, np.float32), np.empty(n_faces * 3, np.float32)
                mesh.polygons.foreach_get("normal", n_f32)
                mesh.polygons.foreach_get("center", c_f32)

                normal = n_f32.reshape(-1, 3).astype(np.float64) / abs_scale
                n_len = np.linalg.norm(normal, axis=1)
                normal /= np.maximum(n_len, 1e-30)[:, None]
                center = c_f32.reshape(-1, 3).astype(np.float64) * abs_scale

                f1_o, f2_o = f1[opp], f2[opp]
                n1, n2 = normal[f1_o], normal[f2_o]
                delta = center[f2_o] - center[f1_o]
                d_len = np.linalg.norm(delta, axis=1)
                d_hat = delta / np.maximum(d_len, 1e-30)[:, None]

                d1 = np.einsum("ij,ij->i", d_hat, n1)
                d2 = np.einsum("ij,ij->i", -d_hat, n2)
                n_dot = np.einsum("ij,ij->i", n1, n2)

                ok_geom = (n_len[f1_o] > 1e-12) & (n_len[f2_o] > 1e-12) & (d_len > 1e-12) & (n_dot > min_dot)
                ok_conv = (d1 <= BASE_CONCAV_SIN) & (d2 <= BASE_CONCAV_SIN)
                if fillet_deg > 0.5:
                    smooth_dot = math.cos(math.radians(float(fillet_deg)))
                    ok_fillet = (n_dot > smooth_dot) & (
                        np.maximum(d1, d2) <= BASE_CONCAV_SIN + 0.65 * np.linalg.norm(n1 - n2, axis=1)
                    )
                    ok_conv = ok_conv | ok_fillet

                mask = ok_geom & ok_conv
                if np.any(mask):
                    convex_pairs = np.ascontiguousarray(np.stack((f1_o[mask], f2_o[mask]), axis=1), dtype=np.int64)

    if use_uv_eff:
        if convex_pairs.size > 0:
            ip = np.column_stack((uv_ids[convex_pairs[:, 0]], uv_ids[convex_pairs[:, 1]]))
            auto_ids = np.ascontiguousarray(_label_components(int(uv_ids.max()) + 1, ip)[uv_ids], dtype=np.int64)
        else:
            auto_ids = np.ascontiguousarray(uv_ids, dtype=np.int64)
    else:
        auto_ids = _label_components(n_faces, convex_pairs)

    if min_faces > 0:
        auto_ids = _absorb_tiny_pieces(auto_ids, touch_pairs, int(min_faces))

    uv_ids_out = uv_ids if has_uv else auto_ids
    num_pieces = int(auto_ids.max()) + 1 if n_faces > 0 else 0
    sizes = np.bincount(auto_ids, minlength=num_pieces)
    raw_adj = auto_ids[touch_pairs] if touch_pairs.size > 0 else np.empty((0, 2), dtype=np.int64)
    return (
        np.ascontiguousarray(auto_ids, dtype=np.int32),
        np.ascontiguousarray(uv_ids_out, dtype=np.int32),
        sizes,
        _deduplicate_adjacency(raw_adj, num_pieces),
    )


def _island_palette(sizes, neighbor_pairs):
    num_pieces = int(len(sizes))
    if num_pieces == 0:
        return []
    neighbors = [set() for _ in range(num_pieces)]
    for a, b in neighbor_pairs.tolist():
        if a != b:
            neighbors[a].add(b)
            neighbors[b].add(a)

    base_lin = [(*_srgb_to_linear(c), 1.0) for c in BASE_PALETTE]
    base_hue = [colorsys.rgb_to_hsv(*c)[0] for c in BASE_PALETTE]
    chosen_lin, chosen_hue = [None] * num_pieces, [-1.0] * num_pieces
    used_global, base_used, n_base = set(), 0, len(BASE_PALETTE)

    for island in np.argsort(-sizes, kind='stable').tolist():
        nbr_hues = [chosen_hue[n] for n in neighbors[island] if chosen_hue[n] >= 0.0]

        if base_used < n_base:
            best_b, best_bd = -1, -1.0
            for p_i, col in enumerate(BASE_PALETTE):
                key = (round(col[0], 3), round(col[1], 3), round(col[2], 3))
                if key in used_global:
                    continue
                hd = min((_hue_dist(base_hue[p_i], nh) for nh in nbr_hues), default=1.0)
                if hd > best_bd:
                    best_bd, best_b = hd, p_i
                    if hd >= 0.14:
                        break
            if best_b >= 0 and best_bd >= 0.10:
                col = BASE_PALETTE[best_b]
                chosen_lin[island], chosen_hue[island] = base_lin[best_b], base_hue[best_b]
                used_global.add((round(col[0], 3), round(col[1], 3), round(col[2], 3)))
                base_used += 1
                continue

        best_col, best_h, best_hd = None, 0.0, -1.0
        for step in range(64 if len(used_global) < 1000 else 24):
            h = ((island * 0.61803398875) + step * 0.38196601125) % 1.0
            s = 0.72 + 0.26 * (((island + step) % 4) / 3.0)
            v = 0.65 + 0.33 * ((((island + step) // 4) % 3) / 2.0)
            col = colorsys.hsv_to_rgb(h, s, v)
            if (round(col[0], 3), round(col[1], 3), round(col[2], 3)) in used_global:
                continue
            hd = min((_hue_dist(h, nh) for nh in nbr_hues), default=1.0)
            if hd > best_hd:
                best_hd, best_col, best_h = hd, col, h
                if hd >= 0.14:
                    break

        if best_col is None:
            step = 0
            while True:
                h = ((island * 0.61803398875) + step * 0.137) % 1.0
                col = colorsys.hsv_to_rgb(h, 0.75, 0.85)
                if (round(col[0], 3), round(col[1], 3), round(col[2], 3)) not in used_global or step > 256:
                    best_col, best_h = col, h
                    break
                step += 1

        chosen_lin[island] = (*_srgb_to_linear(best_col), 1.0)
        chosen_hue[island] = best_h
        used_global.add((round(best_col[0], 3), round(best_col[1], 3), round(best_col[2], 3)))
    return chosen_lin


# ---------------------------------------------------------------- Color Attributes & Undo

def _ensure_attr(collection, name, dtype, domain):
    a = collection.get(name)
    if a is not None and (a.data_type, a.domain) != (dtype, domain):
        collection.remove(a)
        a = None
    if a is None:
        collection.new(name=name, type=dtype, domain=domain)
    return collection.get(name)


def _sync_colors(mesh):
    if not _is_prepared(mesh) or not mesh.polygons:
        return
    n = len(mesh.polygons)
    gids, auto_ids, total = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32)
    mesh.attributes[ATTR_GRP].data.foreach_get("value", gids)
    mesh.attributes[ATTR_AUTO].data.foreach_get("value", auto_ids)
    mesh.polygons.foreach_get("loop_total", total)

    palette = np.array(_load_palette(mesh) or [UNASSIGNED_LIN], np.float32)
    auto = np.full((n, 4), UNASSIGNED_LIN, np.float32)
    valid = (auto_ids >= 0) & (auto_ids < len(palette))
    auto[valid] = palette[auto_ids[valid]]
    groups = np.full((n, 4), UNASSIGNED_LIN, np.float32)

    for g in mesh.pid_groups:
        mask = gids == g.uid
        if mask.any():
            gc = (*g.color, 1.0)
            auto[mask] = gc
            groups[mask] = gc

    for name, colors in ((COL_AUTO, auto), (COL_GRP, groups)):
        mesh.color_attributes[name].data.foreach_set("color", np.repeat(colors, total, axis=0).ravel())
    _refresh_counts_from_mesh(mesh)
    mesh.update_tag()


def _paint_faces(mesh, bm, faces):
    grp, auto_f = bm.faces.layers.int.get(ATTR_GRP), bm.faces.layers.int.get(ATTR_AUTO)
    auto_l, grp_l = bm.loops.layers.color.get(COL_AUTO), bm.loops.layers.color.get(COL_GRP)
    if None in (grp, auto_f, auto_l, grp_l):
        return
    palette = [_linear_to_srgb_rgba(c) for c in _load_palette(mesh)]
    unassigned = _linear_to_srgb_rgba(UNASSIGNED_LIN)
    grp_col = {g.uid: _linear_to_srgb_rgba((*g.color, 1.0)) for g in mesh.pid_groups}

    for face in faces:
        gc = grp_col.get(face[grp])
        cid = face[auto_f]
        ac = gc or (palette[cid] if 0 <= cid < len(palette) else unassigned)
        gv = gc or unassigned
        for lp in face.loops:
            lp[auto_l], lp[grp_l] = ac, gv


def analyze_mesh(obj):
    global _BUSY
    mesh = obj.data
    if not _is_editable_mesh(mesh):
        return False
    _BUSY = True
    try:
        with _object_mode(obj):
            if not mesh.polygons:
                return False
            key = _ensure_mesh_uid(mesh)
            _BVH_CACHE.pop(key, None)
            auto_ids, uv_ids, sizes, pairs = _compute_islands(
                mesh,
                scale=obj.matrix_world.to_scale(),
                crease_deg=mesh.pid_crease_angle,
                fillet_deg=mesh.pid_fillet_angle,
                use_uv=mesh.pid_use_uv,
                min_faces=mesh.pid_min_faces,
            )
            mesh[PALETTE_KEY] = json.dumps(_island_palette(sizes, pairs))
            for name, values in ((ATTR_AUTO, auto_ids), (ATTR_UV, uv_ids)):
                _ensure_attr(mesh.attributes, name, 'INT', 'FACE').data.foreach_set("value", values)
            _ensure_attr(mesh.attributes, ATTR_GRP, 'INT', 'FACE')
            for name in (COL_AUTO, COL_GRP):
                _ensure_attr(mesh.color_attributes, name, 'BYTE_COLOR', 'CORNER')
            _sync_colors(mesh)
            mesh.color_attributes.active_color = mesh.color_attributes[COL_AUTO]
            mesh.pid_prep_sig = (len(mesh.vertices), len(mesh.edges), len(mesh.polygons))
        return True
    finally:
        _BUSY = False


def _snapshot(mesh):
    return (
        tuple((g.uid, g.name, tuple(g.color), g.is_hidden) for g in mesh.pid_groups),
        mesh.pid_next_uid,
        mesh.pid_active_index,
    )


def _revision(bm):
    layer = bm.faces.layers.int.get(ATTR_REV)
    if layer is None or not bm.faces:
        return 0
    n = len(bm.faces)
    if n <= 25000:
        return max(f[layer] for f in bm.faces)
    bm.faces.ensure_lookup_table()
    idxs = range(0, n, max(1, n // 512))
    return max(max(bm.faces[i][layer] for i in idxs), bm.faces[n - 1][layer])


@contextmanager
def _metadata_change(mesh):
    global _BUSY
    if not mesh.is_editmode:
        yield
        return
    key = _ensure_mesh_uid(mesh)
    history = _HISTORY.setdefault(key, {})
    history[_revision(bmesh.from_edit_mesh(mesh))] = _snapshot(mesh)
    _BUSY = True
    try:
        yield
        if mesh.is_editmode:
            bm = bmesh.from_edit_mesh(mesh)
            layer = bm.faces.layers.int.get(ATTR_REV) or bm.faces.layers.int.new(ATTR_REV)
            new_rev = max(max(history, default=0), _revision(bm)) + 1
            for f in bm.faces:
                f[layer] = new_rev
            history[new_rev] = _snapshot(mesh)
            while len(history) > MAX_HISTORY_REVS:
                history.pop(next(iter(history)))
            _BVH_CACHE.pop(key, None)
            _refresh_counts_from_bm(mesh, bm)
            _update_edit(mesh)
    finally:
        _BUSY = False


@persistent
def _restore_metadata(*_args):
    global _BUSY
    _GROUP_COUNTS.clear()
    _BVH_CACHE.clear()
    for mesh in bpy.data.meshes:
        history = _HISTORY.get(_mesh_key(mesh))
        if not history or not mesh.is_editmode:
            continue
        try:
            bm = bmesh.from_edit_mesh(mesh)
        except (RuntimeError, ValueError):
            continue
        snap = history.get(_revision(bm))
        if snap is None or snap == _snapshot(mesh):
            _refresh_counts_from_bm(mesh, bm)
            continue
        groups, next_uid, active_idx = snap
        _BUSY = True
        try:
            mesh.pid_groups.clear()
            for uid, name, color, is_hid in groups:
                item = mesh.pid_groups.add()
                item.uid, item.name, item.color, item.is_hidden = uid, name, color, is_hid
            mesh.pid_next_uid = next_uid
            mesh.pid_active_index = max(0, min(active_idx, max(0, len(mesh.pid_groups) - 1)))
            _refresh_counts_from_bm(mesh, bm)
        finally:
            _BUSY = False


@persistent
def _clear_history(*_args):
    _HISTORY.clear()
    _GROUP_COUNTS.clear()
    _BVH_CACHE.clear()


@persistent
def _invalidate_counts(_scene, depsgraph):
    if _BUSY:
        return
    for u in depsgraph.updates:
        if u.is_updated_geometry and isinstance(u.id, bpy.types.Mesh):
            key = _mesh_key(u.id)
            _GROUP_COUNTS.pop(key, None)
            _BVH_CACHE.pop(key, None)


def _on_group_edited(group, context):
    if _BUSY:
        return
    mesh = group.id_data
    if mesh.is_editmode:
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.faces.layers.int.get(ATTR_GRP)
        if layer is not None:
            _paint_faces(mesh, bm, [f for f in bm.faces if f[layer] == group.uid])
            _update_edit(mesh)
        history = _HISTORY.get(_mesh_key(mesh), {})
        rev = _revision(bm)
        if rev in history:
            history[rev] = _snapshot(mesh)
    else:
        _sync_colors(mesh)
    if context is not None:
        _tag_redraw(context)


def _get_visible_bvh(mesh, bm):
    bm.verts.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    n_v, n_f = len(bm.verts), len(bm.faces)
    if n_f == 0:
        return None, ()
    vis_indices = tuple(f.index for f in bm.faces if not f.hide)
    if not vis_indices:
        return None, ()

    sample_co = tuple(tuple(bm.verts[i].co) for i in _sample_indices(n_v))
    step = max(1, len(vis_indices) // 512)
    vis_sig = vis_indices[::step] + (vis_indices[-1],)
    cache_key = (n_v, n_f, _revision(bm), len(vis_indices), hash(vis_sig), sample_co)
    key = _mesh_key(mesh)
    cached = _BVH_CACHE.get(key)
    if cached is not None and cached[0] == cache_key:
        return cached[1], cached[2]

    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromPolygons([v.co for v in bm.verts], [[v.index for v in bm.faces[i].verts] for i in vis_indices])
    _BVH_CACHE[key] = (cache_key, tree, vis_indices)
    return tree, vis_indices


def _expand_faces_to_parts(bm, mesh, seed_faces, uv_only=False):
    if not seed_faces:
        return set()
    active_col = mesh.color_attributes.active_color
    active_name = active_col.name if active_col is not None else COL_AUTO
    auto_l, uv_l, grp_l = bm.faces.layers.int.get(ATTR_AUTO), bm.faces.layers.int.get(ATTR_UV), bm.faces.layers.int.get(ATTR_GRP)

    if uv_only and uv_l is not None and mesh.uv_layers.active is not None:
        ids = {f[uv_l] for f in seed_faces}
        return {f.index for f in bm.faces if not f.hide and f[uv_l] in ids}

    if active_name == COL_GRP and grp_l is not None:
        gids = {f[grp_l] for f in seed_faces if f[grp_l] > 0}
        aids = {f[auto_l] for f in seed_faces if f[grp_l] == 0} if auto_l is not None else set()
        return {
            f.index for f in bm.faces
            if not f.hide and ((f[grp_l] in gids) or (f[grp_l] == 0 and auto_l is not None and f[auto_l] in aids))
        }

    if auto_l is None:
        return {f.index for f in seed_faces}
    ids = {f[auto_l] for f in seed_faces}
    return {f.index for f in bm.faces if not f.hide and f[auto_l] in ids}
# ---------------------------------------------------------------- Properties & Polls

class PARTID_PG_Group(bpy.types.PropertyGroup):
    uid: IntProperty(default=1)
    name: StringProperty(name="Name", default="Group", update=_on_group_edited)
    color: FloatVectorProperty(
        name="Color", subtype='COLOR', size=3, min=0.0, max=1.0,
        default=(0.9, 0.2, 0.2), update=_on_group_edited,
    )
    is_hidden: BoolProperty(name="Hidden", default=False)


class _MeshPoll:
    @classmethod
    def poll(cls, context):
        obj = _mesh_object(context)
        if obj is None:
            cls.poll_message_set("Select a mesh object")
            return False
        if not _is_editable_mesh(obj.data):
            cls.poll_message_set("Mesh is linked (make local first)")
            return False
        return True


class _EditMeshPoll:
    @classmethod
    def poll(cls, context):
        obj = _mesh_object(context)
        if obj is None or obj.mode != 'EDIT':
            cls.poll_message_set("Requires Edit Mode")
            return False
        if not _is_editable_mesh(obj.data):
            cls.poll_message_set("Mesh is linked (make local first)")
            return False
        return True


# ---------------------------------------------------------------- Operators

class PARTID_OT_Analyze(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.analyze_mesh"
    bl_label = "Analyze Mesh"
    bl_description = "Analyze mesh geometry and UV islands non-destructively (via Object Mode)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = context.active_object
        t0 = time.perf_counter()
        if not analyze_mesh(obj):
            self.report({'ERROR'}, "Mesh requires at least one face")
            return {'CANCELLED'}
        dt_ms = (time.perf_counter() - t0) * 1000.0
        _apply_viewport(context, vivid_view=obj.data.pid_vivid_view)
        _tag_redraw(context)
        uv_note = " (geometry-only)" if (not obj.data.pid_use_uv or obj.data.uv_layers.active is None) else ""
        self.report({'INFO'}, f"Detected {len(_load_palette(obj.data))} parts in {dt_ms:.1f} ms{uv_note}")
        return {'FINISHED'}


class PARTID_OT_ResetParams(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.reset_params"
    bl_label = "Reset Defaults"
    bl_description = "Reset Crease Angle (95.74°), Fillet Smooth (0.5°) and Min Faces (4)"
    bl_options = {'UNDO'}

    def execute(self, context):
        m = context.active_object.data
        m.pid_crease_angle = DEFAULT_CREASE_DEG
        m.pid_fillet_angle = DEFAULT_FILLET_DEG
        m.pid_min_faces = DEFAULT_MIN_FACES
        return {'FINISHED'}


class PARTID_OT_SwitchView(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.switch_view"
    bl_label = "View"
    attr_name: EnumProperty(items=((COL_AUTO, "Auto-ID", ""), (COL_GRP, "Groups", "")))

    def execute(self, context):
        mesh = context.active_object.data
        attr = mesh.color_attributes.get(self.attr_name)
        if attr is None:
            self.report({'WARNING'}, "Run Analyze Mesh first")
            return {'CANCELLED'}
        mesh.color_attributes.active_color = attr
        idx = mesh.color_attributes.find(self.attr_name)
        if idx >= 0:
            if hasattr(mesh.color_attributes, "active_color_index"):
                mesh.color_attributes.active_color_index = idx
            if hasattr(mesh.color_attributes, "render_color_index"):
                mesh.color_attributes.render_color_index = idx
        _apply_viewport(context, vivid_view=mesh.pid_vivid_view)
        _update_edit(mesh) if mesh.is_editmode else mesh.update_tag()
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_ActivateTool(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.activate_tool"
    bl_label = "Activate Picker"
    bl_description = "Enter Edit Mode picker (Click or Box-Drag full parts | Shift: UV | Ctrl: Subtract | Enter: Group)"

    def execute(self, context):
        obj = context.active_object
        if not _is_prepared(obj.data) and not analyze_mesh(obj):
            self.report({'ERROR'}, "Mesh requires at least one face")
            return {'CANCELLED'}
        _ensure_edit(obj)
        _apply_viewport(context, vivid_view=obj.data.pid_vivid_view)
        context.tool_settings.mesh_select_mode = (False, False, True)
        bpy.ops.wm.tool_set_by_id(name=TOOL_ID, space_type='VIEW_3D')
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_ExitTool(bpy.types.Operator):
    bl_idname = "partid.exit_tool"
    bl_label = "Box Select (Manual Cut)"

    def execute(self, context):
        bpy.ops.wm.tool_set_by_id(name="builtin.select_box", space_type='VIEW_3D')
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_PickIsland(_EditMeshPoll, bpy.types.Operator):
    bl_idname = "partid.pick_island"
    bl_label = "Pick / Box-Pick Parts"
    bl_description = "Click or Drag a box to select complete pieces | Shift: UV | Ctrl: Subtract | Empty: Clear"
    bl_options = {'UNDO'}

    uv_only: BoolProperty(options={'SKIP_SAVE'})
    subtract: BoolProperty(options={'SKIP_SAVE'})

    def _stop_draw(self):
        h = getattr(self, "_handle", None)
        if h is not None:
            bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
            self._handle = None
        if getattr(self, "_area", None) is not None:
            self._area.tag_redraw()

    def _draw_box(self):
        if bpy.context.area != self._area or bpy.context.region != self._region:
            return
        x0, y0 = self._start
        x1, y1 = self._cur
        verts = ((x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0))
        try:
            shader = gpu.shader.from_builtin('UNIFORM_COLOR')
        except ValueError:
            shader = gpu.shader.from_builtin('2D_UNIFORM_COLOR')
        fill = (1.0, 0.30, 0.30, 0.14) if self.subtract else ((0.25, 0.85, 0.45, 0.14) if self.uv_only else (0.30, 0.65, 1.0, 0.14))
        edge = (fill[0], fill[1], fill[2], 0.85)
        gpu.state.blend_set('ALPHA')
        try:
            shader.bind()
            shader.uniform_float("color", fill)
            batch_for_shader(shader, 'TRI_FAN', {"pos": verts}).draw(shader)
            shader.uniform_float("color", edge)
            batch_for_shader(shader, 'LINE_LOOP', {"pos": verts}).draw(shader)
        finally:
            gpu.state.blend_set('NONE')

    def _apply_targets(self, mesh, bm, target_indices):
        if self.subtract:
            final = self._prev_sel - target_indices
        elif mesh.pid_replace_on_click and not self.uv_only:
            final = target_indices
        else:
            final = self._prev_sel | target_indices
        for i, f in enumerate(bm.faces):
            if not f.hide:
                f.select_set(i in final)
        _flush_update(bm, mesh)

    def _point_pick(self, context):
        obj = context.active_object
        mesh = obj.data
        bm = bmesh.from_edit_mesh(mesh)
        bm.faces.ensure_lookup_table()
        tree, vis_indices = _get_visible_bvh(mesh, bm)
        if tree is None:
            return
        origin = view3d_utils.region_2d_to_origin_3d(self._region, self._rv3d, self._start)
        direction = view3d_utils.region_2d_to_vector_3d(self._region, self._rv3d, self._start)
        to_local = obj.matrix_world.inverted_safe()
        hit = tree.ray_cast(to_local @ origin, (to_local.to_3x3() @ direction).normalized())[2]
        if hit is None:
            if not self.subtract and not self.uv_only and self._prev_sel:
                _deselect_all(bm)
                _flush_update(bm, mesh)
            return
        targets = _expand_faces_to_parts(bm, mesh, [bm.faces[vis_indices[hit]]], uv_only=self.uv_only)
        self._apply_targets(mesh, bm, targets)

    def _box_pick(self, context):
        obj = context.active_object
        mesh = obj.data
        w, h = self._region.width, self._region.height
        xmin, xmax = max(0, min(self._start[0], self._cur[0])), min(w, max(self._start[0], self._cur[0]))
        ymin, ymax = max(0, min(self._start[1], self._cur[1])), min(h, max(self._start[1], self._cur[1]))
        if xmax <= xmin:
            xmax = min(w, xmin + 1)
        if ymax <= ymin:
            ymax = min(h, ymin + 1)

        context.tool_settings.mesh_select_mode = (False, False, True)
        with context.temp_override(area=self._area, region=self._region):
            bpy.ops.view3d.select_box(xmin=int(xmin), xmax=int(xmax), ymin=int(ymin), ymax=int(ymax), wait_for_input=False, mode='SET')

        bm = bmesh.from_edit_mesh(mesh)
        bm.faces.ensure_lookup_table()
        touched = [f for f in bm.faces if f.select and not f.hide]
        if not touched:
            if not self.subtract and not self.uv_only and mesh.pid_replace_on_click:
                _deselect_all(bm)
            else:
                for i, f in enumerate(bm.faces):
                    if not f.hide:
                        f.select_set(i in self._prev_sel)
            _flush_update(bm, mesh)
            return
        targets = _expand_faces_to_parts(bm, mesh, touched, uv_only=self.uv_only)
        self._apply_targets(mesh, bm, targets)

    def invoke(self, context, event):
        region, rv3d = context.region, context.region_data
        if region is None or region.type != 'WINDOW' or rv3d is None:
            return {'PASS_THROUGH'}
        obj = context.active_object
        if not _is_prepared(obj.data) and not analyze_mesh(obj):
            return {'CANCELLED'}
        bm = bmesh.from_edit_mesh(obj.data)
        self._prev_sel = {f.index for f in bm.faces if f.select and not f.hide}
        self._start = (event.mouse_region_x, event.mouse_region_y)
        self._cur, self._dragging = self._start, False
        self._area, self._region, self._rv3d, self._handle = context.area, region, rv3d, None
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'MOUSEMOVE':
            self._cur = (event.mouse_region_x, event.mouse_region_y)
            if not self._dragging and (abs(self._cur[0] - self._start[0]) > 4 or abs(self._cur[1] - self._start[1]) > 4):
                self._dragging = True
                self._handle = bpy.types.SpaceView3D.draw_handler_add(self._draw_box, (), 'WINDOW', 'POST_PIXEL')
            self._area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            self._stop_draw()
            self._box_pick(context) if self._dragging else self._point_pick(context)
            return {'FINISHED'}
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self._stop_draw()
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


class PARTID_OT_ExpandSelection(_EditMeshPoll, bpy.types.Operator):
    bl_idname = "partid.expand_selection"
    bl_label = "Expand"
    bl_description = "Expand partially selected faces/edges/verts into complete pieces/groups"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        if not super().poll(context):
            return False
        m = context.active_object.data
        return m.total_face_sel > 0 or m.total_edge_sel > 0 or m.total_vert_sel > 0

    def execute(self, context):
        mesh = context.active_object.data
        if not _is_prepared(mesh):
            self.report({'WARNING'}, "Run Analyze Mesh first")
            return {'CANCELLED'}
        bm = bmesh.from_edit_mesh(mesh)
        bm.faces.ensure_lookup_table()
        touched = [f for f in bm.faces if not f.hide and (f.select or any(v.select for v in f.verts))]
        if not touched:
            return {'CANCELLED'}
        context.tool_settings.mesh_select_mode = (False, False, True)
        targets = _expand_faces_to_parts(bm, mesh, touched, uv_only=False)
        for i, f in enumerate(bm.faces):
            if not f.hide and i in targets:
                f.select_set(True)
        _flush_update(bm, mesh)
        return {'FINISHED'}


class PARTID_OT_NewGroup(_EditMeshPoll, bpy.types.Operator):
    bl_idname = "partid.new_group_popup"
    bl_label = "+ Group"
    bl_options = {'UNDO'}

    grp_name: StringProperty(name="Name", default="Group")
    grp_color: FloatVectorProperty(name="Color", subtype='COLOR', size=3, min=0.0, max=1.0, default=(0.9, 0.2, 0.2))

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.active_object.data.total_face_sel > 0

    def invoke(self, context, event):
        mesh = context.active_object.data
        self.grp_name = _next_group_name(mesh)
        self.grp_color = _next_group_color(mesh)
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context):
        sp = self.layout.split(factor=0.35)
        sp.label(text="Name")
        row = sp.row()
        row.activate_init = True
        row.prop(self, "grp_name", text="")
        self.layout.use_property_split = True
        self.layout.prop(self, "grp_color")

    def execute(self, context):
        mesh = context.active_object.data
        bm = bmesh.from_edit_mesh(mesh)
        if not any(f.select for f in bm.faces):
            return {'CANCELLED'}
        with _metadata_change(mesh):
            layer = bm.faces.layers.int.get(ATTR_GRP) or bm.faces.layers.int.new(ATTR_GRP)
            faces = [f for f in bm.faces if f.select]
            uid = mesh.pid_next_uid
            mesh.pid_next_uid = uid + 1
            item = mesh.pid_groups.add()
            item.uid, item.name, item.color, item.is_hidden = (
                uid, self.grp_name.strip() or f"Group {uid}", self.grp_color, mesh.pid_auto_hide_confirm
            )
            mesh.pid_active_index = len(mesh.pid_groups) - 1
            for f in faces:
                f[layer] = uid
                if mesh.pid_auto_hide_confirm:
                    f.hide_set(True)
            _paint_faces(mesh, bm, faces)
            _deselect_all(bm)
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_AssignToGroup(_EditMeshPoll, bpy.types.Operator):
    bl_idname = "partid.assign_to_group"
    bl_label = "Add to Group"
    bl_description = "Assign selected faces to this group"
    bl_options = {'UNDO'}
    uid: IntProperty(options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.active_object.data.total_face_sel > 0

    def execute(self, context):
        mesh = context.active_object.data
        grp = _find_group(mesh, self.uid)
        if grp is None:
            return {'CANCELLED'}
        bm = bmesh.from_edit_mesh(mesh)
        if not any(f.select for f in bm.faces):
            return {'CANCELLED'}
        with _metadata_change(mesh):
            layer = bm.faces.layers.int.get(ATTR_GRP) or bm.faces.layers.int.new(ATTR_GRP)
            faces = [f for f in bm.faces if f.select]
            for f in faces:
                f[layer] = self.uid
            if mesh.pid_auto_hide_confirm:
                grp.is_hidden = True
            for f in bm.faces:
                if f[layer] == self.uid:
                    f.hide_set(grp.is_hidden)
                    if grp.is_hidden:
                        f.select_set(False)
            _paint_faces(mesh, bm, faces)
            _deselect_all(bm)
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_UnassignSelected(_EditMeshPoll, bpy.types.Operator):
    bl_idname = "partid.unassign_selected"
    bl_label = "Unassign"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.active_object.data.total_face_sel > 0

    def execute(self, context):
        mesh = context.active_object.data
        bm = bmesh.from_edit_mesh(mesh)
        if not any(f.select for f in bm.faces):
            return {'CANCELLED'}
        with _metadata_change(mesh):
            layer = bm.faces.layers.int.get(ATTR_GRP) or bm.faces.layers.int.new(ATTR_GRP)
            faces = [f for f in bm.faces if f.select]
            for f in faces:
                f[layer] = 0
                f.hide_set(False)
            _paint_faces(mesh, bm, faces)
            _deselect_all(bm)
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_SelectGroupFaces(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.select_group_faces"
    bl_label = "Select Group Faces"
    bl_description = "Click: Select | Shift+Click: Add | Ctrl+Click: Subtract"
    bl_options = {'UNDO'}
    uid: IntProperty(options={'HIDDEN'})
    extend: BoolProperty(default=False, options={'SKIP_SAVE'})
    subtract: BoolProperty(default=False, options={'SKIP_SAVE'})

    def invoke(self, context, event):
        self.extend, self.subtract = bool(event.shift), bool(event.ctrl)
        return self.execute(context)

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        grp = _find_group(mesh, self.uid)
        if grp is None:
            return {'CANCELLED'}
        _ensure_edit(obj)
        _apply_viewport(context, vivid_view=mesh.pid_vivid_view)
        cnt = 0
        with _metadata_change(mesh):
            if not self.subtract:
                grp.is_hidden = False
            mesh.pid_active_index = next((i for i, g in enumerate(mesh.pid_groups) if g.uid == self.uid), 0)
            bm = bmesh.from_edit_mesh(mesh)
            layer = bm.faces.layers.int.get(ATTR_GRP)
            if not self.extend and not self.subtract:
                _deselect_all(bm)
            for f in bm.faces:
                if layer is not None and f[layer] == self.uid:
                    if not self.subtract:
                        f.hide_set(False)
                    f.select_set(not self.subtract)
                    cnt += 1
            _flush_update(bm, mesh)
        if cnt == 0:
            self.report({'INFO'}, f"'{grp.name}' has 0 faces")
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_ToggleVis(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.toggle_vis"
    bl_label = "Show / Hide"
    bl_options = {'UNDO'}
    uid: IntProperty(options={'HIDDEN'})

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        grp = _find_group(mesh, self.uid)
        if grp is None:
            return {'CANCELLED'}
        _ensure_edit(obj)
        with _metadata_change(mesh):
            grp.is_hidden = not grp.is_hidden
            bm = bmesh.from_edit_mesh(mesh)
            layer = bm.faces.layers.int.get(ATTR_GRP)
            if layer is not None:
                for f in bm.faces:
                    if f[layer] == self.uid:
                        f.hide_set(grp.is_hidden)
                        if grp.is_hidden:
                            f.select_set(False)
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_EditGroup(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.edit_group_popup"
    bl_label = "Edit Group"
    bl_options = {'UNDO'}
    uid: IntProperty(options={'HIDDEN'})
    grp_name: StringProperty(name="Name")
    grp_color: FloatVectorProperty(name="Color", subtype='COLOR', size=3, min=0.0, max=1.0)

    def invoke(self, context, event):
        grp = _find_group(context.active_object.data, self.uid)
        if grp is None:
            return {'CANCELLED'}
        self.grp_name, self.grp_color = grp.name, grp.color
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context):
        self.layout.use_property_split = True
        self.layout.prop(self, "grp_name")
        self.layout.prop(self, "grp_color")

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        grp = _find_group(mesh, self.uid)
        if grp is None:
            return {'CANCELLED'}
        _ensure_edit(obj)
        with _metadata_change(mesh):
            grp.name, grp.color = self.grp_name.strip() or grp.name, self.grp_color
            bm = bmesh.from_edit_mesh(mesh)
            layer = bm.faces.layers.int.get(ATTR_GRP)
            if layer is not None:
                _paint_faces(mesh, bm, [f for f in bm.faces if f[layer] == self.uid])
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


def _merge_target_items(self, context):
    _MERGE_ENUM_CACHE.clear()
    obj = _mesh_object(context)
    if obj is not None:
        for g in obj.data.pid_groups:
            if g.uid != self.src_uid:
                _MERGE_ENUM_CACHE.append((str(g.uid), g.name, f"Merge into {g.name}"))
    if not _MERGE_ENUM_CACHE:
        _MERGE_ENUM_CACHE.append(('0', "(No other groups)", ""))
    return _MERGE_ENUM_CACHE


class PARTID_OT_MergeGroup(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.merge_group"
    bl_label = "Merge Group"
    bl_options = {'UNDO'}
    src_uid: IntProperty(options={'HIDDEN'})
    target_uid: EnumProperty(name="Merge into", items=_merge_target_items)

    def invoke(self, context, event):
        mesh = context.active_object.data
        if len(mesh.pid_groups) < 2 or _find_group(mesh, self.src_uid) is None:
            self.report({'INFO'}, "Need at least 2 groups to merge")
            return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self, width=300)

    def execute(self, context):
        dst_uid = int(self.target_uid)
        if dst_uid <= 0 or dst_uid == self.src_uid:
            return {'CANCELLED'}
        obj = context.active_object
        mesh = obj.data
        dst = _find_group(mesh, dst_uid)
        if dst is None:
            return {'CANCELLED'}
        _ensure_edit(obj)
        with _metadata_change(mesh):
            bm = bmesh.from_edit_mesh(mesh)
            layer = bm.faces.layers.int.get(ATTR_GRP)
            moved = []
            for f in bm.faces:
                if layer is not None and f[layer] == self.src_uid:
                    f[layer] = dst_uid
                    f.hide_set(dst.is_hidden)
                    moved.append(f)
            idx = next((i for i, g in enumerate(mesh.pid_groups) if g.uid == self.src_uid), None)
            if idx is not None:
                mesh.pid_groups.remove(idx)
            mesh.pid_active_index = next((i for i, g in enumerate(mesh.pid_groups) if g.uid == dst_uid), 0)
            _paint_faces(mesh, bm, moved)
            _deselect_all(bm)
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_SplitGroupByUV(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.split_group_uv"
    bl_label = "Split UV"
    bl_description = "Split active group into separate groups per stacked-safe UV island"
    bl_options = {'UNDO'}
    uid: IntProperty(options={'HIDDEN'})

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        grp = _find_group(mesh, self.uid)
        if grp is None or mesh.uv_layers.active is None:
            self.report({'WARNING'}, "Mesh has no active UV map")
            return {'CANCELLED'}
        _ensure_edit(obj)
        uv_ids = _compute_uv_only_ids(obj)
        if uv_ids is None:
            self.report({'WARNING'}, "Mesh has no valid UV coordinates")
            return {'CANCELLED'}

        bm = bmesh.from_edit_mesh(mesh)
        bm.faces.ensure_lookup_table()
        g_layer = bm.faces.layers.int.get(ATTR_GRP)
        if g_layer is None:
            self.report({'WARNING'}, "Run Analyze Mesh first")
            return {'CANCELLED'}

        uv_list, by_uv = uv_ids.tolist(), {}
        for i, f in enumerate(bm.faces):
            if f[g_layer] == self.uid:
                by_uv.setdefault(uv_list[i], []).append(f)
        if len(by_uv) <= 1:
            self.report({'INFO'}, "Single UV island (use Box Select 'B' to cut manually)")
            return {'CANCELLED'}

        ordered = sorted(by_uv.values(), key=len, reverse=True)
        existing_names = {g.name for g in mesh.pid_groups}
        with _metadata_change(mesh):
            for idx_p, faces in enumerate(ordered[1:], start=2):
                new_uid = mesh.pid_next_uid
                mesh.pid_next_uid = new_uid + 1
                suffix = idx_p
                while f"{grp.name}_{suffix}" in existing_names:
                    suffix += 1
                name = f"{grp.name}_{suffix}"
                existing_names.add(name)
                color = _next_group_color(mesh)
                item = mesh.pid_groups.add()
                item.uid, item.name, item.color, item.is_hidden = new_uid, name, color, grp.is_hidden
                for f in faces:
                    f[g_layer] = new_uid
                _paint_faces(mesh, bm, faces)
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_DeleteGroup(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.delete_group"
    bl_label = "Delete Group"
    bl_options = {'UNDO'}
    uid: IntProperty(options={'HIDDEN'})

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        if _find_group(mesh, self.uid) is None:
            return {'CANCELLED'}
        _ensure_edit(obj)
        with _metadata_change(mesh):
            bm = bmesh.from_edit_mesh(mesh)
            layer = bm.faces.layers.int.get(ATTR_GRP)
            faces = [f for f in bm.faces if layer is not None and f[layer] == self.uid]
            for f in faces:
                f[layer] = 0
                f.hide_set(False)
                f.select_set(False)
            idx = next((i for i, g in enumerate(mesh.pid_groups) if g.uid == self.uid), None)
            if idx is not None:
                mesh.pid_groups.remove(idx)
                mesh.pid_active_index = max(0, min(mesh.pid_active_index, max(0, len(mesh.pid_groups) - 1)))
            _paint_faces(mesh, bm, faces)
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_ClearGroups(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.clear_groups"
    bl_label = "Clear All Groups"
    bl_options = {'UNDO'}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        if not mesh.pid_groups:
            return {'CANCELLED'}
        _ensure_edit(obj)
        with _metadata_change(mesh):
            bm = bmesh.from_edit_mesh(mesh)
            layer = bm.faces.layers.int.get(ATTR_GRP)
            if layer is not None:
                for f in bm.faces:
                    f[layer] = 0
                    f.hide_set(False)
                    f.select_set(False)
            mesh.pid_groups.clear()
            mesh.pid_active_index = 0
            _paint_faces(mesh, bm, bm.faces)
            if mesh.color_attributes.get(COL_AUTO) is not None:
                mesh.color_attributes.active_color = mesh.color_attributes[COL_AUTO]
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_RevealMode(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.reveal_mode"
    bl_label = "Visibility"
    bl_options = {'UNDO'}
    mode: EnumProperty(items=(('ALL', "All", ""), ('FREE', "Unassigned", "")))

    def execute(self, context):
        obj = context.active_object
        mesh = obj.data
        _ensure_edit(obj)
        with _metadata_change(mesh):
            bm = bmesh.from_edit_mesh(mesh)
            layer = bm.faces.layers.int.get(ATTR_GRP)
            if self.mode == 'ALL':
                for g in mesh.pid_groups:
                    g.is_hidden = False
                for f in bm.faces:
                    f.hide_set(False)
            else:
                for g in mesh.pid_groups:
                    g.is_hidden = True
                for f in bm.faces:
                    hide = (f[layer] if layer is not None else 0) != 0
                    f.hide_set(hide)
                    if hide:
                        f.select_set(False)
            _flush_update(bm, mesh)
        _tag_redraw(context)
        return {'FINISHED'}


class PARTID_OT_MakeExportCopy(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.make_export_copy"
    bl_label = "Export Copy"
    bl_description = "Create a clean duplicate (Vertex Color / Material IDs / Split Objects) without altering your working mesh"
    bl_options = {'REGISTER', 'UNDO'}

    source: EnumProperty(
        name="Source",
        items=(
            ('AUTO_OR_GROUPS', "Groups (or Auto-ID)", "Export Groups if any exist, otherwise Auto-ID"),
            ('AUTO', "Auto-ID", "Export Groups + all remaining Auto-ID parts"),
        ),
        default='AUTO_OR_GROUPS',
    )
    output_mode: EnumProperty(
        name="Output",
        items=(
            ('VERTEX', "Single Vertex Color", "Keep 1 clean Color Attribute at index 0 (Painter / Marmoset / GLB)"),
            ('MATERIALS', "ID Materials", "Assign unique flat Material IDs (FBX / Unreal / Painter Material ID)"),
            ('OBJECTS', "Split to Objects", "Separate into named objects in a new collection (Rigging / Bake by Name)"),
        ),
        default='VERTEX',
    )

    @classmethod
    def poll(cls, context):
        return super().poll(context) and _is_prepared(context.active_object.data)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=320)

    def _split_to_objects(self, context, src_obj, src_mesh, dst_obj, dst_mesh, use_groups, col, local_sp):
        n_polys = len(dst_mesh.polygons)
        gids = np.zeros(n_polys, dtype=np.int32)
        aids = np.zeros(n_polys, dtype=np.int32)
        dst_mesh.attributes[ATTR_GRP].data.foreach_get("value", gids)
        dst_mesh.attributes[ATTR_AUTO].data.foreach_get("value", aids)

        grp_names = {g.uid: g.name for g in src_mesh.pid_groups}
        keys = []
        if use_groups:
            for uid in np.unique(gids).tolist():
                keys.append((True, int(uid), grp_names.get(int(uid), "Unassigned") if uid > 0 else "Unassigned"))
        else:
            for uid in np.unique(gids[gids > 0]).tolist():
                keys.append((True, int(uid), grp_names.get(int(uid), f"Group_{uid}")))
            free_aids = np.unique(aids[gids == 0]).tolist() if np.any(gids == 0) else []
            for aid in free_aids:
                keys.append((False, int(aid), f"Part_{int(aid):03d}"))

        if len(keys) > 300:
            bpy.data.objects.remove(dst_obj, do_unlink=True)
            bpy.data.meshes.remove(dst_mesh)
            self.report({'WARNING'}, "Too many pieces (>300) for Split to Objects; use Groups or raise Min Faces")
            return {'CANCELLED'}

        parts_col = bpy.data.collections.new(f"{src_obj.name}_Parts")
        col.children.link(parts_col)
        parts_col.objects.link(dst_obj)
        if local_sp is not None:
            dst_obj.local_view_set(local_sp, True)

        bpy.ops.object.select_all(action='DESELECT')
        dst_obj.select_set(True)
        context.view_layer.objects.active = dst_obj

        created_objs = []
        if len(keys) > 1:
            bpy.ops.object.mode_set(mode='EDIT')
            for is_grp, kid, label in keys[:-1]:
                bm = bmesh.from_edit_mesh(dst_obj.data)
                g_l = bm.faces.layers.int.get(ATTR_GRP)
                a_l = bm.faces.layers.int.get(ATTR_AUTO)
                _deselect_all(bm)
                for f in bm.faces:
                    if is_grp:
                        hit = (g_l is not None and f[g_l] == kid)
                    else:
                        hit = ((g_l is None or f[g_l] == 0) and a_l is not None and f[a_l] == kid)
                    if hit:
                        f.select_set(True)
                _update_edit(dst_obj.data)
                before = set(parts_col.objects)
                bpy.ops.mesh.separate(type='SELECTED')
                for o in parts_col.objects:
                    if o not in before:
                        o.name = f"{src_obj.name}_{label}"
                        o.data.name = o.name
                        created_objs.append(o)
            bpy.ops.object.mode_set(mode='OBJECT')

        last_label = keys[-1][2] if keys else "Part"
        dst_obj.name = f"{src_obj.name}_{last_label}"
        dst_obj.data.name = dst_obj.name
        created_objs.append(dst_obj)

        bpy.ops.object.select_all(action='DESELECT')
        for o in created_objs:
            _strip_internal_data(o.data)
            while o.data.color_attributes:
                o.data.color_attributes.remove(o.data.color_attributes[0])
            o.data.update()
            if local_sp is not None:
                o.local_view_set(local_sp, True)
            o.select_set(True)
        context.view_layer.objects.active = dst_obj
        self.report({'INFO'}, f"Split into {len(created_objs)} objects in '{parts_col.name}'")
        return {'FINISHED'}

    def execute(self, context):
        src_obj = context.active_object
        if src_obj.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        src_mesh = src_obj.data
        n_polys = len(src_mesh.polygons)
        if n_polys == 0:
            return {'CANCELLED'}

        col = _target_collection(context, src_obj)
        sp = context.space_data
        local_sp = sp if (sp is not None and sp.type == 'VIEW_3D' and sp.local_view is not None) else None
        use_groups = (self.source == 'AUTO_OR_GROUPS') and bool(src_mesh.pid_groups)

        dst_mesh = src_mesh.copy()
        dst_mesh.name = f"{src_mesh.name}_PartID"
        _unhide_mesh_data(dst_mesh)
        dst_obj = src_obj.copy()
        dst_obj.name = f"{src_obj.name}_PartID"
        dst_obj.data = dst_mesh

        if self.output_mode == 'OBJECTS':
            return self._split_to_objects(context, src_obj, src_mesh, dst_obj, dst_mesh, use_groups, col, local_sp)

        if self.output_mode == 'VERTEX':
            src_col = dst_mesh.color_attributes.get(COL_GRP if use_groups else COL_AUTO)
            if src_col is not None and len(dst_mesh.loops) > 0:
                flat = np.empty(len(dst_mesh.loops) * 4, np.float32)
                src_col.data.foreach_get("color", flat)
            else:
                flat = None
            while dst_mesh.color_attributes:
                dst_mesh.color_attributes.remove(dst_mesh.color_attributes[0])
            out_col = dst_mesh.color_attributes.new(name="PartID", type='BYTE_COLOR', domain='CORNER')
            if flat is not None:
                out_col.data.foreach_set("color", flat)
            dst_mesh.color_attributes.active_color = out_col
            if hasattr(dst_mesh.color_attributes, "active_color_index"):
                dst_mesh.color_attributes.active_color_index = 0
            if hasattr(dst_mesh.color_attributes, "render_color_index"):
                dst_mesh.color_attributes.render_color_index = 0
        else:
            used_mat_names = set()

            def _get_or_make_mat(name, rgba):
                mat = bpy.data.materials.get(name)
                if (
                    mat is None
                    or mat.name in used_mat_names
                    or any(abs(mat.diffuse_color[i] - rgba[i]) > 1e-3 for i in range(3))
                ):
                    mat = bpy.data.materials.new(name=name)
                mat.diffuse_color = rgba
                used_mat_names.add(mat.name)
                try:
                    mat.use_nodes = True
                except (AttributeError, TypeError):
                    pass
                if getattr(mat, "use_nodes", False) and mat.node_tree:
                    for node in mat.node_tree.nodes:
                        if node.type == 'BSDF_PRINCIPLED' and "Base Color" in node.inputs:
                            node.inputs["Base Color"].default_value = rgba
                            break
                return mat

            dst_mesh.materials.clear()
            gids = np.zeros(n_polys, dtype=np.int32)
            dst_mesh.attributes[ATTR_GRP].data.foreach_get("value", gids)
            if use_groups:
                slots = {0: 0}
                dst_mesh.materials.append(_get_or_make_mat("PartID_Unassigned", UNASSIGNED_LIN))
                for g in dst_mesh.pid_groups:
                    slots[g.uid] = len(dst_mesh.materials)
                    dst_mesh.materials.append(_get_or_make_mat(f"PartID_{g.name}", (*g.color, 1.0)))
                poly_mats = np.array([slots.get(int(u), 0) for u in gids], dtype=np.int32)
            else:
                aids = np.zeros(n_polys, dtype=np.int32)
                dst_mesh.attributes[ATTR_AUTO].data.foreach_get("value", aids)
                pal = _load_palette(dst_mesh)
                grp_slots, auto_slots = {}, {}
                for g in dst_mesh.pid_groups:
                    if np.any(gids == g.uid):
                        grp_slots[g.uid] = len(dst_mesh.materials)
                        dst_mesh.materials.append(_get_or_make_mat(f"PartID_{g.name}", (*g.color, 1.0)))
                free_mask = gids == 0
                if np.any(free_mask):
                    for pid in np.unique(aids[free_mask]).tolist():
                        rgba = pal[pid] if 0 <= pid < len(pal) else UNASSIGNED_LIN
                        auto_slots[pid] = len(dst_mesh.materials)
                        dst_mesh.materials.append(_get_or_make_mat(f"PartID_Auto_{pid:03d}", rgba))
                poly_mats = np.array(
                    [grp_slots[int(u)] if int(u) in grp_slots else auto_slots.get(int(a), 0) for u, a in zip(gids, aids)],
                    dtype=np.int32,
                )
            dst_mesh.polygons.foreach_set("material_index", poly_mats)
            while dst_mesh.color_attributes:
                dst_mesh.color_attributes.remove(dst_mesh.color_attributes[0])

        _strip_internal_data(dst_mesh)
        dst_mesh.update()
        col.objects.link(dst_obj)
        if local_sp is not None:
            dst_obj.local_view_set(local_sp, True)
        bpy.ops.object.select_all(action='DESELECT')
        dst_obj.select_set(True)
        context.view_layer.objects.active = dst_obj
        self.report({'INFO'}, f"Created '{dst_obj.name}' ready for export")
        return {'FINISHED'}


def _default_bake_path(obj_name):
    if bpy.data.filepath:
        return f"//{obj_name}_PartID.png"
    home = os.path.expanduser("~")
    desktop = os.path.join(home, "Desktop")
    base_dir = desktop if os.path.isdir(desktop) else home
    return os.path.join(base_dir, f"{obj_name}_PartID.png")


class PARTID_OT_BakeIDMap(_MeshPoll, bpy.types.Operator):
    bl_idname = "partid.bake_id_map"
    bl_label = "Bake ID Map (.png)"
    bl_description = "Bake flat unlit 2D Color ID texture (Cycles EMIT 1-sample) for Photoshop / Krita / Substance"

    source: EnumProperty(
        name="Source",
        items=(
            ('AUTO_OR_GROUPS', "Groups (or Auto-ID)", "Bake Groups if any exist, otherwise Auto-ID"),
            ('AUTO', "Auto-ID", "Bake Groups + all remaining Auto-ID parts"),
        ),
        default='AUTO_OR_GROUPS',
    )
    resolution: EnumProperty(
        name="Resolution",
        items=(('1024', "1024 x 1024", ""), ('2048', "2048 x 2048", ""), ('4096', "4096 x 4096", "")),
        default='2048',
    )
    margin: IntProperty(name="Padding (px)", default=8, min=0, max=64)
    filepath: StringProperty(name="Output PNG", subtype='FILE_PATH', default="", options={'SKIP_SAVE'})
    open_folder: BoolProperty(name="Open Output Folder", default=True)

    @classmethod
    def poll(cls, context):
        if not super().poll(context):
            return False
        m = context.active_object.data
        return _is_prepared(m) and m.uv_layers.active is not None

    def invoke(self, context, event):
        self.filepath = _default_bake_path(context.active_object.name)
        return context.window_manager.invoke_props_dialog(self, width=360)

    def execute(self, context):
        obj = context.active_object
        scene = context.scene
        mesh = obj.data
        n_polys = len(mesh.polygons)
        if n_polys == 0 or mesh.uv_layers.active is None:
            return {'CANCELLED'}

        raw_path = self.filepath.strip() or _default_bake_path(obj.name)
        abs_path = bpy.path.abspath(raw_path)
        if not abs_path.lower().endswith(".png"):
            abs_path += ".png"
        parent_dir = os.path.dirname(abs_path)

        prev_mode = obj.mode
        if prev_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        prev_engine = scene.render.engine
        try:
            scene.render.engine = 'CYCLES'
        except TypeError:
            if prev_mode != 'OBJECT':
                bpy.ops.object.mode_set(mode=prev_mode)
            self.report({'ERROR'}, "Cycles render engine is required for Bake ID Map")
            return {'CANCELLED'}

        use_groups = (self.source == 'AUTO_OR_GROUPS') and bool(mesh.pid_groups)
        attr_name = COL_GRP if use_groups else COL_AUTO
        res = int(self.resolution)

        prev_vt, prev_look = scene.view_settings.view_transform, scene.view_settings.look
        prev_sel = list(context.selected_objects)
        prev_active = context.active_object
        prev_bake_margin = scene.render.bake.margin
        prev_bake_mtype = getattr(scene.render.bake, "margin_type", None)
        prev_bake_sel = scene.render.bake.use_selected_to_active
        prev_bake_clr = scene.render.bake.use_clear
        prev_samples = scene.cycles.samples
        prev_adapt = getattr(scene.cycles, "use_adaptive_sampling", None)
        prev_denoise = getattr(scene.cycles, "use_denoising", None)
        prev_btype = scene.cycles.bake_type
        prev_target = getattr(scene.render.bake, "target", None)

        temp_mat = temp_obj = temp_mesh = None
        saved_ok = False
        missing_parts = 0
        try:
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            img_name = f"{obj.name}_PartID_Bake"
            old_img = bpy.data.images.get(img_name)
            if old_img is not None:
                bpy.data.images.remove(old_img)
            img = bpy.data.images.new(name=img_name, width=res, height=res, alpha=False, float_buffer=False)
            img.colorspace_settings.name = 'sRGB'

            temp_mat = bpy.data.materials.new(name="__PartID_TempBakeMat")
            try:
                temp_mat.use_nodes = True
            except (AttributeError, TypeError):
                pass
            nt = temp_mat.node_tree
            nt.nodes.clear()
            n_attr = nt.nodes.new("ShaderNodeAttribute")
            n_attr.attribute_name = attr_name
            n_emit = nt.nodes.new("ShaderNodeEmission")
            n_emit.inputs["Strength"].default_value = 1.0
            n_out = nt.nodes.new("ShaderNodeOutputMaterial")
            n_img = nt.nodes.new("ShaderNodeTexImage")
            n_img.image = img
            n_img.select = True
            nt.nodes.active = n_img
            nt.links.new(n_attr.outputs["Color"], n_emit.inputs["Color"])
            nt.links.new(n_emit.outputs["Emission"], n_out.inputs["Surface"])

            # Bake a throwaway copy: the real object, its material slots and its visibility stay untouched
            temp_mesh = mesh.copy()
            temp_obj = obj.copy()
            temp_obj.data = temp_mesh
            scene.collection.objects.link(temp_obj)
            temp_obj.hide_viewport = temp_obj.hide_render = temp_obj.hide_select = False
            temp_obj.hide_set(False)
            sp = context.space_data
            if sp is not None and sp.type == 'VIEW_3D' and sp.local_view is not None:
                temp_obj.local_view_set(sp, True)
            temp_mesh.materials.clear()
            temp_mesh.materials.append(temp_mat)
            for slot in temp_obj.material_slots:
                slot.link = 'DATA'
            temp_mesh.polygons.foreach_set("material_index", np.zeros(n_polys, dtype=np.int32))

            scene.cycles.samples = 1
            if prev_adapt is not None:
                scene.cycles.use_adaptive_sampling = False
            if prev_denoise is not None:
                scene.cycles.use_denoising = False
            scene.cycles.bake_type = 'EMIT'
            if prev_target is not None:
                scene.render.bake.target = 'IMAGE_TEXTURES'
            scene.render.bake.use_selected_to_active = False
            scene.render.bake.use_clear = True
            scene.render.bake.margin = self.margin
            if prev_bake_mtype is not None:
                try:
                    scene.render.bake.margin_type = 'EXTEND'
                except (TypeError, ValueError):
                    pass
            try:
                scene.view_settings.view_transform = 'Standard'
                scene.view_settings.look = 'None'
            except (AttributeError, TypeError, ValueError):
                pass

            bpy.ops.object.select_all(action='DESELECT')
            temp_obj.select_set(True)
            context.view_layer.objects.active = temp_obj

            bpy.ops.object.bake(type='EMIT')
            if not img.has_data:
                self.report({'ERROR'}, "Bake produced no image data")
                return {'CANCELLED'}
            img.filepath_raw = abs_path
            img.file_format = 'PNG'
            img.save()
            saved_ok = True

            # Check for parts completely overwritten/missing in the baked UV map (overlapping UVs)
            try:
                gids_b = np.zeros(n_polys, dtype=np.int32)
                aids_b = np.zeros(n_polys, dtype=np.int32)
                mesh.attributes[ATTR_GRP].data.foreach_get("value", gids_b)
                mesh.attributes[ATTR_AUTO].data.foreach_get("value", aids_b)
                expected_lin = [tuple(g.color) for g in mesh.pid_groups if np.any(gids_b == g.uid)]
                if not use_groups and np.any(gids_b == 0):
                    pal = _load_palette(mesh)
                    for pid in np.unique(aids_b[gids_b == 0]).tolist():
                        if 0 <= pid < len(pal):
                            expected_lin.append(pal[pid][:3])
                if expected_lin:
                    px = np.empty(res * res * 4, dtype=np.float32)
                    img.pixels.foreach_get(px)
                    rgb_u8 = np.rint(px.reshape(-1, 4)[:, :3] * 255.0).astype(np.int32)
                    if res > 2048:
                        rgb_u8 = rgb_u8[::2]
                    packed = (rgb_u8[:, 0] << 16) | (rgb_u8[:, 1] << 8) | rgb_u8[:, 2]
                    uniq_p = np.unique(packed)
                    baked_rgb = np.column_stack(((uniq_p >> 16) & 255, (uniq_p >> 8) & 255, uniq_p & 255))
                    for c in expected_lin:
                        er = np.array(
                            [max(0, min(255, int(round(v * 255.0)))) for v in Color(c).from_scene_linear_to_srgb()],
                            dtype=np.int32,
                        )
                        if not np.any(np.max(np.abs(baked_rgb - er), axis=1) <= 3):
                            missing_parts += 1
            except Exception:
                missing_parts = 0
        except (RuntimeError, OSError) as ex:
            self.report({'ERROR'}, f"Bake failed: {ex}")
            return {'CANCELLED'}
        finally:
            if temp_obj is not None:
                bpy.data.objects.remove(temp_obj, do_unlink=True)
            if temp_mesh is not None:
                bpy.data.meshes.remove(temp_mesh)
            if temp_mat is not None:
                bpy.data.materials.remove(temp_mat)
            scene.cycles.samples = prev_samples
            if prev_adapt is not None:
                scene.cycles.use_adaptive_sampling = prev_adapt
            if prev_denoise is not None:
                scene.cycles.use_denoising = prev_denoise
            scene.cycles.bake_type = prev_btype
            if prev_target is not None:
                scene.render.bake.target = prev_target
            scene.render.bake.margin = prev_bake_margin
            if prev_bake_mtype is not None:
                try:
                    scene.render.bake.margin_type = prev_bake_mtype
                except (TypeError, ValueError):
                    pass
            scene.render.bake.use_selected_to_active = prev_bake_sel
            scene.render.bake.use_clear = prev_bake_clr
            try:
                scene.view_settings.view_transform = prev_vt
                scene.view_settings.look = prev_look
            except (AttributeError, TypeError, ValueError):
                pass
            scene.render.engine = prev_engine
            bpy.ops.object.select_all(action='DESELECT')
            for o in prev_sel:
                if o.name in bpy.data.objects:
                    o.select_set(True)
            if prev_active is not None and prev_active.name in bpy.data.objects:
                context.view_layer.objects.active = prev_active
            if prev_mode != 'OBJECT' and obj.name in bpy.data.objects:
                bpy.ops.object.mode_set(mode=prev_mode)

        if saved_ok:
            if self.open_folder and parent_dir and os.path.isdir(parent_dir):
                try:
                    bpy.ops.wm.path_open(filepath=parent_dir)
                except Exception:
                    pass
            if missing_parts > 0:
                self.report(
                    {'WARNING'},
                    f"Baked {res}x{res} -> {abs_path} ({missing_parts} part(s) missing/overwritten — overlapping UVs?)",
                )
            else:
                self.report({'INFO'}, f"Baked {res}x{res} ID Map -> {abs_path}")
        return {'FINISHED'}


# ---------------------------------------------------------------- Tool, UIList & Panel

class PARTID_TOOL_Dissector(bpy.types.WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'EDIT_MESH'
    bl_idname = TOOL_ID
    bl_label = "PartID Picker"
    bl_description = "Click or Drag Box: Full parts | Shift: UV | Ctrl: Subtract | Enter: + Group"
    bl_icon = "ops.generic.select"
    bl_keymap = tuple(
        ("partid.pick_island", {"type": 'LEFTMOUSE', "value": 'PRESS', "shift": sh, "ctrl": ct}, {"properties": [("uv_only", sh), ("subtract", ct)]})
        for sh in (False, True) for ct in (False, True)
    ) + (
        ("partid.new_group_popup", {"type": 'RET', "value": 'PRESS'}, None),
        ("partid.new_group_popup", {"type": 'NUMPAD_ENTER', "value": 'PRESS'}, None),
    )

    def draw_settings(context, layout, tool):
        layout.operator("partid.new_group_popup", text="+ Group", icon='ADD')
        layout.operator("partid.expand_selection", text="Expand", icon='FULLSCREEN_ENTER')
        layout.operator("partid.unassign_selected", text="- Unassign", icon='REMOVE')
        obj = _mesh_object(context)
        if obj is not None:
            layout.prop(obj.data, "pid_auto_hide_confirm")
            layout.prop(obj.data, "pid_replace_on_click")


class PARTID_UL_Groups(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        mesh = data
        row = layout.row(align=True)
        sw = row.row(align=True)
        sw.ui_units_x = 0.85
        sw.prop(item, "color", text="")
        row.prop(item, "name", text="", emboss=False)

        right = row.row(align=True)
        right.alignment = 'RIGHT'
        right.operator("partid.select_group_faces", text=f"({_get_group_count(mesh, item.uid)})", depress=(index == mesh.pid_active_index)).uid = item.uid
        right.operator("partid.assign_to_group", text="+").uid = item.uid
        right.operator("partid.toggle_vis", text="", icon='HIDE_ON' if item.is_hidden else 'HIDE_OFF').uid = item.uid


class PARTID_PT_MainPanel(bpy.types.Panel):
    bl_idname = "PARTID_PT_main_panel"
    bl_label = "PartID Dissector"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "PartID"

    def draw(self, context):
        layout = self.layout
        obj = _mesh_object(context)
        if obj is None:
            layout.label(text="Select a mesh object", icon='INFO')
            return
        mesh = obj.data
        if not _is_editable_mesh(mesh):
            layout.label(text="Linked mesh (make local first)", icon='ERROR')
            return

        row = layout.row(align=True)
        row.scale_y = 1.25
        row.operator("partid.analyze_mesh", icon='MOD_EXPLODE')

        if _is_prepared(mesh) and _topology_stale(obj, mesh):
            warn = layout.box()
            warn.alert = True
            warn.label(text="Topology changed — click Analyze Mesh", icon='ERROR')

        box = layout.box()
        arow = box.row(align=True)
        arow.prop(mesh, "pid_crease_angle", slider=True)
        arow.operator("partid.reset_params", text="", icon='LOOP_BACK')
        box.prop(mesh, "pid_fillet_angle", slider=True)
        box.prop(mesh, "pid_min_faces", slider=True)
        crow = box.row(align=True)
        uv_col = crow.row(align=True)
        uv_col.enabled = (mesh.uv_layers.active is not None)
        uv_col.prop(mesh, "pid_use_uv", text="Use UV")
        crow.prop(mesh, "pid_vivid_view", text="Vivid View")

        active = mesh.color_attributes.active_color
        vrow = layout.row(align=True)
        for name, text in ((COL_AUTO, "Auto-ID"), (COL_GRP, "Groups")):
            vrow.operator("partid.switch_view", text=text, depress=(active is not None and active.name == name)).attr_name = name

        ws = context.workspace
        tool = ws.tools.from_space_view3d_mode('EDIT_MESH', create=False) if ws is not None else None
        if obj.mode == 'EDIT' and tool is not None and tool.idname == TOOL_ID:
            layout.operator("partid.exit_tool", icon='PAUSE', depress=True)
        else:
            layout.operator("partid.activate_tool", icon='RESTRICT_SELECT_OFF')

        sbox = layout.box()
        trow = sbox.row(align=True)
        trow.prop(mesh, "pid_auto_hide_confirm", text="Auto-Hide")
        trow.prop(mesh, "pid_replace_on_click", text="Replace")
        sbox.label(text="Click/Drag: Parts | Shift: UV | Ctrl: Sub", icon='MOUSE_LMB')

        brow = sbox.row(align=True)
        brow.operator("partid.new_group_popup", text="+ Group", icon='ADD')
        brow.operator("partid.expand_selection", text="Expand", icon='FULLSCREEN_ENTER')
        brow.operator("partid.unassign_selected", text="- Free", icon='REMOVE')

        if mesh.pid_groups:
            hdr = layout.row(align=True)
            hdr.label(text=f"Groups ({len(mesh.pid_groups)})")
            hdr.operator("partid.reveal_mode", text="All", icon='HIDE_OFF').mode = 'ALL'
            hdr.operator("partid.reveal_mode", text="Free", icon='MESH_DATA').mode = 'FREE'
            hdr.operator("partid.clear_groups", text="", icon='X')

            layout.template_list("PARTID_UL_Groups", "", mesh, "pid_groups", mesh, "pid_active_index", rows=6)

            idx = max(0, min(mesh.pid_active_index, len(mesh.pid_groups) - 1))
            act = mesh.pid_groups[idx]
            act_row = layout.row(align=True)
            act_row.operator("partid.edit_group_popup", text="Edit", icon='GREASEPENCIL').uid = act.uid

            sbtn = act_row.row(align=True)
            sbtn.enabled = (mesh.uv_layers.active is not None)
            sbtn.operator("partid.split_group_uv", text="Split UV", icon='UNLINKED').uid = act.uid

            mbtn = act_row.row(align=True)
            mbtn.enabled = (len(mesh.pid_groups) >= 2)
            mbtn.operator("partid.merge_group", text="Merge", icon='AUTOMERGE_ON').src_uid = act.uid

            act_row.operator("partid.delete_group", text="", icon='TRASH').uid = act.uid

        if _is_prepared(mesh):
            layout.separator()
            erow = layout.row(align=True)
            erow.operator("partid.make_export_copy", icon='EXPORT')
            brow_id = erow.row(align=True)
            brow_id.enabled = (mesh.uv_layers.active is not None)
            brow_id.operator("partid.bake_id_map", text="Bake ID", icon='RENDER_STILL')


# ---------------------------------------------------------------- Registration

_CLASSES = (
    PARTID_PG_Group, PARTID_OT_Analyze, PARTID_OT_ResetParams, PARTID_OT_SwitchView,
    PARTID_OT_ActivateTool, PARTID_OT_ExitTool, PARTID_OT_PickIsland, PARTID_OT_ExpandSelection,
    PARTID_OT_NewGroup, PARTID_OT_AssignToGroup, PARTID_OT_UnassignSelected, PARTID_OT_SelectGroupFaces,
    PARTID_OT_ToggleVis, PARTID_OT_EditGroup, PARTID_OT_MergeGroup, PARTID_OT_SplitGroupByUV,
    PARTID_OT_DeleteGroup, PARTID_OT_ClearGroups, PARTID_OT_RevealMode,
    PARTID_OT_MakeExportCopy, PARTID_OT_BakeIDMap,
    PARTID_UL_Groups, PARTID_PT_MainPanel,
)

_MESH_PROPS = (
    "pid_mesh_uid", "pid_prep_sig", "pid_crease_angle", "pid_fillet_angle",
    "pid_min_faces", "pid_use_uv", "pid_vivid_view", "pid_groups",
    "pid_next_uid", "pid_active_index", "pid_auto_hide_confirm", "pid_replace_on_click",
)

_HANDLERS = (
    ("undo_post", _restore_metadata), ("redo_post", _restore_metadata),
    ("load_post", _clear_history), ("depsgraph_update_post", _invalidate_counts),
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    mesh = bpy.types.Mesh
    mesh.pid_mesh_uid = StringProperty(default="")
    mesh.pid_prep_sig = IntVectorProperty(size=3, default=(0, 0, 0))
    mesh.pid_crease_angle = FloatProperty(
        name="Crease Angle", default=DEFAULT_CREASE_DEG, min=0.0, max=180.0, soft_min=45.0, soft_max=135.0,
        description="Max convex dihedral angle (degrees) kept connected",
    )
    mesh.pid_fillet_angle = FloatProperty(
        name="Fillet Smooth", default=DEFAULT_FILLET_DEG, min=0.5, max=25.0,
        description="Allow smooth symmetric concave CAD fillets up to N degrees without merging recessed steps",
    )
    mesh.pid_min_faces = IntProperty(
        name="Min Faces", default=DEFAULT_MIN_FACES, min=0, max=64,
        description="Absorb attached fragments (<= N faces). Default 4 cleans bevel slivers on dense meshes; use 0 for low-poly / clean CAD. Floating parts are never absorbed",
    )
    mesh.pid_use_uv = BoolProperty(
        name="Use UV", default=True,
        description="Keep connected UV islands intact and merge across convex seams (uncheck for pure 3D cuts, e.g. default Cube)",
    )
    mesh.pid_vivid_view = BoolProperty(
        name="Vivid View", default=True,
        description="Set scene View Transform to Standard for vivid ID colors (remains set unless reverted in Color Management)",
    )
    mesh.pid_groups = CollectionProperty(type=PARTID_PG_Group)
    mesh.pid_next_uid = IntProperty(default=1)
    mesh.pid_active_index = IntProperty(default=0)
    mesh.pid_auto_hide_confirm = BoolProperty(name="Auto-Hide", default=True)
    mesh.pid_replace_on_click = BoolProperty(name="Replace", default=False)
    for name, fn in _HANDLERS:
        getattr(bpy.app.handlers, name).append(fn)
    bpy.utils.register_tool(PARTID_TOOL_Dissector, after={"builtin.select_box"}, separator=True, group=True)


def unregister():
    try:
        bpy.utils.unregister_tool(PARTID_TOOL_Dissector)
    except (RuntimeError, ValueError):
        pass
    for name, fn in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if fn in handlers:
            handlers.remove(fn)
    _HISTORY.clear()
    _GROUP_COUNTS.clear()
    _BVH_CACHE.clear()
    _MERGE_ENUM_CACHE.clear()
    for name in reversed(_MESH_PROPS):
        if hasattr(bpy.types.Mesh, name):
            delattr(bpy.types.Mesh, name)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)