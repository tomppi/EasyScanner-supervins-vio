#!/usr/bin/env python3
"""
Direct monolithic watertight CSG remix of Printables #934616 (`BASE_Threaded.stl` + `SLIDER.STL`)
for Samsung Galaxy Z Fold5 (15 mm V-jaw) + 35x45 mm adhesive mini-breadboard + rigid no-spring
jaw-to-flange block + permanently integrated monolithic Ø11.85 x 80.0 mm laser pin with 20 mm
reinforced tapered root (1/4"-20 tripod hole and wire channel completely removed!).

Run with the manifold3d venv:
  /home/tomppi/.gemini/antigravity/brain/50c65be5-7b91-46c7-a00f-94f8ec89fcd9/scratch/venv/bin/python remix_934616_15mm.py

Outputs (all Z_min = 0.000 mm, print-bed flat, ZERO supports required, 1 single connected shell):
  1. BASE_15mm_pin_breadboard.stl — single monolithic watertight mesh (connected_components == 1!):
     - 15.60 mm widened V-jaw matching SLIDER_15mm.stl
     - S-spring dampening & dead dovetail sliding channel completely removed & filled 100% solid (PLA-ready, zero voids!)
     - 1/4"-20 tripod hole completely removed & filled solid
     - Permanently integrated monolithic Ø11.85 x 80.0 mm solid pin with 20 mm reinforced tapered root
       (Ø21.0 -> Ø11.85 mm over X = 0..20 mm for ~10x root stiffness, 62.5 mm straight Ø11.85 mm clamping
       zone X = 20..82.5 mm -> 216.0 mm overall length, fits straight on a 220 mm bed, ~50..95 mm baseline!)
     - Solid unbroken 8.40 mm thick 45.0 x 36.0 mm side-wing breadboard pad on Z = 0 fused directly into
       D-shaft & rigid V-jaw (wire channel removed; 3.76x stiffer, 100% clear of Fold5 back glass & SLIDER!)
     - Taller Z-lock bottom stop hooks (Z = 27.0 mm, +6.6 mm longer, 4.5 mm thick + tall outer buttress gussets)
     - 100% bit-exact untouched Ø16.5 mm D-shaft threads!
  2. SLIDER_15mm.stl — widened 15.60 mm V-jaw, untouched D-sleeve & guide hook.
"""

import math
import os
import struct
import zlib
from collections import defaultdict, deque

import numpy as np
from manifold3d import Manifold, Mesh


# ── Vector & mesh verification utilities ────────────────────────────────────

def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vnorm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def load_binary_stl(path):
    data = open(path, "rb").read()
    ntri = struct.unpack("<I", data[80:84])[0]
    assert 84 + ntri * 50 == len(data), f"{path}: expected binary STL"
    unpack = struct.Struct("<12fH").unpack_from
    tris = []
    for i in range(ntri):
        v = unpack(data, 84 + i * 50)
        tris.append(((v[3], v[4], v[5]), (v[6], v[7], v[8]), (v[9], v[10], v[11])))
    return tris


def tris_to_manifold(tris, label):
    vmap = {}
    verts = []
    idx_tris = []
    for a, b, c in tris:
        ids = []
        for p in (a, b, c):
            k = (int(round(p[0] * 10000)), int(round(p[1] * 10000)), int(round(p[2] * 10000)))
            vi = vmap.get(k)
            if vi is None:
                vi = len(verts)
                vmap[k] = vi
                verts.append(p)
            ids.append(vi)
        if ids[0] == ids[1] or ids[1] == ids[2] or ids[2] == ids[0]:
            continue
        idx_tris.append(ids)
    mesh = Mesh(
        vert_properties=np.array(verts, dtype=np.float32),
        tri_verts=np.array(idx_tris, dtype=np.uint32),
    )
    m = Manifold(mesh)
    assert m.status().name == "NoError", f"{label}: Manifold status={m.status()}"
    print(f"[Manifold:{label}] verts={m.num_vert()} tris={m.num_tri()} vol={m.volume()/1000:.2f}cm3 status={m.status().name}")
    return m


def manifold_to_tris(m):
    mesh = m.to_mesh()
    vp = mesh.vert_properties
    tv = mesh.tri_verts
    tris = []
    for i0, i1, i2 in tv:
        p0 = (float(vp[i0, 0]), float(vp[i0, 1]), float(vp[i0, 2]))
        p1 = (float(vp[i1, 0]), float(vp[i1, 1]), float(vp[i1, 2]))
        p2 = (float(vp[i2, 0]), float(vp[i2, 1]), float(vp[i2, 2]))
        tris.append((p0, p1, p2))
    return tris


def verify_monolithic_manifold(tris, label, expect_single_component=True):
    vmap, verts, de, ue = {}, [], defaultdict(int), defaultdict(int)
    adj = defaultdict(set)
    clean = []
    vol = 0.0
    for a, b, c in tris:
        cr = vcross(vsub(b, a), vsub(c, a))
        if vnorm(cr) <= 1e-10:
            continue
        vol += vdot(a, cr) / 6.0
        clean.append((a, b, c))
    if vol < 0:
        clean = [(a, c, b) for (a, b, c) in clean]
        vol = -vol
    for a, b, c in clean:
        idx = []
        for p in (a, b, c):
            k = (int(round(p[0] * 10000)), int(round(p[1] * 10000)), int(round(p[2] * 10000)))
            vi = vmap.get(k)
            if vi is None:
                vi = len(verts)
                vmap[k] = vi
                verts.append(p)
            idx.append(vi)
        if idx[0] == idx[1] or idx[1] == idx[2] or idx[2] == idx[0]:
            continue
        for u, v in ((idx[0], idx[1]), (idx[1], idx[2]), (idx[2], idx[0])):
            de[(u, v)] += 1
            ue[(u, v) if u < v else (v, u)] += 1
            adj[u].add(v)
            adj[v].add(u)
    bnd = sum(1 for c in ue.values() if c == 1)
    nm = sum(1 for c in ue.values() if c > 2)
    bw = sum(1 for (u, v), c in ue.items() if c == 2 and (de.get((u, v), 0) != 1 or de.get((v, u), 0) != 1))

    # Count connected components
    seen = set()
    n_comp = 0
    for i in range(len(verts)):
        if i in seen:
            continue
        n_comp += 1
        q = deque([i])
        seen.add(i)
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)

    xs = [p[0] for t in clean for p in t]
    ys = [p[1] for t in clean for p in t]
    zs = [p[2] for t in clean for p in t]
    print(
        f"[{label}] tris={len(clean)} comps={n_comp} vol={vol/1000:.2f}cm3 "
        f"X=[{min(xs):.2f}..{max(xs):.2f}] Y=[{min(ys):.2f}..{max(ys):.2f}] Z=[{min(zs):.2f}..{max(zs):.2f}] "
        f"bnd={bnd} nonMan={nm} badWind={bw}"
    )
    assert bnd == 0 and nm == 0 and bw == 0 and vol > 0, f"{label}: manifold check failed!"
    if expect_single_component:
        assert n_comp == 1, f"{label}: expected 1 monolithic component, got {n_comp}!"
    return clean


def write_binary_stl(path, tris, header_text):
    hdr = header_text.encode("ascii", "ignore")[:80].ljust(80, b"\x00")
    pack_tri = struct.Struct("<12fH").pack
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(tris)))
        chunks = []
        for a, b, c in tris:
            cr = vcross(vsub(b, a), vsub(c, a))
            nl = vnorm(cr)
            nx, ny, nz = (cr[0] / nl, cr[1] / nl, cr[2] / nl) if nl > 1e-12 else (0.0, 0.0, 0.0)
            chunks.append(pack_tri(nx, ny, nz, a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], 0))
        f.write(b"".join(chunks))


def box_manifold(x0, x1, y0, y1, z0, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def make_box_tris(x0, x1, y0, y1, z0, z1):
    return manifold_to_tris(box_manifold(x0, x1, y0, y1, z0, z1))


# ── Part 1: Widened BASE_Threaded.stl (15.60 mm V-jaw) ──────────────────────

def build_widened_base_manifold(base_tris):
    Z_LO = 12.070
    Z_HI = 23.500
    DZ = 4.170  # 11.430 + 4.170 = 15.600 mm clear V-mouth (matches SLIDER_15mm.stl!)

    def map_pt(p):
        x, y, z = p
        if z <= Z_LO + 1e-4 or x < -35.0:
            return (x, y, z)
        if z >= Z_HI - 1e-4:
            return (x, y, z + DZ)
        t = (z - Z_LO) / (Z_HI - Z_LO)
        return (x, y, Z_LO + t * (Z_HI - Z_LO + DZ))

    widened = [(map_pt(a), map_pt(b), map_pt(c)) for (a, b, c) in base_tris]
    # Assert D-shaft threads (X < -75) and lower mechanism (Z <= 12.0) are 100% bit-exact untouched!
    orig_thr = sorted(set(p for t in base_tris for p in t if p[0] < -75.0))
    new_thr = sorted(set(p for t in widened for p in t if p[0] < -75.0))
    assert orig_thr == new_thr, "D-shaft threads were unexpectedly modified!"
    m_base = tris_to_manifold(widened, "BASE_15mm_widened")

    # Remove the flexing S-spring dampening section (X in [-17.75 .. -6.37], Y in [-20.5 .. +20.5])
    # and replace it with a 100% solid monolithic arch-topped structural block fusing the fixed V-jaw
    # straight into the solid end flange (zero creep/flex in PLA, stays >3.4 mm clear behind V-groove apex!).
    z_bed = -2.540
    spring_cut = box_manifold(-17.75, -6.37, -20.5, 20.5, z_bed - 1.0, 32.0)

    # Arch-topped YZ profile (in unshifted Z) matching the exact inner envelope of both the V-jaw back
    # (Y = +/-16.51, Z_shifted = 0..27.6) and the rounded end flange (Y = +/-17.5 -> +/-10.0 at Z_shifted = 26.5):
    prof_yz = [
        (-16.50, z_bed),
        ( 16.50, z_bed),
        ( 16.50, 15.00 - 2.540),
        ( 14.50, 19.00 - 2.540),
        ( 11.50, 23.50 - 2.540),
        (  9.20, 26.50 - 2.540),
        ( -9.20, 26.50 - 2.540),
        (-11.50, 23.50 - 2.540),
        (-14.50, 19.00 - 2.540),
        (-16.50, 15.00 - 2.540),
    ]
    bx0, bx1 = -19.20, -3.00  # Deeply anchored into V-jaw back (apex at -22.66) and end flange (-6.35..0.00)
    btris = []
    for k in range(1, len(prof_yz) - 1):
        p0, p1, p2 = prof_yz[0], prof_yz[k], prof_yz[k + 1]
        btris.append(((bx0, p0[0], p0[1]), (bx0, p2[0], p2[1]), (bx0, p1[0], p1[1])))
        btris.append(((bx1, p0[0], p0[1]), (bx1, p1[0], p1[1]), (bx1, p2[0], p2[1])))
    for i in range(len(prof_yz)):
        j = (i + 1) % len(prof_yz)
        a0 = (bx0, prof_yz[i][0], prof_yz[i][1])
        a1 = (bx0, prof_yz[j][0], prof_yz[j][1])
        b0 = (bx1, prof_yz[i][0], prof_yz[i][1])
        b1 = (bx1, prof_yz[j][0], prof_yz[j][1])
        btris.append((a0, a1, b1))
        btris.append((a0, b1, b0))
    solid_bridge = tris_to_manifold(btris, "Solid_JawToFlange_NoSpring")

    # Fill the dead floating-jaw dovetail sliding channel (X = -59.5 .. -18.0, |Y| <= 5.2, Z_shifted = 0..12.68)
    # and the under-jaw sliding air tunnels (X = -27.6 .. -18.0, |Y| <= 15.0, Z_shifted = 0..14.40, safely below
    # the V-groove lower lip at Z = 15.21 mm!) while keeping the X < -72 mm SLIDER D-shaft track 100% untouched!
    dovetail_fill = box_manifold(-59.5, -18.0, -5.2, 5.2, z_bed, 12.68 - 2.540)
    jaw_under_fill = box_manifold(-27.6, -18.0, -15.0, 15.0, z_bed, 14.40 - 2.540)

    m_rigid = (m_base - spring_cut) + solid_bridge + dovetail_fill + jaw_under_fill
    assert m_rigid.status().name == "NoError", f"Solid jaw bridge CSG failed: {m_rigid.status()}"
    print(f"[Manifold:BASE_15mm_solid_no_spring] verts={m_rigid.num_vert()} tris={m_rigid.num_tri()} vol={m_rigid.volume()/1000:.2f}cm3")
    return m_rigid


# ── Part 2: Tripod Hole Filler + Monolithic Permanently-Fused Ø11.85x80 mm Pin ─

def build_monolithic_pin_and_hole_fill():
    """
    1. Completely eliminates the 1/4"-20 tripod threaded hole across the entire 6.35 mm end flange
       (X = -6.35 .. 0.00 mm) so the flange becomes 100% solid plastic with ZERO internal threads/voids!
       To make CSG boolean rock-solid with zero coplanar sliver faces at X = -6.35, we fill the hole
       inside X = -6.35 .. +0.20 with a Ø11.0 mm cylinder intersected with the flange envelope
       (X >= -6.35, Z >= -2.54) so X = -6.35 closes flush and flat!
    2. Monolithically extrudes the Ø11.85 x 80.0 mm solid pin straight out of X = 0.00 with a 20 mm reinforced base:
       - X = -6.35 ..  0.00 mm: solid Ø11.0 mm fill inside the flange (erases all 3,082 1/4"-20 thread tris!)
       - X = -3.00 ..  0.00 mm: anchored deep inside solid flange
       - X =  0.00 .. +20.00 mm: 20 mm smooth reinforced tapered root Ø21.0 -> Ø11.85 mm (~10x root bending stiffness!)
       - X = +20.00 .. +81.70 mm: 61.7 mm straight Ø11.85 mm cylindrical pin (0.15 mm slip fit for 12 mm clamp)
       - X = +81.70 .. +82.50 mm: 0.8 mm 45° tip lead-in chamfer -> 62.5 mm straight clamping zone (82.5 mm total!)
       Centered at Y = 0.00, Z = +3.00 mm (unshifted -> Z = 5.54 mm shifted), with flat bottom chord
       flush on Z = -2.540 mm (Z_shifted = 0.000 mm) so it prints flat with ZERO supports and full-length fibers!
    """
    z_bed = -2.540
    pin_cy = 0.0
    pin_cz = 3.00
    n_seg = 64

    def loft_sections(sections):
        tris = []
        for k in range(len(sections) - 1):
            xa, ra = sections[k]
            xb, rb = sections[k + 1]
            for i in range(n_seg):
                j = (i + 1) % n_seg
                a0 = (xa, ra[i][0], ra[i][1])
                a1 = (xa, ra[j][0], ra[j][1])
                b0 = (xb, rb[i][0], rb[i][1])
                b1 = (xb, rb[j][0], rb[j][1])
                tris.append((a0, b1, b0))
                tris.append((a0, a1, b1))
        x0, r0 = sections[0]
        c0 = (x0, sum(p[0] for p in r0) / n_seg, sum(p[1] for p in r0) / n_seg)
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append((c0, (x0, r0[j][0], r0[j][1]), (x0, r0[i][0], r0[i][1])))
        x1, r1 = sections[-1]
        c1 = (x1, sum(p[0] for p in r1) / n_seg, sum(p[1] for p in r1) / n_seg)
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append((c1, (x1, r1[i][0], r1[i][1]), (x1, r1[j][0], r1[j][1])))
        return tris

    def ring_yz(r, cz=pin_cz, z_floor=z_bed):
        pts = []
        for i in range(n_seg):
            a = (i / n_seg) * 2.0 * math.pi
            y = pin_cy + r * math.cos(a)
            z = max(z_floor, cz + r * math.sin(a))
            pts.append((y, z))
        return pts

    # 1. Tripod hole solid fill: fills X in [-6.35 .. +0.20], centered on 1/4"-20 hole (Y=0, Z=4.11, R=5.5 mm)
    #    Completely swallows the R=3.11 mm female thread bore so CSG union erases all 3,082 internal thread tris!
    hole_fill = tris_to_manifold(
        loft_sections([
            (-6.35, ring_yz(5.5, cz=4.11, z_floor=z_bed + 0.15)),
            (0.20,  ring_yz(5.5, cz=4.11, z_floor=z_bed + 0.15)),
        ]),
        "TripodHole_SolidFill",
    )

    # 2. Permanently integrated monolithic pin: 20 mm smooth reinforced tapered base (Ø21.0 -> Ø11.85 mm)
    #    extending off the X = 0.00 flange face (~10x bending stiffness at root, zero stress riser, bed-flat)!
    pin = tris_to_manifold(
        loft_sections([
            (-3.00, ring_yz(10.50, cz=pin_cz, z_floor=z_bed)),        # Anchored deep inside solid flange
            (0.00,  ring_yz(10.50, cz=pin_cz, z_floor=z_bed)),        # Wide Ø21.0 mm reinforced root on X = 0
            (3.00,  ring_yz(9.55,  cz=pin_cz, z_floor=z_bed)),        # Smooth concave structural taper
            (6.50,  ring_yz(8.55,  cz=pin_cz, z_floor=z_bed)),
            (10.50, ring_yz(7.55,  cz=pin_cz, z_floor=z_bed)),
            (14.50, ring_yz(6.70,  cz=pin_cz, z_floor=z_bed)),
            (17.50, ring_yz(6.20,  cz=pin_cz, z_floor=z_bed)),
            (20.00, ring_yz(5.925, cz=pin_cz, z_floor=z_bed)),        # Blends smoothly into Ø11.85 mm straight pin
            (81.70, ring_yz(5.925, cz=pin_cz, z_floor=z_bed)),        # 61.7 mm straight Ø11.85 mm pin (bed-flat!)
            (82.50, ring_yz(5.125, cz=pin_cz, z_floor=z_bed + 0.40)), # 0.8 mm 45° tip chamfer -> 62.5 mm usable straight pin!
        ]),
        "Monolithic_Pin_11.85x80mm_20mmRoot",
    )
    return hole_fill + pin


# ── Part 3: Solid Side-Wing 35x45 mm Breadboard Pad + Taller Z-Lock Hooks ────

def build_breadboard_wing_and_zlock():
    """
    100% SOLID, JAM-FREE side-wing 35x45 mm breadboard shelf + taller Z-lock hooks (wire channel removed!):
      - Total solid thickness: Z = -2.540 .. +5.860 mm (8.40 mm thick, 3.76x stiffer; 4.60 mm clear below Fold5 back glass!)
      - Completely flat, unbroken 45.0 x 36.0 mm adhesive breadboard pad on Z = 0.000 mm:
        * X in [-74.5 .. -29.5 mm] (45.0 mm) x Y in [+7.0 .. +43.0 mm] (36.0 mm)
        * Anchors into the stationary outer smooth shaft wall (Y in [+4.8 .. +7.0 mm]), staying
          1.62 mm clear of the center dovetail rail slot (|Y| <= 3.18 mm), and fuses directly into
          the rigid fixed V-jaw base (X = -29.8 .. -18.5 mm, Y = 7.0 .. 18.5 mm)!
        * 8.08 mm clear of SLIDER_15mm on a bare Fold5.
    """
    z_bed = -2.540
    z_top = 5.860     # 8.40 mm solid unbroken breadboard plate (3.76x stiffer, 4.60 mm below Fold5 back glass!)

    # Solid body of breadboard shelf + shaft anchor + rigid V-jaw base tie-in (no wire channel / arm!)
    solid = (
        # 1. Main 45.0 x 36.0 mm solid unbroken breadboard shelf
        box_manifold(-74.5, -29.5, 7.0, 43.0, z_bed, z_top)
        # 2. Anchor fused solidly into stationary outer smooth shaft wall (Y = 4.8..7.5, safely outside |Y|<=3.18!)
        + box_manifold(-74.5, -29.5, 4.8, 7.5, z_bed + 0.40, z_top)
        + box_manifold(-74.5, -29.5, 5.5, 7.5, z_bed, z_top)
        # 3. Direct rigid tie-in fusing breadboard shelf straight into shaft & fixed V-jaw base (zero Z=0 seam!)
        + box_manifold(-29.8, -18.5, 4.8, 18.5, z_bed, z_top)
    )

    # 5. Phone Z-Lock bottom edge stop (taller hooks + stiffer 4.5 mm wall + full-height outer buttresses):
    #    - Extends thickened 8.40 mm breadboard flat plate +15.0 mm downward (Y = 43.0 -> 58.0 mm, plus 4.5 mm lip wall to Y = 62.5 mm)
    #    - Rises to Z_shifted = 27.00 mm (+18.60 mm above plate top, +6.60 mm longer than previous 20.40 mm hooks!),
    #      engaging 14.0 mm of the Fold5's 14.5 mm edge (Z = 13.0..27.5 mm) while staying flush just under the screen bezel!
    #    - Centered 19.0 mm USB-C pass-through notch (X = -66.0 .. -47.0 mm, centered at -56.5 mm for bare/cased Fold5)
    #      gives crisp 2-point kinematic edge registration (zero rocking!) while keeping USB-C cable clearance!
    #    - Support-free tall outer stiffening buttress gussets on +Y back face (Y = 62.5 .. 70.0 mm, flat on Z = 0, up to Z = 24.5 mm)!
    z_lip_top = 24.460        # Z_shifted = 27.00 mm (+6.60 mm taller Z-lock hooks -> catches 14.0 mm of Fold5 edge!)
    y_ext_end = 58.0          # +15.0 mm downward past Y = 43.0 mm breadboard edge (inner phone contact face!)
    y_wall_out = 62.5         # 4.5 mm thick vertical stop wall (Y = 58.0 .. 62.5 mm)

    def make_outer_gusset(gx0, gx1):
        # Support-free buttress prism on outer +Y face: Y = 62.5..70.0, Z = z_bed..z_lip_top-2.5 (Z_shifted = 24.5 mm, zero overhangs!)
        y0, y1 = y_wall_out - 0.5, y_wall_out + 7.5
        z0, z1 = z_bed, z_lip_top - 2.5
        # Build convex hull from 6 vertices (base on Z=z_bed, vertical back at y0, top shelf at z_top)
        pts = [
            (gx0, y0, z0), (gx0, y1, z0), (gx0, y1, z_top), (gx0, y0, z1),
            (gx1, y0, z0), (gx1, y1, z0), (gx1, y1, z_top), (gx1, y0, z1),
        ]
        # 4-sided extruded profile in (Y, Z) along X in [gx0, gx1]:
        # v0=(y0,z0), v1=(y1,z0), v2=(y1,z_top), v3=(y0,z1) -> CCW in YZ looking from +X
        prof = [(y0, z0), (y1, z0), (y1, z_top), (y0, z1)]
        tris = []
        # End caps: x=gx0 (normal -X) and x=gx1 (normal +X)
        tris.append(((gx0, prof[0][0], prof[0][1]), (gx0, prof[2][0], prof[2][1]), (gx0, prof[1][0], prof[1][1])))
        tris.append(((gx0, prof[0][0], prof[0][1]), (gx0, prof[3][0], prof[3][1]), (gx0, prof[2][0], prof[2][1])))
        tris.append(((gx1, prof[0][0], prof[0][1]), (gx1, prof[1][0], prof[1][1]), (gx1, prof[2][0], prof[2][1])))
        tris.append(((gx1, prof[0][0], prof[0][1]), (gx1, prof[2][0], prof[2][1]), (gx1, prof[3][0], prof[3][1])))
        # Side quads
        for i in range(4):
            j = (i + 1) % 4
            a0 = (gx0, prof[i][0], prof[i][1])
            a1 = (gx0, prof[j][0], prof[j][1])
            b0 = (gx1, prof[i][0], prof[i][1])
            b1 = (gx1, prof[j][0], prof[j][1])
            tris.append((a0, a1, b1))
            tris.append((a0, b1, b0))
        return tris_to_manifold(tris, f"ZLockGusset_{gx0:.1f}")

    z_lock = (
        # Flat +15.0 mm downward extension plate (Y = 42.5 .. 62.0 mm, flush on Z = 0, full 45 mm width)
        box_manifold(-74.5, -29.5, 42.5, y_wall_out, z_bed, z_top)
        # Left outward Z-lock stop ear (X = -74.5 .. -66.0 mm, 8.5 mm wide x 4.0 mm thick x +15.0 mm tall)
        + box_manifold(-74.5, -66.0, y_ext_end, y_wall_out, z_top - 0.5, z_lip_top)
        # Right outward Z-lock stop ear (X = -47.0 .. -29.5 mm, 17.5 mm wide x 4.0 mm thick x +15.0 mm tall)
        + box_manifold(-47.0, -29.5, y_ext_end, y_wall_out, z_top - 0.5, z_lip_top)
        # Outer stiffening gussets (zero overhang, flat on Z = 0, behind the phone-contact face!)
        + make_outer_gusset(-74.5, -71.0)
        + make_outer_gusset(-45.5, -42.0)
        + make_outer_gusset(-33.0, -29.5)
    )

    # 6. Continuous root fillet/gusset reinforcing the 45 mm breadboard-to-screw-mount junction:
    #    - Anchors into solid stationary outer D-shaft wall (Y = 5.2 .. 6.8 mm, 2.0 mm clear of |Y|<=3.18 dovetail slot!)
    #    - Thickens root from 8.40 mm -> 11.40 mm, blending smoothly under the D-shaft crown (Z_shifted = 12.70 mm)
    #      and staying 1.60 mm clear below the Fold5 back glass (Z = 13.0 mm)!
    #    - Slopes cleanly down to the breadboard shelf top (Z_shifted = 8.40 mm) at Y = 15.0 mm (zero overhangs/supports!).
    def make_shaft_root_fillet(fx0, fx1):
        # 5-sided profile in (Y, Z) unshifted: base inside shelf at z_top - 1.0, rising to z_top + 3.0 (Z_shifted = 11.40)
        z_lo = z_top - 1.0
        z_hi = z_top + 3.0  # unshifted 8.86 -> shifted 11.40 mm (1.60 mm below Fold5 back glass!)
        prof = [(5.2, z_lo), (15.0, z_lo), (15.0, z_top), (6.8, z_hi), (5.2, z_hi)]
        tris = []
        # Triangulate convex 5-gon end caps (fan from vertex 0)
        for k in range(1, len(prof) - 1):
            p0, p1, p2 = prof[0], prof[k], prof[k + 1]
            tris.append(((fx0, p0[0], p0[1]), (fx0, p2[0], p2[1]), (fx0, p1[0], p1[1])))
            tris.append(((fx1, p0[0], p0[1]), (fx1, p1[0], p1[1]), (fx1, p2[0], p2[1])))
        for i in range(len(prof)):
            j = (i + 1) % len(prof)
            a0 = (fx0, prof[i][0], prof[i][1])
            a1 = (fx0, prof[j][0], prof[j][1])
            b0 = (fx1, prof[i][0], prof[i][1])
            b1 = (fx1, prof[j][0], prof[j][1])
            tris.append((a0, a1, b1))
            tris.append((a0, b1, b0))
        return tris_to_manifold(tris, "ShaftRootFillet")

    shaft_reinforce = make_shaft_root_fillet(-74.5, -29.5)

    wing = solid + z_lock + shaft_reinforce
    assert wing.status().name == "NoError"
    print(f"[Manifold:BreadboardWing_Solid_ZLock] verts={wing.num_vert()} tris={wing.num_tri()} vol={wing.volume()/1000:.2f}cm3")
    return wing


def map_slider_to_base(slider_tris, phone_width_mm, spring_compress_mm=0.0):
    x_fixed_apex = -22.23 + spring_compress_mm
    x_slider_apex = x_fixed_apex - phone_width_mm
    x_slider_front = x_slider_apex + 6.75

    def xform(p):
        xs, ys, zs = p
        return (x_slider_front - zs, ys - 19.05, 38.45 - xs)

    return [(xform(a), xform(b), xform(c)) for (a, b, c) in slider_tris]


# ── Mechanical & Monolithic Verification Audit ──────────────────────────────

def audit_final_mesh(final_tris, slider_tris):
    # 1. Verify tripod hole is 100% GONE (raycast Y=0, Z_shifted=6.65 across X in [-6.0..-0.5] -> ZERO internal surfaces!)
    #    Wait: in bed-shifted coords, flange is X in [-6.35..0.00], former hole center was Z_unshifted=4.11 -> Z_shifted=6.65!
    #    Check how many triangles cross the ray (X = -3.0, Y = 0.0, Z in [3.0 .. 11.0])!
    hits = []
    for a, b, c in final_tris:
        if min(a[0], b[0], c[0]) > -3.0 or max(a[0], b[0], c[0]) < -3.0:
            continue
        if min(a[1], b[1], c[1]) > 0.0 or max(a[1], b[1], c[1]) < 0.0:
            continue
        x0, y0 = a[0], a[1]
        x1, y1 = b[0], b[1]
        x2, y2 = c[0], c[1]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        w0 = ((y1 - y2) * (-3.0 - x2) + (x2 - x1) * (0.0 - y2)) / den
        w1 = ((y2 - y0) * (-3.0 - x2) + (x0 - x2) * (0.0 - y2)) / den
        w2 = 1.0 - w0 - w1
        if w0 >= -1e-5 and w1 >= -1e-5 and w2 >= -1e-5:
            hits.append(round(w0 * a[2] + w1 * b[2] + w2 * c[2], 2))
    hits = sorted(set(hits))
    print(f"[AUDIT] End-flange raycast at X=-3.0, Y=0.0: Z surfaces = {hits}")
    # Expect ONLY bottom (0.0) and top (~28.0) of flange -> ZERO internal tripod hole surfaces!
    internal_hits = [z for z in hits if 0.5 < z < 20.0]
    assert not internal_hits, f"Tripod hole still has internal surfaces at Z={internal_hits}!"

    # 2. Verify pin root X=0.0 is 100% solid with ZERO internal seam (raycast along X at Y=0, Z=5.54!)
    x_hits = []
    for a, b, c in final_tris:
        if min(a[1], b[1], c[1]) > 0.0 or max(a[1], b[1], c[1]) < 0.0:
            continue
        if min(a[2], b[2], c[2]) > 5.54 or max(a[2], b[2], c[2]) < 5.54:
            continue
        y0, z0 = a[1], a[2]
        y1, z1 = b[1], b[2]
        y2, z2 = c[1], c[2]
        den = (z1 - z2) * (y0 - y2) + (y2 - y1) * (z0 - z2)
        if abs(den) < 1e-9:
            continue
        w0 = ((z1 - z2) * (0.0 - y2) + (y2 - y1) * (5.54 - z2)) / den
        w1 = ((z2 - z0) * (0.0 - y2) + (y0 - y2) * (5.54 - z2)) / den
        w2 = 1.0 - w0 - w1
        if w0 >= -1e-5 and w1 >= -1e-5 and w2 >= -1e-5:
            xv = round(w0 * a[0] + w1 * b[0] + w2 * c[0], 2)
            if xv > -7.0:
                x_hits.append(xv)
    x_hits = sorted(set(x_hits))
    print(f"[AUDIT] Pin centerline raycast (Y=0, Z=5.54, X>-7): X surfaces = {x_hits}")
    # Should enter solid flange at X = -6.35 and exit pin tip at X = +82.50 with ZERO internal wall at X = 0!
    seam_hits = [x for x in x_hits if -5.5 < x < 81.5]
    assert not seam_hits, f"Internal seam found inside monolithic pin at X={seam_hits}!"
    assert x_hits and abs(x_hits[-1] - 82.50) < 0.05, f"Expected pin tip at X=82.50, got {x_hits}!"

    # 3. Verify wire channel & side arm are completely removed (breadboard pad solid unbroken [0.0, 8.4], old arm air [])!
    def z_hits_at(xq, yq):
        zh = []
        for a, b, c in final_tris:
            if min(a[0], b[0], c[0]) > xq or max(a[0], b[0], c[0]) < xq: continue
            if min(a[1], b[1], c[1]) > yq or max(a[1], b[1], c[1]) < yq: continue
            x0, y0 = a[0], a[1]; x1, y1 = b[0], b[1]; x2, y2 = c[0], c[1]
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-9: continue
            w0 = ((y1 - y2) * (xq - x2) + (x2 - x1) * (yq - y2)) / den
            w1 = ((y2 - y0) * (xq - x2) + (x0 - x2) * (yq - y2)) / den
            w2 = 1.0 - w0 - w1
            if w0 >= -1e-5 and w1 >= -1e-5 and w2 >= -1e-5:
                zh.append(round(w0 * a[2] + w1 * b[2] + w2 * c[2], 2))
        return sorted(set(zh))

    z_bb_edge = z_hits_at(-31.0, 26.5) # Former wire-channel lead-in notch must now be 100% solid [0.0, 8.4]
    z_old_arm = z_hits_at(-15.0, 26.5) # Removed wire-channel arm must be empty air []
    print(f"[AUDIT] Wire-channel removal raycasts: bb_edge@X-31Y26.5={z_bb_edge} old_arm@X-15Y26.5={z_old_arm}")
    assert z_bb_edge == [0.0, 8.4], f"Breadboard edge still notched! Z={z_bb_edge}"
    assert z_old_arm == [], f"Old wire-channel arm not removed! Z={z_old_arm}"

    # 4. Verify SLIDER_15mm clearance across Fold5 clamping widths
    for label, pw, comp in [
        ("Fold5 bare (67.1mm, relaxed)", 67.1, 0.0),
        ("Fold5 bare (67.1mm, 3.5mm S-spring compressed)", 67.1, 3.5),
        ("Fold5 cased (72.0mm, relaxed)", 72.0, 0.0),
        ("Small phone (60.0mm, relaxed)", 60.0, 0.0),
    ]:
        sl_m = map_slider_to_base(slider_tris, pw, comp)
        sl_max_x = max(p[0] for t in sl_m for p in t)
        gap = -74.50 - sl_max_x
        print(f"[AUDIT] {label}: SLIDER max_X={sl_max_x:.2f} vs Shelf min_X=-74.50 -> gap={gap:+.2f} mm")
        assert gap >= 0.9

    # 5. Verify Z-lock downward extension (+15 mm to Y=58.0) and outward stop ears (+15 mm to Z=27.0) + USB-C cutout!
    z_ext = z_hits_at(-56.0, 50.0)    # Flat 15mm downward extension (expect [0.0, 8.4])
    z_ear_l = z_hits_at(-70.0, 60.0)  # Left Z-lock stop ear (expect [0.0, 27.0])
    z_ear_r = z_hits_at(-38.0, 60.0)  # Right Z-lock stop ear (expect [0.0, 27.0])
    z_usbc = z_hits_at(-56.0, 60.0)   # Centered USB-C notch (expect [0.0, 8.4])
    z_root = z_hits_at(-52.0, 8.5)    # Reinforced breadboard-to-shaft junction (expect ~10.78 mm, < 11.5 mm clear of Fold5!)
    z_dovetail = z_hits_at(-52.0, 0.0) # Former sliding dovetail channel must now be 100% solid [0.0, 12.7]
    z_slit_chk = z_hits_at(-40.0, 3.2) # Former dovetail side slit must now be 100% solid [0.0, 12.7]
    z_jaw_und  = z_hits_at(-25.0, 3.2) # Under-jaw sliding tunnel filled; V-groove [18.62..26.19] stays open!
    z_sl_track = z_hits_at(-90.0, 0.0) # Threaded D-shaft SLIDER_15mm guide channel stays untouched [0.0, 6.35]!
    z_pin_rt  = z_hits_at(10.0, 0.0)   # Mid-reinforced-root check (expect [0.0, ~13.2])
    z_pin_mid = z_hits_at(42.0, 0.0)   # Mid-pin bed-flat check (expect [0.0, 11.46..11.47])
    z_pin_end = z_hits_at(80.0, 0.0)   # Near-tip bed-flat check (expect [0.0, 11.46..11.47])
    z_nospr_c = z_hits_at(-12.0, 0.0)  # Former S-spring center gap must be 100% solid [0.0, 26.5]
    z_nospr_s = z_hits_at(-12.0, 12.0) # Former S-spring side must be 100% solid [0.0, ~22.75]
    print(f"[AUDIT] Z-Lock & Root raycasts: flat_ext={z_ext} left_ear={z_ear_l} right_ear={z_ear_r} usbc_notch={z_usbc} root@Y8.5={z_root} pin@X10={z_pin_rt} pin@X42={z_pin_mid} pin@X80={z_pin_end}")
    print(f"[AUDIT] Solid-no-spring & solid-channel raycasts: center@X-12Y0={z_nospr_c} side@X-12Y12={z_nospr_s} dovetail@X-52Y0={z_dovetail} slit@X-40Y3.2={z_slit_chk} jaw@X-25Y3.2={z_jaw_und} slider_track@X-90={z_sl_track}")
    assert z_ext == [0.0, 8.4], f"Unexpected flat extension Z={z_ext}"
    assert z_ear_l == [0.0, 27.0], f"Unexpected left Z-lock ear Z={z_ear_l}"
    assert z_ear_r == [0.0, 27.0], f"Unexpected right Z-lock ear Z={z_ear_r}"
    assert z_usbc == [0.0, 8.4], f"Unexpected USB-C notch Z={z_usbc}"
    assert z_root[0] == 0.0 and 10.0 < z_root[-1] < 11.6, f"Unexpected root fillet Z={z_root}"
    assert z_dovetail == [0.0, 12.7], f"Dovetail channel not filled solid! Z={z_dovetail}"
    assert z_slit_chk == [0.0, 12.7], f"Dovetail side slit not filled solid! Z={z_slit_chk}"
    assert len(z_jaw_und) == 4 and z_jaw_und[0] == 0.0 and z_jaw_und[1] > 18.0, f"Under-jaw tunnel still open or V-groove intruded! Z={z_jaw_und}"
    assert z_sl_track == [0.0, 6.35], f"SLIDER D-shaft guide track unexpectedly modified! Z={z_sl_track}"
    assert z_pin_rt[0] == 0.0 and 12.8 < z_pin_rt[-1] < 13.8, f"Unexpected reinforced pin root Z={z_pin_rt}"
    assert z_pin_mid[0] == 0.0 and 11.40 < z_pin_mid[-1] < 11.55, f"Unexpected mid-pin Z={z_pin_mid}"
    assert z_pin_end[0] == 0.0 and 11.40 < z_pin_end[-1] < 11.55, f"Unexpected end-pin Z={z_pin_end}"
    assert len(z_nospr_c) == 2 and z_nospr_c[0] == 0.0 and abs(z_nospr_c[1] - 26.5) < 0.1, f"Spring zone center not solid! Z={z_nospr_c}"
    assert len(z_nospr_s) == 2 and z_nospr_s[0] == 0.0 and 21.5 < z_nospr_s[1] < 24.0, f"Spring zone side not solid! Z={z_nospr_s}"

    print("[AUDIT] ALL MONOLITHIC, HOLE-REMOVAL, SOLID-NO-SPRING, CLEAN-BREADBOARD, SLIDER CLEARANCE, ROOT-FILLET & Z-LOCK AUDITS PASSED!")


# ── Pure-Python 4-View Shaded Mesh Proof Renderer ───────────────────────────

def render_preview(shells_colored, out_png, views):
    W, H = 1360, 780
    buf = bytearray([246] * (W * H * 3))

    def setpx(x, y, r, g, b):
        if 0 <= x < W and 0 <= y < H:
            o = (y * W + x) * 3
            buf[o] = r
            buf[o + 1] = g
            buf[o + 2] = b

    def fill_tri(p0, p1, p2, col, clip):
        cx0, cy0, cx1, cy1 = clip
        x0, y0 = p0
        x1, y1 = p1
        x2, y2 = p2
        minx = max(cx0, int(math.floor(min(x0, x1, x2))))
        maxx = min(cx1 - 1, int(math.ceil(max(x0, x1, x2))))
        miny = max(cy0, int(math.floor(min(y0, y1, y2))))
        maxy = min(cy1 - 1, int(math.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy:
            return
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-6:
            return
        inv = 1.0 / den
        a0, b0 = (y1 - y2) * inv, (x2 - x1) * inv
        a1, b1 = (y2 - y0) * inv, (x0 - x2) * inv
        r, g, b = col
        for py in range(miny, maxy + 1):
            dy = py + 0.5 - y2
            w0b = b0 * dy
            w1b = b1 * dy
            ro = py * W * 3
            for px in range(minx, maxx + 1):
                dx = px + 0.5 - x2
                w0 = a0 * dx + w0b
                if w0 < -1e-4:
                    continue
                w1 = a1 * dx + w1b
                if w1 < -1e-4 or w0 + w1 > 1.0001:
                    continue
                o = ro + px * 3
                buf[o] = r
                buf[o + 1] = g
                buf[o + 2] = b

    all_t, all_c = [], []
    for tris, col in shells_colored:
        all_t.extend(tris)
        all_c.extend([col] * len(tris))

    ldir = (0.35, -0.78, 0.52)
    ll = vnorm(ldir)
    ldir = (ldir[0] / ll, ldir[1] / ll, ldir[2] / ll)

    for yaw_d, pitch_d, clip in views:
        x0, y0, x1, y1 = clip
        for x in range(x0, x1):
            setpx(x, y0, 190, 200, 210)
            setpx(x, y1 - 1, 190, 200, 210)
        for y in range(y0, y1):
            setpx(x0, y, 190, 200, 210)
            setpx(x1 - 1, y, 190, 200, 210)
        yaw, pitch = math.radians(yaw_d), math.radians(pitch_d)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        def rot(p):
            x1r = p[0] * cy - p[1] * sy
            y1r = p[0] * sy + p[1] * cy
            z1r = p[2]
            return (x1r, y1r * cp - z1r * sp, y1r * sp + z1r * cp)

        rt = []
        smin_x = smin_z = smin_y = 1e9
        smax_x = smax_z = smax_y = -1e9
        for (a, b, c), col in zip(all_t, all_c):
            ra, rb, rc = rot(a), rot(b), rot(c)
            for rp in (ra, rb, rc):
                if rp[0] < smin_x: smin_x = rp[0]
                if rp[0] > smax_x: smax_x = rp[0]
                if rp[1] < smin_y: smin_y = rp[1]
                if rp[1] > smax_y: smax_y = rp[1]
                if rp[2] < smin_z: smin_z = rp[2]
                if rp[2] > smax_z: smax_z = rp[2]
            cr = vcross(vsub(rb, ra), vsub(rc, ra))
            nl = vnorm(cr)
            if nl <= 1e-10 or cr[1] >= 0.05 * nl:
                continue
            lam = 0.42 + 0.58 * max(0.0, vdot((cr[0] / nl, cr[1] / nl, cr[2] / nl), ldir))
            depth = (ra[1] + rb[1] + rc[1]) / 3.0
            rt.append((depth, ra, rb, rc, col, lam))
        rt.sort(key=lambda t: -t[0])
        yrng = max(1e-3, smax_y - smin_y)
        sc = 0.90 * min((x1 - x0 - 20) / max(1e-3, smax_x - smin_x), (y1 - y0 - 20) / max(1e-3, smax_z - smin_z))
        ox = 0.5 * (x0 + x1) - 0.5 * (smin_x + smax_x) * sc
        oy = 0.5 * (y0 + y1) + 0.5 * (smin_z + smax_z) * sc
        for depth, ra, rb, rc, col, lam in rt:
            # Subtle depth cue (nearer = brighter, recessed channel = darker) so Z=0 grooves pop crisply!
            df = 1.0 - 0.28 * ((depth - smin_y) / yrng)
            f = min(1.0, lam * df)
            c_rgb = (int(col[0] * f), int(col[1] * f), int(col[2] * f))
            fill_tri(
                (ox + ra[0] * sc, oy - ra[2] * sc),
                (ox + rb[0] * sc, oy - rb[2] * sc),
                (ox + rc[0] * sc, oy - rc[2] * sc),
                c_rgb,
                clip,
            )

    raw = b"".join(b"\x00" + bytes(buf[y * W * 3 : (y + 1) * W * 3]) for y in range(H))

    def chunk(tag, d):
        return struct.pack(">I", len(d)) + tag + d + struct.pack(">I", zlib.crc32(tag + d) & 0xFFFFFFFF)

    with open(out_png, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))
    print("Saved preview:", out_png)


def main():
    base_in = "/home/tomppi/.gemini/antigravity/brain/50c65be5-7b91-46c7-a00f-94f8ec89fcd9/.user_uploaded/media_1797351113326_58856688.stl"
    out_dir = "/root/src/enderslicercura-scanner/.build/EasyScanner-repo/hardware/fold5_laser_mount"
    os.makedirs(out_dir, exist_ok=True)
    slider_stl = os.path.join(out_dir, "SLIDER_15mm.stl")

    base_orig = load_binary_stl(base_in)
    slider_tris = load_binary_stl(slider_stl)

    m_base = build_widened_base_manifold(base_orig)
    m_pin = build_monolithic_pin_and_hole_fill()
    m_wing = build_breadboard_wing_and_zlock()

    # Exact CSG boolean union into ONE single monolithic solid, then shift Z by +2.540 mm so Z_min = 0.000 mm!
    m_final = (m_base + m_pin + m_wing).translate([0.0, 0.0, 2.540])
    assert m_final.status().name == "NoError", f"CSG union failed: {m_final.status()}"

    final_tris = manifold_to_tris(m_final)
    final_tris = verify_monolithic_manifold(final_tris, "BASE_15mm_pin_breadboard (MONOLITHIC)", expect_single_component=True)
    audit_final_mesh(final_tris, slider_tris)

    out_stl = os.path.join(out_dir, "BASE_15mm_pin_breadboard.stl")
    write_binary_stl(out_stl, final_tris, "Fold5 #934616 Rigid Solid: 15.6mm V-Jaw + 8.4mm Pad + 27mm Z-Lock + 80mm Pin")
    print("Wrote:", out_stl)

    # 1. Monolithic single-material proof render (shows rigid no-spring block + 80mm pin + 8.4mm plate + 27mm Z-lock!)
    out_png = "/home/tomppi/.gemini/antigravity/brain/50c65be5-7b91-46c7-a00f-94f8ec89fcd9/base_15mm_pin80_solid_final_preview.png"
    render_preview(
        [(final_tris, (62, 102, 148))],  # Single unified PETG slate-blue showing 100% monolithic print!
        out_png,
        views=[
            (-36, 30,  (16, 16, 672, 382)),    # TL: Front Iso (Monolithic flared pin + outward Z-lock ears!)
            (142, -32, (688, 16, 1344, 382)),  # TR: Rear Iso (Breadboard Z=0 face + wire channel + gusseted Z-lock!)
            (90, 0,    (16, 398, 672, 764)),   # BL: YZ Side Profile (shows +15mm downward shelf & +15mm outward Z-lock!)
            (0, -88,   (688, 398, 1344, 764)), # BR: Bottom XY (Z=0 breadboard face + extension + free dovetail!)
        ],
    )

    # 2. Assembled proof render (Monolithic BASE + SLIDER_15mm + Fold5 67.1x154.9x14.5 mm seated on Z-lock + breadboard!)
    sl_fold5 = map_slider_to_base(slider_tris, phone_width_mm=67.1, spring_compress_mm=0.0)
    # Realistic Fold5 (154.9mm long, seated flush against Y = +58.0 mm Z-lock inner face -> Y = -96.9 .. +58.0, Z = 13.0 .. 27.5)
    phone_stub = make_box_tris(-89.33, -22.23, -96.9, 58.0, 13.0, 27.5)
    bb_mock = make_box_tris(-74.5, -29.5, 7.5, 42.5, -9.0, 0.0)
    out_asm = "/home/tomppi/.gemini/antigravity/brain/50c65be5-7b91-46c7-a00f-94f8ec89fcd9/assembled_fold5_clamp_pin80_solid_final_preview.png"
    render_preview(
        [
            (final_tris, (62, 102, 148)),  # Single monolithic BASE with Z-lock
            (sl_fold5, (48, 132, 220)),    # SLIDER_15mm clamped at 67.1 mm Fold5 width
            (bb_mock, (235, 232, 224)),    # 35x45 mm breadboard taped to Z=0 rear face
            (phone_stub, (52, 56, 66)),    # 67.1 x 154.9 x 14.5 mm Galaxy Z Fold5 seated on Y=58mm Z-lock!
        ],
        out_asm,
        views=[
            (-38, 28,  (16, 16, 672, 382)),    # TL: Front Iso (Fold5 seated cleanly against Z-lock stop ears!)
            (142, -32, (688, 16, 1344, 382)),  # TR: Rear Iso (Breadboard + Z-lock + USB-C notch!)
            (90, 0,    (16, 398, 672, 764)),   # BL: YZ Side Profile (shows phone bottom edge locked at Y=58, Z=13..20.4!)
            (0, -88,   (688, 398, 1344, 764)), # BR: Rear XY (Breadboard -> +15mm extension -> Fold5 bottom edge!)
        ],
    )


if __name__ == "__main__":
    main()
