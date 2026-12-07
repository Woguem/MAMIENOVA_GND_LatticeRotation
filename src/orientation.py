# Author: Dr Yen Fred Woguem -- MAMIE NOVA project
# License: MIT (see LICENSE)
"""
Crystal-orientation utilities for the rho_GND letter (MAMIE NOVA).

Conventions
-----------
* Euler angles: Bunge (phi1, Phi, phi2), in radians.
* g: passive orientation matrix (sample -> crystal), v_crystal = g @ v_sample.
* Quaternions: (q1, q2, q3, q4) = (scalar, x, y, z), exactly the formula used
  in the original cnn.py / fno.py / fno_cnn.py, including the original
  hemisphere convention (q4 >= 0).

Mirror augmentation
-------------------
Flipping the image along a sample axis is the mirror M of the sample.
The physically mirrored crystal has orientation g' = M g M. The extra M on
the left is a mirror that belongs to the cubic point group m-3m, so g' is a
proper rotation (det = +1) describing the mirror image of an FCC crystal.
A 180 deg in-plane rotation (both flips) gives g' = R g R with R = diag(-1,-1,1).
"""

import numpy as np

# Array layout: maps read from the Fortran records have shape (nx, ny);
# axis 0 of a 2D map (axis 1 of a (C, H, W) tensor) is sample x,
# axis 1 of a 2D map (axis 2 of a (C, H, W) tensor) is sample y.
MIRROR_X = np.diag([-1.0, 1.0, 1.0])   # flip of map axis 0 (x -> -x)
MIRROR_Y = np.diag([1.0, -1.0, 1.0])   # flip of map axis 1 (y -> -y)


def euler_to_matrix(phi1, Phi, phi2):
    """Bunge Euler angles (arrays of shape S) -> passive matrices (3, 3, *S)."""
    c1, s1 = np.cos(phi1), np.sin(phi1)
    c, s = np.cos(Phi), np.sin(Phi)
    c2, s2 = np.cos(phi2), np.sin(phi2)
    g = np.empty((3, 3) + np.shape(phi1), dtype=np.float64)
    g[0, 0] = c1 * c2 - s1 * s2 * c
    g[0, 1] = s1 * c2 + c1 * s2 * c
    g[0, 2] = s2 * s
    g[1, 0] = -c1 * s2 - s1 * c2 * c
    g[1, 1] = -s1 * s2 + c1 * c2 * c
    g[1, 2] = c2 * s
    g[2, 0] = s1 * s
    g[2, 1] = -c1 * s
    g[2, 2] = c
    return g


def euler_to_quat_original(phi1, Phi, phi2):
    """Exact copy of the formula of the original scripts (reference for tests)."""
    ang_plus = (phi1 + phi2) / 2
    ang_moins = (phi2 - phi1) / 2
    sbeta = Phi / 2
    q1 = np.cos(sbeta) * np.cos(ang_plus)
    q2 = np.sin(sbeta) * np.cos(ang_moins)
    q3 = -np.sin(sbeta) * np.sin(ang_moins)
    q4 = np.cos(sbeta) * np.sin(ang_plus)
    q = np.stack([q1, q2, q3, q4], axis=0)
    q = q / np.sqrt((q ** 2).sum(axis=0))
    q[:, q[3] < 0] *= -1
    return q


def quat_to_matrix(q):
    """Quaternion (4, *S) in the convention above -> passive matrix (3, 3, *S)."""
    w, x, y, z = q
    g = np.empty((3, 3) + w.shape, dtype=np.float64)
    g[0, 0] = w * w + x * x - y * y - z * z
    g[0, 1] = 2 * (x * y + w * z)
    g[0, 2] = 2 * (x * z - w * y)
    g[1, 0] = 2 * (x * y - w * z)
    g[1, 1] = w * w - x * x + y * y - z * z
    g[1, 2] = 2 * (y * z + w * x)
    g[2, 0] = 2 * (x * z + w * y)
    g[2, 1] = 2 * (y * z - w * x)
    g[2, 2] = w * w - x * x - y * y + z * z
    return g


def matrix_to_quat(g):
    """Passive matrix (3, 3, *S) -> quaternion (4, *S), inverse of quat_to_matrix,
    with the original hemisphere convention (q4 >= 0)."""
    tr = g[0, 0] + g[1, 1] + g[2, 2]
    w = np.sqrt(np.clip(1.0 + tr, 0.0, None)) / 2
    x = np.sqrt(np.clip(1.0 + g[0, 0] - g[1, 1] - g[2, 2], 0.0, None)) / 2
    y = np.sqrt(np.clip(1.0 - g[0, 0] + g[1, 1] - g[2, 2], 0.0, None)) / 2
    z = np.sqrt(np.clip(1.0 - g[0, 0] - g[1, 1] + g[2, 2], 0.0, None)) / 2
    # Signs relative to the largest component (numerically stable)
    comps = np.stack([w, x, y, z], axis=0)
    k = np.argmax(comps, axis=0)
    q = np.empty_like(comps)
    # off-diagonal combinations for the convention of quat_to_matrix
    wx = (g[1, 2] - g[2, 1]) / 4   # = w*x
    wy = (g[2, 0] - g[0, 2]) / 4   # = w*y
    wz = (g[0, 1] - g[1, 0]) / 4   # = w*z
    xy = (g[0, 1] + g[1, 0]) / 4   # = x*y
    xz = (g[0, 2] + g[2, 0]) / 4   # = x*z
    yz = (g[1, 2] + g[2, 1]) / 4   # = y*z
    for idx, (a, b, c, d) in enumerate([
        (w, wx, wy, wz),            # w largest
        (wx, x, xy, xz),            # x largest
        (wy, xy, y, yz),            # y largest
        (wz, xz, yz, z),            # z largest
    ]):
        lead = comps[idx]
        m = (k == idx)
        safe = np.where(lead > 0, lead, 1.0)
        if idx == 0:
            vals = [w, wx / safe, wy / safe, wz / safe]
        elif idx == 1:
            vals = [wx / safe, x, xy / safe, xz / safe]
        elif idx == 2:
            vals = [wy / safe, xy / safe, y, yz / safe]
        else:
            vals = [wz / safe, xz / safe, yz / safe, z]
        for j in range(4):
            q[j][m] = vals[j][m]
    q = q / np.sqrt((q ** 2).sum(axis=0))
    q[:, q[3] < 0] *= -1
    return q


def mirror_orientations(g, mirrors):
    """Apply g -> M g M for each mirror in `mirrors` (list of 3x3 arrays)."""
    for m in mirrors:
        g = np.einsum("ij,jk...,kl->il...", m, g, m)
    return g


def augmented_sample(gnd, g, flip_axis0, flip_axis1):
    """
    Physically consistent mirror augmentation.
    gnd : (H, W) or (T, H, W) scalar map(s)  (rho_GND is a scalar density:
          only its spatial positions move)
    g   : (3, 3, H, W) orientation matrices at step 0
    Returns flipped maps and transformed orientation matrices.
    """
    mirrors = []
    if flip_axis0:
        gnd = np.flip(gnd, axis=-2)
        g = np.flip(g, axis=-2)
        mirrors.append(MIRROR_X)
    if flip_axis1:
        gnd = np.flip(gnd, axis=-1)
        g = np.flip(g, axis=-1)
        mirrors.append(MIRROR_Y)
    g = mirror_orientations(g, mirrors)
    return np.ascontiguousarray(gnd), np.ascontiguousarray(g)
