# =====================================================================================================
# utils/dwal.py: DWAL-py, the candidate paths of the DWAL planner, checked against a batch of maps
# (CLAUDE/dwal_architecture.md, section 4)
# =====================================================================================================
# DWAL (dwal_planner/, G. Moustris) simulates arc-line paths ahead of a robot and checks them against a costmap.
# This file ports the parts we need, for a person. The ROS package itself is not changed.
#
#   candidate  one curvature k: an arc of curvature k until the heading has turned 90 deg, then a straight line
#              (as generateTrajectory in dwal_planner/src/libdwal_cluster.cpp). k > 0 turns left, k = 0 is straight.
#   the set    K = 57 curvatures, spaced as in the package (path endpoints ALPHA apart on a circle of radius R_REF),
#              centred on straight ahead, ordered sharp left -> sharp right. The same in every window.
#   frames     the candidates are built in the walking frame (origin = the person at "now", +x = the walking
#              direction, +y = left). The map is in the dataset's frame, whose +x is the last 0.2 s step. yaw = the
#              walking direction in the dataset's frame; rotate(points, yaw) takes walking-frame points to it.
#
#   arc_line(k, s)       the point at arc length s on candidate k (closed form, any s); arc_line_heading: its heading
#   DWAL()(maps, yaw)    per candidate: how far it stays free (4 body radii) and its share of unknown cells
#   reach_features(...)  per candidate: margin to the person's reach, and the gap features (a gap = one option)
#
# `python utils/dwal.py` runs the checks of section 4.4 (closed form vs the package's loop, mirror symmetry).
# =====================================================================================================
import math

import torch
import torch.nn.functional as F

KMAX, R_REF, ALPHA = 4.0, 2.0, 0.1   # sharpest curvature (1/m); endpoints ALPHA m apart on an R_REF m circle
LENGTH, DS = 4.5, 0.05               # candidate length (m, > 1.5 m/s x 3 s) and spacing of its points (m)
RADII = (0.15, 0.25, 0.35, 0.5)      # body radii (m) for the collision check
MAIN = 1                             # RADII[MAIN] = 0.25 m: the radius the gaps are computed with
MAP_EXTENT, CELL = 2.5, 0.125        # Real-IM maps: +-2.5 m in 0.125 m cells; rows = y, columns = x
N_CELLS = round(2 * MAP_EXTENT / CELL)  # 40


def phi2curv(phi, r):
    # The package's conversion: endpoint angle phi on the circle of radius r -> curvature.
    return 2 * math.sin(phi) / r if abs(phi) < math.pi / 4 else math.copysign(1, phi) / (r * math.cos(phi))


def curv2phi(k, r):
    return math.asin(0.5 * r * k) if abs(k) < math.sqrt(2) / r else math.copysign(1, k) * math.acos(1 / (abs(k) * r))


def curvatures():
    # (K,) curvatures, sharp left (+) ... straight (0) ... sharp right (-)
    dphi = 2 * math.asin(ALPHA / (2 * R_REF))
    n = int(curv2phi(KMAX, R_REF) / dphi)
    return torch.tensor([phi2curv(j * dphi, R_REF) for j in range(n, -n - 1, -1)])


def arc_line(k, s):
    """Point at arc length s (m) on the candidate of curvature k (1/m). k, s: tensors that broadcast -> (..., 2)."""
    k, s = torch.broadcast_tensors(k, s)
    straight = k == 0
    kk = torch.where(straight, torch.ones_like(k), k)               # placeholder where k = 0 (replaced below)
    s_arc = torch.minimum(s, math.pi / (2 * kk.abs()))              # the arc, until the heading has turned 90 deg,
    x = torch.sin(kk * s_arc) / kk
    y = (1 - torch.cos(kk * s_arc)) / kk + torch.sign(kk) * (s - s_arc)  # then a straight line sideways
    return torch.stack((torch.where(straight, s, x), torch.where(straight, torch.zeros_like(y), y)), dim=-1)


def arc_line_heading(k, s):
    """Heading (rad) at arc length s on the candidate of curvature k: k*s on the arc, then fixed at +-90 deg."""
    k, s = torch.broadcast_tensors(k, s)
    kk = torch.where(k == 0, torch.ones_like(k), k)
    return k * torch.minimum(s, math.pi / (2 * kk.abs()))


def rotate(xy, yaw):
    """Points xy (..., 2) turned by yaw (rad, shape of xy[..., 0] or broadcastable) about the origin."""
    c, s = yaw.cos(), yaw.sin()
    x, y = xy.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y), dim=-1)


class DWAL(torch.nn.Module):
    """The candidate set (built once) and its collision check on a batch of maps (no learned parameters)."""

    def __init__(self):
        super().__init__()
        k = curvatures()
        s = torch.arange(0, LENGTH + DS / 2, DS)                     # (P,) arc length of every point
        self.register_buffer('k', k)
        self.register_buffer('s', s)
        self.register_buffer('points', arc_line(k[:, None], s[None]))  # (K, P, 2) m, in the walking frame
        for i, r in enumerate(RADII):  # disc of radius r: the cells whose centre is within r of the middle cell
            d = torch.arange(-math.ceil(r / CELL), math.ceil(r / CELL) + 1) * CELL
            self.register_buffer(f'disc{i}', ((d[:, None] ** 2 + d[None] ** 2) <= r ** 2 + 1e-9).float()[None, None])

    def cells(self, yaw):
        # The candidates turned by yaw (B,) into the map's frame -> the cells under every point (B, K, P, 2)
        # and whether the point is on the map (B, K, P). A point exactly on a cell edge touches both cells;
        # elsewhere `lo` and `hi` are the same cell. This keeps the check mirror-symmetric (with yaw = 0 the
        # straight candidate runs along the edge between rows 19 and 20).
        v = (rotate(self.points, yaw[:, None, None]) + MAP_EXTENT) / CELL
        lo = (torch.ceil(v) - 1).long().clamp(0, N_CELLS - 1)
        hi = torch.floor(v).long().clamp(0, N_CELLS - 1)
        return lo, hi, ((v >= 0) & (v <= N_CELLS)).all(-1)

    def lookup(self, grid, lo, hi):
        # grid (B, 40, 40) bool -> (B, K, P): True if the cell(s) under a candidate point are True
        b = torch.arange(len(grid), device=grid.device)[:, None, None]
        rows, cols = (lo[..., 1], hi[..., 1]), (lo[..., 0], hi[..., 0])
        return torch.stack([grid[b, r, c] for r in rows for c in cols]).any(0)

    def blocked(self, maps):
        """maps (B, 40, 40): 1 occupied, 0 free, < 0 unknown (Real-IM) -> (B, len(RADII), 40, 40) bool: the walls
        widened by each body radius, i.e. the cells where a body of that radius would touch an occupied cell."""
        occupied = (maps >= 0.5).float()[:, None]
        discs = [getattr(self, f'disc{i}') for i in range(len(RADII))]
        return torch.cat([F.conv2d(occupied, d, padding=d.shape[-1] // 2) for d in discs], dim=1) > 0

    def forward(self, maps, yaw=None):
        """maps (B, 40, 40): 1 occupied, 0 free, < 0 unknown (Real-IM); yaw (B,): the direction (rad, in the map's
        frame) the candidates start in, None = the map's +x.
        Returns free_len (B, K, 4): arc length (m) until a body of each radius in RADII hits an occupied cell
        (LENGTH if never), and unknown_frac (B, K): share of the free part's points in unknown cells or off the map."""
        lo, hi, inside = self.cells(maps.new_zeros(len(maps)) if yaw is None else yaw)
        blocked = self.blocked(maps)
        free_len = []
        for i, r in enumerate(RADII):
            # Points within r of the start are not checked: the person stands there (the package also assumes
            # its start is free). Points off the map are unknown, so free.
            hit = self.lookup(blocked[:, i], lo, hi) & inside & (self.s >= r)
            first = self.s[hit.float().argmax(-1)]                   # arc length of the first blocked point
            free_len.append(torch.where(hit.any(-1), first, torch.full_like(first, LENGTH)))
        free_len = torch.stack(free_len, dim=-1)
        unknown = self.lookup(maps < 0, lo, hi) | ~inside
        free_part = self.s <= free_len[..., MAIN, None]
        unknown_frac = (unknown & free_part).sum(-1) / free_part.sum(-1)
        return free_len, unknown_frac


def reach_features(free_len, reach, k):
    """free_len (B, K, 4) from DWAL, reach (B,): distance (m) the person walks within the horizon, k (K,).
    Returns a dict: margin (B, K, 4) = free_len - reach, and per candidate (B, K) the gap features of section 3.3 (A)
    and the margin profile for B. A gap = neighbouring candidates still free at the reach (radius RADII[MAIN])."""
    margin = free_len - reach[:, None, None]
    free = margin[..., MAIN] > 0
    before = torch.cat((torch.zeros_like(free[:, :1]), free[:, :-1]), dim=1)
    start = free & ~before                                         # a gap starts here
    gap = torch.cumsum(start, dim=1) * free                        # gap number 1, 2, ... (0 = not free)
    j = torch.arange(len(k), device=k.device, dtype=free_len.dtype).expand(gap.shape)
    absk = k.abs().expand(gap.shape)

    def per_gap(values, how):  # reduce `values` over each gap, then give every candidate its own gap's result
        out = values.new_zeros(gap.shape[0], len(k) + 1).scatter_reduce(1, gap, values, how, include_self=False)
        return out.gather(1, gap)

    f = free.to(free_len.dtype)
    return {
        'margin': margin,
        'n_gaps': start.sum(1, keepdim=True).to(free_len.dtype).expand(gap.shape),
        'gap_width': per_gap(f, 'sum') * ALPHA * f,                    # m, on the R_REF circle
        'to_left_edge': (j - per_gap(j, 'amin')) * ALPHA * f,          # m from the gap's sharp-left end
        'to_right_edge': (per_gap(j, 'amax') - j) * ALPHA * f,         # m from the gap's sharp-right end
        'straightest_in_gap': (absk == per_gap(absk, 'amin')).to(free_len.dtype) * f,
        'gap_has_straight': per_gap((k == 0).to(free_len.dtype).expand(gap.shape), 'amax') * f,
        'profile': margin[..., MAIN].clamp(-2, 2),
    }


def _package_path(k, n_steps):
    # Line-by-line copy of generateTrajectory (dwal_planner/src/libdwal_cluster.cpp) from the pose (0, 0, 0),
    # without its collision check and level snapping: n_steps steps of DS. Only for the check below (k != 0).
    a, dphi, phi, x, y = 2 / k, k * DS / 2, 0.0, 0.0, 0.0
    dx, dy = DS * math.cos(math.copysign(math.pi / 2, k)), DS * math.sin(math.copysign(math.pi / 2, k))
    points = [(x, y)]
    for _ in range(n_steps):
        if abs(phi) < math.pi / 4:
            phi += dphi
            x, y = a * math.sin(phi) * math.cos(phi), a * math.sin(phi) * math.sin(phi)
        else:
            x, y = x + dx, y + dy
        points.append((x, y))
    return torch.tensor(points)


if __name__ == '__main__':
    dwal = DWAL()
    print(f'{len(dwal.k)} candidates, k = {dwal.k[0]:+.2f} ... {dwal.k[-1]:+.2f} 1/m, {len(dwal.s)} points each')

    # 1. The closed form follows the package's own loop.
    diff = max(float((arc_line(k, dwal.s) - _package_path(float(k), len(dwal.s) - 1)).norm(dim=-1).max())
               for k in dwal.k if k != 0)
    print(f'closed form vs the package loop: largest difference {diff * 1000:.2f} mm')

    # 2. Mirror symmetry: a map mirrored left <-> right (rows flipped), with the walking direction mirrored too
    #    (yaw -> -yaw), gives the same features, candidates reversed.
    g = torch.Generator().manual_seed(0)
    cells = torch.rand(256, N_CELLS, N_CELLS, generator=g)
    maps = torch.where(cells < 0.05, 1.0, torch.where(cells < 0.25, -0.01, 0.0))
    for name, yaw in (('yaw = 0', torch.zeros(256)), ('yaw within +-20 deg', (torch.rand(256, generator=g) - 0.5) * 0.7)):
        (f, u), (fm, um) = dwal(maps, yaw), dwal(maps.flip(1), -yaw)
        same = torch.equal(f, fm.flip(1)) and torch.equal(u, um.flip(1))
        print(f'mirror check, {name}:', 'passed' if same else 'FAILED')
