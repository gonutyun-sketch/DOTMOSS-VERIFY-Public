"""Re-render test for the object mask: does another pose reproduce the stored mask clearly better than the stored pose?

The scores in evidence.py work on averaged outline offsets and must assume that half a pixel is noise. A mask made by a
known pixel rule is not noisy: every pixel is right or wrong. So the CAD is rendered again, at the stored pose and at the
pose that fits depth and mask best, and the pixels that differ from the stored mask are counted.

  gain = (differing pixels at the stored pose - at the fitted pose) / (at the fitted pose + FLOOR x outline length)

A slightly different CAD, another renderer or a wrong mask file leave differing pixels at both poses and the gain stays
small. A wrong pose loses nearly all of them. If the mask renderer has a documented sample position error, both poses may
first choose the best shift within that error. Depth noise does not enter except through the choice of the fitted pose.
"""

import numpy as np
from .evidence import lever, solve, spread
from .geometry import REACH, outline, outline_offsets, shift_or

FLOOR = 0.05  # differing pixels per outline pixel that are never evidence
ROUNDS = 3
REPEAT = 4
ENOUGH = 1.0  # gain that settles the question
NEAR = 3  # px around the outline that one step can change
FEW_RAYS = 3000
MOST = 600  # renderings of one search
MARGIN = 2 * REACH + 2
PIXEL = 0.3  # deviation of a rounding error
TIES = 2  # pixels whose centre lies exactly on an edge can fall either way
MIXED = 60  # directions of the second search
LOOSE = 0.75  # px, a sample position nobody knows


def rotation(w):
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3)
    x, y, z = w / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


class Trial:
    """Counts differing mask pixels for a motion of the CAD and a shift of the sample position. Only pixels near one of
    the two outlines are rendered again, the others are taken from the first picture."""

    def __init__(self, render, k, r, t, mask, vertices, first):
        self.first, self.band = first, np.nonzero(shift_or(outline(first > 0) | outline(mask), REACH + 2))
        self.render, self.k, self.r, self.t, self.mask = render, k, r, t, mask
        self.centre = vertices.mean(0)
        self.radius = max(1.0, float(np.sqrt(((vertices - self.centre) ** 2).sum(1).mean())))
        self.length = max(1, int(outline(first > 0).sum()))
        self.seen, self.quick, self.tried, self.most = {}, False, 0, MOST
        self.keep((0.0,) * 8, first)

    def keep(self, key, z):
        self.seen[key] = z, int(((z > 0) != self.mask).sum()) / self.length
        return self.seen[key]

    def draw(self, move, where):
        q = rotation(move[:3] / self.radius)
        k = self.k.copy()
        k[:2, 2] += move[6:]
        return self.render(k, q @ self.r, q @ (self.t - self.centre) + self.centre + move[3:6], *where)

    def at(self, move):
        key = tuple(np.round(move, 6).tolist())
        if key not in self.seen:
            z = self.first.copy()
            z[self.band] = self.draw(move, self.band)
            self.keep(key, z)
        return self.seen[key]

    def settled(self, cost):
        """Nothing left to gain, or far more gained than any limit asks for."""
        a, b = self.stored * self.length, cost * self.length
        return b <= TIES / 2 or gain(self.stored, cost) >= ENOUGH and (a - b) / (a + b + TIES**2) ** 0.5 >= 4 * ENOUGH

    def fit(self, depth, slack, free_pose, start):
        """Gauss-Newton with a new rendering in every round. Returns (fewest differing pixels, its motion)."""
        best = self.at(start)[1], start
        x, alone = start, free_pose and not depth
        self.stored = best[0]
        for i in range(2 * ROUNDS if free_pose and depth else ROUNDS):
            if self.settled(best[0]):
                return best
            if i == ROUNDS:
                # Depth has led the way. Its noise may now hold the CAD off the exact outline, so it only decides
                # what the outline leaves open.
                x, depth = best[1], [(j, r, 10 * max(floor, spread(r - j @ best[1], floor)), cap, patch) for j, r, floor, cap, patch in depth]
            z = self.at(x)[0]
            found = outline_offsets(z > 0, self.mask)
            if found is None:
                break
            px, py, nx, ny, s = found
            k = self.k.copy()
            k[:2, 2] += x[6:]
            j = np.c_[lever(px, py, nx, ny, z[py, px], k, self.centre + x[3:6], self.radius), nx, ny]
            if not free_pose:
                j[:, :6] = 0
            use = abs(s) < 5.5
            block = (j, np.where(use, s + j @ x, 99.0), PIXEL, 50.0, np.zeros(len(s), int))
            new = solve([*(depth if free_pose else ()), block], (max(slack / 2, 1e-4),) * 2)[0]
            size = np.hypot(*new[6:])
            if size > slack:
                new[6:] *= slack / size
            if abs(new - x).max() < 0.005:
                if i < ROUNDS and free_pose and depth:
                    continue
                break
            x = new
            cost = self.at(x)[1]
            if cost < best[0]:
                best = cost, x
        best = self.polish(best, slack, free_pose)
        return self.wander(best) if alone and not self.quick else best

    def wander(self, best):
        """Second search for objects without depth, whose mask is all there is. Steps along single axes stop where a turn and a
        shift hide each other, so steps in mixed directions follow, always the same ones."""
        self.tried = 0
        pixel = float(self.t[2] / self.k[0, 0])
        size = np.r_[np.full(5, pixel), pixel * float(self.t[2]) / self.radius, 0, 0]
        ways = np.random.default_rng(81).normal(size=(MIXED, 8))
        ways /= np.linalg.norm(ways[:, :6], axis=1)[:, None]
        for step in (1.0, 0.5, 0.25, 0.12):
            for way in ways:
                for sign in (1, -1):
                    if self.settled(best[0]) or self.tried > self.most:
                        return best
                    self.tried += 1
                    x = best[1] + sign * step * size * way
                    cost = self.at(x)[1]
                    if cost < best[0]:
                        best = cost, x
                        break
        return best

    def polish(self, best, slack, free_pose):
        """Short pattern search around a doubtful result, because whole pixels leave local minima. A step moves the outline
        by a known part of a pixel: sideways in eight directions, by a turn about each axis, or by size."""
        if self.quick:
            return best
        self.tried = 0
        pixel = float(self.t[2] / self.k[0, 0])
        ways = []
        for a, b in ((1, 0), (0, 1), (1, 1), (1, -1)):
            for sign in (-1, 1):
                if free_pose:
                    ways.append((slice(3, 5), sign * pixel * np.array([a, b])))
                if slack:
                    ways.append((slice(6, 8), sign / 2 * np.array([a, b])))
        if free_pose:
            ways += [(axis, sign * pixel) for axis in range(3) for sign in (-1, 1)] + [(5, sign * pixel * float(self.t[2]) / self.radius) for sign in (-1, 1)]
        for step in (0.5, 0.25, 0.125):
            for _ in range(REPEAT):
                if self.settled(best[0]):
                    return best
                found, z = best, self.at(best[1])[0]
                # So small a step moves the outline by a pixel or two, so only pixels there are rendered.
                # Of a long outline every n-th pixel is enough to find the way. The whole count decides in the end.
                near = np.nonzero(shift_or(outline(z > 0), NEAR))
                share = max(1, len(near[0]) // FEW_RAYS)
                near = near[0][::share], near[1][::share]
                rest = int(((z > 0) != self.mask).sum()) - share * int(((z[near] > 0) != self.mask[near]).sum())
                for place, size in ways:
                    x = best[1].copy()
                    x[place] += step * size
                    if np.hypot(*x[6:]) <= slack + 1e-9:
                        self.tried += 1
                        cost = (rest + share * int(((self.draw(x, near) > 0) != self.mask[near]).sum())) / self.length
                        if cost < found[0]:
                            found = cost, x
                            if self.settled(cost):
                                break
                if found is not best:
                    found = self.at(found[1])[1], found[1]
                if self.tried > self.most:
                    return min(found, best, key=lambda q: q[0])
                if found[0] >= best[0]:
                    break
                best = found
        return best


def gain(worse, better):
    return max(0.0, worse - better) / (better + FLOOR)


def agrees(z, mask):
    """Is this rendering the stored mask, give or take pixels whose centre lies on an edge?"""
    length = int(outline(mask).sum())
    return length >= 40 and int(((z > 0) != mask).sum()) <= max(TIES, 0.01 * length)


def frame(mask, z_mask):
    """Part of the image around the two outlines."""
    ys, xs = np.nonzero(mask | (z_mask > 0))
    y0, x0 = max(0, ys.min() - MARGIN), max(0, xs.min() - MARGIN)
    return np.s_[y0 : ys.max() + MARGIN + 1, x0 : xs.max() + MARGIN + 1], y0, x0, np.array([[0, 0, x0], [0, 0, y0], [0, 0, 0]])


def best_shift(backend, mesh, k, r, t, size, near, mask):
    """Shift of the sample position, px, at which the stored pose meets the mask best."""
    return search(backend, mesh, k, r, t, size, near, mask, LOOSE, False)[1][6:]


def sample_cost(backend, mesh, k, r, t, size, near, mask):
    """Differing pixels per outline pixel that remain when the CAD may move."""
    return min(1.0, search(backend, mesh, k, r, t, size, near, mask, 0.0, True)[0])


def search(backend, mesh, k, r, t, size, near, mask, slack, free_pose):
    z = backend.depth(mesh, k, r, t, size, near)[0]
    if not (z > 0).any():
        return 1.0, np.zeros(8)
    part, y0, x0, corner = frame(mask, z)
    trial = Trial(lambda k, r, t, y, x: backend.at_pixels(mesh, k + corner, r, t, size, near, y + y0, x + x0), k - corner, r, t, mask[part], mesh.vertices @ r.T + t, z[part])
    trial.most, trial.quick = backend.most, free_pose  # with a free pose only the order of the positions counts
    return trial.fit([], slack, free_pose, np.zeros(8))


def retest(render, k, r, t, mask, vertices, z_mask, slack, depth_blocks, doubtful=False, quick=False, most=MOST):
    """refit_gain and refit_z, and rule_gain when the mask renderer is uncertain: how much better integer pixel centres fit.

    refit_z = (differing pixels at the stored pose - at the fitted pose) / sqrt(both + TIES^2), pixels as counts. The gain is a
    share and needs a long outline to mean something, the count also speaks for small objects.
    doubtful: no object confirms the sample position. loose_differs then tells what a free sample position leaves."""
    if mask is None or not mask.any() or not (z_mask > 0).any() or outline_offsets(z_mask > 0, mask) is None:
        return {}
    part, y0, x0, corner = frame(mask, z_mask)
    trial = Trial(lambda k, r, t, y, x: render(k + corner, r, t, y + y0, x + x0), k - corner, r, t, mask[part], vertices, z_mask[part])
    trial.quick, trial.most = quick, most
    zero = np.zeros(8)
    stored = trial.at(zero)[1], zero
    few = TIES / trial.length
    if stored[0] > few and slack:
        stored = trial.fit((), slack, False, zero)
    out = dict(mask_differs=stored[0], refit_gain=0.0, refit_z=0.0)
    if stored[0] > few:
        best = trial.fit([(np.c_[j, np.zeros((len(j), 2))], *rest) for j, *rest in depth_blocks], slack, True, stored[1])
        same = zero.copy()
        same[6:] = best[1][6:]  # the shift found with the free pose is open to the stored pose as well
        stored = min(stored, (trial.at(same)[1], same), key=lambda s: s[0])
        turn, slide = best[1][:3] / trial.radius, best[1][3:6]
        a, b = stored[0] * trial.length, best[0] * trial.length
        out.update(refit_gain=gain(stored[0], best[0]), refit_z=float((a - b) / np.sqrt(a + b + TIES**2)), mask_differs=stored[0], refit_differs=best[0],
                   refit_mm=float(np.sqrt(((np.cross(turn, vertices - trial.centre) + slide) ** 2).sum(1).mean())))
        if doubtful:
            out["loose_differs"] = trial.fit((), LOOSE, False, zero)[0]
    if slack:
        whole = zero.copy()
        whole[6:] = 0.5  # from the corner rule of the mask to integer pixel centres
        out["rule_gain"] = gain(stored[0], trial.at(whole)[1])
    return out
