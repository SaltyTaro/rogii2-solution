"""Reconnect short segments separated by minor breaks in an otherwise long trace."""

import argparse
import numpy as np

import screen
import wells as w

# Maximum separation, maximum vertical overlap, minimum total visible arc
# on other parts, allow a run of short parts if they form a continuous line.
SETTINGS = {
    "exact": (0.7, 0.0, 125, 0),
    "tight": (1.25, 0.8, 125, 1),
    "touch": (2.55, 1.4, 125, 1),
    "tiny": (4.1, 1.8, 125, 1),
    "narrow": (8.2, 2.1, 125, 1),
    "near": (16.2, 2.2, 125, 1),
    "loose": (29.0, 2.3, 125, 1),
    "couple": (5.1, 2.0, 125, 0),
    "family": (8.2, 2.1, 380, 1),
    "small": (8.2, 2.1, 60, 1),
    "strict": (4.15, 0.0, 125, 1),
    "slim": (8.2, 0.0, 125, 1),
    "fine": (5.1, 1.3, 125, 1),
}


def features(curves):
    p, n, s = w.metric._flat(curves)
    lim = np.r_[0, n.cumsum()]
    f = lim[:-1]
    end_indices = lim[1:] - 1
    first, last = p[f], p[end_indices]
    arc = np.r_[0.0, np.hypot(*np.diff(p, axis=0).T).cumsum()]
    length = arc[end_indices] - arc[f]
    win = (first[:, 1] // 1600).astype(int)
    active = (win == last[:, 1] // 1600) & (last[:, 1] >= first[:, 1])
    seq = np.lexsort((last[:, 1], first[:, 1], s))
    i, j = seq[:-1], seq[1:]
    mask = (s[i] == s[j]) & (win[i] == win[j]) & active[i] & active[j]
    valid = (length > 48.05) & active
    mask &= ~valid[i] | ~valid[j]
    i, j = i[mask], j[mask]
    dx, dy = (first[j] - last[i]).T
    d = np.hypot(dx, dy)
    take = (d < 32) & (dy >= -2.6)
    # Avoid joining lines which were separately clipped at a track margin.
    # Check that the short arm follows or meets the other in depth.
    take &= (last[j, 1] >= last[i, 1]) & (first[i, 1] <= first[j, 1])
    window = win * 1000 + s
    total = np.bincount(window, weights=valid * length)
    return (
        p,
        lim,
        s,
        i[take],
        j[take],
        d[take],
        dy[take],
        valid,
        total[window[i[take]]],
    )


def read(a, key, c):
    return features(c)


def apply(c, inputs, name):
    gap, overlap, mass, chain = SETTINGS[name]
    p, lim, s, i, j, d, dy, valid, total = inputs
    use = (d <= gap) & (dy >= -overlap) & (total >= mass)
    if not chain:
        use &= valid[i] | valid[j]
    if not use.any():
        return c, 0
    parts = [p[a:b] for a, b in zip(lim, lim[1:])]
    # Resolve only small misalignments, preserving original endpoints.
    edits = 0
    for a, b in zip(i[use][::-1], j[use][::-1]):
        q, r = parts[a], parts[b]
        if r is None or q is None or (q[-1, 1] - r[0, 1]) > overlap:
            continue
        if q[-1, 1] > r[0, 1]:
            y = round((q[-1, 1] + r[0, 1]) * 0.5, 2)
            q = q.copy()
            r = r.copy()
            q[:, 1] = np.minimum(q[:, 1], y)
            r[:, 1] = np.maximum(r[:, 1], y)
        both = np.vstack([q, r])
        clean = both[np.r_[True, np.any(np.diff(both, axis=0) != 0, axis=1)]]
        if len(clean) < 2 or np.any(np.diff(clean[:, 1]) < 0):
            continue
        parts[a] = clean
        parts[b] = None
        edits += 1
    if not edits:
        return c, 0
    result = [[] for _ in c]
    for slot, part in zip(s, parts):
        if part is not None:
            result[slot].append(part)
    return result, edits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    screen.add(p)
    p.set_defaults(variants=list(SETTINGS))
    screen.execute(p.parse_args(), read, apply)
