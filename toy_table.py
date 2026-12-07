"""The synthetic-voter result table from viz/index.html (figure 7), used to pre-register predictions.

Each value is: accuracy of hard-vote stopping minus accuracy of mean-confidence stopping, in
percentage points, averaged over average wake counts 3.5, 4, 4.5, 5.
Rows: honest modules' mean max-probability (CONF). Columns: probability a faulty module puts on
one wrong class (QFS). Keys m1/m2/m3 = number of faulty modules pointing at independent random
wrong classes; the "c" suffix = all faulty modules pointing at the same wrong class.
Generated with N = 20000, seed 11, by the simulation code embedded in viz/index.html.
"""
from __future__ import annotations

CONF = [0.36, 0.49, 0.59, 0.67, 0.75, 0.81]
QFS = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99]
CLEAN = [-0.8, -0.7, -0.8, -0.8, -0.9, -0.8]
PHASE = {
    "m1": [[-1.4, -1.1, 0, 3.5, 9.1, 14.6, 18.2, 20, 21.2], [-1.4, -1.3, -1, -0.3, 1.7, 5, 7.7, 8.9, 10], [-1.4, -1.3, -1.1, -0.8, -0.3, 1.3, 2.8, 3.6, 4.4], [-1.5, -1.4, -1.2, -1.1, -0.8, -0.3, 0.6, 1, 1.6], [-1.4, -1.3, -1.2, -1.1, -0.9, -0.7, -0.4, -0.2, 0.1], [-1.3, -1.2, -1.1, -1, -0.9, -0.8, -0.6, -0.5, -0.4]],
    "m2": [[-2.6, -1.9, 0.7, 6.8, 14.3, 21.3, 26.4, 28.5, 29.8], [-2.6, -2.3, -1.5, 0.4, 3.7, 8.6, 12.4, 13.9, 15.2], [-2.6, -2.4, -2, -1.2, 0.4, 2.9, 5.5, 6.7, 8], [-2.6, -2.4, -2.2, -1.7, -0.9, 0.4, 1.9, 2.5, 3.4], [-2.6, -2.4, -2.2, -1.9, -1.4, -0.7, 0.1, 0.4, 1.1], [-2.6, -2.4, -2.2, -1.9, -1.4, -1, -0.7, -0.5, 0]],
    "m3": [[-5, -3.7, 0.7, 8.6, 16.2, 23.1, 27.8, 29.8, 30.5], [-5.1, -4.5, -3, 0.2, 4.8, 9.9, 14.1, 15.6, 16.9], [-5, -4.7, -3.9, -2.3, 0.3, 3.6, 6.8, 8.1, 9.5], [-5, -4.8, -4.3, -3.4, -1.8, 0.3, 2.6, 3.4, 4.8], [-4.9, -4.7, -4.4, -3.8, -2.6, -1.4, 0, 0.6, 1.8], [-4.9, -4.6, -4.3, -3.7, -2.6, -2, -1, -0.7, 0.2]],
    "m1c": [[-1.6, -1.4, -0.3, 3.2, 8.8, 14.5, 18.2, 20, 21], [-1.6, -1.5, -1.2, -0.5, 1.5, 4.6, 7.4, 8.6, 9.6], [-1.6, -1.5, -1.4, -1.1, -0.5, 1.1, 2.6, 3.3, 4.1], [-1.5, -1.5, -1.4, -1.3, -1, -0.4, 0.4, 0.8, 1.4], [-1.5, -1.4, -1.3, -1.2, -1, -0.8, -0.5, -0.3, 0], [-1.3, -1.3, -1.2, -1.1, -1, -0.8, -0.7, -0.6, -0.5]],
    "m2c": [[-8.6, -6.8, 0.9, 9, 16.5, 23, 27, 29.1, 30.3], [-8.6, -8.1, -5, 1.5, 6.4, 11.3, 14.6, 16.2, 17.3], [-8.7, -8.4, -7, -2.6, 2.2, 5.8, 8.6, 9.8, 10.7], [-8.6, -8.4, -7.9, -5.2, -0.1, 2.7, 4.6, 5.5, 6.5], [-8.5, -8.3, -8.1, -6.6, -2.1, 1, 2.3, 3.2, 3.8], [-8.5, -8.3, -8.1, -7.2, -3.2, -0.1, 1.2, 1.7, 2.3]],
    "m3c": [[-25.4, -19, -1.6, 9.9, 16.1, 21.3, 24.2, 25.4, 26.4], [-25.3, -23.2, -13, 0.2, 7.3, 12, 14.7, 16, 16.9], [-25.3, -24.3, -18.7, -7.1, 2.6, 6.9, 9.4, 10.7, 11.7], [-25.3, -24.7, -21.6, -12.6, -1.6, 3.8, 5.9, 6.9, 7.8], [-25.3, -24.9, -23.1, -16.7, -5.1, 0.8, 3.6, 4.5, 5.3], [-25.2, -24.9, -23.6, -19.1, -7.7, -1.4, 1.8, 3, 3.7]],
}


def _interp_axis(grid: list[float], x: float) -> tuple[int, int, float]:
    x = min(max(x, grid[0]), grid[-1])
    for i in range(1, len(grid)):
        if x <= grid[i]:
            return i - 1, i, (x - grid[i - 1]) / (grid[i] - grid[i - 1])
    return len(grid) - 2, len(grid) - 1, 1.0


def _bilinear(table: list[list[float]], conf: float, qf: float) -> float:
    r0, r1, wr = _interp_axis(CONF, conf)
    c0, c1, wc = _interp_axis(QFS, qf)
    top = table[r0][c0] * (1 - wc) + table[r0][c1] * wc
    bot = table[r1][c0] * (1 - wc) + table[r1][c1] * wc
    return top * (1 - wr) + bot * wr


def predict_gap(conf_honest: float, conf_faulty: float, m: float, same_class_rate: float) -> float:
    """Toy-model prediction of (hard vote - mean confidence) in percentage points.

    m is clamped to 1..3 (the range the toy covers); the same-class rate interpolates between the
    independent-fault table (rate 0) and the colluding-fault table (rate 1).
    """
    mi = int(min(max(round(m), 1), 3))
    w = min(max(same_class_rate, 0.0), 1.0)
    a = _bilinear(PHASE[f"m{mi}"], conf_honest, conf_faulty)
    b = _bilinear(PHASE[f"m{mi}c"], conf_honest, conf_faulty)
    return a * (1 - w) + b * w


def predict_clean(conf_honest: float) -> float:
    r0, r1, wr = _interp_axis(CONF, conf_honest)
    return CLEAN[r0] * (1 - wr) + CLEAN[r1] * wr
