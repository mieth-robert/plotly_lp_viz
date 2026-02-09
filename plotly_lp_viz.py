import plotly.graph_objects as go
import numpy as np
import plotly.io as pio
# pio.renderers.default = "notebook"

def _pairwise_intersections(A, b, tol=1e-9):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    m = A.shape[0]
    pts = []
    for i in range(m):
        for j in range(i+1, m):
            M = np.vstack([A[i], A[j]])
            det = np.linalg.det(M)
            if abs(det) < tol:
                continue
            x, y = np.linalg.solve(M, np.array([b[i], b[j]]))
            pts.append((x, y))
    return np.array(pts, dtype=float)

def _feasible_points(A, b, pts, tol=1e-9):
    if pts.size == 0:
        return pts
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    ok = (A @ pts.T) <= (b[:, None] + tol)
    return pts[np.all(ok, axis=0)]

def _convex_hull_order(points):
    pts = np.unique(points, axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:,1], pts[:,0]))]

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(tuple(p))

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(tuple(p))

    return np.array(lower[:-1] + upper[:-1], dtype=float)

def _line_segment_in_box(c, k, xlim, ylim, n=400, tol=1e-12):
    """
    Return (xs, ys) describing the portion of c1 x + c2 y = k inside the box.
    If c2!=0 -> y = (k - c1 x)/c2; sample x range.
    Else -> vertical line x = k/c1.
    """
    c1, c2 = float(c[0]), float(c[1])
    x0, x1 = xlim
    y0, y1 = ylim

    if abs(c2) > tol:
        xs = np.linspace(x0, x1, n)
        ys = (k - c1 * xs) / c2
        return xs, ys
    else:
        if abs(c1) < tol:
            return None, None
        xconst = k / c1
        return np.array([xconst, xconst]), np.array([y0, y1])

def plot_halfspaces_with_isoprofit_slider(
    A, b, c,
    xlim=(0, 16), ylim=(0, 11),
    labels=None,
    n_iso=41,  # number of slider positions
    pad_frac=0.15,  # extend iso-line range beyond min/max on feasible vertices
    show_optimal=False, # mark optimal point
):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    c = np.asarray(c, dtype=float).reshape(2)

    m = A.shape[0]
    if labels is None:
        labels = [f"{A[i,0]:g} x + {A[i,1]:g} y ≤ {b[i]:g}" for i in range(m)]

    x_min, x_max = xlim
    y_min, y_max = ylim

    fig = go.Figure()

    # --- constraint lines ---
    xs = np.linspace(x_min, x_max, 600)
    for i in range(m):
        a1, a2 = A[i]
        bi = b[i]
        if abs(a2) > 1e-12:
            y_line = (bi - a1 * xs) / a2
            fig.add_trace(go.Scatter(x=xs, y=y_line, mode="lines", name=labels[i]))
        else:
            if abs(a1) < 1e-12:
                continue
            x0 = bi / a1
            fig.add_trace(go.Scatter(x=[x0, x0], y=[y_min, y_max], mode="lines", name=labels[i]))

    # --- feasible region polygon (if bounded in view) ---
    pts_all = _pairwise_intersections(A, b)
    pts_feas = _feasible_points(A, b, pts_all)

    if pts_feas.size > 0:
        in_view = (
            (pts_feas[:,0] >= x_min - 1e-9) & (pts_feas[:,0] <= x_max + 1e-9) &
            (pts_feas[:,1] >= y_min - 1e-9) & (pts_feas[:,1] <= y_max + 1e-9)
        )
        pts_feas_view = pts_feas[in_view]
    else:
        pts_feas_view = pts_feas

    hull = None
    if pts_feas_view.shape[0] >= 3:
        hull = _convex_hull_order(pts_feas_view)
        hx = np.r_[hull[:,0], hull[0,0]]
        hy = np.r_[hull[:,1], hull[0,1]]
        fig.add_trace(go.Scatter(
            x=hx, y=hy, mode="lines", fill="toself",
            name="Feasible region", opacity=0.35
        ))

    # --- choose iso-profit levels based on feasible vertices (preferred) ---
    if hull is not None and hull.shape[0] >= 3:
        vals = hull @ c
        vmin, vmax = float(vals.min()), float(vals.max())
        # pad so slider shows a little before/after optimum
        span = vmax - vmin if vmax > vmin else 1.0
        k_min = vmin - pad_frac * span
        k_max = vmax + pad_frac * span
        # mark optimum (maximizer on the hull)
        if show_optimal:
            idx = int(np.argmax(vals))
            xopt, yopt = hull[idx]
            fig.add_trace(go.Scatter(
                x=[xopt], y=[yopt],
                mode="markers",
                marker=dict(size=10, symbol="x", color="red"),
                name=f"Max on hull: ({xopt:.2f}, {yopt:.2f})"
            ))
    else:
        # fallback: base iso-range on the plot box corners
        corners = np.array([[x_min,y_min],[x_min,y_max],[x_max,y_min],[x_max,y_max]], float)
        vals = corners @ c
        vmin, vmax = float(vals.min()), float(vals.max())
        span = vmax - vmin if vmax > vmin else 1.0
        k_min = vmin - pad_frac * span
        k_max = vmax + pad_frac * span

    k_values = np.linspace(k_min, k_max, n_iso)

    # --- add iso-profit traces, all invisible except first ---
    iso_trace_start = len(fig.data)
    for j, k in enumerate(k_values):
        xs_iso, ys_iso = _line_segment_in_box(c, k, xlim, ylim)
        fig.add_trace(go.Scatter(
            x=xs_iso, y=ys_iso,
            mode="lines",
            visible=(j == 0),
            name=f"c·x = {k:.2f}",
            line=dict(width=4, dash="dash", color="red")
        ))

    # --- slider wiring ---
    steps = []
    total_traces = len(fig.data)
    # traces before iso lines should always stay visible
    base_visible = [True] * iso_trace_start + [False] * (total_traces - iso_trace_start)

    for j, k in enumerate(k_values):
        vis = base_visible.copy()
        vis[iso_trace_start + j] = True
        steps.append(dict(
            method="update",
            args=[{"visible": vis},
                  {"title": f"Iso-profit line: c·x = {k:.2f}"}],
            label=f"{k:.2f}"
        ))

    fig.update_layout(
        sliders=[dict(
            active=0,
            currentvalue={"prefix": "k = "},
            pad={"t": 50},
            steps=steps
        )],
        xaxis=dict(range=[x_min, x_max], title="x"),
        yaxis=dict(range=[y_min, y_max], title="y", scaleanchor="x", scaleratio=1 ),
        legend=dict(x=1.02, y=1, xanchor="left", yanchor="top"),
        margin=dict(r=260),
        title="Iso-profit line: c·x = ...",
    )

    fig.update_xaxes(range=[x_min, x_max], autorange=False, constrain="domain")
    fig.update_yaxes(range=[y_min, y_max], autorange=False, scaleanchor="x", scaleratio=1)

    fig.update_layout(
        margin=dict(l=60, r=40, t=60, b=80),   # smaller margins
        legend=dict(x=1.02, y=1, xanchor="left", yanchor="top"),
    )

    return fig
