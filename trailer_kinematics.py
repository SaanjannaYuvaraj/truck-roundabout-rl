"""
Articulated tractor-trailer kinematic model at a roundabout.

This is the "behavioural / physical modelling" part of the demo. It shows WHY
an articulated truck behaves differently from a car at a roundabout: the
trailer cuts inside the path of the tractor (off-tracking), so the truck needs
a wider swept path and more space.

Model: standard kinematic single-track (bicycle) tractor + one trailer,
steered with pure-pursuit along a roundabout path. No external libraries
beyond numpy / matplotlib, so you can run it anywhere.

Run:
    python trailer_kinematics.py
Outputs:
    results/trailer_swept_path.png
    results/trailer_offtracking.csv
"""

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
# Vehicle parameters (typical UK 16.5 m articulated lorry, simplified)
# ----------------------------------------------------------------------------
TRUCK = dict(
    name="Articulated truck (tractor + trailer)",
    L1=3.8,        # tractor wheelbase [m]
    M=0.5,         # hitch (fifth wheel) distance AHEAD of tractor rear axle [m]
    L2=7.7,        # hitch -> trailer axle-group distance [m]
    front_overhang=1.4,
    max_steer=np.deg2rad(40),
)
CAR = dict(
    name="Passenger car",
    L1=2.7, M=None, L2=None,
    front_overhang=0.9,
    max_steer=np.deg2rad(35),
)


# ----------------------------------------------------------------------------
# Reference path: straight approach -> arc around the roundabout -> straight exit
# Counter-clockwise (right-hand traffic, same convention as highway-env).
# ----------------------------------------------------------------------------
def roundabout_path(R=20.0, turn_deg=180.0, approach=50.0, exit_len=50.0, ds=0.25):
    pts = []
    # approach: travelling north along x = R, ending tangent to circle at angle 0
    for y in np.arange(-approach, 0, ds):
        pts.append((R, y))
    # arc
    n_arc = int(np.deg2rad(turn_deg) * R / ds)
    for phi in np.linspace(0, np.deg2rad(turn_deg), n_arc):
        pts.append((R * np.cos(phi), R * np.sin(phi)))
    # exit: straight along tangent direction at the end of the arc
    phi = np.deg2rad(turn_deg)
    end = np.array([R * np.cos(phi), R * np.sin(phi)])
    tangent = np.array([-np.sin(phi), np.cos(phi)])
    for s in np.arange(ds, exit_len, ds):
        pts.append(tuple(end + s * tangent))
    return np.array(pts)


def pure_pursuit_steer(pos, heading, path, L1, lookahead, last_idx):
    # nearest point index (search forward only, for stability)
    window = path[last_idx:last_idx + 200]
    d = np.linalg.norm(window - pos, axis=1)
    idx = last_idx + int(np.argmin(d))
    # lookahead target
    target_idx = idx
    while target_idx < len(path) - 1 and np.linalg.norm(path[target_idx] - pos) < lookahead:
        target_idx += 1
    tgt = path[target_idx]
    alpha = np.arctan2(tgt[1] - pos[1], tgt[0] - pos[0]) - heading
    alpha = (alpha + np.pi) % (2 * np.pi) - np.pi
    delta = np.arctan2(2.0 * L1 * np.sin(alpha), lookahead)
    return delta, idx, target_idx >= len(path) - 2


def simulate(vehicle, path, speed=4.0, dt=0.05, lookahead=6.0):
    """Simulate the vehicle following `path`. The tractor rear axle is the reference point."""
    L1, M, L2 = vehicle["L1"], vehicle["M"], vehicle["L2"]
    articulated = L2 is not None

    # initial state: on the path start, heading along the path
    start_dir = path[5] - path[0]
    th1 = np.arctan2(start_dir[1], start_dir[0])
    x, y = path[0]
    th2 = th1

    log = []
    idx = 0
    for _ in range(int(200 / dt)):
        delta, idx, done = pure_pursuit_steer(np.array([x, y]), th1, path, L1, lookahead, idx)
        delta = np.clip(delta, -vehicle["max_steer"], vehicle["max_steer"])

        rear = np.array([x, y])
        front_axle = rear + L1 * np.array([np.cos(th1), np.sin(th1)])
        front_corner = rear + (L1 + vehicle["front_overhang"]) * np.array([np.cos(th1), np.sin(th1)])
        row = dict(x_rear=rear[0], y_rear=rear[1],
                   x_front=front_corner[0], y_front=front_corner[1],
                   steer_deg=np.rad2deg(delta))

        if articulated:
            hitch = rear + M * np.array([np.cos(th1), np.sin(th1)])
            trailer_axle = hitch - L2 * np.array([np.cos(th2), np.sin(th2)])
            row.update(x_trailer=trailer_axle[0], y_trailer=trailer_axle[1],
                       hitch_angle_deg=np.rad2deg((th1 - th2 + np.pi) % (2 * np.pi) - np.pi))
        log.append(row)

        # kinematics
        x += speed * np.cos(th1) * dt
        y += speed * np.sin(th1) * dt
        omega1 = speed / L1 * np.tan(delta)
        if articulated:
            # trailer yaw rate for an on-axle-offset hitch (M ahead of rear axle)
            omega2 = (speed / L2) * np.sin(th1 - th2) + (M / L2) * omega1 * np.cos(th1 - th2)
            th2 += omega2 * dt
        th1 += omega1 * dt
        if done:
            break
    return log


def radial_offtracking(log, R, key_x, key_y):
    """Inward deviation from the lane centre-line radius R (positive = cuts inside)."""
    xs = np.array([r[key_x] for r in log])
    ys = np.array([r[key_y] for r in log])
    radius = np.hypot(xs, ys)
    # only measure while inside the roundabout region (first and second quadrants of the arc)
    on_arc = ys > 0
    if not on_arc.any():
        return 0.0
    return float(np.max(R - radius[on_arc]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radii", type=float, nargs="+", default=[15, 20, 25, 30],
                    help="roundabout lane-centre radii to test [m]")
    ap.add_argument("--speed", type=float, default=4.0, help="m/s (~9 mph)")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    rows = []
    fig, axes = plt.subplots(1, len(args.radii), figsize=(4.2 * len(args.radii), 4.4))
    axes = np.atleast_1d(axes)
    for ax, R in zip(axes, args.radii):
        path = roundabout_path(R=R)
        truck = simulate(TRUCK, path, speed=args.speed)
        car = simulate(CAR, path, speed=args.speed)

        truck_off = radial_offtracking(truck, R, "x_trailer", "y_trailer")
        car_off = radial_offtracking(car, R, "x_rear", "y_rear")
        max_hitch = max(abs(r["hitch_angle_deg"]) for r in truck)
        rows.append(dict(radius_m=R, truck_trailer_offtracking_m=round(truck_off, 2),
                         car_offtracking_m=round(car_off, 2),
                         truck_max_hitch_angle_deg=round(max_hitch, 1)))

        circle = np.linspace(0, 2 * np.pi, 300)
        ax.plot(R * np.cos(circle), R * np.sin(circle), color="#bbbbbb", lw=1, ls="--", label="lane centre")
        ax.plot([r["x_front"] for r in truck], [r["y_front"] for r in truck], color="#1f5fa8", lw=1.8, label="tractor front")
        ax.plot([r["x_trailer"] for r in truck], [r["y_trailer"] for r in truck], color="#d0632b", lw=1.8, label="trailer axle")
        ax.plot([r["x_rear"] for r in car], [r["y_rear"] for r in car], color="#2e8b57", lw=1.2, ls=":", label="car rear axle")
        ax.set_aspect("equal")
        ax.set_title(f"R = {R:.0f} m\ntrailer cuts in {truck_off:.1f} m")
        ax.set_xlim(-R - 12, R + 12)
        ax.set_ylim(-R - 12, R + 12)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Swept path: articulated truck vs car at a roundabout (kinematic model)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    png = os.path.join(args.outdir, "trailer_swept_path.png")
    fig.savefig(png, dpi=150)

    import csv
    csv_path = os.path.join(args.outdir, "trailer_offtracking.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("radius | trailer off-tracking | car off-tracking | max hitch angle")
    for r in rows:
        print(f"{r['radius_m']:>5.0f}m | {r['truck_trailer_offtracking_m']:>18.2f}m | "
              f"{r['car_offtracking_m']:>14.2f}m | {r['truck_max_hitch_angle_deg']:>6.1f} deg")
    print(f"Saved {png} and {csv_path}")


if __name__ == "__main__":
    main()
