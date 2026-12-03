//! `maker-arm-cli friction`: the low-speed term of the friction law, fitted from the slow sweeps
//! of runs. The code is the port of the lab's `real/friction.py` and `scripts/real_friction_fit.py`,
//! constant for constant.
//!
//! The law is `(coulomb + (static - coulomb) exp(-(v / stribeck_v)^2)) tanh(v / eps) + viscous v`.
//! On a slow sweep the torque is a function of the angle plus the friction along the motion, so
//! one least squares per sweep gives the friction at its speed. The fit then picks `static` and
//! `stribeck_v` from a grid and keeps the other three values.

use crate::ident::ticks::free_motion_ticks;
use crate::ripple::{lstsq, write_new};
use crate::runlog::{self, RunLog};
use crate::sweep::{self, SLOW_MIN_ROWS, SLOW_PREFIX};
use maker_arm::kinematics::ARM_DOF;
use nalgebra::{DMatrix, DVector};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// N m: the largest `static - coulomb` the fit gives (`STATIC_EXTRA_MAX`).
const STATIC_EXTRA_MAX: f64 = 0.3;
/// N m: the grid step of `static` (`STATIC_STEP`).
const STATIC_STEP: f64 = 0.005;

/// `(coulomb, viscous, eps, static, stribeck_v)`.
type Law = [f64; 5];
/// One sweep: its cruise speed, the friction seen there and the rows behind it.
type Point = (f64, f64, usize);

#[derive(Debug, Default)]
pub struct Options {
    pub logs: Vec<PathBuf>,
    pub dynamics: PathBuf,
    pub out: PathBuf,
}

/// The port of `friction.law`: the friction torque at the velocity `v`, N m.
fn law(v: f64, f: &Law) -> f64 {
    let [coulomb, viscous, eps, stat, stribeck_v] = *f;
    let dry = coulomb + (stat - coulomb) * (-(v / stribeck_v).powi(2)).exp();
    dry * (v / eps).tanh() + viscous * v
}

/// The port of `STATIC_STEP`'s grid, `f[0] + numpy.arange(0, STATIC_EXTRA_MAX + 1e-9, step)`:
/// numpy takes `i * step` for `i` below `ceil(stop / step)`.
fn static_grid(coulomb: f64) -> Vec<f64> {
    let n = ((STATIC_EXTRA_MAX + 1e-9) / STATIC_STEP).ceil() as usize;
    (0..n).map(|i| coulomb + i as f64 * STATIC_STEP).collect()
}

/// The port of `STRIBECK_V = numpy.geomspace(0.02, 1.0, 40)`, rad/s: `10 ** linspace(log10 a,
/// log10 b, n)` with both end points set to `a` and `b`.
fn stribeck_grid() -> Vec<f64> {
    const N: usize = 40;
    let (a, b): (f64, f64) = (0.02, 1.0);
    let (lo, hi) = (a.log10(), b.log10());
    let step = (hi - lo) / (N - 1) as f64;
    let mut g: Vec<f64> = (0..N).map(|i| 10f64.powf(i as f64 * step + lo)).collect();
    g[0] = a;
    g[N - 1] = b;
    g
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// The port of `friction.seen`: joint -> one `Point` per slow sweep that has free cruise rows in
/// both directions. The friction is the coefficient of the direction in a least squares of the
/// torque (`free_motion_ticks`' `tau`, less `tau_rip`) on a cubic in the angle and that direction.
fn seen(logs: &[RunLog]) -> Result<BTreeMap<usize, Vec<Point>>, String> {
    let mut out: BTreeMap<usize, Vec<Point>> = BTreeMap::new();
    for log in logs {
        let ticks = free_motion_ticks(log, None);
        let mut segs: Vec<_> = log.segments.iter().collect();
        segs.sort_by(|a, b| a.start_t.total_cmp(&b.start_t));
        for seg in segs {
            if seg.kind != "traj" || !seg.label.starts_with(SLOW_PREFIX) {
                continue;
            }
            let Some((j, speed, legs)) = sweep::legs(log, seg) else {
                continue;
            };
            let legs: Vec<Vec<usize>> = legs
                .into_iter()
                .map(|l| l.into_iter().filter(|&i| ticks.free[i]).collect::<Vec<_>>())
                .filter(|l| l.len() >= SLOW_MIN_ROWS)
                .collect();
            let way: Vec<f64> = legs
                .iter()
                .map(|l| sign(log.q_r[l[l.len() - 1]][j] - log.q_r[l[0]][j]))
                .collect();
            if !(way.contains(&1.0) && way.contains(&-1.0)) {
                continue;
            }
            let rows: Vec<usize> = legs.iter().flatten().copied().collect();
            let x: Vec<f64> = rows.iter().map(|&i| log.q[i][j]).collect();
            let dir = legs.iter().zip(&way).flat_map(|(l, &w)| vec![w; l.len()]);
            let dir: Vec<f64> = dir.collect();
            let d = sweep::design(&x, &[]);
            let a = DMatrix::from_fn(rows.len(), 5, |i, c| if c < 4 { d[(i, c)] } else { dir[i] });
            let y = DVector::from_iterator(rows.len(), rows.iter().map(|&i| ticks.tau[i][j]));
            let coef = lstsq(&a, &y)?;
            out.entry(j).or_default().push((speed, coef[4], rows.len()));
        }
    }
    Ok(out)
}

/// The port of `friction.fit_joint`: `f` with the `static` and `stribeck_v` that bring the law
/// closest to `points`, weighted by the rows. The first minimum of the grid wins, `static` runs
/// over the outer loop.
fn fit_joint(points: &[Point], f: &Law) -> Law {
    let (statics, stribecks) = (static_grid(f[0]), stribeck_grid());
    let cost = |g: &Law| -> f64 {
        points
            .iter()
            .map(|&(v, tau, rows)| rows as f64 * (law(v, g) - tau).powi(2))
            .sum()
    };
    let mut best = (f64::INFINITY, *f);
    for &s in &statics {
        for &v in &stribecks {
            let g = [f[0], f[1], f[2], s, v];
            let c = cost(&g);
            if c < best.0 {
                best = (c, g);
            }
        }
    }
    best.1
}

/// The port of `friction.fit`: the six tuples with the low-speed term fitted on the slow sweeps
/// of `logs`, and per fitted joint the speeds, the friction seen there and the law before and
/// after. A joint with no slow sweep keeps its tuple.
fn fit(logs: &[RunLog], friction: &Value) -> Result<(Vec<Law>, Value), String> {
    let bad = "friction needs six (coulomb, viscous, eps, static, stribeck_v)";
    let rows = friction
        .as_array()
        .filter(|r| r.len() == ARM_DOF)
        .ok_or(bad)?;
    let mut out: Vec<Law> = Vec::new();
    for r in rows {
        let v: Option<Vec<f64>> = r.as_array().ok_or(bad)?.iter().map(Value::as_f64).collect();
        out.push(v.and_then(|v| v.try_into().ok()).ok_or(bad)?);
    }
    let points = seen(logs)?;
    if points.is_empty() {
        return Err(format!(
            "no slow sweep with both directions in {} logs",
            logs.len()
        ));
    }
    let mut report = Map::new();
    for (j, pts) in &points {
        let speed: Vec<f64> = pts.iter().map(|p| p.0).collect();
        let at = |f: &Law| speed.iter().map(|&v| law(v, f)).collect::<Vec<_>>();
        let before = at(&out[*j]);
        out[*j] = fit_joint(pts, &out[*j]);
        report.insert(
            format!("j{}", j + 1),
            json!({
                "speed": speed,
                "seen": pts.iter().map(|p| p.1).collect::<Vec<_>>(),
                "law_before": before,
                "law_after": at(&out[*j]),
                "static": out[*j][3],
                "stribeck_v": out[*j][4],
            }),
        );
    }
    Ok((out, Value::Object(report)))
}

/// The port of `real_friction_fit.run`. The output is never overwritten. Returns the summary
/// `{out, joints}` that the command prints.
pub fn run(o: &Options) -> Result<Value, String> {
    if o.out.exists() {
        return Err(format!(
            "{} exists; nothing is ever overwritten",
            o.out.display()
        ));
    }
    let shown = o.dynamics.display();
    let body = std::fs::read_to_string(&o.dynamics).map_err(|e| format!("{shown}: {e}"))?;
    let Value::Object(mut dynamics) =
        serde_json::from_str(&body).map_err(|e| format!("{shown}: {e}"))?
    else {
        return Err(format!("{shown}: not a JSON object"));
    };
    let friction = dynamics
        .get("friction")
        .ok_or_else(|| format!("{shown}: friction: missing"))?
        .clone();
    let Some(Value::Object(mut provenance)) = dynamics.get("provenance").cloned() else {
        return Err(format!("{shown}: provenance: missing or not an object"));
    };
    let logs = o
        .logs
        .iter()
        .map(|p| runlog::read(p))
        .collect::<Result<Vec<_>, _>>()?;
    let (fitted, joints) = fit(&logs, &friction)?;
    let names: Vec<String> = o.logs.iter().map(|p| p.display().to_string()).collect();
    provenance.insert(
        "low_speed_friction".into(),
        json!({"logs": names, "joints": joints, "maker_arm_cli": env!("CARGO_PKG_VERSION")}),
    );
    dynamics.insert("friction".into(), json!(fitted));
    dynamics.insert("provenance".into(), Value::Object(provenance));
    write_new(&o.out, &Value::Object(dynamics))?;
    Ok(json!({"out": o.out.display().to_string(), "joints": joints}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runlog::{Segment, ROW};

    const DT: f64 = 0.005;
    const IDENT: Law = [0.07, 0.3, 0.05, 0.07, 0.02];
    const TRUTH: Law = [0.07, 0.3, 0.05, 0.22, 0.15];
    const SPEEDS: [f64; 3] = [0.05, 0.15, 0.25];

    /// A run of slow sweeps of `joint`, one per speed: 0.4 rad up and back at constant speed.
    /// The torque is a slope in the angle, the friction law of `truth` along the motion and,
    /// with `rip`, a feed-forward of 0.08 N m along the motion that is also logged as `tau_rip`.
    fn run_of(joint: usize, speeds: &[f64], truth: &Law, rip: bool) -> RunLog {
        let mut log = RunLog::default();
        let mut t0 = 0.0;
        for &speed in speeds {
            let n = (2.0 * 0.4 / speed / DT).round() as usize;
            for i in 0..n {
                let t = i as f64 * DT;
                let up = t * speed < 0.4;
                let x = 1.0 + if up { t * speed } else { 0.8 - t * speed };
                let way = if up { 1.0 } else { -1.0 };
                let mut q = [1.0; ROW];
                q[joint] = x;
                let mut tau = [0.0; ROW];
                tau[joint] = 1.5 * x + way * law(speed, truth);
                let mut tau_rip = [0.0; ARM_DOF];
                if rip {
                    tau_rip[joint] = 0.08 * way;
                    tau[joint] += tau_rip[joint];
                }
                log.t.push(t0 + t);
                log.q.push(q);
                log.dq.push([0.0; ROW]);
                log.tau.push(tau);
                log.cmd_kp.push([0.0; ROW]);
                log.cmd_kd.push([0.0; ROW]);
                log.clamped.push(false);
                log.joined.push(true);
                log.gate.push(1.0);
                log.q_r.push([q[0], q[1], q[2], q[3], q[4], q[5]]);
                log.tau_rip.push(tau_rip);
            }
            log.segments.push(Segment {
                start_t: t0 - DT / 2.0,
                end_t: t0 + n as f64 * DT - DT / 2.0,
                kind: "traj".into(),
                label: format!("slow_j{}_v{:03}.npz", joint + 1, (100.0 * speed).round()),
            });
            t0 += n as f64 * DT;
        }
        log.has_tau_rip = rip;
        log
    }

    fn six(f: Law) -> Value {
        json!(vec![f; ARM_DOF])
    }

    fn array(v: &Value) -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    }

    #[test]
    fn the_law_has_the_hand_values() {
        assert_eq!(law(0.0, &TRUTH), 0.0);
        // static = coulomb: 0.07 tanh(1) + 0.3 * 0.05 (numpy, printed).
        assert!((law(0.05, &IDENT) - 0.06831159091690354).abs() < 1e-15);
        // (0.1 + 0.2 exp(-1)) tanh(0.5) at v = stribeck_v = 0.5, eps 1, viscous 0.
        let f = [0.1, 0.0, 1.0, 0.3, 0.5];
        assert!((law(0.5, &f) - 0.08021239603971056).abs() < 1e-15);
        assert_eq!(law(-0.5, &f), -law(0.5, &f));
    }

    #[test]
    fn the_grids_are_numpys() {
        // Printed by numpy: geomspace(0.02, 1.0, 40) and 0.07 + arange(0, 0.3 + 1e-9, 0.005).
        let g = stribeck_grid();
        assert_eq!(g.len(), 40);
        for (i, want) in [
            (0, 0.02),
            (1, 0.022110233502181487),
            (13, 0.07368062997280773),
            (26, 0.2714417616594907),
            (38, 0.9045585157672229),
            (39, 1.0),
        ] {
            assert!((g[i] - want).abs() < 1e-15, "{i}: {} {want}", g[i]);
        }
        let s = static_grid(0.07);
        assert_eq!(s.len(), 61);
        for (i, want) in [
            (0, 0.07),
            (1, 0.07500000000000001),
            (17, 0.15500000000000003),
            (40, 0.27),
            (60, 0.37),
        ] {
            assert!((s[i] - want).abs() < 1e-15, "{i}: {} {want}", s[i]);
        }
    }

    #[test]
    fn the_fit_recovers_the_friction_at_the_swept_speeds() {
        // Joint 2 is swept, so the other joints keep their tuples.
        let log = run_of(1, &SPEEDS, &TRUTH, false);
        let (fitted, report) = fit(&[log], &six(IDENT)).unwrap();
        let names: Vec<_> = report.as_object().unwrap().keys().cloned().collect();
        assert_eq!(names, ["j2"]);
        assert_eq!(fitted[0], IDENT);
        assert_eq!(fitted[1][..3], IDENT[..3]);
        let j2 = &report["j2"];
        let want = SPEEDS.map(|v| law(v, &TRUTH));
        for (got, (speed, w)) in array(&j2["seen"]).iter().zip(SPEEDS.iter().zip(want)) {
            assert!((got - w).abs() < 1e-6, "{speed}: {got} {w}");
        }
        for (got, w) in array(&j2["law_after"]).iter().zip(want) {
            assert!((got - w).abs() < 6e-3, "{got} {w}");
        }
        let before = array(&j2["law_before"]);
        assert!(before.iter().zip(want).any(|(b, w)| (b - w).abs() > 0.04));
        assert!((fitted[1][3] - TRUTH[3]).abs() < 0.02);
    }

    #[test]
    fn the_fit_reads_the_torque_less_the_ripple_feed_forward() {
        // A feed-forward with a mean along the motion is not friction.
        let log = run_of(1, &SPEEDS, &TRUTH, true);
        let (_, report) = fit(&[log], &six(IDENT)).unwrap();
        for (got, v) in array(&report["j2"]["seen"]).iter().zip(SPEEDS) {
            assert!((got - law(v, &TRUTH)).abs() < 1e-6, "{got}");
        }
    }

    #[test]
    fn the_term_only_adds_and_has_a_bound() {
        let under = run_of(3, &SPEEDS, &[0.02, 0.0, 0.05, 0.02, 0.02], false);
        let (f, _) = fit(&[under], &six(IDENT)).unwrap();
        assert_eq!(f[3][3], IDENT[0]);
        let over = run_of(3, &SPEEDS, &[0.07, 0.3, 0.05, 0.9, 0.5], false);
        let (f, _) = fit(&[over], &six(IDENT)).unwrap();
        assert!((f[3][3] - (IDENT[0] + STATIC_EXTRA_MAX)).abs() < 1e-12);
    }

    #[test]
    fn a_sweep_with_one_direction_is_not_read() {
        // One sweep at 0.05 rad/s turns at row 1600: the rows after it are not joined.
        let mut log = run_of(1, &[0.05], &TRUTH, false);
        log.joined[1600..].fill(false);
        let e = fit(&[log], &six(IDENT)).unwrap_err();
        assert!(
            e.contains("no slow sweep with both directions in 1 logs"),
            "{e}"
        );
    }

    #[test]
    fn logs_without_a_slow_sweep_and_a_short_tuple_are_refused() {
        let log = run_of(1, &SPEEDS, &TRUTH, false);
        let short = json!(vec![IDENT[..3].to_vec(); ARM_DOF]);
        assert!(fit(&[log], &short).unwrap_err().contains("six"));
        let e = fit(&[], &six(IDENT)).unwrap_err();
        assert!(e.contains("no slow sweep"), "{e}");
    }
}
