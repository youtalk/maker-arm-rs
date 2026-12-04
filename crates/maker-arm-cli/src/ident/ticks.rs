//! The run side of the identification: the free-motion rule and the hold model on the ticks
//! of a run (`free_motion_ticks`, `free_motion_rows` and `load_free_motion` of the lab's
//! `ident/fit.py`), and the `samples` command that writes them out.
//!
//! `runlog` gives a tick without a tracking row a NaN reference. The Python reads the nearest
//! tracking row's reference there. Such a tick is never valid, so no row that the fit uses
//! changes. Only the `ddq` that `samples` writes for it differs: null here.

use super::write_new;
use crate::runlog::{self, JointRow, MotorRow, RunLog};
use maker_arm::kinematics::ARM_DOF;
use serde_json::{json, Value};
use std::array::from_fn;
use std::io::Write;
use std::path::{Path, PathBuf};

/// `free_motion_ticks`: every tick of one run, with the free-motion rule.
pub(crate) struct Ticks {
    t: Vec<f64>,
    q: Vec<JointRow>,
    dq: Vec<JointRow>,
    /// The motor torque, less `tau_rip` where the tick has a tracking row.
    pub(crate) tau: Vec<JointRow>,
    kp: Vec<JointRow>,
    kd: Vec<JointRow>,
    /// The second centred difference of `q_r`.
    ddq: Vec<JointRow>,
    /// A tracking row with gate 1, not clamped, outside every prompt segment.
    pub(crate) free: Vec<bool>,
    /// `ddq` spans only regular steps between ticks with a tracking row.
    valid: Vec<bool>,
    /// Per step from tick k to k + 1: within half a period of the median step.
    regular: Vec<bool>,
}

fn arm_row(r: &MotorRow) -> JointRow {
    from_fn(|j| r[j])
}

/// numpy's median: the mean of the two middle values for an even count.
fn median(x: &[f64]) -> f64 {
    let mut s = x.to_vec();
    s.sort_by(f64::total_cmp);
    let m = s.len() / 2;
    match s.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => s[m],
        _ => (s[m - 1] + s[m]) / 2.0,
    }
}

/// `free_motion_ticks`. With `prefix`, `free` keeps only the ticks inside a `traj` segment whose
/// label starts with it.
pub(crate) fn free_motion_ticks(log: &RunLog, prefix: Option<&str>) -> Ticks {
    let (t, n) = (&log.t, log.t.len());
    let cols = |c: &[MotorRow]| c.iter().map(arm_row).collect::<Vec<_>>();
    let mut tau = cols(&log.tau);
    if log.has_tau_rip {
        for ((x, r), _) in tau
            .iter_mut()
            .zip(&log.tau_rip)
            .zip(&log.joined)
            .filter(|(_, &j)| j)
        {
            *x = from_fn(|j| x[j] - r[j]);
        }
    }
    let inside = |kind: &str, p: &str, at: f64| {
        let held = |s: &runlog::Segment| s.start_t <= at && at <= s.end_t;
        let hit = |s: &&runlog::Segment| s.kind == kind && s.label.starts_with(p);
        log.segments.iter().filter(hit).any(held)
    };
    let free = (0..n)
        .map(|i| {
            log.joined[i]
                && log.gate[i] == 1.0
                && !log.clamped[i]
                && !inside("prompt", "", t[i])
                && prefix.is_none_or(|p| inside("traj", p, t[i]))
        })
        .collect();
    let step: Vec<f64> = t.windows(2).map(|w| w[1] - w[0]).collect();
    let dt = median(&step);
    let regular: Vec<bool> = step.iter().map(|s| (s - dt).abs() < 0.5 * dt).collect();
    let mut ddq = vec![[0.0; ARM_DOF]; n];
    let mut valid = vec![false; n];
    if n > 4 {
        let r = &log.q_r;
        let span = |i: usize| t[i + 1] - t[i - 1];
        let vel: Vec<JointRow> = (0..n)
            .map(|i| match i {
                0 => [0.0; ARM_DOF],
                i if i == n - 1 => [0.0; ARM_DOF],
                i => from_fn(|j| (r[i + 1][j] - r[i - 1][j]) / span(i)),
            })
            .collect();
        for (i, d) in ddq.iter_mut().enumerate().take(n - 1).skip(1) {
            *d = from_fn(|j| (vel[i + 1][j] - vel[i - 1][j]) / span(i));
        }
        // Tick i reads the reference at i - 2 to i + 2: those ticks joined, their steps regular.
        let good: Vec<bool> = (0..n - 1)
            .map(|k| regular[k] && log.joined[k + 1] && log.joined[k])
            .collect();
        for (i, v) in valid.iter_mut().enumerate().take(n - 2).skip(2) {
            *v = good[i - 2..i + 2].iter().all(|&g| g);
        }
    }
    Ticks {
        t: t.clone(),
        q: cols(&log.q),
        dq: cols(&log.dq),
        tau,
        kp: cols(&log.cmd_kp),
        kd: cols(&log.cmd_kd),
        ddq,
        free,
        valid,
        regular,
    }
}

/// `free_motion_rows`: the `hold_model` rows of the ticks, and the rows the fit uses.
struct Rows {
    q: Vec<JointRow>,
    dq: Vec<JointRow>,
    ddq: Vec<JointRow>,
    tau: Vec<JointRow>,
    used: Vec<bool>,
}

/// `free_motion_rows` and `hold_model`. Row k is tick k (`None`), or the hold from tick k to
/// tick k + 1: the mean state over the hold, the acceleration midway, and the torque less its
/// change through the hold under the PD law.
fn free_motion_rows(k: &Ticks, hold_steps: Option<u32>) -> Rows {
    let used = k.free.iter().zip(&k.valid).map(|(&f, &v)| f && v);
    let Some(h) = hold_steps else {
        return Rows {
            q: k.q.clone(),
            dq: k.dq.clone(),
            ddq: k.ddq.clone(),
            tau: k.tau.clone(),
            used: used.collect(),
        };
    };
    let used = used.zip(k.valid.iter().skip(1));
    let frac = match h {
        0 => 0.5,
        h => f64::from(h - 1) / (2.0 * f64::from(h)),
    };
    let step = |i: usize| -> JointRow { from_fn(|j| k.q[i + 1][j] - k.q[i][j]) };
    let v_mean = |i: usize| -> JointRow {
        let (s, period) = (step(i), k.t[i + 1] - k.t[i]);
        from_fn(|j| match h {
            0 => s[j] / period,
            h => s[j] / period + (k.dq[i][j] - k.dq[i + 1][j]) / f64::from(h),
        })
    };
    let q_mean = |i: usize| -> JointRow {
        let s = step(i);
        from_fn(|j| k.q[i][j] + frac * s[j])
    };
    let drive = |i: usize| -> JointRow {
        let (qm, vm) = (q_mean(i), v_mean(i));
        from_fn(|j| {
            k.tau[i][j] - k.kp[i][j] * (qm[j] - k.q[i][j]) - k.kd[i][j] * (vm[j] - k.dq[i][j])
        })
    };
    let m = k.t.len().saturating_sub(1);
    Rows {
        q: (0..m).map(q_mean).collect(),
        dq: (0..m).map(v_mean).collect(),
        ddq: (0..m)
            .map(|i| from_fn(|j| 0.5 * (k.ddq[i][j] + k.ddq[i + 1][j])))
            .collect(),
        tau: (0..m).map(drive).collect(),
        used: used.map(|(u, &v)| u && v).collect(),
    }
}

/// `load_free_motion`: the rows of one run that the fit uses, and the counts behind them.
pub(super) struct Samples {
    pub(super) q: Vec<JointRow>,
    pub(super) dq: Vec<JointRow>,
    pub(super) ddq: Vec<JointRow>,
    pub(super) tau: Vec<JointRow>,
    pub(super) ticks: usize,
    pub(super) free: usize,
    pub(super) samples: usize,
}

pub(super) fn load_free_motion(
    log: &RunLog,
    hold_steps: Option<u32>,
    prefix: Option<&str>,
) -> Samples {
    let k = free_motion_ticks(log, prefix);
    let r = free_motion_rows(&k, hold_steps);
    let pick = |c: &[JointRow]| -> Vec<JointRow> {
        c.iter()
            .zip(&r.used)
            .filter(|(_, &u)| u)
            .map(|(x, _)| *x)
            .collect()
    };
    Samples {
        q: pick(&r.q),
        dq: pick(&r.dq),
        ddq: pick(&r.ddq),
        tau: pick(&r.tau),
        ticks: k.t.len(),
        free: k.free.iter().filter(|&&f| f).count(),
        samples: r.used.iter().filter(|&&u| u).count(),
    }
}

/// `maker-arm-cli samples`: every tick of `logs` in file order, one JSON object per line, with
/// what `free_motion_ticks(path, columns=("temp",))` and `free_motion_rows` return for it. A
/// non-finite number is null. The first line is a header: the hold model and the logs, because
/// a row does not say which hold model made its `hold`. A tick's `segment` is the last segment
/// that holds it, as the lab's training reads segments.
pub fn samples(logs: &[PathBuf], hold_steps: Option<u32>, out: &Path) -> Result<(), String> {
    if out.exists() {
        return Err(format!(
            "{}: exists; a samples file is never overwritten",
            out.display()
        ));
    }
    let runs = logs
        .iter()
        .map(|p| runlog::read(p))
        .collect::<Result<Vec<_>, _>>()?;
    // A row names its run by the file stem, so two runs of one name would read as one.
    for (i, log) in runs.iter().enumerate() {
        if runs[..i].iter().any(|r| r.name == log.name) {
            return Err(format!(
                "two logs named {}: a samples row names its run by the file stem",
                log.name
            ));
        }
    }
    let at = |e: std::io::Error| format!("{}: {e}", out.display());
    let mut w = std::io::BufWriter::new(write_new(out)?);
    let header = json!({"header": {
        "hold_steps": hold_steps,
        "logs": logs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "maker_arm_cli": env!("CARGO_PKG_VERSION"),
    }});
    serde_json::to_writer(&mut w, &header).map_err(|e| e.to_string())?;
    w.write_all(b"\n").map_err(at)?;
    for log in &runs {
        let k = free_motion_ticks(log, None);
        let rows = free_motion_rows(&k, hold_steps);
        for (i, &t) in k.t.iter().enumerate() {
            let hold = if i < rows.q.len() {
                json!({"q": rows.q[i], "dq": rows.dq[i], "ddq": rows.ddq[i], "tau": rows.tau[i]})
            } else {
                Value::Null
            };
            let line = json!({
                "run": log.name,
                "t": t,
                "q": k.q[i],
                "dq": k.dq[i],
                "tau": k.tau[i],
                "temp": log.temp[i],
                "ddq": k.ddq[i],
                "free": k.free[i],
                "valid": k.valid[i],
                "regular": k.regular.get(i).copied().unwrap_or(false),
                "segment": log.segments.iter().rposition(|s| s.start_t <= t && t <= s.end_t),
                "hold": hold,
                "use": rows.used.get(i).copied().unwrap_or(false),
            });
            serde_json::to_writer(&mut w, &line).map_err(|e| e.to_string())?;
            w.write_all(b"\n").map_err(at)?;
        }
    }
    w.flush().map_err(at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runlog::Segment;

    const DT: f64 = 0.005;

    /// Every number of a nested list, in order.
    fn flat(v: &Value) -> Vec<f64> {
        match v {
            Value::Array(a) => a.iter().flat_map(flat).collect(),
            x => vec![x.as_f64().unwrap()],
        }
    }

    fn close(a: &[f64], b: &[f64], tol: f64) {
        let worst = a
            .iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            a.len() == b.len() && worst <= tol,
            "worst {worst:e} > {tol:e}"
        );
    }

    fn joint_rows(v: &[f64]) -> Vec<JointRow> {
        v.chunks_exact(ARM_DOF)
            .map(|r| r.try_into().unwrap())
            .collect()
    }

    /// `n` ticks at `t`, each with a tracking row with gate 1; the joints move along `q = t^2`,
    /// so the reference's centred difference reads `ddq = 2` exactly.
    fn run(t: Vec<f64>) -> RunLog {
        let n = t.len();
        let q: Vec<JointRow> = t.iter().map(|&t| [t * t; ARM_DOF]).collect();
        let seven = |r: &JointRow| -> MotorRow { from_fn(|j| r.get(j).copied().unwrap_or(0.0)) };
        RunLog {
            clamped: vec![false; n],
            q: q.iter().map(seven).collect(),
            dq: t.iter().map(|&t| [2.0 * t; 7]).collect(),
            tau: vec![[1.0; 7]; n],
            temp: vec![[30.0; 7]; n],
            cmd_kp: vec![[0.0; 7]; n],
            cmd_kd: vec![[0.0; 7]; n],
            joined: vec![true; n],
            gate: vec![1.0; n],
            q_r: q,
            tau_rip: vec![[0.25; ARM_DOF]; n],
            t,
            ..RunLog::default()
        }
    }

    fn ticks(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 * DT).collect()
    }

    fn traj(start: f64, end: f64, kind: &str, label: &str) -> Segment {
        Segment {
            start_t: start,
            end_t: end,
            kind: kind.into(),
            label: label.into(),
        }
    }

    fn which(flags: &[bool], want: bool) -> Vec<usize> {
        (0..flags.len()).filter(|&i| flags[i] == want).collect()
    }

    #[test]
    fn the_golden_hold_rows_are_the_pythons() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ident_golden.json"
        );
        let g: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let h = &g["hold"];
        let col = |k: &str| joint_rows(&flat(&h[k]));
        let k = Ticks {
            t: flat(&h["t"]),
            q: col("q"),
            dq: col("dq"),
            tau: col("tau"),
            kp: col("kp"),
            kd: col("kd"),
            ddq: col("ddq"),
            free: vec![true; 6],
            valid: vec![true; 6],
            regular: vec![true; 5],
        };
        for (name, steps) in [("none", None), ("0", Some(0)), ("5", Some(5))] {
            let r = free_motion_rows(&k, steps);
            let want = h["rows"][name].as_array().unwrap();
            for (got, want) in [&r.q, &r.dq, &r.ddq, &r.tau].into_iter().zip(want) {
                close(got.as_flattened(), &flat(want), 1e-12);
            }
        }
    }

    #[test]
    fn the_free_motion_rule_reads_the_gate_the_clamp_the_prompts_and_the_stencil() {
        let mut t = ticks(40);
        t[31..].iter_mut().for_each(|t| *t += 0.004); // one long step, from tick 30 to 31
        let mut log = run(t);
        log.gate[5] = 0.0; // the gate fell
        log.clamped[8] = true;
        let (t12, t13) = (log.t[12], log.t[13]);
        log.segments.push(traj(t12, t13, "prompt", "tag"));
        // tick 20 has no tracking row
        (log.joined[20], log.gate[20], log.q_r[20]) = (false, f64::NAN, [f64::NAN; ARM_DOF]);
        let k = free_motion_ticks(&log, None);
        assert_eq!(which(&k.free, false), [5, 8, 12, 13, 20]);
        assert_eq!(which(&k.regular, false), [30]);
        // the stencil of tick i reads ticks i - 2 to i + 2 and the steps between them
        let mut invalid = vec![0, 1, 38, 39];
        invalid.extend(18..=22);
        invalid.extend(29..=32);
        invalid.sort();
        assert_eq!(which(&k.valid, false), invalid);
        for (ddq, _) in k.ddq.iter().zip(&k.valid).filter(|(_, &v)| v) {
            close(ddq, &[2.0; ARM_DOF], 1e-9);
        }
        // a run without ripple lines keeps its torque
        assert!(k.tau.iter().all(|r| *r == [1.0; ARM_DOF]));
        let r = free_motion_rows(&k, Some(0));
        assert_eq!(r.used.len(), 39);
        assert!(r
            .used
            .iter()
            .zip(&k.free)
            .zip(&k.valid)
            .zip(&k.valid[1..])
            .all(|(((&u, &f), &v), &next)| u == (f && v && next)));
    }

    #[test]
    fn the_torque_is_less_the_ripple_feed_forward_where_a_tracking_row_joins() {
        let mut log = run(ticks(10));
        log.has_tau_rip = true;
        (log.joined[5], log.tau_rip[5]) = (false, [f64::NAN; ARM_DOF]);
        let k = free_motion_ticks(&log, None);
        for (i, tau) in k.tau.iter().enumerate() {
            assert_eq!(*tau, [if i == 5 { 1.0 } else { 0.75 }; ARM_DOF], "tick {i}");
        }
    }

    #[test]
    fn a_segment_prefix_keeps_only_the_named_traj_segments() {
        let mut log = run(ticks(400));
        let t = log.t.clone();
        log.segments = vec![
            traj(t[0], t[199], "traj", "exc_08.npz"),
            traj(t[200], t[399], "traj", "static_00.npz"),
            traj(t[0], t[100], "approach", "static_00.npz"),
        ];
        let count = |p: Option<&str>| load_free_motion(&log, None, p).samples;
        let (exc, stat) = (count(Some("exc_")), count(Some("static_")));
        assert_eq!((exc, stat, count(None)), (198, 198, 396));
        assert_eq!(count(Some("none_")), 0);
        let k = free_motion_ticks(&log, Some("exc_"));
        assert_eq!(which(&k.free, true), (0..200).collect::<Vec<_>>());
    }

    #[test]
    fn the_hold_model_reads_none_0_and_n_steps() {
        // A constant velocity v through every hold, kp and kd fixed: the mean velocity is v and
        // the torque changes by -kp v T / 2 (continuous) or -kp v T (n - 1) / 2n (n steps).
        let (v, kp, kd, n) = (0.3, 40.0, 1.5, 8);
        let t = ticks(n);
        let k = Ticks {
            q: t.iter().map(|&t| [0.1 + v * t; ARM_DOF]).collect(),
            dq: vec![[v; ARM_DOF]; n],
            tau: vec![[0.5; ARM_DOF]; n],
            kp: vec![[kp; ARM_DOF]; n],
            kd: vec![[kd; ARM_DOF]; n],
            ddq: vec![[0.0; ARM_DOF]; n],
            free: vec![true; n],
            valid: vec![true; n],
            regular: vec![true; n - 1],
            t,
        };
        let r = free_motion_rows(&k, None);
        assert_eq!((r.q.len(), r.used.len()), (n, n));
        assert!(r.q == k.q && r.tau == k.tau && r.used.iter().all(|&u| u));
        for (steps, frac) in [(0, 0.5), (1, 0.0), (5, 0.4)] {
            let r = free_motion_rows(&k, Some(steps));
            assert_eq!((r.q.len(), r.used.len()), (n - 1, n - 1));
            for ((dq, q), (tau, start)) in r.dq.iter().zip(&r.q).zip(r.tau.iter().zip(&k.q)) {
                close(dq, &[v; ARM_DOF], 1e-12);
                close(q, &[start[0] + frac * v * DT; ARM_DOF], 1e-12);
                close(tau, &[0.5 - kp * frac * v * DT; ARM_DOF], 1e-12);
            }
        }
    }
}
