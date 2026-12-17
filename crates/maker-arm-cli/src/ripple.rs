//! `maker-arm-cli ripple`: the torque ripple lines of the motors, fitted from the slow sweeps of
//! runs. The code is the port of the lab's `real/ripple.py` and `scripts/real_ripple_fit.py`,
//! constant for constant.
//!
//! On a slow constant-speed leg the motor torque follows the ripple almost statically, so the
//! part of the measured torque that repeats with the joint angle is the feed-forward the command
//! must carry. Per joint the fit is a cubic in the angle per leg plus the lines, shared by the
//! legs. The output is the tracking parameter file for `serve --params`.

use crate::runlog::{self, RunLog};
use crate::sweep::{self, SLOW_PREFIX};
use maker_arm::kinematics::ARM_DOF;
use nalgebra::{DMatrix, DVector, SVD};
use serde_json::{json, Map, Value};
use std::io::Write;
use std::path::{Path, PathBuf};

/// rad/s: the fastest leg the fit reads (`MAX_SPEED`).
const MAX_SPEED: f64 = 0.06;
/// `ripple_lead`: 1.5 loop periods, one from the angle to its command and half for the hold of
/// the command (`LEAD_S`).
const LEAD_S: f64 = 0.008;
/// N m: a line under this amplitude is left out (`MIN_AMP`).
const MIN_AMP: f64 = 0.01;
/// N m: maker-arm-rs refuses a joint whose line amplitudes sum to more (`RIPPLE_MAX`).
const RIPPLE_MAX: f64 = 0.5;

/// One leg: the angles and the motor torque of its rows.
type Leg = (Vec<f64>, Vec<f64>);

#[derive(Debug, Default)]
pub struct RippleOptions {
    pub logs: Vec<PathBuf>,
    pub heldout: Vec<PathBuf>,
    pub base: Option<PathBuf>,
    pub out: PathBuf,
    pub report: PathBuf,
}

/// The port of `ripple.sweep_legs`, per joint: the legs of the slow sweeps (`traj` segments
/// whose label starts with `SLOW_PREFIX`) at `MAX_SPEED` or slower.
fn sweep_legs(logs: &[RunLog], cpr: &[f64; ARM_DOF]) -> [Vec<Leg>; ARM_DOF] {
    let mut out: [Vec<Leg>; ARM_DOF] = Default::default();
    for log in logs {
        let mut segs: Vec<_> = log.segments.iter().collect();
        segs.sort_by(|a, b| a.start_t.total_cmp(&b.start_t));
        for seg in segs {
            if seg.kind != "traj" || !seg.label.starts_with(SLOW_PREFIX) {
                continue;
            }
            let Some((j, speed, legs)) = sweep::legs(log, seg) else {
                continue;
            };
            if speed > MAX_SPEED {
                continue;
            }
            for leg in legs {
                let x: Vec<f64> = leg.iter().map(|&i| log.q[i][j]).collect();
                if sweep::long_enough(&x, cpr[j]) {
                    out[j].push((x, leg.iter().map(|&i| log.tau[i][j]).collect()));
                }
            }
        }
    }
    out
}

/// The port of `ripple._solve`: each leg has its own cubic, the lines are shared. Returns the
/// coefficients (the 2 L line ones first) and the residual. The least squares is `lstsq`.
fn solve(legs: &[Leg], lines: &[f64]) -> Result<(DVector<f64>, DVector<f64>), String> {
    let k = 2 * lines.len();
    let rows: usize = legs.iter().map(|(x, _)| x.len()).sum();
    let mut a = DMatrix::zeros(rows, k + 4 * legs.len());
    let mut row = 0;
    for (i, (x, _)) in legs.iter().enumerate() {
        let d = sweep::design(x, lines);
        a.view_mut((row, 0), (x.len(), k))
            .copy_from(&d.columns(4, k));
        a.view_mut((row, k + 4 * i), (x.len(), 4))
            .copy_from(&d.columns(0, 4));
        row += x.len();
    }
    let y = DVector::from_iterator(rows, legs.iter().flat_map(|(_, tau)| tau.iter().copied()));
    let coef = lstsq(&a, &y)?;
    let resid = &y - &a * &coef;
    Ok((coef, resid))
}

/// `numpy.linalg.lstsq(a, y, rcond=None)`: the SVD solution with numpy's default cut of
/// singular values. A non-finite input is an error: nalgebra's SVD does not end on one.
pub(crate) fn lstsq(a: &DMatrix<f64>, y: &DVector<f64>) -> Result<DVector<f64>, String> {
    if !a.iter().chain(y.iter()).all(|v| v.is_finite()) {
        return Err("a reading in the fitted rows is not a finite number".into());
    }
    let svd = SVD::new(a.clone(), true, true);
    let s_max = svd.singular_values.max();
    let eps = f64::EPSILON * a.nrows().max(a.ncols()) as f64 * s_max;
    svd.solve(y, eps).map_err(str::to_string)
}

fn variance(v: &[f64]) -> f64 {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64
}

fn rms(v: &DVector<f64>) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

/// Python's `round(x, 5)`: the decimal digits are exact, so the text round trip is the same.
fn round5(x: f64) -> f64 {
    format!("{x:.5}").parse().unwrap_or(x)
}

/// The port of `ripple.fit`: `(params, report)` from the slow sweeps of `logs`. `params` is
/// `{"ripple", "ripple_lead"}` as maker-arm-rs reads them; a joint with no slow leg gets four
/// zero lines. The report holds per fitted joint the lines, their amplitudes (N m), the leg
/// count, the torque RMS about the cubics without and with the lines and, with `heldout` runs,
/// the share of their torque about its cubic that the lines explain, per leg.
fn fit(logs: &[RunLog], heldout: &[RunLog]) -> Result<(Value, Value), String> {
    let cpr = sweep::cycles_per_turn(logs.iter().chain(heldout))?;
    let (train, test) = (sweep_legs(logs, &cpr), sweep_legs(heldout, &cpr));
    if train.iter().all(Vec::is_empty) {
        return Err(format!(
            "no slow sweep at {MAX_SPEED} rad/s or slower in {} logs",
            logs.len()
        ));
    }
    let mut ripple = vec![vec![[0.0; 3]; sweep::HARMONICS.len()]; ARM_DOF];
    let mut report = Map::new();
    for (j, legs) in train.iter().enumerate().filter(|(_, l)| !l.is_empty()) {
        let lines = sweep::lines(cpr[j]);
        let (coef, resid) = solve(legs, &lines)?;
        let (_, bare) = solve(legs, &[])?;
        let pairs: Vec<(f64, f64)> = (0..lines.len())
            .map(|i| (coef[2 * i], coef[2 * i + 1]))
            .collect();
        let amp: Vec<f64> = pairs.iter().map(|&(s, c)| s.hypot(c)).collect();
        let kept_sum: f64 = amp.iter().filter(|&&a| a >= MIN_AMP).sum();
        if kept_sum > RIPPLE_MAX {
            return Err(format!(
                "j{}: the line amplitudes sum to {kept_sum:.3} N m, over the {RIPPLE_MAX} N m \
                 that maker-arm-rs accepts",
                j + 1
            ));
        }
        for (i, (&n, &(s, c))) in lines.iter().zip(&pairs).enumerate() {
            if amp[i] >= MIN_AMP {
                ripple[j][i] = [n, round5(s), round5(c)];
            }
        }
        let mut explained = Vec::new();
        for leg in &test[j] {
            let (x, tau) = leg;
            let (_, base) = solve(std::slice::from_ref(leg), &[])?;
            let pred = |x: f64| {
                ripple[j].iter().fold(0.0, |acc, [n, s, c]| {
                    acc + s * (n * x).sin() + c * (n * x).cos()
                })
            };
            let left_tau = x.iter().zip(tau).map(|(&x, &t)| t - pred(x)).collect();
            let (_, left) = solve(&[(x.clone(), left_tau)], &[])?;
            explained.push(1.0 - variance(left.as_slice()) / variance(base.as_slice()));
        }
        report.insert(
            format!("j{}", j + 1),
            json!({
                "lines": lines,
                "amp": amp,
                "legs": legs.len(),
                "rms_before": rms(&bare),
                "rms_after": rms(&resid),
                "heldout_explained": explained,
            }),
        );
    }
    Ok((
        json!({"ripple": ripple, "ripple_lead": LEAD_S}),
        Value::Object(report),
    ))
}

fn strings(paths: &[PathBuf]) -> Vec<String> {
    paths.iter().map(|p| p.display().to_string()).collect()
}

/// The port of `real_ripple_fit.run`. Neither output is overwritten. Returns the summary
/// `{out, report, joints}` that the command prints.
pub fn run(o: &RippleOptions) -> Result<Value, String> {
    for p in [&o.out, &o.report] {
        if p.exists() {
            return Err(format!(
                "{} exists; nothing is ever overwritten",
                p.display()
            ));
        }
    }
    let mut base = Map::new();
    if let Some(p) = &o.base {
        let shown = p.display();
        let body = std::fs::read_to_string(p).map_err(|e| format!("{shown}: {e}"))?;
        match serde_json::from_str(&body).map_err(|e| format!("{shown}: {e}"))? {
            Value::Object(m) => base = m,
            _ => return Err(format!("{shown}: not a JSON object")),
        }
    }
    let read = |paths: &[PathBuf]| {
        paths
            .iter()
            .map(|p| runlog::read(p))
            .collect::<Result<Vec<_>, _>>()
    };
    let (logs, heldout) = (read(&o.logs)?, read(&o.heldout)?);
    let (params, joints) = fit(&logs, &heldout)?;
    if let Value::Object(m) = params {
        base.extend(m);
    }
    let report = json!({
        "maker_arm_cli": env!("CARGO_PKG_VERSION"),
        "logs": strings(&o.logs),
        "heldout": strings(&o.heldout),
        "base": o.base.as_deref().map(Path::display).map(|d| d.to_string()),
        "out": o.out.display().to_string(),
        "joints": joints,
    });
    write_new(&o.out, &Value::Object(base))?;
    write_new(&o.report, &report)?;
    Ok(json!({
        "out": o.out.display().to_string(),
        "report": o.report.display().to_string(),
        "joints": report["joints"],
    }))
}

/// Writes `v` as JSON to a file that must not exist.
pub(crate) fn write_new(path: &Path, v: &Value) -> Result<(), String> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let body = serde_json::to_string_pretty(v).map_err(|e| e.to_string())?;
    writeln!(f, "{body}").map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lstsq_refuses_a_non_finite_input() {
        let a = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, f64::NAN]);
        let y = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        assert!(lstsq(&a, &y).unwrap_err().contains("not a finite number"));
        let a = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let y = DVector::from_vec(vec![1.0, f64::INFINITY, 3.0]);
        assert!(lstsq(&a, &y).is_err());
    }
    use crate::files::params_from_json;
    use crate::runlog::{Segment, ROW};

    const DT: f64 = 0.005;
    /// Joint index -> (cycles per joint turn, sin, cos), N m.
    type Truth = Vec<(usize, Vec<(f64, f64, f64)>)>;

    fn truth() -> Truth {
        vec![
            (1, vec![(108.5, 0.20, -0.05), (186.0, 0.0, 0.03)]),
            (3, vec![(140.0, -0.25, 0.10)]),
        ]
    }

    /// The motor models of the arm in a header: RS00 on j1, j4, j5, j6 and RS02 on j2, j3.
    fn header(models: [&str; 6]) -> Value {
        let joints: Vec<Value> = models
            .iter()
            .map(|m| json!({"model": m}))
            .chain([json!({"model": "RS00"})])
            .collect();
        json!({"profile": {"joints": joints}})
    }
    const ARM: [&str; 6] = ["RS00", "RS02", "RS02", "RS00", "RS00", "RS00"];

    /// A run of slow sweeps (joint, speed): each goes 0.4 rad up and back at constant speed.
    /// The arm follows the reference. The torque is a slope in the angle, a friction along the
    /// motion, the joint's lines in `truth` and noise of `noise` N m (a fixed pseudo-random
    /// series).
    fn run_of(sweeps: &[(usize, f64)], truth: &Truth, noise: f64, seed: u64) -> RunLog {
        let mut log = RunLog {
            header: header(ARM),
            ..RunLog::default()
        };
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next = || {
            // Sum of twelve uniforms, about normal.
            (0..12)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 11) as f64 / (1u64 << 53) as f64
                })
                .sum::<f64>()
                - 6.0
        };
        let mut t0 = 0.0;
        for &(joint, speed) in sweeps {
            let n = (2.0 * 0.4 / speed / DT).round() as usize;
            for i in 0..n {
                let t = i as f64 * DT;
                let up = t * speed < 0.4;
                let x = 1.0 + if up { t * speed } else { 0.8 - t * speed };
                let mut tau = [0.0; ROW];
                for v in tau.iter_mut() {
                    *v = noise * next();
                }
                let lines = truth
                    .iter()
                    .find(|(j, _)| *j == joint)
                    .map_or(&[][..], |l| &l.1);
                tau[joint] += 1.5 * x
                    + if up { 0.3 } else { -0.3 }
                    + lines
                        .iter()
                        .map(|(n, s, c)| s * (n * x).sin() + c * (n * x).cos())
                        .sum::<f64>();
                let mut q = [1.0; ROW];
                q[joint] = x;
                log.t.push(t0 + t);
                log.q.push(q);
                log.tau.push(tau);
                log.joined.push(true);
                log.q_r.push([q[0], q[1], q[2], q[3], q[4], q[5]]);
            }
            log.segments.push(Segment {
                start_t: t0 - DT / 2.0,
                end_t: t0 + n as f64 * DT - DT / 2.0,
                kind: "traj".into(),
                label: format!("slow_j{}_v{:03}.npz", joint + 1, (100.0 * speed).round()),
            });
            t0 += n as f64 * DT;
        }
        log
    }

    #[test]
    fn the_fit_recovers_the_lines_from_the_slow_legs_only() {
        // The 0.25 rad/s sweep of joint 5 is too fast to enter, so joint 5 gets no line.
        let log = run_of(
            &[(1, 0.05), (3, 0.05), (1, 0.15), (4, 0.25)],
            &truth(),
            0.0,
            0,
        );
        let (params, report) = fit(&[log], &[]).unwrap();
        assert_eq!(params["ripple_lead"], LEAD_S);
        let names: Vec<_> = report.as_object().unwrap().keys().cloned().collect();
        assert_eq!(names, ["j2", "j4"]);
        for (joint, lines) in truth() {
            // The lines kept are the true ones (217 and 372 are under MIN_AMP) in the same order.
            let got: Vec<Vec<f64>> = params["ripple"][joint]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| {
                    l.as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap())
                        .collect()
                })
                .filter(|l: &Vec<f64>| l[0] != 0.0)
                .collect();
            assert_eq!(got.len(), lines.len(), "{got:?}");
            for (g, (n, s, c)) in got.iter().zip(&lines) {
                assert_eq!(g[0], *n);
                assert!((g[1] - s).abs() < 2e-3 && (g[2] - c).abs() < 2e-3, "{g:?}");
            }
        }
        assert_eq!(params["ripple"][4], json!(vec![[0.0, 0.0, 0.0]; 4]));
        let j2 = &report["j2"];
        assert_eq!(j2["legs"], 2);
        assert!(j2["rms_after"].as_f64().unwrap() < 0.01 * j2["rms_before"].as_f64().unwrap());
        assert_eq!(j2["lines"], json!([108.5, 217.0, 186.0, 372.0]));
    }

    #[test]
    fn a_held_out_run_reports_the_share_the_lines_explain() {
        let fit_log = run_of(&[(1, 0.05)], &truth(), 0.02, 1);
        let held = run_of(&[(1, 0.05)], &truth(), 0.02, 2);
        let (_, report) = fit(&[fit_log], &[held]).unwrap();
        let explained = report["j2"]["heldout_explained"].as_array().unwrap();
        assert_eq!(explained.len(), 2);
        assert!(
            explained.iter().all(|e| e.as_f64().unwrap() > 0.95),
            "{explained:?}"
        );
    }

    #[test]
    fn a_ripple_over_the_cap_and_runs_without_a_slow_sweep_are_refused() {
        let fast = run_of(&[(1, 0.15)], &truth(), 0.0, 0);
        let e = fit(&[fast], &[]).unwrap_err();
        assert!(e.contains("no slow sweep"), "{e}");
        let big = vec![(1, vec![(108.5, 0.4, 0.0), (186.0, 0.0, 0.2)])];
        let e = fit(&[run_of(&[(1, 0.05)], &big, 0.0, 0)], &[]).unwrap_err();
        assert!(e.contains("j2: the line amplitudes sum to 0.600"), "{e}");
    }

    #[test]
    fn runs_that_disagree_on_a_motor_are_refused() {
        let a = run_of(&[(1, 0.05)], &truth(), 0.0, 0);
        let mut b = run_of(&[(1, 0.05)], &truth(), 0.0, 0);
        b.header = header(["RS00", "RS00", "RS02", "RS00", "RS00", "RS00"]);
        let e = fit(&[a], &[b]).unwrap_err();
        assert!(
            e.contains("j2") && e.contains("RS02") && e.contains("RS00"),
            "{e}"
        );
        let mut c = run_of(&[(1, 0.05)], &truth(), 0.0, 0);
        c.header = header(["RS00", "RS02", "RS02", "RS00", "RS00", "RS99"]);
        assert!(fit(&[c], &[])
            .unwrap_err()
            .contains("unknown motor model RS99"));
        // A known model whose ripple line nobody measured is refused too.
        let mut d = run_of(&[(1, 0.05)], &truth(), 0.0, 0);
        d.header = header(["RS00", "RS10P", "RS10P", "RS00", "RS00", "RS00"]);
        assert!(fit(&[d], &[])
            .unwrap_err()
            .contains("j2: no ripple line was measured on RS10P"));
    }

    #[test]
    fn the_written_file_loads_as_tracking_parameters() {
        let log = run_of(&[(1, 0.05), (3, 0.05)], &truth(), 0.0, 0);
        let (params, _) = fit(&[log], &[]).unwrap();
        let p = params_from_json(&params).unwrap();
        assert_eq!(p.ripple_lead, LEAD_S);
    }
}
