//! Slow constant-speed sweeps in a run: what the ripple fit reads, and what a friction fit will
//! share with it. The code is the port of the lab's `real/motion.py` (`sweep_legs`,
//! `ripple_design`, `ripple_lines`, `long_enough` and their constants). `segments` of that
//! module returns the `traj` segments of the marks unchanged, so `RunLog::segments` is used as it
//! is.

use crate::runlog::{RunLog, Segment};
use maker_arm::kinematics::ARM_DOF;
use nalgebra::DMatrix;

/// The first ripple line, in cycles per rotor turn, as measured on the RS00 and the RS02
/// (`RIPPLE_CPR` is this times the gear ratio).
const ROTOR_CYCLES: f64 = 14.0;
/// The models `ROTOR_CYCLES` was measured on. Another motor has its own line.
const MEASURED: [&str; 2] = ["RS00", "RS02"];
/// `RIPPLE_HARMONICS`: the lines as multiples of the first.
pub const HARMONICS: [f64; 4] = [1.0, 2.0, 24.0 / 14.0, 48.0 / 14.0];
/// Segment labels of a slow sweep start with this (`SLOW_PREFIX`).
pub const SLOW_PREFIX: &str = "slow_";
/// A row is at the cruise speed when its reference speed is within this fraction of it.
const SLOW_CRUISE: f64 = 0.05;
/// A leg needs this many rows and this many periods of the first line.
pub const SLOW_MIN_ROWS: usize = 50;
const SLOW_MIN_PERIODS: f64 = 3.0;

/// `RIPPLE_CPR`, per joint, from the motor models in the headers of `logs`. Every log must
/// name the same known model for a joint.
pub fn cycles_per_turn<'a>(
    logs: impl IntoIterator<Item = &'a RunLog>,
) -> Result<[f64; ARM_DOF], String> {
    let mut models: [Option<String>; ARM_DOF] = Default::default();
    for log in logs {
        for (j, seen) in models.iter_mut().enumerate() {
            let model = log.header["profile"]["joints"][j]["model"]
                .as_str()
                .ok_or_else(|| format!("{}: the header has no model for j{}", log.name, j + 1))?;
            match seen {
                Some(m) if m != model => {
                    return Err(format!("j{}: the runs name {m} and {model}", j + 1))
                }
                _ => *seen = Some(model.to_string()),
            }
        }
    }
    let mut cpr = [0.0; ARM_DOF];
    for (j, (c, m)) in cpr.iter_mut().zip(&models).enumerate() {
        let m = m.as_deref().ok_or("no run")?;
        let ratio = maker_arm_protocol::gear_ratio(m)
            .ok_or_else(|| format!("j{}: unknown motor model {m}", j + 1))?;
        if !MEASURED.contains(&m) {
            return Err(format!("j{}: no ripple line was measured on {m}", j + 1));
        }
        *c = ROTOR_CYCLES * ratio;
    }
    Ok(cpr)
}

/// `numpy.gradient(y, x)`: second order inside, one-sided first order at the two ends.
pub(crate) fn gradient(y: &[f64], x: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![0.0; n];
    out[0] = (y[1] - y[0]) / (x[1] - x[0]);
    out[n - 1] = (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]);
    for i in 1..n - 1 {
        let (d1, d2) = (x[i] - x[i - 1], x[i + 1] - x[i]);
        let a = -d2 / (d1 * (d1 + d2));
        let b = (d2 - d1) / (d1 * d2);
        let c = d1 / (d2 * (d1 + d2));
        out[i] = a * y[i - 1] + b * y[i] + c * y[i + 1];
    }
    out
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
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

/// The port of `motion.sweep_legs`: the joint that `seg` sweeps (the one whose reference moves
/// most), its cruise speed (the median reference speed, rad/s) and the legs. A leg is the loop
/// rows, as indices into `log`, that are joined and at the cruise speed in one direction. `None`
/// for a segment with too few rows or a reference at rest.
pub fn legs(log: &RunLog, seg: &Segment) -> Option<(usize, f64, Vec<Vec<usize>>)> {
    let rows: Vec<usize> = (0..log.t.len())
        .filter(|&i| log.t[i] >= seg.start_t && log.t[i] < seg.end_t && log.joined[i])
        .collect();
    if rows.len() < SLOW_MIN_ROWS {
        return None;
    }
    let span = |j: usize| {
        let col = rows.iter().map(|&i| log.q_r[i][j]);
        col.clone().fold(f64::NEG_INFINITY, f64::max) - col.fold(f64::INFINITY, f64::min)
    };
    let mut j = 0;
    for k in 1..ARM_DOF {
        if span(k) > span(j) {
            j = k;
        }
    }
    let t: Vec<f64> = rows.iter().map(|&i| log.t[i]).collect();
    let q: Vec<f64> = rows.iter().map(|&i| log.q_r[i][j]).collect();
    let v = gradient(&q, &t);
    let speed = median(&v.iter().map(|x| x.abs()).collect::<Vec<_>>());
    if speed.is_nan() || speed <= 0.0 {
        return None;
    }
    let cruise: Vec<usize> = (0..v.len())
        .filter(|&k| (v[k].abs() - speed).abs() < SLOW_CRUISE * speed)
        .collect();
    let mut out: Vec<Vec<usize>> = Vec::new();
    for &k in &cruise {
        match out.last_mut() {
            Some(leg) if sign(v[*leg.last().unwrap()]) == sign(v[k]) => leg.push(k),
            _ => out.push(vec![k]),
        }
    }
    let rows_of = |leg: Vec<usize>| leg.into_iter().map(|k| rows[k]).collect();
    Some((j, speed, out.into_iter().map(rows_of).collect()))
}

/// The port of `motion.long_enough`: a leg over the angles `x` has the rows and the span a line
/// fit needs, `cpr` being the first line of the joint's motor.
pub fn long_enough(x: &[f64], cpr: f64) -> bool {
    let min = x.iter().copied().fold(f64::INFINITY, f64::min);
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    x.len() >= SLOW_MIN_ROWS && max - min >= SLOW_MIN_PERIODS * std::f64::consts::TAU / cpr
}

/// The port of `motion.ripple_lines`: the ripple lines of a motor, cycles per joint turn.
pub fn lines(cpr: f64) -> Vec<f64> {
    HARMONICS.iter().map(|h| cpr * h).collect()
}

/// The port of `motion.ripple_design`, `(n, 4 + 2 L)`: a cubic in the angle `x` scaled to its
/// span, then a sine and a cosine of `n x` per line `n` (cycles per joint turn).
pub fn design(x: &[f64], lines: &[f64]) -> DMatrix<f64> {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let min = x.iter().copied().fold(f64::INFINITY, f64::min);
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let half = 0.5 * (max - min);
    DMatrix::from_fn(x.len(), 4 + 2 * lines.len(), |i, c| match c {
        0..=3 => ((x[i] - mean) / half).powi(c as i32),
        _ if c % 2 == 0 => (lines[(c - 4) / 2] * x[i]).sin(),
        _ => (lines[(c - 4) / 2] * x[i]).cos(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run of one segment whose joint 2 reference follows `q_r(t)`, at 200 Hz.
    pub fn run(q_r: impl Fn(f64) -> f64, n: usize) -> (RunLog, Segment) {
        let mut log = RunLog::default();
        for i in 0..n {
            let t = i as f64 * 0.005;
            log.t.push(t);
            log.joined.push(true);
            log.q_r.push([0.0, q_r(t), 0.0, 0.0, 0.0, 0.0]);
        }
        let seg = Segment {
            start_t: 0.0,
            end_t: n as f64 * 0.005,
            kind: "traj".into(),
            label: "slow_j2".into(),
        };
        (log, seg)
    }

    #[test]
    fn gradient_with_uneven_steps_matches_numpy() {
        // By hand: one-sided ends 3 and 7; inside, weights (-2/3, 1/2, 1/6) at x = 1 and
        // (-1/6, -1/2, 2/3) at x = 3.
        let g = gradient(&[1.0, 4.0, 9.0, 16.0], &[0.0, 1.0, 3.0, 4.0]);
        for (g, want) in g.iter().zip([3.0, 17.0 / 6.0, 5.5, 7.0]) {
            assert!((g - want).abs() < 1e-12, "{g} {want}");
        }
    }

    #[test]
    fn a_linear_ramp_has_a_constant_gradient() {
        let x = [0.0, 0.5, 1.5, 1.6, 3.0];
        let y = x.map(|x| 2.0 * x + 1.0);
        for g in gradient(&y, &x) {
            assert!((g - 2.0).abs() < 1e-12);
        }
    }

    #[test]
    fn two_directions_make_two_legs_and_a_reversal_cuts_them() {
        // Up 0.25 rad at 0.1 rad/s, down again: 2.5 s each way, 500 rows each.
        let tri = |t: f64| if t < 2.5 { 0.1 * t } else { 0.5 - 0.1 * t };
        let (log, seg) = run(tri, 1000);
        let (j, speed, legs) = legs(&log, &seg).unwrap();
        assert_eq!(j, 1);
        assert!((speed - 0.1).abs() < 1e-9);
        assert_eq!(legs.len(), 2);
        assert!(legs[0].iter().all(|&i| i < 500) && legs[1].iter().all(|&i| i >= 499));
        assert!(legs[0].len() > 480 && legs[1].len() > 480);
    }

    #[test]
    fn a_short_or_resting_segment_has_no_legs() {
        let (log, seg) = run(|t| t, 40);
        assert!(legs(&log, &seg).is_none());
        let (log, seg) = run(|_| 0.3, 200);
        assert!(legs(&log, &seg).is_none());
    }

    #[test]
    fn long_enough_needs_rows_and_span() {
        // Three periods of 108.5 cycles per turn are 0.1737 rad.
        let ramp = |n: usize, span: f64| {
            (0..n)
                .map(|i| span * i as f64 / n as f64)
                .collect::<Vec<_>>()
        };
        assert!(long_enough(&ramp(100, 0.2), 108.5));
        assert!(!long_enough(&ramp(100, 0.17), 108.5));
        assert!(!long_enough(&ramp(40, 0.2), 108.5));
    }

    #[test]
    fn the_lines_and_the_design_follow_the_python() {
        assert_eq!(lines(140.0), [140.0, 280.0, 240.0, 480.0]);
        let d = design(&[0.0, 1.0, 2.0], &[3.0]);
        assert_eq!((d.nrows(), d.ncols()), (3, 6));
        // xs = (x - 1) / 1: -1, 0, 1.
        assert_eq!(
            d.row(0).iter().take(4).copied().collect::<Vec<_>>(),
            [1.0, -1.0, 1.0, -1.0]
        );
        assert_eq!(d[(1, 2)], 0.0);
        assert!(
            (d[(2, 4)] - 6.0_f64.sin()).abs() < 1e-15 && (d[(2, 5)] - 6.0_f64.cos()).abs() < 1e-15
        );
    }
}
