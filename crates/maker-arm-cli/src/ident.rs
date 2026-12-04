//! `maker-arm-cli ident` and `samples`: the port of the lab's identification fit
//! (`ident/fit.py`) and its command (`scripts/real_ident.py`). Every constant keeps the Python's
//! value, and every step that decides a result keeps the Python's order.
//!
//! The model is `tau = Y(q, dq, ddq) p + F(dq) + armature * ddq`, with
//! `F(dq) = (fc + (fs - fc) exp(-(dq / vs)^2)) tanh(dq / eps) + fv dq`. The rigid-body part is
//! linear in ten parameters per body: the mass, the first moment `m c` and the inertia about
//! the joint frame's origin. `regressor` reads `Y` off `Dynamics::inverse`, one model per
//! parameter, so the fit uses the model that the controller runs. For a fixed `vs` and `eps`,
//! the friction and the armature are linear too. The fit tries each `eps` of `EPS_GRID` with
//! each `vs` of `STRIBECK_GRID` and keeps the pair with the lowest residual, the first on a tie.
//!
//! The solve is ridge least squares toward a prior. The first pass pulls toward the URDF
//! bodies. Each later pass pulls toward `consistent_prior` of the solution before it, so a
//! direction that the data cannot see follows a physical body. The fit always makes
//! `PRIOR_PASSES` passes. Friction and armature are non-negative, and `fs >= fc`. An entry that
//! the solve drives negative is held at zero, and the rest is solved again. A body that still
//! comes out unphysical gets its ridge grown by `RIDGE_GROWTH`, at most `MAX_GROWTHS` times.
//!
//! Only free-motion ticks enter the fit. A free tick has a tracking row with gate 1 and an
//! unclamped command, and lies outside every prompt segment. The acceleration is the second
//! centred difference of the reference `q_r`, not of the noisy velocity feedback. A tick whose
//! stencil crosses an irregular step or a tick without a tracking row is not valid. The torque
//! is the motor torque less the ripple feed-forward `tau_rip`.
//!
//! `hold_model` pairs the torque with the mean state over each held command. With `none` a row
//! is its tick. With 0 the motor runs its PD law continuously through the tick, and with `n` in
//! n integration steps. Row k is then the hold from tick k to tick k + 1.

use crate::export;
use crate::runlog::{self, JointRow, RunLog};
use maker_arm::dynamics::{Body, Dynamics, Friction};
use maker_arm::kinematics::{Link, ARM_DOF};
use nalgebra::{DMatrix, DVector, Matrix3};
use serde_json::{json, Map, Value};
use std::array::from_fn;
use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use ticks::{load_free_motion, Samples};

pub(crate) mod ticks;
pub use ticks::samples;

const PARAMS_PER_BODY: usize = 10;
const N_RIGID: usize = ARM_DOF * PARAMS_PER_BODY;
/// Per joint: Coulomb, viscous, Stribeck excess (fs - fc), armature.
const FRICTION_COLUMNS: usize = 4;
const N_FRICTION: usize = ARM_DOF * FRICTION_COLUMNS;
const N_COLUMNS: usize = N_RIGID + N_FRICTION;
/// The regressor's step, as a fraction of each parameter's scale.
const DELTA: f64 = 1e-4;
/// rad/s: the Stribeck velocities the fit tries.
const STRIBECK_GRID: [f64; 3] = [0.02, 0.05, 0.1];
/// rad/s: the tanh widths of the Coulomb term the fit tries.
const EPS_GRID: [f64; 4] = [0.005, 0.01, 0.02, 0.05];
const MAX_GROWTHS: u32 = 5;
const RIDGE_GROWTH: f64 = 10.0;
/// The smallest scale of the nominal inertia that the prior pulls toward.
const PRIOR_MIN_RATIO: f64 = 0.1;
/// How many solves the fit makes: part of the regularization, not a convergence cap.
const PRIOR_PASSES: usize = 6;
/// `prior_converged`: one more pass would move the prior by less than this fraction of every
/// parameter's scale. A diagnostic only.
const PRIOR_TOL: f64 = 1e-2;
/// The friction and armature ridge, relative to each column's squared norm.
const FRICTION_RIDGE: f64 = 1e-9;
/// A unit-norm column within this of the span of the kept columns is not a base column.
const COND_TOL: f64 = 1e-3;
/// `real_ident.py`: the held-out groups and the `traj` label prefix of each.
const HELDOUT_GROUPS: [(&str, &str); 2] = [("trajectories", "exc_"), ("static", "static_")];
/// The groups whose models are read at rest: zero velocity and zero acceleration.
const AT_REST: [&str; 1] = ["static"];
/// N m: how far below the URDF model's RMS the identified model's must be.
const MARGIN: f64 = 0.0;
/// N m: a joint whose two models never differ by more than this on a group is tied there.
const TIE_NM: f64 = 0.01;
const RULE: &str = "held-out residual RMS of the identified model below the URDF model's on \
    every joint, on the held-out trajectories and on the static poses apart, both to pass \
    (MS5 revision section 8.3, amended 2026-10-16 before session 1); the static poses read \
    both models at rest (docs/ms5-foundations.md section 7.9, 2026-11-29)";
const RIGID_NAMES: [&str; PARAMS_PER_BODY] = [
    "m", "mcx", "mcy", "mcz", "Ixx", "Ixy", "Ixz", "Iyy", "Iyz", "Izz",
];
const FRICTION_NAMES: [&str; FRICTION_COLUMNS] = ["coulomb", "viscous", "stribeck", "armature"];

type Mat3 = [[f64; 3]; 3];
type Params = [f64; N_RIGID];
/// A run as read, and the path that named it.
type Run = (PathBuf, RunLog);
/// A refusal of `real_ident.py`: its reason and its detail.
type Failure = (&'static str, String);

#[derive(Debug, Default)]
pub struct IdentOptions {
    pub urdf: PathBuf,
    pub logs: Vec<PathBuf>,
    pub heldout: Vec<PathBuf>,
    pub hold_steps: Option<u32>,
    pub lam: f64,
    pub out: PathBuf,
    pub report: PathBuf,
}

/// `--hold-steps`: "none" or a count of at least 0.
pub fn parse_hold_steps(text: &str) -> Result<Option<u32>, String> {
    match text {
        "none" => Ok(None),
        _ => text
            .parse()
            .map(Some)
            .map_err(|_| format!("--hold-steps is 'none' or a count >= 0, got {text:?}")),
    }
}

/// The key of a read in the report: "none" or the count.
fn key(hold_steps: Option<u32>) -> String {
    hold_steps.map_or_else(|| "none".into(), |h| h.to_string())
}

// --- the parameters ----------------------------------------------------------------------

/// `_skew_term`: m (|c|^2 E - c c^T), the parallel-axis shift from the center of mass.
fn skew_term(m: f64, c: &[f64; 3]) -> Mat3 {
    let cc = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
    from_fn(|a| from_fn(|b| m * ((if a == b { cc } else { 0.0 }) - c[a] * c[b])))
}

/// The symmetric matrix of `Ixx, Ixy, Ixz, Iyy, Iyz, Izz`.
fn sym(r: &[f64]) -> Mat3 {
    [[r[0], r[1], r[2]], [r[1], r[3], r[4]], [r[2], r[4], r[5]]]
}

fn upper(i: &Mat3) -> [f64; 6] {
    [i[0][0], i[0][1], i[0][2], i[1][1], i[1][2], i[2][2]]
}

/// `linear_params`: per body `m, m cx, m cy, m cz, Ixx, Ixy, Ixz, Iyy, Iyz, Izz`, the inertia
/// about the joint frame's origin.
fn linear_params(bodies: &[Body; ARM_DOF]) -> Params {
    let mut out = [0.0; N_RIGID];
    for (row, b) in out.chunks_exact_mut(PARAMS_PER_BODY).zip(bodies) {
        let s = skew_term(b.mass, &b.com);
        let i_o: Mat3 = from_fn(|r| from_fn(|c| b.inertia[r][c] + s[r][c]));
        row[0] = b.mass;
        for (o, c) in row[1..4].iter_mut().zip(b.com) {
            *o = b.mass * c;
        }
        row[4..].copy_from_slice(&upper(&i_o));
    }
    out
}

/// `bodies_from_params`: `linear_params`' inverse.
fn bodies_from_params(p: &[f64]) -> [Body; ARM_DOF] {
    from_fn(|b| {
        let r = &p[PARAMS_PER_BODY * b..PARAMS_PER_BODY * (b + 1)];
        let m = r[0];
        let com = [r[1] / m, r[2] / m, r[3] / m];
        let (i_o, s) = (sym(&r[4..]), skew_term(m, &com));
        Body {
            mass: m,
            com,
            inertia: from_fn(|a| from_fn(|c| i_o[a][c] - s[a][c])),
        }
    })
}

/// `physical` of one body: a positive mass, and an inertia about the center of mass that is
/// symmetric positive definite and meets the triangle inequality.
fn physical(b: &Body) -> bool {
    let flat = b.inertia.as_flattened();
    if !(b.mass.is_finite() && b.mass > 0.0 && flat.iter().all(|v| v.is_finite())) {
        return false;
    }
    let size = flat.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-12);
    let i = Matrix3::from_fn(|r, c| b.inertia[r][c]);
    if (i - i.transpose()).amax() > 1e-12 * size {
        return false;
    }
    let mut ev: Vec<f64> = ((i + i.transpose()) * 0.5)
        .symmetric_eigenvalues()
        .as_slice()
        .to_vec();
    ev.sort_by(f64::total_cmp);
    !(ev[0] <= 0.0 || ev[2] > ev[0] + ev[1])
}

/// `param_scale`: the mass, the mass times the larger of |c| and 1 cm for the first moment,
/// and the mean diagonal inertia about the origin for the six inertias.
fn param_scale(p: &Params) -> Params {
    let mut out = [0.0; N_RIGID];
    for (o, r) in out
        .chunks_exact_mut(PARAMS_PER_BODY)
        .zip(p.chunks_exact(PARAMS_PER_BODY))
    {
        let m = r[0].abs();
        let lever = ((r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt() / m).max(0.01);
        o[0] = m;
        o[1..4].fill(m * lever);
        o[4..].fill(((r[4] + r[7] + r[9]) / 3.0).max(1e-9));
    }
    out
}

/// `consistent_prior`: the prior for the next solve, from the solution `p`. Per body it keeps
/// the solution's `m` and `m c`, and scales the nominal inertia about the center of mass to
/// the solution's (at least `PRIOR_MIN_RATIO`), placed at `c`. A body with no positive mass
/// gets its nominal parameters.
fn consistent_prior(p: &[f64], nominal: &[Body; ARM_DOF]) -> Params {
    let mut out = linear_params(nominal);
    let dot = |x: &Mat3, y: &Mat3| -> f64 {
        let (x, y) = (x.as_flattened(), y.as_flattened());
        x.iter().zip(y).map(|(a, b)| a * b).sum()
    };
    for ((o, r), b) in out
        .chunks_exact_mut(PARAMS_PER_BODY)
        .zip(p.chunks_exact(PARAMS_PER_BODY))
        .zip(nominal)
    {
        let m = r[0];
        if !(m.is_finite() && m > 0.0) {
            continue;
        }
        let c = [r[1] / m, r[2] / m, r[3] / m];
        let (i_o, s, i_n) = (sym(&r[4..]), skew_term(m, &c), &b.inertia);
        let i_fit: Mat3 = from_fn(|a| from_fn(|k| i_o[a][k] - s[a][k]));
        let ratio = (dot(&i_fit, i_n) / dot(i_n, i_n)).max(PRIOR_MIN_RATIO);
        let i_o: Mat3 = from_fn(|a| from_fn(|k| ratio * i_n[a][k] + s[a][k]));
        o[..4].copy_from_slice(&r[..4]);
        o[4..].copy_from_slice(&upper(&i_o));
    }
    out
}

/// `COLUMN_NAMES[i]`: `link.param` for the rigid-body columns, then `jN.term`.
pub(crate) fn column_name(i: usize) -> String {
    if i < N_RIGID {
        let (b, k) = (i / PARAMS_PER_BODY, i % PARAMS_PER_BODY);
        format!("{}.{}", export::ARM_LINKS[b], RIGID_NAMES[k])
    } else {
        let (j, k) = (
            (i - N_RIGID) / FRICTION_COLUMNS,
            (i - N_RIGID) % FRICTION_COLUMNS,
        );
        format!("j{}.{}", j + 1, FRICTION_NAMES[k])
    }
}

// --- the regressor -----------------------------------------------------------------------

/// The URDF's arm chain and its nominal bodies.
struct Arm {
    links: Vec<Link>,
    nominal: [Body; ARM_DOF],
}

impl Arm {
    fn read(urdf: &Path) -> Result<Arm, String> {
        let (links, nominal) = export::urdf_arm(urdf)?;
        Ok(Arm { links, nominal })
    }

    /// `dynamics_model.dynamics`: a model on this chain. The Python raises a ValueError for
    /// a model the SDK refuses, which no read catches.
    fn model(
        &self,
        bodies: [Body; ARM_DOF],
        friction: [Friction; ARM_DOF],
        armature: [f64; ARM_DOF],
    ) -> Result<Dynamics, Failure> {
        let (mount, gravity) = (export::MOUNT_RPY, export::GRAVITY);
        Dynamics::new(mount, &self.links, bodies, friction, gravity, armature)
            .map_err(|e| ("exception", e.to_string()))
    }

    /// The model of `bodies` without friction or armature.
    fn rigid(&self, bodies: [Body; ARM_DOF]) -> Result<Dynamics, Failure> {
        self.model(bodies, [Friction::default(); ARM_DOF], [0.0; ARM_DOF])
    }
}

/// `regressor`: the (6, 60) matrix of each sample, stacked as rows 6 n + j. Column k is the
/// change of `inverse` per unit of parameter k, read between the model at `p0` and one at
/// `p0 + delta e_k`, with `delta` `DELTA` times the parameter's scale.
fn regressor(
    arm: &Arm,
    p0: &Params,
    q: &[JointRow],
    dq: &[JointRow],
    ddq: &[JointRow],
) -> Result<DMatrix<f64>, Failure> {
    let delta = param_scale(p0).map(|s| DELTA * s);
    let base = arm.rigid(bodies_from_params(p0))?;
    let moved = (0..N_RIGID)
        .map(|k| {
            let mut p = *p0;
            p[k] += delta[k];
            arm.rigid(bodies_from_params(&p))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut out = DMatrix::zeros(ARM_DOF * q.len(), N_RIGID);
    for (n, ((q, dq), ddq)) in q.iter().zip(dq).zip(ddq).enumerate() {
        let tau0 = base.inverse(q, dq, ddq);
        for (k, model) in moved.iter().enumerate() {
            let tau = model.inverse(q, dq, ddq);
            for (j, (a, b)) in tau.iter().zip(&tau0).enumerate() {
                out[(ARM_DOF * n + j, k)] = (a - b) / delta[k];
            }
        }
    }
    Ok(out)
}

/// `friction_columns`, stacked as `regressor`: row 6 n + j holds columns 4 j to 4 j + 3, the
/// Coulomb, viscous, Stribeck excess and armature columns.
fn friction_columns(dq: &[JointRow], ddq: &[JointRow], vs: f64, eps: f64) -> DMatrix<f64> {
    let mut out = DMatrix::zeros(ARM_DOF * dq.len(), N_FRICTION);
    for (n, (dq, ddq)) in dq.iter().zip(ddq).enumerate() {
        for (j, (&v, &a)) in dq.iter().zip(ddq).enumerate() {
            let (r, c) = (ARM_DOF * n + j, FRICTION_COLUMNS * j);
            let (sign, x) = ((v / eps).tanh(), v / vs);
            out[(r, c)] = sign;
            out[(r, c + 1)] = v;
            out[(r, c + 2)] = (-(x * x)).exp() * sign;
            out[(r, c + 3)] = a;
        }
    }
    out
}

/// The condition number, the count of base columns and the columns left out with their residuals.
pub(crate) type Condition = (f64, usize, Vec<(usize, f64)>);

/// `condition_number`: the condition number of the base columns of `a`, each scaled to unit
/// norm, how many there are, and the columns left out as (index, residual), largest residual
/// first. The base columns are picked greedily on `R` of a QR. A column within `COND_TOL` of
/// the span of those kept is left out, as is a column the data never reaches (residual 0).
/// Columns that tie in exact arithmetic are picked by rounding. So another QR (numpy's LAPACK)
/// can keep another member of a dependent group and read another condition number, with the
/// same count of base columns.
fn condition_number(a: &DMatrix<f64>) -> Condition {
    let norms: Vec<f64> = a.column_iter().map(|c| c.norm()).collect();
    let top = norms.iter().fold(0.0_f64, |m, &v| m.max(v));
    let keep: Vec<usize> = (0..a.ncols()).filter(|&i| norms[i] > 1e-9 * top).collect();
    let mut an = a.select_columns(&keep);
    for (mut col, &i) in an.column_iter_mut().zip(&keep) {
        col /= norms[i];
    }
    let r = an.qr().r();
    let mut x = r.clone();
    let mut sel: Vec<usize> = Vec::new();
    for _ in 0..x.ncols() {
        let mut res: Vec<f64> = x.column_iter().map(|c| c.norm()).collect();
        for &i in &sel {
            res[i] = 0.0;
        }
        // numpy's argmax: the first largest.
        let k = (0..res.len()).fold(0, |k, i| if res[i] > res[k] { i } else { k });
        if res[k] < COND_TOL {
            break;
        }
        sel.push(k);
        let u = x.column(k) / res[k];
        let ux = x.tr_mul(&u);
        x -= &u * ux.transpose();
    }
    let res: Vec<f64> = x.column_iter().map(|c| c.norm()).collect();
    let mut dropped: Vec<(usize, f64)> = (0..keep.len())
        .filter(|i| !sel.contains(i))
        .map(|i| (keep[i], res[i]))
        .collect();
    dropped.extend(
        (0..a.ncols())
            .filter(|i| !keep.contains(i))
            .map(|i| (i, 0.0)),
    );
    dropped.sort_by(|p, q| q.1.total_cmp(&p.1));
    let s = r.select_columns(&sel).singular_values();
    (s.max() / s.min(), sel.len(), dropped)
}

/// `excitation_condition`'s `stride`: the fit reads every tenth sample of a trajectory.
const EXCITATION_STRIDE: usize = 10;

/// `excitation_condition`: `condition_number` of the regressor the fit would stack from `trajs`
/// (each its `q`, `dq` and `ddq`), every `EXCITATION_STRIDE`-th sample, with the friction
/// columns at the middle of each grid. The nominal bodies come from `urdf`.
pub(crate) fn excitation_condition(
    urdf: &Path,
    trajs: &[[&[JointRow]; 3]],
) -> Result<Condition, String> {
    let arm = Arm::read(urdf)?;
    let [mut q, mut dq, mut ddq] = [(); 3].map(|()| Vec::new());
    for [tq, tdq, tddq] in trajs {
        for (all, rows) in [&mut q, &mut dq, &mut ddq].into_iter().zip([tq, tdq, tddq]) {
            all.extend(rows.iter().step_by(EXCITATION_STRIDE));
        }
    }
    let yr = regressor(&arm, &linear_params(&arm.nominal), &q, &dq, &ddq)
        .map_err(|(_, detail)| detail)?;
    let fr = friction_columns(&dq, &ddq, STRIBECK_GRID[1], EPS_GRID[1]);
    let mut a = DMatrix::zeros(yr.nrows(), N_COLUMNS);
    a.columns_mut(0, N_RIGID).copy_from(&yr);
    a.columns_mut(N_RIGID, N_FRICTION).copy_from(&fr);
    Ok(condition_number(&a))
}

// --- the fit -----------------------------------------------------------------------------

/// `IdentResult`.
struct Fit {
    bodies: [Body; ARM_DOF],
    friction: [Friction; ARM_DOF],
    armature: [f64; ARM_DOF],
    /// Per joint, N m: the RMS of the fit's residual on its own samples.
    torque_sigma: [f64; ARM_DOF],
    /// The fit's report, less `provenance`.
    report: Value,
}

fn friction_json(f: &[Friction; ARM_DOF]) -> Value {
    json!(f
        .iter()
        .map(|f| [f.coulomb, f.viscous, f.eps, f.static_, f.stribeck_v])
        .collect::<Vec<_>>())
}

/// `_solve`: ridge least squares `min |a x - y|^2 + sum d (x - theta0)^2` from the normal
/// equations `ata` and `aty`, with `x >= 0` on the friction and armature entries. While the
/// solve drives one of them negative, the most negative is held at zero and the rest solved
/// again. Returns the solution and the held indices, or None for a singular system.
fn solve(
    ata: &DMatrix<f64>,
    aty: &DVector<f64>,
    d: &[f64],
    theta0: &[f64],
) -> Option<(DVector<f64>, Vec<usize>)> {
    let k = d.len();
    let mut fixed = vec![false; k];
    loop {
        let free: Vec<usize> = (0..k).filter(|&i| !fixed[i]).collect();
        let lhs = DMatrix::from_fn(free.len(), free.len(), |r, c| {
            match ata[(free[r], free[c])] {
                v if r == c => v + d[free[r]],
                v => v,
            }
        });
        let rhs = free.iter().map(|&i| aty[i] + d[i] * theta0[i]);
        let sol = lhs.lu().solve(&DVector::from_iterator(free.len(), rhs))?;
        let mut x = DVector::zeros(k);
        for (&i, &v) in free.iter().zip(sol.iter()) {
            x[i] = v;
        }
        let neg = (N_RIGID..k)
            .filter(|&i| !fixed[i] && x[i] < 0.0)
            .min_by(|&a, &b| x[a].total_cmp(&x[b]));
        match neg {
            Some(i) => fixed[i] = true,
            None => return Some((x, (0..k).filter(|&i| fixed[i]).collect())),
        }
    }
}

/// `_solve_consistent`: `PRIOR_PASSES` solves, the first toward `theta0` and each later one
/// toward `consistent_prior` of the solution before it. Also returns how far one more pass
/// would move the prior, in fractions of `scale`.
fn solve_consistent(
    ata: &DMatrix<f64>,
    aty: &DVector<f64>,
    d: &[f64],
    theta0: &[f64],
    nominal: &[Body; ARM_DOF],
    scale: &Params,
) -> Option<(DVector<f64>, Vec<usize>, f64)> {
    let mut prior = theta0.to_vec();
    let (mut x, mut held) = solve(ata, aty, d, &prior)?;
    for _ in 1..PRIOR_PASSES {
        prior[..N_RIGID].copy_from_slice(&consistent_prior(&x.as_slice()[..N_RIGID], nominal));
        (x, held) = solve(ata, aty, d, &prior)?;
    }
    let next = consistent_prior(&x.as_slice()[..N_RIGID], nominal);
    let step = next
        .iter()
        .zip(&prior)
        .zip(scale)
        .map(|((a, b), s)| (a - b).abs() / s)
        // numpy's max: a NaN wins.
        .fold(0.0, |m: f64, v| if v.is_nan() || v > m { v } else { m });
    Some((x, held, step))
}

/// The best grid point: its residual, `(eps, vs)`, solution, held indices and last step.
type Best = (f64, (f64, f64), DVector<f64>, Vec<usize>, f64);

/// `fit`: the model of the free-motion samples of `runs` (see the module doc).
fn fit(arm: &Arm, runs: &[Run], lam: f64, hold_steps: Option<u32>) -> Result<Fit, Failure> {
    let failed = |e: String| ("fit", format!("hold_steps {}: {e}", key(hold_steps)));
    let data: Vec<Samples> = runs
        .iter()
        .map(|(_, log)| load_free_motion(log, hold_steps, None))
        .collect();
    let samples: usize = data.iter().map(|d| d.samples).sum();
    if samples < ARM_DOF * N_COLUMNS {
        let n = data.len();
        return Err(failed(format!(
            "{samples} free-motion samples in {n} logs: too few to fit"
        )));
    }
    let q: Vec<JointRow> = data.iter().flat_map(|d| d.q.iter().copied()).collect();
    let dq: Vec<JointRow> = data.iter().flat_map(|d| d.dq.iter().copied()).collect();
    let ddq: Vec<JointRow> = data.iter().flat_map(|d| d.ddq.iter().copied()).collect();
    let tau = data.iter().flat_map(|d| d.tau.iter().flatten().copied());
    let p0 = linear_params(&arm.nominal);
    let yr = regressor(arm, &p0, &q, &dq, &ddq)?;
    let y = DVector::from_iterator(ARM_DOF * samples, tau);
    let theta0: Vec<f64> = p0.iter().copied().chain([0.0; N_FRICTION]).collect();
    let energy = y.dot(&y);
    // One normal-equation system per (eps, vs); the rigid-body blocks are shared.
    let (rr, ry) = (yr.tr_mul(&yr), yr.tr_mul(&y));
    let mut systems = Vec::new();
    for eps in EPS_GRID {
        for vs in STRIBECK_GRID {
            let f = friction_columns(&dq, &ddq, vs, eps);
            let fr = f.tr_mul(&yr);
            let mut ata = DMatrix::zeros(N_COLUMNS, N_COLUMNS);
            ata.view_mut((0, 0), (N_RIGID, N_RIGID)).copy_from(&rr);
            ata.view_mut((0, N_RIGID), (N_RIGID, N_FRICTION))
                .copy_from(&fr.transpose());
            ata.view_mut((N_RIGID, 0), (N_FRICTION, N_RIGID))
                .copy_from(&fr);
            ata.view_mut((N_RIGID, N_RIGID), (N_FRICTION, N_FRICTION))
                .copy_from(&f.tr_mul(&f));
            let mut aty = DVector::zeros(N_COLUMNS);
            aty.rows_mut(0, N_RIGID).copy_from(&ry);
            aty.rows_mut(N_RIGID, N_FRICTION).copy_from(&f.tr_mul(&y));
            systems.push(((eps, vs), ata, aty));
        }
    }
    let scale = param_scale(&p0);
    let mut growths = [0_u32; ARM_DOF];
    let mut grid_sse = Map::new();
    let (best, skipped, bodies) = loop {
        let mut best: Option<Best> = None;
        let mut skipped = Vec::new();
        for (key, ata, aty) in &systems {
            let d: Vec<f64> = (0..N_COLUMNS)
                .map(|k| match k {
                    k if k < N_RIGID => {
                        let g = RIDGE_GROWTH.powi(growths[k / PARAMS_PER_BODY] as i32);
                        lam * g * energy / (scale[k] * scale[k])
                    }
                    k => FRICTION_RIDGE * ata[(k, k)].max(1e-12),
                })
                .collect();
            let name = format!("eps {} vs {}", key.0, key.1);
            let Some((x, held, last_step)) =
                solve_consistent(ata, aty, &d, &theta0, &arm.nominal, &scale)
            else {
                skipped.push(name); // a singular system at this grid point
                continue;
            };
            let sse = energy - (&x * 2.0).dot(aty) + ata.tr_mul(&x).dot(&x);
            if !(x.iter().all(|v| v.is_finite()) && sse.is_finite() && last_step.is_finite()) {
                skipped.push(name); // an overflow at this grid point: it cannot be chosen
                continue;
            }
            grid_sse.insert(name, json!(sse));
            if best.as_ref().is_none_or(|b| sse < b.0) {
                best = Some((sse, *key, x, held, last_step));
            }
        }
        let Some(best) = best else {
            let n = skipped.len();
            return Err(failed(format!(
                "no grid point gave a finite solution ({n} skipped)"
            )));
        };
        let bodies = bodies_from_params(&best.2.as_slice()[..N_RIGID]);
        let bad: Vec<usize> = (0..ARM_DOF).filter(|&b| !physical(&bodies[b])).collect();
        if bad.is_empty() {
            break (best, skipped, bodies);
        }
        if bad.iter().any(|&b| growths[b] >= MAX_GROWTHS) {
            let top = lam * RIDGE_GROWTH.powi(MAX_GROWTHS as i32);
            return Err(failed(format!(
                "bodies {bad:?} are not physical after {MAX_GROWTHS} ridge growths (lam {top})"
            )));
        }
        for b in bad {
            growths[b] += 1;
        }
    };
    let (_, (eps, vs), x, held, last_step) = best;
    let fx = &x.as_slice()[N_RIGID..];
    let friction = from_fn(|j| {
        let r = &fx[FRICTION_COLUMNS * j..FRICTION_COLUMNS * (j + 1)];
        Friction {
            coulomb: r[0],
            viscous: r[1],
            eps,
            static_: r[0] + r[2],
            stribeck_v: vs,
        }
    });
    let armature = from_fn(|j| fx[FRICTION_COLUMNS * j + 3]);
    let mut a = yr.resize_horizontally(N_COLUMNS, 0.0);
    a.columns_mut(N_RIGID, N_FRICTION)
        .copy_from(&friction_columns(&dq, &ddq, vs, eps));
    let resid = &a * &x - &y;
    let torque_sigma = from_fn(|j| {
        let sq: f64 = resid.iter().skip(j).step_by(ARM_DOF).map(|r| r * r).sum();
        (sq / samples as f64).sqrt()
    });
    let rows: Vec<usize> = (0..a.nrows())
        .step_by((a.nrows() / 60_000).max(1))
        .collect();
    let (cond, base, dropped) = condition_number(&a.select_rows(&rows));
    let per_log: Vec<Value> = runs
        .iter()
        .zip(&data)
        .map(|((p, _), d)| {
            json!({"log": p.display().to_string(), "ticks": d.ticks, "free": d.free,
                "samples": d.samples})
        })
        .collect();
    let report = json!({
        "samples": samples,
        "per_log": per_log,
        "lam": growths.map(|g| lam * RIDGE_GROWTH.powi(g as i32)),
        "hold_steps": hold_steps,
        "ridge_growths": growths,
        "prior_passes": PRIOR_PASSES,
        "prior_last_step": last_step,
        "prior_converged": last_step < PRIOR_TOL,
        "grid_skipped": skipped,
        "eps": eps,
        "stribeck_v": vs,
        "grid_sse": grid_sse,
        "held_at_zero": held.iter().map(|i| i - N_RIGID).collect::<Vec<_>>(),
        "cond": cond,
        "base_columns": base,
        "dropped_columns": dropped.iter().map(|&(i, r)| json!([column_name(i), r]))
            .collect::<Vec<_>>(),
    });
    Ok(Fit {
        bodies,
        friction,
        armature,
        torque_sigma,
        report,
    })
}

// --- the held-out rule -------------------------------------------------------------------

/// Over the samples, per joint: `residual_rms` of `a` and of `b`, and their
/// `prediction_spread`. `_predict` reads a model at rest as its gravity torque.
fn residuals(sets: &[Samples], a: &Dynamics, b: &Dynamics, at_rest: bool) -> [[f64; ARM_DOF]; 3] {
    let zero = [0.0; ARM_DOF];
    let predict = |m: &Dynamics, q: &JointRow, dq: &JointRow, ddq: &JointRow| -> JointRow {
        if at_rest {
            return m.inverse(q, &zero, &zero);
        }
        let (i, f) = (m.inverse(q, dq, ddq), m.friction(dq));
        from_fn(|j| i[j] + f[j])
    };
    let (mut sa, mut sb, mut spread, mut n) = (zero, zero, zero, 0);
    for s in sets {
        for (((q, dq), ddq), tau) in s.q.iter().zip(&s.dq).zip(&s.ddq).zip(&s.tau) {
            let (pa, pb) = (predict(a, q, dq, ddq), predict(b, q, dq, ddq));
            sa = from_fn(|j| sa[j] + (tau[j] - pa[j]) * (tau[j] - pa[j]));
            sb = from_fn(|j| sb[j] + (tau[j] - pb[j]) * (tau[j] - pb[j]));
            spread = from_fn(|j| spread[j].max((pa[j] - pb[j]).abs()));
        }
        n += s.samples;
    }
    let rms = |s: JointRow| s.map(|v| (v / n as f64).sqrt());
    [rms(sa), rms(sb), spread]
}

/// `group_read` of `real_ident.py`: per held-out group, both models' residual RMS, the tied
/// joints and the verdict. A group with no free-motion sample is a refusal.
fn group_read(
    model: &Dynamics,
    urdf: &Dynamics,
    held: &[Run],
    hold_steps: Option<u32>,
) -> Result<Map<String, Value>, Failure> {
    let mut groups = Map::new();
    for (name, prefix) in HELDOUT_GROUPS {
        let sets: Vec<Samples> = held
            .iter()
            .map(|(_, log)| load_free_motion(log, hold_steps, Some(prefix)))
            .collect();
        let samples: usize = sets.iter().map(|s| s.samples).sum();
        if samples == 0 {
            let logs: Vec<String> = held.iter().map(|(p, _)| p.display().to_string()).collect();
            return Err((
                "heldout",
                format!(
                    "hold_steps {}: no free-motion sample in the held-out {name} (traj segments \
                     {prefix}*) of {logs:?}",
                    key(hold_steps)
                ),
            ));
        }
        let [rms_ident, rms_urdf, spread] = residuals(&sets, model, urdf, AT_REST.contains(&name));
        let tied: Vec<usize> = (0..ARM_DOF).filter(|&j| spread[j] <= TIE_NM).collect();
        let judged: Vec<usize> = (0..ARM_DOF).filter(|j| !tied.contains(j)).collect();
        let pass =
            !judged.is_empty() && judged.iter().all(|&j| rms_ident[j] < rms_urdf[j] - MARGIN);
        groups.insert(
            name.into(),
            json!({"rms_ident": rms_ident, "rms_urdf": rms_urdf, "samples": samples,
                "tied": tied, "pass": pass}),
        );
    }
    Ok(groups)
}

/// One read of `real_ident.py`: the fit under `hold_steps`, then the held-out rule on it.
fn read(
    arm: &Arm,
    urdf: &Dynamics,
    runs: &[Run],
    held: &[Run],
    lam: f64,
    hold_steps: Option<u32>,
) -> Result<(Fit, Value), Failure> {
    let res = fit(arm, runs, lam, hold_steps)?;
    let model = arm.model(res.bodies, res.friction, res.armature)?;
    let groups = group_read(&model, urdf, held, hold_steps)?;
    let pass = groups.values().all(|g| g["pass"] == true);
    let read = json!({
        "hold_steps": hold_steps,
        "groups": groups,
        "pass": pass,
        "armature": res.armature,
        "friction": friction_json(&res.friction),
        "torque_sigma": res.torque_sigma,
        "fit": res.report,
    });
    Ok((res, read))
}

/// Creates `path` and its parent directories. An existing file is never overwritten.
fn write_new(path: &Path) -> Result<std::fs::File, String> {
    let at = |e: std::io::Error| format!("{}: {e}", path.display());
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(at)?;
    }
    let mut new = std::fs::OpenOptions::new();
    new.write(true).create_new(true).open(path).map_err(at)
}

fn put(path: &Path, text: &str) -> Result<(), Failure> {
    let mut f = write_new(path).map_err(|e| ("exists", e))?;
    f.write_all(text.as_bytes())
        .map_err(|e| ("exception", format!("{}: {e}", path.display())))
}

/// `datetime.now(UTC).isoformat()` for a time `since` the Unix epoch.
fn iso(since: Duration) -> String {
    let s = since.as_secs();
    // Howard Hinnant's days-to-civil.
    let z = s / 86_400 + 719_468;
    let (era, doe) = (z / 146_097, z % 146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = era * 400 + yoe + u64::from(month <= 2);
    let (h, m, sec, us) = (
        s % 86_400 / 3600,
        s % 3600 / 60,
        s % 60,
        since.subsec_micros(),
    );
    format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{sec:02}.{us:06}+00:00")
}

fn shown(paths: &[PathBuf]) -> Vec<String> {
    paths.iter().map(|p| p.display().to_string()).collect()
}

/// `maker-arm-cli ident`: `real_ident.py`. Fits the model under the chosen hold model (and
/// under `none`), applies the held-out rule, writes the report and then the ident file, and
/// returns the line to print. A read that does not pass is still a finished read.
pub fn run(o: &IdentOptions) -> Result<Value, String> {
    ident(o).map_err(|(reason, detail)| format!("{reason}: {detail}"))
}

fn ident(o: &IdentOptions) -> Result<Value, Failure> {
    let taken: Vec<String> = [&o.out, &o.report]
        .into_iter()
        .filter(|p| p.exists())
        .map(|p| p.display().to_string())
        .collect();
    if !taken.is_empty() {
        let why = "an ident file or report is never overwritten";
        return Err(("exists", format!("{taken:?} exist; {why}")));
    }
    let all = o.logs.iter().chain(&o.heldout);
    let missing: Vec<String> = all
        .filter(|p| !p.is_file())
        .map(|p| p.display().to_string())
        .collect();
    if !missing.is_empty() {
        return Err(("logs", format!("no such log: {missing:?}")));
    }
    let resolved = |paths: &[PathBuf]| -> BTreeSet<String> {
        paths
            .iter()
            .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
            .map(|p| p.display().to_string())
            .collect()
    };
    let shared: Vec<String> = resolved(&o.logs)
        .intersection(&resolved(&o.heldout))
        .cloned()
        .collect();
    if !shared.is_empty() {
        return Err(("logs", format!("a held-out log is also fitted: {shared:?}")));
    }
    let arm = Arm::read(&o.urdf).map_err(|e| ("urdf", e))?;
    let urdf = arm.model(arm.nominal, [Friction::default(); ARM_DOF], [0.0; ARM_DOF])?;
    let runs = |paths: &[PathBuf]| -> Result<Vec<Run>, Failure> {
        paths
            .iter()
            .map(|p| runlog::read(p).map(|log| (p.clone(), log)))
            .collect::<Result<_, _>>()
            .map_err(|e| ("logs", e))
    };
    let (fitted, held) = (runs(&o.logs)?, runs(&o.heldout)?);
    let (res, chosen) = read(&arm, &urdf, &fitted, &held, o.lam, o.hold_steps)?;
    let mut reads = Map::new();
    if o.hold_steps.is_some() {
        // A diagnostic read: its refusal must not lose the chosen fit.
        let none = match read(&arm, &urdf, &fitted, &held, o.lam, None) {
            Ok((_, v)) => v,
            Err((reason, detail)) if reason != "exception" => {
                json!({"hold_steps": null, "failed": detail})
            }
            Err(e) => return Err(e),
        };
        reads.insert("none".into(), none);
    }
    reads.insert(key(o.hold_steps), chosen.clone());
    let line = json!({"hold_steps": o.hold_steps, "groups": chosen["groups"],
        "pass": chosen["pass"]});
    let body = json!({
        "hold_steps": o.hold_steps,
        "groups": chosen["groups"],
        "pass": chosen["pass"],
        "rule": RULE,
        "at_rest": AT_REST,
        "margin": MARGIN,
        "logs": shown(&o.logs),
        "heldout": shown(&o.heldout),
        "ident": o.out.display().to_string(),
        "reads": reads,
    });
    let pretty = |v: &Value| serde_json::to_string_pretty(v).unwrap_or_default();
    put(&o.report, &pretty(&body))?;
    let since = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let data = json!({
        "bodies": res.bodies.iter().map(|b| json!([b.mass, b.com, b.inertia]))
            .collect::<Vec<_>>(),
        "friction": friction_json(&res.friction),
        "armature": res.armature,
        "torque_sigma": res.torque_sigma,
        "provenance": {
            "logs": shown(&o.logs),
            "heldout": shown(&o.heldout),
            "hold_steps": o.hold_steps,
            "date": iso(since),
            "maker_arm_cli": env!("CARGO_PKG_VERSION"),
        },
        "report": res.report,
    });
    put(&o.out, &(pretty(&data) + "\n"))?;
    Ok(line)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runlog::{MotorRow, Segment};
    use std::f64::consts::TAU;

    const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    /// `test_ident.TRUE_FRICTION`: joints 1 to 3, then joints 4 to 6.
    const TRUE_FRICTION: [[f64; 5]; 2] = [
        [0.12, 0.03, 0.01, 0.18, 0.05],
        [0.08, 0.015, 0.01, 0.10, 0.05],
    ];
    const TRUE_ARMATURE: JointRow = [0.02, 0.03, 0.03, 0.01, 0.01, 0.01];
    /// `excitation.EXCITE_CENTER`.
    const CENTER: JointRow = [0.0, -1.6, 2.2, 0.4, 0.0, 0.0];
    const DT: f64 = 0.005;
    /// rad: the excitation's swing per joint, 0.8 of the room between `CENTER` and the sim
    /// profile's soft limits less 0.1 rad.
    const SWING: JointRow = [2.16, 1.152, 0.672, 0.984, 1.176, 2.08];

    fn arm() -> Arm {
        Arm::read(Path::new(&format!("{FIX}maker_arm_sdk.urdf"))).unwrap()
    }

    fn golden() -> Value {
        let text = std::fs::read_to_string(format!("{FIX}ident_golden.json")).unwrap();
        serde_json::from_str(&text).unwrap()
    }

    fn nums(v: &Value) -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    }

    fn rows(v: &Value) -> Vec<JointRow> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|r| nums(r).try_into().unwrap())
            .collect()
    }

    fn true_friction() -> [Friction; ARM_DOF] {
        from_fn(|j| {
            let [coulomb, viscous, eps, static_, stribeck_v] = TRUE_FRICTION[j / 3];
            Friction {
                coulomb,
                viscous,
                eps,
                static_,
                stribeck_v,
            }
        })
    }

    /// `dynamics_model.scaled`: every mass and inertia times `k`.
    fn scaled(bodies: &[Body; ARM_DOF], k: f64) -> [Body; ARM_DOF] {
        bodies.map(|b| Body {
            mass: b.mass * k,
            com: b.com,
            inertia: b.inertia.map(|r| r.map(|v| v * k)),
        })
    }

    /// xorshift64: uniform in [0, 1), and normal by Box-Muller.
    struct Rng(u64);

    impl Rng {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64
        }

        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.uniform()
        }

        fn normal(&mut self) -> f64 {
            let (u, v) = (1.0 - self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (TAU * v).cos()
        }
    }

    struct Traj {
        t: Vec<f64>,
        q: Vec<JointRow>,
        dq: Vec<JointRow>,
        ddq: Vec<JointRow>,
    }

    /// A Fourier excitation about `CENTER`, sampled every `DT`: a 0.2 Hz fundamental and three
    /// more harmonics, each joint within `SWING` of the center.
    fn excitation(rng: &mut Rng, ticks: usize) -> Traj {
        let w = TAU * 0.2;
        let mut c = [[[0.0; 2]; 4]; ARM_DOF];
        for (joint, swing) in c.iter_mut().zip(SWING) {
            for (h, ab) in joint.iter_mut().enumerate() {
                *ab = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)].map(|x| x / (h + 1) as f64);
            }
            let sum: f64 = joint.iter().flatten().map(|x| x.abs()).sum();
            *joint = joint.map(|ab| ab.map(|x| x * swing / sum));
        }
        let at = |t: f64, d: usize| -> JointRow {
            from_fn(|j| {
                let terms = c[j].iter().enumerate().map(|(h, [a, b])| {
                    let f = (h + 1) as f64 * w;
                    let (s, k) = (f * t).sin_cos();
                    match d {
                        0 => a * s + b * k,
                        1 => f * (a * k - b * s),
                        _ => -f * f * (a * s + b * k),
                    }
                });
                (if d == 0 { CENTER[j] } else { 0.0 }) + terms.sum::<f64>()
            })
        };
        let t: Vec<f64> = (0..ticks).map(|i| i as f64 * DT).collect();
        Traj {
            q: t.iter().map(|&t| at(t, 0)).collect(),
            dq: t.iter().map(|&t| at(t, 1)).collect(),
            ddq: t.iter().map(|&t| at(t, 2)).collect(),
            t,
        }
    }

    /// A run whose every tick has a tracking row with gate 1 that tracks `q`.
    fn run(t: &[f64], q: &[JointRow], dq: &[JointRow], tau: &[JointRow]) -> RunLog {
        let seven = |r: &JointRow| -> MotorRow { from_fn(|j| r.get(j).copied().unwrap_or(0.0)) };
        let n = t.len();
        RunLog {
            t: t.to_vec(),
            clamped: vec![false; n],
            q: q.iter().map(seven).collect(),
            dq: dq.iter().map(seven).collect(),
            tau: tau.iter().map(seven).collect(),
            temp: vec![[30.0; 7]; n],
            cmd_kp: vec![[0.0; 7]; n],
            cmd_kd: vec![[0.0; 7]; n],
            joined: vec![true; n],
            gate: vec![1.0; n],
            q_r: q.to_vec(),
            ..RunLog::default()
        }
    }

    /// Three excitations as runs: the torque is `torque(q, dq, ddq)` plus `noise` (N m), and the
    /// logged velocity carries `dq_noise` (rad/s).
    fn runs(
        torque: impl Fn(&JointRow, &JointRow, &JointRow) -> JointRow,
        noise: f64,
        dq_noise: f64,
    ) -> Vec<Run> {
        let mut rng = Rng(11);
        (0..3)
            .map(|k| {
                let tr = excitation(&mut rng, 1000);
                let mut tau = Vec::new();
                let mut dq = Vec::new();
                for ((q, v), a) in tr.q.iter().zip(&tr.dq).zip(&tr.ddq) {
                    let x = torque(q, v, a);
                    tau.push(from_fn(|j| x[j] + noise * rng.normal()));
                    dq.push(from_fn(|j| v[j] + dq_noise * rng.normal()));
                }
                (PathBuf::from(format!("e{k}")), run(&tr.t, &tr.q, &dq, &tau))
            })
            .collect()
    }

    /// `inverse + friction` of `model`, the torque of a synthetic log.
    fn torque(model: &Dynamics) -> impl Fn(&JointRow, &JointRow, &JointRow) -> JointRow + '_ {
        |q, dq, ddq| {
            let (a, f) = (model.inverse(q, dq, ddq), model.friction(dq));
            from_fn(|j| a[j] + f[j])
        }
    }

    fn max_abs(x: &JointRow) -> f64 {
        x.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    fn close(a: &[f64], b: &[f64], tol: f64) -> f64 {
        let worst = a
            .iter()
            .zip(b)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(worst <= tol, "worst {worst:e} > {tol:e}");
        worst
    }

    /// Every number of a nested list, in order.
    fn flat(v: &Value) -> Vec<f64> {
        match v {
            Value::Array(a) => a.iter().flat_map(flat).collect(),
            x => vec![x.as_f64().unwrap()],
        }
    }

    /// The entries of a matrix, row by row.
    fn by_rows(m: &DMatrix<f64>) -> Vec<f64> {
        m.transpose().as_slice().to_vec()
    }

    #[test]
    fn the_golden_bodies_parameters_and_columns_are_the_pythons() {
        let (g, arm) = (golden(), arm());
        // export.rs reads the bodies of dynamics_model.urdf_bodies(), to the last bit but for
        // the lumped jaws: Python 3.12's sum() is compensated.
        let bodies: Vec<f64> = arm
            .nominal
            .iter()
            .flat_map(|b| [[b.mass].as_slice(), &b.com, b.inertia.as_flattened()].concat())
            .collect();
        close(&bodies, &flat(&g["urdf_bodies"]), 1e-15);
        let p0 = linear_params(&arm.nominal);
        close(&p0, &flat(&g["linear_params"]), 1e-15);
        let (q, dq, ddq) = (rows(&g["q"]), rows(&g["dq"]), rows(&g["ddq"]));
        let y = regressor(&arm, &p0, &q, &dq, &ddq).unwrap();
        close(&by_rows(&y), &flat(&g["regressor"]), 1e-9);
        let (vs, eps) = (
            g["stribeck_v"].as_f64().unwrap(),
            g["eps"].as_f64().unwrap(),
        );
        let f = friction_columns(&dq, &ddq, vs, eps);
        close(&by_rows(&f), &flat(&g["friction_columns"]), 1e-15);
    }

    #[test]
    fn the_golden_prior_and_condition_number_are_the_pythons() {
        let (g, arm) = (golden(), arm());
        let c = &g["consistent_prior"];
        let prior = consistent_prior(&nums(&c["p"]), &arm.nominal);
        for (k, (a, b)) in prior.iter().zip(nums(&c["prior"])).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1e-9),
                "{k}: {a} vs {b}"
            );
        }
        // A 40 by 7 matrix: column 4 is column 0 less twice column 2, column 6 is zero.
        let c = &g["condition_number"];
        let (cond, rank, dropped) =
            condition_number(&DMatrix::from_row_slice(40, 7, &flat(&c["a"])));
        let want = c["cond"].as_f64().unwrap();
        assert!((cond - want).abs() < 1e-9 * want, "{cond} vs {want}");
        assert_eq!(json!(rank), c["rank"]);
        let ids: Vec<Value> = c["dropped"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d[0].clone())
            .collect();
        assert_eq!(
            json!(dropped.iter().map(|d| d.0).collect::<Vec<_>>()),
            json!(ids)
        );
        assert!(dropped.iter().all(|d| d.1 < 1e-12), "{dropped:?}");
    }

    #[test]
    fn the_parameters_round_trip_through_the_bodies() {
        let arm = arm();
        let back = bodies_from_params(&linear_params(&arm.nominal));
        for (a, b) in arm.nominal.iter().zip(&back) {
            close(&[a.mass], &[b.mass], 1e-12);
            close(&a.com, &b.com, 1e-12);
            close(a.inertia.as_flattened(), b.inertia.as_flattened(), 1e-12);
            assert!(physical(b));
        }
    }

    #[test]
    fn physical_needs_a_positive_mass_and_a_real_inertia() {
        let rod = Body {
            mass: 0.5,
            com: [0.05, 0.0, 0.0],
            inertia: [[2e-4, 0.0, 0.0], [0.0, 2e-3, 0.0], [0.0, 0.0, 2e-3]],
        };
        assert!(physical(&rod));
        let with = |f: &dyn Fn(&mut Body)| {
            let mut b = rod;
            f(&mut b);
            physical(&b)
        };
        assert!(!with(&|b| b.mass = -0.1));
        assert!(!with(&|b| b.mass = f64::NAN));
        assert!(!with(&|b| b.inertia[0][1] = 1e-5)); // not symmetric
        assert!(!with(&|b| b.inertia[0][0] = -1e-4)); // not positive definite
        assert!(!with(&|b| b.inertia[2][2] = 3e-3)); // 0.2 + 2 < 3: the triangle inequality
        assert!(with(&|b| b.inertia[2][2] = 2.2e-3)); // 0.2 + 2 = 2.2: a lamina
    }

    #[test]
    fn the_regressor_times_the_parameters_is_inverse_dynamics() {
        let arm = arm();
        let p0 = linear_params(&arm.nominal);
        let mut rng = Rng(3);
        let mut draw = |lo: f64, hi: f64| -> Vec<JointRow> {
            (0..5).map(|_| from_fn(|_| rng.range(lo, hi))).collect()
        };
        let (q, dq, ddq) = (draw(-1.0, 1.0), draw(-1.0, 1.0), draw(-1.0, 1.0));
        let y = regressor(&arm, &p0, &q, &dq, &ddq).unwrap();
        // Linear in the parameters: the same matrix gives another model's torque.
        for bodies in [arm.nominal, scaled(&arm.nominal, 1.3)] {
            let model = arm.rigid(bodies).unwrap();
            let tau = &y * DVector::from_row_slice(&linear_params(&bodies));
            for (n, ((q, dq), ddq)) in q.iter().zip(&dq).zip(&ddq).enumerate() {
                let want = model.inverse(q, dq, ddq);
                close(&tau.as_slice()[ARM_DOF * n..ARM_DOF * (n + 1)], &want, 1e-9);
            }
        }
    }

    /// `test_the_fit_recovers_an_arm_that_differs_from_the_urdf`, masses 1.25, noise-free logs.
    #[test]
    fn the_fit_recovers_an_arm_heavier_than_the_urdf() {
        let arm = arm();
        let truth = arm
            .model(scaled(&arm.nominal, 1.25), true_friction(), TRUE_ARMATURE)
            .unwrap();
        let res = fit(&arm, &runs(torque(&truth), 0.0, 0.0), 1e-3, None).unwrap();
        assert!(res.bodies.iter().all(physical));
        assert_eq!(res.report["ridge_growths"], json!([0, 0, 0, 0, 0, 0]));
        assert_eq!(res.report["grid_skipped"], json!([]));
        assert_eq!(res.report["eps"], json!(0.01));
        assert_eq!(res.report["stribeck_v"], json!(0.05));
        assert!(max_abs(&res.torque_sigma) < 5e-3, "{:?}", res.torque_sigma);
        for (got, want) in res.friction.iter().zip(true_friction()) {
            let (a, b) = (
                [got.coulomb, got.viscous, got.static_],
                [want.coulomb, want.viscous, want.static_],
            );
            close(&a, &b, 0.05 * want.static_);
        }
        // The ridge keeps part of the URDF's bias: on its own data the Python reads j2's
        // armature 0.0327 against 0.03. This excitation is shorter, so the bar is 15 %, and 20 %
        // on joint 1, whose armature shares its column with link_002's inertia.
        for (j, (a, b)) in res.armature.iter().zip(TRUE_ARMATURE).enumerate() {
            let tol = if j == 0 { 0.20 } else { 0.15 };
            assert!(
                (a - b).abs() < tol * b,
                "joint {j}: armature {a} against {b}"
            );
        }
        let ident = arm.model(res.bodies, res.friction, res.armature).unwrap();
        let mut rng = Rng(5);
        for _ in 0..20 {
            let q: JointRow = from_fn(|j| CENTER[j] + SWING[j] * rng.range(-0.5, 0.5));
            let (g, h) = (truth.gravity(&q), ident.gravity(&q));
            close(&g, &h, 0.01 * max_abs(&g).max(0.1));
            let dq: JointRow = from_fn(|_| rng.range(-2.0, 2.0));
            let ddq: JointRow = from_fn(|_| rng.range(-5.0, 5.0));
            let (a, b) = (truth.inverse(&q, &dq, &ddq), ident.inverse(&q, &dq, &ddq));
            close(&a, &b, 0.02 * max_abs(&a).max(0.1));
        }
    }

    /// `test_the_fit_survives_the_arms_velocity_noise`: 0.1 N m of torque noise and 0.06 rad/s
    /// of velocity noise.
    #[test]
    fn the_fit_survives_torque_and_velocity_noise() {
        let arm = arm();
        let truth = arm
            .model(scaled(&arm.nominal, 1.25), true_friction(), TRUE_ARMATURE)
            .unwrap();
        let urdf = arm.rigid(arm.nominal).unwrap();
        let res = fit(&arm, &runs(torque(&truth), 0.1, 0.06), 1e-3, None).unwrap();
        assert_eq!(res.report["ridge_growths"], json!([0, 0, 0, 0, 0, 0]));
        let ident = arm.model(res.bodies, res.friction, res.armature).unwrap();
        let (mut fit_sq, mut urdf_sq) = ([0.0; ARM_DOF], [0.0; ARM_DOF]);
        let mut rng = Rng(7);
        for _ in 0..40 {
            let q: JointRow = from_fn(|j| CENTER[j] + rng.range(-0.3, 0.3));
            let g = truth.gravity(&q);
            let (e, u) = (ident.gravity(&q), urdf.gravity(&q));
            close(&e, &g, 0.02);
            fit_sq = from_fn(|j| fit_sq[j] + (e[j] - g[j]).powi(2));
            urdf_sq = from_fn(|j| urdf_sq[j] + (u[j] - g[j]).powi(2));
            let ddq: JointRow = from_fn(|_| rng.range(-1.0, 1.0));
            let zero = [0.0; ARM_DOF];
            let (a, b) = (
                truth.inverse(&q, &zero, &ddq),
                ident.inverse(&q, &zero, &ddq),
            );
            let (a, b): (JointRow, JointRow) = (from_fn(|j| a[j] - g[j]), from_fn(|j| b[j] - e[j]));
            close(&a, &b, 0.02);
        }
        // Joint 1 turns about the vertical, and joint 6 about link_007's own axis near its
        // center of mass: neither carries a gravity torque the noise does not swamp.
        assert!(
            (1..5).all(|j| fit_sq[j] < urdf_sq[j]),
            "{fit_sq:?} {urdf_sq:?}"
        );
    }

    #[test]
    fn the_solve_holds_the_most_negative_entry_first() {
        // Entries 60 and 61 both come out negative; held at zero, 61 lets 60 turn positive.
        let mut ata = DMatrix::identity(N_COLUMNS, N_COLUMNS);
        (ata[(60, 61)], ata[(61, 60)]) = (-0.8, -0.8);
        let mut aty = DVector::zeros(N_COLUMNS);
        (aty[60], aty[61]) = (0.1, -1.0);
        let (d, theta0) = ([0.0; N_COLUMNS], [0.0; N_COLUMNS]);
        let (x, held) = solve(&ata, &aty, &d, &theta0).unwrap();
        assert_eq!(held, [61]);
        assert!((x[60] - 0.1).abs() < 1e-12 && x[61] == 0.0);
        // A singular system is None, as numpy's LinAlgError.
        assert!(solve(&DMatrix::zeros(N_COLUMNS, N_COLUMNS), &aty, &d, &theta0).is_none());
    }

    /// A torque made by the regressor from rigid-body parameters no body has, with the true
    /// friction and armature.
    fn unphysical_runs(arm: &Arm, p: &Params) -> Vec<Run> {
        let rough = arm
            .model(arm.nominal, true_friction(), [0.0; ARM_DOF])
            .unwrap();
        let p0 = linear_params(&arm.nominal);
        let p = DVector::from_row_slice(p);
        runs(
            |q, dq, ddq| {
                let y = regressor(arm, &p0, &[*q], &[*dq], &[*ddq]).unwrap() * &p;
                let f = rough.friction(dq);
                from_fn(|j| y[j] + f[j] + TRUE_ARMATURE[j] * ddq[j])
            },
            0.0,
            0.0,
        )
    }

    #[test]
    fn a_body_the_data_reads_unphysical_grows_its_own_ridge() {
        let arm = arm();
        // link_005 with its first moment three times the URDF's and its inertia about the joint
        // origin kept: no body has both. The gravity torque reads the first moment well.
        let mut p = linear_params(&arm.nominal);
        p[31..34].iter_mut().for_each(|v| *v *= 3.0);
        let runs = unphysical_runs(&arm, &p);
        let res = fit(&arm, &runs, 1e-3, None).unwrap();
        let growths = &res.report["ridge_growths"];
        let g = growths[3].as_u64().unwrap();
        assert!(g > 0, "{growths}");
        assert!((0..ARM_DOF).all(|b| b == 3 || growths[b] == 0), "{growths}");
        assert!(res.bodies.iter().all(physical));
        assert_eq!(
            res.report["lam"][3],
            json!(1e-3 * RIDGE_GROWTH.powi(g as i32))
        );
        assert_eq!(res.report["lam"][0], json!(1e-3));
        // A ridge that five growths cannot lift lets no body turn physical.
        let (reason, detail) = fit(&arm, &runs, 1e-12, None).err().unwrap();
        assert_eq!(reason, "fit");
        assert!(
            detail.contains("are not physical after 5 ridge growths"),
            "{detail}"
        );
    }

    #[test]
    fn the_prior_of_a_scaled_body_is_the_body() {
        let arm = arm();
        let p = linear_params(&scaled(&arm.nominal, 1.3));
        let prior = consistent_prior(&p, &arm.nominal);
        for (k, (a, b)) in prior.iter().zip(&p).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1e-9),
                "{k}: {a} vs {b}"
            );
        }
        // A body without a positive mass gets its nominal parameters.
        let mut q = p;
        q[20] = -0.2;
        let prior = consistent_prior(&q, &arm.nominal);
        close(&prior[20..30], &linear_params(&arm.nominal)[20..30], 0.0);
        close(&prior[30..], &p[30..], 1e-12);
    }

    #[test]
    fn a_dependent_column_is_not_a_base_column() {
        let mut rng = Rng(9);
        let mut a = DMatrix::from_fn(30, 5, |_, _| rng.normal());
        let sum = a.column(0) + a.column(1);
        a.set_column(3, &sum);
        a.set_column(4, &DVector::zeros(30));
        let (cond, rank, dropped) = condition_number(&a);
        assert_eq!(rank, 3);
        assert!(cond.is_finite() && cond >= 1.0);
        assert_eq!(dropped.len(), 2);
        assert!(
            dropped[0].1 < 1e-12 && dropped[1] == (4, 0.0),
            "{dropped:?}"
        );
    }

    /// A held-out run: an excitation (`exc_08`), then a static pose (`static_00`) whose velocity
    /// reads one step either side of zero, as the real motors report it at rest.
    fn heldout(model: &Dynamics, with_static: bool) -> Run {
        let mut rng = Rng(13);
        let tr = excitation(&mut rng, 600);
        let tq = torque(model);
        let mut tau: Vec<JointRow> = (0..600)
            .map(|i| tq(&tr.q[i], &tr.dq[i], &tr.ddq[i]))
            .collect();
        let (mut t, mut q, mut dq) = (tr.t.clone(), tr.q.clone(), tr.dq.clone());
        let end = t[599];
        let mut segments = vec![Segment {
            start_t: 0.0,
            end_t: end,
            kind: "traj".into(),
            label: "exc_08.npz".into(),
        }];
        if with_static {
            let pose = q[599];
            let g = model.gravity(&pose);
            for i in 1..=400 {
                t.push(end + i as f64 * DT);
                q.push(pose);
                dq.push([if i % 2 == 0 { 0.016 } else { -0.016 }; ARM_DOF]);
                tau.push(g);
            }
            segments.push(Segment {
                start_t: end + DT,
                end_t: end + 400.0 * DT,
                kind: "traj".into(),
                label: "static_00.npz".into(),
            });
        }
        let mut log = run(&t, &q, &dq, &tau);
        log.segments = segments;
        (PathBuf::from("held"), log)
    }

    #[test]
    fn the_held_out_rule_reads_each_group_apart() {
        let arm = arm();
        let truth = arm
            .model(scaled(&arm.nominal, 1.2), true_friction(), TRUE_ARMATURE)
            .unwrap();
        let urdf = arm.rigid(arm.nominal).unwrap();
        let groups = group_read(&truth, &urdf, &[heldout(&truth, true)], None).unwrap();
        let traj = &groups["trajectories"];
        assert_eq!(
            (traj["tied"].clone(), traj["pass"].clone()),
            (json!([]), json!(true))
        );
        let st = &groups["static"];
        // At rest joint 1 carries no gravity torque in either model: tied, not judged.
        assert!(st["tied"].as_array().unwrap().contains(&json!(0)), "{st}");
        assert_eq!(st["pass"], json!(true));
        // At rest the model reads its gravity torque, whatever the reported velocity: the true
        // model's residual is zero there, though its friction law would flip with the velocity.
        assert!(nums(&st["rms_ident"]).iter().all(|&r| r < 1e-9), "{st}");
        // 400 ticks at rest, less the last two, whose stencil runs past the end of the run.
        assert_eq!(st["samples"], json!(398));
        // The same model on both sides ties every joint, and a group with no judged joint fails.
        let same = group_read(&urdf, &urdf, &[heldout(&truth, true)], None).unwrap();
        assert_eq!(same["static"]["tied"], json!([0, 1, 2, 3, 4, 5]));
        assert_eq!(same["static"]["pass"], json!(false));
        // A held-out log with no static pose is a refusal.
        let (reason, detail) =
            group_read(&truth, &urdf, &[heldout(&truth, false)], None).unwrap_err();
        assert_eq!(reason, "heldout");
        assert!(detail.contains("static_*"), "{detail}");
    }

    #[test]
    fn the_hold_steps_flag_and_the_date_read_as_in_python() {
        assert_eq!(parse_hold_steps("none"), Ok(None));
        assert_eq!(parse_hold_steps("5"), Ok(Some(5)));
        assert!(parse_hold_steps("-1").is_err() && parse_hold_steps("None").is_err());
        assert_eq!(
            iso(Duration::from_micros(1_764_633_600_000_123)),
            "2025-12-02T00:00:00.000123+00:00"
        );
        assert_eq!(iso(Duration::ZERO), "1970-01-01T00:00:00.000000+00:00");
    }
}
