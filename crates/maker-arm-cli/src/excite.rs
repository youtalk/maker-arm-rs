//! `maker-arm-cli excite`: designs the identification excitations and the plans that run them.
//! The code is the port of the lab's `ident/excitation.py` and `scripts/real_excitation.py`;
//! every constant keeps the Python's value.
//!
//! Each trajectory is a finite Fourier series per joint that starts and ends at rest, scaled
//! into the joint windows and under the speed and acceleration ceilings. The random draws are
//! `rand_chacha`'s ChaCha8 and `rand_distr`'s normal, not numpy's: one seed gives one design on
//! every machine, but not the design that numpy gives for that seed.

use crate::export;
use crate::files::profile_from_json;
use crate::ident;
use crate::plan::{
    check_ceilings, check_traj, write_traj, Traj, DT, MAX_ACCELERATION, MAX_VELOCITY,
    TRAJ_MARGIN_RAD,
};
use crate::ripple::write_new;
use maker_arm::kinematics::{mat_vec, Chain, Joints, Vec3, ARM_DOF};
use maker_arm::ArmConfig;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// `excitation.EXCITE_AMPLITUDE_RAD`: the farthest any joint swings from the center.
pub const AMPLITUDE_RAD: f64 = 0.5;
/// The defaults of `real_excitation.py`'s `--count`, `--static_poses`, `--wf_hz`, `--harmonics`,
/// `--v_scale` and `--duration_s`.
pub const COUNT: usize = 10;
pub const STATIC_POSES: usize = 3;
pub const WF_HZ: f64 = 0.1;
pub const HARMONICS: usize = 5;
pub const V_SCALE: f64 = 0.5;
pub const DURATION_S: f64 = 20.0;
/// `excitation.REST_TOL`.
const REST_TOL: f64 = 1e-9;
/// `excitation.FILL`: a joint fills its window or its cap to this fraction.
const FILL: f64 = 1.0 - 1e-6;
/// `design_excitation`'s `margin_rad`: the window stays this far inside the soft limits.
const MARGIN_RAD: f64 = 0.1;
/// `core.dynamics_model.JAW_FRACTION`: the gripper column holds the profile's angle at this
/// opening.
const JAW_FRACTION: f64 = 0.5;
/// `COND_MAX`.
const COND_MAX: f64 = 200.0;
/// `MIN_CLEARANCE_M`: how far above the desk every moving link origin must stay.
const MIN_CLEARANCE_M: f64 = 0.05;
/// `HOLD_S`: the hold at each end of a plan.
const HOLD_S: f64 = 5.0;
/// `HELDOUT`: the last two excitations of a seed are the held-out set.
const HELDOUT: usize = 2;
/// `STATIC_S`: how long a static pose is held.
const STATIC_S: f64 = 3.0;
const PLAN_FIT: &str = "plan_fit.json";
const PLAN_HELDOUT: &str = "plan_heldout.json";
/// `APPROACH_S`: `--run-s` counts this long for the walk to each file's first row.
const APPROACH_S: f64 = 8.0;
/// `link_origins`' `stride`.
const ORIGIN_STRIDE: usize = 5;

#[derive(Debug)]
pub struct ExciteOptions {
    pub urdf: PathBuf,
    pub profile: PathBuf,
    pub center: Joints,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub amplitude: f64,
    pub count: usize,
    pub static_poses: usize,
    pub wf_hz: f64,
    pub harmonics: usize,
    pub v_scale: f64,
    pub duration_s: f64,
    pub v_max: Option<f64>,
    pub a_max: Option<f64>,
    pub run_s: Option<f64>,
    pub avoid: Vec<[f64; 4]>,
    pub desk_z: f64,
}

/// `q`, `dq` and `ddq` over time.
pub type Series = (Vec<Joints>, Vec<Joints>, Vec<Joints>);

/// One excitation: the file's trajectory and the analytic velocity and acceleration.
#[derive(Debug)]
pub struct Design {
    pub traj: Traj,
    pub dq: Vec<Joints>,
    pub ddq: Vec<Joints>,
}

/// `N` comma separated numbers, for `--center` and `--avoid`.
pub fn floats<const N: usize>(text: &str) -> Result<[f64; N], String> {
    let v: Vec<f64> = text
        .split(',')
        .map(|x| {
            x.trim()
                .parse()
                .map_err(|_| format!("{x:?} is not a number"))
        })
        .collect::<Result<_, _>>()?;
    v.try_into()
        .map_err(|v: Vec<f64>| format!("need {N} numbers, got {}", v.len()))
}

/// The port of `excitation.rest_coefficients`: the nearest (least squares, per joint)
/// coefficients that start and end at rest. `a` loses its mean over the harmonics, `b` its
/// component along `l`.
pub fn rest_coefficients(a: &[Vec<f64>], b: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let a = a
        .iter()
        .map(|r| {
            let mean = r.iter().sum::<f64>() / r.len() as f64;
            r.iter().map(|x| x - mean).collect()
        })
        .collect();
    let b = b
        .iter()
        .map(|r| {
            let harm = (1..=r.len()).map(|l| l as f64);
            let share = r.iter().zip(harm.clone()).map(|(x, l)| x * l).sum::<f64>()
                / harm.clone().map(|l| l * l).sum::<f64>();
            r.iter().zip(harm).map(|(x, l)| x - share * l).collect()
        })
        .collect();
    (a, b)
}

/// True for a number above zero; false for NaN.
fn positive(x: f64) -> bool {
    x > 0.0
}

/// Joint `j` of every row.
fn col(rows: &[Joints], j: usize) -> impl Iterator<Item = f64> + '_ {
    rows.iter().map(move |r| r[j])
}

fn max_abs(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(0.0, |m, x| m.max(x.abs()))
}

/// The port of `excitation.fourier_trajectory`: `q`, `dq` and `ddq` at 200 Hz from 0 to
/// `duration_s` inclusive. `a` and `b` are 6 rows of N coefficients. It refuses coefficients
/// that do not rest at both ends, and a duration that is not a whole number of periods.
pub fn fourier_trajectory(
    q0: &Joints,
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    wf_hz: f64,
    duration_s: f64,
) -> Result<Series, String> {
    let h = a.first().map_or(0, Vec::len);
    if a.len() != ARM_DOF
        || b.len() != ARM_DOF
        || h == 0
        || [a, b].iter().any(|m| m.iter().any(|r| r.len() != h))
    {
        return Err(format!(
            "need q0 (6,) and a, b (6, N), got a {} rows, b {} rows of {h}",
            a.len(),
            b.len()
        ));
    }
    if !(positive(wf_hz) && positive(duration_s)) {
        return Err("wf_hz, duration_s and dt must be positive".into());
    }
    let harm: Vec<f64> = (1..=h).map(|l| l as f64).collect();
    let scale = max_abs(a.iter().chain(b).flatten().copied()).max(1.0);
    let sum_a = max_abs(a.iter().map(|r| r.iter().sum()));
    let sum_b = max_abs(
        b.iter()
            .map(|r| r.iter().zip(&harm).map(|(x, l)| x * l).sum()),
    );
    if sum_a > REST_TOL * scale || sum_b > REST_TOL * scale * harm.iter().sum::<f64>() {
        return Err(
            "the coefficients do not start at rest: need sum_l a_jl = 0 and sum_l l \
                    b_jl = 0 (rest_coefficients)"
                .into(),
        );
    }
    let periods = duration_s * wf_hz;
    if (periods - periods.round()).abs() > 1e-9 || periods.round() < 1.0 {
        return Err(format!(
            "duration_s {duration_s} is not a whole number of periods of {wf_hz} Hz: the \
             trajectory would not end at rest"
        ));
    }
    let n = (duration_s / DT).round() as usize + 1;
    let w = 2.0 * std::f64::consts::PI * wf_hz;
    let wl: Vec<f64> = harm.iter().map(|l| w * l).collect();
    let (mut q, mut dq, mut ddq) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let t = i as f64 * DT;
        let (s, c): (Vec<f64>, Vec<f64>) = wl.iter().map(|w| (t * w).sin_cos()).unzip();
        let (mut qr, mut dqr, mut ddqr) = (*q0, [0.0; ARM_DOF], [0.0; ARM_DOF]);
        for (j, (aj, bj)) in a.iter().zip(b).enumerate() {
            let (mut ps, mut pc) = (0.0, 0.0);
            for ((((&al, &bl), &w), &s), &c) in aj.iter().zip(bj).zip(&wl).zip(&s).zip(&c) {
                ps += s * (al / w);
                pc += (c - 1.0) * (bl / w);
                dqr[j] += c * al + s * bl;
                ddqr[j] += -s * (al * w) + c * (bl * w);
            }
            qr[j] += ps - pc;
        }
        q.push(qr);
        dq.push(dqr);
        ddq.push(ddqr);
    }
    Ok((q, dq, ddq))
}

/// The port of `excitation._windows`: how far each joint may swing either side of the center.
pub fn windows(
    config: &ArmConfig,
    center: &Joints,
    margin_rad: f64,
    amplitude_rad: f64,
) -> Result<Joints, String> {
    let mut out = [0.0; ARM_DOF];
    for ((o, joint), &c) in out.iter_mut().zip(&config.joints).zip(center) {
        let (lo, hi) = (joint.q_lo + margin_rad, joint.q_hi - margin_rad);
        *o = (c - lo).min(hi - c).min(amplitude_rad);
        if !positive(*o) {
            return Err(format!(
                "{}: the center {c:.4} rad is not inside [{lo:.4}, {hi:.4}] (the soft limits \
                 less {margin_rad} rad)",
                joint.name
            ));
        }
    }
    Ok(out)
}

/// The port of `excitation.design_excitation`: `o.count` excitations about `o.center`. Every
/// joint is scaled to fill the smallest of its window, `v_scale` of the profile's
/// `max_velocity`, `v_max` and `a_max`, where given.
fn design(
    rng: &mut ChaCha8Rng,
    config: &ArmConfig,
    o: &ExciteOptions,
) -> Result<Vec<Design>, String> {
    if o.count < 1 || o.harmonics < 2 {
        return Err("need count >= 1 and harmonics >= 2 (one harmonic cannot rest)".into());
    }
    if !(positive(o.v_scale) && o.v_scale <= 1.0) {
        return Err(format!("v_scale must be in (0, 1], got {}", o.v_scale));
    }
    let half = windows(config, &o.center, MARGIN_RAD, o.amplitude)?;
    let v_cap = (o.v_scale * config.max_velocity).min(o.v_max.unwrap_or(f64::INFINITY));
    let g = &config.joints[ARM_DOF];
    let grip = g.q_hi * (1.0 - JAW_FRACTION) + g.q_lo * JAW_FRACTION;
    let mut draw = || -> Vec<Vec<f64>> {
        (0..ARM_DOF)
            .map(|_| {
                (0..o.harmonics)
                    .map(|_| rng.sample(StandardNormal))
                    .collect()
            })
            .collect()
    };
    let mut out = Vec::new();
    for _ in 0..o.count {
        let (mut a, mut b) = rest_coefficients(&draw(), &draw());
        let (f, df, ddf) = fourier_trajectory(&[0.0; ARM_DOF], &a, &b, o.wf_hz, o.duration_s)?;
        let range = |j: usize| {
            col(&f, j).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            })
        };
        let k: Joints = std::array::from_fn(|j| {
            let (lo, hi) = range(j);
            let mut k = (half[j] / (0.5 * (hi - lo))).min(v_cap / max_abs(col(&df, j)));
            if let Some(a_max) = o.a_max {
                k = k.min(a_max / max_abs(col(&ddf, j)));
            }
            FILL * k
        });
        let q0: Joints = std::array::from_fn(|j| {
            let (lo, hi) = range(j);
            o.center[j] - k[j] * 0.5 * (hi + lo)
        });
        for (row, kj) in a.iter_mut().chain(b.iter_mut()).zip(k.iter().chain(&k)) {
            row.iter_mut().for_each(|x| *x *= kj);
        }
        let (q, dq, ddq) = fourier_trajectory(&q0, &a, &b, o.wf_hz, o.duration_s)?;
        let t: Vec<f64> = (0..q.len()).map(|i| i as f64 * DT).collect();
        let grip = vec![grip; t.len()];
        out.push(Design {
            traj: Traj { t, q, grip },
            dq,
            ddq,
        });
    }
    Ok(out)
}

/// The port of `static_poses`: `count` held poses, each a row drawn at random from the held-out
/// excitations, held `seconds` at rest.
pub fn static_poses(
    rng: &mut ChaCha8Rng,
    trajs: &[Design],
    count: usize,
    seconds: f64,
) -> Vec<Traj> {
    (0..count)
        .map(|k| {
            let traj = &trajs[k % trajs.len()].traj;
            let row = traj.q[rng.random_range(0..traj.q.len())];
            let n = (seconds / DT).round() as usize + 1;
            Traj {
                t: (0..n).map(|i| i as f64 * DT).collect(),
                q: vec![row; n],
                grip: vec![traj.grip[0]; n],
            }
        })
        .collect()
}

/// The port of `cut_runs`: `files` (name, seconds) in order, cut into runs. A run's time is its
/// two holds plus, per file, the file and `APPROACH_S`; it holds at least one file. `run_s`
/// None gives one run.
pub fn cut_runs(files: &[(String, f64)], run_s: Option<f64>) -> Vec<Vec<String>> {
    let (mut runs, mut names, mut used) = (Vec::new(), Vec::new(), 2.0 * HOLD_S);
    for (name, seconds) in files {
        let cost = seconds + APPROACH_S;
        if !names.is_empty() && run_s.is_some_and(|r| used + cost > r) {
            runs.push(std::mem::take(&mut names));
            used = 2.0 * HOLD_S;
        }
        names.push(name.clone());
        used += cost;
    }
    runs.push(names);
    runs
}

/// The port of `plan_names`: `plan_fit.json` for one run, `plan_fit_0.json`, .. for several.
pub fn plan_names(base: &str, runs: usize) -> Vec<String> {
    if runs == 1 {
        return vec![base.to_string()];
    }
    (0..runs)
        .map(|k| base.replace(".json", &format!("_{k}.json")))
        .collect()
}

/// The port of `link_origins`: every moving link origin of the arm (link_004 to the grasp
/// center, jaws included) over every `ORIGIN_STRIDE`-th row of `trajs`, in the base frame. The
/// lab reads them from the bench plant; here they come from the URDF chain.
fn link_origins(urdf: &Path, trajs: &[Design]) -> Result<Vec<Vec3>, String> {
    let chain = export::grasp_chain(urdf)?;
    let jaws = export::jaw_origins(urdf)?;
    let upto = |k: usize| Chain {
        links: chain.links[..k].to_vec(),
        ..chain.clone()
    };
    let [c4, c5, c6, c7, tip] = [3, 4, 5, 6, 7].map(upto);
    let mut out = Vec::new();
    for traj in trajs {
        for q in traj.traj.q.iter().step_by(ORIGIN_STRIDE) {
            out.extend([&c4, &c5, &c6].map(|c| c.fk(q).0));
            let (p, rot) = c7.fk(q);
            out.push(p);
            out.extend(jaws.map(|j| {
                let s = mat_vec(&rot, &j);
                std::array::from_fn(|k| p[k] + s[k])
            }));
            out.push(tip.fk(q).0);
        }
    }
    Ok(out)
}

/// A refusal: its reason (the lab's `EXCITE_FAIL` reason) and its detail.
fn fail(reason: &str, detail: impl std::fmt::Display) -> String {
    format!("{reason}: {detail}")
}

/// The port of `real_excitation.run`. Nothing is written unless every check passes, and no
/// file is overwritten. Returns what the lab's `EXCITE_OK` token carries.
pub fn run(o: &ExciteOptions) -> Result<Value, String> {
    if o.count < HELDOUT + 1 {
        return Err(fail(
            "usage",
            format!("--count must be at least {}, got {}", HELDOUT + 1, o.count),
        ));
    }
    if o.static_poses < 1 {
        return Err(fail(
            "usage",
            format!("--static-poses must be at least 1, got {}", o.static_poses),
        ));
    }
    let out = &o.out_dir;
    let names: Vec<String> = (0..o.count).map(|k| format!("exc_{k:02}.npz")).collect();
    let statics: Vec<String> = (0..o.static_poses)
        .map(|k| format!("static_{k:02}.npz"))
        .collect();
    let split = names.len() - HELDOUT;
    let (fit_names, held_names) = names.split_at(split);
    let timed = |n: &[String], s: f64| n.iter().map(|n| (n.clone(), s)).collect::<Vec<_>>();
    let fit_runs = cut_runs(&timed(fit_names, o.duration_s), o.run_s);
    let held_files = [timed(held_names, o.duration_s), timed(&statics, STATIC_S)].concat();
    let held_runs = cut_runs(&held_files, o.run_s);
    let plans: Vec<(String, Vec<String>)> = plan_names(PLAN_FIT, fit_runs.len())
        .into_iter()
        .chain(plan_names(PLAN_HELDOUT, held_runs.len()))
        .zip(fit_runs.into_iter().chain(held_runs))
        .collect();
    let taken: Vec<&String> = names
        .iter()
        .chain(&statics)
        .chain(plans.iter().map(|(n, _)| n))
        .filter(|n| out.join(n).exists())
        .collect();
    if !taken.is_empty() {
        return Err(fail(
            "exists",
            format!(
                "{} already holds {taken:?}; nothing is ever overwritten",
                out.display()
            ),
        ));
    }
    let profile = std::fs::read_to_string(&o.profile)
        .map_err(|e| e.to_string())
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
        // The sim interface asks the profile for no motor-frame range: only the limits are read.
        .and_then(|v: Value| profile_from_json(&v, "sim"))
        .map_err(|e| fail("profile", format!("{}: {e}", o.profile.display())))?;
    let mut rng = ChaCha8Rng::seed_from_u64(o.seed);
    let trajs = design(&mut rng, &profile, o).map_err(|e| fail("design", e))?;
    let held = static_poses(&mut rng, &trajs[split..], o.static_poses, STATIC_S);
    let files: Vec<(&String, &Traj)> = names
        .iter()
        .zip(trajs.iter().map(|d| &d.traj))
        .chain(statics.iter().zip(&held))
        .collect();
    for (name, traj) in &files {
        check_traj(traj, &profile, TRAJ_MARGIN_RAD)
            .and_then(|()| check_ceilings(traj, name, MAX_VELOCITY, MAX_ACCELERATION))
            .map_err(|e| fail("traj", format!("{name}: {e}")))?;
    }
    let origins = link_origins(&o.urdf, &trajs)?;
    let clearance = origins.iter().fold(f64::INFINITY, |m, p| m.min(p[2])) - o.desk_z;
    if clearance < MIN_CLEARANCE_M {
        return Err(fail(
            "desk",
            format!("a link comes {clearance:.3} m from the desk, under {MIN_CLEARANCE_M} m"),
        ));
    }
    let mut avoid = Vec::new();
    for [x, y, z, radius] in &o.avoid {
        let near = origins
            .iter()
            .map(|p| ((p[0] - x).powi(2) + (p[1] - y).powi(2) + (p[2] - z).powi(2)).sqrt())
            .fold(f64::INFINITY, f64::min);
        if near < *radius {
            return Err(fail(
                "avoid",
                format!("a link comes {near:.3} m from ({x}, {y}, {z}), under {radius} m"),
            ));
        }
        avoid.push(near);
    }
    let fit: Vec<[&[Joints]; 3]> = trajs[..split]
        .iter()
        .map(|d| [&d.traj.q[..], &d.dq[..], &d.ddq[..]])
        .collect();
    let (cond, rank, dropped) = ident::excitation_condition(&o.urdf, &fit)?;
    let weak: Vec<Value> = dropped
        .iter()
        .map(|&(i, r)| json!([ident::column_name(i), r]))
        .collect();
    if cond.is_nan() || cond > COND_MAX {
        return Err(fail(
            "cond",
            format!("the stacked regressor's condition number {cond:.1} > {COND_MAX}"),
        ));
    }
    let heldout: Vec<&String> = held_names.iter().chain(&statics).collect();
    let mut meta = json!({
        "seed": o.seed, "count": o.count, "static_poses": o.static_poses, "center": o.center,
        "amplitude_rad": o.amplitude, "wf_hz": o.wf_hz, "harmonics": o.harmonics,
        "v_scale": o.v_scale, "duration_s": o.duration_s,
        "profile": o.profile.display().to_string(), "v_max": o.v_max, "a_max": o.a_max,
        "run_s": o.run_s, "avoid": o.avoid, "avoid_m": avoid, "cond": cond,
        "base_columns": rank, "dropped_columns": weak, "min_clearance_m": clearance,
        "fit": fit_names, "heldout": heldout,
    });
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for (name, traj) in &files {
        write_traj(&out.join(name), traj)?;
    }
    for (plan_name, segs) in &plans {
        meta["plan"] = json!(plan_name);
        let hold = json!({"hold": HOLD_S});
        let mut segments = vec![hold.clone()];
        segments.extend(segs.iter().map(|n| json!({"traj": n})));
        segments.push(hold);
        let plan = json!({"segments": segments, "excitation": meta});
        write_new(&out.join(plan_name), &plan)?;
    }
    Ok(json!({
        "cond": cond, "base_columns": rank, "dropped": weak.len(), "dropped_columns": weak,
        "plans": plans.iter().map(|(n, _)| n).collect::<Vec<_>>(), "fit": fit_names,
        "heldout": heldout, "min_clearance_m": clearance, "avoid_m": avoid,
        "out_dir": out.display().to_string(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CENTER: Joints = [0.0, -1.1, 1.4, -0.7, 0.0, 0.0];

    fn options() -> ExciteOptions {
        ExciteOptions {
            urdf: PathBuf::new(),
            profile: PathBuf::new(),
            center: CENTER,
            seed: 7,
            out_dir: PathBuf::new(),
            amplitude: AMPLITUDE_RAD,
            count: 3,
            static_poses: STATIC_POSES,
            wf_hz: WF_HZ,
            harmonics: HARMONICS,
            v_scale: V_SCALE,
            duration_s: DURATION_S,
            v_max: None,
            a_max: None,
            run_s: None,
            avoid: Vec::new(),
            desk_z: 0.0,
        }
    }

    /// The v1 arm with every joint's window around `CENTER` wide enough for `AMPLITUDE_RAD`.
    fn config() -> ArmConfig {
        let mut c = ArmConfig::maker_arm_v1();
        for (j, &x) in c.joints.iter_mut().zip(&CENTER) {
            (j.q_lo, j.q_hi) = (x - 1.0, x + 1.0);
        }
        c
    }

    fn drawn(rng: &mut ChaCha8Rng) -> Vec<Vec<f64>> {
        (0..ARM_DOF)
            .map(|_| (0..5).map(|_| rng.sample(StandardNormal)).collect())
            .collect()
    }

    fn resting() -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        rest_coefficients(&drawn(&mut rng), &drawn(&mut rng))
    }

    #[test]
    fn rest_coefficients_hold_the_two_constraints() {
        let (a, b) = resting();
        for (ra, rb) in a.iter().zip(&b) {
            let weighted: f64 = rb.iter().zip(1..).map(|(x, l)| x * f64::from(l)).sum();
            assert!(ra.iter().sum::<f64>().abs() < 1e-12 && weighted.abs() < 1e-12);
        }
        // The projection of a projection is itself.
        let (a2, b2) = rest_coefficients(&a, &b);
        let gap = |x: &[Vec<f64>], y: &[Vec<f64>]| {
            max_abs(
                x.iter()
                    .flatten()
                    .zip(y.iter().flatten())
                    .map(|(p, q)| p - q),
            )
        };
        assert!(gap(&a, &a2) < 1e-15 && gap(&b, &b2) < 1e-15);
    }

    #[test]
    fn a_fourier_trajectory_starts_and_ends_at_rest_at_the_center() {
        let (a, b) = resting();
        let (q, dq, ddq) = fourier_trajectory(&CENTER, &a, &b, 0.1, 20.0).unwrap();
        assert_eq!((q.len(), dq.len(), ddq.len()), (4001, 4001, 4001));
        for k in [0, 4000] {
            for (j, c) in CENTER.iter().enumerate() {
                assert!((q[k][j] - c).abs() < 1e-12);
                assert!(dq[k][j].abs() < 1e-12 && ddq[k][j].abs() < 1e-12);
            }
        }
        // The analytic derivatives agree with the central differences of the samples.
        for k in 1..4000 {
            for j in 0..ARM_DOF {
                assert!(((q[k + 1][j] - q[k - 1][j]) / (2.0 * DT) - dq[k][j]).abs() < 1e-3);
                assert!(((dq[k + 1][j] - dq[k - 1][j]) / (2.0 * DT) - ddq[k][j]).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn a_fourier_trajectory_refuses_what_does_not_rest() {
        let (mut a, b) = resting();
        let zero = [0.0; ARM_DOF];
        assert!(fourier_trajectory(&zero, &a, &b, 0.1, 15.0)
            .unwrap_err()
            .contains("period"));
        a[2][0] += 0.1;
        assert!(fourier_trajectory(&zero, &a, &b, 0.1, 20.0)
            .unwrap_err()
            .contains("rest"));
    }

    #[test]
    fn a_design_stays_in_the_windows_and_under_the_ceilings() {
        let c = config();
        let o = ExciteOptions {
            v_max: Some(1.0),
            a_max: Some(2.0),
            ..options()
        };
        let design = |seed| design(&mut ChaCha8Rng::seed_from_u64(seed), &c, &o).unwrap();
        let trajs = design(7);
        assert_eq!(trajs.len(), 3);
        let cap = (o.v_scale * c.max_velocity).min(1.0);
        for d in &trajs {
            check_traj(&d.traj, &c, TRAJ_MARGIN_RAD).unwrap();
            check_ceilings(&d.traj, "t", MAX_VELOCITY, MAX_ACCELERATION).unwrap();
            for (j, c) in CENTER.iter().enumerate() {
                assert!(max_abs(col(&d.traj.q, j).map(|x| x - c)) <= AMPLITUDE_RAD + 1e-12);
                assert!(max_abs(col(&d.dq, j)) <= cap + 1e-12);
                assert!(max_abs(col(&d.ddq, j)) <= 2.0 + 1e-12);
                let (lo, hi) = col(&d.traj.q, j)
                    .fold((1e9, -1e9), |(l, h), x| (f64::min(l, x), f64::max(h, x)));
                assert!(hi - lo > 0.1, "joint {j} must move");
            }
            let (first, last) = (d.traj.q[0], d.traj.q[4000]);
            assert!(first.iter().zip(&last).all(|(x, y)| (x - y).abs() < 1e-12));
        }
        let again = design(7);
        assert!(trajs.iter().zip(&again).all(|(x, y)| x.traj == y.traj));
        assert!(trajs[0].traj != design(8)[0].traj);
    }

    #[test]
    fn a_design_refuses_a_center_outside_the_soft_limits() {
        let mut c = config();
        c.joints[1].q_hi = CENTER[1] + 0.05;
        let e = design(&mut ChaCha8Rng::seed_from_u64(0), &c, &options()).unwrap_err();
        assert!(e.contains("j2"), "{e}");
        let few = ExciteOptions {
            harmonics: 1,
            ..options()
        };
        assert!(design(&mut ChaCha8Rng::seed_from_u64(0), &config(), &few).is_err());
    }

    #[test]
    fn a_static_pose_is_one_row_of_a_held_out_excitation_held_at_rest() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let trajs = design(&mut rng, &config(), &options()).unwrap();
        let poses = static_poses(&mut rng, &trajs[1..], 5, STATIC_S);
        assert_eq!(poses.len(), 5);
        for (k, p) in poses.iter().enumerate() {
            assert_eq!(p.q.len(), 601);
            assert!((p.t[600] - 3.0).abs() < 1e-12);
            assert!(p.q.iter().all(|r| *r == p.q[0]));
            assert!(trajs[1 + k % 2].traj.q.contains(&p.q[0]));
        }
    }

    #[test]
    fn runs_are_cut_by_their_time_under_torque() {
        let files: Vec<(String, f64)> = (0..8).map(|k| (format!("exc_{k:02}.npz"), 20.0)).collect();
        let sizes = |run_s| {
            let runs = cut_runs(&files, run_s);
            runs.iter().map(Vec::len).collect::<Vec<_>>()
        };
        assert_eq!(sizes(None), [8]);
        // 100 s: two 5 s holds and three files of 20 s with their 8 s walks.
        assert_eq!(sizes(Some(100.0)), [3, 3, 2]);
        assert_eq!(sizes(Some(1.0)), [1; 8]);
        assert_eq!(plan_names(PLAN_FIT, 1), ["plan_fit.json"]);
        assert_eq!(
            plan_names(PLAN_FIT, 2),
            ["plan_fit_0.json", "plan_fit_1.json"]
        );
    }

    #[test]
    fn floats_read_a_fixed_count_of_numbers() {
        assert_eq!(floats::<3>("1, -2,0.5").unwrap(), [1.0, -2.0, 0.5]);
        assert!(floats::<3>("1,2").is_err() && floats::<2>("1,x").is_err());
    }
}
