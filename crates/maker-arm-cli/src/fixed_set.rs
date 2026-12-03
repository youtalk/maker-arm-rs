//! `maker-arm-cli fixed-set`: the two plans every A/B of the controller runs. The code is the port
//! of the lab's `scripts/real_fixed_set.py`, constant for constant. It has no random part.
//!
//! Plan A holds the work pose, then moves J1, J2 and J3 out and back and asks for two pushes.
//! Plan B holds a short time, then sweeps every joint slowly at three speeds. Every file passes
//! `check_traj` and `check_ceilings` before the first byte is written.

use crate::files::profile_from_json;
use crate::plan::{
    check_ceilings, check_traj, min_jerk, write_traj, Traj, DT, MAX_ACCELERATION, MAX_VELOCITY,
    TRAJ_MARGIN_RAD,
};
use maker_arm::ArmConfig;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// s, the hold of plan A (`HOLD_S`).
const HOLD_S: f64 = 60.0;
/// s, the pose held by `settle.npz` (`SETTLE_S`).
const SETTLE_S: f64 = 1.0;
/// How many times plan A repeats its three transports (`REPS`).
const REPS: usize = 2;
/// (joint index, sign of the move out): J1, J2 and J3 (`TRANSPORTS`).
const TRANSPORTS: [(usize, f64); 3] = [(0, 1.0), (1, -1.0), (2, 1.0)];
/// rad, s, s: the size, the duration and the stop hold of a transport (`TRANSPORT_*`, `STOP_S`).
const TRANSPORT_RAD: f64 = 0.3;
const TRANSPORT_S: f64 = 0.8;
const STOP_S: f64 = 3.0;
/// rad, s: the sweep width and the velocity ramp at each end of a leg (`SWEEP_RAD`, `RAMP_S`).
const SWEEP_RAD: f64 = 0.2;
const RAMP_S: f64 = 0.25;
/// rad/s, the three sweep speeds (`SWEEP_SPEEDS`).
const SWEEP_SPEEDS: [f64; 3] = [0.05, 0.15, 0.25];
/// s: the hold of plan B, and the gap after each sweep (`SWEEP_HOLD_S`, `GAP_S`).
const SWEEP_HOLD_S: f64 = 10.0;
const GAP_S: f64 = 1.0;
/// The jaw opening of every file, as a fraction of its travel (`dynamics_model.JAW_FRACTION`).
const JAW_FRACTION: f64 = 0.5;
const PROMPTS: [(&str, &str); 2] = [
    ("push_free", "Do not touch the arm for 10 s. Then type ok."),
    (
        "push_5n",
        "Push the tip down with the scale to 5 N and hold 5 s. Type the reading in N.",
    ),
];

#[derive(Debug)]
pub struct Options {
    pub profile: PathBuf,
    pub pose: [f64; 6],
    pub out_dir: PathBuf,
}

/// The two plans (file name, JSON segments) and the trajectory files (file name, rows).
type Set = (Vec<(&'static str, Vec<Value>)>, Vec<(String, Traj)>);

/// Parses `Q1,..,Q6`: six finite joint angles in rad.
pub fn parse_pose(text: &str) -> Result<[f64; 6], String> {
    let bad = || format!("--pose: {text:?} is not six numbers \"q1,..,q6\"");
    let v: Vec<f64> = text
        .split(',')
        .map(|s| s.trim().parse::<f64>().ok().filter(|x| x.is_finite()))
        .collect::<Option<_>>()
        .ok_or_else(bad)?;
    v.try_into().map_err(|_| bad())
}

/// The port of `sweep_offsets`: the offset per tick of a leg sequence 0 -> +SWEEP_RAD ->
/// -SWEEP_RAD -> 0 at `speed`, the velocity ramped by half a cosine over `RAMP_S` at each end.
fn sweep_offsets(speed: f64) -> Vec<f64> {
    let mut v = Vec::new();
    for (sign, dist) in [(1.0, SWEEP_RAD), (-1.0, 2.0 * SWEEP_RAD), (1.0, SWEEP_RAD)] {
        let ramp = (RAMP_S / DT).round_ties_even() as usize;
        let cruise = ((dist / speed - RAMP_S) / DT).round_ties_even() as usize;
        let up: Vec<f64> = (0..ramp)
            .map(|k| 0.5 - 0.5 * (std::f64::consts::PI * (k as f64 + 0.5) / ramp as f64).cos())
            .collect();
        let leg: Vec<f64> = up
            .iter()
            .copied()
            .chain(std::iter::repeat_n(1.0, cruise))
            .chain(up.iter().rev().copied())
            .collect();
        let scale = sign * dist / (leg.iter().sum::<f64>() * DT);
        v.extend(leg.iter().map(|x| scale * x));
    }
    let mut x = 0.0;
    std::iter::once(0.0)
        .chain(v.iter().map(|d| {
            x += d;
            x * DT
        }))
        .collect()
}

/// The port of the plan building in `run`: both plans and every trajectory file about `pose`.
/// `grip` fills the grip column of every file.
fn build(pose: &[f64; 6], grip: f64) -> Set {
    let mut files: Vec<(String, Traj)> = Vec::new();
    let mut move_joint = |name: String, joint: usize, offsets: Vec<f64>| -> Value {
        let n = offsets.len();
        let q = offsets
            .iter()
            .map(|o| {
                let mut row = *pose;
                row[joint] += o;
                row
            })
            .collect();
        let t = (0..n).map(|i| i as f64 * DT).collect();
        files.push((
            name.clone(),
            Traj {
                t,
                q,
                grip: vec![grip; n],
            },
        ));
        json!({ "traj": name })
    };
    let settle = move_joint(
        "settle.npz".into(),
        0,
        vec![0.0; (SETTLE_S / DT).round_ties_even() as usize + 1],
    );
    let mut a = vec![settle.clone(), json!({ "hold": HOLD_S })];
    let n = (TRANSPORT_S / DT).round_ties_even() as usize;
    let shape: Vec<f64> = (0..=n).map(|k| min_jerk(k as f64 / n as f64)).collect();
    for rep in 0..REPS {
        for (joint, sign) in TRANSPORTS {
            let far = sign * TRANSPORT_RAD;
            let out = shape.iter().map(|s| far * s).collect();
            let back = shape.iter().map(|s| far * (1.0 - s)).collect();
            let j = joint + 1;
            a.push(move_joint(format!("tr_j{j}_out_{rep}.npz"), joint, out));
            a.push(json!({ "hold": STOP_S }));
            a.push(move_joint(format!("tr_j{j}_back_{rep}.npz"), joint, back));
            a.push(json!({ "hold": STOP_S }));
        }
    }
    a.extend(
        PROMPTS
            .iter()
            .map(|(record, text)| json!({ "prompt": text, "record": record })),
    );
    let mut b = vec![settle, json!({ "hold": SWEEP_HOLD_S })];
    for joint in 0..6 {
        for speed in SWEEP_SPEEDS {
            let name = format!(
                "slow_j{}_v{:03}.npz",
                joint + 1,
                (100.0 * speed).round_ties_even() as u32
            );
            b.push(move_joint(name, joint, sweep_offsets(speed)));
            b.push(json!({ "hold": GAP_S }));
        }
    }
    (vec![("plan_a.json", a), ("plan_b.json", b)], files)
}

/// The plan time without the walks and the prompts: the holds plus the length of each trajectory.
fn seconds(segments: &[Value], files: &[(String, Traj)]) -> f64 {
    segments
        .iter()
        .map(|seg| {
            if let Some(h) = seg.get("hold").and_then(Value::as_f64) {
                return h;
            }
            let name = seg.get("traj").and_then(Value::as_str);
            name.and_then(|n| files.iter().find(|(f, _)| f == n))
                .and_then(|(_, t)| t.t.last().copied())
                .unwrap_or(0.0)
        })
        .sum()
}

/// The port of `run`: checks every file, then writes the trajectories and the two plans. Refuses
/// a directory that holds any of the files, and writes nothing when a check fails. Returns the
/// summary that the Python's success token carries.
pub fn run(o: &Options) -> Result<Value, String> {
    let at = |e: String| format!("{}: {e}", o.profile.display());
    let text = std::fs::read_to_string(&o.profile).map_err(|e| at(e.to_string()))?;
    let value: Value = serde_json::from_str(&text).map_err(|e| at(e.to_string()))?;
    let config = profile_from_json(&value, "sim").map_err(at)?;
    let (plans, files) = build(&o.pose, grip(&config));
    let taken: Vec<&str> = files
        .iter()
        .map(|(n, _)| n.as_str())
        .chain(plans.iter().map(|(n, _)| *n))
        .filter(|n| o.out_dir.join(n).exists())
        .collect();
    if !taken.is_empty() {
        return Err(format!(
            "{} already holds {taken:?}; nothing is ever overwritten",
            o.out_dir.display()
        ));
    }
    for (name, traj) in &files {
        check_traj(traj, &config, TRAJ_MARGIN_RAD)
            .and_then(|()| check_ceilings(traj, name, MAX_VELOCITY, MAX_ACCELERATION))
            .map_err(|e| format!("{name}: {e}"))?;
    }
    std::fs::create_dir_all(&o.out_dir).map_err(|e| format!("{}: {e}", o.out_dir.display()))?;
    for (name, traj) in &files {
        write_traj(&o.out_dir.join(name), traj)?;
    }
    let mut summary = serde_json::Map::new();
    for (name, segments) in &plans {
        let meta = json!({ "pose": o.pose, "profile": o.profile.display().to_string() });
        let doc = json!({ "segments": segments, "fixed_set": meta });
        write_new(
            &o.out_dir.join(name),
            &(serde_json::to_string_pretty(&doc).unwrap() + "\n"),
        )?;
        let secs = (seconds(segments, &files) * 10.0).round_ties_even() / 10.0;
        summary.insert(
            (*name).into(),
            json!({ "segments": segments.len(), "seconds": secs }),
        );
    }
    Ok(json!({ "plans": summary, "out_dir": o.out_dir.display().to_string() }))
}

/// The port of `core_profile.gripper_angle` at `JAW_FRACTION`, endpoint-exact: the jaw is closed
/// at the gripper's `q_hi` and open at its `q_lo`.
fn grip(config: &ArmConfig) -> f64 {
    let g = &config.joints[6];
    g.q_hi * (1.0 - JAW_FRACTION) + g.q_lo * JAW_FRACTION
}

fn write_new(path: &Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    let at = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = std::fs::File::create_new(path).map_err(at)?;
    f.write_all(text.as_bytes()).map_err(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WORK: [f64; 6] = [0.0, -0.95, 1.2, -0.7, -0.1, 0.0];

    fn labels(plan: &[Value]) -> Vec<&str> {
        plan.iter()
            .filter_map(|s| s["traj"].as_str())
            .collect::<Vec<_>>()
    }

    fn file<'a>(files: &'a [(String, Traj)], name: &str) -> &'a Traj {
        &files.iter().find(|(n, _)| n == name).unwrap().1
    }

    #[test]
    fn the_two_plans_hold_the_set() {
        let (plans, files) = build(&WORK, -0.8);
        let (a, b) = (&plans[0].1, &plans[1].1);
        assert_eq!(
            labels(a)[..5],
            [
                "settle.npz",
                "tr_j1_out_0.npz",
                "tr_j1_back_0.npz",
                "tr_j2_out_0.npz",
                "tr_j2_back_0.npz"
            ]
        );
        assert_eq!((labels(a).len(), a.len()), (13, 28));
        assert_eq!(a[1]["hold"], 60.0);
        assert_eq!(
            a[a.len() - 2],
            json!({"prompt": PROMPTS[0].1, "record": "push_free"})
        );
        assert_eq!(a[a.len() - 1]["record"], "push_5n");
        let b_labels = labels(b);
        assert_eq!(b_labels.len(), 19);
        assert_eq!(
            b_labels[1..4],
            ["slow_j1_v005.npz", "slow_j1_v015.npz", "slow_j1_v025.npz"]
        );
        assert_eq!((b.len(), b[1]["hold"].as_f64()), (38, Some(10.0)));
        assert_eq!(files.len(), 1 + 12 + 18);
        for (_, t) in &files {
            assert!(t.grip.iter().all(|g| *g == -0.8));
        }
    }

    #[test]
    fn a_transport_goes_out_and_comes_back_to_the_pose() {
        let (_, files) = build(&WORK, 0.0);
        let out = file(&files, "tr_j2_out_1.npz");
        let back = file(&files, "tr_j2_back_1.npz");
        assert_eq!(out.q.len(), 161);
        assert_eq!(out.q[0], WORK);
        assert_eq!(back.q[160], WORK);
        assert_eq!(out.q[160], back.q[0]);
        assert!((out.q[160][1] - out.q[0][1] + TRANSPORT_RAD).abs() < 1e-12);
        assert!(out.q.iter().all(|r| r[0] == 0.0 && r[2] == 1.2));
    }

    #[test]
    fn a_sweep_goes_out_and_back_at_the_requested_speed_from_rest_to_rest() {
        let (_, files) = build(&WORK, 0.0);
        let q = &file(&files, "slow_j4_v015.npz").q;
        let x: Vec<f64> = q.iter().map(|r| r[3] - WORK[3]).collect();
        let max = x.iter().copied().fold(f64::MIN, f64::max);
        let min = x.iter().copied().fold(f64::MAX, f64::min);
        assert!((max - 0.2).abs() < 1e-9 && (min + 0.2).abs() < 1e-9);
        assert!(x[0] == 0.0 && x[x.len() - 1].abs() < 1e-9);
        let step: Vec<f64> = x.windows(2).map(|w| (w[1] - w[0]) / DT).collect();
        let peak = step.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
        assert!((peak - 0.15).abs() < 1e-3, "{peak}");
        // Rest at both ends, and the speed changes sign twice: up, down, up.
        assert!(step[0].abs() < 1e-2 && step[step.len() - 1].abs() < 1e-2);
        assert_eq!(step.windows(2).filter(|w| w[0] * w[1] < 0.0).count(), 2);
        for (i, r) in q.iter().enumerate() {
            assert!((0..6).filter(|j| *j != 3).all(|j| r[j] == WORK[j]), "{i}");
        }
    }

    #[test]
    fn every_file_passes_the_checks_the_run_makes() {
        let c = ArmConfig::maker_arm_v1();
        let (_, files) = build(&WORK, grip(&c));
        for (name, t) in &files {
            check_traj(t, &c, TRAJ_MARGIN_RAD).unwrap();
            check_ceilings(t, name, MAX_VELOCITY, MAX_ACCELERATION).unwrap();
        }
    }

    #[test]
    fn the_pose_is_six_numbers() {
        assert_eq!(parse_pose("0,-0.95, 1.2,-0.7,-0.1,0").unwrap(), WORK);
        for bad in ["", "1,2,3", "1,2,3,4,5,6,7", "a,2,3,4,5,6", "nan,2,3,4,5,6"] {
            assert!(parse_pose(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_pose_at_a_joint_limit_writes_nothing() {
        let d = std::env::temp_dir().join(format!("fixed-set-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let profile = d.join("profile.json");
        std::fs::write(&profile, "{}").unwrap();
        let mut pose = WORK;
        pose[0] = ArmConfig::maker_arm_v1().joints[0].q_hi - 0.2;
        let out_dir = d.join("set");
        let e = run(&Options {
            profile,
            pose,
            out_dir: out_dir.clone(),
        })
        .unwrap_err();
        assert!(e.contains("tr_j1_out_0.npz"), "{e}");
        assert!(!out_dir.exists());
        std::fs::remove_dir_all(d).unwrap();
    }
}
