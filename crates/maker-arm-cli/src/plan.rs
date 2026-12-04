//! The plan of a run and its trajectory files. The code is the port of the lab's
//! `real/session.py` (`check_traj`, `load_traj`, `load_plan`, `approach_rows`),
//! `core/trajectory.py` (`min_jerk`) and `real/daemon_run.py` (`check_ros_limits`, `goal_rows`).
//!
//! A plan is a JSON list of segments: `{"hold": seconds}`, `{"traj": "file.npz"}` and
//! `{"prompt": "text", "record": "label"}`. A trajectory file holds `t`, `q` and `grip` at 200 Hz.

use crate::sweep::gradient;
use maker_arm::{ArmConfig, JointConfig};
use npyz::{NpyFile, WriteOptions, WriterBuilder};
use serde_json::Value;
use std::collections::HashSet;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

/// The SDK loop's rate and a trajectory file's (`CONTROL_HZ`).
pub const CONTROL_HZ: f64 = 200.0;
pub const DT: f64 = 1.0 / CONTROL_HZ;
/// The client sends one row every 10 ms: every second row of a trajectory (`SEND_HZ` 100).
pub const SEND_EVERY: usize = 2;
/// rad/s, the mean speed of the client's walk to a first row (`daemon_run.APPROACH_SPEED_RAD_S`).
pub const APPROACH_SPEED_RAD_S: f64 = 0.16;
/// s, the shortest walk (`APPROACH_MIN_S`).
pub const APPROACH_MIN_S: f64 = 1.0;
/// rad: closer than this to row 0, there is no walk (`daemon_run.AT_START_RAD`).
pub const AT_START_RAD: f64 = 0.01;
/// rad: a trajectory stays this far inside every joint's soft limits (`TRAJ_MARGIN_RAD`).
pub const TRAJ_MARGIN_RAD: f64 = 0.1;
/// rad: a value this far past the margin still passes. A pose printed with 7 decimals, as the
/// SRDF `home` is, can land up to 5e-8 rad past it.
const ROUNDING_RAD: f64 = 1e-6;

/// The range of `joint` that stays `margin_rad` inside its soft limits, less the rounding.
pub fn inside(joint: &JointConfig, margin_rad: f64) -> (f64, f64) {
    (
        joint.q_lo + margin_rad - ROUNDING_RAD,
        joint.q_hi - margin_rad + ROUNDING_RAD,
    )
}
/// rad/s, the ROS joint limit (`daemon_run.MAX_VELOCITY`).
pub const MAX_VELOCITY: f64 = 2.0;
/// rad/s^2, the ROS joint limit (`daemon_run.MAX_ACCELERATION`).
pub const MAX_ACCELERATION: f64 = 4.0;
/// max s'(t) of `min_jerk`: the peak speed is this times the mean speed.
const MIN_JERK_PEAK_VELOCITY: f64 = 1.875;
const SEGMENT_KINDS: [&str; 3] = ["hold", "traj", "prompt"];

/// One trajectory file: `t` (N), `q` (N, 6) and `grip` (N) at 200 Hz from 0.
#[derive(Debug, Clone, PartialEq)]
pub struct Traj {
    pub t: Vec<f64>,
    pub q: Vec<[f64; 6]>,
    pub grip: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Segment {
    Hold { seconds: f64 },
    Traj { label: String, traj: Traj },
    Prompt { text: String, record: String },
}

/// One array of an `.npz` file: its shape and its values. An `.npz` file is a zip archive with
/// one `NAME.npy` entry per array.
fn array(zip: &mut ZipArchive<File>, name: &str) -> Result<(Vec<u64>, Vec<f64>), String> {
    let entry = zip
        .by_name(&format!("{name}.npy"))
        .map_err(|_| format!("no array {name}"))?;
    let npy = NpyFile::new(entry).map_err(|e| format!("{name}: {e}"))?;
    let shape = npy.shape().to_vec();
    let data = npy.into_vec::<f64>().map_err(|e| format!("{name}: {e}"))?;
    Ok((shape, data))
}

/// The port of `session.load_traj`: reads a `.npz` file with the float64 arrays `t`, `q` and
/// `grip`, as numpy's `savez` writes them: stored, not compressed. It checks the array shapes
/// only; `check_traj` does the rest.
pub fn read_traj(path: &Path) -> Result<Traj, String> {
    let at = |e: String| format!("{}: {e}", path.display());
    let file = File::open(path).map_err(|e| at(e.to_string()))?;
    let mut npz = ZipArchive::new(file).map_err(|e| at(e.to_string()))?;
    let (ts, t) = array(&mut npz, "t").map_err(at)?;
    let (qs, q) = array(&mut npz, "q").map_err(at)?;
    let (gs, grip) = array(&mut npz, "grip").map_err(at)?;
    if ts.len() != 1 || gs.len() != 1 || qs.len() != 2 || qs[1] != 6 {
        return Err(at(format!(
            "a trajectory needs t (N,), q (N, 6) and grip (N,), got {ts:?}, {qs:?}, {gs:?}"
        )));
    }
    let q = q
        .chunks_exact(6)
        .map(|r| <[f64; 6]>::try_from(r).expect("six values"))
        .collect();
    Ok(Traj { t, q, grip })
}

/// Writes the file so that numpy's `load` and `read_traj` read it. Refuses a path that exists.
pub fn write_traj(path: &Path, traj: &Traj) -> Result<(), String> {
    let at = |e: String| format!("{}: {e}", path.display());
    if path.exists() {
        return Err(at("exists".into()));
    }
    let n = traj.t.len() as u64;
    let file = File::create_new(path).map_err(|e| at(e.to_string()))?;
    let mut npz = ZipWriter::new(file);
    // numpy's `savez` stores the arrays with no compression.
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let mut put = |name: &str, shape: &[u64], values: &[f64]| -> Result<(), String> {
        let mut npy = Vec::new();
        WriteOptions::new()
            .default_dtype()
            .shape(shape)
            .writer(&mut npy)
            .begin_nd()
            .and_then(|mut w| w.extend(values.iter().copied()).and_then(|()| w.finish()))
            .map_err(|e| at(format!("{name}: {e}")))?;
        npz.start_file(format!("{name}.npy"), stored)
            .map_err(|e| at(format!("{name}: {e}")))?;
        npz.write_all(&npy).map_err(|e| at(format!("{name}: {e}")))
    };
    put("t", &[n], &traj.t)?;
    put("q", &[n, 6], traj.q.as_flattened())?;
    put("grip", &[n], &traj.grip)?;
    npz.finish().map_err(|e| at(e.to_string()))?;
    Ok(())
}

/// The port of `session.check_traj`: shape, finite values, 200 Hz from 0, every joint and the
/// grip inside `[q_lo + margin, q_hi - margin]`, no step faster than the profile's velocity cap.
/// The grip column is checked against joint 7 of the profile. A message names the joint and
/// the time.
pub fn check_traj(traj: &Traj, config: &ArmConfig, margin_rad: f64) -> Result<(), String> {
    let n = traj.t.len();
    if n == 0 || traj.q.len() != n || traj.grip.len() != n {
        return Err(format!(
            "a trajectory needs t (N,), q (N, 6) and grip (N,), got ({n},), ({}, 6), ({},)",
            traj.q.len(),
            traj.grip.len()
        ));
    }
    let rows: Vec<[f64; 7]> = traj
        .q
        .iter()
        .zip(&traj.grip)
        .map(|(q, &g)| [q[0], q[1], q[2], q[3], q[4], q[5], g])
        .collect();
    if !(traj.t.iter().all(|x| x.is_finite()) && rows.iter().flatten().all(|x| x.is_finite())) {
        return Err("a trajectory must be finite".into());
    }
    if !traj
        .t
        .iter()
        .enumerate()
        .all(|(i, t)| (t - i as f64 * DT).abs() <= 1e-6)
    {
        return Err(format!("t must run at {CONTROL_HZ:.0} Hz from 0"));
    }
    for (j, joint) in config.joints.iter().enumerate() {
        let (lo, hi) = inside(joint, margin_rad);
        if let Some(k) = rows.iter().position(|r| r[j] < lo || r[j] > hi) {
            return Err(format!(
                "{} at t = {:.3} s is {:.4} rad, outside [{lo:.4}, {hi:.4}] (the soft limits \
                 less {margin_rad} rad)",
                joint.name, traj.t[k], rows[k][j]
            ));
        }
    }
    let vmax = config.max_velocity;
    for (j, joint) in config.joints.iter().enumerate() {
        let fast = rows
            .windows(2)
            .map(|w| (w[1][j] - w[0][j]).abs() / DT)
            .enumerate()
            .find(|(_, s)| *s > vmax);
        if let Some((k, s)) = fast {
            return Err(format!(
                "{} at t = {:.3} s moves at {s:.3} rad/s, past the profile's max_velocity \
                 {vmax:?} rad/s",
                joint.name, traj.t[k]
            ));
        }
    }
    Ok(())
}

/// The port of `daemon_run.check_ros_limits` with the two ceilings as arguments: the peak
/// velocity and acceleration of the six joints, by `numpy.gradient` over `t`. `name` leads the
/// message.
pub fn check_ceilings(traj: &Traj, name: &str, v_max: f64, a_max: f64) -> Result<(), String> {
    if traj.t.len() < 2 || traj.q.len() != traj.t.len() {
        return Err(format!("{name}: needs at least two rows of t and q"));
    }
    let (mut vp, mut ap) = (0.0_f64, 0.0_f64);
    for j in 0..6 {
        let col: Vec<f64> = traj.q.iter().map(|r| r[j]).collect();
        let v = gradient(&col, &traj.t);
        let a = gradient(&v, &traj.t);
        vp = v.iter().fold(vp, |m, x| m.max(x.abs()));
        ap = a.iter().fold(ap, |m, x| m.max(x.abs()));
    }
    if vp > v_max || ap > a_max {
        return Err(format!(
            "{name}: peak {vp:.2} rad/s and {ap:.2} rad/s^2, over {v_max:?} rad/s or \
             {a_max:?} rad/s^2"
        ));
    }
    Ok(())
}

/// The port of `session.load_plan`: the plan file as checked segments. Trajectory files are
/// named relative to the plan's directory. Every error names the segment. It does not call
/// `check_ceilings`: the client does.
pub fn load_plan(path: &Path, config: &ArmConfig) -> Result<Vec<Segment>, String> {
    let at = |e: String| format!("{}: {e}", path.display());
    let bytes = std::fs::read(path).map_err(|e| at(e.to_string()))?;
    let data: Value = serde_json::from_slice(&bytes).map_err(|e| at(e.to_string()))?;
    let raw = match &data {
        Value::Object(o) => o.get("segments"),
        other => Some(other),
    };
    let raw = match raw.and_then(Value::as_array) {
        Some(a) if !a.is_empty() => a,
        _ => return Err("a plan is a non-empty list of segments, or {'segments': [...]}".into()),
    };
    let peak = MIN_JERK_PEAK_VELOCITY * APPROACH_SPEED_RAD_S;
    if peak > config.max_velocity {
        return Err(format!(
            "the approach peaks at {peak:.3} rad/s, past max_velocity {:?}",
            config.max_velocity
        ));
    }
    let dir = path.parent().unwrap_or(Path::new(""));
    let mut segments = Vec::new();
    let mut labels = HashSet::new();
    for (i, seg) in raw.iter().enumerate() {
        let kinds: Vec<&str> = SEGMENT_KINDS
            .into_iter()
            .filter(|k| seg.get(k).is_some())
            .collect();
        let extra = seg.as_object().is_some_and(|o| {
            o.keys()
                .any(|k| k != "record" && !SEGMENT_KINDS.contains(&k.as_str()))
        });
        if kinds.len() != 1 || extra || (seg.get("record").is_some() && kinds != ["prompt"]) {
            return Err(format!(
                "segment {i}: expected one of {SEGMENT_KINDS:?}, got {seg}"
            ));
        }
        let kind = kinds[0];
        let one = || -> Result<Segment, String> {
            let v = &seg[kind];
            match kind {
                "hold" => match v {
                    Value::Number(n) => match n.as_f64() {
                        Some(s) if s.is_finite() && s > 0.0 => Ok(Segment::Hold { seconds: s }),
                        _ => Err(format!("hold needs positive seconds, got {v}")),
                    },
                    _ => Err(format!("hold needs seconds, got {v}")),
                },
                "traj" => {
                    let label = v.as_str().map_or_else(|| v.to_string(), str::to_string);
                    let traj = read_traj(&dir.join(&label))?;
                    check_traj(&traj, config, TRAJ_MARGIN_RAD)?;
                    Ok(Segment::Traj { label, traj })
                }
                _ => {
                    let record = match seg.get("record").and_then(Value::as_str) {
                        Some(r) if !r.is_empty() && !labels.contains(r) => r.to_string(),
                        _ => {
                            return Err(format!(
                                "a prompt needs a new, non-empty record label, got {}",
                                seg.get("record").unwrap_or(&Value::Null)
                            ))
                        }
                    };
                    let text = v.as_str().map_or_else(|| v.to_string(), str::to_string);
                    Ok(Segment::Prompt { text, record })
                }
            }
        };
        let segment = one().map_err(|e| format!("segment {i} ({kind}): {e}"))?;
        if let Segment::Prompt { record, .. } = &segment {
            labels.insert(record.clone());
        }
        segments.push(segment);
    }
    Ok(segments)
}

/// `core.trajectory.min_jerk`: the fraction of a leg covered at normalised time `s`, clamped to
/// [0, 1].
pub fn min_jerk(s: f64) -> f64 {
    let s = s.clamp(0.0, 1.0);
    s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
}

/// The port of `session.approach_rows` for six joints: the minimum-jerk walk from `start` up to
/// the row before `goal`, one row per 200 Hz tick. The largest joint motion moves at mean
/// `speed`, and the walk lasts at least `APPROACH_MIN_S`. Empty when the two agree.
pub fn approach_rows(start: &[f64; 6], goal: &[f64; 6], speed: f64) -> Vec<[f64; 6]> {
    let length = start
        .iter()
        .zip(goal)
        .fold(0.0_f64, |m, (a, b)| m.max((b - a).abs()));
    if length < 1e-9 {
        return Vec::new();
    }
    let n = ((length / speed).max(APPROACH_MIN_S) * CONTROL_HZ).ceil() as usize;
    (0..n)
        .map(|k| {
            let s = min_jerk(k as f64 / n as f64);
            std::array::from_fn(|j| start[j] + (goal[j] - start[j]) * s)
        })
        .collect()
}

/// The indices of the rows a client sends for `n` rows: every `SEND_EVERY`-th and always the
/// last (`goal_rows`). The time of a sent row is its index times `DT`.
pub fn send_index(n: usize) -> Vec<usize> {
    let mut index: Vec<usize> = (0..n).step_by(SEND_EVERY).collect();
    if n > 0 && index.last() != Some(&(n - 1)) {
        index.push(n - 1);
    }
    index
}

/// The rows a client sends for a trajectory: the port of `daemon_run.goal_rows`' choice of rows.
pub fn send_rows(q: &[[f64; 6]]) -> Vec<[f64; 6]> {
    send_index(q.len()).into_iter().map(|i| q[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    fn scratch() -> PathBuf {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("map-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn mid(c: &ArmConfig) -> [f64; 7] {
        std::array::from_fn(|j| 0.5 * (c.joints[j].q_lo + c.joints[j].q_hi))
    }

    fn six(m: &[f64; 7]) -> [f64; 6] {
        std::array::from_fn(|j| m[j])
    }

    /// `n` rows at the middle of every joint.
    fn flat(c: &ArmConfig, n: usize) -> Traj {
        let m = mid(c);
        Traj {
            t: (0..n).map(|i| i as f64 * DT).collect(),
            q: vec![six(&m); n],
            grip: vec![m[6]; n],
        }
    }

    fn err(r: Result<(), String>) -> String {
        r.unwrap_err()
    }

    #[test]
    fn check_traj_passes_a_slow_motion_inside_the_limits() {
        let c = ArmConfig::maker_arm_v1();
        let mut t = flat(&c, 400);
        for (i, q) in t.q.iter_mut().enumerate() {
            q[2] += 0.3 * i as f64 / 399.0;
        }
        check_traj(&t, &c, TRAJ_MARGIN_RAD).unwrap();
    }

    #[test]
    fn check_traj_names_the_joint_and_the_time_past_a_soft_limit() {
        let c = ArmConfig::maker_arm_v1();
        let mut t = flat(&c, 400);
        for q in &mut t.q[300..] {
            q[1] = c.joints[1].q_hi - 0.05;
        }
        let e = err(check_traj(&t, &c, TRAJ_MARGIN_RAD));
        assert!(e.starts_with("j2 at t = 1.500 s"), "{e}");
    }

    #[test]
    fn check_traj_passes_a_value_printed_on_the_edge_of_the_margin() {
        // The SRDF `home` prints j2 with 7 decimals, 3.6e-8 rad past the edge.
        let c = ArmConfig::maker_arm_v1();
        let mut t = flat(&c, 10);
        for q in &mut t.q {
            q[1] = c.joints[1].q_hi - TRAJ_MARGIN_RAD + 4e-8;
        }
        check_traj(&t, &c, TRAJ_MARGIN_RAD).unwrap();
        for q in &mut t.q {
            q[1] += 1e-5;
        }
        assert!(err(check_traj(&t, &c, TRAJ_MARGIN_RAD)).starts_with("j2 at t = 0.000 s"));
    }

    #[test]
    fn check_traj_names_the_joint_and_the_time_past_the_velocity_cap() {
        let c = ArmConfig::maker_arm_v1();
        let mut t = flat(&c, 400);
        for q in &mut t.q[200..] {
            q[3] += 0.05;
        }
        let e = err(check_traj(&t, &c, TRAJ_MARGIN_RAD));
        assert!(
            e.starts_with("j4 at t = 0.995 s moves at 10.000 rad/s"),
            "{e}"
        );
    }

    #[test]
    fn check_traj_checks_the_gripper_column_too() {
        let c = ArmConfig::maker_arm_v1();
        let mut t = flat(&c, 10);
        t.grip = vec![c.joints[6].q_lo; 10];
        let e = err(check_traj(&t, &c, TRAJ_MARGIN_RAD));
        assert!(e.starts_with("gripper at t = 0.000 s"), "{e}");
    }

    #[test]
    fn check_traj_refuses_a_time_column_off_the_grid_and_a_bad_shape() {
        let c = ArmConfig::maker_arm_v1();
        let mut t = flat(&c, 10);
        t.t.iter_mut().for_each(|x| *x += 0.1);
        assert!(err(check_traj(&t, &c, TRAJ_MARGIN_RAD)).contains("200 Hz"));
        let mut t = flat(&c, 10);
        t.grip.pop();
        assert!(err(check_traj(&t, &c, TRAJ_MARGIN_RAD)).contains("grip (N,)"));
        let empty = flat(&c, 0);
        assert!(err(check_traj(&empty, &c, TRAJ_MARGIN_RAD)).contains("t (N,)"));
        let mut t = flat(&c, 10);
        t.q[4][2] = f64::NAN;
        assert!(err(check_traj(&t, &c, TRAJ_MARGIN_RAD)).contains("finite"));
    }

    #[test]
    fn the_approach_is_a_minimum_jerk_walk_at_the_approach_speed() {
        let c = ArmConfig::maker_arm_v1();
        let start = six(&mid(&c));
        let mut goal = start;
        goal[0] += 0.6;
        let rows = approach_rows(&start, &goal, APPROACH_SPEED_RAD_S);
        assert_eq!(rows.len(), 750);
        assert_eq!(rows[0], start);
        assert!(rows.last().unwrap()[0] < goal[0]);
        let peak = rows
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).abs() * CONTROL_HZ)
            .fold(0.0, f64::max);
        assert!(
            (peak / (1.875 * APPROACH_SPEED_RAD_S) - 1.0).abs() < 0.02,
            "{peak}"
        );
        assert!(approach_rows(&start, &start, APPROACH_SPEED_RAD_S).is_empty());
        goal[0] = start[0] + 0.001;
        let short = approach_rows(&start, &goal, APPROACH_SPEED_RAD_S);
        assert_eq!(short.len(), (APPROACH_MIN_S * CONTROL_HZ) as usize);
    }

    #[test]
    fn min_jerk_runs_from_zero_to_one() {
        assert_eq!(min_jerk(0.0), 0.0);
        assert_eq!(min_jerk(0.5), 0.5);
        assert_eq!(min_jerk(1.0), 1.0);
        assert_eq!((min_jerk(-1.0), min_jerk(2.0)), (0.0, 1.0));
    }

    #[test]
    fn send_rows_keep_every_second_row_and_the_last() {
        let q: Vec<[f64; 6]> = (0..8).map(|i| [f64::from(i); 6]).collect();
        let firsts = |n: usize| send_rows(&q[..n]).iter().map(|r| r[0]).collect::<Vec<_>>();
        assert_eq!(firsts(8), [0.0, 2.0, 4.0, 6.0, 7.0]);
        assert_eq!(firsts(7), [0.0, 2.0, 4.0, 6.0]);
        assert_eq!(firsts(1), [0.0]);
        assert!(send_rows(&[]).is_empty());
        assert_eq!(send_index(8), [0, 2, 4, 6, 7]);
    }

    #[test]
    fn check_ceilings_names_the_file_and_the_peaks() {
        let c = ArmConfig::maker_arm_v1();
        let ramp = |rate: f64| {
            let mut t = flat(&c, 201);
            for (i, q) in t.q.iter_mut().enumerate() {
                *q = [rate * i as f64 * DT; 6];
            }
            t
        };
        let e = err(check_ceilings(
            &ramp(2.5),
            "x.npz",
            MAX_VELOCITY,
            MAX_ACCELERATION,
        ));
        assert!(e.starts_with("x.npz: peak 2.50 rad/s"), "{e}");
        check_ceilings(&ramp(1.9), "", MAX_VELOCITY, MAX_ACCELERATION).unwrap();
        assert!(check_ceilings(&flat(&c, 1), "", 2.0, 4.0).is_err());
    }

    #[test]
    fn a_traj_file_round_trips_and_an_existing_path_is_refused() {
        let c = ArmConfig::maker_arm_v1();
        let mut t = flat(&c, 50);
        t.q[7][3] += 0.123_456_789_012_345_6;
        let d = scratch();
        let p = d.join("a.npz");
        write_traj(&p, &t).unwrap();
        assert_eq!(read_traj(&p).unwrap(), t);
        assert!(write_traj(&p, &t).unwrap_err().contains("exists"));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn read_traj_reads_a_file_from_numpy() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/settle.npz");
        let t = read_traj(&p).unwrap();
        assert_eq!((t.t.len(), t.q.len(), t.grip.len()), (201, 201, 201));
        assert_eq!(t.t[1], 0.005);
        assert_eq!(t.q[0], FIRST);
        assert_eq!(t.q[200], LAST);
    }

    #[test]
    fn read_traj_names_a_missing_file_and_a_missing_array() {
        let d = scratch();
        let e = read_traj(&d.join("none.npz")).unwrap_err();
        assert!(e.contains("none.npz"), "{e}");
        std::fs::remove_dir_all(d).unwrap();
    }

    fn plan(d: &Path, text: &str) -> PathBuf {
        let p = d.join("plan.json");
        std::fs::write(&p, text).unwrap();
        p
    }

    fn load(text: &str) -> Result<Vec<Segment>, String> {
        let c = ArmConfig::maker_arm_v1();
        let d = scratch();
        write_traj(&d.join("ok.npz"), &flat(&c, 20)).unwrap();
        let mut fast = flat(&c, 20);
        fast.q[5][0] += 0.5;
        write_traj(&d.join("fast.npz"), &fast).unwrap();
        let r = load_plan(&plan(&d, text), &c);
        std::fs::remove_dir_all(d).unwrap();
        r
    }

    #[test]
    fn a_plan_loads_into_checked_segments() {
        let s = load(
            r#"{"segments": [{"hold": 1}, {"traj": "ok.npz"},
                {"prompt": "ready?", "record": "r1"}, {"hold": 0.5}]}"#,
        )
        .unwrap();
        assert_eq!(s.len(), 4);
        assert_eq!(s[0], Segment::Hold { seconds: 1.0 });
        assert!(
            matches!(&s[1], Segment::Traj { label, traj } if label == "ok.npz" && traj.t.len() == 20)
        );
        assert_eq!(
            s[2],
            Segment::Prompt {
                text: "ready?".into(),
                record: "r1".into()
            }
        );
        assert_eq!(load(r#"[{"hold": 2.0}]"#).unwrap().len(), 1);
    }

    #[test]
    fn the_plan_loader_refuses_what_the_run_would_refuse() {
        let cases = [
            ("[]", "non-empty list"),
            (r#"{"segments": []}"#, "non-empty list"),
            (r#"{"other": 1}"#, "non-empty list"),
            ("5", "non-empty list"),
            (
                r#"[{"hold": 1.0}, {"wait": 2.0}]"#,
                "segment 1: expected one of",
            ),
            (
                r#"[{"hold": 1.0, "traj": "ok.npz"}]"#,
                "segment 0: expected one of",
            ),
            (
                r#"[{"hold": 1.0, "record": "r"}]"#,
                "segment 0: expected one of",
            ),
            (
                r#"[{"hold": 1.0, "extra": 1}]"#,
                "segment 0: expected one of",
            ),
            ("[5]", "segment 0: expected one of"),
            (
                r#"[{"hold": true}]"#,
                "segment 0 (hold): hold needs seconds, got true",
            ),
            (r#"[{"hold": "2"}]"#, "segment 0 (hold): hold needs seconds"),
            (
                r#"[{"hold": 0}]"#,
                "segment 0 (hold): hold needs positive seconds",
            ),
            (
                r#"[{"hold": -1.5}]"#,
                "segment 0 (hold): hold needs positive seconds",
            ),
            (
                r#"[{"prompt": "go"}]"#,
                "segment 0 (prompt): a prompt needs a new, non-empty",
            ),
            (
                r#"[{"prompt": "go", "record": ""}]"#,
                "segment 0 (prompt): a prompt needs a new, non-empty",
            ),
            (
                r#"[{"prompt": "a", "record": "r"}, {"prompt": "b", "record": "r"}]"#,
                "segment 1 (prompt): a prompt needs a new, non-empty",
            ),
            (r#"[{"traj": "none.npz"}]"#, "segment 0 (traj): "),
            (
                r#"[{"hold": 1}, {"traj": "fast.npz"}]"#,
                "segment 1 (traj): ",
            ),
        ];
        for (text, want) in cases {
            let e = load(text).unwrap_err();
            assert!(e.contains(want), "{text}: {e}");
        }
        let e = load(r#"[{"traj": "fast.npz"}]"#).unwrap_err();
        assert!(e.contains("j1 at t = 0.020 s moves at"), "{e}");
    }

    #[test]
    fn the_plan_loader_refuses_an_approach_past_the_velocity_cap() {
        let mut c = ArmConfig::maker_arm_v1();
        c.max_velocity = 0.25;
        let d = scratch();
        let e = load_plan(&plan(&d, r#"[{"hold": 1}]"#), &c).unwrap_err();
        assert!(
            e.contains("the approach peaks at 0.300 rad/s, past max_velocity 0.25"),
            "{e}"
        );
        std::fs::remove_dir_all(d).unwrap();
    }

    // The first and last row of `q` in tests/fixtures/settle.npz, printed by numpy.
    const FIRST: [f64; 6] = [0.0, -0.95, 1.2, -0.7, -0.1, 0.0];
    const LAST: [f64; 6] = [0.0, -0.95, 1.2, -0.7, -0.1, 0.0];
}
