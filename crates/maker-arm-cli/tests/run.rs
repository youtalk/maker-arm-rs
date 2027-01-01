//! `maker-arm-cli run` against `serve --interface sim`: a plan plays into marks that `runlog`
//! joins to the daemon's telemetry, a refusal moves nothing, and every run that activated ends
//! with a Deactivate, so a second run on the same daemon works.

// This file uses part of the helpers.
#[allow(dead_code)]
mod common;

use common::{scratch_dir, Daemon, BIN};
use maker_arm_cli::files::profile_from_json;
use maker_arm_cli::plan::{self, Traj};
use maker_arm_cli::runlog;
use maker_arm_cli::wire::Role;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const PROFILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/sim_profile.json"
);
/// Only a guard against a hang: no test waits this long when it passes.
const LONG: Duration = Duration::from_secs(30);

type Row6 = [f64; 6];

/// A persistent sim daemon with the profile and telemetry, in its own scratch directory.
struct Rig {
    d: Daemon,
    dir: PathBuf,
    /// The middle of every joint: the sim arm's start pose.
    mid: Row6,
    /// The middle of the gripper range, for the grip column.
    grip: f64,
}

impl Rig {
    fn start() -> Rig {
        let dir = scratch_dir();
        let tel = dir.join("run.jsonl");
        let d = Daemon::start_in(
            dir.clone(),
            &[
                "--persist",
                "--profile",
                PROFILE,
                "--telemetry",
                tel.to_str().unwrap(),
            ],
        );
        let v = serde_json::from_str(&std::fs::read_to_string(PROFILE).unwrap()).unwrap();
        let c = profile_from_json(&v, "sim").unwrap();
        let mid = |j: usize| 0.5 * (c.joints[j].q_lo + c.joints[j].q_hi);
        Rig {
            d,
            dir,
            mid: std::array::from_fn(mid),
            grip: mid(6),
        }
    }

    fn at(&self, dj: [f64; 6]) -> Row6 {
        std::array::from_fn(|j| self.mid[j] + dj[j])
    }

    /// Writes `name`: joint 1 out by `amp` and back over `seconds`, then `rest` s at `from`.
    fn traj(&self, name: &str, from: Row6, amp: f64, seconds: f64, rest: f64) {
        let n = ((seconds + rest) * plan::CONTROL_HZ).round() as usize + 1;
        let t: Vec<f64> = (0..n).map(|i| i as f64 * plan::DT).collect();
        let q = t
            .iter()
            .map(|&t| {
                let s = (t / seconds).min(1.0);
                let mut r = from;
                r[0] += amp * 0.5 * (1.0 - (std::f64::consts::TAU * s).cos());
                r
            })
            .collect();
        let traj = Traj {
            grip: vec![self.grip; n],
            t,
            q,
        };
        plan::write_traj(&self.dir.join(name), &traj).unwrap();
    }

    fn plan(&self, name: &str, segments: Value) -> PathBuf {
        let p = self.dir.join(name);
        std::fs::write(&p, json!({ "segments": segments }).to_string()).unwrap();
        p
    }

    /// Starts `run` on this daemon with `--marks NAME` in the directory.
    fn run(&self, plan: &Path, marks: &str, extra: &[&str]) -> Proc {
        let mut c = Command::new(BIN);
        c.args(["run", "--interface", "sim", "--socket"])
            .arg(&self.d.socket)
            .arg("--plan")
            .arg(plan)
            .args(["--profile", PROFILE, "--marks"])
            .arg(self.dir.join(marks))
            .args(extra);
        Proc::start(c)
    }

    fn marks(&self, name: &str) -> Value {
        serde_json::from_str(&std::fs::read_to_string(self.dir.join(name)).unwrap()).unwrap()
    }

    /// The daemon's modes so far, from the telemetry.
    fn modes(&self) -> Vec<String> {
        std::fs::read_to_string(self.dir.join("run.jsonl"))
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["k"] == "m")
            .map(|v| v["mode"].as_str().unwrap().to_string())
            .collect()
    }

    fn pose(&self) -> Row6 {
        let q = self.d.connect(Role::Monitor).poll().q;
        std::array::from_fn(|j| q[j])
    }

    /// A short plan plays to its end: the run before left the daemon free.
    fn second_run(&self, marks: &str) {
        let plan = self.plan("second.json", json!([{"hold": 0.3}]));
        let (code, out, err) = self.run(&plan, marks, &["--yes"]).finish();
        assert_eq!(code, Some(0), "{out:?} {err}");
    }
}

/// A `run` process. Its stdout lines come over a channel as they are printed.
struct Proc {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
    seen: Vec<String>,
    err: JoinHandle<String>,
}

impl Proc {
    fn start(mut c: Command) -> Proc {
        let mut child = c
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let mut err = child.stderr.take().unwrap();
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                let _ = tx.send(line);
            }
        });
        let err = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = err.read_to_string(&mut s);
            s
        });
        Proc {
            stdin: child.stdin.take(),
            child,
            lines,
            seen: Vec::new(),
            err,
        }
    }

    /// Waits for the next stdout line that starts with `prefix`.
    fn line(&mut self, prefix: &str) {
        let end = Instant::now() + LONG;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            let l = self
                .lines
                .recv_timeout(left)
                .unwrap_or_else(|_| panic!("no line {prefix:?} after {:?}", self.seen));
            let hit = l.starts_with(prefix);
            self.seen.push(l);
            if hit {
                return;
            }
        }
    }

    fn type_line(&mut self, text: &str) {
        let pipe = self.stdin.as_mut().unwrap();
        pipe.write_all(format!("{text}\n").as_bytes()).unwrap();
        pipe.flush().unwrap();
    }

    /// Ends the input, waits for the exit, and returns the code, every stdout line and stderr.
    fn finish(mut self) -> (Option<i32>, Vec<String>, String) {
        self.stdin = None;
        let end = Instant::now() + LONG;
        while self.child.try_wait().unwrap().is_none() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let status = self.child.wait().unwrap();
        self.seen.extend(self.lines.iter());
        (status.code(), self.seen, self.err.join().unwrap())
    }
}

fn kinds(marks: &Value) -> Vec<(String, String)> {
    marks["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let text = |k: &str| s[k].as_str().unwrap().to_string();
            (text("kind"), text("label"))
        })
        .collect()
}

fn close(a: &Row6, b: &Row6, tol: f64) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < tol)
}

fn deactivated(out: &[String]) -> bool {
    out.iter().any(|l| l.starts_with("deactivated"))
}

#[test]
fn a_plan_plays_into_marks_that_the_telemetry_reader_joins() {
    let rig = Rig::start();
    let from = rig.at([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]);
    rig.traj("a.npz", from, 0.03, 0.5, 0.1);
    let plan = rig.plan(
        "plan.json",
        json!([{"traj": "a.npz"}, {"hold": 0.2}, {"prompt": "push", "record": "r1"}]),
    );
    let mut p = rig.run(&plan, "run.marks.json", &[]);
    p.line("type yes");
    p.type_line("yes");
    p.line("(type the answer for 'r1'");
    p.type_line("5 N");
    let (code, out, err) = p.finish();
    assert_eq!(code, Some(0), "{out:?} {err}");
    assert!(deactivated(&out), "{out:?}");
    let last: Value = serde_json::from_str(out.last().unwrap()).unwrap();
    assert_eq!(last["segments"], 4, "{last}");
    let m = rig.marks("run.marks.json");
    assert_eq!(m["schema"], "maker-arm/marks/1");
    let want = [
        ("approach", "a.npz"),
        ("traj", "a.npz"),
        ("hold", ""),
        ("prompt", "r1"),
    ]
    .map(|(k, l)| (k.to_string(), l.to_string()));
    assert_eq!(kinds(&m), want);
    assert_eq!(m["records"], json!({"r1": "5 N"}));
    assert!(m["cut"].is_null());
    let times: Vec<(u64, u64)> = m["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let ns = |k: &str| s[k].as_u64().unwrap();
            (ns("start_unix_ns"), ns("end_unix_ns"))
        })
        .collect();
    assert!(times.iter().all(|(a, b)| a < b), "{times:?}");
    assert!(times.windows(2).all(|w| w[0].1 <= w[1].0), "{times:?}");

    // The reader joins the marks to the daemon's telemetry, the profile check included.
    let log = runlog::read(&rig.dir.join("run.jsonl")).unwrap();
    assert!(log.has_marks && !m["profile"].as_object().unwrap().is_empty());
    assert_eq!(log.segments.len(), 4);
    let traj = &log.segments[1];
    let near = |t: f64| {
        (0..log.t.len())
            .filter(|&k| log.joined[k])
            .min_by(|&a, &b| (log.t[a] - t).abs().total_cmp(&(log.t[b] - t).abs()))
            .unwrap()
    };
    // The file rests at its last row for its last 0.1 s. q_r adds the admittance offset (about
    // 2e-5 rad on the sim).
    let end = near(traj.end_t);
    assert!(close(&log.q_r[end], &from, 1e-3), "{:?}", log.q_r[end]);
    let peak = (0..log.t.len())
        .filter(|&k| log.joined[k] && log.t[k] >= traj.start_t && log.t[k] <= traj.end_t)
        .map(|k| log.q_r[k][0] - from[0])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!((peak - 0.03).abs() < 1e-3, "{peak}");
    rig.second_run("second.marks.json");
}

#[test]
fn a_refusal_moves_nothing() {
    let rig = Rig::start();
    let hold = rig.plan("hold.json", json!([{"hold": 0.1}]));

    let mut p = rig.run(&hold, "no.marks.json", &[]);
    p.line("type yes");
    p.type_line("no");
    let (code, out, err) = p.finish();
    assert_eq!(code, Some(1), "{out:?}");
    assert!(err.contains("confirm: not confirmed"), "{err}");
    assert!(!rig.dir.join("no.marks.json").exists());

    std::fs::write(rig.dir.join("kept.marks.json"), "kept").unwrap();
    let (code, _, err) = rig.run(&hold, "kept.marks.json", &["--yes"]).finish();
    assert_eq!(code, Some(1));
    assert!(err.contains("marks: ") && err.contains("exists"), "{err}");
    let kept = std::fs::read_to_string(rig.dir.join("kept.marks.json")).unwrap();
    assert_eq!(kept, "kept");

    // 0.2 rad out and back in 0.4 s: about 25 rad/s^2, over the 4 rad/s^2 ceiling.
    rig.traj("fast.npz", rig.mid, 0.2, 0.4, 0.0);
    let fast = rig.plan("fast.json", json!([{"traj": "fast.npz"}]));
    let (code, _, err) = rig.run(&fast, "fast.marks.json", &["--yes"]).finish();
    assert_eq!(code, Some(1));
    assert!(err.contains("plan: fast.npz: peak"), "{err}");

    let (code, _, err) = rig
        .run(&hold, "hot.marks.json", &["--yes", "--start-temp", "0"])
        .finish();
    assert_eq!(code, Some(1));
    assert!(err.contains("temperature: 35.0 C, limit 0.0 C"), "{err}");
    assert!(!rig.dir.join("hot.marks.json").exists());

    // `--home` 0.7 rad from the measured pose: Activate, then Deactivate, and no command.
    let home = rig.at([0.7, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let home = home.map(|x| x.to_string()).join(",");
    let (code, out, err) = rig
        .run(&hold, "home.marks.json", &["--yes", "--home", &home])
        .finish();
    assert_eq!(code, Some(1));
    assert!(err.contains("home: j1 is 0.700 rad from --home"), "{err}");
    assert!(deactivated(&out), "{out:?}");
    let m = rig.marks("home.marks.json");
    assert_eq!(
        (m["cut"]["reason"].as_str(), kinds(&m).len()),
        (Some("home"), 0)
    );

    assert!(
        rig.modes().iter().all(|m| m == "holding"),
        "{:?}",
        rig.modes()
    );
    assert!(close(&rig.pose(), &rig.mid, 1e-3));
    rig.second_run("second.marks.json");
    assert!(rig.modes().contains(&"following".to_string()));
}

#[test]
fn a_temperature_cut_still_walks_to_park() {
    let rig = Rig::start();
    let park = rig.at([0.15, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let arg = park.map(|x| x.to_string()).join(",");
    let plan = rig.plan("plan.json", json!([{"hold": 5.0}]));
    let (code, out, err) = rig
        .run(
            &plan,
            "run.marks.json",
            &["--yes", "--stop-temp", "0", "--park", &arg],
        )
        .finish();
    assert_eq!(code, Some(1), "{out:?}");
    assert!(err.contains("temperature: 35.0 C, limit 0.0 C"), "{err}");
    assert!(deactivated(&out), "{out:?}");
    let m = rig.marks("run.marks.json");
    assert_eq!(m["cut"]["reason"], "temperature");
    assert_eq!(kinds(&m), [("approach".to_string(), "park".to_string())]);
    assert!(close(&rig.pose(), &park, 0.01), "{:?}", rig.pose());
    rig.second_run("second.marks.json");
}

#[test]
fn park_ends_the_run_at_the_park_pose() {
    let rig = Rig::start();
    let park = rig.at([-0.15, 0.1, 0.0, 0.0, 0.0, 0.0]);
    let arg = park.map(|x| x.to_string()).join(",");
    let plan = rig.plan("plan.json", json!([{"hold": 0.1}]));
    let (code, out, err) = rig
        .run(&plan, "run.marks.json", &["--yes", "--park", &arg])
        .finish();
    assert_eq!(code, Some(0), "{out:?} {err}");
    let m = rig.marks("run.marks.json");
    let marks = kinds(&m);
    assert_eq!(
        marks.last(),
        Some(&("approach".to_string(), "park".to_string()))
    );
    assert!(close(&rig.pose(), &park, 0.01), "{:?}", rig.pose());
    rig.second_run("second.marks.json");
}

#[test]
fn the_jaw_goes_to_its_place_smoothly_however_short_the_plan() {
    let rig = Rig::start();
    let plan = rig.plan("plan.json", json!([{"hold": 0.1}]));
    let mut monitor = rig.d.connect(Role::Monitor);
    let from = monitor.poll().q[6];
    let to = if from > 0.02 {
        from - 0.015
    } else {
        from + 0.015
    };
    let (flag, start) = (format!("--jaw={to}"), Instant::now());
    let p = rig.run(&plan, "run.marks.json", &["--yes", &flag]);
    let mut way = vec![from];
    while (way[way.len() - 1] - to).abs() > 1e-4 && start.elapsed() < LONG {
        std::thread::sleep(Duration::from_millis(10));
        way.push(monitor.poll().q[6]);
    }
    let (code, out, err) = p.finish();
    assert_eq!(code, Some(0), "{out:?} {err}");
    // 15 mm with a peak of 40 mm/s: a poll is late by a few periods at most.
    let largest = way
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, f64::max);
    assert!(largest < 0.005, "{largest}: {way:?}");
    assert!(way.len() > 20, "{way:?}");
    rig.second_run("second.marks.json");
}

#[test]
fn the_end_of_the_input_at_a_prompt_cuts_the_run() {
    let rig = Rig::start();
    let plan = rig.plan("plan.json", json!([{"prompt": "push", "record": "r1"}]));
    let (code, out, err) = rig.run(&plan, "run.marks.json", &["--yes"]).finish();
    assert_eq!(code, Some(1), "{out:?}");
    assert!(
        err.contains("end_of_input: the input ended at prompt 'r1' (0 whole segments in"),
        "{err}"
    );
    assert!(deactivated(&out), "{out:?}");
    assert_eq!(rig.marks("run.marks.json")["cut"]["reason"], "end_of_input");
    rig.second_run("second.marks.json");
}

#[test]
fn a_signal_cuts_the_run_and_the_daemon_is_free_again() {
    let rig = Rig::start();
    let plan = rig.plan("plan.json", json!([{"hold": 5.0}]));
    let mut p = rig.run(&plan, "run.marks.json", &["--yes"]);
    p.line("segment 1/1: hold");
    let pid = p.child.id().to_string();
    assert!(Command::new("kill")
        .args(["-INT", &pid])
        .status()
        .unwrap()
        .success());
    let (code, out, err) = p.finish();
    assert_eq!(code, Some(1), "{out:?}");
    assert!(err.contains("interrupted: "), "{err}");
    assert!(deactivated(&out), "{out:?}");
    assert_eq!(rig.marks("run.marks.json")["cut"]["reason"], "interrupted");
    rig.second_run("second.marks.json");
}

#[test]
fn a_killed_daemon_cuts_the_run() {
    let mut rig = Rig::start();
    let plan = rig.plan("plan.json", json!([{"hold": 5.0}]));
    let mut p = rig.run(&plan, "run.marks.json", &["--yes"]);
    p.line("segment 1/1: hold");
    rig.d.child.kill().unwrap();
    let (code, out, err) = p.finish();
    assert_eq!(code, Some(1), "{out:?}");
    assert!(err.contains("daemon: "), "{err}");
    let m = rig.marks("run.marks.json");
    assert_eq!(m["cut"]["reason"], "daemon");
    assert_eq!(kinds(&m).len(), 0);
}
