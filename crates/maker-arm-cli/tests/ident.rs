//! `maker-arm-cli ident` and `samples` through the built binary, on tiny synthetic runs: the
//! files hold the keys the lab's readers expect, and nothing is ever overwritten.

use maker_arm_cli::files::dynamics_from_json;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_maker-arm-cli");
const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
/// Unix time less the daemon's clock, s.
const OFFSET: f64 = 1000.0;
const DT: f64 = 0.005;

/// A fresh directory under the system temp dir, for one test.
fn scratch_dir() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("mai-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn ns(t: f64) -> u64 {
    ((t + OFFSET) * 1e9).round() as u64
}

/// Writes `NAME.jsonl` and `NAME.marks.json`: `ticks` loop rows, each with its tracking row,
/// whose torque is the URDF model's. The arm swings for `swing` ticks, then holds still.
/// `segments` are (first tick, last tick, kind, label).
fn write_run(
    dir: &Path,
    name: &str,
    ticks: usize,
    swing: usize,
    segments: &[(usize, usize, &str, &str)],
) -> PathBuf {
    let text = std::fs::read_to_string(format!("{FIX}dynamics_urdf.json")).unwrap();
    let (model, _) = dynamics_from_json(&serde_json::from_str(&text).unwrap()).unwrap();
    let center = [0.0, -1.6, 2.2, 0.4, 0.0, 0.0];
    let mut lines = vec![json!({"k": "header", "version": 1}).to_string()];
    for i in 0..ticks {
        let t = i as f64 * DT;
        let s = t.min(swing as f64 * DT);
        let w = |j: usize| 1.0 + 0.3 * j as f64;
        let q: [f64; 6] = std::array::from_fn(|j| center[j] + 0.4 * (w(j) * s).sin());
        let moving = i < swing;
        let dq: [f64; 6] = std::array::from_fn(|j| {
            if moving {
                0.4 * w(j) * (w(j) * s).cos()
            } else {
                0.0
            }
        });
        let ddq: [f64; 6] = std::array::from_fn(|j| {
            if moving {
                -0.4 * w(j) * w(j) * (w(j) * s).sin()
            } else {
                0.0
            }
        });
        let tau = model.inverse(&q, &dq, &ddq);
        let seven = |r: [f64; 6]| [r.as_slice(), &[0.0]].concat();
        lines.push(
            json!({"k": "l", "t": t, "tick": i, "clamped": false, "q": seven(q), "dq": seven(dq),
                "tau": seven(tau), "temp": vec![30.0; 7], "cmd_kp": vec![20.0; 7], "cmd_kd": vec![1.0; 7]})
            .to_string(),
        );
        lines.push(
            json!({"k": "t", "tick_t": t, "gate": 1.0, "q_r": q, "tau_rip": vec![0.0; 6],
                "residual_skips": 0})
            .to_string(),
        );
    }
    let end = (ticks - 1) as f64 * DT;
    lines.push(json!({"k": "d", "unix_ns": ns(end), "t": end}).to_string());
    let path = dir.join(format!("{name}.jsonl"));
    std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    let segs: Vec<Value> = segments
        .iter()
        .map(|&(a, b, kind, label)| {
            json!({"kind": kind, "label": label, "start_unix_ns": ns(a as f64 * DT),
                "end_unix_ns": ns(b as f64 * DT)})
        })
        .collect();
    let marks = json!({"schema": "maker-arm-lab/daemon-marks/1", "segments": segs});
    std::fs::write(dir.join(format!("{name}.marks.json")), marks.to_string()).unwrap();
    path
}

fn cli(args: &[&dyn AsRef<std::ffi::OsStr>]) -> Output {
    Command::new(BIN).args(args).output().unwrap()
}

fn json_of(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// The object's keys, sorted.
fn keys(v: &Value) -> Vec<&str> {
    let mut k: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    k.sort();
    k
}

/// A run to fit, and a held-out run with an excitation and then a static pose.
fn runs(dir: &Path) -> (PathBuf, PathBuf) {
    let fit = write_run(dir, "fit", 700, 700, &[]);
    let held = write_run(
        dir,
        "held",
        500,
        300,
        &[
            (0, 299, "traj", "exc_08.npz"),
            (300, 499, "traj", "static_00.npz"),
        ],
    );
    (fit, held)
}

#[test]
fn ident_writes_the_report_and_the_model_and_never_overwrites_them() {
    let dir = scratch_dir();
    let (fit, held) = runs(&dir);
    let (out, report) = (dir.join("ident.json"), dir.join("report.json"));
    let args: [&dyn AsRef<std::ffi::OsStr>; 13] = [
        &"ident",
        &"--urdf",
        &format!("{FIX}maker_arm_sdk.urdf"),
        &"--logs",
        &fit,
        &"--heldout",
        &held,
        &"--hold-steps",
        &"0",
        &"--out",
        &out,
        &"--report",
        &report,
    ];
    let o = cli(&args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let stdout = String::from_utf8(o.stdout).unwrap();
    assert_eq!(stdout.lines().count(), 1);
    let line: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(keys(&line), ["groups", "hold_steps", "pass"]);
    assert_eq!(line["hold_steps"], json!(0));
    let rep = json_of(&report);
    assert_eq!(
        keys(&rep),
        [
            "at_rest",
            "groups",
            "heldout",
            "hold_steps",
            "ident",
            "logs",
            "margin",
            "pass",
            "reads",
            "rule"
        ]
    );
    assert_eq!(rep["groups"], line["groups"]);
    for g in ["trajectories", "static"] {
        assert_eq!(
            keys(&rep["groups"][g]),
            ["pass", "rms_ident", "rms_urdf", "samples", "tied"]
        );
    }
    assert_eq!(keys(&rep["reads"]), ["0", "none"]);
    assert_eq!(rep["reads"]["none"]["hold_steps"], Value::Null);
    for read in ["0", "none"] {
        let r = &rep["reads"][read];
        assert_eq!(
            keys(r),
            [
                "armature",
                "fit",
                "friction",
                "groups",
                "hold_steps",
                "pass",
                "torque_sigma"
            ]
        );
        assert_eq!(
            keys(&r["fit"]),
            [
                "base_columns",
                "cond",
                "dropped_columns",
                "eps",
                "grid_skipped",
                "grid_sse",
                "held_at_zero",
                "hold_steps",
                "lam",
                "per_log",
                "prior_converged",
                "prior_last_step",
                "prior_passes",
                "ridge_growths",
                "samples",
                "stribeck_v"
            ]
        );
    }
    let ident = json_of(&out);
    assert_eq!(
        keys(&ident),
        [
            "armature",
            "bodies",
            "friction",
            "provenance",
            "report",
            "torque_sigma"
        ]
    );
    assert_eq!(
        keys(&ident["provenance"]),
        ["date", "heldout", "hold_steps", "logs", "maker_arm_cli"]
    );
    assert_eq!(ident["report"], rep["reads"]["0"]["fit"]);
    // export reads the ident file into a dynamics file that serve loads.
    let dynamics = dir.join("dynamics.json");
    let o = cli(&[
        &"export",
        &"--ident",
        &out,
        &"--urdf",
        &format!("{FIX}maker_arm_sdk.urdf"),
        &"--out",
        &dynamics,
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    // A second call refuses, and leaves both files as they were.
    let (before, before_rep) = (
        std::fs::read(&out).unwrap(),
        std::fs::read(&report).unwrap(),
    );
    let o = cli(&args);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("never overwritten"));
    assert_eq!(
        (
            std::fs::read(&out).unwrap(),
            std::fs::read(&report).unwrap()
        ),
        (before, before_rep)
    );
}

#[test]
fn ident_refuses_a_held_out_log_that_is_also_fitted_and_a_bus() {
    let dir = scratch_dir();
    let (fit, _) = runs(&dir);
    let (out, report) = (dir.join("ident.json"), dir.join("report.json"));
    let urdf = format!("{FIX}maker_arm_sdk.urdf");
    let o = cli(&[
        &"ident",
        &"--urdf",
        &urdf,
        &"--logs",
        &fit,
        &"--heldout",
        &fit,
        &"--hold-steps",
        &"none",
        &"--out",
        &out,
        &"--report",
        &report,
    ]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("a held-out log is also fitted"));
    assert!(!out.exists() && !report.exists());
    let o = cli(&[
        &"--sim",
        &"ident",
        &"--urdf",
        &urdf,
        &"--logs",
        &fit,
        &"--heldout",
        &fit,
        &"--hold-steps",
        &"none",
        &"--out",
        &out,
        &"--report",
        &report,
    ]);
    assert!(String::from_utf8_lossy(&o.stderr).contains("takes no --can or --sim"));
}

#[test]
fn samples_writes_every_tick_and_never_overwrites() {
    let dir = scratch_dir();
    let (fit, held) = runs(&dir);
    let out = dir.join("samples.jsonl");
    let args: [&dyn AsRef<std::ffi::OsStr>; 8] = [
        &"samples",
        &"--logs",
        &fit,
        &held,
        &"--hold-steps",
        &"0",
        &"--out",
        &out,
    ];
    let o = cli(&args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let text = std::fs::read_to_string(&out).unwrap();
    let mut rows: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let header = rows.remove(0);
    assert_eq!(keys(&header), ["header"]);
    let paths = [fit.display().to_string(), held.display().to_string()];
    assert_eq!(
        (
            header["header"]["hold_steps"].clone(),
            header["header"]["logs"].clone()
        ),
        (json!(0), json!(paths))
    );
    assert!(header["header"]["maker_arm_cli"].is_string());
    assert_eq!(rows.len(), 700 + 500);
    assert_eq!(
        keys(&rows[0]),
        [
            "ddq", "dq", "free", "hold", "q", "regular", "run", "segment", "t", "tau", "temp",
            "use", "valid"
        ]
    );
    assert_eq!(keys(&rows[0]["hold"]), ["ddq", "dq", "q", "tau"]);
    assert_eq!(
        (rows[0]["run"].clone(), rows[700]["run"].clone()),
        (json!("fit"), json!("held"))
    );
    assert_eq!(rows[700]["temp"].as_array().unwrap().len(), 7);
    // The last tick of each run has no hold after it.
    for last in [&rows[699], &rows[1199]] {
        assert_eq!(
            (
                last["hold"].clone(),
                last["use"].clone(),
                last["regular"].clone()
            ),
            (Value::Null, json!(false), json!(false))
        );
    }
    assert_eq!(
        (rows[2]["valid"].clone(), rows[2]["use"].clone()),
        (json!(true), json!(true))
    );
    assert_eq!(
        (
            rows[700]["segment"].clone(),
            rows[1100]["segment"].clone(),
            rows[0]["segment"].clone()
        ),
        (json!(0), json!(1), Value::Null)
    );
    let before = std::fs::read(&out).unwrap();
    let o = cli(&args);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("never overwritten"));
    assert_eq!(std::fs::read(&out).unwrap(), before);
}

#[test]
fn samples_refuses_two_logs_with_one_name() {
    // A row names its run by the file stem: two runs of one name would read as one.
    let dir = scratch_dir();
    for sub in ["a", "b"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
    }
    let a = write_run(&dir.join("a"), "r", 100, 100, &[]);
    let b = write_run(&dir.join("b"), "r", 100, 100, &[]);
    let out = dir.join("samples.jsonl");
    let args: [&dyn AsRef<std::ffi::OsStr>; 8] = [
        &"samples",
        &"--logs",
        &a,
        &b,
        &"--hold-steps",
        &"0",
        &"--out",
        &out,
    ];
    let o = cli(&args);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("two logs named r"));
    assert!(!out.exists());
}

#[test]
fn samples_names_the_last_segment_that_holds_a_tick() {
    let dir = scratch_dir();
    // Ticks 100 to 120 lie in both segments.
    let run = write_run(
        &dir,
        "edge",
        200,
        100,
        &[(0, 120, "traj", "exc_00.npz"), (100, 199, "hold", "")],
    );
    let out = dir.join("samples.jsonl");
    let args: [&dyn AsRef<std::ffi::OsStr>; 7] = [
        &"samples",
        &"--logs",
        &run,
        &"--hold-steps",
        &"none",
        &"--out",
        &out,
    ];
    let o = cli(&args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let rows: Vec<Value> = std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        (rows[50]["segment"].clone(), rows[110]["segment"].clone()),
        (json!(0), json!(1))
    );
}
