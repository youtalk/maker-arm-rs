//! `maker-arm-cli excite`: the parts with no random draw match the lab's Python to 1e-12, and
//! the command through the built binary writes plans that load and refuses without a trace.

use maker_arm_cli::excite::{cut_runs, fourier_trajectory, rest_coefficients, windows};
use maker_arm_cli::export::{self, ExportOptions};
use maker_arm_cli::files::profile_from_json;
use maker_arm_cli::plan::{load_plan, Segment};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_maker-arm-cli");
const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");

fn scratch_dir() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("mex-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn golden() -> Value {
    serde_json::from_str(&std::fs::read_to_string(format!("{FIX}excite_golden.json")).unwrap())
        .unwrap()
}

fn matrix(v: &Value) -> Vec<Vec<f64>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
        .collect()
}

fn six(v: &Value) -> [f64; 6] {
    std::array::from_fn(|j| v[j].as_f64().unwrap())
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-12, "{g} against {w}");
    }
}

#[test]
fn the_rest_projection_and_the_series_match_the_python() {
    let g = golden();
    let (a, b) = rest_coefficients(&matrix(&g["a_raw"]), &matrix(&g["b_raw"]));
    for (got, want) in a
        .iter()
        .zip(matrix(&g["a"]))
        .chain(b.iter().zip(matrix(&g["b"])))
    {
        close(got, &want);
    }
    let (q, dq, ddq) = fourier_trajectory(
        &six(&g["center"]),
        &a,
        &b,
        g["wf_hz"].as_f64().unwrap(),
        g["duration_s"].as_f64().unwrap(),
    )
    .unwrap();
    let t = &g["trajectory"];
    for (k, i) in t["index"].as_array().unwrap().iter().enumerate() {
        let i = usize::try_from(i.as_u64().unwrap()).unwrap();
        assert!((i as f64 * 0.005 - t["t"][k].as_f64().unwrap()).abs() <= 1e-12);
        for (rows, name) in [(&q, "q"), (&dq, "dq"), (&ddq, "ddq")] {
            close(&rows[i], &six(&t[name][k]));
        }
    }
}

#[test]
fn the_windows_and_the_cuts_match_the_python() {
    let g = golden();
    let config = profile_from_json(&g["profile"], "sim").unwrap();
    for case in g["windows"].as_array().unwrap() {
        let amplitude = case["amplitude"].as_f64().unwrap();
        let got = windows(&config, &six(&g["center"]), 0.1, amplitude).unwrap();
        close(&got, &six(&case["half"]));
    }
    let files: Vec<(String, f64)> = g["cut_runs"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| (f[0].as_str().unwrap().to_string(), f[1].as_f64().unwrap()))
        .collect();
    for case in g["cut_runs"]["cases"].as_array().unwrap() {
        let runs = cut_runs(&files, case["run_s"].as_f64());
        assert_eq!(serde_json::to_value(runs).unwrap(), case["runs"]);
    }
}

fn sim_profile(dir: &Path) -> PathBuf {
    let o = ExportOptions {
        sim: true,
        urdf: Some(PathBuf::from(format!("{FIX}maker_arm_sdk.urdf"))),
        out_dir: Some(dir.to_path_buf()),
        ..Default::default()
    };
    export::run(&o).unwrap();
    dir.join("sim_profile.json")
}

/// A small design: six excitations of 10 s and two static poses. The sim URDF's arm swings
/// near the floor, so the desk sits 1 m below the base.
fn excite(dir: &Path, out: &Path, extra: &[(&str, &str)]) -> Output {
    let mut args = vec![
        ("--urdf", format!("{FIX}maker_arm_sdk.urdf")),
        ("--profile", sim_profile(dir).display().to_string()),
        ("--center", "0,-1.1,1.4,-0.7,0,0".into()),
        ("--seed", "1".into()),
        ("--count", "6".into()),
        ("--static-poses", "2".into()),
        ("--duration-s", "10".into()),
        ("--desk-z", "-1".into()),
        ("--out-dir", out.display().to_string()),
    ];
    for (flag, value) in extra {
        args.retain(|(f, _)| f != flag);
        args.push((flag, (*value).into()));
    }
    let mut c = Command::new(BIN);
    c.arg("excite");
    for (flag, value) in &args {
        c.arg(flag).arg(value);
    }
    c.output().unwrap()
}

fn error_of(o: &Output) -> String {
    assert!(!o.status.success());
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn the_plans_load_and_a_second_call_overwrites_nothing() {
    let dir = scratch_dir();
    let out = dir.join("plans");
    let o = excite(&dir, &out, &[]);
    assert!(o.status.success(), "{}", error_of(&o));
    let summary: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(
        summary["plans"],
        serde_json::json!(["plan_fit.json", "plan_heldout.json"])
    );
    assert!(summary["cond"].as_f64().unwrap() <= 200.0);
    let config = profile_from_json(
        &serde_json::from_str(&std::fs::read_to_string(dir.join("sim_profile.json")).unwrap())
            .unwrap(),
        "sim",
    )
    .unwrap();
    for (plan, prefixes) in [
        ("plan_fit.json", ["exc_"; 4]),
        ("plan_heldout.json", ["exc_", "exc_", "static_", "static_"]),
    ] {
        let segments = load_plan(&out.join(plan), &config).unwrap();
        assert!(matches!(segments[0], Segment::Hold { .. }));
        assert!(matches!(segments[segments.len() - 1], Segment::Hold { .. }));
        let labels: Vec<&str> = segments
            .iter()
            .filter_map(|s| match s {
                Segment::Traj { label, .. } => Some(label.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(labels.len(), prefixes.len());
        assert!(labels.iter().zip(prefixes).all(|(l, p)| l.starts_with(p)));
    }
    let before = std::fs::read(out.join("exc_00.npz")).unwrap();
    let again = excite(&dir, &out, &[("--seed", "2")]);
    assert!(error_of(&again).contains("exists"));
    assert_eq!(std::fs::read(out.join("exc_00.npz")).unwrap(), before);
}

#[test]
fn a_refusal_writes_nothing() {
    let dir = scratch_dir();
    for (extra, reason) in [
        (vec![("--amplitude", "0.001")], "cond"),
        (vec![("--desk-z", "5")], "desk"),
        (vec![("--avoid", "0,0,0.5,5")], "avoid"),
        (vec![("--center", "0,-1.1,7,-0.7,0,0")], "design"),
        (vec![("--count", "2")], "usage"),
    ] {
        let out = dir.join(reason);
        let e = error_of(&excite(&dir, &out, &extra));
        assert!(e.contains(&format!("{reason}: ")), "{extra:?}: {e}");
        assert!(!out.exists(), "{reason} wrote a directory");
    }
}
