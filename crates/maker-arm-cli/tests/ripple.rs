//! `maker-arm-cli ripple` through the built binary, on a small synthetic run.

use maker_arm_cli::files::params_from_json;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_maker-arm-cli");

fn scratch_dir() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("mar-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// One slow sweep of joint 2: 0.4 rad up and back at 0.05 rad/s, 200 Hz, the torque a slope
/// plus a 108.5 cycles per turn line of 0.2 N m. Written as `run.jsonl` and `run.marks.json`;
/// the unix clock is the daemon's plus 1000 s.
fn write_run(dir: &Path) -> PathBuf {
    let models = ["RS00", "RS02", "RS02", "RS00", "RS00", "RS00", "RS00"];
    let joints: Vec<Value> = models.iter().map(|m| json!({"model": m})).collect();
    let mut lines = vec![json!({"k": "header", "profile": {"joints": joints}}).to_string()];
    let n = 3200;
    let (dt, speed) = (0.005, 0.05);
    for i in 0..n {
        let t = f64::from(i) * dt;
        let x = 1.0
            + if t * speed < 0.4 {
                t * speed
            } else {
                0.8 - t * speed
            };
        let tau = 1.5 * x + 0.2 * (108.5 * x).sin();
        let mut q = [1.0; 7];
        q[1] = x;
        let mut tau7 = [0.0; 7];
        tau7[1] = tau;
        let seven = |v: f64| vec![v; 7];
        let z6 = vec![0.0; 6];
        lines.push(
            json!({"k": "l", "t": t, "tick": i, "clamped": false, "q": q, "dq": seven(0.0),
                "tau": tau7, "temp": seven(30.0), "fault_bits": seven(0.0),
                "feedback_age": seven(0.001), "cmd_pos": q, "cmd_vel": seven(0.0),
                "cmd_kp": seven(30.0), "cmd_kd": seven(2.0), "cmd_tau": seven(0.0)})
            .to_string(),
        );
        lines.push(
            json!({"k": "t", "tick_t": t, "gate": 1.0, "r": z6, "offset": z6,
                "q_r": [q[0], q[1], q[2], q[3], q[4], q[5]], "tau_ff": z6,
                "tau_dob": z6, "tau_res": z6, "tau_rip": z6,
                "residual_skips": 0})
            .to_string(),
        );
    }
    let last = f64::from(n - 1) * dt;
    let ns = |t: f64| ((t + 1000.0) * 1e9) as u64;
    lines.push(json!({"k": "d", "unix_ns": ns(last), "t": last}).to_string());
    let tel = dir.join("run.jsonl");
    std::fs::write(&tel, lines.join("\n") + "\n").unwrap();
    let marks = json!({"schema": "maker-arm-lab/daemon-marks/1", "plan": "p.json",
        "segments": [{"kind": "traj", "label": "slow_j2_v005.npz",
            "start_unix_ns": ns(-0.001), "end_unix_ns": ns(last + dt)}]});
    std::fs::write(dir.join("run.marks.json"), marks.to_string()).unwrap();
    tel
}

fn ripple(args: &[&Path]) -> Output {
    let mut c = Command::new(BIN);
    c.arg("ripple");
    for (flag, p) in ["--logs", "--base", "--out", "--report"].iter().zip(args) {
        c.arg(flag).arg(p);
    }
    c.output().unwrap()
}

#[test]
fn writes_a_parameter_file_and_a_report_and_never_overwrites() {
    let dir = scratch_dir();
    let tel = write_run(&dir);
    let base = dir.join("base.json");
    std::fs::write(&base, r#"{"k_o": 10.0, "ripple_lead": 0.0}"#).unwrap();
    let (out, report) = (dir.join("params.json"), dir.join("report.json"));
    let o = ripple(&[&tel, &base, &out, &report]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let line = String::from_utf8(o.stdout).unwrap();
    assert_eq!(line.lines().count(), 1);
    let summary: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(summary["out"], out.display().to_string());
    assert_eq!(summary["report"], report.display().to_string());
    assert!(summary["joints"]["j2"]["legs"].as_u64().unwrap() >= 2);

    let params: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(params["k_o"], 10.0);
    assert_eq!(params["ripple_lead"], 0.008);
    let line = &params["ripple"][1][0];
    assert_eq!(line[0], 108.5);
    assert!((line[1].as_f64().unwrap() - 0.2).abs() < 2e-3);
    assert_eq!(params["ripple"][0], json!(vec![[0.0, 0.0, 0.0]; 4]));
    params_from_json(&params).unwrap();

    let rep: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    for key in ["maker_arm_cli", "logs", "heldout", "base", "out", "joints"] {
        assert!(rep.get(key).is_some(), "{key}");
    }
    assert_eq!(rep["maker_arm_cli"], env!("CARGO_PKG_VERSION"));

    let again = ripple(&[&tel, &base, &out, &report]);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("exists"));
    assert!(again.stdout.is_empty());
}
