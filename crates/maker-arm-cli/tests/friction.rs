//! `maker-arm-cli friction` through the built binary, on a small synthetic run.

use maker_arm_cli::files::dynamics_from_json;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_maker-arm-cli");

fn scratch_dir() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("maf-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// One slow sweep of joint 2: 0.4 rad up and back at 0.05 rad/s, 200 Hz, the torque a slope
/// plus 0.15 N m of friction along the motion. Written as `run.jsonl` and `run.marks.json`;
/// the unix clock is the daemon's plus 1000 s.
fn write_run(dir: &Path) -> PathBuf {
    let models = ["RS00", "RS02", "RS02", "RS00", "RS00", "RS00", "RS00"];
    let joints: Vec<Value> = models.iter().map(|m| json!({"model": m})).collect();
    let mut lines = vec![json!({"k": "header", "profile": {"joints": joints}}).to_string()];
    let n = 3200;
    let (dt, speed) = (0.005, 0.05);
    for i in 0..n {
        let t = f64::from(i) * dt;
        let up = t * speed < 0.4;
        let x = 1.0 + if up { t * speed } else { 0.8 - t * speed };
        let tau = 1.5 * x + if up { 0.15 } else { -0.15 };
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

fn friction(tel: &Path, dynamics: &Path, out: &Path) -> Output {
    Command::new(BIN)
        .arg("friction")
        .arg("--logs")
        .arg(tel)
        .arg("--dynamics")
        .arg(dynamics)
        .arg("--out")
        .arg(out)
        .output()
        .unwrap()
}

#[test]
fn writes_a_dynamics_file_that_loads_and_never_overwrites() {
    let dir = scratch_dir();
    let tel = write_run(&dir);
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/dynamics_urdf.json"
    );
    let mut base: Value = serde_json::from_str(&std::fs::read_to_string(fixture).unwrap()).unwrap();
    base["friction"] = json!(vec![[0.07, 0.3, 0.05, 0.07, 0.02]; 6]);
    let dynamics = dir.join("dynamics.json");
    std::fs::write(&dynamics, base.to_string()).unwrap();
    let out = dir.join("out.json");
    let o = friction(&tel, &dynamics, &out);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let line = String::from_utf8(o.stdout).unwrap();
    assert_eq!(line.lines().count(), 1);
    let summary: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(summary["out"], out.display().to_string());
    assert!(summary["joints"]["j2"]["static"].is_number());

    let made: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    for key in ["armature", "bodies", "gravity", "links", "mount_rpy"] {
        assert_eq!(made[key], base[key], "{key}");
    }
    assert_eq!(made["friction"][0], base["friction"][0]);
    assert!(made["friction"][1][3].as_f64().unwrap() > 0.07);
    let low = &made["provenance"]["low_speed_friction"];
    assert_eq!(low["logs"], json!([tel.display().to_string()]));
    assert_eq!(low["joints"], summary["joints"]);
    assert_eq!(low["maker_arm_cli"], env!("CARGO_PKG_VERSION"));
    assert_eq!(made["provenance"]["source"], base["provenance"]["source"]);
    dynamics_from_json(&made).unwrap();

    let again = friction(&tel, &dynamics, &out);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("exists"));
    assert!(again.stdout.is_empty());
}
