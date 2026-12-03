//! `maker-arm-cli read` through the built binary, on a small synthetic run.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_maker-arm-cli");
const URDF: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/maker_arm_sdk.urdf"
);

fn scratch_dir() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("mar-read-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Four seconds at a still pose at 200 Hz, each tick tracked: a transport over the first
/// second, then a hold from 1.5 s. Written as `run.jsonl` and `run.marks.json`; the unix clock
/// is the daemon's plus 1000 s.
fn write_run(dir: &Path) -> PathBuf {
    let models = ["RS00", "RS02", "RS02", "RS00", "RS00", "RS00", "RS00"];
    let joints: Vec<Value> = models.iter().map(|m| json!({"model": m})).collect();
    let header = json!({"k": "header", "interface": "sim", "maker_arm_cli": "0.1.0",
        "digest": "abc", "profile": {"control_rate_hz": 200.0, "joints": joints}});
    let mut lines = vec![header.to_string()];
    let dt = 0.005;
    let n = 800;
    for i in 0..n {
        let t = f64::from(i) * dt;
        let q = [0.0, -0.6, 1.2, 0.0, 0.8, 0.0, 0.0];
        let seven = |v: f64| vec![v; 7];
        let z6 = vec![0.0; 6];
        lines.push(
            json!({"k": "l", "t": t, "tick": i, "clamped": false, "q": q, "dq": seven(0.0),
                "tau": seven(0.0), "temp": seven(30.0), "fault_bits": seven(0.0),
                "feedback_age": seven(0.001), "cmd_pos": q, "cmd_vel": seven(0.0),
                "cmd_kp": seven(30.0), "cmd_kd": seven(2.0), "cmd_tau": seven(0.0)})
            .to_string(),
        );
        lines.push(
            json!({"k": "t", "tick_t": t, "gate": 1.0, "r": vec![0.2; 6], "offset": z6,
                "q_r": &q[..6], "tau_ff": z6, "tau_dob": z6, "tau_res": z6, "tau_rip": z6,
                "residual_skips": 0})
            .to_string(),
        );
    }
    let last = f64::from(n - 1) * dt;
    let ns = |t: f64| ((t + 1000.0) * 1e9) as u64;
    lines.push(json!({"k": "d", "unix_ns": ns(last), "t": last}).to_string());
    let tel = dir.join("run.jsonl");
    std::fs::write(&tel, lines.join("\n") + "\n").unwrap();
    let seg = |kind: &str, a: f64, b: f64| json!({"kind": kind, "label": "", "start_unix_ns": ns(a), "end_unix_ns": ns(b)});
    let marks = json!({"schema": "maker-arm-lab/daemon-marks/1", "plan": "p.json",
        "segments": [seg("traj", 0.0, 1.0), seg("hold", 1.5, 4.0)]});
    std::fs::write(dir.join("run.marks.json"), marks.to_string()).unwrap();
    tel
}

fn read(tel: &Path, out: &Path) -> Output {
    Command::new(BIN)
        .args([
            "read",
            "--urdf",
            URDF,
            "--tip-offset",
            "-0.001,0,-0.0321",
            "--logs",
        ])
        .arg(tel)
        .arg("--out")
        .arg(out)
        .output()
        .unwrap()
}

/// The keys of an object, sorted.
fn keys(v: &Value) -> Vec<&str> {
    let mut k: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    k.sort_unstable();
    k
}

#[test]
fn writes_the_read_and_never_overwrites() {
    let dir = scratch_dir();
    let (tel, out) = (write_run(&dir), dir.join("read.json"));
    let o = read(&tel, &out);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let line = String::from_utf8(o.stdout).unwrap();
    assert_eq!(line.lines().count(), 1);
    let summary: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(summary["out"], out.display().to_string());
    assert_eq!(summary["metrics"].as_object().unwrap().len(), 10);
    assert_eq!(keys(&summary["metrics"]["hold_jitter"]), ["joints", "tip"]);

    let body: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(
        keys(&body),
        [
            "joint_names",
            "limits",
            "log",
            "log_meta",
            "maker_arm_cli",
            "metrics",
            "pooling",
            "schema",
            "segments",
            "tip_offset",
            "units",
            "unix_offset_s"
        ]
    );
    assert_eq!(body["schema"], "maker-arm/motion-read/1");
    assert_eq!(body["maker_arm_cli"], env!("CARGO_PKG_VERSION"));
    assert_eq!(body["tip_offset"], json!([-0.001, 0.0, -0.0321]));
    assert_eq!(body["log"], json!([tel.display().to_string()]));
    assert_eq!(
        body["log_meta"][0]["sdk_revision"],
        "maker-arm-cli 0.1.0 digest abc"
    );
    assert_eq!(body["log_meta"][0]["plan_path"], "p.json");
    let offset = body["unix_offset_s"][0].as_f64().unwrap();
    assert!((offset - 1000.0).abs() < 1e-6);
    let metrics = body["metrics"].as_object().unwrap();
    assert!(!metrics.contains_key("tip_sway") && !metrics.contains_key("flex_share"));
    for m in metrics.values() {
        assert_eq!(keys(m), ["count", "excluded", "joints", "tip"]);
    }
    assert_eq!(body["metrics"]["free_residual_rms"]["count"], 800);
    let kinds: Vec<&str> = body["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["traj", "stop", "hold"]);
    assert_eq!(
        keys(&body["segments"][0]),
        [
            "end_t",
            "gap_excluded",
            "index",
            "kind",
            "label",
            "log",
            "max_gap_s",
            "missing_ticks",
            "reads",
            "rows",
            "start_t",
            "tracked_rows"
        ]
    );

    let again = read(&tel, &out);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("exists"));
    assert!(again.stdout.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
