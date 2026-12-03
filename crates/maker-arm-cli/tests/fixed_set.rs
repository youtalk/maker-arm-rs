//! `maker-arm-cli fixed-set` through the built binary.

use maker_arm_cli::files::profile_from_json;
use maker_arm_cli::plan::load_plan;
use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_maker-arm-cli");

fn scratch_dir() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("mafs-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn fixed_set(profile: &std::path::Path, pose: &str, out_dir: &std::path::Path) -> Output {
    Command::new(BIN)
        .args(["fixed-set", "--profile"])
        .arg(profile)
        .args(["--pose", pose, "--out-dir"])
        .arg(out_dir)
        .output()
        .unwrap()
}

#[test]
fn writes_two_loadable_plans_and_never_overwrites() {
    let dir = scratch_dir();
    let profile = dir.join("profile.json");
    std::fs::write(&profile, "{}").unwrap();
    let out_dir = dir.join("set");
    let o = fixed_set(&profile, "0,-0.95,1.2,-0.7,-0.1,0", &out_dir);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let line = String::from_utf8(o.stdout).unwrap();
    assert_eq!(line.lines().count(), 1);
    let summary: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(summary["plans"]["plan_a.json"]["segments"], 28);
    assert_eq!(summary["plans"]["plan_b.json"]["segments"], 38);
    assert_eq!(summary["out_dir"], out_dir.display().to_string());

    let config = profile_from_json(&serde_json::json!({}), "sim").unwrap();
    assert_eq!(
        load_plan(&out_dir.join("plan_a.json"), &config)
            .unwrap()
            .len(),
        28
    );
    assert_eq!(
        load_plan(&out_dir.join("plan_b.json"), &config)
            .unwrap()
            .len(),
        38
    );
    let again = fixed_set(&profile, "0,-0.95,1.2,-0.7,-0.1,0", &out_dir);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("already holds"));
    assert!(again.stdout.is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}
