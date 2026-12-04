//! `maker-arm-cli judge` through the built binary, on synthetic motion reads. The tests are the
//! port of the lab's `test_real_layer_read_script.py`.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_maker-arm-cli");
/// s: the start of a set after the one before it.
const SLOT: f64 = 1800.0;

fn scratch_dir() -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("mjd-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn six(v: f64) -> Value {
    json!([v; 6].to_vec())
}

fn metric(joints: Value, tip: Value) -> Value {
    json!({"joints": joints, "tip": tip, "count": 1, "excluded": 0})
}

/// The values of one set; `Set::default()` is a healthy set of the reference arm.
#[derive(Clone)]
struct Set {
    tracking: f64,
    stop: f64,
    pulse: f64,
    slow: f64,
    residual: f64,
    free: f64,
    push: f64,
    label: &'static str,
    clock: bool,
}

impl Default for Set {
    fn default() -> Self {
        Set {
            tracking: 1.8,
            stop: 0.4,
            pulse: 0.004,
            slow: 0.004,
            residual: 0.12,
            free: 0.0,
            push: 16.0,
            label: "slow_j4_v005.npz",
            clock: true,
        }
    }
}

/// The motion read of one set that starts `slot` sets into the session: run A, then run B with
/// one slow sweep of j4. Every run has its own clock from 0 s and a unix offset.
fn a_set(slot: f64, s: &Set) -> Value {
    let t0 = 1.7e9 + slot * SLOT;
    let pulse = json!([null, null, null, s.pulse, null, null]);
    let sweep = json!({"slow_pulse": metric(pulse.clone(), json!(null)),
        "tracking_rms": metric(json!([0.0, 0.0, 0.0, s.slow, 0.0, 0.0]), json!(1.0))});
    json!({
        "schema": "maker-arm-lab/motion-read/4",
        "metrics": {
            "tracking_rms": metric(six(0.001), json!(s.tracking)),
            "stop_sway": metric(six(0.0007), json!(s.stop)),
            "slow_pulse": metric(pulse, json!(null)),
            "free_residual_rms": metric(six(s.residual), json!(null)),
            "yield_free_mm": metric(six(0.0), json!(s.free)),
            "yield_push_mm": metric(six(0.0), json!(s.push)),
        },
        "segments": [
            {"kind": "traj", "label": "tr_j1_out_0.npz", "log": 0, "start_t": 14.0,
                "end_t": 214.0, "reads": {"tracking_rms": metric(six(0.001), json!(1.0))}},
            {"kind": "traj", "label": s.label, "log": 1, "start_t": 14.0, "end_t": 214.0,
                "reads": sweep},
        ],
        "unix_offset_s": if s.clock { json!([t0 - 14.0, t0 + 886.0]) } else { json!([null, null]) },
    })
}

fn reference(s: &Set) -> Vec<Value> {
    [0.0, 2.0, 4.0].iter().map(|&k| a_set(k, s)).collect()
}

fn layer(s: &Set) -> Vec<Value> {
    [1.0, 3.0].iter().map(|&k| a_set(k, s)).collect()
}

fn targets() -> Value {
    json!({"targets": {"slow_pulse": 0.0045, "stop_sway": 0.001},
        "bars": {"yield_free_max_mm": 0.5, "yield_push_min_mm": 2.0}})
}

struct Read {
    out: Output,
    body: Option<Value>,
}

impl Read {
    fn ok(&self) -> bool {
        self.out.status.success()
    }
    fn stderr(&self) -> String {
        String::from_utf8_lossy(&self.out.stderr).into_owned()
    }
    /// The `failed` list of the stdout line.
    fn failed(&self) -> Vec<String> {
        let line: Value = serde_json::from_slice(&self.out.stdout).unwrap();
        let failed = line["failed"].as_array().unwrap();
        failed
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    }
}

/// Writes the sets and the targets to a fresh directory and runs the command there.
fn judge(reference: &[Value], layer: &[Value], aim: &str, others: &[Value], more: &[&str]) -> Read {
    let dir = scratch_dir();
    let mut files = Vec::new();
    for (k, data) in reference.iter().chain(layer).chain(others).enumerate() {
        let f = dir.join(format!("set{k}.json"));
        std::fs::write(&f, data.to_string()).unwrap();
        files.push(f);
    }
    let tg = dir.join("targets.json");
    std::fs::write(&tg, targets().to_string()).unwrap();
    let out = dir.join("verdict.json");
    let mut cmd = Command::new(BIN);
    cmd.arg("judge")
        .arg("--reference")
        .args(&files[..reference.len()]);
    cmd.arg("--layer")
        .args(&files[reference.len()..reference.len() + layer.len()]);
    if !others.is_empty() {
        cmd.arg("--session")
            .args(&files[reference.len() + layer.len()..]);
    }
    if !aim.is_empty() {
        cmd.args(["--aim", aim]);
    }
    cmd.args(more)
        .arg("--targets")
        .arg(&tg)
        .arg("--out")
        .arg(&out);
    let output = cmd.output().unwrap();
    let body = std::fs::read(&out)
        .ok()
        .map(|b| serde_json::from_slice(&b).unwrap());
    Read { out: output, body }
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
}

#[test]
fn a_layer_that_is_better_on_its_aim_and_harms_nothing_is_adopted() {
    let lay = Set {
        slow: 0.003,
        ..Set::default()
    };
    let r = judge(
        &reference(&Set::default()),
        &layer(&lay),
        "slow_tracking",
        &[],
        &[],
    );
    let body = r.body.as_ref().unwrap();
    assert!(r.ok() && body["adopted"] == true && body["schema"] == "maker-arm/layer-read/1");
    assert_eq!(body["maker_arm_cli"], env!("CARGO_PKG_VERSION"));
    let m = &body["metrics"]["slow_tracking"];
    close(num(&m["reference"]), 0.004);
    close(num(&m["layer"]), 0.003);
    close(num(&m["tolerance"]), 0.13 * 0.004);
    assert_eq!(m["outcome"], "better");
    assert_eq!(
        body["session"]["order"],
        json!(["reference", "layer", "reference", "layer", "reference"])
    );
    close(num(&body["session"]["largest_pause_s"]), 700.0);
}

#[test]
fn the_short_form_reads_three_sets_and_no_aim() {
    let sets = |slots: &[f64], s: &Set| slots.iter().map(|&k| a_set(k, s)).collect::<Vec<_>>();
    let same = Set::default();
    let r = judge(
        &sets(&[0.0, 2.0], &same),
        &sets(&[1.0], &same),
        "",
        &[],
        &["--short"],
    );
    let body = r.body.as_ref().unwrap();
    assert!(r.ok() && body["adopted"] == true && body["form"] == "short");
    assert!(body["aim"].is_null());
    assert_eq!(
        body["session"]["order"],
        json!(["reference", "layer", "reference"])
    );
    let checks = body["checks"].as_array().unwrap();
    assert!(checks.iter().all(|c| c["check"] != "aim"));
    // The tolerance has the same floor: 10 % of the stop sway of the reference.
    close(num(&body["metrics"]["stop_sway"]["tolerance"]), 0.10 * 0.4);

    // One set with a stop sway 20 % over the reference is worse.
    let worse = Set {
        stop: 0.48,
        ..Set::default()
    };
    let r = judge(
        &sets(&[0.0, 2.0], &same),
        &sets(&[1.0], &worse),
        "",
        &[],
        &["--short"],
    );
    assert_eq!(r.failed(), ["guard:stop_sway"]);

    // The order, the counts and the aim are checked.
    let r = judge(
        &sets(&[0.0, 1.0], &same),
        &sets(&[2.0], &same),
        "",
        &[],
        &["--short"],
    );
    assert!(!r.ok() && r.stderr().contains("order"));
    assert!(!judge(&reference(&same), &layer(&same), "", &[], &["--short"]).ok());
    assert!(!judge(&reference(&same), &layer(&same), "", &[], &[]).ok());
    let r = judge(
        &sets(&[0.0, 2.0], &same),
        &sets(&[1.0], &same),
        "slow_tracking",
        &[],
        &["--short"],
    );
    assert!(!r.ok());
    assert!(!judge(
        &sets(&[0.0, 2.0], &same),
        &sets(&[1.0], &same),
        "slow_tracking",
        &[],
        &[]
    )
    .ok());
}

#[test]
fn a_share_replaces_the_floor_of_one_tolerance() {
    // A tip tracking 5 % over the reference: worse under the 3 % share, the same under 6 %.
    let lay = Set {
        tracking: 1.89,
        slow: 0.003,
        ..Set::default()
    };
    let r = judge(
        &reference(&Set::default()),
        &layer(&lay),
        "slow_tracking",
        &[],
        &[],
    );
    assert_eq!(r.failed(), ["guard:tracking_rms"]);
    assert!(r.body.unwrap().get("shares").is_none());
    let more = ["--share", "tracking_rms=0.06"];
    let r = judge(
        &reference(&Set::default()),
        &layer(&lay),
        "slow_tracking",
        &[],
        &more,
    );
    let body = r.body.as_ref().unwrap();
    assert!(r.ok() && body["adopted"] == true);
    close(
        num(&body["metrics"]["tracking_rms"]["tolerance"]),
        0.06 * 1.8,
    );
    close(num(&body["shares"]["tracking_rms"]), 0.06);
    close(num(&body["shares"]["stop_sway"]), 0.10);
    for bad in [
        "tracking=0.06",
        "tracking_rms=0",
        "tracking_rms=2",
        "tracking_rms",
    ] {
        let r = judge(
            &reference(&Set::default()),
            &layer(&lay),
            "slow_tracking",
            &[],
            &["--share", bad],
        );
        assert!(!r.ok(), "{bad}");
    }
}

#[test]
fn the_aim_needs_more_than_the_tolerance() {
    // A gain of 10 % is inside the 13 % of slow_tracking: the same, so not adopted.
    let lay = Set {
        slow: 0.0036,
        ..Set::default()
    };
    let r = judge(
        &reference(&Set::default()),
        &layer(&lay),
        "slow_tracking",
        &[],
        &[],
    );
    assert!(r.ok() && r.body.as_ref().unwrap()["adopted"] == false);
    assert_eq!(r.failed(), ["aim:slow_tracking"]);
    assert_eq!(
        r.body.unwrap()["metrics"]["slow_tracking"]["outcome"],
        "same"
    );
}

#[test]
fn the_tolerance_is_the_range_of_the_reference_when_that_is_larger() {
    let slows = [0.0030, 0.0040, 0.0050];
    let refs: Vec<Value> = [0.0, 2.0, 4.0]
        .iter()
        .zip(slows)
        .map(|(&k, slow)| {
            a_set(
                k,
                &Set {
                    slow,
                    ..Set::default()
                },
            )
        })
        .collect();
    let lay = Set {
        slow: 0.0025,
        ..Set::default()
    };
    let r = judge(&refs, &layer(&lay), "slow_tracking", &[], &[]);
    let m = &r.body.unwrap()["metrics"]["slow_tracking"];
    close(num(&m["tolerance"]), 0.002);
    assert_eq!(m["outcome"], "same");
}

#[test]
fn a_guard_that_is_worse_and_a_missed_target_fail() {
    // The stop sway rises by 25 % (the floor is 10 %); the pulses of 0.0046 and 0.0045 rad are
    // the same as the reference but their mean is over the target.
    let mk = |slot, pulse| {
        a_set(
            slot,
            &Set {
                slow: 0.003,
                stop: 0.5,
                pulse,
                ..Set::default()
            },
        )
    };
    let lay = [mk(1.0, 0.0046), mk(3.0, 0.0045)];
    let r = judge(&reference(&Set::default()), &lay, "slow_tracking", &[], &[]);
    assert_eq!(r.failed(), ["guard:stop_sway", "target:slow_pulse"]);
    assert_eq!(r.body.unwrap()["metrics"]["slow_pulse"]["outcome"], "same");
}

#[test]
fn one_sweep_over_the_target_does_not_fail_when_the_mean_meets_it() {
    let mk = |slot, pulse| {
        a_set(
            slot,
            &Set {
                slow: 0.003,
                pulse,
                ..Set::default()
            },
        )
    };
    let lay = [mk(1.0, 0.0046), mk(3.0, 0.0040)];
    let r = judge(&reference(&Set::default()), &lay, "slow_tracking", &[], &[]);
    assert_eq!(r.body.unwrap()["adopted"], true);
}

#[test]
fn the_bars_hold_in_every_set_and_a_missing_value_fails() {
    let mk = |slot, push, free| {
        a_set(
            slot,
            &Set {
                slow: 0.003,
                push,
                free,
                ..Set::default()
            },
        )
    };
    let lay = [mk(1.0, 1.5, 0.0), mk(3.0, 16.0, 0.6)];
    let r = judge(&reference(&Set::default()), &lay, "slow_tracking", &[], &[]);
    assert_eq!(
        r.failed(),
        ["free_yield:yield_free_mm", "push_yield:yield_push_mm"]
    );
    let mut lay = layer(&Set {
        slow: 0.003,
        ..Set::default()
    });
    lay[0]["metrics"]["tracking_rms"]["tip"] = Value::Null;
    let r = judge(&reference(&Set::default()), &lay, "slow_tracking", &[], &[]);
    assert_eq!(r.failed(), ["guard:tracking_rms"]);
    let reasons: Vec<&Value> = r.body.as_ref().unwrap()["checks"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["pass"] == false)
        .map(|c| &c["reason"])
        .collect();
    assert_eq!(reasons, ["missing"]);
}

#[test]
fn a_session_with_no_push_leaves_the_push_bar_out() {
    let lay = layer(&Set {
        slow: 0.003,
        push: 0.0,
        ..Set::default()
    });
    let refs = reference(&Set::default());
    assert_eq!(
        judge(&refs, &lay, "slow_tracking", &[], &[]).failed(),
        ["push_yield:yield_push_mm"]
    );
    let r = judge(&refs, &lay, "slow_tracking", &[], &["--no-push"]);
    let body = r.body.unwrap();
    assert!(body["adopted"] == true && body["push"] == "not read");
    let checks = body["checks"].as_array().unwrap();
    assert!(checks.iter().all(|c| c["check"] != "push_yield"));
}

#[test]
fn the_residual_aim_reads_the_rms_over_the_joints() {
    let lay = layer(&Set {
        residual: 0.10,
        ..Set::default()
    });
    let r = judge(
        &reference(&Set::default()),
        &lay,
        "free_residual_rms",
        &[],
        &[],
    );
    let body = r.body.unwrap();
    assert!(body["adopted"] == true);
    assert_eq!(body["metrics"]["free_residual_rms"]["outcome"], "better");
}

#[test]
fn a_session_out_of_order_or_with_a_long_pause_is_refused() {
    let d = Set::default();
    let r = judge(
        &[a_set(0.0, &d), a_set(1.0, &d), a_set(3.0, &d)],
        &[a_set(2.0, &d), a_set(4.0, &d)],
        "slow_tracking",
        &[],
        &[],
    );
    assert!(!r.ok() && r.body.is_none() && r.stderr().contains("order"));
    let late = [a_set(0.0, &d), a_set(2.0, &d), a_set(8.0, &d)];
    assert!(judge(&late, &layer(&d), "slow_tracking", &[], &[])
        .stderr()
        .contains("pause"));
    let other = Set {
        label: "x",
        ..Set::default()
    };
    assert!(
        judge(&reference(&d), &layer(&other), "slow_tracking", &[], &[])
            .stderr()
            .contains("labels")
    );
    let sdk = Set {
        clock: false,
        ..Set::default()
    };
    assert!(
        judge(&reference(&d), &layer(&sdk), "slow_tracking", &[], &[])
            .stderr()
            .contains("unix")
    );
}

#[test]
fn the_sets_of_a_second_layer_count_for_the_pause_only() {
    // Seven sets: without the other sets the session has a pause of over an hour.
    let d = Set::default();
    let lay = Set {
        slow: 0.003,
        ..Set::default()
    };
    let refs = [a_set(0.0, &d), a_set(6.0, &d), a_set(12.0, &d)];
    let lays = [a_set(2.0, &lay), a_set(8.0, &lay)];
    let other = Set {
        slow: 0.001,
        ..Set::default()
    };
    let others = [a_set(4.0, &other), a_set(10.0, &other)];
    assert!(judge(&refs, &lays, "slow_tracking", &[], &[])
        .stderr()
        .contains("pause"));
    let r = judge(&refs, &lays, "slow_tracking", &others, &[]);
    let body = r.body.unwrap();
    assert!(body["adopted"] == true);
    close(num(&body["metrics"]["slow_tracking"]["layer"]), 0.003);
}

#[test]
fn the_command_never_overwrites_and_refuses_a_wrong_number_of_sets() {
    let dir = scratch_dir();
    let mut files = Vec::new();
    let sets = reference(&Set::default()).into_iter().chain(layer(&Set {
        slow: 0.003,
        ..Set::default()
    }));
    for (k, data) in sets.enumerate() {
        files.push(dir.join(format!("set{k}.json")));
        std::fs::write(&files[k], data.to_string()).unwrap();
    }
    std::fs::write(dir.join("targets.json"), targets().to_string()).unwrap();
    let run = |refs: &[PathBuf]| {
        Command::new(BIN)
            .arg("judge")
            .arg("--reference")
            .args(refs)
            .arg("--layer")
            .args(&files[3..])
            .args(["--aim", "slow_tracking", "--targets"])
            .arg(dir.join("targets.json"))
            .arg("--out")
            .arg(dir.join("verdict.json"))
            .output()
            .unwrap()
    };
    assert!(run(&files[..3]).status.success());
    let again = run(&files[..3]);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("exists"));
    assert!(!run(&files[..2]).status.success());
}

#[test]
fn the_lab_layout_and_the_new_layout_give_the_same_verdict() {
    // One run per set: the lab writes a scalar offset, the new command a list.
    let one_run = |mut set: Value, lab: bool| {
        let offset = set["unix_offset_s"][0].clone();
        for seg in set["segments"].as_array_mut().unwrap() {
            seg["log"] = json!(0);
        }
        set["segments"][1]["start_t"] = json!(300.0);
        set["segments"][1]["end_t"] = json!(500.0);
        if lab {
            set["unix_offset_s"] = offset;
        } else {
            set["unix_offset_s"] = json!([offset]);
            set["schema"] = json!("maker-arm/motion-read/1");
        }
        set
    };
    let lay = Set {
        slow: 0.003,
        ..Set::default()
    };
    let verdict = |lab: bool| {
        let refs: Vec<Value> = reference(&Set::default())
            .into_iter()
            .map(|s| one_run(s, lab))
            .collect();
        let lays: Vec<Value> = layer(&lay).into_iter().map(|s| one_run(s, lab)).collect();
        let mut body = judge(&refs, &lays, "slow_tracking", &[], &[]).body.unwrap();
        body.as_object_mut().unwrap().remove("inputs");
        body
    };
    let (lab, new) = (verdict(true), verdict(false));
    assert_eq!(lab["adopted"], true);
    assert_eq!(lab, new);
}
