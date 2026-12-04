//! A run of the daemon as columns: `serve --telemetry NAME.jsonl` joined with the marks file
//! `NAME.marks.json` that a run client writes beside it (schema
//! `maker-arm-lab/daemon-marks/1` from the lab's client, `maker-arm/marks/1` from `run`; the
//! reader does not check it). The rules equal the lab's `real/daemon_log.py`: a cut last
//! line is dropped, the clock offset is the smallest (unix - `t`) over the drains, the segments
//! move to the daemon's clock through it, and a loop row takes the tracking row with
//! `tick_t == t` (`ident/fit.py`).

use maker_arm::kinematics::ARM_DOF;
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Motors in a loop row: six arm joints and the gripper.
pub const ROW: usize = 7;
pub type MotorRow = [f64; ROW];
pub type JointRow = [f64; ARM_DOF];

/// Segment kinds a marks file may hold.
const KINDS: [&str; 4] = ["hold", "traj", "prompt", "approach"];
/// The session log keeps the fault bits as 16 bits.
const FAULT_MASK: i64 = 0xFFFF;

#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub start_t: f64,
    pub end_t: f64,
    pub kind: String,
    pub label: String,
}

#[derive(Debug, Clone, Default)]
pub struct RunLog {
    /// The file stem of the telemetry file.
    pub name: String,
    pub header: Value,
    // One entry per loop row, in file order.
    pub t: Vec<f64>,
    pub tick: Vec<i64>,
    pub clamped: Vec<bool>,
    pub q: Vec<MotorRow>,
    pub dq: Vec<MotorRow>,
    pub tau: Vec<MotorRow>,
    pub temp: Vec<MotorRow>,
    pub fault_bits: Vec<[u32; ROW]>,
    pub feedback_age: Vec<MotorRow>,
    pub cmd_pos: Vec<MotorRow>,
    pub cmd_vel: Vec<MotorRow>,
    pub cmd_kp: Vec<MotorRow>,
    pub cmd_kd: Vec<MotorRow>,
    pub cmd_tau: Vec<MotorRow>,
    // The tracking row of each loop row (joined on t == tick_t). Where `joined` is false the
    // values are NaN (gate too).
    pub joined: Vec<bool>,
    pub gate: Vec<f64>,
    pub r: Vec<JointRow>,
    pub offset: Vec<JointRow>,
    pub q_r: Vec<JointRow>,
    pub tau_ff: Vec<JointRow>,
    pub tau_dob: Vec<JointRow>,
    pub tau_res: Vec<JointRow>,
    pub tau_rip: Vec<JointRow>,
    /// False for a file whose tracking rows have no `tau_rip` key (an older daemon).
    pub has_tau_rip: bool,
    pub residual_skips: Vec<f64>,
    /// Tracking rows in the file, joined or not.
    pub trk_rows: usize,
    /// Unix time less the daemon's `t`, the smallest over the drains that carry a `t`, seconds.
    pub unix_offset: f64,
    /// How far the largest (unix - t) lies above the smallest, seconds.
    pub clock_spread: f64,
    /// On the daemon's clock. Empty for a run with no marks file.
    pub segments: Vec<Segment>,
    pub has_marks: bool,
    pub records: Vec<(String, String)>,
    pub cut: Option<Value>,
    pub plan: String,
    /// (mode, t on the daemon's clock).
    pub modes: Vec<(String, f64)>,
    pub dropped_loop: u64,
    pub dropped_trk: u64,
}

/// One tracking row as written.
struct Trk {
    tick_t: f64,
    gate: f64,
    skips: f64,
    cols: [JointRow; 7],
}

/// A list of `N` numbers. A missing key, a `null` and a missing or `null` entry are NaN.
fn wide<const N: usize>(row: &Value, key: &str, at: &str) -> Result<[f64; N], String> {
    let mut out = [f64::NAN; N];
    match row.get(key) {
        None | Some(Value::Null) => {}
        Some(Value::Array(a)) => {
            for (o, v) in out.iter_mut().zip(a) {
                if !v.is_null() {
                    *o = v.as_f64().ok_or_else(|| format!("{at}: {key} holds {v}"))?;
                }
            }
        }
        Some(v) => return Err(format!("{at}: {key} is not a list ({v})")),
    }
    Ok(out)
}

/// A required number; `null` is NaN.
fn scalar(row: &Value, key: &str, at: &str) -> Result<f64, String> {
    match row.get(key) {
        Some(Value::Null) => Ok(f64::NAN),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| format!("{at}: {key} is not a number ({v})")),
        None => Err(format!("{at}: no {key}")),
    }
}

/// Equal as JSON, except that numbers compare by value (`200 == 200.0`), as in Python.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(x), Some(y)) => x == y,
            _ => x.as_f64() == y.as_f64(),
        },
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, x)| y.get(k).is_some_and(|y| same(x, y)))
        }
        _ => a == b,
    }
}

pub(crate) fn text(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), str::to_string)
}

/// Reads `telemetry` and the marks file beside it (`NAME.marks.json` for `NAME.jsonl`).
pub fn read(telemetry: &Path) -> Result<RunLog, String> {
    let shown = telemetry.display();
    let file = File::open(telemetry).map_err(|e| format!("{shown}: {e}"))?;
    let mut log = RunLog {
        name: telemetry
            .file_stem()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned()),
        ..RunLog::default()
    };
    let mut header = None;
    let mut trk = Vec::new();
    let mut diffs = Vec::new();
    let mut modes = Vec::new();
    // A bad line is an error unless it is the last line of the file.
    let mut bad: Option<String> = None;
    for (i, line) in BufReader::new(file).lines().enumerate() {
        let n = i + 1;
        let line = line.map_err(|e| format!("{shown}: line {n}: {e}"))?;
        if let Some(e) = bad.take() {
            return Err(e);
        }
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                bad = Some(format!("{shown}: line {n} is not JSON ({e})"));
                continue;
            }
        };
        let at = format!("{shown}: line {n}");
        match row.get("k").and_then(Value::as_str) {
            Some("header") => header = Some(row),
            Some("l") => {
                log.t.push(scalar(&row, "t", &at)?);
                log.tick.push(
                    row.get("tick")
                        .and_then(Value::as_i64)
                        .ok_or_else(|| format!("{at}: tick is not an integer"))?,
                );
                log.clamped.push(
                    row.get("clamped")
                        .and_then(Value::as_bool)
                        .ok_or_else(|| format!("{at}: clamped is not a boolean"))?,
                );
                log.q.push(wide(&row, "q", &at)?);
                log.dq.push(wide(&row, "dq", &at)?);
                log.tau.push(wide(&row, "tau", &at)?);
                log.temp.push(wide(&row, "temp", &at)?);
                let fault: MotorRow = wide(&row, "fault_bits", &at)?;
                log.fault_bits.push(fault.map(|x| {
                    if x.is_nan() {
                        0
                    } else {
                        (x as i64 & FAULT_MASK) as u32
                    }
                }));
                log.feedback_age.push(wide(&row, "feedback_age", &at)?);
                log.cmd_pos.push(wide(&row, "cmd_pos", &at)?);
                log.cmd_vel.push(wide(&row, "cmd_vel", &at)?);
                log.cmd_kp.push(wide(&row, "cmd_kp", &at)?);
                log.cmd_kd.push(wide(&row, "cmd_kd", &at)?);
                log.cmd_tau.push(wide(&row, "cmd_tau", &at)?);
            }
            Some("t") => {
                if trk.is_empty() {
                    log.has_tau_rip = row.get("tau_rip").is_some();
                }
                let keys = [
                    "r", "offset", "q_r", "tau_ff", "tau_dob", "tau_res", "tau_rip",
                ];
                let mut cols = [[f64::NAN; ARM_DOF]; 7];
                for (c, key) in cols.iter_mut().zip(keys) {
                    *c = wide(&row, key, &at)?;
                }
                trk.push(Trk {
                    tick_t: scalar(&row, "tick_t", &at)?,
                    gate: scalar(&row, "gate", &at)?,
                    skips: scalar(&row, "residual_skips", &at)?,
                    cols,
                });
            }
            Some("d") => {
                log.dropped_loop += row.get("dropped_loop").and_then(Value::as_u64).unwrap_or(0);
                log.dropped_trk += row.get("dropped_trk").and_then(Value::as_u64).unwrap_or(0);
                if let Some(t) = row.get("t").and_then(Value::as_f64) {
                    let unix = row
                        .get("unix_ns")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| format!("{at}: no unix_ns"))?;
                    diffs.push(unix * 1e-9 - t);
                }
            }
            Some("m") => {
                let mode = row.get("mode").map_or_else(String::new, text);
                let unix = row
                    .get("unix_ns")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| format!("{at}: no unix_ns"))?;
                modes.push((mode, unix * 1e-9));
            }
            other => return Err(format!("{at} has no known kind (k = {other:?})")),
        }
    }
    log.header = header.ok_or_else(|| format!("{shown}: no header line"))?;
    if log.t.is_empty() {
        return Err(format!("{shown}: no loop tick"));
    }
    let min = diffs.iter().copied().fold(f64::INFINITY, f64::min);
    let max = diffs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if diffs.is_empty() {
        return Err(format!("{shown}: no drain carries a clock pair"));
    }
    log.unix_offset = min;
    log.clock_spread = max - min;
    log.modes = modes.into_iter().map(|(m, u)| (m, u - min)).collect();
    join(&mut log, trk);
    marks(&mut log, telemetry)?;
    Ok(log)
}

/// Gives each loop row the tracking row with `tick_t == t`: a stable sort of the tracking rows
/// by `tick_t`, then the first one not below `t` (numpy's `searchsorted`), kept if equal.
fn join(log: &mut RunLog, trk: Vec<Trk>) {
    log.trk_rows = trk.len();
    let mut order: Vec<usize> = (0..trk.len()).collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (trk[a].tick_t, trk[b].tick_t);
        x.partial_cmp(&y)
            .unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
    });
    let sorted: Vec<f64> = order.iter().map(|&i| trk[i].tick_t).collect();
    for &t in &log.t {
        let k = sorted
            .partition_point(|&x| x < t)
            .min(sorted.len().wrapping_sub(1));
        let hit = sorted.get(k).filter(|&&x| x == t).map(|_| &trk[order[k]]);
        log.joined.push(hit.is_some());
        log.gate.push(hit.map_or(f64::NAN, |h| h.gate));
        log.residual_skips.push(hit.map_or(f64::NAN, |h| h.skips));
        let nan = [f64::NAN; ARM_DOF];
        let col = |i: usize| hit.map_or(nan, |h| h.cols[i]);
        log.r.push(col(0));
        log.offset.push(col(1));
        log.q_r.push(col(2));
        log.tau_ff.push(col(3));
        log.tau_dob.push(col(4));
        log.tau_res.push(col(5));
        log.tau_rip.push(if log.has_tau_rip { col(6) } else { nan });
    }
}

/// Reads the marks file beside `telemetry`, if there is one.
fn marks(log: &mut RunLog, telemetry: &Path) -> Result<(), String> {
    let path = telemetry.with_extension("marks.json");
    if !path.exists() {
        return Ok(());
    }
    let shown = path.display();
    let body = std::fs::read_to_string(&path).map_err(|e| format!("{shown}: {e}"))?;
    let marks: Value = serde_json::from_str(&body).map_err(|e| format!("{shown}: {e}"))?;
    log.has_marks = true;
    let (t0, t1) = (log.t[0], log.t[log.t.len() - 1]);
    let list = match marks.get("segments") {
        None | Some(Value::Null) => &Vec::new(),
        Some(Value::Array(a)) => a,
        Some(_) => return Err(format!("{shown}: segments is not a list")),
    };
    for (k, seg) in list.iter().enumerate() {
        let kind = seg.get("kind").and_then(Value::as_str).unwrap_or("");
        if !KINDS.contains(&kind) {
            return Err(format!(
                "{shown}: segment {k} has kind {:?}",
                seg.get("kind")
            ));
        }
        let ns = |key: &str| {
            seg.get(key)
                .and_then(Value::as_f64)
                .map(|v| v * 1e-9 - log.unix_offset)
                .ok_or_else(|| format!("{shown}: segment {k} has no {key}"))
        };
        let (start, end) = (ns("start_unix_ns")?, ns("end_unix_ns")?);
        let label = seg.get("label").map_or_else(String::new, text);
        if !(t0 - 1.0 <= start && start <= end && end <= t1 + 1.0) {
            return Err(format!(
                "{shown}: segment {k} ({label}) runs {start:.2} to {end:.2} s on the daemon's \
                 clock, outside its ticks ({t0:.2} to {t1:.2} s): the marks are not this \
                 telemetry's"
            ));
        }
        log.segments.push(Segment {
            start_t: start,
            end_t: end,
            kind: kind.to_string(),
            label,
        });
    }
    let empty = Value::Object(Default::default());
    let profile = log
        .header
        .get("profile")
        .filter(|p| !p.is_null())
        .unwrap_or(&empty);
    if let Some(p) = marks.get("profile").filter(|p| !p.is_null()) {
        if !same(p, profile) {
            return Err(format!(
                "{shown}: the plan was checked against another profile than the daemon ran"
            ));
        }
    }
    log.plan = marks.get("plan").map_or_else(String::new, text);
    if let Some(Value::Object(m)) = marks.get("records") {
        log.records = m.iter().map(|(k, v)| (k.clone(), text(v))).collect();
    }
    log.cut = marks.get("cut").filter(|c| !c.is_null()).cloned();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A scratch directory that goes away at the end of the test.
    struct Dir(std::path::PathBuf);
    impl Dir {
        fn new() -> Dir {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let d = std::env::temp_dir().join(format!("runlog-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Dir(d)
        }
        /// Writes `run.jsonl` and, if given, `run.marks.json`; returns the first path.
        fn put(&self, tel: &str, marks: Option<&str>) -> std::path::PathBuf {
            let p = self.0.join("run.jsonl");
            std::fs::write(&p, tel).unwrap();
            if let Some(m) = marks {
                std::fs::write(self.0.join("run.marks.json"), m).unwrap();
            }
            p
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn header() -> String {
        json!({"k": "header", "version": 1, "profile": {"control_rate_hz": 200}}).to_string()
    }
    fn lrow(t: f64) -> String {
        let seven = |x: f64| vec![x; 7];
        json!({"k": "l", "t": t, "tick": (t * 200.0).round() as i64, "clamped": false,
            "q": seven(t), "dq": seven(1.0), "tau": seven(2.0), "temp": seven(30.0),
            "fault_bits": [0, 0, 0, 0, 0, 0, 0x8001_0003u32],
            "feedback_age": seven(0.001), "cmd_pos": seven(t), "cmd_vel": seven(0.0),
            "cmd_kp": seven(30.0), "cmd_kd": seven(2.0), "cmd_tau": seven(0.5)})
        .to_string()
    }
    fn trow(t: f64, gate: f64) -> String {
        let six = |x: f64| vec![x; 6];
        json!({"k": "t", "tick_t": t, "gate": gate, "r": six(t), "offset": six(0.1),
            "q_r": six(t + 1.0), "tau_ff": six(1.0), "tau_dob": six(2.0), "tau_res": six(3.0),
            "tau_rip": six(4.0), "residual_skips": 5})
        .to_string()
    }
    fn drain(t: f64, unix_s: f64) -> String {
        json!({"k": "d", "unix_ns": (unix_s * 1e9) as u64, "t": t,
            "dropped_loop": 2, "dropped_trk": 1})
        .to_string()
    }
    fn text(lines: &[String]) -> String {
        lines.join("\n") + "\n"
    }
    /// Ticks 1.0, 1.005, 1.01 with their tracking rows; the drain pairs t = 1.01 with unix 1001.01.
    fn normal() -> String {
        text(&[
            header(),
            json!({"k": "m", "mode": "holding", "unix_ns": 1_000_500_000_000u64}).to_string(),
            lrow(1.0),
            lrow(1.005),
            lrow(1.01),
            trow(1.0, 1.0),
            trow(1.005, 0.5),
            trow(1.01, 1.0),
            drain(1.01, 1001.01),
            drain(1.01, 1001.02),
        ])
    }
    fn marks(segs: Value) -> String {
        json!({"schema": "maker-arm-lab/daemon-marks/1", "plan": "p.json", "interface": "can0",
            "profile": {"control_rate_hz": 200.0}, "segments": segs,
            "records": {"note": "hello"}, "cut": {"reason": "stop"}})
        .to_string()
    }
    fn seg(kind: &str, a: f64, b: f64) -> Value {
        json!({"kind": kind, "label": "s", "start_unix_ns": (a * 1e9) as u64,
            "end_unix_ns": (b * 1e9) as u64})
    }
    fn err(tel: &str, m: Option<&str>) -> String {
        let d = Dir::new();
        read(&d.put(tel, m)).unwrap_err()
    }

    #[test]
    fn a_normal_run_joins_and_moves_the_marks_to_the_daemons_clock() {
        let d = Dir::new();
        let m = marks(json!([seg("traj", 1000.0, 1000.02)]));
        let log = read(&d.put(&normal(), Some(&m))).unwrap();
        assert_eq!(log.name, "run");
        assert_eq!(log.t, [1.0, 1.005, 1.01]);
        assert_eq!(log.tick, [200, 201, 202]);
        assert_eq!(log.q[1][3], 1.005);
        assert_eq!(log.fault_bits[0][6], 3);
        assert_eq!(log.joined, [true; 3]);
        assert_eq!(log.gate, [1.0, 0.5, 1.0]);
        assert_eq!(log.q_r[1], [2.005; 6]);
        assert_eq!(log.tau_rip[0], [4.0; 6]);
        assert!(log.has_tau_rip);
        assert_eq!(log.residual_skips[0], 5.0);
        assert_eq!(log.trk_rows, 3);
        assert_eq!((log.dropped_loop, log.dropped_trk), (4, 2));
        assert!((log.unix_offset - 1000.0).abs() < 1e-6);
        assert!((log.clock_spread - 0.01).abs() < 1e-6);
        assert_eq!(log.segments.len(), 1);
        assert!((log.segments[0].start_t - 0.0).abs() < 1e-6);
        assert_eq!(log.segments[0].kind, "traj");
        assert!(log.has_marks);
        assert_eq!(log.records, [("note".to_string(), "hello".to_string())]);
        assert_eq!(log.cut, Some(json!({"reason": "stop"})));
        assert_eq!(log.plan, "p.json");
        assert_eq!(log.modes[0].0, "holding");
        assert!((log.modes[0].1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_loop_row_with_no_tracking_row_is_not_joined() {
        let d = Dir::new();
        let tel = text(&[
            header(),
            lrow(1.0),
            lrow(1.005),
            trow(1.0, 1.0),
            drain(1.0, 1001.0),
        ]);
        let log = read(&d.put(&tel, None)).unwrap();
        assert_eq!(log.joined, [true, false]);
        assert_eq!(log.gate[0], 1.0);
        assert!(log.gate[1].is_nan() && log.q_r[1][0].is_nan() && log.tau_rip[1][5].is_nan());
        assert!(!log.has_marks && log.segments.is_empty());
    }

    #[test]
    fn tracking_rows_out_of_order_still_join_on_time() {
        let d = Dir::new();
        let tel = text(&[
            header(),
            lrow(1.0),
            lrow(1.005),
            trow(1.005, 0.5),
            trow(1.0, 1.0),
            drain(1.005, 1001.0),
        ]);
        let log = read(&d.put(&tel, None)).unwrap();
        assert_eq!(log.joined, [true, true]);
        assert_eq!(log.gate, [1.0, 0.5]);
    }

    #[test]
    fn a_null_and_a_short_row_are_nan() {
        let d = Dir::new();
        let mut l: Value = serde_json::from_str(&lrow(1.0)).unwrap();
        l["feedback_age"][0] = Value::Null;
        l["cmd_kp"] = json!([30.0, 30.0, 30.0, 30.0, 30.0, 30.0]);
        let tel = text(&[header(), l.to_string(), drain(1.0, 1001.0)]);
        let log = read(&d.put(&tel, None)).unwrap();
        assert!(log.feedback_age[0][0].is_nan() && log.feedback_age[0][1] == 0.001);
        assert!(log.cmd_kp[0][6].is_nan() && log.cmd_kp[0][5] == 30.0);
    }

    #[test]
    fn a_cut_last_line_is_dropped_and_a_bad_middle_line_is_an_error() {
        let d = Dir::new();
        let ok = text(&[header(), lrow(1.0), drain(1.0, 1001.0)]);
        let log = read(&d.put(&format!("{ok}{{\"k\": \"l\", \"t\""), None)).unwrap();
        assert_eq!(log.t.len(), 1);
        let e = err(&format!("{}\n{{bad\n{}\n", header(), lrow(1.0)), None);
        assert!(e.contains("run.jsonl") && e.contains("line 2"), "{e}");
        let e = err(&format!("{}\n{{\"k\": \"x\"}}\n", header()), None);
        assert!(e.contains("line 2") && e.contains("kind"), "{e}");
    }

    #[test]
    fn a_file_without_a_header_a_loop_row_or_a_clock_pair_is_an_error() {
        let e = err(&text(&[lrow(1.0), drain(1.0, 1001.0)]), None);
        assert!(e.contains("no header line"), "{e}");
        let e = err(&text(&[header(), drain(1.0, 1001.0)]), None);
        assert!(e.contains("no loop tick"), "{e}");
        let no_t = json!({"k": "d", "unix_ns": 5u64, "t": null}).to_string();
        let e = err(&text(&[header(), lrow(1.0), no_t]), None);
        assert!(e.contains("no drain carries a clock pair"), "{e}");
    }

    #[test]
    fn the_marks_must_belong_to_the_telemetry() {
        let e = err(
            &normal(),
            Some(&marks(json!([seg("traj", 1100.0, 1101.0)]))),
        );
        assert!(
            e.contains("segment 0") && e.contains("not this telemetry's"),
            "{e}"
        );
        let e = err(
            &normal(),
            Some(&marks(json!([seg("dance", 1000.0, 1000.01)]))),
        );
        assert!(e.contains("segment 0") && e.contains("dance"), "{e}");
        let other = json!({"segments": [], "profile": {"control_rate_hz": 100.0}}).to_string();
        let e = err(&normal(), Some(&other));
        assert!(e.contains("another profile"), "{e}");
        // 200 against 200.0 is no mismatch (`marks` writes 200.0, the header 200).
        let d = Dir::new();
        assert!(read(&d.put(&normal(), Some(&marks(json!([]))))).is_ok());
        let e = err(&normal(), Some("{not json"));
        assert!(e.contains("run.marks.json"), "{e}");
    }

    #[test]
    fn an_older_daemon_has_no_tau_rip() {
        let d = Dir::new();
        let mut t: Value = serde_json::from_str(&trow(1.0, 1.0)).unwrap();
        t.as_object_mut().unwrap().remove("tau_rip");
        let tel = text(&[header(), lrow(1.0), t.to_string(), drain(1.0, 1001.0)]);
        let log = read(&d.put(&tel, None)).unwrap();
        assert!(!log.has_tau_rip && log.joined[0]);
        assert!(log.tau_rip[0][0].is_nan() && log.tau_ff[0][0] == 1.0);
    }
}
