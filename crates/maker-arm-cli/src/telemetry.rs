//! `serve --telemetry PATH`: every drained tick of the loop and of the tracking controller,
//! as JSON Lines. The first line is the header, and each later line names its kind in `k`:
//! `l` a loop row, `t` a tracking row, `d` one drain (the clock pair and both rings' dropped
//! counts), `m` a mode change. A non-finite value is `null`. A loop row ends with `late`, how
//! long after its deadline the tick started, `work`, how long the tick took, and `reply`, how
//! long each motor's reply took (`null` where none came), all in seconds.
//!
//! The accept loop writes, never the control loop. A write error stops the recording with
//! one log line and leaves the daemon as it was.

use maker_arm::tracking::Telemetry;
use maker_arm::TickRecord;
use serde_json::{json, Value};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Recorder {
    w: BufWriter<File>,
    mode: Option<&'static str>,
    failed: bool,
}

// ponytail: the wall clock, which the lab's marks also use; CLOCK_MONOTONIC through libc if
// a clock step ever lands inside a run.
pub(crate) fn unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}

impl Recorder {
    /// Refuses a path that exists: one daemon life is one file.
    pub fn create(path: &Path, header: &Value) -> Result<Recorder, String> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| format!("--telemetry {}: {e}", path.display()))?;
        let mut r = Recorder {
            w: BufWriter::with_capacity(1 << 16, file),
            mode: None,
            failed: false,
        };
        r.line(header);
        r.flush();
        if r.failed {
            return Err(format!("--telemetry {}: cannot write", path.display()));
        }
        Ok(r)
    }

    fn line(&mut self, v: &Value) {
        if self.failed {
            return;
        }
        let wrote = serde_json::to_writer(&mut self.w, v)
            .map_err(std::io::Error::from)
            .and_then(|()| self.w.write_all(b"\n"));
        self.fail(wrote);
    }

    fn fail(&mut self, r: std::io::Result<()>) {
        if let Err(e) = r {
            self.failed = true;
            eprintln!("telemetry: write failed: {e}; the recording stopped");
        }
    }

    fn flush(&mut self) {
        if !self.failed {
            let r = self.w.flush();
            self.fail(r);
        }
    }

    /// One drain of both rings, flushed: the daemon can exit from another thread at any
    /// time, and the file then ends on a whole line, at most one accept tick short.
    pub fn drain(
        &mut self,
        rows: &[TickRecord],
        dropped: u64,
        trk: &[Telemetry],
        trk_dropped: u64,
    ) {
        if rows.is_empty() && trk.is_empty() && dropped == 0 && trk_dropped == 0 {
            return;
        }
        for r in rows {
            let m = |f: fn(&maker_arm::MotorState) -> f64| -> Vec<f64> {
                r.motors.iter().map(f).collect()
            };
            let c = |f: fn(&maker_arm::JointCommand) -> f64| -> Vec<f64> {
                r.sent.iter().map(f).collect()
            };
            let fault: Vec<u32> = r
                .motors
                .iter()
                .map(|s| s.fault_word | u32::from(s.fault_flag) << 31)
                .collect();
            self.line(&json!({
                "k": "l", "t": r.t, "tick": r.tick, "clamped": r.clamped,
                "q": m(|s| s.position), "dq": m(|s| s.velocity), "tau": m(|s| s.torque),
                "temp": m(|s| s.temperature), "fault_bits": fault,
                "feedback_age": m(|s| s.feedback_age),
                "cmd_pos": c(|j| j.pos), "cmd_vel": c(|j| j.vel), "cmd_kp": c(|j| j.kp),
                "cmd_kd": c(|j| j.kd), "cmd_tau": c(|j| j.tau),
                "late": r.late, "work": r.work, "reply": r.reply,
            }));
        }
        for t in trk {
            self.line(&json!({
                "k": "t", "tick_t": t.tick_t, "gate": t.gate, "r": t.r, "offset": t.offset,
                "q_r": t.q_r, "tau_ff": t.tau_ff, "tau_dob": t.tau_dob, "tau_res": t.tau_res, "tau_rip": t.tau_rip,
                "residual_skips": t.residual_skips,
            }));
        }
        self.line(&json!({
            "k": "d", "unix_ns": unix_ns(), "t": rows.last().map(|r| r.t),
            "dropped_loop": dropped, "dropped_trk": trk_dropped,
        }));
        self.flush();
    }

    /// Writes the mode when it changed.
    pub fn mode(&mut self, name: &'static str) {
        if self.mode != Some(name) {
            self.mode = Some(name);
            self.line(&json!({"k": "m", "mode": name, "unix_ns": unix_ns()}));
            self.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use maker_arm::{JointCommand, MotorState};

    fn lines(path: &Path) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn a_drain_writes_its_rows_and_a_clock_pair_after_the_header() {
        let path = std::env::temp_dir().join(format!("telemetry-{}.jsonl", unix_ns()));
        let mut r = Recorder::create(&path, &json!({"k": "header", "version": 1})).unwrap();
        let mut motor = MotorState::stale();
        motor.position = 0.5;
        let cmd = JointCommand {
            pos: 0.5,
            vel: 0.0,
            kp: 30.0,
            kd: 2.0,
            tau: 0.1,
        };
        let row = TickRecord {
            t: 1.25,
            tick: 250,
            motors: vec![motor; 7],
            sent: vec![cmd; 7],
            clamped: true,
            late: 0.0026,
            work: 0.0031,
            reply: vec![
                0.0004,
                0.0004,
                0.0004,
                0.0004,
                0.0004,
                0.0035,
                f64::INFINITY,
            ],
        };
        let trk = Telemetry {
            tick_t: 1.25,
            gate: 1.0,
            ..Telemetry::default()
        };
        r.mode("holding");
        r.mode("holding"); // unchanged: no second line
        r.drain(&[row], 3, &[trk], 0);
        let v = lines(&path);
        std::fs::remove_file(&path).unwrap();
        let kinds: Vec<&str> = v.iter().map(|x| x["k"].as_str().unwrap()).collect();
        assert_eq!(kinds, ["header", "m", "l", "t", "d"]);
        assert_eq!(v[2]["q"].as_array().unwrap().len(), 7);
        assert_eq!(v[2]["q"][0], 0.5);
        assert_eq!(v[2]["cmd_kp"][6], 30.0);
        assert_eq!(v[2]["clamped"], true);
        assert_eq!(v[2]["late"], 0.0026);
        assert_eq!(v[2]["work"], 0.0031);
        // The sixth motor's reply took 3.5 ms, and the seventh sent none.
        assert_eq!(v[2]["reply"][5], 0.0035);
        assert!(v[2]["reply"][6].is_null());
        // A motor with no feedback yet: the infinite age is null, not a parse error.
        assert!(v[2]["feedback_age"][0].is_null());
        assert_eq!(v[3]["tick_t"], 1.25);
        assert_eq!(v[3]["r"].as_array().unwrap().len(), 6);
        assert_eq!(v[4]["t"], 1.25);
        assert_eq!(v[4]["dropped_loop"], 3);
        assert!(v[4]["unix_ns"].as_u64().unwrap() > 0);
    }

    #[test]
    fn a_path_that_exists_is_refused_by_name() {
        let path = std::env::temp_dir().join(format!("telemetry-x-{}.jsonl", unix_ns()));
        std::fs::write(&path, "kept").unwrap();
        let e = Recorder::create(&path, &json!({})).err().unwrap();
        assert!(
            e.contains("--telemetry") && e.contains("telemetry-x-"),
            "{e}"
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "kept");
        std::fs::remove_file(&path).unwrap();
    }
}
