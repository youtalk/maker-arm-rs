//! `maker-arm-cli run`: plays a plan on a serve daemon as its command client, and writes the
//! marks file that `runlog` joins to the daemon's telemetry. It is the port of the lab's
//! `real/daemon_run.py` and `scripts/real_daemon_run.py`, with the daemon's socket in place of
//! ROS 2.
//!
//! The run never enables and never releases. From Activate on, it sends one Command every
//! 10 ms on a monotonic schedule and reads the reply to each. The seventh value of every
//! command is `--jaw`, or the jaw position measured at Activate when no `--jaw` is given. It is
//! the position of one jaw in m, half the gap between the jaws, as the daemon reports it. The
//! run stops on a daemon fault, a refused row, a hot motor, a lost
//! daemon, the end of the input at a prompt and a signal. On every path after Activate it
//! sends Deactivate, so the daemon holds the last row.

use crate::serve::{self, log, mode_name, say, JUMP_MAX_RAD};
use crate::telemetry::unix_ns;
use maker_arm_cli::files::profile_from_json;
use maker_arm_cli::plan::{self, Segment};
use maker_arm_cli::wire::{self, ClientFrame, Mode, Op, Role, StateFrame, WireError};
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

pub(crate) const START_TEMP_C: f64 = 45.0; // INITIAL: the lab's MS5 daemon amendment
pub(crate) const STOP_TEMP_C: f64 = 60.0; // INITIAL: the lab's MS5 daemon amendment
const MARKS_SCHEMA: &str = "maker-arm/marks/1";
/// One command per period: `plan::SEND_EVERY` rows of `plan::DT`.
const PERIOD_NS: u64 = 10_000_000;
const PERIOD: Duration = Duration::from_nanos(PERIOD_NS);
/// A reply that does not come within this cuts the run.
const REPLY_TIMEOUT: Duration = Duration::from_millis(500);
/// s: a walk ends with this long at its target, outside its mark (`daemon_run.SETTLE_S`).
const SETTLE_S: f64 = 0.5;
/// rad: a measured pose further than this from `--home` is refused.
const HOME_MAX_RAD: f64 = 0.6;
const PARK_LABEL: &str = "park";

/// Set by the SIGINT, SIGTERM and SIGHUP handler, read before every command.
static SIGNALED: AtomicBool = AtomicBool::new(false);

type Row6 = [f64; 6];

pub struct Options {
    pub plan: PathBuf,
    pub profile: PathBuf,
    pub marks: PathBuf,
    pub interface: String,
    pub socket: Option<PathBuf>,
    pub home: Option<Row6>,
    pub park: Option<Row6>,
    /// m, the seventh value of every command: the position of one jaw, half the gap. None keeps
    /// the position measured at Activate.
    pub jaw: Option<f64>,
    pub v_max: f64,
    pub a_max: f64,
    pub start_temp: f64,
    pub stop_temp: f64,
    pub yes: bool,
}

/// Six joint angles `q1,..,q6` in rad, for `--home` and `--park`.
pub(crate) fn parse_pose(text: &str) -> Result<Row6, String> {
    let v: Option<Vec<f64>> = text.split(',').map(|s| s.trim().parse().ok()).collect();
    match v.map(<Row6>::try_from) {
        Some(Ok(q)) if q.iter().all(|x| x.is_finite()) => Ok(q),
        _ => Err(format!("{text:?} is not six numbers \"q1,..,q6\"")),
    }
}

/// Why a run ends early: a token reason, as the lab's `RunFailure`, and the detail.
#[derive(Debug)]
struct Cut {
    reason: &'static str,
    detail: String,
}

fn cut(reason: &'static str, detail: String) -> Cut {
    Cut { reason, detail }
}

/// The largest joint difference of two rows. NaN if either holds a NaN.
fn step(a: &Row6, b: &Row6) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, |m, d| if d > m || d.is_nan() { d } else { m })
}

/// The hottest motor that answers (`f64::max` skips a NaN). NaN if none answers.
fn hottest(temp: &[f64; 7]) -> f64 {
    temp.iter().copied().fold(f64::NAN, f64::max)
}

/// What the sender does for one step of the plan.
#[derive(Debug, PartialEq)]
enum Piece {
    /// One row per tick, marked as `(kind, label)`. The settle after a walk has no mark.
    Rows {
        mark: Option<(&'static str, String)>,
        rows: Vec<Row6>,
    },
    /// The last row, one per tick, until the next input line.
    Prompt { text: String, record: String },
}

/// Ticks of `PERIOD` in `seconds`, at least one.
fn ticks(seconds: f64) -> usize {
    (seconds * 1e9 / PERIOD_NS as f64).round().max(1.0) as usize
}

/// The walk to `target` (`_Run.walk`). No pieces when no joint is more than `AT_START_RAD`
/// away. Else the minimum-jerk rows and the target, marked `approach`, then `SETTLE_S` at the
/// target outside the mark.
fn walk(from: Row6, target: Row6, label: &str) -> Vec<Piece> {
    if step(&from, &target) <= plan::AT_START_RAD {
        return Vec::new();
    }
    let mut rows = plan::approach_rows(&from, &target, plan::APPROACH_SPEED_RAD_S);
    rows.push(target);
    vec![
        Piece::Rows {
            mark: Some(("approach", label.to_string())),
            rows: plan::send_rows(&rows),
        },
        Piece::Rows {
            mark: None,
            rows: vec![target; ticks(SETTLE_S)],
        },
    ]
}

/// The pieces of one plan segment from `last`, the last row sent. The plan's `grip` column is
/// never sent.
fn pieces(last: Row6, seg: &Segment) -> Vec<Piece> {
    match seg {
        Segment::Hold { seconds } => vec![Piece::Rows {
            mark: Some(("hold", String::new())),
            rows: vec![last; ticks(*seconds)],
        }],
        Segment::Traj { label, traj } => {
            let mut p = walk(last, traj.q[0], label);
            p.push(Piece::Rows {
                mark: Some(("traj", label.clone())),
                rows: plan::send_rows(&traj.q),
            });
            p
        }
        Segment::Prompt { text, record } => vec![Piece::Prompt {
            text: text.clone(),
            record: record.clone(),
        }],
    }
}

/// The marks file: created at the start (a path that exists is refused), then rewritten whole
/// after every change, through a temp file and a rename.
struct Marks {
    path: PathBuf,
    data: Value,
}

impl Marks {
    fn create(path: &Path, plan: &Path, interface: &str, profile: Value) -> Result<Marks, String> {
        let m = Marks {
            path: path.to_path_buf(),
            data: json!({
                "schema": MARKS_SCHEMA,
                "plan": plan.display().to_string(),
                "interface": interface,
                "profile": profile,
                "segments": [],
                "records": {},
                "cut": null,
            }),
        };
        std::fs::File::create_new(path)
            .and_then(|mut f| f.write_all(m.text().as_bytes()))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(m)
    }

    fn text(&self) -> String {
        serde_json::to_string_pretty(&self.data).expect("JSON values serialize") + "\n"
    }

    fn save(&self) -> Result<(), String> {
        let mut tmp = self.path.clone().into_os_string();
        tmp.push(".tmp");
        std::fs::write(&tmp, self.text())
            .and_then(|()| std::fs::rename(&tmp, &self.path))
            .map_err(|e| format!("{}: {e}", self.path.display()))
    }

    fn segment(
        &mut self,
        kind: &str,
        label: &str,
        start_ns: u64,
        end_ns: u64,
    ) -> Result<(), String> {
        if let Some(list) = self.data["segments"].as_array_mut() {
            list.push(json!({
                "kind": kind,
                "label": label,
                "start_unix_ns": start_ns,
                "end_unix_ns": end_ns,
            }));
        }
        self.save()
    }

    fn cut(&mut self, c: &Cut) -> Result<(), String> {
        self.data["cut"] = json!({"unix_ns": unix_ns(), "reason": c.reason, "detail": c.detail});
        self.save()
    }

    fn count(&self) -> usize {
        self.data["segments"].as_array().map_or(0, Vec::len)
    }
}

/// The command connection.
struct Link {
    stream: UnixStream,
    seq: u32,
    /// Activate was sent and no Deactivate since.
    active: bool,
}

fn reply_error(e: WireError) -> String {
    match e {
        WireError::Io(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ) =>
        {
            format!("no reply within {REPLY_TIMEOUT:?}")
        }
        WireError::Io(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
            "the daemon closed the connection".into()
        }
        e => format!("the daemon's reply: {e}"),
    }
}

impl Link {
    fn connect(socket: &Path) -> Result<Link, String> {
        let stream = serve::connect(socket, Role::Command)?;
        stream
            .set_read_timeout(Some(REPLY_TIMEOUT))
            .map_err(|e| e.to_string())?;
        Ok(Link {
            stream,
            seq: 0,
            active: false,
        })
    }

    /// Sends `f`, whose seq is `self.seq`, and reads the reply to it. One late reply to an
    /// earlier frame, after a timeout, is skipped.
    fn exchange(&mut self, f: &ClientFrame) -> Result<StateFrame, String> {
        self.stream
            .write_all(&wire::encode_client(f))
            .map_err(|e| format!("the socket: {e}"))?;
        for _ in 0..2 {
            let s = wire::read_state(&mut self.stream).map_err(reply_error)?;
            if s.seq == self.seq {
                return Ok(s);
            }
        }
        Err("the daemon's replies answer other frames".into())
    }

    fn control(&mut self, op: Op) -> Result<StateFrame, String> {
        self.seq = self.seq.wrapping_add(1);
        self.exchange(&ClientFrame::Control { seq: self.seq, op })
    }

    fn command(&mut self, q: [f64; 7]) -> Result<StateFrame, String> {
        self.seq = self.seq.wrapping_add(1);
        self.exchange(&ClientFrame::Command { seq: self.seq, q })
    }

    fn activate(&mut self) -> Result<StateFrame, String> {
        // Set first: a lost reply does not mean the daemon did not activate.
        self.active = true;
        self.control(Op::Activate)
    }

    /// The exit step on every path after Activate: Deactivate, so the daemon holds the last
    /// row in a clean state. Before Activate and after the first call it does nothing. `run`
    /// calls it, and the drop calls it again for a panic.
    fn deactivate(&mut self) -> Result<(), String> {
        if !std::mem::take(&mut self.active) {
            return Ok(());
        }
        let s = self.control(Op::Deactivate)?;
        if s.mode != Mode::Holding {
            return Err(format!(
                "the daemon answered the Deactivate with {}",
                mode_name(s.mode)
            ));
        }
        say("deactivated: the daemon holds the last row");
        Ok(())
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        if let Err(e) = self.deactivate() {
            log(&format!("Deactivate: {e}"));
        }
    }
}

/// The sender: one Command per `PERIOD` from Activate on, each at its absolute deadline.
struct Feed<'a> {
    link: &'a mut Link,
    jaw: f64,
    stop_temp: f64,
    /// The deadline of tick 0, and its unix time in ns.
    start: Instant,
    start_ns: u64,
    /// Ticks sent.
    k: u32,
    last: Row6,
    /// The daemon's refused count at Activate.
    refused: u32,
    /// A command was taken.
    took: bool,
}

impl Feed<'_> {
    /// Activates and returns the measured pose. A mark's times come from the deadlines of its
    /// rows, mapped to unix time here, once.
    fn activate(&mut self) -> Result<Row6, Cut> {
        let s = self.link.activate().map_err(|e| cut("daemon", e))?;
        (self.start, self.start_ns) = (Instant::now(), unix_ns());
        self.refused = s.refused;
        self.last = std::array::from_fn(|j| s.q[j]);
        if self.jaw.is_nan() {
            self.jaw = s.q[6];
        }
        if !(self.last.iter().all(|x| x.is_finite()) && self.jaw.is_finite()) {
            return Err(cut(
                "daemon",
                format!(
                    "the measured pose is not finite: {:?}, jaw {}",
                    self.last, self.jaw
                ),
            ));
        }
        self.watch(&s)?;
        Ok(self.last)
    }

    /// The unix time of the next deadline, ns.
    fn due_ns(&self) -> u64 {
        self.start_ns + u64::from(self.k) * PERIOD_NS
    }

    fn watch(&self, s: &StateFrame) -> Result<(), Cut> {
        if s.refused > self.refused {
            return Err(cut(
                "daemon",
                format!("the daemon refused a row (refused {})", s.refused),
            ));
        }
        if !matches!(s.mode, Mode::Following | Mode::Holding) {
            return Err(cut(
                "daemon",
                format!("mode {}, fault {}", mode_name(s.mode), s.fault),
            ));
        }
        let hot = hottest(&s.temp);
        if hot.partial_cmp(&self.stop_temp) != Some(std::cmp::Ordering::Less) {
            return Err(cut(
                "temperature",
                format!("{hot:.1} C, limit {:.1} C", self.stop_temp),
            ));
        }
        Ok(())
    }

    /// Sends `row` at its deadline and checks the reply. A late tick does not shift the later
    /// deadlines. A row that the daemon would refuse is not sent.
    fn send(&mut self, row: Row6) -> Result<(), Cut> {
        let d = step(&self.last, &row);
        if d.is_nan() || d > JUMP_MAX_RAD {
            return Err(cut(
                "plan",
                format!(
                    "a row {d} rad from the last row sent, more than the daemon's \
                     {JUMP_MAX_RAD} rad: not sent"
                ),
            ));
        }
        if let Some(wait) = (self.start + PERIOD * self.k).checked_duration_since(Instant::now()) {
            std::thread::sleep(wait);
        }
        if SIGNALED.load(Ordering::Relaxed) {
            return Err(cut("interrupted", "SIGINT, SIGTERM or SIGHUP".into()));
        }
        let mut q = [self.jaw; 7];
        q[..6].copy_from_slice(&row);
        let s = self.link.command(q).map_err(|e| cut("daemon", e))?;
        self.k += 1;
        self.last = row;
        self.watch(&s)?;
        // An Activate that found no pose to hold leaves the daemon holding: it ignores commands.
        if !self.took && s.mode != Mode::Following {
            return Err(cut(
                "daemon",
                format!(
                    "the daemon did not take the first command: mode {}",
                    mode_name(s.mode)
                ),
            ));
        }
        self.took = true;
        Ok(())
    }

    /// Sends `rows` and returns the unix times of the first deadline and of one period after
    /// the last.
    fn rows(&mut self, rows: &[Row6]) -> Result<(u64, u64), Cut> {
        let start = self.due_ns();
        for r in rows {
            self.send(*r)?;
        }
        Ok((start, self.due_ns()))
    }

    /// Plays `pieces` and marks each one.
    fn play(
        &mut self,
        marks: &mut Marks,
        input: &Receiver<String>,
        pieces: &[Piece],
    ) -> Result<(), Cut> {
        let marked = |r: Result<(), String>| r.map_err(|e| cut("marks", e));
        for p in pieces {
            match p {
                Piece::Rows { mark, rows } => {
                    let (start, end) = self.rows(rows)?;
                    if let Some((kind, label)) = mark {
                        marked(marks.segment(kind, label, start, end))?;
                    }
                }
                Piece::Prompt { text, record } => {
                    // Only a line typed after the question answers it.
                    while input.try_recv().is_ok() {}
                    say(&format!(
                        "{text}\n(type the answer for '{record}', then Enter)"
                    ));
                    let start = self.due_ns();
                    let line = loop {
                        self.send(self.last)?;
                        match input.try_recv() {
                            Ok(line) => break line,
                            Err(TryRecvError::Empty) => {}
                            Err(TryRecvError::Disconnected) => {
                                return Err(cut(
                                    "end_of_input",
                                    format!("the input ended at prompt '{record}'"),
                                ))
                            }
                        }
                    };
                    marks.data["records"][record] = json!(line.trim_end_matches(['\r', '\n']));
                    marked(marks.segment("prompt", record, start, self.due_ns()))?;
                }
            }
        }
        Ok(())
    }
}

/// The operator's lines, read on their own thread, so a slow or missing answer never delays a
/// command. The channel ends with the input.
fn read_input() -> Receiver<String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                return;
            }
        }
    });
    rx
}

/// Step 1, before any socket: the marks path, the profile, the plan, the ceilings, the step
/// of every sent trajectory row, and `--home` and `--park` inside the limits.
fn prepare(o: &Options) -> Result<(Value, Vec<Segment>), Cut> {
    if o.marks.exists() {
        return Err(cut(
            "marks",
            format!("{} exists; nothing is ever overwritten", o.marks.display()),
        ));
    }
    let refuse = |e: String| cut("plan", e);
    let at = |e: String| refuse(format!("{}: {e}", o.profile.display()));
    let bytes = std::fs::read(&o.profile).map_err(|e| at(e.to_string()))?;
    let profile: Value = serde_json::from_slice(&bytes).map_err(|e| at(e.to_string()))?;
    let config = profile_from_json(&profile, &o.interface).map_err(at)?;
    for (flag, x) in [("--v-max", o.v_max), ("--a-max", o.a_max)] {
        if !(x.is_finite() && x > 0.0) {
            return Err(refuse(format!("{flag} {x} is not a positive number")));
        }
    }
    if let Some(jaw) = o.jaw.filter(|j| !j.is_finite()) {
        return Err(refuse(format!("--jaw {jaw} is not finite")));
    }
    let segments = plan::load_plan(&o.plan, &config).map_err(refuse)?;
    for seg in &segments {
        if let Segment::Traj { label, traj } = seg {
            plan::check_ceilings(traj, label, o.v_max, o.a_max).map_err(refuse)?;
            let rows = plan::send_rows(&traj.q);
            let jump = |k: usize| {
                let d = step(&rows[k - 1], &rows[k]);
                d.is_nan() || d > JUMP_MAX_RAD
            };
            if let Some(k) = (1..rows.len()).find(|&k| jump(k)) {
                return Err(refuse(format!(
                    "{label}: sent row {k} is more than {JUMP_MAX_RAD} rad from the one before"
                )));
            }
        }
    }
    for (flag, pose) in [("--home", o.home), ("--park", o.park)] {
        for (q, joint) in pose.iter().flatten().zip(&config.joints) {
            let lo = joint.q_lo + plan::TRAJ_MARGIN_RAD;
            let hi = joint.q_hi - plan::TRAJ_MARGIN_RAD;
            if !(lo..=hi).contains(q) {
                return Err(refuse(format!(
                    "{flag}: {} at {q} is outside [{lo:.4}, {hi:.4}]",
                    joint.name
                )));
            }
        }
    }
    Ok((profile, segments))
}

/// Steps 4 to 10: Activate, `--home`, the segments and `--park`.
fn steps(
    feed: &mut Feed,
    marks: &mut Marks,
    input: &Receiver<String>,
    o: &Options,
    segments: &[Segment],
) -> Result<(), Cut> {
    let measured = feed.activate()?;
    if let Some(home) = o.home {
        let d = |j: usize| (measured[j] - home[j]).abs();
        if let Some(j) = (0..6).find(|&j| d(j).is_nan() || d(j) > HOME_MAX_RAD) {
            return Err(cut(
                "home",
                format!(
                    "j{} is {:.3} rad from --home, more than {HOME_MAX_RAD} rad",
                    j + 1,
                    d(j)
                ),
            ));
        }
    }
    // The first row is the pose the daemon holds since the Activate.
    feed.send(measured)?;
    if let Some(home) = o.home {
        feed.play(marks, input, &walk(feed.last, home, "home"))?;
    }
    for (i, seg) in segments.iter().enumerate() {
        let what = match seg {
            Segment::Traj { label, .. } => format!("traj {label}"),
            Segment::Hold { .. } => "hold".into(),
            Segment::Prompt { .. } => "prompt".into(),
        };
        say(&format!("segment {}/{}: {what}", i + 1, segments.len()));
        feed.play(marks, input, &pieces(feed.last, seg))?;
    }
    if let Some(park) = o.park {
        feed.play(marks, input, &walk(feed.last, park, PARK_LABEL))?;
    }
    Ok(())
}

/// `maker-arm-cli run`. The one owner of the connection: every path after Activate ends in
/// `Link::deactivate`.
pub fn run(o: &Options) -> Result<(), String> {
    let fail = |c: Cut| format!("{}: {}", c.reason, c.detail);
    let (profile, segments) = prepare(o).map_err(fail)?;
    let socket = serve::socket_path(&o.interface, o.socket.as_deref());
    let mut link = Link::connect(&socket).map_err(|e| format!("daemon: {e}"))?;
    let now = link
        .control(Op::Poll)
        .map_err(|e| format!("daemon: {e}; is another command client connected?"))?;
    if !matches!(now.mode, Mode::Following | Mode::Holding) {
        return Err(format!(
            "daemon: mode {}: enable the arm first",
            mode_name(now.mode)
        ));
    }
    let hot = hottest(&now.temp);
    if hot.partial_cmp(&o.start_temp) != Some(std::cmp::Ordering::Less) {
        return Err(format!(
            "temperature: {hot:.1} C, limit {:.1} C",
            o.start_temp
        ));
    }
    let input = read_input();
    if !o.yes {
        let pose = |q: Option<Row6>, none: &str| q.map_or(none.to_string(), |q| format!("{q:?}"));
        say(&format!(
            "plan {}: {} segments\nhome: {}\npark: {}\ntype yes to move the arm:",
            o.plan.display(),
            segments.len(),
            pose(o.home, "none: the run starts where the arm is"),
            pose(o.park, "none: the arm stays where the plan ends"),
        ));
        if !matches!(input.recv(), Ok(line) if line.trim() == "yes") {
            return Err("confirm: not confirmed".into());
        }
    }
    let mut marks = Marks::create(&o.marks, &o.plan, &o.interface, profile)
        .map_err(|e| format!("marks: {e}"))?;
    if let Err(e) = ctrlc::set_handler(|| SIGNALED.store(true, Ordering::Relaxed)) {
        log(&format!(
            "WARNING: no SIGINT/SIGTERM handler ({e}); a signal ends the run without a \
             Deactivate, and the daemon holds as for a client that left"
        ));
    }
    let mut feed = Feed {
        link: &mut link,
        // Without --jaw, Activate sets it to the measured gap.
        jaw: o.jaw.unwrap_or(f64::NAN),
        stop_temp: o.stop_temp,
        start: Instant::now(),
        start_ns: 0,
        k: 0,
        last: [0.0; 6],
        refused: 0,
        took: false,
    };
    let played = match steps(&mut feed, &mut marks, &input, o, &segments) {
        Ok(()) => {
            if o.park.is_none() {
                say("no --park: the arm stays where it is");
            }
            Ok(())
        }
        Err(mut c) => {
            if let Err(e) = marks.cut(&c) {
                c.detail = format!("{}; the cut is not in the marks: {e}", c.detail);
            }
            match o.park {
                Some(park) if c.reason == "temperature" => {
                    // A few seconds more of torque cost less than a fall.
                    feed.stop_temp = f64::INFINITY;
                    say("walking to --park with the temperature watch off");
                    if let Err(e) =
                        feed.play(&mut marks, &input, &walk(feed.last, park, PARK_LABEL))
                    {
                        c.detail = format!("{}; no park: {}: {}", c.detail, e.reason, e.detail);
                    }
                }
                _ => say("the arm holds where it is"),
            }
            Err(c)
        }
    };
    let closed = link.deactivate();
    let whole = format!("{} whole segments in {}", marks.count(), o.marks.display());
    match (played, closed) {
        (Ok(()), Ok(())) => {
            say(
                &json!({"marks": o.marks.display().to_string(), "segments": marks.count()})
                    .to_string(),
            );
            Ok(())
        }
        (Ok(()), Err(e)) => Err(format!("daemon: Deactivate: {e} ({whole})")),
        (Err(c), closed) => {
            let also = closed
                .err()
                .map_or(String::new(), |e| format!("; Deactivate: {e}"));
            Err(format!("{}: {}{also} ({whole})", c.reason, c.detail))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use maker_arm_cli::plan::Traj;

    const START: Row6 = [0.0, -1.57, 1.57, 0.065, 0.0, 0.0];

    /// `seconds` of 200 Hz rows from `from`, joint 1 out by `amp` and back, at rest at both ends.
    fn bump(from: Row6, amp: f64, seconds: f64) -> Traj {
        let n = (seconds * plan::CONTROL_HZ).round() as usize + 1;
        let t: Vec<f64> = (0..n).map(|i| i as f64 * plan::DT).collect();
        let q = t
            .iter()
            .map(|t| {
                let mut r = from;
                r[0] += amp * 0.5 * (1.0 - (std::f64::consts::TAU * t / seconds).cos());
                r
            })
            .collect();
        Traj {
            grip: vec![0.0; n],
            t,
            q,
        }
    }

    fn label(p: &Piece) -> Option<(String, String)> {
        match p {
            Piece::Rows { mark, .. } => mark.as_ref().map(|(k, l)| (k.to_string(), l.clone())),
            Piece::Prompt { record, .. } => Some(("prompt".into(), record.clone())),
        }
    }

    #[test]
    fn the_schedule_walks_plays_holds_and_never_steps_past_the_daemons_jump() {
        assert_eq!(PERIOD_NS as f64 * 1e-9, plan::SEND_EVERY as f64 * plan::DT);
        let mut away = START;
        away[2] += 0.3;
        let a = bump(away, 0.2, 1.0);
        let b = bump(*a.q.last().unwrap(), 0.1, 0.5);
        let segments = [
            Segment::Hold { seconds: 0.2 },
            Segment::Traj {
                label: "a.npz".into(),
                traj: a.clone(),
            },
            Segment::Traj {
                label: "b.npz".into(),
                traj: b,
            },
            Segment::Prompt {
                text: "push".into(),
                record: "r1".into(),
            },
        ];
        let mut last = START;
        let mut all = vec![START];
        let mut marks = Vec::new();
        let mut put = |p: Vec<Piece>, last: &mut Row6| {
            for piece in &p {
                if let Piece::Rows { rows, .. } = piece {
                    all.extend(rows);
                    *last = *rows.last().unwrap();
                }
                marks.extend(label(piece));
            }
            p
        };
        let hold = put(pieces(last, &segments[0]), &mut last);
        let walked = put(pieces(last, &segments[1]), &mut last);
        put(pieces(last, &segments[2]), &mut last);
        put(pieces(last, &segments[3]), &mut last);
        put(walk(last, START, PARK_LABEL), &mut last);
        let names: Vec<(&str, &str)> = marks
            .iter()
            .map(|(k, l)| (k.as_str(), l.as_str()))
            .collect();
        // The second file starts where the first ended: no walk.
        assert_eq!(
            names,
            [
                ("hold", ""),
                ("approach", "a.npz"),
                ("traj", "a.npz"),
                ("traj", "b.npz"),
                ("prompt", "r1"),
                ("approach", PARK_LABEL)
            ]
        );
        assert!(matches!(&hold[0], Piece::Rows { rows, .. } if *rows == vec![START; 20]));
        let Piece::Rows { rows: approach, .. } = &walked[0] else {
            panic!("{walked:?}")
        };
        assert_eq!((approach[0], *approach.last().unwrap()), (START, away));
        // 0.3 rad at 0.16 rad/s: 1.875 s of 200 Hz rows, then the target, every second one sent.
        assert_eq!(approach.len(), 189);
        assert!(matches!(&walked[1], Piece::Rows { mark: None, rows } if *rows == vec![away; 50]));
        assert!(matches!(&walked[2], Piece::Rows { rows, .. } if *rows == plan::send_rows(&a.q)));
        assert_eq!(last, START);
        let worst = all
            .windows(2)
            .map(|w| step(&w[0], &w[1]))
            .fold(0.0, f64::max);
        assert!(worst <= JUMP_MAX_RAD, "{worst}");
        // Within AT_START_RAD of the target there is no walk and no mark.
        let mut near = START;
        near[5] += 0.9 * plan::AT_START_RAD;
        assert!(walk(START, near, "x").is_empty());
        assert_eq!((ticks(0.004), ticks(1.0), ticks(10.0)), (1, 100, 1000));
    }

    #[test]
    fn a_row_with_a_nan_is_never_within_a_step_and_a_silent_motor_is_not_the_hottest() {
        let mut nan = START;
        nan[4] = f64::NAN;
        assert!(step(&START, &nan).is_nan() && step(&nan, &START).is_nan());
        let mut temp = [f64::NAN; 7];
        assert!(hottest(&temp).is_nan());
        temp[3] = 41.5;
        temp[6] = 30.0;
        assert_eq!(hottest(&temp), 41.5);
        assert_eq!(parse_pose("0,-0.17,0.16,0,0,0").unwrap()[1], -0.17);
        for bad in ["0,0,0,0,0", "0,0,0,0,0,0,0", "0,0,0,0,0,x", "0,0,0,0,0,nan"] {
            assert!(parse_pose(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_marks_file_is_created_once_and_rewritten_whole() {
        let dir = std::env::temp_dir().join(format!("run-marks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("r.marks.json");
        let profile = json!({"max_velocity": 2.5});
        let mut m = Marks::create(&path, Path::new("p.json"), "sim", profile.clone()).unwrap();
        let again = Marks::create(&path, Path::new("p.json"), "sim", json!({}));
        assert!(again.err().unwrap().contains("r.marks.json"));
        m.segment("hold", "", 10, 20).unwrap();
        m.data["records"]["r1"] = json!("5 N");
        m.segment("prompt", "r1", 20, 30).unwrap();
        m.cut(&cut("temperature", "61.0 C".into())).unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved["schema"], MARKS_SCHEMA);
        assert_eq!(
            (&saved["plan"], &saved["interface"], &saved["profile"]),
            (&json!("p.json"), &json!("sim"), &profile)
        );
        assert_eq!(
            saved["segments"][1],
            json!({"kind": "prompt", "label": "r1", "start_unix_ns": 20, "end_unix_ns": 30})
        );
        assert_eq!(saved["records"], json!({"r1": "5 N"}));
        assert_eq!(saved["cut"]["reason"], "temperature");
        assert!(saved["cut"]["unix_ns"].as_u64().unwrap() > 0);
        assert_eq!(m.count(), 2);
        assert!(!dir.join("r.marks.json.tmp").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
