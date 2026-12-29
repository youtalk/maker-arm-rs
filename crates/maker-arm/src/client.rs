//! The command side of a `maker-arm-cli serve` daemon. [`Link`] is one command connection and
//! its frames. [`DaemonClient`] streams a plan of timed rows over a `Link` on a thread of its
//! own, so a caller that stalls for a while (a policy's forward, a perception call) never leaves
//! the daemon without a command.
//!
//! Both only send targets. Neither enables nor releases the motors: when a client leaves, the
//! daemon holds the arm at the last row.

use crate::tracking::{Plan, Push, Row, ROW};
use crate::wire::{self, ClientFrame, Mode, Op, Role, StateFrame, WireError};
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The daemon makes each command due this far ahead on the loop clock.
pub const LEAD_S: f64 = 0.02; // INITIAL: V2 checks the tracking lag
/// The daemon refuses an arm joint further than this from the last accepted target, after the
/// clamp.
pub const JUMP_MAX_RAD: f64 = 0.05; // INITIAL: 5 rad/s at 100 Hz, the clamp's max_velocity
/// The clients send one command per period.
pub const PERIOD: Duration = Duration::from_millis(10);
/// A reply that does not come within this ends a client's use of the daemon.
pub const REPLY_TIMEOUT: Duration = Duration::from_millis(500);
/// The default of `DaemonClient`'s `max_speed`, rad/s: 0.04 rad a command, inside the daemon's
/// `JUMP_MAX_RAD`.
pub const MAX_SPEED: f64 = 4.0;
/// `DaemonClient::now` is None once the last reply is older than this (s): the vendor's motor
/// watchdog, as `Arm`'s readers use.
const STALE_S: f64 = 0.2;
/// Activate, Deactivate and the first reply come within this, or the caller gets an error.
const ANSWER: Duration = Duration::from_secs(1);

/// `--socket`'s default for `interface`. None without `XDG_RUNTIME_DIR`.
pub fn socket_path(interface: &str) -> Option<PathBuf> {
    std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|d| !d.is_empty())
        .map(|d| PathBuf::from(d).join(format!("maker-arm-{interface}.sock")))
}

/// Connects as `role` and sends the Hello. Without a daemon the error names the socket.
pub fn connect(socket: &Path, role: Role) -> Result<UnixStream, String> {
    let mut s = UnixStream::connect(socket)
        .map_err(|e| format!("no daemon on {}: {e}", socket.display()))?;
    s.set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| e.to_string())?;
    s.write_all(&wire::encode_client(&ClientFrame::Hello(role)))
        .map_err(|e| e.to_string())?;
    Ok(s)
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

/// The command connection.
pub struct Link {
    stream: UnixStream,
    seq: u32,
    /// Activate was sent and no Deactivate since.
    active: bool,
}

impl Link {
    pub fn connect(socket: &Path) -> Result<Link, String> {
        let stream = connect(socket, Role::Command)?;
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

    pub fn poll(&mut self) -> Result<StateFrame, String> {
        self.control(Op::Poll)
    }

    /// Six joints in rad, then the position of one jaw in m.
    pub fn command(&mut self, q: Row) -> Result<StateFrame, String> {
        self.seq = self.seq.wrapping_add(1);
        self.exchange(&ClientFrame::Command { seq: self.seq, q })
    }

    pub fn activate(&mut self) -> Result<StateFrame, String> {
        // Set first: a lost reply does not mean the daemon did not activate.
        self.active = true;
        self.control(Op::Activate)
    }

    /// The exit step on every path after Activate: Deactivate, so the daemon holds the last
    /// row in a clean state. Before Activate and after the first call it does nothing and
    /// returns None.
    pub fn deactivate(&mut self) -> Result<Option<StateFrame>, String> {
        if !std::mem::take(&mut self.active) {
            return Ok(None);
        }
        let s = self.control(Op::Deactivate)?;
        if s.mode != Mode::Holding {
            return Err(format!(
                "the daemon answered the Deactivate with {}",
                s.mode.name()
            ));
        }
        Ok(Some(s))
    }
}

/// For a panic between Activate and Deactivate.
impl Drop for Link {
    fn drop(&mut self) {
        let _ = self.deactivate();
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Want {
    /// Poll the state. The daemon holds.
    Watch,
    /// Activate, then stream the plan.
    Follow,
    /// Deactivate and end the thread.
    Quit,
}

struct Inner {
    want: Want,
    /// The thread is between Activate and Deactivate.
    following: bool,
    plan: Plan,
    /// The last row sent, the measured pose right after Activate.
    sent: Row,
    /// Commands that `max_speed` kept short of the plan.
    slowed: u64,
    state: Option<(StateFrame, Instant)>,
    /// Why the stream ended. It stays until the next Activate.
    error: Option<String>,
    /// The thread ended.
    done: bool,
}

struct Shared {
    inner: Mutex<Inner>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// What the daemon last said, for a caller that watches it.
#[derive(Clone, Debug)]
pub struct Watch {
    pub frame: StateFrame,
    /// s since the reply came.
    pub age: f64,
    pub following: bool,
    pub slowed: u64,
    pub error: Option<String>,
}

/// A command client that streams timed rows. From [`DaemonClient::activate`] on, a thread sends
/// the plan's row to the daemon every [`PERIOD`], and it sends the last row again once the plan
/// ran out. A row is six joints in rad and the position of one jaw in m, due on the daemon's loop
/// clock ([`DaemonClient::now`]).
///
/// The stream ends, and the daemon holds the last row, when the daemon refuses a row, faults,
/// is released or stops answering. After that `push` fails with the reason.
pub struct DaemonClient {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl DaemonClient {
    /// Connects to the daemon on `socket` and reads its state. No target is sent before
    /// `activate`. `max_speed` (rad/s) bounds each joint of the stream: a plan that moves faster
    /// is followed late, and a wild target is approached at this speed, never in one step.
    pub fn connect(socket: &Path, max_speed: f64) -> Result<DaemonClient, String> {
        let top = JUMP_MAX_RAD / PERIOD.as_secs_f64();
        if !(max_speed > 0.0 && max_speed < top) {
            return Err(format!(
                "max_speed must be over 0 and under {top} rad/s, got {max_speed}"
            ));
        }
        let mut link = Link::connect(socket)?;
        let first = link
            .poll()
            .map_err(|e| format!("{e}; is another command client connected?"))?;
        let shared = Arc::new(Shared {
            inner: Mutex::new(Inner {
                want: Want::Watch,
                following: false,
                plan: Plan::default(),
                sent: first.q,
                slowed: 0,
                state: Some((first, Instant::now())),
                error: None,
                done: false,
            }),
            changed: Condvar::new(),
        });
        let max_step = max_speed * PERIOD.as_secs_f64();
        let theirs = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("daemon-client".into())
            .spawn(move || stream(link, &theirs, max_step))
            .map_err(|e| e.to_string())?;
        Ok(DaemonClient {
            shared,
            thread: Some(thread),
        })
    }

    /// Waits until `ready` or the thread's error, for at most `ANSWER`.
    fn wait(&self, ready: impl Fn(&Inner) -> bool, what: &str) -> Result<(), String> {
        let (inner, late) = self
            .shared
            .changed
            .wait_timeout_while(self.shared.lock(), ANSWER, |i| {
                !ready(i) && i.error.is_none() && !i.done
            })
            .unwrap_or_else(|e| e.into_inner());
        if ready(&inner) {
            return Ok(());
        }
        Err(match (&inner.error, late.timed_out()) {
            (Some(e), _) => e.clone(),
            (None, true) => format!("{what}: no answer within {ANSWER:?}"),
            (None, false) => format!("{what}: the client has ended"),
        })
    }

    /// Takes the arm: from here on the daemon follows the plan, which starts as the measured
    /// pose. Clears the last error.
    pub fn activate(&self) -> Result<(), String> {
        let mut inner = self.shared.lock();
        if inner.following {
            return Err("activate: already active".into());
        }
        if inner.done {
            let why = inner.error.as_deref().unwrap_or("it ended");
            return Err(format!("activate: connect again: {why}"));
        }
        inner.error = None;
        inner.want = Want::Follow;
        drop(inner);
        self.wait(|i| i.following, "activate")
    }

    /// Row k of `p` is due at `p.t0 + k p.dt` on the loop clock. Replaces the plan from `p.t0`
    /// on, as the tracking controller's `push` does.
    pub fn push(&self, p: Push) -> Result<(), String> {
        let mut inner = self.shared.lock();
        if let Some(e) = &inner.error {
            return Err(e.clone());
        }
        let Some(now) = clock(&inner).filter(|_| inner.following) else {
            return Err("push: activate first".into());
        };
        let hold = inner.sent;
        inner.plan.forget_before(now);
        inner.plan.push_at(p, now, hold);
        Ok(())
    }

    /// Ends the stream. The daemon holds the last row.
    pub fn deactivate(&self) -> Result<(), String> {
        let mut inner = self.shared.lock();
        if !inner.following {
            inner.want = Want::Watch;
            return Ok(());
        }
        inner.want = Want::Watch;
        drop(inner);
        self.wait(|i| !i.following, "deactivate")
    }

    pub fn watch(&self) -> Option<Watch> {
        let inner = self.shared.lock();
        inner.state.map(|(frame, at)| Watch {
            frame,
            age: at.elapsed().as_secs_f64(),
            following: inner.following,
            slowed: inner.slowed,
            error: inner.error.clone(),
        })
    }

    /// The daemon's loop clock now. None once the daemon has not answered for 0.2 s.
    pub fn now(&self) -> Option<f64> {
        clock(&self.shared.lock())
    }
}

impl Drop for DaemonClient {
    fn drop(&mut self) {
        self.shared.lock().want = Want::Quit;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The loop clock: the last reply's `t` plus the time since it came.
fn clock(inner: &Inner) -> Option<f64> {
    let (frame, at) = inner.state.as_ref()?;
    let age = at.elapsed().as_secs_f64();
    (age <= STALE_S).then_some(frame.t + age)
}

/// `to`, or the point on the line from `from` to `to` whose farthest arm joint moves by
/// `max_step`. The jaw goes to `to`: the daemon limits its torque, not its step.
fn toward(from: &Row, to: &Row, max_step: f64) -> (Row, bool) {
    let far = (0..ROW - 1)
        .map(|j| (to[j] - from[j]).abs())
        .fold(0.0, f64::max);
    if far <= max_step {
        return (*to, false);
    }
    let f = max_step / far;
    let mut out = *to;
    for j in 0..ROW - 1 {
        out[j] = from[j] + f * (to[j] - from[j]);
    }
    (out, true)
}

/// Why the daemon no longer follows, from its reply. `refused` is its count at Activate.
fn stopped(s: &StateFrame, refused: u32) -> Option<String> {
    if s.refused > refused {
        return Some(format!("the daemon refused a row (refused {})", s.refused));
    }
    (!matches!(s.mode, Mode::Following | Mode::Holding))
        .then(|| format!("the daemon's mode is {}, fault {}", s.mode.name(), s.fault))
}

/// The client's thread: one frame per `PERIOD`.
fn stream(mut link: Link, shared: &Shared, max_step: f64) {
    let mut due = Instant::now();
    let mut refused = 0;
    let mut quit = false;
    while !quit {
        // One late frame does not shift the later ones. After a longer stall the schedule starts
        // again, so the daemon gets no burst.
        due += PERIOD;
        match due.checked_duration_since(Instant::now()) {
            Some(wait) => std::thread::sleep(wait),
            None if due.elapsed() > PERIOD => due = Instant::now(),
            None => {}
        }
        let inner = shared.lock();
        let (want, following, sent) = (inner.want, inner.following, inner.sent);
        let target = clock(&inner)
            .and_then(|now| inner.plan.sample(now + LEAD_S))
            .unwrap_or(sent);
        drop(inner);
        quit = want == Want::Quit;
        let (row, slow) = toward(&sent, &target, max_step);
        let reply = match (want, following) {
            (Want::Follow, false) => link.activate(),
            (Want::Follow, true) => link.command(row),
            (_, true) => link
                .deactivate()
                .and_then(|s| s.ok_or_else(|| "not active".into())),
            (Want::Watch, false) => link.poll(),
            (Want::Quit, false) => break,
        };
        let mut inner = shared.lock();
        let end = match reply {
            Ok(s) => {
                inner.state = Some((s, Instant::now()));
                match (want, following) {
                    (Want::Follow, false) => {
                        refused = s.refused;
                        let bad = s.q.iter().any(|v| !v.is_finite());
                        inner.following = !bad && stopped(&s, refused).is_none();
                        inner.sent = s.q;
                        inner.slowed = 0;
                        inner.plan = Plan::default();
                        if bad {
                            Some("the measured pose is not finite".to_string())
                        } else {
                            stopped(&s, refused)
                        }
                    }
                    (Want::Follow, true) => {
                        inner.sent = row;
                        inner.slowed += u64::from(slow);
                        // An Activate that found no pose to hold leaves the daemon holding, and it
                        // then ignores the commands.
                        stopped(&s, refused).or_else(|| {
                            (s.mode != Mode::Following)
                                .then(|| "the daemon did not take the command".to_string())
                        })
                    }
                    (_, true) => {
                        inner.following = false;
                        None
                    }
                    _ => None,
                }
            }
            Err(e) => {
                quit = true;
                inner.following = false;
                Some(e)
            }
        };
        if let Some(e) = end {
            inner.error = Some(e);
            // Not over a Quit or a Deactivate that came meanwhile.
            if inner.want == want {
                inner.want = Want::Watch;
            }
            // Out of `Refused` and into a clean hold. In a fault the daemon answers with the
            // fault, and there is nothing more to do from here.
            if std::mem::take(&mut inner.following) || want == Want::Follow {
                drop(inner);
                let after = link.deactivate();
                inner = shared.lock();
                if let Ok(Some(s)) = after {
                    inner.state = Some((s, Instant::now()));
                }
            }
        }
        drop(inner);
        shared.changed.notify_all();
    }
    shared.lock().done = true;
    shared.changed.notify_all();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_far_target_is_approached_on_a_line_at_the_step_limit() {
        let from = [0.0; ROW];
        let to = [0.2, -0.1, 0.0, 0.0, 0.0, 0.0, 0.05];
        let (row, slow) = toward(&from, &to, 0.04);
        assert!(slow);
        assert_eq!(row, [0.04, -0.02, 0.0, 0.0, 0.0, 0.0, 0.05]);
        let near = [0.03, 0.0, 0.0, 0.0, 0.0, -0.04, 0.0];
        assert_eq!(toward(&from, &near, 0.04), (near, false));
    }

    #[test]
    fn a_socket_with_no_daemon_and_a_speed_over_the_daemons_jump_are_refused() {
        let none = Path::new("/nonexistent/maker-arm.sock");
        let e = DaemonClient::connect(none, MAX_SPEED).err().unwrap();
        assert!(e.contains("no daemon on /nonexistent"), "{e}");
        for v in [0.0, -1.0, f64::NAN, 5.0] {
            let e = DaemonClient::connect(none, v).err().unwrap();
            assert!(e.contains("max_speed"), "{e}");
        }
    }
}
