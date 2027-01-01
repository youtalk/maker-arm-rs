//! `maker-arm-cli serve`: a resident daemon that owns the bus and the `Tracking` loop and
//! serves one command client over a Unix socket. When its client stops, on a signal and on a
//! fault, it holds the arm. Once it is ready, on a real interface only an explicit release
//! disables the motors, after it ramps the torque down over `RELEASE_RAMP_S`, and the daemon
//! stays up, released, until an explicit enable or a signal, which ends it; on a virtual one
//! a release ends the daemon, and so does its client unless `--persist`. On a real interface,
//! a loop that stops on its own (a supply drop, a loose cable) leaves the daemon in fault,
//! waiting for the motors: once every motor announced its power-up on extended id 0x7FFE
//! and answered for `RECOVER`, the daemon disables and is released by itself. It never enables by itself.

use crate::telemetry::Recorder;
use maker_arm::client::{self, connect, JUMP_MAX_RAD, LEAD_S};
use maker_arm::kinematics::ARM_DOF;
use maker_arm::tracking::{Push, Row, TrackingController, TrackingShared, ROW};
use maker_arm::{
    clamp_command_open, ArmConfig, ArmState, FaultReason, JointCommand, LoopRt, RunningArm,
    Session, SessionError, SimArm,
};
use maker_arm_cli::files::{self, GripMap, Loaded, ServeOptions};
use maker_arm_cli::wire::{self, ClientFrame, Mode, Op, Role, StateFrame, WireError};
use maker_arm_transport::{CanBackend, TransportError};
use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

/// A Following client silent this long is reported as Holding.
const STREAM_TIMEOUT_S: f64 = 0.1; // INITIAL: spec section 6.1
/// The gripper target leads the measured angle by at most this spring torque, closing only.
/// The vendor SDK (`maker_arm/gripper.py`) caps the closing side at `max(1, 2 x hold)` Nm,
/// with a default hold of 0.5 Nm. Opening is not capped: a window there held the jaw shut.
const GRIP_TAU_MAX_NM: f64 = 1.0;
/// As the lab's rig runs the loop.
const RT: LoopRt = LoopRt {
    priority: 80,
    cpu: 5,
};
/// The accept loop's period: how late a signal, a disconnect or a fault is acted on.
const TICK: Duration = Duration::from_millis(10);
/// The first tick must publish a pose and start the tracking clock within this: 200 ticks.
const FIRST_TICK: Duration = Duration::from_secs(1);
/// Released, the motors are read this often: 5 Hz, as `scan --watch`.
const PARKED_READ: Duration = Duration::from_millis(200);
/// After the loop stopped on its own, every motor must answer this long, after a power-up frame
/// from each, before the daemon releases by itself.
const RECOVER: Duration = Duration::from_secs(5); // INITIAL: about two restart periods (2.4 s) of the adapter's loop

/// A motor silent this long has no temperature: the frame carries NaN. Released, the motors
/// are read at 5 Hz, so this is five missed reads.
const NO_REPLY_S: f64 = 1.0; // INITIAL: a reading older than this is not shown as current

/// Set by the SIGINT/SIGTERM handler, read by the accept loop.
static SIGNALED: AtomicBool = AtomicBool::new(false);

/// Best-effort output. `println!` panics on a closed stdout, and a panic in the accept loop
/// would unwind past the running arm.
pub(crate) fn say(line: &str) {
    let _ = writeln!(std::io::stdout(), "{line}");
}

pub(crate) fn log(line: &str) {
    let _ = writeln!(std::io::stderr(), "{line}");
}

struct State {
    arm: Option<RunningArm>,
    /// The tracking half of the loop that runs: pushes in, the clock out.
    shared: Arc<TrackingShared>,
    /// Released: the last read of the motors, with torque off. During a release's disable, with
    /// no arm: the loop's last snapshot. Waiting for the motors (`lost`): the last read, and the
    /// motors may hold torque.
    parked: Option<ArmState>,
    mode: Mode,
    /// Activate was sent and no Deactivate, disconnect or signal since.
    active: bool,
    /// The last accepted arm target (rad).
    target: [f64; ARM_DOF],
    last_command: Instant,
    /// The loop's ticks whose command it clamped, plus one per client command whose arm joints
    /// `command` clamped into the limits. The loop then gets that command inside the limits.
    clamped: u32,
    refused: u32,
    /// The command client's connection, kept to shut it down on a signal.
    command: Option<UnixStream>,
    /// Set when a virtual daemon without `--persist` must end.
    exit: Option<&'static str>,
    /// Waiting for the motors after the loop stopped on its own or a release failed: mode
    /// Fault, no arm, the session parked in `Daemon.session` and its pose in `parked`.
    lost: Option<Lost>,
}

/// The wait for the motors after a supply drop (`Daemon::read_parked`).
struct Lost {
    /// The STATUS fault code of the loop that stopped.
    fault: u32,
    /// Every motor answered every fault query since then.
    answering_since: Option<Instant>,
}

/// The loop ended on its own: on an error or a panic. A loop that ended after a release ramp
/// is not: it waits for the release's disable.
fn stopped(a: &RunningArm) -> bool {
    a.loop_finished() && !a.ramp_done()
}

impl State {
    /// Not released, and the loop stopped or faulted. With no loop, only if `parked` holds no
    /// pose: a release takes the loop out for its disable and leaves the last pose there, and
    /// the wait for the motors (`lost`) keeps its pose there, with mode Fault already set.
    fn faulted(&self) -> bool {
        self.mode != Mode::Released
            && match &self.arm {
                Some(a) => stopped(a) || a.snapshot().is_some_and(|s| s.fault.is_some()),
                None => self.parked.is_none(),
            }
    }

    /// Commands are ignored until the next Activate. The plan holds its last row.
    fn hold(&mut self) {
        self.active = false;
        if self.mode != Mode::Fault && self.mode != Mode::Released {
            self.mode = Mode::Holding;
        }
    }

    /// Pushes `row` due `LEAD_S` ahead. False before the first tick.
    fn push(&self, row: Row) -> bool {
        let Some((now, _)) = self.shared.clock() else {
            return false;
        };
        match Push::new(now + LEAD_S, 1.0, vec![row]) {
            Ok(p) => {
                self.shared.push(p);
                true
            }
            Err(_) => false,
        }
    }
}

/// Builds the tracking controller for each enable.
type Tracking = Box<dyn Fn() -> Result<TrackingController, String> + Send + Sync>;

struct Daemon {
    /// The limits the loop clamps commands into. Activate and `command` clamp the same way.
    config: ArmConfig,
    state: Mutex<State>,
    /// The session while released. Locked before `state`, and held across a release and an
    /// enable, so a release waits for an enable in flight.
    session: Mutex<Option<Session>>,
    tracking: Tracking,
    rt: Option<LoopRt>,
    grip: GripMap,
    /// `GRIP_TAU_MAX_NM / kp` of the gripper (rad), the closing lead limit.
    grip_window: f64,
    digest: u64,
    /// A virtual interface without `--persist`.
    exit_with_client: bool,
    /// A real interface: a release keeps the daemon up, released.
    real: bool,
    socket: PathBuf,
    /// `RECOVER`, shorter in tests.
    recover_after: Duration,
}

/// Holds the command slot. Its drop, also on a panic, frees the slot and holds the arm.
struct CommandSlot<'a>(&'a Daemon);

impl Drop for CommandSlot<'_> {
    fn drop(&mut self) {
        let mut st = self.0.lock();
        st.command = None;
        st.hold();
        if self.0.exit_with_client {
            st.exit = Some("client gone");
        }
        log("the command client left; holding");
    }
}

/// The CAN interface is gone (`TransportError::Closed`) somewhere in `e`: no motor can answer on
/// this socket again, so a failed release ends the daemon and frees the bus lock, as before the
/// wait for the motors.
fn transport_closed(e: &SessionError) -> bool {
    match e {
        SessionError::Transport(TransportError::Closed) => true,
        SessionError::NotDisabled { cause: Some(c), .. } => transport_closed(c),
        SessionError::LoopStopped { error, release } => {
            transport_closed(error) || release.as_deref().is_some_and(transport_closed)
        }
        _ => false,
    }
}

fn fault_code(f: &FaultReason) -> u32 {
    1 + match f {
        FaultReason::FeedbackTimeout { .. } => 0,
        FaultReason::MotorFault { .. } => 1,
        FaultReason::ModeNotMotor { .. } => 2,
        FaultReason::OverTemperature { .. } => 3,
        FaultReason::BadCommand { .. } => 4,
        FaultReason::FaultReplyTimeout { .. } => 5,
        FaultReason::Warning { .. } => 6,
        FaultReason::MotorRestarted { .. } => 7,
        FaultReason::Transport { .. } => 8,
    }
}

impl Daemon {
    /// Poison-tolerant: a panicked connection thread must not stop the others.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Poison-tolerant like `lock`.
    fn lock_session(&self) -> MutexGuard<'_, Option<Session>> {
        self.session.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn take_slot(&self, stream: &UnixStream) -> Option<CommandSlot<'_>> {
        let mut st = self.lock();
        if st.command.is_some() {
            return None;
        }
        st.command = Some(stream.try_clone().ok()?);
        Some(CommandSlot(self))
    }

    fn activate(&self, st: &mut State) {
        if st.mode == Mode::Fault || st.mode == Mode::Refused {
            return;
        }
        let Some(snap) = st.arm.as_ref().and_then(RunningArm::snapshot) else {
            return;
        };
        // The loop pulls a joint that rests outside its limits to the clamped pose. Take that
        // pose as the jump reference, or the client's first command after the pull-in is refused.
        let measured = || snap.arm.motors.iter().map(|m| m.position);
        let Some(row) = self.clamp_pose(measured(), &[]) else {
            return;
        };
        // The plan gets the pose inside the limit windows as the loop has them now. Just
        // after an enable they are still open (`PULL_IN_SPEED`), and a row at the limit
        // would take the joint there at the speed of the reference filter.
        let Some(plan) = self.clamp_pose(measured(), &snap.open) else {
            return;
        };
        if st.push(plan) {
            st.target.copy_from_slice(&row[..ARM_DOF]);
            st.active = true;
            st.mode = Mode::Holding;
        }
    }

    /// `pos` (rad, one per motor) clamped into the limits as the loop's clamp clamps it: a
    /// joint outside its limits goes to the limit, or with `open` (`Snapshot::open`) to the
    /// edge of its limit window where that is still open. None for a non-finite value.
    fn clamp_pose(&self, pos: impl Iterator<Item = f64>, open: &[f64]) -> Option<[f64; ROW]> {
        let pose: Vec<JointCommand> = pos
            .map(|pos| JointCommand {
                pos,
                vel: 0.0,
                kp: 0.0,
                kd: 0.0,
                tau: 0.0,
            })
            .collect();
        let (clamped, _) = clamp_command_open(&pose, &self.config, open).ok()?;
        let mut row = [0.0; ROW];
        for (r, c) in row.iter_mut().zip(&clamped) {
            *r = c.pos;
        }
        Some(row)
    }

    fn command(&self, st: &mut State, q: &[f64; ROW]) {
        if st.mode == Mode::Fault || st.mode == Mode::Refused || !st.active {
            return;
        }
        // The arm joints are clamped as Activate clamps the pose, before the jump check: the
        // client's first command is the measured pose, also of a joint that rests outside its
        // limits. A non-finite value fails the clamp. The gripper entry is the jaw in metres, so
        // its clamped value is not used.
        let row = self.clamp_pose(q.iter().copied(), &[]).filter(|c| {
            !c[..ARM_DOF]
                .iter()
                .zip(&st.target)
                .any(|(a, b)| (a - b).abs() > JUMP_MAX_RAD)
        });
        let Some(mut row) = row else {
            st.refused = st.refused.saturating_add(1);
            st.mode = Mode::Refused;
            log(&format!(
                "refused {q:?}: a non-finite value or a joint more than {JUMP_MAX_RAD} rad, \
                 after the clamp, from the last target {:?}; holding until Deactivate, then \
                 Activate",
                st.target
            ));
            return;
        };
        let Some(snap) = st.arm.as_ref().and_then(RunningArm::snapshot) else {
            return;
        };
        let measured = snap.arm.motors[ARM_DOF].position;
        row[ARM_DOF] = grip_target(self.grip.to_angle(q[ARM_DOF]), measured, self.grip_window);
        // The jump check and the count above and below go by the limits. The plan gets the
        // command inside the limit windows as the loop has them now, as Activate's does.
        let Some(mut plan) = self.clamp_pose(q.iter().copied(), &snap.open) else {
            return;
        };
        plan[ARM_DOF] = row[ARM_DOF];
        if st.push(plan) {
            // Counted here, as the loop no longer sees it outside the limits.
            if row[..ARM_DOF] != q[..ARM_DOF] {
                st.clamped = st.clamped.saturating_add(1);
            }
            st.target.copy_from_slice(&row[..ARM_DOF]);
            st.last_command = Instant::now();
            st.mode = Mode::Following;
        }
    }

    /// One State frame per client frame after the Hello. None closes the connection.
    fn handle(&self, role: Role, f: ClientFrame) -> Option<StateFrame> {
        let mut st = self.lock();
        if st.faulted() {
            st.mode = Mode::Fault;
        }
        let seq = match (role, f) {
            (_, ClientFrame::Control { seq, op: Op::Poll }) => seq,
            (
                Role::Command,
                ClientFrame::Control {
                    seq,
                    op: Op::Activate,
                },
            ) => {
                self.activate(&mut st);
                seq
            }
            (
                Role::Command,
                ClientFrame::Control {
                    seq,
                    op: Op::Deactivate,
                },
            ) => {
                st.hold();
                seq
            }
            (Role::Command, ClientFrame::Command { seq, q }) => {
                self.command(&mut st, &q);
                seq
            }
            _ => return None,
        };
        Some(self.state_frame(&st, seq))
    }

    fn state_frame(&self, st: &State, seq: u32) -> StateFrame {
        let stale = st.last_command.elapsed().as_secs_f64() > STREAM_TIMEOUT_S;
        let mut s = StateFrame {
            seq,
            mode: if st.mode == Mode::Following && stale {
                Mode::Holding
            } else {
                st.mode
            },
            digest: self.digest,
            t: st.shared.clock().map_or(0.0, |c| c.0),
            q: [0.0; ROW],
            dq: [0.0; ROW],
            effort: [0.0; ROW],
            temp: [f64::NAN; ROW],
            fault: 0,
            clamped: st.clamped,
            refused: st.refused,
        };
        let (arm, fault) = if let Some(snap) = st.arm.as_ref().and_then(RunningArm::snapshot) {
            (snap.arm, snap.fault.as_ref().map_or(0, fault_code))
        } else if let Some(parked) = &st.parked {
            // The same clock as the loop's: both count from the session's connect.
            s.t = parked.t;
            (parked.clone(), st.lost.as_ref().map_or(0, |l| l.fault))
        } else {
            return s;
        };
        for (j, m) in arm.motors.iter().enumerate().take(ROW) {
            s.q[j] = m.position;
            s.dq[j] = m.velocity;
            s.effort[j] = m.torque;
            s.temp[j] = if m.feedback_age > NO_REPLY_S {
                f64::NAN
            } else {
                m.temperature
            };
        }
        s.q[ARM_DOF] = self.grip.to_joint_m(s.q[ARM_DOF]);
        s.dq[ARM_DOF] *= self.grip.joint_m_per_rad();
        s.fault = fault;
        s
    }

    /// The one way to drop torque on a real interface. First the torque ramps down over
    /// `RELEASE_RAMP_S` (ruling R36), then the checked disable runs. Both run off the state
    /// lock, so the other clients keep their replies: meanwhile the mode stays as it was
    /// (Holding, or Fault for a fault hold), a Poll gets the last measured pose, and commands are
    /// ignored. A fault during the ramp ends it: the arm holds, and the reply says Fault. Else
    /// the reply goes out only after the motors are disabled. On a real interface the daemon
    /// stays up and returns the reply: released, or after a failed disable in Fault, waiting for
    /// the motors (`Lost`). On a virtual one it exits holding the state lock. While it waits
    /// for the motors, a release runs the checked disable at once. With no arm, the reply says
    /// Released only in mode Released: after a disable that panicked, it says Fault.
    fn release(&self, stream: &mut UnixStream, seq: u32) -> StateFrame {
        // An enable in flight finishes first, and a signal, an enable or a second release waits
        // for this one.
        let mut parked = self.lock_session();
        let mut st = self.lock();
        if let Some(arm) = st.arm.as_ref() {
            arm.ramp_down();
            st.hold();
            drop(st);
            st = loop {
                std::thread::sleep(TICK);
                let st = self.lock();
                if st
                    .arm
                    .as_ref()
                    .is_none_or(|a| a.loop_finished() || a.ramp_held())
                {
                    break st;
                }
            };
            if st.arm.as_ref().is_some_and(RunningArm::ramp_held) {
                log("release refused: a fault during the torque ramp; holding the measured pose");
                st.mode = Mode::Fault;
                return self.state_frame(&st, seq);
            }
        }
        let mut frame = self.state_frame(&st, seq);
        frame.mode = Mode::Released;
        let Some(arm) = st.arm.take() else {
            if st.lost.is_some() {
                drop(st);
                if let Some(session) = parked.as_mut() {
                    match self.disable_parked(session) {
                        Ok(()) => log(
                            "released: torque is off. `maker-arm-cli enable` enables the arm \
                             again.",
                        ),
                        Err(e) if transport_closed(&e) => {
                            log(&format!(
                                "release failed: disable: {e}. The motors may keep their last \
                                 command. Support the arm."
                            ));
                            let st = self.lock();
                            self.exit(stream, &self.state_frame(&st, seq), 1, "release failed");
                        }
                        Err(e) => log(&format!(
                            "release failed: disable: {e}. The motors may keep their last \
                             command. Support the arm. The daemon stays up in fault: run the \
                             release again once the motors answer."
                        )),
                    }
                }
                return self.state_frame(&self.lock(), seq);
            }
            // No arm: released already, or a disable that panicked left none and confirmed
            // nothing. Never claim a release that did not happen.
            if st.mode != Mode::Released {
                log(
                    "release refused: no control loop, and no disable confirmed the motors off. \
                     They may keep their last command. Support the arm.",
                );
                frame.mode = Mode::Fault;
            }
            return frame;
        };
        // The disable waits for each motor's answer over CAN: about 30 ms on the real arm, too
        // long for a client's Poll. The session lock still keeps a signal, an enable and a
        // second release out until the result is set.
        st.parked = arm.snapshot().map(|s| s.arm);
        drop(st);
        let disabled = std::panic::catch_unwind(AssertUnwindSafe(|| arm.stop_and_disable()));
        st = self.lock();
        let (session, result) = disabled.unwrap_or_else(|panic| {
            // No arm and no pose: `faulted`, as before the arm left. The motors may hold torque.
            st.parked = None;
            std::panic::resume_unwind(panic)
        });
        let failed = match result {
            Ok(()) => None,
            // Every motor is confirmed off. Say why the loop had stopped.
            Err(SessionError::LoopStopped {
                error,
                release: None,
            }) => {
                log(&format!("the control loop had stopped: {error}"));
                None
            }
            Err(e) => Some(e),
        };
        if failed.is_none() && self.real {
            st.parked = Some(session.arm_state());
            *parked = Some(session);
            st.mode = Mode::Released;
            st.active = false;
            log("released: torque is off. `maker-arm-cli enable` enables the arm again.");
            return frame;
        }
        let Some(e) = failed else {
            self.exit(stream, &frame, 0, "released");
        };
        log(&format!(
            "release failed: disable: {e}. The motors may keep their last command. Support \
             the arm."
        ));
        // Never claim a release that did not happen.
        frame.mode = Mode::Fault;
        if !self.real || transport_closed(&e) {
            self.exit(stream, &frame, 1, "release failed");
        }
        log("The daemon stays up in fault: run the release again once the motors answer.");
        st.parked = Some(session.arm_state());
        st.lost = Some(Lost {
            fault: frame.fault,
            answering_since: None,
        });
        st.mode = Mode::Fault;
        st.active = false;
        *parked = Some(session);
        frame
    }

    /// Sends `frame`, removes the socket and exits with `code`. The caller holds the state
    /// lock, so no other client gets another reply.
    fn exit(&self, stream: &mut UnixStream, frame: &StateFrame, code: i32, why: &str) -> ! {
        let _ = stream.write_all(&wire::encode_state(frame));
        let _ = std::fs::remove_file(&self.socket);
        say(&format!("SERVE_EXIT {why}"));
        std::process::exit(code);
    }

    /// Ends a released daemon: the reply, then the exit frees the socket and the bus lock. In
    /// any other mode the motors may hold torque, so nothing changes and the reply names the
    /// mode. Only a release drops torque.
    fn stop(&self, stream: &mut UnixStream, seq: u32) -> StateFrame {
        // As `on_signal`: an enable or a release in flight finishes first.
        let _parked = self.lock_session();
        let st = self.lock();
        let frame = self.state_frame(&st, seq);
        if st.mode == Mode::Released {
            self.exit(stream, &frame, 0, "stop");
        }
        log(&format!("stop refused: the daemon is {}", st.mode.name()));
        frame
    }

    /// Enables a released arm at the measured pose behind every gate of the first enable, and
    /// starts a new loop: mode Holding, and the client must Activate again. In any other mode
    /// nothing is sent. A failed gate sends nothing more and stays released. A motor that got
    /// an enable frame and does not confirm its disable ends the daemon.
    fn enable(&self, stream: &mut UnixStream, seq: u32) -> StateFrame {
        let mut parked = self.lock_session();
        let session = {
            let st = self.lock();
            if st.mode == Mode::Released {
                parked.take()
            } else {
                None
            }
        };
        // Off the state lock: the gates, the enable and the first tick take longer than a
        // client's poll may wait. Meanwhile the replies show the last read, released.
        let started = session.map(|session| match (self.tracking)() {
            Ok(ctrl) => start(session, ctrl, self.rt, false),
            Err(why) => Err(Box::new(NotStarted {
                session,
                why,
                torque: false,
            })),
        });
        let mut st = self.lock();
        match started {
            Some(Ok((arm, shared))) => {
                st.arm = Some(arm);
                st.shared = shared;
                st.parked = None;
                st.mode = Mode::Holding;
                log("enabled at the measured pose; holding until a client Activates.");
            }
            Some(Err(e)) => {
                let NotStarted {
                    session,
                    why,
                    torque,
                } = *e;
                if torque {
                    log(&format!(
                        "enable refused: {why}. The motors may keep their last command. \
                         Support the arm."
                    ));
                    let mut frame = self.state_frame(&st, seq);
                    frame.mode = Mode::Fault;
                    self.exit(stream, &frame, 1, "enable failed");
                }
                log(&format!("enable refused: {why}. Torque stays off."));
                st.parked = Some(session.arm_state());
                *parked = Some(session);
            }
            None => log(&format!(
                "enable refused: the daemon is {}, not released",
                st.mode.name()
            )),
        }
        self.state_frame(&st, seq)
    }

    /// The session lock, or None while a release or an enable holds it.
    fn try_session(&self) -> Option<MutexGuard<'_, Option<Session>>> {
        match self.session.try_lock() {
            Ok(p) => Some(p),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Released: one read of every motor, with torque off, which also chooses the 2π wrap
    /// again (`Session::read_motors`). Waiting for the motors (`Lost`): one fault query to each,
    /// which enables or disables nothing. Once every motor announced its power-up on extended
    /// id 0x7FFE (`Session::power_ups`: its torque is off) and every motor answered for
    /// `recover_after`, the checked disable runs and the daemon is released. A loose cable
    /// gives no announcement, so the motors keep their torque until the operator's release.
    /// The frame on each motor's own id is not used: it went missing on the real arm while
    /// the host polled. Skipped while a release or an enable
    /// holds the session.
    fn read_parked(&self) -> Result<(), String> {
        let Some(mut parked) = self.try_session() else {
            return Ok(());
        };
        let Some(session) = parked.as_mut() else {
            return Ok(());
        };
        if self.lock().lost.is_none() {
            let read = session.read_motors().map_err(|e| e.to_string());
            self.lock().parked = Some(session.arm_state());
            return read;
        }
        // A send error is no answer: the bus is down while the supply is off.
        let answered = session.query_faults().unwrap_or(false);
        let state = session.arm_state();
        let restarted = session.power_ups() >= session.config().joints.len();
        {
            let mut st = self.lock();
            st.parked = Some(state);
            let Some(lost) = st.lost.as_mut() else {
                return Ok(());
            };
            if !answered {
                lost.answering_since = None;
                return Ok(());
            }
            let since = *lost.answering_since.get_or_insert_with(Instant::now);
            if !restarted || since.elapsed() < self.recover_after {
                return Ok(());
            }
        }
        match self.disable_parked(session) {
            Ok(()) => log(
                "released after a supply drop: every motor restarted with torque off. \
                 `maker-arm-cli enable` enables the arm again.",
            ),
            Err(e) => log(&format!(
                "supply drop: the disable failed: {e}. Still waiting."
            )),
        }
        Ok(())
    }

    /// The checked disable of the session parked while waiting for the motors, off the state
    /// lock. Then the 2π wrap is chosen again, and the daemon is released. If the disable
    /// fails, the wait goes on.
    fn disable_parked(&self, session: &mut Session) -> Result<(), SessionError> {
        let disabled = session.disable();
        if disabled.is_ok() {
            if let Err(e) = session.read_motors() {
                log(&format!("released: read the motors: {e}"));
            }
        }
        let mut st = self.lock();
        st.parked = Some(session.arm_state());
        match &disabled {
            Ok(()) => {
                st.lost = None;
                st.mode = Mode::Released;
                st.active = false;
            }
            Err(_) => {
                if let Some(l) = st.lost.as_mut() {
                    l.answering_since = None;
                }
            }
        }
        disabled
    }

    /// On a real interface, a loop that stopped on its own gives its session back with no
    /// disable: a supply drop and a loose cable look the same, and after a loose cable the
    /// motors still hold torque. The daemon then waits for the motors in Fault (`Lost`,
    /// `read_parked`). Skipped while a release or an enable holds the session.
    fn park_stopped_loop(&self) {
        if !self.real {
            return;
        }
        let Some(mut parked) = self.try_session() else {
            return;
        };
        let mut st = self.lock();
        if !st.arm.as_ref().is_some_and(stopped) {
            return;
        }
        let fault = self.state_frame(&st, 0).fault;
        let Some(Ok((session, looped))) = st.arm.take().map(RunningArm::join) else {
            log(
                "FAULT: the control loop panicked; nothing reads the motors. They may keep \
                 their last command. Support the arm.",
            );
            return;
        };
        if let Err(e) = looped {
            log(&format!("the control loop had stopped: {e}"));
        }
        st.parked = Some(session.arm_state());
        st.lost = Some(Lost {
            fault,
            answering_since: None,
        });
        st.mode = Mode::Fault;
        st.active = false;
        *parked = Some(session);
        log(&format!(
            "waiting for the motors: the daemon releases by itself once every motor restarted \
             (torque off) and answered for {} s. `maker-arm-cli release` disables at once.",
            self.recover_after.as_secs_f64()
        ));
    }

    fn serve(&self, mut stream: UnixStream) {
        let role = match wire::read_client(&mut stream) {
            Ok(ClientFrame::Hello(role)) => role,
            Ok(f) => {
                log(&format!(
                    "closed a connection that began with {f:?}, not a Hello"
                ));
                return;
            }
            Err(e) => {
                log(&format!("closed a connection before its Hello: {e}"));
                return;
            }
        };
        let _slot = match role {
            Role::Command => match self.take_slot(&stream) {
                Some(slot) => Some(slot),
                None => {
                    log("another client is connected; closed the new command client");
                    return;
                }
            },
            Role::Monitor => None,
            Role::Release => None,
        };
        loop {
            let f = match wire::read_client(&mut stream) {
                Ok(f) => f,
                Err(WireError::Io(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => return,
                Err(e) => {
                    log(&format!("closed a {role:?} client: {e}"));
                    return;
                }
            };
            let state = match (role, f) {
                (
                    Role::Release,
                    ClientFrame::Control {
                        seq,
                        op: Op::Release,
                    },
                ) => self.release(&mut stream, seq),
                (
                    Role::Release,
                    ClientFrame::Control {
                        seq,
                        op: Op::Enable,
                    },
                ) => self.enable(&mut stream, seq),
                (Role::Release, ClientFrame::Control { seq, op: Op::Stop }) => {
                    self.stop(&mut stream, seq)
                }
                _ => match self.handle(role, f) {
                    Some(state) => state,
                    None => {
                        log(&format!("closed a {role:?} client that sent {f:?}"));
                        return;
                    }
                },
            };
            if stream.write_all(&wire::encode_state(&state)).is_err() {
                return;
            }
        }
    }
}

/// The backend of `interface`. With `stamps` (`--stamps`) a CAN socket is asked for the
/// receive times of its frames, and the second value says whether the adapter gives one of
/// its own. It is None without the flag, when the socket is opened and read exactly as
/// before the flag existed, and on the simulated arm, which has no such times.
fn open(
    interface: &str,
    config: &ArmConfig,
    stamps: bool,
) -> Result<(Box<dyn CanBackend>, Option<bool>), String> {
    if interface == "sim" {
        return Ok((Box::new(SimArm::new(config)), None));
    }
    #[cfg(feature = "socketcan")]
    {
        let mut b = maker_arm_transport::SocketCanBackend::open(interface)
            .map_err(|e| format!("open {interface}: {e}"))?;
        let hw = if stamps {
            let hw = b
                .stamps(true)
                .map_err(|e| format!("--stamps on {interface}: {e}"))?;
            Some(hw)
        } else {
            None
        };
        Ok((Box::new(b), hw))
    }
    #[cfg(not(feature = "socketcan"))]
    {
        let _ = stamps;
        Err(format!("{interface}: built without the socketcan feature"))
    }
}

/// `--socket`, else `$XDG_RUNTIME_DIR/maker-arm-<interface>.sock`. Shared by the daemon,
/// `release` and `status`.
pub fn socket_path(interface: &str, socket: Option<&Path>) -> PathBuf {
    if let Some(s) = socket {
        return s.to_path_buf();
    }
    client::socket_path(interface).unwrap_or_else(|| {
        log("serve: XDG_RUNTIME_DIR is not set; pass --socket PATH");
        std::process::exit(2);
    })
}

/// Waits for the first tick's pose and tracking clock, which Activate needs. A signal, a
/// stopped loop, a fault or `timeout` ends the wait with an error. Only the controller starts
/// the clock, and a fault hold never calls it, so a first-tick fault would wait forever.
fn first_tick(
    arm: &RunningArm,
    shared: &TrackingShared,
    signaled: &AtomicBool,
    timeout: Duration,
) -> Result<(), String> {
    let end = Instant::now() + timeout;
    loop {
        if signaled.load(Ordering::Relaxed) {
            return Err("interrupted before the first tick".into());
        }
        if arm.loop_finished() {
            return Err("the control loop stopped before its first tick".into());
        }
        if let Some(snap) = arm.snapshot() {
            if let Some(f) = snap.fault {
                return Err(format!("fault at the first tick: {f}"));
            }
            if shared.clock().is_some() {
                return Ok(());
            }
        }
        if Instant::now() >= end {
            return Err(format!("no first tick within {timeout:?}"));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Why a loop did not start, with the session back.
struct NotStarted {
    session: Session,
    why: String,
    /// A disable did not confirm every motor off, or another program holds the arm or talks
    /// on the bus: a motor may hold torque.
    torque: bool,
}

/// A started loop and its tracking half.
type Started = Result<(RunningArm, Arc<TrackingShared>), Box<NotStarted>>;

/// Enables `session` behind every enable gate, starts the loop on `ctrl` and waits for its
/// first tick. The first enable and every later `Enable` take this one path. With `sweep`,
/// a failed enable also disables every motor: at the start, a dead daemon may have left one
/// enabled, which legacy firmware does not show (it reports no mode). Never after
/// `HeldByAnotherProgram` or `BusBusy`: the enable found another program on the arm, and a
/// disable would drop what that program holds.
fn start(
    mut session: Session,
    ctrl: TrackingController,
    rt: Option<LoopRt>,
    sweep: bool,
) -> Started {
    let held = |e: &SessionError| {
        matches!(
            e,
            SessionError::HeldByAnotherProgram { .. } | SessionError::BusBusy { .. }
        )
    };
    let why = match session.enable() {
        // Released, every motor confirmed off at the release. After any frame that can enable
        // a motor, `Session::enable` disables every motor itself, and only its `NotDisabled`
        // names one that may hold torque. A failed gate sent no such frame, and a disable
        // here would only fail on a silent motor. An arm that another program holds or drives
        // keeps the torque of that program.
        Err(e) if !sweep || held(&e) => {
            let torque = held(&e) || matches!(e, SessionError::NotDisabled { .. });
            let why = format!("enable: {e}");
            return Err(Box::new(NotStarted {
                session,
                why,
                torque,
            }));
        }
        Err(e) => format!("enable: {e}"),
        Ok(()) => {
            let shared = ctrl.shared();
            match session.start(Box::new(ctrl), rt) {
                Ok(arm) => match first_tick(&arm, &shared, &SIGNALED, FIRST_TICK) {
                    Ok(()) => return Ok((arm, shared)),
                    Err(e) => {
                        session = arm.stop_and_disable().0;
                        e
                    }
                },
                Err(e) => {
                    session = e.session;
                    format!("--rt: {}", e.error)
                }
            }
        }
    };
    // Leave torque off on every motor, also on one that a dead daemon left on.
    let (why, torque) = match session.disable() {
        Ok(()) => (why, false),
        Err(d) => (format!("{why}; disable: {d}"), true),
    };
    Err(Box::new(NotStarted {
        session,
        why,
        torque,
    }))
}

/// A SIGINT or SIGTERM. Released, the motors have no torque to keep, so the daemon ends:
/// the socket goes, and the exit frees the bus lock (ruling R33). In any other mode it holds,
/// never releases, closes the command client, and keeps running unless `exit_with_client`.
fn on_signal(d: &Daemon, socket: &Path) {
    // An enable in flight completes first, so the mode below is the final one. While this
    // lock is held, no release or enable can change it.
    let _parked = d.lock_session();
    let mut st = d.lock();
    if st.mode == Mode::Released {
        drop(st);
        finish(d, socket, "signal while released");
    }
    st.hold();
    if let Some(c) = &st.command {
        let _ = c.shutdown(std::net::Shutdown::Both);
    }
    drop(st);
    say("holding. Run `maker-arm-cli release` to release torque.");
    if d.exit_with_client {
        finish(d, socket, "signal");
    }
}

/// Ends the daemon: stop the loop, disable, remove the socket, exit 0. Only a virtual daemon
/// with `exit_with_client` and a released one on a signal reach it.
fn finish(d: &Daemon, socket: &Path, why: &str) -> ! {
    let arm = d.lock().arm.take();
    let _ = std::fs::remove_file(socket);
    if let Some(arm) = arm {
        if let (_, Err(e)) = arm.stop_and_disable() {
            log(&format!("disable: {e}"));
        }
    }
    say(&format!("SERVE_EXIT {why}"));
    std::process::exit(0);
}

fn ask(s: &mut UnixStream, op: Op) -> Result<StateFrame, String> {
    let f = ClientFrame::Control { seq: 1, op };
    s.write_all(&wire::encode_client(&f))
        .map_err(|e| e.to_string())?;
    wire::read_state(s).map_err(|e| format!("the daemon's reply: {e}"))
}

/// `maker-arm-cli status`: one Monitor Poll as one token line.
pub fn status(interface: &str, socket: Option<&Path>) -> Result<(), String> {
    let mut s = connect(&socket_path(interface, socket), Role::Monitor)?;
    say(&status_line(&ask(&mut s, Op::Poll)?));
    Ok(())
}

/// The STATUS token line. `temp_c` holds the 7 temperatures in motor order, `null` for a motor
/// with no reply, and `no_reply` lists those motor ids. `temp_max_c` and `temp_max_motor` cover
/// only the motors that answer, and are `null` if none does.
fn status_line(f: &StateFrame) -> String {
    let ids = ArmConfig::maker_arm_v1()
        .joints
        .iter()
        .map(|j| j.motor_id)
        .collect::<Vec<_>>();
    let no_reply: Vec<_> = (0..ROW)
        .filter(|&j| f.temp[j].is_nan())
        .map(|j| ids[j])
        .collect();
    let hot = (0..ROW)
        .filter(|&j| f.temp[j].is_finite())
        .max_by(|&a, &b| f.temp[a].total_cmp(&f.temp[b]));
    format!(
        "STATUS {{\"mode\": \"{}\", \"t\": {}, \"q\": {}, \"clamped\": {}, \"refused\": {}, \
         \"fault\": {}, \"temp_c\": {}, \"no_reply\": {}, \"temp_max_c\": {}, \
         \"temp_max_motor\": {}, \"digest\": \"{:016x}\"}}",
        f.mode.name(),
        f.t,
        serde_json::json!(f.q),
        f.clamped,
        f.refused,
        f.fault,
        serde_json::json!(f.temp),
        serde_json::json!(no_reply),
        serde_json::json!(hot.map(|j| f.temp[j])),
        serde_json::json!(hot.map(|j| ids[j])),
        f.digest
    )
}

/// `maker-arm-cli release`: sends Op Release only after the typed word, or at once with
/// `yes`. Until then the daemon holds, also if this process dies.
pub fn release(interface: &str, socket: Option<&Path>, yes: bool) -> Result<(), String> {
    let mut s = connect(&socket_path(interface, socket), Role::Release)?;
    let f = ask(&mut s, Op::Poll)?;
    say(&format!("daemon mode: {}", f.mode.name()));
    if !yes {
        maker_arm_cli::confirm_release(&mut std::io::stdin().lock(), &mut std::io::stdout());
    }
    let f = ask(&mut s, Op::Release)?;
    released(f.mode)?;
    say("torque released.");
    Ok(())
}

/// `maker-arm-cli enable`: sends Op Enable to a released daemon only after a typed ENABLE, or
/// at once with `yes`. Any other line, an end of input or a read error aborts: torque stays
/// off.
pub fn enable(interface: &str, socket: Option<&Path>, yes: bool) -> Result<(), String> {
    let mut s = connect(&socket_path(interface, socket), Role::Release)?;
    let f = ask(&mut s, Op::Poll)?;
    if f.mode != Mode::Released {
        return Err(format!(
            "the daemon is {}, not released: nothing to enable",
            f.mode.name()
        ));
    }
    if !yes {
        say(
            "the arm is released. Support the arm, then type ENABLE and press ENTER to enable \
             torque at the measured pose.",
        );
        if !typed(&mut std::io::stdin().lock(), "enable") {
            return Err("aborted: torque stays off".into());
        }
    }
    let f = ask(&mut s, Op::Enable)?;
    if f.mode != Mode::Holding {
        return Err(format!(
            "enable failed: the daemon answered {}, not holding. The daemon log says why.",
            f.mode.name()
        ));
    }
    say("torque enabled; the daemon holds the measured pose.");
    Ok(())
}

/// `maker-arm-cli stop`: ends a released daemon, and returns at its exit, which frees the bus
/// lock. A daemon in any other mode refuses and keeps running.
pub fn stop(interface: &str, socket: Option<&Path>) -> Result<(), String> {
    let mut s = connect(&socket_path(interface, socket), Role::Release)?;
    let f = ask(&mut s, Op::Stop).map_err(|e| {
        format!(
            "{e}. A daemon older than `stop` closes the connection: end a released one with \
             SIGTERM, for example `pkill -TERM -f 'maker-arm-cli serve --interface={interface}'`"
        )
    })?;
    if f.mode != Mode::Released {
        return Err(format!(
            "the daemon is {}, not released: nothing stopped. Run `maker-arm-cli release` first.",
            f.mode.name()
        ));
    }
    // The end of file comes with the daemon's exit.
    if !matches!(s.read(&mut [0; 1]), Ok(0)) {
        return Err("the daemon accepted the stop, but did not exit".into());
    }
    say("daemon stopped; the bus is free.");
    Ok(())
}

/// True only for one line that is `word`, trimmed, in any case. An end of input or a read
/// error is false.
fn typed(input: &mut dyn std::io::BufRead, word: &str) -> bool {
    let mut line = String::new();
    matches!(input.read_line(&mut line), Ok(n) if n > 0) && line.trim().eq_ignore_ascii_case(word)
}

/// Only `Released` is success: any other reply means the motors may still hold torque.
fn released(mode: Mode) -> Result<(), String> {
    if mode == Mode::Released {
        return Ok(());
    }
    Err(format!(
        "release failed: the daemon answered {}, not released. The motors may still hold \
         torque. Support the arm.",
        mode.name()
    ))
}

/// Caps only the closing side of the gripper target at `measured + window`; opening passes.
/// Closing is the positive motor-angle direction on this arm, so the bound is an upper one.
/// `min`, not `clamp`: it cannot panic on a NaN.
fn grip_target(angle: f64, measured: f64, window: f64) -> f64 {
    angle.min(measured + window)
}

#[cfg(test)]
mod grip_tests {
    use super::grip_target;

    #[test]
    fn opening_passes_and_closing_is_capped() {
        let (kp, measured) = (20.0, 0.3);
        let window = 1.0 / kp;
        assert_eq!(grip_target(-2.0, measured, window), -2.0);
        assert_eq!(grip_target(5.0, measured, window), measured + window);
        assert_eq!(
            grip_target(measured + 0.01, measured, window),
            measured + 0.01
        );
    }
}

/// What the run was made with: the files as the daemon read them, for the lab's converter.
fn telemetry_header(o: &ServeOptions, digest: u64, stamps: Option<bool>) -> serde_json::Value {
    let file = |p: Option<&Path>| -> serde_json::Value {
        p.and_then(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(serde_json::Value::Null)
    };
    let dynamics = file(Some(&o.dynamics));
    serde_json::json!({
        "k": "header",
        "version": 1,
        "maker_arm_cli": env!("CARGO_PKG_VERSION"),
        "interface": o.interface,
        "digest": format!("{digest:016x}"),
        "profile": file(o.profile.as_deref()),
        "params": file(o.params.as_deref()),
        "dynamics_path": o.dynamics.display().to_string(),
        "dynamics_provenance": dynamics["provenance"],
        "residual_path": o.residual.as_ref().map(|p| p.display().to_string()),
        "rt": o.rt,
        // null: the loop rows have no receive times. Else whether the adapter gives its own.
        "stamps": stamps.map(|hw| serde_json::json!({"hw": hw})),
    })
}

pub fn run(o: &ServeOptions, check: bool) -> Result<(), String> {
    let Loaded {
        config,
        dynamics,
        params,
        residual,
        grip,
        digest,
    } = files::load(o)?;
    // Before --check and the bus: neither needs the arm, and a file the daemon refuses must
    // fail the check too.
    let grip_window = GRIP_TAU_MAX_NM / config.joints[ARM_DOF].kp;
    let loop_config = config.clone();
    let tracking = move || {
        let mut c =
            TrackingController::new(dynamics.clone(), params, &loop_config, residual.clone())
                .map_err(|e| e.to_string())?;
        c.restart_for_loop().map_err(|e| e.to_string())?;
        Ok(c)
    };
    let ctrl = tracking()?;
    if check {
        say(&format!("SERVE_CHECK_OK {{\"digest\": \"{digest:016x}\"}}"));
        return Ok(());
    }
    let socket = socket_path(&o.interface, o.socket.as_deref());
    // A missing directory fails only at the bind, after the motors were enabled.
    let dir = socket
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !dir.is_dir() {
        log(&format!(
            "serve: the socket directory {} does not exist or is not a directory",
            dir.display()
        ));
        std::process::exit(2);
    }
    // Before the socket file and the bus: a refused daemon touches neither. Held to exit.
    // `sim` needs no lock, because each daemon has its own `SimArm`.
    let _bus = (o.interface != "sim")
        .then(|| maker_arm_transport::bus_lock(&o.interface))
        .transpose()
        .map_err(|e| e.to_string())?;
    if UnixStream::connect(&socket).is_ok() {
        return Err(format!("a daemon already runs on {}", socket.display()));
    }
    match std::fs::remove_file(&socket) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(format!("remove the stale {}: {e}", socket.display()));
        }
        _ => {}
    }
    // Ctrl-C must hold, never release; released, it ends the daemon (`on_signal`). Without
    // the handler, a signal kills the process and the motors keep their last command.
    if let Err(e) = ctrlc::set_handler(|| SIGNALED.store(true, Ordering::Relaxed)) {
        log(&format!(
            "WARNING: no SIGINT/SIGTERM handler ({e}); a signal kills the daemon and leaves \
             the motors on their last command"
        ));
    }
    let (backend, stamps) = open(&o.interface, &config, o.stamps)?;
    match stamps {
        Some(true) => log("serve: --stamps: each reply is recorded with the adapter's, the kernel's and the loop's time"),
        Some(false) => log(&format!(
            "serve: --stamps: {} gives no receive time of its own; each reply is recorded with \
             the kernel's and the loop's time",
            o.interface
        )),
        None if o.stamps => log(&format!(
            "serve: --stamps: {} has no receive times; the telemetry has none",
            o.interface
        )),
        None => {}
    }
    let session = Session::connect(backend, config.clone())
        .map_err(|e| format!("connect {}: {e}", o.interface))?;
    if SIGNALED.load(Ordering::Relaxed) {
        return Err("interrupted before the motors were enabled".into());
    }
    // Before the enable: a refused path leaves the motors as they were.
    let mut recorder = o
        .telemetry
        .as_deref()
        .map(|p| Recorder::create(p, &telemetry_header(o, digest, stamps)))
        .transpose()?;
    let rt = o.rt.then_some(RT);
    let (arm, shared) = start(session, ctrl, rt, true).map_err(|e| {
        let support = if e.torque {
            ". The motors may keep their last command. Support the arm."
        } else {
            ""
        };
        format!("{}: {}{support}", o.interface, e.why)
    })?;
    // A failure from here to the bind comes before any client: dropping `arm` disables it,
    // as it was a moment before the start.
    let listener = UnixListener::bind(&socket)
        .and_then(|l| l.set_nonblocking(true).map(|()| l))
        .map_err(|e| format!("bind {}: {e}", socket.display()))?;

    let d = Arc::new(Daemon {
        state: Mutex::new(State {
            arm: Some(arm),
            shared,
            parked: None,
            mode: Mode::Holding,
            active: false,
            target: [0.0; ARM_DOF],
            last_command: Instant::now(),
            clamped: 0,
            refused: 0,
            command: None,
            exit: None,
            lost: None,
        }),
        session: Mutex::new(None),
        tracking: Box::new(tracking),
        rt,
        config: config.clone(),
        grip,
        grip_window,
        digest,
        exit_with_client: files::is_virtual(&o.interface) && !o.persist,
        real: !files::is_virtual(&o.interface),
        socket: socket.clone(),
        recover_after: RECOVER,
    });
    say(&format!(
        "SERVE_READY {{\"socket\": {}, \"digest\": \"{digest:016x}\"}}",
        serde_json::json!(socket.display().to_string())
    ));
    let (mut fault_logged, mut later_logged, mut stop_logged) = (false, 0, false);
    let (mut read_at, mut read_failed) = (Instant::now(), false);
    loop {
        if SIGNALED.swap(false, Ordering::Relaxed) {
            on_signal(&d, &socket);
        }
        if read_at.elapsed() >= PARKED_READ {
            read_at = Instant::now();
            let read = d.read_parked();
            // Each run of read errors, once.
            if let (Err(e), false) = (&read, read_failed) {
                log(&format!("released: read the motors: {e}"));
            }
            read_failed = read.is_err();
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let d = Arc::clone(&d);
                let spawned = stream.set_nonblocking(false).and_then(|()| {
                    std::thread::Builder::new()
                        .name("serve-client".into())
                        .spawn(move || d.serve(stream))
                });
                if let Err(e) = spawned {
                    log(&format!("dropped a connection: {e}"));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(TICK),
            Err(e) => {
                log(&format!("accept: {e}"));
                std::thread::sleep(TICK);
            }
        }
        let mut st = d.lock();
        let (records, dropped) = st.arm.as_ref().map_or((vec![], 0), RunningArm::drain);
        let clamped = records.iter().filter(|r| r.clamped).count();
        if let Some(rec) = recorder.as_mut() {
            let (trk, trk_dropped) = st.shared.drain();
            rec.drain(&records, dropped, &trk, trk_dropped);
            rec.mode(st.mode.name());
        }
        st.clamped = st
            .clamped
            .saturating_add(u32::try_from(clamped).unwrap_or(u32::MAX));
        if st.faulted() {
            st.mode = Mode::Fault;
            let (first, later) = st
                .arm
                .as_ref()
                .and_then(RunningArm::snapshot)
                .map_or((None, vec![]), |s| (s.fault, s.later_faults));
            if let Some(f) = first.filter(|_| !fault_logged) {
                fault_logged = true;
                log(&format!("FAULT: {f}; holding the measured pose"));
            }
            // Each later fault during the hold, once.
            for f in later.iter().skip(later_logged) {
                log(&format!("FAULT (later, still holding): {f}"));
            }
            later_logged = later_logged.max(later.len());
            // Also after a transport hold: errors that last end the loop.
            if !stop_logged && st.arm.as_ref().is_none_or(stopped) {
                stop_logged = true;
                log("FAULT: the control loop stopped; the motors keep their last command");
            }
        } else {
            // A release ends the loop, and an enable starts a new one with its own faults.
            (fault_logged, later_logged, stop_logged) = (false, 0, false);
        }
        if let Some(why) = st.exit {
            drop(st);
            // A release in flight ends first, also in its disable, with no arm here to take.
            // If it releases, it ends the daemon itself.
            let _parked = d.lock_session();
            finish(&d, &socket, why);
        }
        // Last, so the fault lines above came from the stopped loop's snapshot.
        drop(st);
        d.park_stopped_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use maker_arm::tracking::TrackingParams;
    use maker_arm::PULL_IN_SPEED;
    use std::sync::atomic::AtomicU8;

    fn tracking() -> Result<TrackingController, String> {
        let c = ArmConfig::maker_arm_v1();
        let v = serde_json::from_str(include_str!("../tests/fixtures/dynamics_test.json"));
        let (model, _) = files::dynamics_from_json(&v.unwrap()).unwrap();
        TrackingController::new(model, TrackingParams::default(), &c, None)
            .map_err(|e| e.to_string())
    }

    /// A tracking loop on `backend`, with `hook` applied to the session after enable.
    fn started_on(
        backend: Box<dyn CanBackend>,
        hook: impl FnOnce(&mut Session),
    ) -> (RunningArm, Arc<TrackingShared>) {
        let c = ArmConfig::maker_arm_v1();
        let mut s = Session::connect(backend, c).unwrap();
        s.enable().unwrap();
        hook(&mut s);
        let ctrl = tracking().unwrap();
        let shared = ctrl.shared();
        (s.start(Box::new(ctrl), None).unwrap(), shared)
    }

    /// A tracking loop on a sim arm, with `hook` applied to the sim after enable.
    fn started(hook: impl FnOnce(&mut SimArm)) -> (RunningArm, Arc<TrackingShared>) {
        let sim = SimArm::new(&ArmConfig::maker_arm_v1());
        started_on(Box::new(sim), |s| hook(s.backend_as_sim().unwrap()))
    }

    /// A sim the test reaches while the loop thread owns the session.
    #[derive(Clone)]
    struct Shared(Arc<Mutex<SimArm>>);

    impl CanBackend for Shared {
        fn send(
            &mut self,
            id: u32,
            data: &[u8; 8],
        ) -> Result<(), maker_arm_transport::TransportError> {
            self.0.lock().unwrap().send(id, data)
        }

        fn recv(
            &mut self,
            timeout: Duration,
        ) -> Result<Option<(u32, [u8; 8])>, maker_arm_transport::TransportError> {
            self.0.lock().unwrap().recv(timeout)
        }

        fn listen(
            &mut self,
            window: Duration,
        ) -> Result<Option<(u32, [u8; 8])>, maker_arm_transport::TransportError> {
            self.0.lock().unwrap().listen(window)
        }
    }

    /// A sim behind a 48 V supply the test can cut: while off, every send fails with ENOBUFS
    /// and nothing arrives, as on the real arm after a supply drop.
    #[derive(Clone)]
    struct Supply {
        sim: Arc<Mutex<SimArm>>,
        off: Arc<AtomicBool>,
        /// This motor's frame on its own id never arrives (0: none), as motor 5's on the real
        /// arm on 2026-11-19 08:25.
        lost_own_frame: Arc<AtomicU8>,
    }

    impl Supply {
        fn new() -> Supply {
            Supply {
                sim: Arc::new(Mutex::new(SimArm::new(&ArmConfig::maker_arm_v1()))),
                off: Arc::new(AtomicBool::new(false)),
                lost_own_frame: Arc::new(AtomicU8::new(0)),
            }
        }

        /// Power comes back: these motors restart first (none for a loose cable).
        fn restore(&self, cycle: &[u8]) {
            self.sim.lock().unwrap().power_cycle_motors(cycle);
            self.off.store(false, Ordering::Relaxed);
        }

        fn disables(&self) -> Vec<u32> {
            let sim = self.sim.lock().unwrap();
            (1..=7).map(|m| sim.disables(m)).collect()
        }

        fn all_enabled(&self) -> bool {
            let sim = self.sim.lock().unwrap();
            (1..=7).all(|m| sim.enabled(m))
        }
    }

    impl CanBackend for Supply {
        fn send(
            &mut self,
            id: u32,
            data: &[u8; 8],
        ) -> Result<(), maker_arm_transport::TransportError> {
            if self.off.load(Ordering::Relaxed) {
                return Err(maker_arm_transport::TransportError::Io(
                    "No buffer space available (os error 105)".into(),
                ));
            }
            self.sim.lock().unwrap().send(id, data)
        }

        fn recv(
            &mut self,
            timeout: Duration,
        ) -> Result<Option<(u32, [u8; 8])>, maker_arm_transport::TransportError> {
            if self.off.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let lost = u32::from(self.lost_own_frame.load(Ordering::Relaxed));
            match self.sim.lock().unwrap().recv(timeout)? {
                Some((id, data)) if lost != 0 && id == lost && data[..2] == [0xA5, 0x5A] => {
                    Ok(None)
                }
                f => Ok(f),
            }
        }

        fn listen(
            &mut self,
            window: Duration,
        ) -> Result<Option<(u32, [u8; 8])>, maker_arm_transport::TransportError> {
            if self.off.load(Ordering::Relaxed) {
                return Ok(None);
            }
            self.sim.lock().unwrap().listen(window)
        }
    }

    /// The supply goes off until the loop stops on its own.
    fn cut(d: &Daemon, s: &Supply) {
        s.off.store(true, Ordering::Relaxed);
        let end = Instant::now() + Duration::from_secs(5);
        while !d.lock().arm.as_ref().is_some_and(RunningArm::loop_finished) {
            assert!(Instant::now() < end, "the loop did not stop");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// `cut`, then the accept loop parks the stopped loop: fault 9 (transport), session kept.
    fn drop_supply(d: &Daemon, s: &Supply) {
        cut(d, s);
        d.park_stopped_loop();
        let f = d.state_frame(&d.lock(), 0);
        assert_eq!((f.mode, f.fault), (Mode::Fault, 9));
        assert!(d.lock().arm.is_none() && d.lock().lost.is_some());
        assert!(d.lock_session().is_some());
    }

    #[test]
    fn a_supply_drop_releases_by_itself_after_every_motor_restarted() {
        // 2026-11-18: 11 drops of the 48 V adapter. After a stable power-up, each motor sends a
        // frame on its own id.
        let supply = Supply::new();
        let (mut d, _) = daemon_on(true, Box::new(supply.clone()));
        d.recover_after = Duration::from_millis(100);
        let before = d.state_frame(&d.lock(), 1).q;
        drop_supply(&d, &supply);
        // During the wait, a signal holds, and an enable is refused.
        on_signal(&d, Path::new("/nonexistent"));
        assert_eq!(d.lock().mode, Mode::Fault);
        let (mut a, _b) = UnixStream::pair().unwrap();
        assert_eq!(d.enable(&mut a, 2).mode, Mode::Fault);
        assert!(d.lock_session().is_some());
        // Motor 1 comes back one turn away.
        {
            let mut sim = supply.sim.lock().unwrap();
            let p = sim.position(1);
            sim.set_position(1, p - std::f64::consts::TAU);
        }
        supply.restore(&[1, 2, 3, 4, 5, 6, 7]);
        d.read_parked().unwrap();
        assert_eq!(
            d.lock().mode,
            Mode::Fault,
            "answering for less than recover_after"
        );
        std::thread::sleep(Duration::from_millis(120));
        d.read_parked().unwrap();
        let f = d.state_frame(&d.lock(), 3);
        assert_eq!((f.mode, f.fault), (Mode::Released, 0));
        assert!(
            (f.q[0] - before[0]).abs() < 1e-3,
            "{} vs {}",
            f.q[0],
            before[0]
        );
        assert!(d.lock().lost.is_none());
        assert_eq!(d.enable(&mut a, 4).mode, Mode::Holding);
    }

    #[test]
    fn a_lost_own_id_frame_still_releases_by_itself() {
        // The real arm, 2026-11-19 08:25: a stable power-up, but motor 5's frame on its own id
        // never came. Its 0x7FFE announcement did.
        let supply = Supply::new();
        let (d, _) = daemon_on(true, Box::new(supply.clone()));
        drop_supply(&d, &supply);
        supply.lost_own_frame.store(5, Ordering::Relaxed);
        supply.restore(&[1, 2, 3, 4, 5, 6, 7]);
        d.read_parked().unwrap();
        assert_eq!(d.lock().mode, Mode::Released);
    }

    #[test]
    fn a_power_up_from_some_motors_keeps_the_wait() {
        // The supply's restart loop: only motors 2 and 3 live long enough to send their frame.
        let supply = Supply::new();
        let (d, _) = daemon_on(true, Box::new(supply.clone()));
        drop_supply(&d, &supply);
        supply.restore(&[2, 3]);
        for _ in 0..3 {
            d.read_parked().unwrap();
        }
        assert_eq!(d.lock().mode, Mode::Fault);
        // A miss starts the wait again.
        supply.off.store(true, Ordering::Relaxed);
        d.read_parked().unwrap();
        assert!(d.lock().lost.as_ref().unwrap().answering_since.is_none());
        supply.restore(&[1, 4, 5, 6, 7]);
        d.read_parked().unwrap();
        assert_eq!(d.lock().mode, Mode::Released);
    }

    #[test]
    fn a_cable_fault_never_releases_by_itself() {
        // A loose cable looks like a drop, but the motors keep power and their last command.
        let supply = Supply::new();
        let (d, _) = daemon_on(true, Box::new(supply.clone()));
        drop_supply(&d, &supply);
        let before = supply.disables();
        supply.restore(&[]);
        for _ in 0..5 {
            d.read_parked().unwrap();
        }
        assert_eq!(d.lock().mode, Mode::Fault);
        assert_eq!(
            supply.disables(),
            before,
            "no disable without a power-up frame"
        );
        assert!(supply.all_enabled());
        // The operator's release disables at once.
        release_now(&d);
        let sim = supply.sim.lock().unwrap();
        assert!((1..=7).all(|m| !sim.enabled(m)));
    }

    #[test]
    fn a_release_with_silent_motors_stays_up_in_fault() {
        let supply = Supply::new();
        let (d, _) = daemon_on(true, Box::new(supply.clone()));
        // Before the park: the release takes the stopped loop, and its disable fails.
        cut(&d, &supply);
        let (mut a, _b) = UnixStream::pair().unwrap();
        // An exit here would end the test binary.
        assert_eq!(d.release(&mut a, 1).mode, Mode::Fault);
        assert!(d.lock().lost.is_some() && d.lock_session().is_some());
        // After the park: the motors are still silent.
        assert_eq!(d.release(&mut a, 2).mode, Mode::Fault);
        // The failed disables left the session Connected: the power-up frames still count, and
        // the daemon releases by itself.
        supply.restore(&[1, 2, 3, 4, 5, 6, 7]);
        d.read_parked().unwrap();
        assert_eq!(d.lock().mode, Mode::Released);
    }

    #[test]
    fn a_foreign_host_frame_never_releases_by_itself() {
        // A loose cable, plugged back in, then the vendor's scan from another process: its fault
        // queries on ids 1 to 7 loop back to the daemon's socket.
        let supply = Supply::new();
        let (d, _) = daemon_on(true, Box::new(supply.clone()));
        drop_supply(&d, &supply);
        supply.restore(&[]);
        for _ in 0..3 {
            {
                let mut sim = supply.sim.lock().unwrap();
                for m in 1..=7 {
                    sim.queue_raw(m, [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0xFB]);
                }
            }
            d.read_parked().unwrap();
        }
        assert_eq!(d.lock().mode, Mode::Fault);
        assert!(supply.all_enabled());
    }

    #[test]
    fn a_closed_transport_ends_the_daemon_on_a_failed_release() {
        // The USB-CAN adapter was unplugged: no motor can ever answer on this socket, so the
        // daemon must end and free the bus lock, as before the wait.
        let closed = || Box::new(SessionError::Transport(TransportError::Closed));
        let not_disabled = |cause| SessionError::NotDisabled {
            motors: vec![1],
            cause,
        };
        assert!(transport_closed(&not_disabled(Some(closed()))));
        assert!(transport_closed(&SessionError::LoopStopped {
            error: closed(),
            release: Some(Box::new(not_disabled(None))),
        }));
        let io = || Box::new(SessionError::Transport(TransportError::Io("105".into())));
        assert!(!transport_closed(&not_disabled(Some(io()))));
        assert!(!transport_closed(&SessionError::LoopStopped {
            error: io(),
            release: Some(Box::new(not_disabled(None))),
        }));
    }

    /// Each disable frame takes this long, as a motor's answer over CAN does.
    const SLOW_DISABLE: Duration = Duration::from_millis(10);

    /// A sim that runs its hook before each disable frame: the checked disable sends 14.
    struct OnDisable(SimArm, fn());

    impl CanBackend for OnDisable {
        fn send(
            &mut self,
            id: u32,
            data: &[u8; 8],
        ) -> Result<(), maker_arm_transport::TransportError> {
            let disable = maker_arm_protocol::mit::encode_disable((id & 0x7F) as u8);
            if (id, *data) == (disable.id, disable.data) {
                self.1();
            }
            self.0.send(id, data)
        }

        fn recv(
            &mut self,
            timeout: Duration,
        ) -> Result<Option<(u32, [u8; 8])>, maker_arm_transport::TransportError> {
            self.0.recv(timeout)
        }

        fn listen(
            &mut self,
            window: Duration,
        ) -> Result<Option<(u32, [u8; 8])>, maker_arm_transport::TransportError> {
            self.0.listen(window)
        }

        fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
            self.0.as_any_mut()
        }
    }

    /// A daemon on a sim arm past its first tick; `real` as on a real interface. The loop runs
    /// with the stock limits and never moves the sim. The daemon gets a J2 upper limit 0.3 rad
    /// below the measured pose, so Activate must pull that pose in. Also returns that limit.
    fn daemon(real: bool) -> (Daemon, f64) {
        daemon_on(real, Box::new(SimArm::new(&ArmConfig::maker_arm_v1())))
    }

    /// `daemon` on `backend`.
    fn daemon_on(real: bool, backend: Box<dyn CanBackend>) -> (Daemon, f64) {
        let (arm, shared) = started_on(backend, |_| {});
        first_tick(
            &arm,
            &shared,
            &AtomicBool::new(false),
            Duration::from_secs(1),
        )
        .unwrap();
        let measured = arm.snapshot().unwrap().arm.motors[1].position;
        let mut c = ArmConfig::maker_arm_v1();
        c.joints[1].q_hi = measured - 0.3 + c.limit_margin;
        let hi = measured - 0.3;
        assert!(hi > c.joints[1].q_lo + c.limit_margin);
        (daemon_of(real, arm, shared, c), hi)
    }

    /// A daemon with the limits of `c` on a loop past its first tick.
    fn daemon_of(real: bool, arm: RunningArm, shared: Arc<TrackingShared>, c: ArmConfig) -> Daemon {
        Daemon {
            config: c,
            state: Mutex::new(State {
                arm: Some(arm),
                shared,
                parked: None,
                mode: Mode::Holding,
                active: false,
                target: [0.0; ARM_DOF],
                last_command: Instant::now(),
                clamped: 0,
                refused: 0,
                command: None,
                exit: None,
                lost: None,
            }),
            session: Mutex::new(None),
            tracking: Box::new(tracking),
            rt: None,
            grip: GripMap::new(1.0, 0.0).unwrap(),
            grip_window: 0.1,
            digest: 0,
            exit_with_client: false,
            real,
            socket: PathBuf::new(),
            recover_after: Duration::ZERO,
        }
    }

    /// R27: Activate takes the measured pose clamped into the limits as the jump reference.
    fn activate_clamps(d: &Daemon, hi: f64) {
        let mut st = d.lock();
        d.activate(&mut st);
        assert!(st.active);
        assert!((st.target[1] - hi).abs() < 1e-9, "{}", st.target[1]);
        let mut q = [0.0; ROW];
        q[..ARM_DOF].copy_from_slice(&st.target);
        d.command(&mut st, &q);
        assert_eq!(st.mode, Mode::Following);
        q[1] = hi - 0.06;
        d.command(&mut st, &q);
        assert_eq!(st.mode, Mode::Refused);
    }

    /// Runs `f` on the released session's sim.
    fn on_sim<T>(d: &Daemon, f: impl FnOnce(&mut SimArm) -> T) -> T {
        let mut s = d.lock_session();
        f(s.as_mut().expect("released").backend_as_sim().unwrap())
    }

    fn release_now(d: &Daemon) {
        let (mut a, _b) = UnixStream::pair().unwrap();
        assert_eq!(d.release(&mut a, 1).mode, Mode::Released);
        assert_eq!(d.lock().mode, Mode::Released);
    }

    #[test]
    fn activate_takes_the_jump_reference_from_inside_the_limits() {
        let (d, hi) = daemon(false);
        activate_clamps(&d, hi);
    }

    #[test]
    fn the_first_command_at_the_measured_pose_is_not_a_jump() {
        // The real arm, 2026-11-18: J2 rested 0.054 rad outside its limit, and the client's
        // first command, the measured pose, was refused as a jump from the clamped target.
        let (d, hi) = daemon(false);
        let mut st = d.lock();
        d.activate(&mut st);
        let snap = st.arm.as_ref().and_then(RunningArm::snapshot).unwrap();
        let mut q = [0.0; ROW];
        for (q, m) in q.iter_mut().zip(&snap.arm.motors) {
            *q = m.position;
        }
        assert!(q[1] - hi > JUMP_MAX_RAD, "J2 rests outside its limit");
        d.command(&mut st, &q);
        assert_eq!((st.mode, st.refused), (Mode::Following, 0));
        assert!((st.target[1] - hi).abs() < 1e-9, "{}", st.target[1]);
        // More than JUMP_MAX_RAD from the target after the clamp.
        q[1] = hi - 0.06;
        d.command(&mut st, &q);
        assert_eq!((st.mode, st.refused), (Mode::Refused, 1));
    }

    #[test]
    fn an_activate_and_a_command_during_the_pull_in_do_not_speed_it_up() {
        // The shoulder rests 0.3 rad past its limit, so the loop brings it inside over 1.5 s.
        // Before, Activate and each command gave the plan a row at the limit, and the
        // tracking controller took the joint there as fast as its reference filter allows.
        let c = ArmConfig::maker_arm_v1();
        let j2 = c.joints[1].clone();
        let mut sim = SimArm::new(&c);
        sim.set_position(j2.motor_id, j2.to_motor(j2.q_hi + 0.3));
        let (arm, shared) = started_on(Box::new(sim), |_| {});
        first_tick(
            &arm,
            &shared,
            &AtomicBool::new(false),
            Duration::from_secs(1),
        )
        .unwrap();
        let d = daemon_of(false, arm, shared, c.clone());
        let mut st = d.lock();
        d.activate(&mut st);
        assert!(st.active);
        // The jump reference is the pose clamped into the limits, as ever (R27).
        assert!((st.target[1] - j2.q_hi).abs() < 1e-9, "{}", st.target[1]);
        std::thread::sleep(Duration::from_millis(50));
        // The client's first command is the measured pose: accepted, and counted as clamped.
        let snap = st.arm.as_ref().and_then(RunningArm::snapshot).unwrap();
        let mut q = [0.0; ROW];
        for (q, m) in q.iter_mut().zip(&snap.arm.motors) {
            *q = m.position;
        }
        assert!(q[1] - j2.q_hi > 0.2, "still far outside: {}", q[1]);
        d.command(&mut st, &q);
        assert_eq!((st.mode, st.refused, st.clamped), (Mode::Following, 0, 1));
        assert!((st.target[1] - j2.q_hi).abs() < 1e-9, "{}", st.target[1]);
        std::thread::sleep(Duration::from_millis(100));
        let arm = st.arm.as_ref().unwrap();
        let open = arm.snapshot().unwrap().open;
        assert!(open[1] > 0.1, "the pull-in is still under way: {open:?}");
        let (records, dropped) = arm.drain();
        assert_eq!(dropped, 0);
        assert!(records.len() > 20, "{} ticks", records.len());
        let step = PULL_IN_SPEED / c.control_rate_hz;
        for w in records.windows(2) {
            let moved = (w[1].sent[1].pos - w[0].sent[1].pos).abs();
            assert!(moved <= step + 1e-12, "tick {}: {moved} rad", w[1].tick);
        }
    }

    #[test]
    fn a_clamped_command_counts_once() {
        // maker_arm_ros2's V1 launch test asserts `clamped == 0` after its MoveIt goals.
        let (d, hi) = daemon(false);
        let mut st = d.lock();
        d.activate(&mut st);
        let mut q = [0.0; ROW];
        q[..ARM_DOF].copy_from_slice(&st.target);
        // Inside the limits. The gripper entry (the jaw in metres) never counts.
        d.command(&mut st, &q);
        assert_eq!((st.mode, st.clamped), (Mode::Following, 0));
        // Outside J2's limit, but within JUMP_MAX_RAD of the target after the clamp.
        q[1] = hi + 0.02;
        d.command(&mut st, &q);
        assert_eq!((st.mode, st.refused, st.clamped), (Mode::Following, 0, 1));
        assert!((st.target[1] - hi).abs() < 1e-9, "{}", st.target[1]);
    }

    #[test]
    fn on_a_real_interface_a_release_reads_the_motors_and_an_enable_holds_again() {
        let (d, hi) = daemon(true);
        release_now(&d);
        assert!(d.lock().arm.is_none());
        let before = d.state_frame(&d.lock(), 2);
        assert_eq!(before.mode, Mode::Released);
        // Torque off on every motor; move J1 by hand.
        on_sim(&d, |sim| {
            assert!((1..=7).all(|m| !sim.enabled(m) && sim.enables(m) == 1));
            sim.set_position(1, sim.position(1) + 0.2);
        });
        d.read_parked().unwrap();
        let after = d.state_frame(&d.lock(), 3);
        assert!(
            ((after.q[0] - before.q[0]).abs() - 0.2).abs() < 1e-3,
            "{} then {}",
            before.q[0],
            after.q[0]
        );
        assert_eq!(after.mode, Mode::Released);
        on_sim(&d, |sim| {
            assert!((1..=7).all(|m| !sim.enabled(m) && sim.enables(m) == 1));
        });
        // A client stays released: Activate, a command and Deactivate change nothing.
        let ctl = |op| ClientFrame::Control { seq: 4, op };
        for f in [
            ctl(Op::Activate),
            ClientFrame::Command { seq: 5, q: after.q },
            ctl(Op::Deactivate),
        ] {
            assert_eq!(d.handle(Role::Command, f).unwrap().mode, Mode::Released);
        }
        // A second release answers released and sends nothing.
        release_now(&d);
        let (mut a, _b) = UnixStream::pair().unwrap();
        let f = d.enable(&mut a, 6);
        assert_eq!(f.mode, Mode::Holding);
        assert!(d.lock_session().is_none());
        assert!(!d.lock().active, "the client must Activate");
        activate_clamps(&d, hi);
    }

    #[test]
    fn the_other_clients_get_their_replies_during_the_ramp() {
        // Ruling R36: the ramp runs off the state lock. The ROS 2 client waits 50 ms.
        let (d, _) = daemon(true);
        std::thread::scope(|s| {
            let release = s.spawn(|| release_now(&d));
            std::thread::sleep(Duration::from_millis(300));
            let t = Instant::now();
            let poll = ClientFrame::Control {
                seq: 2,
                op: Op::Poll,
            };
            let f = d.handle(Role::Monitor, poll).unwrap();
            assert!(
                t.elapsed() < Duration::from_millis(500),
                "{:?}",
                t.elapsed()
            );
            assert_eq!(f.mode, Mode::Holding);
            assert!(!release.is_finished(), "the ramp lasts RELEASE_RAMP_S");
            release.join().unwrap();
        });
    }

    #[test]
    fn the_other_clients_get_their_replies_during_the_disable() {
        // The real arm, 2026-11-18: at each release every client's Poll waited 27-31 ms for the
        // checked disable, and the ros2_control loop overran.
        let sim = SimArm::new(&ArmConfig::maker_arm_v1());
        let slow = || std::thread::sleep(SLOW_DISABLE);
        let (d, _) = daemon_on(true, Box::new(OnDisable(sim, slow)));
        let before = d.state_frame(&d.lock(), 1);
        std::thread::scope(|s| {
            let release = s.spawn(|| release_now(&d));
            // After the ramp, the release takes the arm out for the disable.
            while d.lock().arm.is_some() {
                std::thread::sleep(Duration::from_millis(1));
            }
            let t = Instant::now();
            let poll = ClientFrame::Control {
                seq: 2,
                op: Op::Poll,
            };
            let f = d.handle(Role::Monitor, poll).unwrap();
            let took = t.elapsed();
            assert!(
                !release.is_finished(),
                "the disable takes 14 x SLOW_DISABLE"
            );
            assert!(took < Duration::from_millis(10), "{took:?}");
            assert_eq!(f.mode, Mode::Holding);
            for (j, (a, b)) in f.q.iter().zip(&before.q).enumerate() {
                assert!((a - b).abs() < 1e-3, "joint {j}: {:?}", f.q);
            }
            // The sim's motors are at 35 C. Never 0.0.
            assert!(
                f.temp.iter().all(|t| *t == 35.0 || t.is_nan()),
                "{:?}",
                f.temp
            );
            release.join().unwrap();
        });
        on_sim(&d, |sim| assert!((1..=7).all(|m| !sim.enabled(m))));
    }

    #[test]
    fn a_panic_in_the_disable_answers_fault() {
        // No arm and no pose is a fault, as it was with the disable under the state lock.
        let sim = SimArm::new(&ArmConfig::maker_arm_v1());
        let (d, _) = daemon_on(true, Box::new(OnDisable(sim, || panic!("injected"))));
        let (mut a, _b) = UnixStream::pair().unwrap();
        let released = std::thread::scope(|s| s.spawn(|| d.release(&mut a, 1)).join());
        assert!(released.is_err(), "the panic reaches the client's thread");
        let poll = ClientFrame::Control {
            seq: 2,
            op: Op::Poll,
        };
        let f = d.handle(Role::Monitor, poll).unwrap();
        assert_eq!(f.mode, Mode::Fault);
        // A second release finds no arm, and must not answer Released.
        assert_eq!(d.release(&mut a, 3).mode, Mode::Fault);
    }

    #[test]
    fn a_fault_during_the_ramp_answers_fault_and_holds() {
        let sim = Shared(Arc::new(Mutex::new(
            SimArm::new(&ArmConfig::maker_arm_v1()),
        )));
        let (d, _) = daemon_on(true, Box::new(sim.clone()));
        let hot = {
            let sim = sim.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                sim.0.lock().unwrap().set_temperature(3, 80.0);
            })
        };
        let (mut a, _b) = UnixStream::pair().unwrap();
        // An exit here would end the test binary.
        let f = d.release(&mut a, 1);
        hot.join().unwrap();
        assert_eq!((f.mode, f.fault), (Mode::Fault, 4));
        {
            let st = d.lock();
            assert_eq!(st.mode, Mode::Fault);
            let arm = st.arm.as_ref().expect("the loop holds");
            assert!(arm.ramp_held() && !arm.loop_finished());
        }
        assert!(d.lock_session().is_none());
        assert!((1..=7).all(|m| sim.0.lock().unwrap().enabled(m)));
        // A second release ramps the fault hold down and releases.
        release_now(&d);
        assert!((1..=7).all(|m| !sim.0.lock().unwrap().enabled(m)));
    }

    #[test]
    fn enable_in_any_other_mode_is_refused_and_sends_nothing() {
        let (d, _) = daemon(true);
        for m in [Mode::Holding, Mode::Following, Mode::Refused, Mode::Fault] {
            d.lock().mode = m;
            let (mut a, _b) = UnixStream::pair().unwrap();
            d.enable(&mut a, 1);
            let st = d.lock();
            assert_eq!(st.mode, m);
            assert!(st.arm.is_some());
        }
        let arm = d.lock().arm.take().unwrap();
        let (mut s, _) = arm.stop_and_disable();
        let sim = s.backend_as_sim().unwrap();
        assert!((1..=7).all(|m| sim.enables(m) == 1));
    }

    #[test]
    fn a_failed_enable_gate_stays_released() {
        let (d, _) = daemon(true);
        release_now(&d);
        let (mut a, _b) = UnixStream::pair().unwrap();
        let c = ArmConfig::maker_arm_v1();
        let j2 = &c.joints[1];
        let at = on_sim(&d, |sim| {
            let at = sim.position(2);
            // Past the 0.35 rad enable window.
            sim.set_position(2, j2.to_motor(j2.q_hi + 0.5));
            at
        });
        assert_eq!(d.enable(&mut a, 2).mode, Mode::Released);
        on_sim(&d, |sim| {
            assert!((1..=7).all(|m| !sim.enabled(m) && sim.enables(m) == 1));
            sim.set_position(2, at);
            // Ruling R31: a joint at its 70 C health limit, refused before any torque.
            sim.set_temperature(3, 70.0);
        });
        assert_eq!(d.enable(&mut a, 3).mode, Mode::Released);
        on_sim(&d, |sim| {
            assert!((1..=7).all(|m| !sim.enabled(m) && sim.enables(m) == 1));
            sim.set_temperature(3, 35.0);
        });
        assert_eq!(d.enable(&mut a, 4).mode, Mode::Holding);
    }

    #[test]
    fn a_motor_that_restarted_a_turn_away_reads_right_and_enables() {
        // The real arm, 2026-11-18: released, the emergency stop restarted every motor, and
        // motor 1 then reported its position one turn lower. The enable refused it at -6.293 rad.
        let (d, _) = daemon(true);
        release_now(&d);
        d.read_parked().unwrap();
        let before = d.state_frame(&d.lock(), 1).q;
        on_sim(&d, |sim| {
            sim.set_position(1, sim.position(1) - std::f64::consts::TAU)
        });
        d.read_parked().unwrap();
        let after = d.state_frame(&d.lock(), 2).q;
        assert!((after[0] - before[0]).abs() < 1e-3, "{after:?}");
        let (mut a, _b) = UnixStream::pair().unwrap();
        assert_eq!(d.enable(&mut a, 3).mode, Mode::Holding);
    }

    #[test]
    fn a_silent_motor_at_enable_stays_released_and_sends_no_disable() {
        // As with the emergency stop pressed while parked: the fault query gets no reply.
        let (d, _) = daemon(true);
        release_now(&d);
        let disables = |sim: &mut SimArm| (1..=7).map(|m| sim.disables(m)).collect::<Vec<_>>();
        let before = on_sim(&d, |sim| {
            sim.set_muted(3, true);
            disables(sim)
        });
        let (mut a, _b) = UnixStream::pair().unwrap();
        // An exit here would end the test binary.
        assert_eq!(d.enable(&mut a, 2).mode, Mode::Released);
        on_sim(&d, |sim| {
            assert!((1..=7).all(|m| !sim.enabled(m) && sim.enables(m) == 1));
            assert_eq!(disables(sim), before, "no disable after a failed gate");
            sim.set_muted(3, false);
        });
        assert_eq!(d.enable(&mut a, 3).mode, Mode::Holding);
    }

    #[test]
    fn only_a_disable_that_fails_claims_torque() {
        let muted = || {
            let c = ArmConfig::maker_arm_v1();
            let mut s = Session::connect(Box::new(SimArm::new(&c)), c).unwrap();
            s.backend_as_sim().unwrap().set_muted(3, true);
            s
        };
        // Released: the gate failed before any enable frame. The log line says torque off.
        let fail = |sweep| match start(muted(), tracking().unwrap(), None, sweep) {
            Ok(_) => panic!("a silent motor enabled"),
            Err(e) => e,
        };
        let e = fail(false);
        assert!(!e.torque);
        assert_eq!(e.why, "enable: motor 3 did not reply -- check bus/power");
        // At the start a dead daemon may have left motor 3 on, and it does not confirm off.
        let e = fail(true);
        assert!(e.torque && e.why.contains("; disable: "), "{}", e.why);
    }

    #[test]
    fn an_arm_another_program_holds_is_never_swept() {
        // Motor 2 is in run mode before the enable: a disable at the start would drop the arm
        // that program holds, so the start disables nothing and claims torque.
        let held = || {
            let c = ArmConfig::maker_arm_v1();
            let mut sim = SimArm::new(&c);
            let f = maker_arm_protocol::mit::encode_enable(2);
            sim.send(f.id, &f.data).unwrap();
            Session::connect(Box::new(sim), c).unwrap()
        };
        for sweep in [false, true] {
            let Err(e) = start(held(), tracking().unwrap(), None, sweep) else {
                panic!("a held arm enabled");
            };
            assert!(e.torque);
            assert!(
                e.why.starts_with("enable: motors 2 are in run mode"),
                "{}",
                e.why
            );
            let mut s = e.session;
            let sim = s.backend_as_sim().unwrap();
            assert!(sim.enabled(2));
            assert!((1..=7).all(|m| sim.disables(m) == 0 && sim.enables(m) == u32::from(m == 2)));
        }
    }

    #[test]
    fn a_bus_another_program_talks_on_is_never_swept() {
        // Another program drives the arm when the enable comes: the start sends nothing at
        // all and claims torque.
        for sweep in [false, true] {
            let c = ArmConfig::maker_arm_v1();
            let mut s = Session::connect(Box::new(SimArm::new(&c)), c).unwrap();
            let sim = s.backend_as_sim().unwrap();
            sim.queue_overheard(0x003, [0x80, 0x00, 0x80, 0x01, 0x33, 0x19, 0x98, 0x00]);
            let sent = sim.frames_sent();
            let Err(e) = start(s, tracking().unwrap(), None, sweep) else {
                panic!("enabled over another program");
            };
            assert!(e.torque);
            assert!(
                e.why
                    .starts_with("enable: another program is talking on the bus"),
                "{}",
                e.why
            );
            let mut s = e.session;
            assert_eq!(s.backend_as_sim().unwrap().frames_sent(), sent);
        }
    }

    #[test]
    fn the_first_enable_refuses_a_joint_at_its_health_limit() {
        // Ruling R31, through the start path of `run`: no torque, and the reason names it.
        let c = ArmConfig::maker_arm_v1();
        let mut s = Session::connect(Box::new(SimArm::new(&c)), c).unwrap();
        s.backend_as_sim().unwrap().set_temperature(3, 70.0);
        let Err(e) = start(s, tracking().unwrap(), None, true) else {
            panic!("a hot joint enabled");
        };
        assert!(!e.torque);
        assert_eq!(e.why, "enable: motor 3 is 70.0 degC, too hot to enable");
        let mut s = e.session;
        let sim = s.backend_as_sim().unwrap();
        assert!((1..=7).all(|m| sim.enables(m) == 0));
    }

    #[test]
    fn a_signal_holds_unless_released() {
        let (d, _) = daemon(true);
        on_signal(&d, Path::new("/nonexistent"));
        let st = d.lock();
        assert_eq!(st.mode, Mode::Holding);
        // A signal never releases: the loop still runs, enabled.
        let arm = st.arm.as_ref().unwrap();
        assert!(!arm.loop_finished());
        assert_eq!(
            arm.snapshot().unwrap().state,
            maker_arm::SessionState::Enabled
        );
    }

    /// Ruling R33. `on_signal` exits the process, so the released case runs in a child: this
    /// test binary again, with the socket and the bus name in its environment.
    #[test]
    fn a_signal_while_released_ends_the_daemon_and_frees_the_socket_and_the_bus() {
        const NAME: &str =
            "serve::tests::a_signal_while_released_ends_the_daemon_and_frees_the_socket_and_the_bus";
        if let (Some(socket), Ok(iface)) =
            (std::env::var_os("R33_SOCKET"), std::env::var("R33_IFACE"))
        {
            let _bus = maker_arm_transport::bus_lock(&iface).unwrap();
            let socket = PathBuf::from(socket);
            let _listener = UnixListener::bind(&socket).unwrap();
            let (d, _) = daemon(true);
            release_now(&d);
            on_signal(&d, &socket);
            panic!("a released daemon outlived a signal");
        }
        let dir = std::env::temp_dir().join(format!("mas-r33-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let socket = dir.join("s.sock");
        // Only a lock name: no such device is opened.
        let iface = format!("vcanr{}", std::process::id());
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .env("R33_SOCKET", &socket)
            .env("R33_IFACE", &iface)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "{stdout}");
        assert!(
            stdout.contains("SERVE_EXIT signal while released"),
            "{stdout}"
        );
        assert!(!socket.exists());
        assert!(
            maker_arm_transport::bus_lock(&iface).is_ok(),
            "the bus lock is free"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    /// `stop` exits the process, so the released daemon runs in a child: this test binary
    /// again, with the socket and the bus name in its environment. This process is the
    /// `maker-arm-cli stop` client.
    #[test]
    fn a_stop_while_released_ends_the_daemon_and_frees_the_socket_and_the_bus() {
        const NAME: &str =
            "serve::tests::a_stop_while_released_ends_the_daemon_and_frees_the_socket_and_the_bus";
        if let (Some(socket), Ok(iface)) =
            (std::env::var_os("STOP_SOCKET"), std::env::var("STOP_IFACE"))
        {
            let _bus = maker_arm_transport::bus_lock(&iface).unwrap();
            let (mut d, _) = daemon(true);
            d.socket = PathBuf::from(socket);
            release_now(&d);
            for s in UnixListener::bind(&d.socket).unwrap().incoming() {
                d.serve(s.unwrap());
            }
            unreachable!("incoming() never ends");
        }
        let dir = std::env::temp_dir().join(format!("mas-stop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let socket = dir.join("s.sock");
        // Only a lock name: no such device is opened.
        let iface = format!("vcans{}", std::process::id());
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .env("STOP_SOCKET", &socket)
            .env("STOP_IFACE", &iface)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let t0 = Instant::now();
        while !socket.exists() {
            assert!(t0.elapsed() < Duration::from_secs(10), "no daemon socket");
            std::thread::sleep(TICK);
        }
        let stopped = stop(&iface, Some(&socket));
        if stopped.is_err() {
            // A daemon that outlived the stop accepts clients forever.
            let _ = child.kill();
        }
        let out = child.wait_with_output().unwrap();
        let log = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(stopped, Ok(()), "{log}");
        assert_eq!(out.status.code(), Some(0), "{log}");
        assert!(log.contains("SERVE_EXIT stop"), "{log}");
        assert!(!socket.exists());
        assert!(
            maker_arm_transport::bus_lock(&iface).is_ok(),
            "the bus lock is free"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_stop_while_holding_changes_nothing() {
        let (d, _) = daemon(true);
        let dir = std::env::temp_dir().join(format!("mas-stop-hold-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let socket = dir.join("s.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        std::thread::scope(|s| {
            s.spawn(|| d.serve(listener.accept().unwrap().0));
            let e = stop("vcan0", Some(&socket)).unwrap_err();
            assert!(
                e.contains("holding") && e.contains("maker-arm-cli release"),
                "{e}"
            );
        });
        let st = d.lock();
        assert_eq!(st.mode, Mode::Holding);
        assert!(st.arm.as_ref().is_some_and(|a| !a.loop_finished()));
        assert!(socket.exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn only_the_typed_word_enables() {
        let t = |text: &str| typed(&mut text.as_bytes(), "enable");
        assert!(t("ENABLE\n") && t(" enable \n") && t("ENABLE"));
        for no in ["", "\n", "no\n", "ENABLED\n", "RELEASE\n", "\nENABLE\n"] {
            assert!(!t(no), "{no:?}");
        }
        struct Broken;
        impl std::io::Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::Other.into())
            }
        }
        let mut r = std::io::BufReader::new(Broken);
        assert!(!typed(&mut r, "enable"));
    }

    #[test]
    fn status_names_the_hottest_motor() {
        let mut f = StateFrame {
            seq: 0,
            mode: Mode::Released,
            digest: 0,
            t: 0.0,
            q: [0.0; ROW],
            dq: [0.0; ROW],
            effort: [0.0; ROW],
            temp: [35.0; ROW],
            fault: 0,
            clamped: 0,
            refused: 0,
        };
        f.temp[2] = 61.5;
        let line = status_line(&f);
        let v: serde_json::Value =
            serde_json::from_str(line.strip_prefix("STATUS ").unwrap()).unwrap();
        assert_eq!(v["mode"], "released");
        assert_eq!(v["temp_max_c"], 61.5);
        assert_eq!(v["temp_max_motor"], 3);
    }

    fn frame_with_temp(temp: [f64; ROW]) -> StateFrame {
        StateFrame {
            seq: 0,
            mode: Mode::Released,
            digest: 0,
            t: 0.0,
            q: [0.0; ROW],
            dq: [0.0; ROW],
            effort: [0.0; ROW],
            temp,
            fault: 0,
            clamped: 0,
            refused: 0,
        }
    }

    fn status_json(f: &StateFrame) -> serde_json::Value {
        serde_json::from_str(status_line(f).strip_prefix("STATUS ").unwrap()).unwrap()
    }

    #[test]
    fn status_gives_null_for_a_motor_with_no_reply() {
        let mut t = [35.0; ROW];
        t[4] = f64::NAN;
        t[2] = 61.5;
        let v = status_json(&frame_with_temp(t));
        assert_eq!(v["temp_c"][4], serde_json::Value::Null);
        assert_eq!(v["temp_c"][2], 61.5);
        assert_eq!(v["no_reply"], serde_json::json!([5]));
        assert_eq!(
            (v["temp_max_c"].clone(), v["temp_max_motor"].clone()),
            (61.5.into(), 3.into())
        );
        let v = status_json(&frame_with_temp([35.0; ROW]));
        assert_eq!(v["no_reply"], serde_json::json!([]));
        // A silent motor never wins the maximum, even if the others are cold.
        let mut t = [20.0; ROW];
        t[0] = f64::NAN;
        assert_eq!(status_json(&frame_with_temp(t))["temp_max_c"], 20.0);
    }

    #[test]
    fn status_gives_null_maxima_when_no_motor_answers() {
        let v = status_json(&frame_with_temp([f64::NAN; ROW]));
        assert_eq!(v["temp_max_c"], serde_json::Value::Null);
        assert_eq!(v["temp_max_motor"], serde_json::Value::Null);
        assert_eq!(v["no_reply"], serde_json::json!([1, 2, 3, 4, 5, 6, 7]));
    }

    #[test]
    fn a_frame_before_any_read_has_no_temperature() {
        let (d, _) = daemon(true);
        d.lock().arm = None;
        let f = d.state_frame(&d.lock(), 1);
        assert!(f.temp.iter().all(|t| t.is_nan()));
        assert_eq!(
            status_json(&f)["temp_c"],
            serde_json::json!([null, null, null, null, null, null, null])
        );
    }

    #[test]
    fn a_motor_silent_for_over_a_second_has_no_temperature_released() {
        let (d, _) = daemon(true);
        release_now(&d);
        d.read_parked().unwrap();
        assert!(d
            .state_frame(&d.lock(), 1)
            .temp
            .iter()
            .all(|t| t.is_finite()));
        on_sim(&d, |sim| sim.set_muted(3, true));
        std::thread::sleep(Duration::from_millis(1100));
        d.read_parked().unwrap();
        let f = d.state_frame(&d.lock(), 2);
        assert!(f.temp[2].is_nan(), "{:?}", f.temp);
        assert_eq!(f.temp.iter().filter(|t| t.is_nan()).count(), 1);
    }

    #[test]
    fn a_motor_silent_for_over_a_second_has_no_temperature_enabled() {
        let sim = Shared(Arc::new(Mutex::new(
            SimArm::new(&ArmConfig::maker_arm_v1()),
        )));
        let (d, _) = daemon_on(true, Box::new(sim.clone()));
        assert!(d
            .state_frame(&d.lock(), 1)
            .temp
            .iter()
            .all(|t| t.is_finite()));
        sim.0.lock().unwrap().set_muted(3, true);
        std::thread::sleep(Duration::from_millis(1300));
        let f = d.state_frame(&d.lock(), 2);
        assert!(f.temp[2].is_nan(), "{:?}", f.temp);
        assert!(f.temp[0].is_finite());
    }

    #[test]
    fn the_new_fault_reasons_have_their_own_codes() {
        let age = 1.0;
        assert_eq!(
            fault_code(&FaultReason::FaultReplyTimeout { motor_id: 7, age }),
            6
        );
        assert_eq!(fault_code(&FaultReason::Warning { motor_id: 7 }), 7);
        // The existing codes are unchanged.
        assert_eq!(
            fault_code(&FaultReason::FeedbackTimeout { motor_id: 1, age }),
            1
        );
        let detail = String::new();
        assert_eq!(fault_code(&FaultReason::BadCommand { detail }), 5);
        let detail = String::new();
        assert_eq!(fault_code(&FaultReason::Transport { detail }), 9);
        assert_eq!(fault_code(&FaultReason::MotorRestarted { motor_id: 2 }), 8);
    }

    #[test]
    fn only_a_released_reply_counts_as_released() {
        assert!(released(Mode::Released).is_ok());
        for m in [Mode::Fault, Mode::Holding, Mode::Following, Mode::Refused] {
            let e = released(m).unwrap_err();
            assert!(
                e.contains("release failed") && e.contains("Support the arm"),
                "{e}"
            );
        }
    }

    #[test]
    fn the_first_tick_wait_returns_once_the_clock_runs() {
        let (arm, shared) = started(|_| {});
        let quiet = AtomicBool::new(false);
        first_tick(&arm, &shared, &quiet, Duration::from_secs(1)).unwrap();
        assert!(shared.clock().is_some());
    }

    /// No feedback after enable for longer than the feedback timeout, so the first tick's
    /// health check faults.
    fn stale(_: &mut SimArm) {
        std::thread::sleep(Duration::from_millis(300));
    }

    #[test]
    fn a_fault_at_the_first_tick_ends_the_wait_with_its_reason() {
        // The fault hold never calls the controller, so the tracking clock never starts.
        let (arm, shared) = started(stale);
        let quiet = AtomicBool::new(false);
        let t = Instant::now();
        let e = first_tick(&arm, &shared, &quiet, Duration::from_secs(5)).unwrap_err();
        assert!(e.contains("feedback timeout"), "{e}");
        assert!(t.elapsed() < Duration::from_secs(1));
        assert!(shared.clock().is_none());
    }

    #[test]
    fn a_signal_ends_the_first_tick_wait() {
        let (arm, shared) = started(stale);
        let e = first_tick(
            &arm,
            &shared,
            &AtomicBool::new(true),
            Duration::from_secs(5),
        );
        assert!(e.unwrap_err().contains("interrupted"));
    }
}
