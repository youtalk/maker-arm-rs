//! Arm session: state machine and bus I/O over the RobStride MIT protocol,
//! following the vendor SDK's arm.py (maker-arm-sdk 0245316, spec 6.2).
//! Connect listens before its first frame and refuses a bus that another
//! program talks on. Then it sends each motor a non-clearing fault query,
//! reads its state only after a clean answer and leaves it on a zero-gain
//! command unless it is in run mode, infers parameter access from a
//! RUN_MODE read, and chooses the 2π wrap correction. Enable listens and
//! probes in the same way, chooses the wrap again from fresh positions,
//! then refuses a reported fault, a motor in run mode (maker-arm-sdk
//! a8adf2c), a pose outside the grace window, a hot gripper and a joint at
//! its health limit, arms the gripper watchdog where parameters work, then
//! preloads each motor with a zero-gain frame before it enables it. Disable
//! is checked per motor, then the gripper watchdog is restored.
//!
//! Legacy firmware keeps a dead program's command (a v1 arm, candumps of
//! 2026-12-17). About 0.1 s after the last frame on the bus, a motor drops
//! its torque: the arm falls, and the vendor's "joints 1 to 6 keep holding
//! their last command" does not hold there. The motor keeps its enable and
//! its command, and its next frame revives it. One clearing state read
//! threw the wrist joint 0.33 rad back to the dead program's target in
//! 0.2 s, at the torque of the old gains, and during a connect that read
//! every motor once and then sent parameter reads 120 ms apart, the arm
//! moved in jerks. A frame for another motor did not wake a motor: under
//! this probe two joints were still at rest at their first reading, 4 to
//! 9 ms after the first frame on the bus and 1 ms after their own fault
//! query, with a torque of up to 1.8 N m that was still rising. A control
//! frame replaces the command: joints that got a zero-gain frame gave no
//! torque through every later read. So the probe sends each motor its
//! zero-gain frame right after its state read, about 1.5 ms after its
//! first frame, and every motor before anything slow. On that arm, a
//! `hold` after a killed `hold` then moved the wrist joint 0.004 rad, with
//! the dead program's target 0.39 rad away.
//! A program that holds a legacy arm therefore sends all the time, and a
//! silent bus means that none holds it: that is what the listening tells.
//! Firmware that reports mode keeps holding without traffic, and there
//! mode 2 tells.
//!
//! One backend, one socket: commands and replies share a single
//! `CanBackend`, which also resolves the SocketCAN loopback hazard from the
//! MA0 report (a socket never receives its own sent frames; only OTHER
//! sockets on the interface do).
//!
//! One frame on the bus at a time: every motor replies on the same CAN id,
//! so two pending replies collide (P2 on the real arm: thousands of error
//! frames and fault-reply timeouts). Every frame goes through `exchange`,
//! which waits for the reply, or for a timeout, before the next frame. The
//! fast sweeps (the control loop, the fault poll, the release's first two
//! passes, the clearing frames) wait `reply_wait_us`; the checks that need
//! an answer wait `REPLY_TIMEOUT`. A parameter frame to legacy firmware gets
//! no reply: `read_param` still waits `PARAM_TIMEOUT` for one, because its
//! silence is how the session tells that firmware apart.
//!
//! Some firmware (the Maker Arm Pro's, from maker-arm-sdk a8adf2c) answers a
//! parameter frame on the host id with no motor id. Its first byte looks
//! like one: a `RUN_MODE` reply reads as a fault status from motor 5. One
//! parameter access is in flight at a time, so its reply is taken as that
//! access's, and is never routed to a motor.

use crate::clamp::ClampError;
use crate::config::ArmConfig;
use crate::control_loop::{Ramp, ReplyTimes};
use crate::controller::HoldController;
use crate::health::{FaultReason, HealthMonitor};
use crate::sim::SimArm;
use crate::state::{ArmCommand, ArmState, MotorState};
use maker_arm_protocol::{self as p, mit};
use maker_arm_transport::{CanBackend, Stamp, TransportError, POWER_UP_ID};
use std::collections::HashSet;
use std::f64::consts::TAU;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionState {
    Connected,
    Enabled,
    Fault,
}

#[derive(Debug)]
pub enum SessionError {
    Transport(TransportError),
    Clamp(ClampError),
    /// A motor did not reply in time: to the probe, the preload or the
    /// enable.
    Probe {
        motor_id: u8,
    },
    /// The motor reports a fault word. The fault is kept, never cleared.
    MotorFault {
        motor_id: u8,
        word: u32,
    },
    RunMode {
        motor_id: u8,
        value: u8,
    },
    /// The gripper is at or above its enable temperature, or a joint at or
    /// above `temp_hold_c`.
    TooHot {
        motor_id: u8,
        celsius: f64,
    },
    /// The enable reply shows a mode other than 2 (run).
    EnableMode {
        motor_id: u8,
        mode: u8,
    },
    EnableVerify {
        motor_id: u8,
        index: u16,
    },
    PositionOutOfRange {
        motor_id: u8,
        joint_pos: f64,
    },
    /// The 2π wrap chosen for the motor's position (at connect, or again
    /// before an enable) maps part of the joint's CONFIGURED range outside
    /// the encoder's `[p_min, p_max]` window. Distinct from
    /// [`SessionError::PositionOutOfRange`] on purpose: the arm's current
    /// pose is fine, but commands near this limit would silently saturate
    /// in `float_to_uint`, so the operator's action is different (re-zero
    /// the motor, or rotate it one full turn) rather than "move the joint
    /// back into range".
    RangeNotMappable {
        motor_id: u8,
        wrap: f64,
        joint_bound: f64,
        motor_pos: f64,
        encoder_limit: f64,
    },
    WrongState {
        expected: &'static str,
    },
    /// A frame arrived while this session listened, before the first frame
    /// of a connect or of an enable: another program is talking on the bus.
    /// The session sent nothing. `id` is that frame's CAN id.
    BusBusy {
        id: u32,
    },
    /// The enable's probe found these motors in run mode, on firmware that
    /// reports mode: another program holds the arm, or left it energized.
    /// The enable's zero-gain preload would drop it, and so would the
    /// release after a failed enable. These motors were only read, and
    /// torque stays as that program left it.
    HeldByAnotherProgram {
        motors: Vec<u8>,
    },
    /// The checked disable could not confirm these motors off. They may
    /// still hold torque. `cause` is the first other error of the sweep.
    NotDisabled {
        motors: Vec<u8>,
        cause: Option<Box<SessionError>>,
    },
    /// The control loop had stopped on `error` before the release.
    /// `release` is the checked disable's error, `None` when it
    /// confirmed every motor off.
    LoopStopped {
        error: Box<SessionError>,
        release: Option<Box<SessionError>>,
    },
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SessionError::Transport(e) => write!(f, "transport: {e}"),
            SessionError::Clamp(e) => write!(f, "clamp: {e}"),
            SessionError::Probe { motor_id } => {
                write!(f, "motor {motor_id} did not reply -- check bus/power")
            }
            SessionError::MotorFault { motor_id, word } => {
                // A word of 0 means only the feedback fault flag was seen.
                let text = match word {
                    0 => "fault flag set".to_string(),
                    _ => mit::fault_text(*word),
                };
                write!(
                    f,
                    "motor {motor_id} reports a fault: {text} (word {word:#010x}) -- fault kept. \
                     Fix the cause, then press and release the emergency stop, or run the \
                     vendor `maker-arm scan --clear-faults`"
                )
            }
            SessionError::RunMode { motor_id, value } => {
                write!(
                    f,
                    "motor {motor_id} RUN_MODE is {value}, not 0 (MIT control)"
                )
            }
            SessionError::TooHot { motor_id, celsius } => {
                write!(
                    f,
                    "motor {motor_id} is {celsius:.1} degC, too hot to enable"
                )
            }
            SessionError::EnableMode { motor_id, mode } => {
                write!(
                    f,
                    "motor {motor_id} enable rejected: mode {mode}, not 2 (run)"
                )
            }
            SessionError::EnableVerify { motor_id, index } => {
                write!(
                    f,
                    "motor {motor_id} failed param verify for index {index:#06x}"
                )
            }
            SessionError::PositionOutOfRange {
                motor_id,
                joint_pos,
            } => {
                write!(
                    f,
                    "motor {motor_id} at {joint_pos:.3} rad is outside its limit window"
                )
            }
            SessionError::RangeNotMappable {
                motor_id,
                wrap,
                joint_bound,
                motor_pos,
                encoder_limit,
            } => {
                write!(
                    f,
                    "motor {motor_id}: with the {wrap:+.3} rad wrap its position needs, its \
                     configured limit {joint_bound:.3} rad maps to {motor_pos:.3} rad in the \
                     motor frame, past the encoder limit {encoder_limit:.3} rad -- commands \
                     near that limit would saturate silently. Re-zero this motor, or rotate \
                     it one full turn, so its whole configured range fits inside the encoder \
                     range"
                )
            }
            SessionError::WrongState { expected } => {
                write!(f, "operation requires state {expected}")
            }
            SessionError::BusBusy { id } => {
                write!(
                    f,
                    "another program is talking on the bus: a frame with id {id:#05x} arrived \
                     while this one listened. Nothing was sent. Stop that program, then try \
                     again. A motor that powered up a moment ago also sends one frame: then \
                     try again in a few seconds"
                )
            }
            SessionError::HeldByAnotherProgram { motors } => {
                let ids: Vec<String> = motors.iter().map(u8::to_string).collect();
                write!(
                    f,
                    "motors {} are in run mode: another program holds the arm, or left it \
                     energized. They were only read. Release the arm from that program, or \
                     support it and press the emergency stop, then enable again",
                    ids.join(", ")
                )
            }
            SessionError::NotDisabled { motors, cause } => {
                let ids: Vec<String> = motors.iter().map(u8::to_string).collect();
                write!(f, "motors {} did not confirm the disable", ids.join(", "))?;
                if let Some(c) = cause {
                    write!(f, " ({c})")?;
                }
                write!(f, " -- they may still hold torque")
            }
            SessionError::LoopStopped { error, release } => {
                write!(f, "the control loop had stopped: {error}")?;
                match release {
                    Some(r) => write!(f, "; the release then failed: {r}"),
                    None => write!(f, "; the release confirmed every motor off"),
                }
            }
        }
    }
}

impl std::error::Error for SessionError {}

impl From<TransportError> for SessionError {
    fn from(e: TransportError) -> Self {
        SessionError::Transport(e)
    }
}

impl From<ClampError> for SessionError {
    fn from(e: ClampError) -> Self {
        SessionError::Clamp(e)
    }
}

struct MotorSlot {
    /// Joint-coordinate state; `feedback_age` is recomputed on read.
    state: MotorState,
    /// Raw motor position of the last feedback (before wrap/offset).
    raw_position: f64,
    /// 2π correction added to the raw motor position (0, +2π, or -2π), from
    /// `Session::choose_wraps`.
    wrap: f64,
    last_feedback: Option<Instant>,
    last_fault_reply: Option<Instant>,
    /// When `poll_fault` last sent this motor a fault query.
    last_fault_query: Option<Instant>,
    /// The motor did not reply to its last frame in time.
    missed: bool,
}

pub struct Session {
    backend: Box<dyn CanBackend>,
    config: ArmConfig,
    state: SessionState,
    slots: Vec<MotorSlot>,
    started: Instant,
    pub(crate) tick: u64,
    pub(crate) health: HealthMonitor,
    pub(crate) fault: Option<FaultReason>,
    /// Faults found after the first one while the arm holds, as the
    /// vendor's `fault_reasons`.
    pub(crate) later_faults: Vec<FaultReason>,
    pub(crate) fault_hold: Option<HoldController>,
    /// When the loop last sent the released gripper its disable.
    pub(crate) release_sent: Option<Instant>,
    /// When the current run of transport errors in `tick` began.
    pub(crate) failing_since: Option<Instant>,
    /// The gripper's slot and the last target sent to it (joint rad).
    pub(crate) grip_sent: Option<(usize, f64)>,
    /// The controller's gravity torque in the last command sent (N m), which the fault hold
    /// keeps sending. Empty before the first.
    pub(crate) gravity: Vec<f64>,
    /// The last command sent, after the clamp: the release ramp starts from it.
    pub(crate) sent: ArmCommand,
    /// How far each joint's limit window is still open past its limit (rad):
    /// past the upper limit when positive, past the lower when negative
    /// (`clamp_command_open`). An enable opens each window as far as the
    /// pose it measured, and every tick closes it by `PULL_IN_SPEED`. Empty
    /// while disabled.
    pub(crate) open: Vec<f64>,
    /// The release ramp, from the tick it starts after to the end of the loop.
    pub(crate) ramp: Option<Ramp>,
    /// How long each motor's reply to the last tick's frame took, in seconds
    /// (`TickRecord::reply`).
    pub(crate) reply_took: Vec<f64>,
    /// Where each motor's reply to the last tick's frame was when (`TickRecord::reply_times`).
    /// Empty unless the backend notes the times of its frames.
    pub(crate) reply_times: Vec<ReplyTimes>,
    /// The zeros of `ReplyTimes`: the system's clock when the loop had the first reply that
    /// came with its times, and the adapter's clock at its own first stamp.
    stamp_zero: Option<Duration>,
    stamp_hw_zero: Option<Duration>,
    /// The gripper's CAN_TIMEOUT from before enable, kept for the restore.
    watchdog_restore: Option<u32>,
    /// The MCU ids announced on extended id 0x7FFE since the last enable.
    power_ups: HashSet<u64>,
    /// The index of the parameter read or write in flight (`with_param`).
    awaited_param: Option<u16>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("state", &self.state)
            .field("motors", &self.slots.len())
            .finish()
    }
}

// The vendor's timing (arm.py and motor.py).
const REPLY_TIMEOUT: Duration = Duration::from_millis(50);
const REPLY_TRIES: u32 = 3;
const PARAM_TIMEOUT: Duration = Duration::from_millis(120);
const PARAM_TRIES: u32 = 2;
/// Between a parameter write and its read-back.
const PARAM_SPACING: Duration = Duration::from_millis(5);
/// Between two motors' enables, and between two clearing frames.
const MOTOR_SPACING: Duration = Duration::from_millis(10);

/// How long a bus must stay silent before the first frame goes out. On
/// legacy firmware a motor drops its torque about 0.1 s after the last
/// frame on the bus (0.3 s of silence found the wrist joint of a v1 arm
/// already falling, 2026-12-17), so a program that holds such an arm sends
/// more often than that.
pub const LISTEN: Duration = Duration::from_millis(300);

/// Listens for [`LISTEN`] on a bus this process has sent nothing on, or has
/// just drained. `Some(id)` is the CAN id of a frame from another program,
/// and the caller sends nothing.
///
/// A motor that powers up is no program. It announces its MCU id on
/// extended id 0x7FFE, and 0.2 to 1.2 s later it sends that MCU id once
/// more on its own motor id, where another program's control frames go
/// too. `announced` holds the MCU ids heard so far: an announcement joins
/// it, and a frame on a motor id counts as a power-up only with a payload
/// that is in it. Each power-up frame goes to `power_up`, and the listening
/// goes on. With an empty `announced`, a motor's own-id frame whose
/// announcement came before the listening reads as another program: the
/// caller tries again.
pub fn overhear(
    backend: &mut dyn CanBackend,
    announced: &mut HashSet<u64>,
    mut power_up: impl FnMut(u32, &[u8; 8]),
) -> Result<Option<u32>, TransportError> {
    let deadline = Instant::now() + LISTEN;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let Some((id, data)) = backend.listen(left)? else {
            return Ok(None);
        };
        let mcu = u64::from_be_bytes(data);
        if id == POWER_UP_ID {
            announced.insert(mcu);
        } else if id > 0x7F || !announced.contains(&mcu) {
            return Ok(Some(id));
        }
        power_up(id, &data);
        if left.is_zero() {
            return Ok(None);
        }
    }
}

impl Session {
    pub fn connect(
        backend: Box<dyn CanBackend>,
        config: ArmConfig,
    ) -> Result<Session, SessionError> {
        let slots = config
            .joints
            .iter()
            .map(|_| MotorSlot {
                state: MotorState::stale(),
                raw_position: 0.0,
                wrap: 0.0,
                last_feedback: None,
                last_fault_reply: None,
                last_fault_query: None,
                missed: false,
            })
            .collect();
        let health = HealthMonitor::new(&config);
        let mut s = Session {
            backend,
            config,
            state: SessionState::Connected,
            slots,
            started: Instant::now(),
            tick: 0,
            health,
            fault: None,
            later_faults: Vec::new(),
            fault_hold: None,
            release_sent: None,
            failing_since: None,
            grip_sent: None,
            gravity: Vec::new(),
            sent: Vec::new(),
            open: Vec::new(),
            ramp: None,
            reply_took: Vec::new(),
            reply_times: Vec::new(),
            stamp_zero: None,
            stamp_hw_zero: None,
            watchdog_restore: None,
            power_ups: HashSet::new(),
            awaited_param: None,
        };
        s.listen()?;
        s.probe_all()?;
        let motor_ids: Vec<u8> = s.config.joints.iter().map(|j| j.motor_id).collect();
        // Parameter access, inferred per motor from a RUN_MODE read.
        for (i, &m) in motor_ids.iter().enumerate() {
            let mut reply = None;
            for _ in 0..PARAM_TRIES {
                reply = s.read_param(m, p::param_index::RUN_MODE)?;
                if reply.is_some() {
                    break;
                }
            }
            if let Some(raw) = reply {
                s.slots[i].state.params = true;
                if raw[0] != 0 {
                    return Err(SessionError::RunMode {
                        motor_id: m,
                        value: raw[0],
                    });
                }
            }
        }
        s.choose_wraps()?;
        Ok(s)
    }

    /// The 2π wrap correction (upstream convention), from each motor's last
    /// raw position: the first of 0, +2π and -2π that puts the joint inside
    /// its limits widened by `enable_limit_grace`. Connect calls it, enable
    /// calls it again with fresh positions, and so does each released read:
    /// a motor that restarted, as after the emergency stop, can report its
    /// position one turn away. A motor that fits no wrap
    /// (`PositionOutOfRange`) or whose wrap cannot map its configured range
    /// (`RangeNotMappable`) keeps its old wrap. Every motor is tried, and
    /// the first error comes back.
    fn choose_wraps(&mut self) -> Result<(), SessionError> {
        let grace = self.config.enable_limit_grace;
        let mut first_err = None;
        for (j, slot) in self.config.joints.iter().zip(&mut self.slots) {
            let (lo, hi) = (j.q_lo - grace, j.q_hi + grace);
            let raw = slot.raw_position;
            let Some(wrap) = [0.0, TAU, -TAU].into_iter().find(|w| {
                let q = j.to_joint(raw + w);
                q.is_finite() && q >= lo && q <= hi
            }) else {
                first_err.get_or_insert(SessionError::PositionOutOfRange {
                    motor_id: j.motor_id,
                    joint_pos: j.to_joint(raw + slot.wrap),
                });
                continue;
            };
            // The wrap is chosen from where the arm HAPPENS to be parked,
            // but the control loop's output stage sends
            // `to_motor(q) - wrap` for every commanded q in
            // `q_lo..q_hi`. If either end of that configured range falls
            // outside the encoder's `[p_min, p_max]` window,
            // `float_to_uint` would clamp it to the rail with no error --
            // a silently truncated position command at full kp (the
            // reviewer measured 1.61 rad of truncation on J3 with
            // `clamped: false` reported). Refuse instead: the motor needs
            // re-zeroing or a full turn before it can be driven safely.
            // Checked against BOTH bounds, since a negative `direction`
            // swaps which joint bound maps highest.
            let params = j.model.params();
            let unmappable = [j.q_lo, j.q_hi]
                .into_iter()
                .map(|bound| (bound, j.to_motor(bound) - wrap))
                .find(|&(_, m)| !(m >= params.p_min && m <= params.p_max));
            if let Some((joint_bound, motor_pos)) = unmappable {
                first_err.get_or_insert(SessionError::RangeNotMappable {
                    motor_id: j.motor_id,
                    wrap,
                    joint_bound,
                    motor_pos,
                    encoder_limit: if motor_pos > params.p_max {
                        params.p_max
                    } else {
                        params.p_min
                    },
                });
                continue;
            }
            slot.wrap = wrap;
            slot.state.position = j.to_joint(raw + wrap);
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Refuses a bus that another program talks on, before the first frame
    /// of a connect or of an enable ([`overhear`]). A motor's power-up
    /// frames heard meanwhile are dispatched like any other.
    fn listen(&mut self) -> Result<(), SessionError> {
        let mut announced = self.power_ups.clone();
        let mut power_ups = Vec::new();
        let heard = overhear(self.backend.as_mut(), &mut announced, |id, data| {
            power_ups.push((id, *data));
        });
        for (id, data) in power_ups {
            self.dispatch(id, &data);
        }
        heard?.map_or(Ok(()), |id| Err(SessionError::BusBusy { id }))
    }

    /// Probes every motor in order. On legacy firmware a motor that is
    /// not probed keeps the command a dead program left, and whatever
    /// talks to it next revives that command. So once a motor has
    /// answered, the sweep goes on to the last motor whatever a motor
    /// reports, and the first error comes back after it: every motor that
    /// answers is on a zero-gain command by then. While no motor has
    /// answered, the first error ends the sweep, as on an unpowered arm. A
    /// transport error always ends it.
    fn probe_all(&mut self) -> Result<(), SessionError> {
        let motor_ids: Vec<u8> = self.config.joints.iter().map(|j| j.motor_id).collect();
        let (mut answered, mut first_err) = (false, None);
        for m in motor_ids {
            match self.probe(m) {
                Ok(()) => answered = true,
                Err(SessionError::Probe { motor_id }) if !answered => {
                    return Err(SessionError::Probe { motor_id });
                }
                Err(e @ SessionError::Transport(_)) => return Err(e),
                Err(e) => {
                    answered = true;
                    first_err.get_or_insert(e);
                }
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    /// The vendor's order: a non-clearing fault query first, then the
    /// clearing state read only after a clean answer, so a reported fault
    /// is never erased. Then a zero-gain frame at the measured pose, which
    /// replaces a command that a dead program left in the motor and
    /// produces no torque. A motor that reports run mode or calibration
    /// gets none: on firmware that reports mode, another program may hold
    /// the arm through that motor, and the frame would drop it.
    fn probe(&mut self, motor_id: u8) -> Result<(), SessionError> {
        let idx = self.index_of(motor_id).expect("known motor");
        if !self.ask(idx, mit::encode_fault_query(motor_id), true, REPLY_TRIES)? {
            return Err(SessionError::Probe { motor_id });
        }
        let word = self.slots[idx].state.fault_word;
        if word != 0 {
            return Err(SessionError::MotorFault { motor_id, word });
        }
        if !self.ask(idx, mit::encode_clear_fault(motor_id), false, REPLY_TRIES)? {
            return Err(SessionError::Probe { motor_id });
        }
        let st = self.slots[idx].state;
        if st.fault_flag {
            return Err(SessionError::MotorFault {
                motor_id,
                word: st.fault_word,
            });
        }
        if st.mode == 0 && !self.ask(idx, self.zero_gain(idx), false, REPLY_TRIES)? {
            return Err(SessionError::Probe { motor_id });
        }
        Ok(())
    }

    /// A control frame for motor slot `idx` at its measured pose with no
    /// gains and no torque.
    fn zero_gain(&self, idx: usize) -> p::Frame {
        let j = &self.config.joints[idx];
        mit::encode_control(
            j.motor_id,
            self.slots[idx].raw_position,
            0.0,
            0.0,
            0.0,
            0.0,
            j.model.params(),
        )
        .expect("a measured position always encodes")
    }

    /// Drains the queue, then sends `f` to motor slot `idx` and waits
    /// `REPLY_TIMEOUT` for its reply, up to `tries` times. False when none
    /// came. The drain comes first, so a late reply to an earlier frame
    /// cannot pass for this one.
    fn ask(
        &mut self,
        idx: usize,
        f: p::Frame,
        fault: bool,
        tries: u32,
    ) -> Result<bool, SessionError> {
        for _ in 0..tries {
            self.drain()?;
            if self.send_to(idx, f, fault, REPLY_TIMEOUT)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Sends `f` to motor slot `idx`, then waits up to `timeout` for that
    /// motor's reply: a fault status when `fault`, else feedback. Every
    /// frame that arrives meanwhile is dispatched. False when no reply
    /// came, which is not a fault by itself.
    pub(crate) fn send_to(
        &mut self,
        idx: usize,
        f: p::Frame,
        fault: bool,
        timeout: Duration,
    ) -> Result<bool, SessionError> {
        let j = &self.config.joints[idx];
        let (m, params) = (j.motor_id, j.model.params());
        let got = self.exchange(f, timeout, &mut |id, data| {
            let parsed = mit::parse_frame(id, data, params);
            match parsed {
                Some(mit::Parsed::Feedback(fb)) => !fault && fb.motor_id == m,
                Some(mit::Parsed::Fault(s)) => fault && s.motor_id == m,
                _ => false,
            }
        })?;
        self.slots[idx].missed = !got;
        Ok(got)
    }

    /// The times of the reply that the last `send_to` got, from a backend that notes them
    /// (`CanBackend::last_stamp`), counted from this session's first such reply.
    pub(crate) fn last_reply_times(&mut self) -> Option<ReplyTimes> {
        let stamp = self.backend.last_stamp()?;
        Some(self.times_of(stamp))
    }

    fn times_of(&mut self, stamp: Stamp) -> ReplyTimes {
        let zero = *self.stamp_zero.get_or_insert(stamp.seen);
        let hw_zero = self.stamp_hw_zero.or(stamp.hw);
        self.stamp_hw_zero = hw_zero;
        // In whole nanoseconds first: a time since the epoch has no microsecond left in f64.
        let since = |t: Option<Duration>, zero: Option<Duration>| match (t, zero) {
            (Some(t), Some(zero)) => (t.as_nanos() as i128 - zero.as_nanos() as i128) as f64 * 1e-9,
            _ => f64::NAN,
        };
        ReplyTimes {
            hw: since(stamp.hw, hw_zero),
            sw: since(stamp.sw, Some(zero)),
            seen: since(Some(stamp.seen), Some(zero)),
        }
    }

    /// `CanBackend::send_and_wait`, then every frame it saw is dispatched,
    /// also after a receive error.
    fn exchange(
        &mut self,
        f: p::Frame,
        timeout: Duration,
        reply: &mut dyn FnMut(u32, &[u8; 8]) -> bool,
    ) -> Result<bool, SessionError> {
        let mut seen = Vec::new();
        let got = self
            .backend
            .send_and_wait(f.id, &f.data, timeout, &mut |id, data| {
                seen.push((id, *data));
                reply(id, data)
            });
        for (id, data) in seen {
            self.dispatch(id, &data);
        }
        Ok(got?)
    }

    fn index_of(&self, motor_id: u8) -> Option<usize> {
        self.config
            .joints
            .iter()
            .position(|j| j.motor_id == motor_id)
    }

    /// Routes one raw frame into the right motor slot. Anything that is
    /// not an MIT reply is ignored, except a frame on a motor's own id:
    /// that is the motor's power-up announcement, so it restarted with
    /// torque off. Legacy firmware gives no other sign. It is kept in any
    /// state until the next enable clears it. It can go missing while the
    /// host polls, so the serve daemon counts the 0x7FFE announcement
    /// (`power_ups`) instead. A host command on that id (bytes 0 to 5 all 0xFF: enable,
    /// disable, fault query, clear, zero) is not one: on CAN_RAW, another
    /// process's frames loop back to this socket.
    pub(crate) fn dispatch(&mut self, id: u32, data: &[u8; 8]) {
        if id == POWER_UP_ID {
            self.power_ups.insert(u64::from_be_bytes(*data));
            return;
        }
        // A parameter reply on the host id names no motor. Routed by its
        // first byte, it would land on another motor as a fault status or
        // feedback.
        if self
            .awaited_param
            .is_some_and(|i| mit::parse_host_param_reply(id, data, i).is_some())
        {
            return;
        }
        let Some(idx) = mit::reply_motor_id(id, data).and_then(|m| self.index_of(m)) else {
            let host = data[..6] == [0xFF; 6];
            if let Some(i) = u8::try_from(id).ok().and_then(|m| self.index_of(m)) {
                self.slots[i].state.restarted |= !host;
            }
            return;
        };
        let j = &self.config.joints[idx];
        let slot = &mut self.slots[idx];
        match mit::parse_frame(id, data, j.model.params()) {
            Some(mit::Parsed::Feedback(fb)) => {
                slot.raw_position = fb.position;
                slot.state = MotorState {
                    position: j.to_joint(fb.position + slot.wrap),
                    velocity: j.direction * fb.velocity,
                    torque: j.direction * fb.torque,
                    temperature: fb.temperature,
                    mode: fb.mode,
                    fault_flag: fb.fault,
                    warning_flag: fb.warning,
                    feedback_age: 0.0,
                    ..slot.state
                };
                slot.last_feedback = Some(Instant::now());
            }
            Some(mit::Parsed::Fault(fs)) => {
                slot.state.fault_word = fs.word;
                slot.last_fault_reply = Some(Instant::now());
            }
            // Parameter replies are consumed synchronously by read_param.
            Some(mit::Parsed::Param(_)) | None => {}
        }
    }

    /// Non-blocking drain of everything queued on the bus.
    pub(crate) fn drain(&mut self) -> Result<(), SessionError> {
        while let Some((id, data)) = self.backend.recv(Duration::ZERO)? {
            self.dispatch(id, &data);
        }
        Ok(())
    }

    /// Runs `f` as the one parameter access to `index` in flight. Meanwhile
    /// `dispatch` drops a host-id parameter reply for `index`.
    fn with_param<T>(
        &mut self,
        index: u16,
        f: impl FnOnce(&mut Self) -> Result<T, SessionError>,
    ) -> Result<T, SessionError> {
        self.awaited_param = Some(index);
        let r = f(self);
        self.awaited_param = None;
        r
    }

    /// Sends a parameter read and waits for its reply; `None` when none
    /// comes within `PARAM_TIMEOUT`. The reply comes on `0x300|id`, or on
    /// the host id with no motor id: this read is the only parameter access
    /// in flight, so that reply is this motor's. The queue is drained
    /// first, so a late reply to an earlier read cannot pass for this one.
    fn read_param(&mut self, motor_id: u8, index: u16) -> Result<Option<[u8; 4]>, SessionError> {
        let f = mit::encode_read_param(motor_id, index);
        let mut value = None;
        self.with_param(index, |s| {
            s.drain()?;
            s.exchange(f, PARAM_TIMEOUT, &mut |id, data| {
                value = mit::param_read_value(id, data, motor_id, index);
                value.is_some()
            })
        })?;
        Ok(value)
    }

    /// Writes a u32 parameter and reads it back `PARAM_SPACING` later. A
    /// write acknowledgement on the host id is dropped, unless it comes so
    /// late that the read-back takes it: on the host id the two look the
    /// same.
    fn write_param(
        &mut self,
        motor_id: u8,
        index: u16,
        value: u32,
    ) -> Result<Option<u32>, SessionError> {
        let f = mit::encode_write_param(motor_id, index, p::ParamValue::U32(value));
        self.with_param(index, |s| s.exchange(f, PARAM_SPACING, &mut |_, _| false))?;
        Ok(self.read_param(motor_id, index)?.map(u32::from_le_bytes))
    }

    pub fn enable(&mut self) -> Result<(), SessionError> {
        if self.state != SessionState::Connected {
            return Err(SessionError::WrongState {
                expected: "Connected",
            });
        }
        // Another program may have come to the bus since the connect: what
        // is queued is old, so it is drained, and only a fresh frame counts.
        self.drain()?;
        self.listen()?;
        // Gates: fresh fault status and position from every motor (cached
        // values never authorize torque), then limits and temperatures: the
        // gripper below its enable limit, every joint below the health limit
        // that would fault the first tick (ruling R31), before any torque.
        self.probe_all()?;
        self.refuse_run_mode()?;
        // The limit window: the wrap is chosen again from these fresh
        // positions, so a motor that restarted a turn away since connect
        // still enables, and one that fits no wrap is refused.
        self.choose_wraps()?;
        for (i, j) in self.config.joints.iter().enumerate() {
            let st = &self.slots[i].state;
            let limit = self
                .config
                .gripper
                .filter(|g| g.motor_id == j.motor_id)
                .map_or(self.config.temp_hold_c, |g| g.enable_temperature_c);
            if st.temperature >= limit {
                return Err(SessionError::TooHot {
                    motor_id: j.motor_id,
                    celsius: st.temperature,
                });
            }
        }
        if let Err(e) = self.arm_watchdog().and_then(|()| self.preload_and_enable()) {
            // A motor may already be torque-on: release every motor. A
            // release error wins, because it names a motor that may still
            // hold torque.
            return Err(self.disable_all().err().unwrap_or(e));
        }
        self.state = SessionState::Enabled;
        // A freshly (re-)enabled session starts clean: any fault info that
        // got us here no longer applies now that torque is back on, and the
        // health monitor must not carry forward stale per-motor counters.
        // Cleared on the success path only, so a failed enable keeps the
        // fault reason a caller most wants to read.
        self.fault = None;
        self.later_faults.clear();
        self.fault_hold = None;
        self.release_sent = None;
        self.failing_since = None;
        self.grip_sent = None;
        self.gravity.clear();
        self.sent.clear();
        self.ramp = None;
        self.open = self.measured_past_limits();
        self.health = HealthMonitor::new(&self.config);
        for slot in &mut self.slots {
            slot.state.restarted = false;
        }
        self.power_ups.clear();
        Ok(())
    }

    /// How far each joint's last measured position lies past the window the
    /// clamp keeps commands in (rad): positive past the upper edge, negative
    /// past the lower, 0 inside. A released arm rests on its supports, which
    /// for some joints is just past a limit, inside `enable_limit_grace`.
    fn measured_past_limits(&self) -> Vec<f64> {
        let margin = self.config.limit_margin;
        self.config
            .joints
            .iter()
            .zip(&self.slots)
            .map(|(j, slot)| {
                let q = slot.state.position;
                let (lo, hi) = (j.q_lo + margin, j.q_hi - margin);
                if q.is_finite() && lo <= hi {
                    q - q.clamp(lo, hi)
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// How far each joint's limit window is still open past its limit (rad),
    /// positive past the upper limit and negative past the lower: what is
    /// left of the pull-in after an enable. All 0 once every joint is inside
    /// its limits, and empty while disabled.
    pub fn open_limits(&self) -> &[f64] {
        &self.open
    }

    /// Refuses an arm that another program holds through a motor in run
    /// mode, from the probe's fresh readings: the probe sent that motor no
    /// zero-gain frame, and the enable's preload would drop the arm, as
    /// would the release after a failed enable. Only firmware that reports
    /// mode shows it. It keeps holding after its program died, so the bus
    /// can be silent. Legacy firmware always reports mode 0: a program
    /// that holds such an arm is heard on the bus instead (`listen`). The
    /// bus lock keeps a second live session of this crate off the bus.
    fn refuse_run_mode(&self) -> Result<(), SessionError> {
        let motors: Vec<u8> = self
            .config
            .joints
            .iter()
            .zip(&self.slots)
            .filter(|(_, slot)| slot.state.mode == 2)
            .map(|(j, _)| j.motor_id)
            .collect();
        if motors.is_empty() {
            Ok(())
        } else {
            Err(SessionError::HeldByAnotherProgram { motors })
        }
    }

    /// The vendor's motor watchdog: the gripper only, and only where the
    /// firmware has parameter access. The original value is kept for the
    /// restore after a checked disable.
    fn arm_watchdog(&mut self) -> Result<(), SessionError> {
        let Some(g) = self.config.gripper else {
            return Ok(());
        };
        let Some(idx) = self.index_of(g.motor_id) else {
            return Ok(());
        };
        if !self.slots[idx].state.params {
            return Ok(());
        }
        let index = p::param_index::CAN_TIMEOUT;
        let failed = SessionError::EnableVerify {
            motor_id: g.motor_id,
            index,
        };
        let Some(original) = self.read_param(g.motor_id, index)? else {
            return Err(failed);
        };
        self.watchdog_restore = Some(u32::from_le_bytes(original));
        let counts = g.can_timeout_ms * p::CAN_TIMEOUT_PER_MS;
        if self.write_param(g.motor_id, index, counts)? != Some(counts) {
            return Err(failed);
        }
        Ok(())
    }

    /// Per motor: a zero-gain frame at the measured pose, so the enable
    /// cannot resume a stale setpoint left by an earlier session, then the
    /// enable. Each needs a reply within `REPLY_TIMEOUT`, and the enable
    /// reply must show mode 2 where the firmware reports mode.
    fn preload_and_enable(&mut self) -> Result<(), SessionError> {
        for i in 0..self.config.joints.len() {
            let m = self.config.joints[i].motor_id;
            let f = self.zero_gain(i);
            if !self.ask(i, f, false, 1)? || !self.ask(i, mit::encode_enable(m), false, 1)? {
                return Err(SessionError::Probe { motor_id: m });
            }
            let st = self.slots[i].state;
            if st.fault_flag {
                return Err(SessionError::MotorFault {
                    motor_id: m,
                    word: st.fault_word,
                });
            }
            if st.params && st.mode != 2 {
                return Err(SessionError::EnableMode {
                    motor_id: m,
                    mode: st.mode,
                });
            }
            std::thread::sleep(MOTOR_SPACING);
        }
        Ok(())
    }

    /// The vendor's checked disable, best effort across every motor: a
    /// zero-gain frame at the measured pose (so a later enable cannot
    /// resume the old setpoint), a disable to every motor (each of these
    /// waits up to `reply_wait_us` for its reply), then per motor a
    /// disable whose reply must come within `REPLY_TIMEOUT` and show mode 0
    /// where the firmware reports mode (3 tries). The gripper watchdog is
    /// restored only once the gripper is confirmed off. Every motor gets
    /// its frames whatever failed before. After the sweep, the motors that
    /// did not confirm come back as `NotDisabled`; with none, the first
    /// error (a send, a drain, the watchdog restore).
    ///
    /// Also resets `fault`/`fault_hold`/`health`: torque is off and the
    /// session is back at `Connected`, so the health monitor must start
    /// clean on the next `enable()` -- otherwise a stale `fault` would keep
    /// `tick()` from ever entering `Fault` again, and the motors that
    /// faulted would stay skipped by the health monitor. The gripper
    /// release (`release_sent`) resets with them. The hold_on_fault = false
    /// path in `enter_fault` calls `disable()` and then re-sets
    /// `self.fault` so the caller of that tick still sees why the arm just
    /// went dark.
    fn disable_all(&mut self) -> Result<(), SessionError> {
        let n = self.config.joints.len();
        let wait = Duration::from_micros(self.config.reply_wait_us);
        let mut first_err: Option<SessionError> = None;
        let mut note = |r: Result<bool, SessionError>| {
            if let Err(e) = r {
                first_err.get_or_insert(e);
            }
        };
        // No drain before these sends: a broken receive must not keep a
        // disable off the bus.
        for i in 0..n {
            let f = self.zero_gain(i);
            note(self.send_to(i, f, false, wait));
        }
        for i in 0..n {
            let f = mit::encode_disable(self.config.joints[i].motor_id);
            note(self.send_to(i, f, false, wait));
        }
        let mut gripper_off = false;
        let mut unconfirmed = Vec::new();
        for i in 0..n {
            let m = self.config.joints[i].motor_id;
            let mut off = false;
            for _ in 0..REPLY_TRIES {
                match self.ask(i, mit::encode_disable(m), false, 1) {
                    Ok(true) => {
                        let st = self.slots[i].state;
                        if !st.params || st.mode == 0 {
                            off = true;
                            break;
                        }
                    }
                    Ok(false) => {}
                    Err(e) => note(Err(e)),
                }
            }
            if !off {
                unconfirmed.push(m);
            }
            if self.config.gripper.is_some_and(|g| g.motor_id == m) {
                gripper_off = off;
            }
        }
        if let (true, Some(g), Some(original)) = (
            gripper_off,
            self.config.gripper,
            self.watchdog_restore.take(),
        ) {
            let index = p::param_index::CAN_TIMEOUT;
            match self.write_param(g.motor_id, index, original) {
                Ok(Some(v)) if v == original => {}
                Ok(_) => note(Err(SessionError::EnableVerify {
                    motor_id: g.motor_id,
                    index,
                })),
                Err(e) => note(Err(e)),
            }
        }
        self.state = SessionState::Connected;
        self.fault = None;
        self.later_faults.clear();
        self.fault_hold = None;
        self.release_sent = None;
        self.open.clear();
        self.health = HealthMonitor::new(&self.config);
        if !unconfirmed.is_empty() {
            // It names every motor that may still hold torque, so it wins.
            return Err(SessionError::NotDisabled {
                motors: unconfirmed,
                cause: first_err.map(Box::new),
            });
        }
        first_err.map_or(Ok(()), Err)
    }

    pub fn disable(&mut self) -> Result<(), SessionError> {
        self.disable_all()
    }

    /// Callable from any state; torque off immediately.
    pub fn estop(&mut self) -> Result<(), SessionError> {
        self.disable_all()
    }

    /// Operator action, as the vendor's: the checked disable, then the
    /// clearing frame to each motor, 10 ms apart after its reply.
    pub fn clear_faults(&mut self) -> Result<(), SessionError> {
        let mut result = self.disable_all();
        let wait = Duration::from_micros(self.config.reply_wait_us);
        for i in 0..self.config.joints.len() {
            let f = mit::encode_clear_fault(self.config.joints[i].motor_id);
            if let Err(e) = self.send_to(i, f, false, wait) {
                result = result.and(Err(e));
            }
            std::thread::sleep(MOTOR_SPACING);
        }
        let drained = self.drain();
        result.and(drained)
    }

    /// Sends one non-clearing fault query to the motor asked longest ago,
    /// once `fault_poll_interval` has passed since that query, as the
    /// vendor does. Paced by the query sent, not the reply: a motor that
    /// never answers is still asked only once per interval, so it cannot
    /// starve the others. The query waits up to `reply_wait_us` for its
    /// reply, except to a motor that missed its last reply: it is most
    /// likely silent, and a second timeout in one tick would only make the
    /// tick late.
    pub fn poll_fault(&mut self) -> Result<(), SessionError> {
        let Some((i, slot)) = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.last_fault_query)
        else {
            return Ok(());
        };
        if slot
            .last_fault_query
            .is_some_and(|t| t.elapsed().as_secs_f64() < self.config.fault_poll_interval)
        {
            return Ok(());
        }
        self.slots[i].last_fault_query = Some(Instant::now());
        let f = mit::encode_fault_query(self.config.joints[i].motor_id);
        let wait = if self.slots[i].missed {
            Duration::ZERO
        } else {
            Duration::from_micros(self.config.reply_wait_us)
        };
        self.send_to(i, f, true, wait).map(drop)
    }

    /// Reads every motor with torque off, in `scan`'s order: a non-clearing fault query, then
    /// the clearing state read only after a clean answer, so a reported fault is never erased.
    /// Each frame waits up to `reply_wait_us` for its motor's reply. Never enables or
    /// commands a motor; only in `Connected`. Then the 2π wrap is chosen again
    /// (`choose_wraps`): a motor that fits no wrap keeps its old one, and the
    /// enable refuses it. The result is in `arm_state`.
    pub fn read_motors(&mut self) -> Result<(), SessionError> {
        if self.state != SessionState::Connected {
            return Err(SessionError::WrongState {
                expected: "Connected",
            });
        }
        let wait = Duration::from_micros(self.config.reply_wait_us);
        self.drain()?;
        for i in 0..self.config.joints.len() {
            let m = self.config.joints[i].motor_id;
            if self.send_to(i, mit::encode_fault_query(m), true, wait)?
                && self.slots[i].state.fault_word == 0
            {
                self.send_to(i, mit::encode_clear_fault(m), false, wait)?;
            }
        }
        // Not a read error: the enable reports it.
        let _ = self.choose_wraps();
        Ok(())
    }

    /// One non-clearing fault query to each motor, in any state: it
    /// enables, disables and clears nothing. Each waits up to
    /// `reply_wait_us`. True if every motor answered. A power-up frame
    /// that comes meanwhile sets `restarted` as in the loop (`dispatch`).
    /// The first error comes back at once: a failed send means that the bus
    /// is down for every motor.
    pub fn query_faults(&mut self) -> Result<bool, SessionError> {
        let wait = Duration::from_micros(self.config.reply_wait_us);
        self.drain()?;
        let mut all = true;
        for i in 0..self.config.joints.len() {
            let m = self.config.joints[i].motor_id;
            all &= self.send_to(i, mit::encode_fault_query(m), true, wait)?;
        }
        Ok(all)
    }

    /// How many motors announced a power-up on extended id 0x7FFE since the
    /// last enable, in any state: each distinct MCU id counts once. A motor
    /// that powered up has its torque off, and nothing in a session enables
    /// it again. Unlike the frame on the motor's own id, this one came from
    /// every motor in every power-up on the real arm.
    pub fn power_ups(&self) -> usize {
        self.power_ups.len()
    }

    pub fn state(&self) -> SessionState {
        self.state
    }

    pub fn config(&self) -> &ArmConfig {
        &self.config
    }

    pub fn positions(&self) -> Vec<f64> {
        self.slots.iter().map(|s| s.state.position).collect()
    }

    pub fn arm_state(&self) -> ArmState {
        let now = Instant::now();
        let age = |t: Option<Instant>| t.map_or(f64::INFINITY, |t| (now - t).as_secs_f64());
        ArmState {
            motors: self
                .slots
                .iter()
                .map(|s| MotorState {
                    feedback_age: age(s.last_feedback),
                    fault_reply_age: age(s.last_fault_reply),
                    ..s.state
                })
                .collect(),
            tick: self.tick,
            t: (now - self.started).as_secs_f64(),
        }
    }

    /// Test support: reach the SimArm through the boxed backend.
    pub fn backend_as_sim(&mut self) -> Option<&mut SimArm> {
        self.backend
            .as_any_mut()
            .and_then(|a| a.downcast_mut::<SimArm>())
    }

    /// Supports the control loop's fault-entry transitions.
    pub(crate) fn set_state(&mut self, s: SessionState) {
        self.state = s;
    }

    /// The 2π wrap correction chosen for motor slot `idx` at the enable —
    /// the control loop's output stage subtracts it back out when
    /// converting a commanded joint position to the raw motor frame.
    pub(crate) fn wrap_of(&self, idx: usize) -> f64 {
        self.slots[idx].wrap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn connected() -> Session {
        let c = ArmConfig::maker_arm_v1();
        Session::connect(Box::new(SimArm::new(&c)), c).expect("connect")
    }

    fn restarted(s: &Session) -> Vec<bool> {
        s.slots.iter().map(|m| m.state.restarted).collect()
    }

    #[test]
    fn a_power_up_announcement_is_kept_in_any_state_and_holds_only_after_enable() {
        let mut s = connected();
        // A synthetic MCU id, never a real motor's.
        let announce = |s: &mut Session| {
            s.backend_as_sim()
                .unwrap()
                .queue_raw(3, [0xA5, 0x5A, 0, 0, 0, 0, 0, 3])
        };
        // Before enable (connect, probe), it is kept, as after a failed disable: the serve
        // daemon waits for one from every motor. The enable clears it.
        announce(&mut s);
        s.drain().unwrap();
        assert_eq!(
            restarted(&s),
            [false, false, true, false, false, false, false]
        );
        // In an enabled session, motor 3 restarted with torque off: hold.
        s.enable().expect("enable");
        assert_eq!(restarted(&s), [false; 7]);
        let position = s.positions()[2];
        announce(&mut s);
        let mut hold = HoldController::from_config(&s.config().clone());
        s.tick(&mut hold).expect("tick");
        assert_eq!(s.state(), SessionState::Fault);
        assert_eq!(
            s.fault(),
            Some(&FaultReason::MotorRestarted { motor_id: 3 })
        );
        assert!((s.positions()[2] - position).abs() < 1e-3);
        // No enable went out.
        assert_eq!(s.backend_as_sim().unwrap().enables(3), 1);
    }

    #[test]
    fn a_host_command_on_a_motor_id_is_no_power_up_frame() {
        // On CAN_RAW, frames that another process on this host sends (the vendor's scan, a
        // cansend) loop back to the daemon's socket. A motor never sends this format.
        let mut s = connected();
        s.enable().expect("enable");
        let sim = s.backend_as_sim().unwrap();
        sim.queue_raw(3, [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0xFB]);
        sim.queue_raw(4, [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFC]);
        s.drain().unwrap();
        assert_eq!(restarted(&s), [false; 7]);
        let mut hold = HoldController::from_config(&s.config().clone());
        s.tick(&mut hold).expect("tick");
        assert_eq!(s.state(), SessionState::Enabled);
    }

    #[test]
    fn a_fault_status_is_not_feedback() {
        let mut s = connected();
        std::thread::sleep(Duration::from_millis(20));
        let before = s.arm_state().motors[1];
        let last_feedback = s.slots[1].last_feedback;
        // Bytes 1 and 2 are 0: as feedback, this would read p_min.
        let f = mit::encode_fault_status(2, 0);
        s.dispatch(f.id, &f.data);
        let after = s.arm_state().motors[1];
        assert_eq!(after.position, before.position);
        assert_eq!(s.slots[1].last_feedback, last_feedback);
        assert!(before.fault_reply_age >= 0.02);
        assert!(after.fault_reply_age < 0.01);
    }
}
