//! Arm session layer: the one place where protocol and transport compose.
//!
//! Safety invariant (design §2): every command that reaches a motor passes
//! through [`clamp::clamp_command`] in the control loop's output stage —
//! controllers, Rust or Python, never bypass it.

pub mod clamp;
pub mod client;
pub mod config;
pub mod control_loop;
pub mod controller;
pub mod dynamics;
pub mod health;
pub mod kinematics;
pub mod residual;
pub mod session;
pub mod sim;
pub mod state;
pub mod tracking;
pub mod wire;

pub use clamp::{clamp_command, clamp_command_open, ClampError};
pub use config::{ArmConfig, GripperRules, JointConfig, MotorModel};
pub use control_loop::{
    HoldHandle, LoopRt, ReplyTimes, RingWriter, RtError, RunningArm, Snapshot, StartError,
    TickOutcome, TickRecord, TickRing, PULL_IN_SPEED, RELEASE_RAMP_S, RING_TICKS,
};
pub use controller::{Controller, HoldController};
pub use health::{FaultReason, HealthMonitor};
pub use session::{overhear, Session, SessionError, SessionState, LISTEN};
pub use sim::SimArm;
pub use state::{ArmCommand, ArmState, JointCommand, MotorState};
