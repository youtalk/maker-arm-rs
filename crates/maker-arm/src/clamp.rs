//! THE single command-clamp enforcement point (design §2). Every command
//! that reaches a motor passes through [`clamp_command`] in the control
//! loop's output stage; nothing else in this workspace may feed controller
//! or user values into `mit::encode_control`.

use crate::config::ArmConfig;
use crate::state::{ArmCommand, JointCommand};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClampError {
    /// Non-finite values are rejected outright: `float_to_uint` would map
    /// NaN to the range minimum — a full-negative-rail command.
    NonFinite {
        joint: usize,
        field: &'static str,
    },
    WrongLength {
        got: usize,
        expected: usize,
    },
}

impl std::fmt::Display for ClampError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClampError::NonFinite { joint, field } => {
                write!(f, "non-finite {field} commanded for joint index {joint}")
            }
            ClampError::WrongLength { got, expected } => {
                write!(f, "command has {got} joints, arm has {expected}")
            }
        }
    }
}

impl std::error::Error for ClampError {}

pub fn clamp_command(
    cmd: &[JointCommand],
    config: &ArmConfig,
) -> Result<(ArmCommand, bool), ClampError> {
    clamp_command_open(cmd, config, &[])
}

/// [`clamp_command`] with the position window of each joint opened on one
/// side: by `open[i]` rad past its upper limit when that is positive, past
/// its lower limit when negative. A joint with no entry, 0 or a non-finite
/// one keeps its limits.
///
/// After an enable the control loop opens each window as far as the pose
/// the joint was measured at and closes it at `PULL_IN_SPEED`, so a joint
/// that rested outside its limits is brought inside at that speed and not
/// in one step. Whatever the caller passes, the window opens by at most
/// `enable_limit_grace` past the limit itself: the poses an enable accepts.
pub fn clamp_command_open(
    cmd: &[JointCommand],
    config: &ArmConfig,
    open: &[f64],
) -> Result<(ArmCommand, bool), ClampError> {
    if cmd.len() != config.joints.len() {
        return Err(ClampError::WrongLength {
            got: cmd.len(),
            expected: config.joints.len(),
        });
    }
    let mut out = Vec::with_capacity(cmd.len());
    let mut clamped = false;
    for (i, (c, j)) in cmd.iter().zip(&config.joints).enumerate() {
        for (field, v) in [
            ("pos", c.pos),
            ("vel", c.vel),
            ("kp", c.kp),
            ("kd", c.kd),
            ("tau", c.tau),
        ] {
            if !v.is_finite() {
                return Err(ClampError::NonFinite { joint: i, field });
            }
        }
        // The margin moves the window's edge inward, so an opening that
        // reaches the grace past the limit is that much longer.
        let most = config.enable_limit_grace + config.limit_margin.max(0.0);
        let o = match open.get(i) {
            Some(&o) if o.is_finite() => o.clamp(-most, most),
            _ => 0.0,
        };
        let lo = j.q_lo + config.limit_margin + o.min(0.0);
        let hi = j.q_hi - config.limit_margin + o.max(0.0);
        let g = JointCommand {
            pos: c.pos.clamp(lo, hi),
            vel: c.vel.clamp(-config.max_velocity, config.max_velocity),
            kp: c.kp.clamp(0.0, config.kp_max),
            kd: c.kd.clamp(0.0, config.kd_max),
            tau: c.tau.clamp(-j.tau_max, j.tau_max),
        };
        clamped |= g != *c;
        out.push(g);
    }
    Ok((out, clamped))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ArmConfig;
    use crate::state::JointCommand;

    fn zero_cmd(n: usize) -> Vec<JointCommand> {
        vec![
            JointCommand {
                pos: 0.0,
                vel: 0.0,
                kp: 0.0,
                kd: 0.0,
                tau: 0.0
            };
            n
        ]
    }

    #[test]
    fn in_range_command_passes_unchanged() {
        let c = ArmConfig::maker_arm_v1();
        let mut cmd = zero_cmd(7);
        cmd[0] = JointCommand {
            pos: 1.0,
            vel: 0.5,
            kp: 60.0,
            kd: 4.0,
            tau: 1.0,
        };
        cmd[1].pos = -1.0; // J2: -175.3..-3.2 deg
        cmd[2].pos = 4.0; // J3: 2.8..236.1 deg
        cmd[3].pos = 0.0; // J4: -65.2..104.0 deg
        cmd[4].pos = 1.0; // J5: -97.6..78.0 deg
        cmd[5].pos = 2.0; // J6: -153.2..152.0 deg
        cmd[6].pos = -1.0; // gripper range -96.0..-2.5 deg
        let (out, clamped) = clamp_command(&cmd, &c).unwrap();
        assert!(!clamped);
        assert_eq!(out[0].pos, 1.0);
        assert_eq!(out[0].tau, 1.0);
    }

    #[test]
    fn every_field_is_clamped() {
        let c = ArmConfig::maker_arm_v1();
        let mut cmd = zero_cmd(7);
        // J1 soft limits -158.2..156.1 deg, tau_max 4.0
        cmd[0] = JointCommand {
            pos: 99.0,
            vel: -99.0,
            kp: 9999.0,
            kd: 99.0,
            tau: -99.0,
        };
        cmd[6].pos = 0.0; // above the gripper q_hi, -2.5 deg
        let (out, clamped) = clamp_command(&cmd, &c).unwrap();
        assert!(clamped);
        assert_eq!(out[0].pos, c.joints[0].q_hi);
        assert_eq!(out[0].vel, -5.0);
        assert_eq!(out[0].kp, c.kp_max);
        assert_eq!(out[0].kd, c.kd_max);
        assert_eq!(out[0].tau, -4.0);
        assert_eq!(out[6].pos, c.joints[6].q_hi);
    }

    #[test]
    fn limit_margin_shrinks_the_window() {
        let mut c = ArmConfig::maker_arm_v1();
        c.limit_margin = 0.1;
        let mut cmd = zero_cmd(7);
        cmd[0].pos = c.joints[0].q_hi;
        cmd[6].pos = -1.0;
        let (out, clamped) = clamp_command(&cmd, &c).unwrap();
        assert!(clamped);
        assert!((out[0].pos - (c.joints[0].q_hi - 0.1)).abs() < 1e-12);
    }

    #[test]
    fn an_open_window_passes_the_pose_it_was_opened_to_and_nothing_past_it() {
        let c = ArmConfig::maker_arm_v1();
        let (j2, j3) = (c.joints[1].clone(), c.joints[2].clone());
        let mut cmd = zero_cmd(7);
        cmd[1].pos = j2.q_hi + 0.07; // rests above its upper limit
        cmd[2].pos = j3.q_lo - 0.04; // rests below its lower limit
        cmd[3].pos = 0.0;
        cmd[6].pos = -1.0;
        let mut open = vec![0.0; 7];
        open[1] = 0.07;
        open[2] = -0.04;
        let (out, clamped) = clamp_command_open(&cmd, &c, &open).unwrap();
        assert!(!clamped);
        assert_eq!(out[1].pos, cmd[1].pos);
        assert_eq!(out[2].pos, cmd[2].pos);
        // Past the opening: the edge of the opening, not the limit.
        cmd[1].pos = j2.q_hi + 0.2;
        cmd[2].pos = j3.q_lo - 0.2;
        let (out, clamped) = clamp_command_open(&cmd, &c, &open).unwrap();
        assert!(clamped);
        assert!((out[1].pos - (j2.q_hi + 0.07)).abs() < 1e-12);
        assert!((out[2].pos - (j3.q_lo - 0.04)).abs() < 1e-12);
        // The other side of each window is the limit, as ever.
        cmd[1].pos = j2.q_lo - 0.2;
        cmd[2].pos = j3.q_hi + 0.2;
        let (out, _) = clamp_command_open(&cmd, &c, &open).unwrap();
        assert_eq!(out[1].pos, j2.q_lo);
        assert_eq!(out[2].pos, j3.q_hi);
    }

    #[test]
    fn a_closed_or_missing_opening_is_the_plain_clamp() {
        let c = ArmConfig::maker_arm_v1();
        let mut cmd = zero_cmd(7);
        cmd[0].pos = 99.0;
        cmd[1].pos = 99.0;
        cmd[2].pos = -99.0;
        cmd[6].pos = 0.0;
        let plain = clamp_command(&cmd, &c).unwrap();
        for open in [vec![], vec![0.0; 7], vec![f64::NAN; 7], vec![0.0; 2]] {
            assert_eq!(clamp_command_open(&cmd, &c, &open).unwrap(), plain);
        }
    }

    #[test]
    fn an_opening_never_reaches_past_the_enable_grace() {
        // Whatever the caller passes: the clamp alone keeps a command
        // inside the poses an enable accepts.
        let mut c = ArmConfig::maker_arm_v1();
        let mut cmd = zero_cmd(7);
        cmd[0].pos = 99.0;
        cmd[1].pos = -99.0;
        cmd[6].pos = -1.0;
        let mut open = vec![0.0; 7];
        open[0] = 50.0;
        open[1] = f64::NEG_INFINITY; // not finite: no opening at all
        let (out, _) = clamp_command_open(&cmd, &c, &open).unwrap();
        assert!((out[0].pos - (c.joints[0].q_hi + c.enable_limit_grace)).abs() < 1e-12);
        assert_eq!(out[1].pos, c.joints[1].q_lo);
        // With a margin the window's edge sits inside the limit, and the
        // opening still ends at the grace past the limit.
        c.limit_margin = 0.1;
        let (out, _) = clamp_command_open(&cmd, &c, &open).unwrap();
        assert!((out[0].pos - (c.joints[0].q_hi + c.enable_limit_grace)).abs() < 1e-12);
    }

    #[test]
    fn non_finite_is_an_error_not_a_command() {
        // float_to_uint maps NaN to the range MINIMUM (full negative rail) —
        // a NaN escaping a controller must become an error here, never a
        // motor command (MA0 carry-forward).
        let c = ArmConfig::maker_arm_v1();
        for (field, make) in [
            (
                "pos",
                &(|j: &mut JointCommand| j.pos = f64::NAN) as &dyn Fn(&mut JointCommand),
            ),
            ("vel", &|j: &mut JointCommand| j.vel = f64::INFINITY),
            ("kp", &|j: &mut JointCommand| j.kp = f64::NEG_INFINITY),
            ("kd", &|j: &mut JointCommand| j.kd = f64::NAN),
            ("tau", &|j: &mut JointCommand| j.tau = f64::NAN),
        ] {
            let mut cmd = zero_cmd(7);
            cmd[6].pos = -1.0;
            make(&mut cmd[3]);
            match clamp_command(&cmd, &c) {
                Err(ClampError::NonFinite { joint: 3, field: f }) => assert_eq!(f, field),
                other => panic!("{field}: expected NonFinite, got {other:?}"),
            }
        }
    }

    #[test]
    fn wrong_length_is_an_error() {
        let c = ArmConfig::maker_arm_v1();
        match clamp_command(&zero_cmd(6), &c) {
            Err(ClampError::WrongLength {
                got: 6,
                expected: 7,
            }) => {}
            other => panic!("expected WrongLength, got {other:?}"),
        }
    }

    #[test]
    fn negative_gains_clamp_to_zero() {
        let c = ArmConfig::maker_arm_v1();
        let mut cmd = zero_cmd(7);
        cmd[6].pos = -1.0;
        cmd[2] = JointCommand {
            pos: 4.0,
            vel: 0.0,
            kp: -5.0,
            kd: -1.0,
            tau: 0.0,
        };
        let (out, clamped) = clamp_command(&cmd, &c).unwrap();
        assert!(clamped);
        assert_eq!(out[2].kp, 0.0);
        assert_eq!(out[2].kd, 0.0);
    }
}
