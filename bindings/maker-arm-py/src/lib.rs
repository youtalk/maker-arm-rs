// `pyo3`'s `extension-module` feature (see Cargo.toml) links against no
// Python interpreter, which breaks `cargo test` at link time with
// undefined `Py*` symbols. It is therefore feature-gated (off by default)
// rather than always-on: `maturin` turns it on for wheel builds
// (`pyproject.toml`), and the workspace's `cargo test` step excludes this
// crate entirely (`--exclude maker-arm-py`) so `--all-features` can never
// reach it. Bindings tests live in the Python suite
// (`tests/test_bindings.py`), run against a `maturin develop` build.
mod daemon;
mod dynamics;
mod kinematics;
mod tracking;

use maker_arm::state::JointCommand;
use maker_arm::{ArmConfig, HoldController, RunningArm, Session, SessionState, SimArm};
use maker_arm::{Controller, LoopRt};
use maker_arm_protocol::{self as p, mit};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

fn params(model: &str) -> PyResult<&'static p::MotorParams> {
    p::motor_params(model)
        .ok_or_else(|| PyValueError::new_err(format!("unknown motor model: {model}")))
}

// The `py` token pushes the arity to 8; the remaining 7 mirror
// `maker_arm_protocol::mit::encode_control` and the documented Python
// signature `encode_control(motor_id, pos, vel, kp, kd, tau, model)`, so
// grouping them into a struct would change the public binding API.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn encode_control(
    py: Python<'_>,
    motor_id: u8,
    pos: f64,
    vel: f64,
    kp: f64,
    kd: f64,
    tau: f64,
    model: &str,
) -> PyResult<(u32, Py<PyBytes>)> {
    let f =
        mit::encode_control(motor_id, pos, vel, kp, kd, tau, params(model)?).ok_or_else(|| {
            PyValueError::new_err("refused: a non-finite input, or bytes 0 to 5 all FF (a command)")
        })?;
    Ok((f.id, PyBytes::new(py, &f.data).into()))
}

/// One received MIT frame as a dict with `kind` "feedback", "fault" or "param_reply", or None
/// for any other frame. `data` up to 8 bytes is zero-padded, as the transport pads it.
#[pyfunction]
fn parse_frame(
    py: Python<'_>,
    can_id: u32,
    data: &[u8],
    model: &str,
) -> PyResult<Option<Py<PyDict>>> {
    if data.len() > 8 {
        return Err(PyValueError::new_err("a CAN frame carries at most 8 bytes"));
    }
    let mut padded = [0u8; 8];
    padded[..data.len()].copy_from_slice(data);
    let Some(parsed) = mit::parse_frame(can_id, &padded, params(model)?) else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    match parsed {
        mit::Parsed::Feedback(fb) => {
            d.set_item("kind", "feedback")?;
            d.set_item("motor_id", fb.motor_id)?;
            d.set_item("position", fb.position)?;
            d.set_item("velocity", fb.velocity)?;
            d.set_item("torque", fb.torque)?;
            d.set_item("temperature", fb.temperature)?;
            d.set_item("mode", fb.mode)?;
            d.set_item("fault", fb.fault)?;
            d.set_item("warning", fb.warning)?;
        }
        mit::Parsed::Fault(fs) => {
            d.set_item("kind", "fault")?;
            d.set_item("motor_id", fs.motor_id)?;
            d.set_item("word", fs.word)?;
        }
        mit::Parsed::Param(r) => {
            d.set_item("kind", "param_reply")?;
            d.set_item("motor_id", r.motor_id)?;
            d.set_item("index", r.index)?;
            d.set_item("raw", PyBytes::new(py, &r.raw))?;
            d.set_item("write", r.write)?;
        }
    }
    Ok(Some(d.into()))
}

/// The pinned `maker_arm_v1` profile as plain Python data. A fresh dict on
/// every call: callers may edit numeric fields and hand the result to
/// `clamp_command` (see that function for which fields it reads).
#[pyfunction]
fn profile(py: Python<'_>) -> PyResult<Py<PyDict>> {
    config_to_dict(py, &ArmConfig::maker_arm_v1())
}

fn config_to_dict(py: Python<'_>, c: &ArmConfig) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    let joints = pyo3::types::PyList::empty(py);
    for j in &c.joints {
        let jd = PyDict::new(py);
        jd.set_item("motor_id", j.motor_id)?;
        jd.set_item("name", j.name)?;
        jd.set_item("model", j.model.name())?;
        jd.set_item("kp", j.kp)?;
        jd.set_item("kd", j.kd)?;
        jd.set_item("tau_max", j.tau_max)?;
        jd.set_item("q_lo", j.q_lo)?;
        jd.set_item("q_hi", j.q_hi)?;
        jd.set_item("direction", j.direction)?;
        jd.set_item("offset", j.offset)?;
        joints.append(jd)?;
    }
    d.set_item("joints", joints)?;
    d.set_item("control_rate_hz", c.control_rate_hz)?;
    d.set_item("max_velocity", c.max_velocity)?;
    d.set_item("feedback_timeout", c.feedback_timeout)?;
    d.set_item("fault_poll_interval", c.fault_poll_interval)?;
    d.set_item("limit_margin", c.limit_margin)?;
    d.set_item("kp_max", c.kp_max)?;
    d.set_item("kd_max", c.kd_max)?;
    d.set_item("temp_hold_c", c.temp_hold_c)?;
    Ok(d.into())
}

fn override_f64(d: &Bound<'_, PyDict>, key: &str, slot: &mut f64) -> PyResult<()> {
    if let Some(v) = d.get_item(key)? {
        let x: f64 = v
            .extract()
            .map_err(|_| PyValueError::new_err(format!("profile field {key} must be a number")))?;
        *slot = x;
    }
    Ok(())
}

/// Build an ArmConfig from the v1 profile plus the numeric overrides in `profile`.
/// Names, models, and motor ids are never taken from Python.
pub(crate) fn config_from_dict(profile: &Bound<'_, PyDict>) -> PyResult<ArmConfig> {
    let mut c = ArmConfig::maker_arm_v1();
    if let Some(joints) = profile.get_item("joints")? {
        let joints = joints.downcast::<pyo3::types::PyList>()?;
        if joints.len() != c.joints.len() {
            return Err(PyValueError::new_err(format!(
                "profile has {} joints, arm has {}",
                joints.len(),
                c.joints.len()
            )));
        }
        for (j, item) in c.joints.iter_mut().zip(joints.iter()) {
            let d = item.downcast::<PyDict>()?;
            override_f64(d, "q_lo", &mut j.q_lo)?;
            override_f64(d, "q_hi", &mut j.q_hi)?;
            override_f64(d, "kp", &mut j.kp)?;
            override_f64(d, "kd", &mut j.kd)?;
            override_f64(d, "tau_max", &mut j.tau_max)?;
            override_f64(d, "direction", &mut j.direction)?;
            override_f64(d, "offset", &mut j.offset)?;
        }
    }
    override_f64(profile, "max_velocity", &mut c.max_velocity)?;
    override_f64(profile, "kp_max", &mut c.kp_max)?;
    override_f64(profile, "kd_max", &mut c.kd_max)?;
    override_f64(profile, "limit_margin", &mut c.limit_margin)?;
    Ok(c)
}

/// The config an arm session runs with: the v1 profile with the numeric overrides in
/// `profile`, after checking that no override loosens a v1 limit. A session may only be
/// stricter than `maker_arm_v1`: per joint `kp`, `kd` and `tau_max` at most the v1 value and
/// `[q_lo, q_hi]` inside `ArmConfig::v1_limit_bounds` once mapped to the motor frame (the v1
/// range, and J4 down to its measured bound), `max_velocity` at most v1, `direction` exactly -1 or
/// +1 and `|offset| <= pi`. Every number must be finite. The error is a ValueError that names
/// the field (for example `joints[1].tau_max`); callers run this before any connection opens.
pub(crate) fn reduced_config(profile: &Bound<'_, PyDict>) -> PyResult<ArmConfig> {
    check_known_keys(profile)?;
    let c = config_from_dict(profile)?;
    let v1 = ArmConfig::maker_arm_v1();
    let bad = |field: String, why: String| PyValueError::new_err(format!("{field}: {why}"));
    let finite = |field: String, x: f64| {
        if x.is_finite() {
            Ok(())
        } else {
            Err(bad(field, format!("{x} is not finite")))
        }
    };
    let at_most = |field: String, x: f64, cap: f64| {
        if x <= cap {
            Ok(())
        } else {
            Err(bad(
                field,
                format!("{x} exceeds the maker_arm_v1 value {cap}"),
            ))
        }
    };
    let bounds = ArmConfig::v1_limit_bounds();
    for (i, (j, b)) in c.joints.iter().zip(v1.joints.iter()).enumerate() {
        for (name, x) in [
            ("kp", j.kp),
            ("kd", j.kd),
            ("tau_max", j.tau_max),
            ("q_lo", j.q_lo),
            ("q_hi", j.q_hi),
            ("direction", j.direction),
            ("offset", j.offset),
        ] {
            finite(format!("joints[{i}].{name}"), x)?;
        }
        at_most(format!("joints[{i}].kp"), j.kp, b.kp)?;
        at_most(format!("joints[{i}].kd"), j.kd, b.kd)?;
        at_most(format!("joints[{i}].tau_max"), j.tau_max, b.tau_max)?;
        for (name, x) in [("kp", j.kp), ("kd", j.kd), ("tau_max", j.tau_max)] {
            if x < 0.0 {
                return Err(bad(
                    format!("joints[{i}].{name}"),
                    format!("{x} is negative"),
                ));
            }
        }
        if j.q_lo >= j.q_hi {
            return Err(bad(
                format!("joints[{i}].q_lo"),
                format!("range [{}, {}] is empty", j.q_lo, j.q_hi),
            ));
        }
        if j.direction != 1.0 && j.direction != -1.0 {
            return Err(bad(
                format!("joints[{i}].direction"),
                format!("{} is not -1.0 or 1.0", j.direction),
            ));
        }
        if j.offset.abs() > std::f64::consts::PI {
            return Err(bad(
                format!("joints[{i}].offset"),
                format!("|{}| exceeds pi", j.offset),
            ));
        }
        // Both ends go to the motor frame, as `files::check_config` does: a joint with a
        // direction of -1 has its limits swapped there.
        let (lo, hi) = bounds[i];
        for (name, x) in [("q_lo", j.q_lo), ("q_hi", j.q_hi)] {
            let m = j.to_motor(x);
            if m < lo || m > hi {
                return Err(bad(
                    format!("joints[{i}].{name}"),
                    format!(
                        "{x} is {m} in the motor frame, outside the maker_arm_v1 range [{lo}, {hi}]"
                    ),
                ));
            }
        }
    }
    finite("max_velocity".into(), c.max_velocity)?;
    at_most("max_velocity".into(), c.max_velocity, v1.max_velocity)?;
    if c.max_velocity <= 0.0 {
        return Err(bad("max_velocity".into(), "must be positive".into()));
    }
    // Not loosenable from a session profile: these stay the v1 values.
    for (name, x, v) in [
        ("kp_max", c.kp_max, v1.kp_max),
        ("kd_max", c.kd_max, v1.kd_max),
        ("limit_margin", c.limit_margin, v1.limit_margin),
    ] {
        finite(name.into(), x)?;
        if name != "limit_margin" && x < 0.0 {
            // f64::clamp(0.0, kp_max) panics in the control thread when the bound is negative.
            return Err(bad(name.into(), format!("{x} is negative")));
        }
        if name == "limit_margin" {
            if x < v {
                return Err(bad(
                    name.into(),
                    format!("{x} is below the maker_arm_v1 value {v}"),
                ));
            }
        } else {
            at_most(name.into(), x, v)?;
        }
    }
    // The clamp narrows each joint to [q_lo + m, q_hi - m]; an empty band would panic it.
    for (i, j) in c.joints.iter().enumerate() {
        if j.q_hi - j.q_lo <= 2.0 * c.limit_margin {
            return Err(bad(
                "limit_margin".into(),
                format!(
                    "{} leaves no range on joints[{i}] ([{}, {}])",
                    c.limit_margin, j.q_lo, j.q_hi
                ),
            ));
        }
    }
    Ok(c)
}

/// Session path only: refuse a key `profile()` does not emit (a typo would otherwise be a
/// silent no-op) and a key that cannot be overridden (motor_id, name, model, control_rate_hz,
/// feedback_timeout, fault_poll_interval, temp_hold_c) unless it still carries the v1 value.
fn check_known_keys(profile: &Bound<'_, PyDict>) -> PyResult<()> {
    const TOP: [&str; 8] = [
        "max_velocity",
        "kp_max",
        "kd_max",
        "limit_margin",
        "control_rate_hz",
        "feedback_timeout",
        "fault_poll_interval",
        "temp_hold_c",
    ];
    const JOINT: [&str; 9] = [
        "kp",
        "kd",
        "tau_max",
        "q_lo",
        "q_hi",
        "direction",
        "offset",
        "motor_id",
        "name",
    ];
    // "model" is a passthrough as well.
    let py = profile.py();
    let v1 = config_to_dict(py, &ArmConfig::maker_arm_v1())?;
    let v1 = v1.bind(py);
    let overridable = [
        "max_velocity",
        "kp_max",
        "kd_max",
        "limit_margin",
        "kp",
        "kd",
        "tau_max",
        "q_lo",
        "q_hi",
        "direction",
        "offset",
    ];
    let check = |field: String, key: &str, value: Bound<'_, PyAny>, base: &Bound<'_, PyDict>| {
        if overridable.contains(&key) {
            return Ok(());
        }
        let same = match base.get_item(key)? {
            Some(b) => value.eq(b)?,
            None => false,
        };
        if same {
            Ok(())
        } else {
            Err(PyValueError::new_err(format!(
                "{field}: cannot be changed from the maker_arm_v1 value"
            )))
        }
    };
    for (k, v) in profile.iter() {
        let key: String = k
            .extract()
            .map_err(|_| PyValueError::new_err("profile keys must be strings"))?;
        if key == "joints" {
            let joints = v.downcast::<pyo3::types::PyList>()?;
            let v1_joints = v1
                .get_item("joints")?
                .ok_or_else(|| PyValueError::new_err("v1 profile has no joints"))?;
            let v1_joints = v1_joints.downcast::<pyo3::types::PyList>()?;
            for (i, (item, base)) in joints.iter().zip(v1_joints.iter()).enumerate() {
                let d = item.downcast::<PyDict>()?;
                let base = base.downcast::<PyDict>()?;
                for (jk, jv) in d.iter() {
                    let jkey: String = jk.extract().map_err(|_| {
                        PyValueError::new_err(format!("joints[{i}]: keys must be strings"))
                    })?;
                    if !JOINT.contains(&jkey.as_str()) && jkey != "model" {
                        return Err(PyValueError::new_err(format!(
                            "joints[{i}].{jkey}: unknown field"
                        )));
                    }
                    check(format!("joints[{i}].{jkey}"), &jkey, jv, base)?;
                }
            }
        } else if TOP.contains(&key.as_str()) {
            check(key.clone(), &key, v, v1)?;
        } else {
            return Err(PyValueError::new_err(format!("{key}: unknown field")));
        }
    }
    Ok(())
}

/// The single-point command clamp, as a pure function. `cmds` is a list of
/// 7 `(pos, vel, kp, kd, tau)` tuples in joint order; returns the clamped
/// list and whether anything changed. The control loop's own command path
/// always runs commands through this clamp before they reach a motor;
/// `encode_control` is a separate low-level protocol encoder exposed for tests
/// and tooling and is not itself clamped.
// The 5-tuple mirrors JointCommand's fields one for one, and PyO3 maps it
// straight to/from a Python tuple; a named wrapper type would just move
// the same fields behind an extra layer with no gain in clarity.
#[allow(clippy::type_complexity)]
#[pyfunction]
fn clamp_command(
    cmds: Vec<(f64, f64, f64, f64, f64)>,
    profile: &Bound<'_, PyDict>,
) -> PyResult<(Vec<(f64, f64, f64, f64, f64)>, bool)> {
    let config = config_from_dict(profile)?;
    let input: Vec<JointCommand> = cmds
        .iter()
        .map(|&(pos, vel, kp, kd, tau)| JointCommand {
            pos,
            vel,
            kp,
            kd,
            tau,
        })
        .collect();
    let (out, clamped) = maker_arm::clamp_command(&input, &config)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        out.iter()
            .map(|c| (c.pos, c.vel, c.kp, c.kd, c.tau))
            .collect(),
        clamped,
    ))
}

#[pymodule]
fn maker_arm_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_control, m)?)?;
    m.add_function(wrap_pyfunction!(parse_frame, m)?)?;
    m.add_function(wrap_pyfunction!(profile, m)?)?;
    m.add_function(wrap_pyfunction!(clamp_command, m)?)?;
    m.add_class::<Arm>()?;
    m.add_class::<daemon::DaemonClient>()?;
    m.add_class::<kinematics::Kinematics>()?;
    m.add_class::<dynamics::Dynamics>()?;
    m.add_class::<tracking::Tracking>()?;
    m.add_class::<tracking::Mlp>()?;
    Ok(())
}

// `Session` (the `Idle` payload) is larger than `RunningArm`, but `Arm`
// holds exactly one `ArmHandle` per Python object (never an array of
// them), so the wasted stack space clippy is warning about does not
// apply here; boxing `Session` would only add an indirection with no
// benefit.
#[allow(clippy::large_enum_variant)]
enum ArmHandle {
    Idle(Session),
    Running(RunningArm),
    /// Transient state while moving between the two.
    Empty,
}

/// Orchestration-mode arm handle (design §2): Python selects and steers
/// Rust controllers; it never commands torque directly, so every command
/// path stays behind the Rust clamp.
#[pyclass(unsendable)]
struct Arm {
    handle: ArmHandle,
    config: ArmConfig,
    /// The bus lock of a SocketCAN arm, held while the arm lives so that no other opener
    /// probes the bus. Fields drop in order: the lock goes after the handle, whose drop
    /// disables the motors.
    _bus: Option<maker_arm_transport::BusLock>,
}

fn session_config(profile: Option<&Bound<'_, PyDict>>) -> PyResult<ArmConfig> {
    match profile {
        Some(p) => reduced_config(p),
        None => Ok(ArmConfig::maker_arm_v1()),
    }
}

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn state_str(s: SessionState) -> &'static str {
    match s {
        SessionState::Connected => "connected",
        SessionState::Enabled => "enabled",
        SessionState::Fault => "fault",
    }
}

/// Reported while the control thread is alive but has not published its
/// first tick snapshot yet. Distinct from `"enabled"`: torque is on, but
/// nothing has been observed coming back from the loop.
const STARTING: &str = "starting";

/// Reported once the control thread has exited without being joined. The
/// loop is NOT commanding the motors any more; if it exited on an error it
/// did not disable them either, so torque may still be on and the motors
/// keep their last command. `stop()` joins the thread, tries the disable
/// and surfaces the error.
const LOOP_STOPPED: &str = "loop_stopped";

impl Arm {
    /// Raises unless the session is idle and enabled. Without this gate the loop thread died
    /// on its first tick with a wrong-state error, `snapshot()` returned None forever, and
    /// `state()` reported "enabled" for an arm with no torque at all.
    fn require_enabled(&self, what: &str) -> PyResult<()> {
        if let ArmHandle::Idle(s) = &self.handle {
            if s.state() != SessionState::Enabled {
                return Err(PyRuntimeError::new_err(format!(
                    "{what} requires an enabled session, but this one is {}; \
                     call enable() first",
                    state_str(s.state())
                )));
            }
        }
        Ok(())
    }

    /// Moves the idle session into the loop with `controller`. On an `rt` failure the session
    /// comes back and the handle stays idle.
    fn start_loop(
        &mut self,
        controller: Box<dyn Controller>,
        rt: Option<(i32, usize)>,
    ) -> PyResult<()> {
        let rt = rt.map(|(priority, cpu)| LoopRt { priority, cpu });
        match std::mem::replace(&mut self.handle, ArmHandle::Empty) {
            ArmHandle::Idle(s) => match s.start(controller, rt) {
                Ok(running) => {
                    self.handle = ArmHandle::Running(running);
                    Ok(())
                }
                Err(e) => {
                    let e = *e;
                    self.handle = ArmHandle::Idle(e.session);
                    Err(PyRuntimeError::new_err(e.error.to_string()))
                }
            },
            other => {
                self.handle = other;
                Err(PyRuntimeError::new_err("loop already running"))
            }
        }
    }
}

#[pymethods]
impl Arm {
    /// Connect to the built-in 7-motor simulator.
    ///
    /// `profile` (optional) is `maker_arm_rs.profile()` with numeric edits that may only
    /// tighten it: lower `kp`, `kd`, `tau_max`, a narrower `q_lo`/`q_hi`, a lower
    /// `max_velocity`, and per joint `direction` (-1.0 or 1.0) and `offset` (|offset| <= pi).
    /// Anything else raises ValueError naming the field, before the session connects.
    #[staticmethod]
    #[pyo3(signature = (profile = None))]
    fn sim(profile: Option<&Bound<'_, PyDict>>) -> PyResult<Arm> {
        let config = session_config(profile)?;
        let session =
            Session::connect(Box::new(SimArm::new(&config)), config.clone()).map_err(err)?;
        Ok(Arm {
            handle: ArmHandle::Idle(session),
            config,
            _bus: None,
        })
    }

    /// Connect over SocketCAN, e.g. Arm.socketcan("can0").
    /// `profile` as for `sim`; it is checked before the socket opens.
    ///
    /// Takes the bus lock of `interface` before the socket opens and holds it while the arm
    /// lives. Raises RuntimeError, before any frame is sent, if another process holds it,
    /// for example a `maker-arm-cli serve` daemon.
    #[staticmethod]
    #[pyo3(signature = (interface, profile = None))]
    fn socketcan(interface: &str, profile: Option<&Bound<'_, PyDict>>) -> PyResult<Arm> {
        let config = session_config(profile)?;
        let bus = maker_arm_transport::bus_lock(interface).map_err(err)?;
        let backend = maker_arm_transport::SocketCanBackend::open(interface).map_err(err)?;
        let session = Session::connect(Box::new(backend), config.clone()).map_err(err)?;
        Ok(Arm {
            handle: ArmHandle::Idle(session),
            config,
            _bus: Some(bus),
        })
    }

    fn enable(&mut self) -> PyResult<()> {
        match &mut self.handle {
            ArmHandle::Idle(s) => s.enable().map_err(err),
            _ => Err(PyRuntimeError::new_err("loop already running")),
        }
    }

    /// Spawn the 200 Hz control loop holding the current pose.
    ///
    /// Requires an enabled session: raises RuntimeError otherwise. `rt` is an optional
    /// `(priority, cpu)` pair: the loop thread runs at SCHED_FIFO `priority`, pinned to `cpu`,
    /// or the call raises and the session stays idle.
    #[pyo3(signature = (rt = None))]
    fn start_hold(&mut self, rt: Option<(i32, usize)>) -> PyResult<()> {
        self.require_enabled("start_hold")?;
        let hold = HoldController::from_config(&self.config);
        self.start_loop(Box::new(hold), rt)
    }

    /// Move `tracking`'s controller into the 200 Hz loop. Requires an enabled session, as
    /// `start_hold` does. After this, `tracking.update` raises; `push`, `now` and
    /// `telemetry` keep working from any thread. `rt` as for `start_hold`.
    ///
    /// Raises RuntimeError for a `tracking` built with `contact=False` (rung F has no error
    /// clamp) and for one with a plan or a pending push (their stamps belong to another
    /// clock: push after this call, with `now()`). If the start fails, the session stays
    /// idle and `tracking` stays usable.
    #[pyo3(signature = (tracking, rt = None))]
    fn start_tracking(
        &mut self,
        tracking: &tracking::Tracking,
        rt: Option<(i32, usize)>,
    ) -> PyResult<()> {
        self.require_enabled("start_tracking")?;
        let ctrl = tracking.enter_loop()?;
        let result = self.start_loop(Box::new(ctrl), rt);
        if result.is_err() {
            tracking.leave_loop();
        }
        result
    }

    /// Retarget the running loop to hold the pose it is at right now.
    fn hold_now(&self) -> PyResult<()> {
        match &self.handle {
            ArmHandle::Running(r) => {
                r.hold_now();
                Ok(())
            }
            _ => Err(PyRuntimeError::new_err("loop is not running")),
        }
    }

    /// The last published tick snapshot, or None if no loop is running (or
    /// none has ticked yet).
    ///
    /// `loop_alive` reports whether the control thread is still running.
    /// When it is False the snapshot is the LAST one the dead loop
    /// published, and `state` reads "loop_stopped" rather than repeating
    /// that stale session state as if it were current -- call stop() to
    /// join the thread and surface whatever error ended it.
    fn snapshot(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let (snap, alive) = match &self.handle {
            ArmHandle::Running(r) => (r.snapshot(), !r.loop_finished()),
            _ => (None, false),
        };
        let Some(snap) = snap else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item(
            "state",
            if alive {
                state_str(snap.state)
            } else {
                LOOP_STOPPED
            },
        )?;
        d.set_item("loop_alive", alive)?;
        d.set_item("fault", snap.fault.as_ref().map(|f| f.to_string()))?;
        d.set_item("tick", snap.arm.tick)?;
        d.set_item("t", snap.arm.t)?;
        d.set_item(
            "positions",
            snap.arm
                .motors
                .iter()
                .map(|m| m.position)
                .collect::<Vec<_>>(),
        )?;
        d.set_item(
            "velocities",
            snap.arm
                .motors
                .iter()
                .map(|m| m.velocity)
                .collect::<Vec<_>>(),
        )?;
        d.set_item(
            "torques",
            snap.arm.motors.iter().map(|m| m.torque).collect::<Vec<_>>(),
        )?;
        d.set_item(
            "temperatures",
            snap.arm
                .motors
                .iter()
                .map(|m| m.temperature)
                .collect::<Vec<_>>(),
        )?;
        // The fault word of each motor's last fault status reply. The key keeps its old name.
        d.set_item(
            "fault_bits",
            snap.arm
                .motors
                .iter()
                .map(|m| m.fault_word)
                .collect::<Vec<_>>(),
        )?;
        Ok(Some(d.into()))
    }

    /// The ticks since the last drain as columns, oldest first, or None if no loop is running.
    ///
    /// `t`, `tick` and `clamped` hold one entry per tick, and so do `late` and `work`: how
    /// long after its deadline the tick started and how long it took, in seconds (a tick
    /// that starts late woke late, or the tick before it took too long). `reply` holds per
    /// tick how long each motor's reply took, seven wide, infinite where none came. `q`, `dq`, `tau`, `temp`,
    /// `fault_bits` (the fault word) and `feedback_age` are what the controller read, and
    /// `cmd_pos`, `cmd_vel`, `cmd_kp`, `cmd_kd` and `cmd_tau` are the command that went out
    /// after the clamp; each of
    /// those holds one list per tick, seven wide. `dropped` counts the ticks lost since the
    /// last drain because the ring held only 4000: a nonzero value marks a gap, never a
    /// silent one. Join with `Tracking.drain` on `t`, not on the index. Works after the loop died, so the last ticks before a fault stay readable.
    fn drain(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let ArmHandle::Running(r) = &self.handle else {
            return Ok(None);
        };
        let (records, dropped) = r.drain();
        let d = PyDict::new(py);
        d.set_item("t", records.iter().map(|r| r.t).collect::<Vec<_>>())?;
        d.set_item("tick", records.iter().map(|r| r.tick).collect::<Vec<_>>())?;
        d.set_item(
            "clamped",
            records.iter().map(|r| r.clamped).collect::<Vec<_>>(),
        )?;
        let motor = |f: &dyn Fn(&maker_arm::MotorState) -> f64| -> Vec<Vec<f64>> {
            records
                .iter()
                .map(|r| r.motors.iter().map(f).collect())
                .collect()
        };
        d.set_item("q", motor(&|m| m.position))?;
        d.set_item("dq", motor(&|m| m.velocity))?;
        d.set_item("tau", motor(&|m| m.torque))?;
        d.set_item("temp", motor(&|m| m.temperature))?;
        d.set_item(
            "fault_bits",
            records
                .iter()
                .map(|r| r.motors.iter().map(|m| m.fault_word).collect())
                .collect::<Vec<Vec<u32>>>(),
        )?;
        d.set_item("feedback_age", motor(&|m| m.feedback_age))?;
        let sent = |f: &dyn Fn(&maker_arm::JointCommand) -> f64| -> Vec<Vec<f64>> {
            records
                .iter()
                .map(|r| r.sent.iter().map(f).collect())
                .collect()
        };
        d.set_item("cmd_pos", sent(&|c| c.pos))?;
        d.set_item("cmd_vel", sent(&|c| c.vel))?;
        d.set_item("cmd_kp", sent(&|c| c.kp))?;
        d.set_item("cmd_kd", sent(&|c| c.kd))?;
        d.set_item("cmd_tau", sent(&|c| c.tau))?;
        d.set_item("late", records.iter().map(|r| r.late).collect::<Vec<_>>())?;
        d.set_item("work", records.iter().map(|r| r.work).collect::<Vec<_>>())?;
        d.set_item(
            "reply",
            records.iter().map(|r| r.reply.clone()).collect::<Vec<_>>(),
        )?;
        d.set_item("dropped", dropped)?;
        Ok(Some(d.into()))
    }

    /// Disable all motors; joins the loop if one is running.
    fn stop(&mut self) -> PyResult<()> {
        match std::mem::replace(&mut self.handle, ArmHandle::Empty) {
            ArmHandle::Running(r) => {
                let (session, res) = r.stop_and_disable();
                self.handle = ArmHandle::Idle(session);
                res.map_err(err)
            }
            ArmHandle::Idle(mut s) => {
                let r = s.estop().map_err(err);
                self.handle = ArmHandle::Idle(s);
                r
            }
            ArmHandle::Empty => Err(PyRuntimeError::new_err("arm handle poisoned")),
        }
    }

    /// Alias for stop(): immediate torque-off.
    fn estop(&mut self) -> PyResult<()> {
        self.stop()
    }

    /// One of "connected", "enabled", "fault", "starting", or
    /// "loop_stopped".
    ///
    /// With no loop running this is the session's own state. With a loop
    /// running it is the state the loop last published -- except that loop
    /// LIVENESS wins over a stale snapshot:
    ///
    /// * "starting" -- the thread is alive but has not completed its first
    ///   tick yet, so nothing has come back from it.
    /// * "loop_stopped" -- the thread has exited and has not been joined.
    ///   It is no longer commanding the motors, and if it exited on an
    ///   error it did not disable them either, so torque may still be on
    ///   and the motors keep their last command. Call stop() to join it,
    ///   try the disable and surface the error.
    ///
    /// This used to default to "enabled" whenever no snapshot was
    /// available, which reported a dead loop -- or an un-energized arm --
    /// as if it were holding.
    fn state(&self) -> PyResult<&'static str> {
        match &self.handle {
            ArmHandle::Idle(s) => Ok(state_str(s.state())),
            ArmHandle::Running(r) => {
                if r.loop_finished() {
                    return Ok(LOOP_STOPPED);
                }
                Ok(r.snapshot().map_or(STARTING, |s| state_str(s.state)))
            }
            ArmHandle::Empty => Err(PyRuntimeError::new_err("arm handle poisoned")),
        }
    }
}
