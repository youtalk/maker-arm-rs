//! `DaemonClient`: the command client of a `maker-arm-cli serve` daemon (`maker_arm::client`).

use maker_arm::client::{self, MAX_SPEED};
use maker_arm::tracking::{Push, Row};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

fn failed(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}

/// Streams timed joint targets to the serve daemon that holds the arm. The daemon owns the bus,
/// the profile (limits, joint signs and zeros) and the tracking controller; this client only
/// sends targets, so it can never release the arm. When it leaves, the daemon holds.
///
/// `interface` picks the daemon's default socket, `socket` names another. `max_speed` (rad/s)
/// bounds each joint of the stream.
#[pyclass]
pub(crate) struct DaemonClient {
    inner: client::DaemonClient,
}

#[pymethods]
impl DaemonClient {
    #[new]
    #[pyo3(signature = (interface = "can0", socket = None, max_speed = MAX_SPEED))]
    fn new(
        py: Python<'_>,
        interface: &str,
        socket: Option<PathBuf>,
        max_speed: f64,
    ) -> PyResult<Self> {
        let socket = socket
            .or_else(|| client::socket_path(interface))
            .ok_or_else(|| {
                PyValueError::new_err("XDG_RUNTIME_DIR is not set: pass socket, the daemon's path")
            })?;
        let inner = py
            .allow_threads(|| client::DaemonClient::connect(&socket, max_speed))
            .map_err(failed)?;
        Ok(DaemonClient { inner })
    }

    /// Take the arm: the stream starts at the measured pose. RuntimeError with the reason if the
    /// daemon does not follow.
    fn activate(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.activate()).map_err(failed)
    }

    /// Row k of `targets` (six joints in rad, then the position of one jaw in m) is due at
    /// `t0 + k dt` on the loop clock. Replaces the plan from `t0` on. Between rows the joints
    /// are interpolated, and the last row is held. RuntimeError with the reason once the daemon
    /// stopped following.
    fn push(&self, t0: f64, dt: f64, targets: Vec<Row>) -> PyResult<()> {
        let p = Push::new(t0, dt, targets).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner.push(p).map_err(failed)
    }

    /// End the stream. The daemon holds the last row.
    fn deactivate(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.deactivate()).map_err(failed)
    }

    /// The daemon's loop clock now, None once it has not answered for 0.2 s.
    fn now(&self) -> Option<f64> {
        self.inner.now()
    }

    /// The daemon's last reply: `mode` ("holding", "following", "refused", "fault" or
    /// "released"), `t` (the loop clock, s), `positions`, `velocities` and `torques` (the joints
    /// in rad, rad/s and N m, the jaw in m and m/s), `temperatures` (C, NaN for a silent motor),
    /// `fault`, `clamped` and `refused`. Of this client: `age` (s since the reply), `following`,
    /// `slowed` (commands that `max_speed` kept short of the plan) and `error` (why the stream
    /// ended, or None).
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(w) = self.inner.watch() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("mode", w.frame.mode.name())?;
        d.set_item("t", w.frame.t)?;
        d.set_item("positions", w.frame.q.to_vec())?;
        d.set_item("velocities", w.frame.dq.to_vec())?;
        d.set_item("torques", w.frame.effort.to_vec())?;
        d.set_item("temperatures", w.frame.temp.to_vec())?;
        d.set_item("fault", w.frame.fault)?;
        d.set_item("clamped", w.frame.clamped)?;
        d.set_item("refused", w.frame.refused)?;
        d.set_item("digest", format!("{:016x}", w.frame.digest))?;
        d.set_item("age", w.age)?;
        d.set_item("following", w.following)?;
        d.set_item("slowed", w.slowed)?;
        d.set_item("error", w.error)?;
        Ok(Some(d))
    }
}
