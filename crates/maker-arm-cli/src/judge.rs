//! `maker-arm-cli judge`: the verdict of one correction layer under the pre-registered A/B rule,
//! from the motion reads of five sets, or three with `--short`. The code is the port of the lab's
//! `scripts/real_layer_read.py`, constant for constant.
//!
//! A set is one run A and one run B. The session holds three sets of the reference arm and two of
//! the arm with the layer, in the order reference, layer, reference, layer, reference, with no
//! pause of over `MAX_PAUSE_S` between two runs. The value of an arm is the mean of its sets. The
//! tolerance of a metric is the larger of the range over the reference sets and its share of the
//! reference value. The layer is adopted when it is `better` on the aim, not `worse` on every
//! guard, within every target on the mean of its sets, and within the yield bars in every set.
//! A missing value fails its check.
//!
//! `--short` is the check of a change that must leave the arm the same, for example another way
//! to play a plan. It takes two reference sets and one set with the change, in the order
//! reference, change, reference, and it reads no aim. Every other step is the same.

use crate::ripple::write_new;
use crate::sweep::SLOW_PREFIX;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The schemas of a motion read: the lab's and the one `maker-arm-cli` writes.
const IN_SCHEMAS: [&str; 2] = ["maker-arm-lab/motion-read/4", "maker-arm/motion-read/1"];
const OUT_SCHEMA: &str = "maker-arm/layer-read/1";
/// The floor of a tolerance as a share of the reference value, per metric (`SHARES`).
const SHARES: [(&str, f64); 5] = [
    ("tracking_rms", 0.03),
    ("stop_sway", 0.10),
    ("slow_pulse", 0.36),
    ("slow_tracking", 0.13),
    ("free_residual_rms", 0.07),
];
const GUARDS: [&str; 4] = ["tracking_rms", "stop_sway", "slow_pulse", "slow_tracking"];
const ORDER: [&str; 5] = ["reference", "layer", "reference", "layer", "reference"];
/// The sets of each arm: reference, then layer. The short form runs the first three of `ORDER`.
const FULL: (usize, usize) = (3, 2);
const SHORT: (usize, usize) = (2, 1);
/// s: the longest pause between two runs of the session (`MAX_PAUSE_S`).
const MAX_PAUSE_S: f64 = 3600.0;

/// Metric and target, in file order.
type Targets = Vec<(String, f64)>;

#[derive(Debug, Default)]
pub struct Options {
    pub reference: Vec<PathBuf>,
    pub layer: Vec<PathBuf>,
    /// `None` in the short form.
    pub aim: Option<String>,
    pub short: bool,
    /// Tolerance shares that replace those of `SHARES`, by metric.
    pub shares: Vec<(String, f64)>,
    pub session: Vec<PathBuf>,
    pub no_push: bool,
    pub targets: PathBuf,
    pub out: PathBuf,
}

fn fail(reason: &str, detail: impl std::fmt::Display) -> String {
    format!("{reason}: {detail}")
}

fn load_json(path: &Path, what: &str) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| fail(what, format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| fail(what, format!("{}: {e}", path.display())))
}

fn load_read(path: &Path, what: &str) -> Result<Value, String> {
    let data = load_json(path, what)?;
    let schema = data["schema"].as_str().unwrap_or_default();
    if !IN_SCHEMAS.contains(&schema) {
        return Err(fail(
            what,
            format!("{} is not a motion read", path.display()),
        ));
    }
    if !data["metrics"].is_object() || !data["segments"].is_array() {
        return Err(fail(
            what,
            format!("{} has no metrics or no segments", path.display()),
        ));
    }
    Ok(data)
}

/// The targets in file order and the two yield bars.
fn load_targets(path: &Path) -> Result<(Targets, [f64; 2]), String> {
    let data = load_json(path, "targets")?;
    let bad = || {
        fail(
            "targets",
            format!("{}: need numeric targets and bars", path.display()),
        )
    };
    let targets = data["targets"].as_object().ok_or_else(bad)?;
    let targets = targets
        .iter()
        .map(|(k, v)| v.as_f64().map(|v| (k.clone(), v)))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(bad)?;
    let bar = |k: &str| data["bars"][k].as_f64().ok_or_else(bad);
    Ok((
        targets,
        [bar("yield_free_max_mm")?, bar("yield_push_min_mm")?],
    ))
}

/// The finite joint values of `metric`.
fn joints(read: &Value, metric: &str) -> Vec<f64> {
    let joints = read["metrics"][metric]["joints"].as_array();
    joints.map_or_else(Vec::new, |j| j.iter().filter_map(Value::as_f64).collect())
}

fn tip(read: &Value, metric: &str) -> Option<f64> {
    read["metrics"][metric]["tip"].as_f64()
}

fn rms(values: &[f64]) -> f64 {
    (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
}

fn max(values: &[f64]) -> Option<f64> {
    values.iter().copied().reduce(f64::max)
}

/// The RMS over the slow sweeps of the tracking error of the swept joint; `None` when the set has
/// no slow sweep or a sweep has no single swept joint.
fn slow_tracking(read: &Value) -> Option<f64> {
    let mut per_sweep = Vec::new();
    for seg in read["segments"].as_array()? {
        let slow = seg["label"]
            .as_str()
            .is_some_and(|l| l.starts_with(SLOW_PREFIX));
        if seg["kind"] != "traj" || !slow {
            continue;
        }
        let reads = &seg["reads"];
        let pulse = reads["slow_pulse"]["joints"]
            .as_array()
            .map_or(&[][..], |a| a);
        let track = reads["tracking_rms"]["joints"]
            .as_array()
            .map_or(&[][..], |a| a);
        let swept: Vec<usize> = (0..pulse.len()).filter(|&j| pulse[j].is_number()).collect();
        let [j] = swept[..] else { return None };
        per_sweep.push(track.get(j)?.as_f64()?);
    }
    (!per_sweep.is_empty()).then(|| rms(&per_sweep))
}

/// The compared value of each metric of `SHARES` for one set.
fn compared(read: &Value) -> Vec<Option<f64>> {
    let residual = joints(read, "free_residual_rms");
    vec![
        tip(read, "tracking_rms"),
        tip(read, "stop_sway"),
        max(&joints(read, "slow_pulse")),
        slow_tracking(read),
        (residual.len() == 6).then(|| rms(&residual)),
    ]
}

fn mean(values: &[Option<f64>]) -> Option<f64> {
    let values = values.iter().copied().collect::<Option<Vec<f64>>>()?;
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

/// `(start, end)` of each run of a set as unix times: the segment times plus the unix offset of
/// the log. Empty when a segment's log has no offset.
fn runs_of(read: &Value) -> Vec<(f64, f64)> {
    let offsets = match &read["unix_offset_s"] {
        Value::Array(a) => a.clone(),
        one => vec![one.clone()],
    };
    let mut spans: BTreeMap<u64, (f64, f64)> = BTreeMap::new();
    for seg in read["segments"].as_array().into_iter().flatten() {
        let log = seg["log"].as_u64().unwrap_or(0);
        let Some(off) = offsets.get(log as usize).and_then(Value::as_f64) else {
            return Vec::new();
        };
        if let (Some(a), Some(b)) = (seg["start_t"].as_f64(), seg["end_t"].as_f64()) {
            let span = spans
                .entry(log)
                .or_insert((f64::INFINITY, f64::NEG_INFINITY));
            span.0 = span.0.min(a + off);
            span.1 = span.1.max(b + off);
        }
    }
    spans.into_values().collect()
}

fn labels_of(read: &Value) -> Vec<String> {
    let segs = read["segments"].as_array().into_iter().flatten();
    let mut labels: Vec<String> = segs
        .filter(|s| s["kind"] == "traj")
        .map(|s| {
            s["label"]
                .as_str()
                .map_or_else(|| s["label"].to_string(), str::to_string)
        })
        .collect();
    labels.sort();
    labels
}

/// The order of the reference and layer sets by start time and the largest pause between two
/// runs of the session, `other` sets included.
fn session(
    sets: &[(&'static str, &Value)],
    expected: &[&str],
) -> Result<(Vec<&'static str>, f64), String> {
    let first = labels_of(sets[0].1);
    if sets.iter().any(|(_, r)| labels_of(r) != first) {
        return Err(fail(
            "session",
            "the sets do not hold the same trajectory labels",
        ));
    }
    let mut timed = Vec::new();
    for &(arm, read) in sets {
        let runs = runs_of(read);
        let start = runs.iter().map(|r| r.0).reduce(f64::min);
        let start = start.ok_or_else(|| {
            fail(
                "session",
                "a set has no unix offset: the order is not known",
            )
        })?;
        timed.push((start, arm, runs));
    }
    timed.sort_by(|a, b| a.0.total_cmp(&b.0));
    let order: Vec<&str> = timed
        .iter()
        .map(|t| t.1)
        .filter(|&a| a != "other")
        .collect();
    if order != expected {
        return Err(fail(
            "session",
            format!("the sets ran in the order {order:?}, not {expected:?}"),
        ));
    }
    let mut runs: Vec<(f64, f64)> = timed.into_iter().flat_map(|t| t.2).collect();
    runs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let pause = runs
        .windows(2)
        .map(|w| w[1].0 - w[0].1)
        .reduce(f64::max)
        .unwrap_or(0.0);
    if pause > MAX_PAUSE_S {
        return Err(fail(
            "session",
            format!("a pause of {pause:.0} s is over {MAX_PAUSE_S:.0} s"),
        ));
    }
    Ok((order.into_iter().collect(), pause))
}

fn check(check: &str, metric: &str, value: Option<f64>, reference: Option<f64>, ok: bool) -> Value {
    let pass = value.is_some() && reference.is_some() && ok;
    let reason = if value.is_none() || reference.is_none() {
        "missing"
    } else if pass {
        "met"
    } else {
        "failed"
    };
    json!({"check": check, "metric": metric, "value": value, "ref": reference, "pass": pass,
        "reason": reason})
}

/// `--share METRIC=VALUE`: a metric of `SHARES` and a share above 0 and at most 1.
pub fn parse_share(text: &str) -> Result<(String, f64), String> {
    let known = || SHARES.map(|s| s.0).join(", ");
    let (metric, value) = text
        .split_once('=')
        .ok_or_else(|| format!("{text:?} is not METRIC=VALUE"))?;
    if !SHARES.iter().any(|s| s.0 == metric) {
        return Err(format!("{metric:?} is not one of {}", known()));
    }
    match value.parse::<f64>() {
        Ok(v) if v > 0.0 && v <= 1.0 => Ok((metric.to_string(), v)),
        _ => Err(format!("{value:?} is not a share above 0 and at most 1")),
    }
}

/// `(sets, metrics, checks)` of the rule.
fn judge(
    shares: &[(&str, f64); 5],
    reference: &[Value],
    layer: &[Value],
    aim: Option<&str>,
    targets: &Targets,
    bars: [f64; 2],
    push: bool,
) -> (Value, Value, Vec<Value>) {
    let sets = |reads: &[Value]| reads.iter().map(compared).collect::<Vec<_>>();
    let (ref_sets, layer_sets) = (sets(reference), sets(layer));
    let mut metrics = Map::new();
    let mut outcomes = BTreeMap::new();
    let mut values = BTreeMap::new();
    for (i, (metric, share)) in shares.iter().enumerate() {
        let col: Vec<Option<f64>> = ref_sets.iter().map(|s| s[i]).collect();
        let lay: Vec<Option<f64>> = layer_sets.iter().map(|s| s[i]).collect();
        let (r, v) = (mean(&col), mean(&lay));
        let (mut range, mut tolerance, mut outcome) = (None, None, None);
        if let (Some(r), Some(v)) = (r, v) {
            let col: Vec<f64> = col.iter().flatten().copied().collect();
            let rg = max(&col).unwrap_or(0.0) - col.iter().copied().fold(f64::INFINITY, f64::min);
            let tol = rg.max(share * r);
            let gap = v - r;
            range = Some(rg);
            tolerance = Some(tol);
            outcome = Some(if gap > tol {
                "worse"
            } else if gap < -tol {
                "better"
            } else {
                "same"
            });
        }
        metrics.insert(
            (*metric).to_string(),
            json!({"reference": r, "layer": v, "range": range, "tolerance": tolerance,
                "outcome": outcome}),
        );
        outcomes.insert(*metric, outcome);
        values.insert(*metric, (r, v));
    }
    let mut checks = Vec::new();
    if let Some(aim) = aim {
        let (r, v) = values[aim];
        checks.push(check("aim", aim, v, r, outcomes[aim] == Some("better")));
    }
    for metric in GUARDS {
        let (r, v) = values[metric];
        checks.push(check(
            "guard",
            metric,
            v,
            r,
            outcomes[metric] != Some("worse"),
        ));
    }
    for (metric, target) in targets {
        let per_set: Vec<Option<f64>> = layer.iter().map(|r| max(&joints(r, metric))).collect();
        let value = mean(&per_set);
        checks.push(check(
            "target",
            metric,
            value,
            Some(*target),
            value.is_some_and(|v| v <= *target),
        ));
    }
    let free: Option<Vec<f64>> = layer.iter().map(|r| tip(r, "yield_free_mm")).collect();
    let worst_free = free.and_then(|f| max(&f));
    checks.push(check(
        "free_yield",
        "yield_free_mm",
        worst_free,
        Some(bars[0]),
        worst_free.is_some_and(|v| v <= bars[0]),
    ));
    if push {
        let pushes: Option<Vec<f64>> = layer.iter().map(|r| tip(r, "yield_push_mm")).collect();
        let worst = pushes.and_then(|p| p.iter().copied().reduce(f64::min));
        checks.push(check(
            "push_yield",
            "yield_push_mm",
            worst,
            Some(bars[1]),
            worst.is_some_and(|v| v >= bars[1]),
        ));
    }
    let names: Vec<&str> = shares.iter().map(|s| s.0).collect();
    let by_arm = |sets: &[Vec<Option<f64>>]| {
        let rows = sets.iter().map(|s| {
            names
                .iter()
                .zip(s)
                .map(|(n, v)| ((*n).to_string(), json!(v)))
        });
        Value::Array(rows.map(|r| Value::Object(r.collect())).collect())
    };
    (
        json!({"reference": by_arm(&ref_sets), "layer": by_arm(&layer_sets)}),
        Value::Object(metrics),
        checks,
    )
}

/// Reads the sets and writes the verdict; returns the stdout line.
pub fn run(o: &Options) -> Result<String, String> {
    if o.out.exists() {
        return Err(fail(
            "exists",
            format!("{} exists; nothing is ever overwritten", o.out.display()),
        ));
    }
    let (targets, bars) = load_targets(&o.targets)?;
    let load = |paths: &[PathBuf], what| {
        paths
            .iter()
            .map(|p| load_read(p, what))
            .collect::<Result<Vec<_>, _>>()
    };
    let (reference, layer, others) = (
        load(&o.reference, "reference")?,
        load(&o.layer, "layer")?,
        load(&o.session, "session")?,
    );
    let counts = if o.short { SHORT } else { FULL };
    if (reference.len(), layer.len()) != counts {
        return Err(fail(
            "usage",
            format!(
                "need {} reference sets and {} layer sets",
                counts.0, counts.1
            ),
        ));
    }
    if o.short == o.aim.is_some() {
        return Err(fail(
            "usage",
            "the short form reads no aim, and the full form needs one",
        ));
    }
    let all: Vec<(&'static str, &Value)> = reference
        .iter()
        .map(|r| ("reference", r))
        .chain(layer.iter().map(|r| ("layer", r)))
        .chain(others.iter().map(|r| ("other", r)))
        .collect();
    let (order, largest_pause_s) = session(&all, &ORDER[..counts.0 + counts.1])?;
    let mut shares = SHARES;
    for (metric, value) in &o.shares {
        if let Some(s) = shares.iter_mut().find(|s| s.0 == metric) {
            s.1 = *value;
        }
    }
    let (sets, metrics, checks) = judge(
        &shares,
        &reference,
        &layer,
        o.aim.as_deref(),
        &targets,
        bars,
        !o.no_push,
    );
    let adopted = checks.iter().all(|c| c["pass"] == true);
    let names = |paths: &[PathBuf]| {
        paths
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
    };
    let mut body = json!({
        "schema": OUT_SCHEMA,
        "maker_arm_cli": env!("CARGO_PKG_VERSION"),
        "inputs": {"reference": names(&o.reference), "layer": names(&o.layer),
            "session": names(&o.session), "targets": o.targets.display().to_string()},
        "aim": o.aim,
        "targets": targets.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<Map<String, Value>>(),
        "bars": {"yield_free_max_mm": bars[0], "yield_push_min_mm": bars[1]},
        "session": {"order": order, "largest_pause_s": largest_pause_s},
        "push": if o.no_push { "not read" } else { "read" },
        "sets": sets,
        "metrics": metrics,
        "checks": checks,
        "adopted": adopted,
    });
    if o.short {
        body["form"] = json!("short");
    }
    if !o.shares.is_empty() {
        body["shares"] = shares
            .iter()
            .map(|s| (s.0.to_string(), json!(s.1)))
            .collect();
    }
    if let Some(dir) = o.out.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| fail("write", format!("{}: {e}", dir.display())))?;
    }
    write_new(&o.out, &body)?;
    let failed: Vec<String> = checks
        .iter()
        .filter(|c| c["pass"] != true)
        .map(|c| {
            format!(
                "{}:{}",
                c["check"].as_str().unwrap_or_default(),
                c["metric"].as_str().unwrap_or_default()
            )
        })
        .collect();
    Ok(
        json!({"out": o.out.display().to_string(), "adopted": adopted, "failed": failed})
            .to_string(),
    )
}
