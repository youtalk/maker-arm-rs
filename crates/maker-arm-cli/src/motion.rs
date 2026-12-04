//! `maker-arm-cli read`: the tracking metrics of runs, the numbers the pre-registered rules on
//! the real arm are judged on. The code is the port of the motor side of the lab's
//! `real/motion.py` and of `scripts/real_motion_read.py`, constant for constant. The tip side,
//! which reads a camera's tag log (`tip_sway`, `flex_share`), stays in the lab.
//!
//! The read windows are the holds, the transports (`traj`), the prompts and a stop after each
//! transport. A motor read gives one value per arm joint and, where it has one, a value at the
//! tip: the statistic per base-frame axis, then their norm, in mm. Every window is half open,
//! `start_t <= t < end_t`. A read of an empty window is NaN, written as null.
//!
//! `load_log` is `runlog::read`, which joins the tracking rows onto the loop rows on `t` as the
//! lab does. One difference: `unix_offset_s` is `RunLog::unix_offset`, the smallest over every
//! drain, where the lab's log keeps one drain per 200 ticks.

use crate::export::{self, ARM_JOINT_NAMES};
use crate::ripple::{lstsq, write_new};
use crate::runlog::{self, JointRow, RunLog, Segment};
use crate::sweep::{self, SLOW_PREFIX};
use maker_arm::kinematics::{mat_vec, Chain, Vec3, ARM_DOF};
use nalgebra::{DMatrix, DVector};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;

const SCHEMA: &str = "maker-arm/motion-read/1";
/// s: the stop window after each transport (`STOP_WINDOW_S`).
const STOP_WINDOW_S: f64 = 0.5;
/// s: what a hold read skips after the hold starts (`SETTLE_S`).
const SETTLE_S: f64 = 1.0;
/// s: the largest gap between two loop rows, or a row and the window's edge, that a stop read
/// accepts (`MAX_GAP_S`): four ticks at 200 Hz.
const MAX_GAP_S: f64 = 0.02;
/// s: the two windows a hold drift read compares (`DRIFT_WINDOW_S`).
const DRIFT_WINDOW_S: f64 = 1.0;
/// mm^2: the tag side's `FLEX_TAG_VAR_FLOOR_MM2`. It is written under `limits` only, so the
/// layout is the lab's.
const FLEX_TAG_VAR_FLOOR_MM2: f64 = 0.1;
const CONTROL_HZ: f64 = 200.0;
/// The segments that move the arm: a stop window ends where the next one starts.
const MOTION_KINDS: [&str; 2] = ["traj", "approach"];

/// `UNITS` without the tag side: the units of each metric's `joints` and `tip`, None where the
/// metric has no such value. The yields' joints are the largest `|offset|`.
const UNITS: [(&str, Option<&str>, Option<&str>); 10] = [
    ("tracking_rms", Some("rad"), Some("mm")),
    ("stop_sway", Some("rad"), Some("mm")),
    ("hold_jitter", Some("rad"), Some("mm")),
    ("hold_drift", Some("rad"), Some("mm")),
    ("free_residual_rms", Some("N m"), None),
    ("slow_pulse", Some("rad"), None),
    ("yield_free_mm", Some("rad"), Some("mm")),
    ("yield_push_mm", Some("rad"), Some("mm")),
    ("drag_free", Some("N m"), None),
    ("drag_push", Some("N m"), None),
];
/// `POOLING` without the tag side.
const POOLING: [(&str, &str); 10] = [
    ("tracking_rms", "rms over every tracked transport row"),
    ("stop_sway", "mean over the stops"),
    ("hold_jitter", "mean over the holds"),
    ("hold_drift", "max over the holds"),
    ("free_residual_rms", "rms over the free rows of the log"),
    ("slow_pulse", "max over the slow sweeps"),
    ("yield_free_mm", "max over the transports, stops and holds"),
    ("yield_push_mm", "max over the prompts"),
    ("drag_free", "max over the transports, stops and holds"),
    ("drag_push", "max over the prompts"),
];
/// `POOLED_FROM` without the tag side: metric, the per-segment read, the segment kinds it pools.
const POOLED_FROM: [(&str, &str, &[&str]); 9] = [
    ("tracking_rms", "tracking_rms", &["traj"]),
    ("stop_sway", "stop_sway", &["stop"]),
    ("hold_jitter", "hold_jitter", &["hold"]),
    ("hold_drift", "hold_drift", &["hold"]),
    ("slow_pulse", "slow_pulse", &["traj"]),
    ("yield_free_mm", "yield_mm", &["traj", "stop", "hold"]),
    ("yield_push_mm", "yield_mm", &["prompt"]),
    ("drag_free", "drag_resistance", &["traj", "stop", "hold"]),
    ("drag_push", "drag_resistance", &["prompt"]),
];

#[derive(Debug, Default)]
pub struct Options {
    pub urdf: PathBuf,
    /// m, in the `grasp_center` frame.
    pub tip_offset: Vec3,
    pub logs: Vec<PathBuf>,
    pub out: PathBuf,
}

/// A read of one segment (`_value`): one value per arm joint and one at the tip. NaN is no
/// value: an empty window, or a read without a tip.
type Read = (Vec<f64>, f64);

fn none() -> Read {
    (vec![f64::NAN; ARM_DOF], f64::NAN)
}

/// The tip point: `offset` in the frame at the end of `chain`, `grasp_center`.
struct Tip {
    chain: Chain,
    offset: Vec3,
}

impl Tip {
    /// The port of `points`: the tip at each row of `q`, (n, 3) in the arm's base frame, m.
    fn points(&self, q: &[JointRow]) -> DMatrix<f64> {
        let p: Vec<Vec3> = q
            .iter()
            .map(|q| {
                let (pos, rot) = self.chain.fk(q);
                let o = mat_vec(&rot, &self.offset);
                [pos[0] + o[0], pos[1] + o[1], pos[2] + o[2]]
            })
            .collect();
        DMatrix::from_fn(p.len(), 3, |r, k| p[r][k])
    }
}

/// A read window (`motion.Segment`). `index` is its row in the run's segments; a stop has its
/// transport's.
struct Window {
    seg: Segment,
    index: usize,
}

/// `window_stats`.
struct Stats {
    rows: usize,
    tracked_rows: usize,
    missing_ticks: i64,
    max_gap_s: f64,
}

/// One segment of the read (`read`'s `detail`), from the `log`-th run.
struct Entry {
    log: usize,
    w: Window,
    stats: Stats,
    gap_excluded: bool,
    reads: BTreeMap<&'static str, Read>,
}

/// `_window`: the rows of `log` with `start <= t < end`.
fn rows_in(log: &RunLog, start: f64, end: f64) -> Vec<usize> {
    (0..log.t.len())
        .filter(|&i| log.t[i] >= start && log.t[i] < end)
        .collect()
}

/// The rows of `s` that have a tracking row.
fn tracked(log: &RunLog, s: &Segment) -> Vec<usize> {
    let rows = rows_in(log, s.start_t, s.end_t);
    rows.into_iter().filter(|&i| log.joined[i]).collect()
}

/// `log.q[rows]`: the six arm joints of the loop rows.
fn q_rows(log: &RunLog, rows: &[usize]) -> Vec<JointRow> {
    rows.iter()
        .map(|&i| std::array::from_fn(|j| log.q[i][j]))
        .collect()
}

/// `col[rows]` of a tracking column.
fn pick(col: &[JointRow], rows: &[usize]) -> Vec<JointRow> {
    rows.iter().map(|&i| col[i]).collect()
}

/// One matrix row per joint row.
fn mat(rows: &[JointRow]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), ARM_DOF, |r, j| rows[r][j])
}

/// `f` of each column of `m` (not empty): a numpy reduction over `axis=0`.
fn per_col(m: &DMatrix<f64>, f: fn(&[f64]) -> f64) -> Vec<f64> {
    m.as_slice().chunks_exact(m.nrows()).map(f).collect()
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn rms(x: &[f64]) -> f64 {
    (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt()
}

/// numpy's `std`: about the mean, over n.
fn std(x: &[f64]) -> f64 {
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64).sqrt()
}

/// numpy's `max`: NaN when a value is NaN.
fn max(x: impl Iterator<Item = f64>) -> f64 {
    x.fold(
        f64::NEG_INFINITY,
        |m, v| if m.is_nan() || m >= v { m } else { v },
    )
}

/// `_p2p` of a column: the largest value less the smallest.
fn p2p(x: &[f64]) -> f64 {
    max(x.iter().copied()) + max(x.iter().map(|v| -v))
}

fn max_abs(x: &[f64]) -> f64 {
    max(x.iter().map(|v| v.abs()))
}

/// `1e3 * numpy.linalg.norm(per_axis)`: a statistic per base-frame axis pooled at the tip, mm.
fn tip_mm(per_axis: &[f64]) -> f64 {
    1e3 * per_axis.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// The port of `segments`: the holds, transports and prompts of `log`, and a stop after every
/// transport, in time order. A stop runs `STOP_WINDOW_S`, cut where the next motion starts.
/// A stop that starts with another segment comes after it.
fn windows(log: &RunLog) -> Vec<Window> {
    let raw = &log.segments;
    let mut out: Vec<Window> = raw
        .iter()
        .enumerate()
        .filter(|(_, s)| ["hold", "traj", "prompt"].contains(&s.kind.as_str()))
        .map(|(index, s)| Window {
            seg: s.clone(),
            index,
        })
        .collect();
    for (i, s) in raw.iter().enumerate().filter(|(_, s)| s.kind == "traj") {
        let end = s.end_t;
        let mut stop_end = end + STOP_WINDOW_S;
        for (j, next) in raw.iter().enumerate() {
            let moves = MOTION_KINDS.contains(&next.kind.as_str());
            if j != i && moves && end - 1e-9 <= next.start_t && next.start_t < stop_end {
                stop_end = end.max(next.start_t);
            }
        }
        out.push(Window {
            seg: Segment {
                start_t: end,
                end_t: stop_end,
                kind: "stop".into(),
                label: s.label.clone(),
            },
            index: i,
        });
    }
    out.sort_by(|a, b| a.seg.start_t.total_cmp(&b.seg.start_t));
    out
}

/// The port of `window_stats`: the loop rows in `s`, those with a tracking row, the ticks the
/// rings dropped inside it, and the largest time between two rows or a row and an edge.
fn window_stats(log: &RunLog, s: &Segment) -> Stats {
    let rows = rows_in(log, s.start_t, s.end_t);
    if rows.is_empty() {
        return Stats {
            rows: 0,
            tracked_rows: 0,
            missing_ticks: 0,
            max_gap_s: s.end_t - s.start_t,
        };
    }
    let mut edges = vec![s.start_t];
    edges.extend(rows.iter().map(|&i| log.t[i]));
    edges.push(s.end_t);
    let mut gaps: Vec<f64> = edges.windows(2).map(|e| e[1] - e[0]).collect();
    // A row is due every tick: the gap after the last row is one tick short of the edge.
    if let Some(g) = gaps.last_mut() {
        *g = (*g - 1.0 / CONTROL_HZ).max(0.0);
    }
    let ticks = || rows.iter().map(|&i| log.tick[i]);
    let span = ticks().max().unwrap_or(0) - ticks().min().unwrap_or(0) + 1;
    Stats {
        rows: rows.len(),
        tracked_rows: rows.iter().filter(|&&i| log.joined[i]).count(),
        missing_ticks: span - rows.len() as i64,
        max_gap_s: max(gaps.into_iter()),
    }
}

/// The port of `_detrend`: each column of `x` less its least-squares line in `t`, two rows or
/// more. The least squares is a QR. On this design nalgebra's SVD can lose the seventh digit
/// of a singular value: a two-row fit then missed by 0.26 mrad.
fn detrend(t: &[f64], x: &DMatrix<f64>) -> Result<DMatrix<f64>, String> {
    let tm = mean(t);
    let a = DMatrix::from_fn(t.len(), 2, |i, c| if c == 0 { t[i] - tm } else { 1.0 });
    let qr = a.clone().qr();
    let coef = qr
        .r()
        .solve_upper_triangular(&qr.q().tr_mul(x))
        .ok_or("a window's rows share one time")?;
    Ok(x - a * coef)
}

/// The port of `tracking_rms` and its `tip_value`: the RMS of `q_r - q` over the tracked rows
/// of `s`, rad, and of FK(q_r) - FK(q), mm.
fn tracking_rms(log: &RunLog, s: &Segment, tip: &Tip) -> Read {
    let rows = tracked(log, s);
    if rows.is_empty() {
        return none();
    }
    let (q_r, q) = (pick(&log.q_r, &rows), q_rows(log, &rows));
    let d = mat(&q_r) - mat(&q);
    let p = tip.points(&q_r) - tip.points(&q);
    (per_col(&d, rms), tip_mm(&per_col(&p, rms)))
}

/// The port of `stop_sway` and its `tip_value`: the peak to peak of `q` over `s` after its
/// least-squares line is removed, rad, and of FK(q), mm.
fn stop_sway(log: &RunLog, s: &Segment, tip: &Tip) -> Result<Read, String> {
    let rows = rows_in(log, s.start_t, s.end_t);
    if rows.len() < 2 {
        return Ok(none());
    }
    let t: Vec<f64> = rows.iter().map(|&i| log.t[i]).collect();
    let q = q_rows(log, &rows);
    let joints = per_col(&detrend(&t, &mat(&q))?, p2p);
    let tip = tip_mm(&per_col(&detrend(&t, &tip.points(&q))?, p2p));
    Ok((joints, tip))
}

/// The port of `hold_jitter` and its `tip_value`: the standard deviation of `q` over `s` after
/// its first `SETTLE_S`, rad, and of FK(q), mm. It removes no trend.
fn hold_jitter(log: &RunLog, s: &Segment, tip: &Tip) -> Read {
    let q = q_rows(log, &rows_in(log, s.start_t + SETTLE_S, s.end_t));
    if q.len() < 2 {
        return none();
    }
    (
        per_col(&mat(&q), std),
        tip_mm(&per_col(&tip.points(&q), std)),
    )
}

/// The port of `hold_drift` and its `tip_value`: `|mean q over the last DRIFT_WINDOW_S - mean
/// q over the first DRIFT_WINDOW_S after the settle|`, rad, and the distance between the two
/// mean tips, mm. NaN for a hold too short for the two windows.
fn hold_drift(log: &RunLog, s: &Segment, tip: &Tip) -> Read {
    let start = s.start_t + SETTLE_S;
    if s.end_t - start < 2.0 * DRIFT_WINDOW_S {
        return none();
    }
    let first = q_rows(log, &rows_in(log, start, start + DRIFT_WINDOW_S));
    let last = q_rows(log, &rows_in(log, s.end_t - DRIFT_WINDOW_S, s.end_t));
    if first.is_empty() || last.is_empty() {
        return none();
    }
    let drift = |a: DMatrix<f64>, b: DMatrix<f64>| -> Vec<f64> {
        let a = per_col(&a, mean);
        per_col(&b, mean)
            .iter()
            .zip(a)
            .map(|(b, a)| (b - a).abs())
            .collect()
    };
    let joints = drift(mat(&first), mat(&last));
    (
        joints,
        tip_mm(&drift(tip.points(&first), tip.points(&last))),
    )
}

/// The port of `free_mask`: the rows that are tracked, at `gate == 1`, not clamped and outside
/// every prompt, its end row included.
fn free_mask(log: &RunLog) -> Vec<bool> {
    let prompts: Vec<&Segment> = log.segments.iter().filter(|s| s.kind == "prompt").collect();
    (0..log.t.len())
        .map(|i| {
            let t = log.t[i];
            log.joined[i]
                && log.gate[i] == 1.0
                && !log.clamped[i]
                && !prompts.iter().any(|s| s.start_t <= t && t <= s.end_t)
        })
        .collect()
}

/// The port of `slow_pulse`: on a slow sweep, the tracking error at the ripple lines of the
/// swept joint, rad, NaN on the other joints. Per leg a least squares of `q_r - q` on a cubic
/// in the angle plus the lines, then the RMS over the legs of the lines' root sum square.
fn slow_pulse(log: &RunLog, s: &Segment, cpr: &[f64; ARM_DOF]) -> Result<Vec<f64>, String> {
    let mut out = vec![f64::NAN; ARM_DOF];
    let Some((j, _, legs)) = sweep::legs(log, s) else {
        return Ok(out);
    };
    let mut powers = Vec::new();
    for leg in legs {
        let x: Vec<f64> = leg.iter().map(|&i| log.q[i][j]).collect();
        if !sweep::long_enough(&x, cpr[j]) {
            continue;
        }
        let a = sweep::design(&x, &sweep::lines(cpr[j]));
        let y = leg.iter().zip(&x).map(|(&i, x)| log.q_r[i][j] - x);
        let coef = lstsq(&a, &DVector::from_iterator(x.len(), y))?;
        powers.push(coef.iter().skip(4).map(|c| c * c).sum::<f64>());
    }
    if !powers.is_empty() {
        out[j] = (powers.iter().sum::<f64>() / powers.len() as f64).sqrt();
    }
    Ok(out)
}

/// The port of `yield_offset` and `yield_mm`: the largest `|offset|` per joint over the
/// tracked rows of `s`, rad, and the largest tip shift of FK(q_r) against FK(q_r - offset), mm.
fn yield_read(log: &RunLog, s: &Segment, tip: &Tip) -> Read {
    let rows = tracked(log, s);
    if rows.is_empty() {
        return none();
    }
    let (q_r, offset) = (pick(&log.q_r, &rows), pick(&log.offset, &rows));
    let q_d: Vec<JointRow> = q_r
        .iter()
        .zip(&offset)
        .map(|(r, o)| std::array::from_fn(|j| r[j] - o[j]))
        .collect();
    let shift = tip.points(&q_r) - tip.points(&q_d);
    let dist = shift
        .row_iter()
        .map(|d| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
    (per_col(&mat(&offset), max_abs), 1e3 * max(dist))
}

/// The port of `drag_resistance`: the largest `|r|` per joint over the tracked rows of `s`, N m.
fn drag_resistance(log: &RunLog, s: &Segment) -> Vec<f64> {
    let rows = tracked(log, s);
    if rows.is_empty() {
        return vec![f64::NAN; ARM_DOF];
    }
    per_col(&mat(&pick(&log.r, &rows)), max_abs)
}

/// The port of `read`'s loop over the windows of `log`, the `li`-th run of the set. A stop with
/// a gap past `MAX_GAP_S` reads null.
fn entries(log: &RunLog, li: usize, tip: &Tip, cpr: &[f64; ARM_DOF]) -> Result<Vec<Entry>, String> {
    let mut out = Vec::new();
    for w in windows(log) {
        let (s, stats) = (&w.seg, window_stats(log, &w.seg));
        let mut reads = BTreeMap::new();
        let gap_excluded = s.kind == "stop" && stats.max_gap_s > MAX_GAP_S;
        match s.kind.as_str() {
            "traj" => {
                reads.insert("tracking_rms", tracking_rms(log, s, tip));
                if s.label.starts_with(SLOW_PREFIX) {
                    reads.insert("slow_pulse", (slow_pulse(log, s, cpr)?, f64::NAN));
                }
            }
            "stop" if gap_excluded => {
                reads.insert("stop_sway", none());
            }
            "stop" => {
                reads.insert("stop_sway", stop_sway(log, s, tip)?);
            }
            "hold" => {
                reads.insert("hold_jitter", hold_jitter(log, s, tip));
                reads.insert("hold_drift", hold_drift(log, s, tip));
            }
            _ => {}
        }
        reads.insert("yield_mm", yield_read(log, s, tip));
        reads.insert("drag_resistance", (drag_resistance(log, s), f64::NAN));
        out.push(Entry {
            log: li,
            w,
            stats,
            gap_excluded,
            reads,
        });
    }
    Ok(out)
}

/// The port of `_pool` on the rows `vals` (NaN is a null), each with its weight, the tracked
/// rows of its segment.
fn pool(name: &str, vals: &[(Vec<f64>, f64)]) -> Vec<f64> {
    let total: f64 = vals.iter().map(|v| v.1).sum();
    (0..vals[0].0.len())
        .map(|j| {
            let col = vals.iter().map(|(v, w)| (v[j], *w));
            match name {
                "tracking_rms" => {
                    let sum: f64 = col.map(|(x, w)| w * (x * x)).filter(|x| !x.is_nan()).sum();
                    (sum / total).sqrt()
                }
                "slow_pulse" | "hold_drift" | "yield_free_mm" | "yield_push_mm" | "drag_free"
                | "drag_push" => col.fold(f64::NAN, |m, (x, _)| m.max(x)),
                _ => mean(&col.map(|c| c.0).filter(|x| !x.is_nan()).collect::<Vec<_>>()),
            }
        })
        .collect()
}

/// `_num`: a finite number, else null.
fn num(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

/// `_vec`: null when no value is finite, else the values with null for each other one.
fn vec_json(v: &[f64]) -> Value {
    if v.iter().any(|x| x.is_finite()) {
        Value::Array(v.iter().map(|&x| num(x)).collect())
    } else {
        Value::Null
    }
}

/// The port of `_pool_metrics`: every metric pooled over `entries` (`POOLING`), and
/// `free_residual_rms` over the free rows of `logs`. A segment's read takes part when the read
/// wrote a value, as the lab pools the values it wrote.
fn pool_metrics(entries: &[Entry], logs: &[RunLog]) -> Map<String, Value> {
    let mut metrics = Map::new();
    for (name, _, _) in UNITS {
        let (mut joints, mut tip, mut count, mut excluded) = (Value::Null, Value::Null, 0, 0);
        if let Some(&(_, read, kinds)) = POOLED_FROM.iter().find(|p| p.0 == name) {
            let inside: Vec<&Entry> = entries
                .iter()
                .filter(|e| kinds.contains(&e.w.seg.kind.as_str()))
                .collect();
            excluded = inside.iter().filter(|e| e.gap_excluded).count();
            for is_tip in [false, true] {
                let vals: Vec<(Vec<f64>, f64)> = inside
                    .iter()
                    .filter_map(|e| {
                        let (j, t) = e.reads.get(read)?;
                        let v = if is_tip { vec![*t] } else { j.clone() };
                        let v: Vec<f64> = v
                            .iter()
                            .map(|&x| if x.is_finite() { x } else { f64::NAN })
                            .collect();
                        let w = e.stats.tracked_rows as f64;
                        v.iter().any(|x| !x.is_nan()).then_some((v, w))
                    })
                    .collect();
                if vals.is_empty() {
                    continue;
                }
                let agg = pool(name, &vals);
                if is_tip {
                    tip = num(agg[0]);
                } else {
                    joints = vec_json(&agg);
                }
                count = count.max(vals.len());
            }
        } else {
            let mut rows = Vec::new();
            for log in logs {
                let free = free_mask(log);
                rows.extend(log.r.iter().zip(free).filter(|(_, f)| *f).map(|(r, _)| *r));
            }
            if !rows.is_empty() {
                joints = vec_json(&per_col(&mat(&rows), rms));
            }
            count = rows.len();
        }
        metrics.insert(
            name.into(),
            json!({"joints": joints, "tip": tip, "count": count, "excluded": excluded}),
        );
    }
    metrics
}

/// One entry of `segments`, as `read` writes it.
fn entry_json(e: &Entry) -> Value {
    let reads: Map<String, Value> = e
        .reads
        .iter()
        .map(|(name, (j, t))| {
            (
                name.to_string(),
                json!({"joints": vec_json(j), "tip": num(*t)}),
            )
        })
        .collect();
    let s = &e.w.seg;
    json!({
        "index": e.w.index, "kind": s.kind, "label": s.label, "start_t": s.start_t,
        "end_t": s.end_t, "rows": e.stats.rows, "tracked_rows": e.stats.tracked_rows,
        "missing_ticks": e.stats.missing_ticks, "max_gap_s": e.stats.max_gap_s,
        "gap_excluded": e.gap_excluded, "log": e.log, "reads": reads,
    })
}

/// The `log.attrs` that `real/daemon_log.convert` writes for a run and that a run gives.
fn log_meta(log: &RunLog) -> Value {
    let h = &log.header;
    let get = |k: &str| h.get(k).filter(|v| !v.is_null());
    let text = |v: Option<&Value>| v.map_or_else(String::new, runlog::text);
    let profile = get("profile").cloned().unwrap_or_else(|| json!({}));
    let provenance = get("dynamics_provenance")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let rate = profile["control_rate_hz"].as_f64().unwrap_or(200.0);
    let modes: Vec<Value> = log
        .modes
        .iter()
        .map(|(mode, t)| json!({"mode": mode, "t": t}))
        .collect();
    json!({
        "source": "daemon",
        "plan_path": log.plan,
        "interface": text(h.get("interface")),
        "controller": "tracking",
        "tracking_params": get("params").cloned().unwrap_or_else(|| json!({})),
        "dynamics": text(provenance.get("source")),
        "dynamics_provenance": provenance,
        "profile": profile,
        "dynamics_path": text(h.get("dynamics_path")),
        "residual": text(get("residual_path")),
        "rt": h["rt"].as_bool().unwrap_or(false),
        "control_hz": 1.0 / (1.0 / rate),
        "sdk_revision": format!(
            "maker-arm-cli {} digest {}",
            text(h.get("maker_arm_cli")),
            text(h.get("digest"))
        ),
        "clock": "unix",
        "clock_spread_s": log.clock_spread,
        "modes": modes,
        "cut": log.cut,
    })
}

/// The port of `read_many`, and of `read`, which is it on one run: every metric pooled over the
/// segments of all of `logs`. Each segment carries `log`, the index of its run; `log_meta` and
/// `unix_offset_s` are lists, one per run.
fn read(logs: &[RunLog], tip: &Tip) -> Result<Value, String> {
    let cpr = sweep::cycles_per_turn(logs)?;
    let mut all = Vec::new();
    for (li, log) in logs.iter().enumerate() {
        all.extend(entries(log, li, tip, &cpr)?);
    }
    let units: Map<String, Value> = UNITS
        .iter()
        .map(|(n, j, t)| (n.to_string(), json!({"joints": j, "tip": t})))
        .collect();
    let pooling: Map<String, Value> = POOLING
        .iter()
        .map(|(n, p)| (n.to_string(), json!(p)))
        .collect();
    Ok(json!({
        "schema": SCHEMA,
        "units": units,
        "pooling": pooling,
        "limits": {
            "max_gap_s": MAX_GAP_S,
            "flex_tag_var_floor_mm2": FLEX_TAG_VAR_FLOOR_MM2,
            "stop_window_s": STOP_WINDOW_S,
            "settle_s": SETTLE_S,
            "drift_window_s": DRIFT_WINDOW_S,
        },
        "metrics": pool_metrics(&all, logs),
        "segments": all.iter().map(entry_json).collect::<Vec<_>>(),
        "joint_names": ARM_JOINT_NAMES,
        "log_meta": logs.iter().map(log_meta).collect::<Vec<_>>(),
        "unix_offset_s": logs.iter().map(|l| l.unix_offset).collect::<Vec<_>>(),
    }))
}

/// The `--tip-offset` text "x,y,z": three finite numbers, m.
pub fn parse_offset(text: &str) -> Result<Vec3, String> {
    let v: Option<Vec<f64>> = text.split(',').map(|s| s.trim().parse().ok()).collect();
    match v.map(<Vec3>::try_from) {
        Some(Ok(v)) if v.iter().all(|x| x.is_finite()) => Ok(v),
        _ => Err(format!(
            "--tip-offset: {text:?} is not three numbers \"x,y,z\""
        )),
    }
}

/// The port of `real_motion_read.run` for the motor side. The output is never overwritten.
/// Returns the summary `{out, metrics: {name: {joints, tip}}}` that the command prints.
pub fn run(o: &Options) -> Result<Value, String> {
    if o.out.exists() {
        return Err(format!(
            "{} exists; a read is never overwritten",
            o.out.display()
        ));
    }
    let tip = Tip {
        chain: export::grasp_chain(&o.urdf)?,
        offset: o.tip_offset,
    };
    let logs = o
        .logs
        .iter()
        .map(|p| runlog::read(p))
        .collect::<Result<Vec<_>, _>>()?;
    let mut body = read(&logs, &tip)?;
    let names: Vec<String> = o.logs.iter().map(|p| p.display().to_string()).collect();
    body["log"] = json!(names);
    body["tip_offset"] = json!(o.tip_offset);
    body["maker_arm_cli"] = json!(env!("CARGO_PKG_VERSION"));
    write_new(&o.out, &body)?;
    let metrics: Map<String, Value> = body["metrics"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, v)| (k.clone(), json!({"joints": v["joints"], "tip": v["tip"]})))
        .collect();
    Ok(json!({"out": o.out.display().to_string(), "metrics": metrics}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, TAU};
    use std::path::Path;

    const DT: f64 = 0.005;
    /// A pose clear of every joint stop.
    const POSE: JointRow = [0.0, -0.6, 1.2, 0.0, 0.8, 0.0];
    /// The lab's `PICK_OFFSET_MEASURED`, m in the `grasp_center` frame.
    const PICK: Vec3 = [0.0, 0.0, -0.0321];
    /// `RIPPLE_CPR` of the arm.
    const CPR: [f64; ARM_DOF] = [140.0, 108.5, 108.5, 140.0, 140.0, 140.0];
    const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");

    fn tip() -> Tip {
        let chain = export::grasp_chain(Path::new(&format!("{FIX}maker_arm_sdk.urdf"))).unwrap();
        Tip {
            chain,
            offset: PICK,
        }
    }

    /// `real.arm.pick_point`: the tip at one pose.
    fn pick_point(tip: &Tip, q: &JointRow) -> Vec3 {
        let p = tip.points(&[*q]);
        [p[(0, 0)], p[(0, 1)], p[(0, 2)]]
    }

    fn dist_mm(a: Vec3, b: Vec3) -> f64 {
        1e3 * (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
    }

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs()
    }

    /// A run of `q` at `t`, one tick per row, that tracks itself: `q_r = q`, `r = 0`,
    /// `offset = 0`, `gate = 1`. The header names the arm's motors.
    fn run(t: &[f64], q: &[JointRow]) -> RunLog {
        let models = ["RS00", "RS02", "RS02", "RS00", "RS00", "RS00", "RS00"];
        let joints: Vec<Value> = models.iter().map(|m| json!({"model": m})).collect();
        let mut log = RunLog {
            header: json!({"profile": {"joints": joints}}),
            ..RunLog::default()
        };
        for (i, (&t, q)) in t.iter().zip(q).enumerate() {
            log.t.push(t);
            log.tick.push(i as i64);
            log.clamped.push(false);
            log.q.push([q[0], q[1], q[2], q[3], q[4], q[5], 0.0]);
            log.joined.push(true);
            log.gate.push(1.0);
            log.q_r.push(*q);
            log.r.push([0.0; ARM_DOF]);
            log.offset.push([0.0; ARM_DOF]);
        }
        log
    }

    /// `duration` s at `POSE`.
    fn still(duration: f64) -> (Vec<f64>, Vec<JointRow>) {
        let n = (duration / DT).round() as usize;
        ((0..n).map(|i| i as f64 * DT).collect(), vec![POSE; n])
    }

    fn seg(kind: &str, start_t: f64, end_t: f64, label: &str) -> Segment {
        Segment {
            start_t,
            end_t,
            kind: kind.into(),
            label: label.into(),
        }
    }

    fn stop_of(log: &RunLog) -> Segment {
        let w = windows(log).into_iter().find(|w| w.seg.kind == "stop");
        w.unwrap().seg
    }

    #[test]
    fn a_transport_is_followed_by_its_stop_window_and_an_approach_is_not() {
        let (t, q) = still(6.0);
        let mut log = run(&t, &q);
        log.segments = vec![
            seg("approach", 0.0, 1.0, "a.npz"),
            seg("traj", 1.0, 2.0, "a.npz"),
            seg("hold", 2.0, 4.0, ""),
            seg("traj", 4.0, 4.2, "b.npz"),
            seg("approach", 4.3, 5.0, "c.npz"),
            seg("prompt", 4.5, 4.8, "push"),
        ];
        let w = windows(&log);
        let got: Vec<(&str, f64, f64, usize)> = w
            .iter()
            .map(|w| (w.seg.kind.as_str(), w.seg.start_t, w.seg.end_t, w.index))
            .collect();
        assert_eq!(
            got,
            [
                ("traj", 1.0, 2.0, 1),
                ("hold", 2.0, 4.0, 2),
                ("stop", 2.0, 2.5, 1),
                ("traj", 4.0, 4.2, 3),
                ("stop", 4.2, 4.3, 3), // cut where the next walk starts
                ("prompt", 4.5, 4.8, 5),
            ]
        );
    }

    /// A transport on joint 2 that ends at t = 1 s in a sway of 3.5 Hz and damping 0.4, scaled
    /// to a trend-free peak to peak of `2 amp` over the stop window, on a sag of 3 mrad/s.
    fn sway_run(amp: f64) -> RunLog {
        let (t, mut q) = still(3.0);
        let (w, zeta) = (TAU * 3.5, 0.4);
        let sway = |s: f64| (-zeta * w * s).exp() * (w * (1.0 - zeta * zeta).sqrt() * s).cos();
        let inside: Vec<f64> = t
            .iter()
            .map(|t| t - 1.0)
            .filter(|s| (0.0..STOP_WINDOW_S).contains(s))
            .map(sway)
            .collect();
        let scale = 2.0 * amp / p2p(&inside);
        let moving = t.iter().filter(|&&t| t < 1.0).count();
        for (i, (&t, q)) in t.iter().zip(&mut q).enumerate() {
            q[1] += if t >= 1.0 {
                scale * sway(t - 1.0) + 0.003 * (t - 1.0)
            } else {
                -0.2 + 0.2 * i as f64 / (moving - 1) as f64
            };
        }
        let mut log = run(&t, &q);
        log.segments = vec![seg("traj", 0.0, 1.0, "x.npz")];
        log
    }

    #[test]
    fn a_decaying_sway_reads_its_peak_to_peak_and_its_tip_through_fk() {
        let (log, tip) = (sway_run(0.002), tip());
        let (sway, at_tip) = stop_sway(&log, &stop_of(&log), &tip).unwrap();
        assert!(close(sway[1], 0.004, 0.1), "{sway:?}");
        assert!(
            [0, 2, 3, 4, 5].iter().all(|&j| sway[j].abs() < 1e-12),
            "{sway:?}"
        );
        // A sway of joint 2 alone moves the tip by about its lever arm times the sway.
        let (mut up, mut down) = (POSE, POSE);
        up[1] += 1e-6;
        down[1] -= 1e-6;
        let lever = dist_mm(pick_point(&tip, &up), pick_point(&tip, &down)) / 2e-6;
        assert!(close(at_tip, lever * sway[1], 0.05), "{at_tip} {lever}");
    }

    #[test]
    fn tracking_rms_reads_the_reference_less_the_measurement_on_the_tracked_rows() {
        let (t, q) = still(2.0);
        let mut log = run(&t, &q);
        for r in &mut log.q_r {
            r[2] += 0.01;
        }
        // The row a fault hold lost: a join on the index would misread the rows after it.
        log.joined[300] = false;
        log.q_r[300] = [5.0; ARM_DOF];
        let tip = tip();
        let (rms, at_tip) = tracking_rms(&log, &seg("traj", 0.5, 1.9, "x"), &tip);
        let want = [0.0, 0.0, 0.01, 0.0, 0.0, 0.0];
        assert!(
            rms.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12),
            "{rms:?}"
        );
        let mut q_r = POSE;
        q_r[2] += 0.01;
        let shift = dist_mm(pick_point(&tip, &q_r), pick_point(&tip, &POSE));
        assert!(close(at_tip, shift, 1e-6), "{at_tip} {shift}");
    }

    #[test]
    fn hold_jitter_skips_the_settle() {
        let (t, mut q) = still(4.0);
        for (&t, q) in t.iter().zip(&mut q) {
            // 21 periods of a sine of RMS 1e-4 rad after the settle, and a swing in it.
            q[3] += 1e-4 * 2f64.sqrt() * (TAU * 7.0 * t).sin();
            if t < 1.0 {
                q[3] += 0.05 * (20.0 * t).cos();
            }
        }
        let (log, tip) = (run(&t, &q), tip());
        let (jitter, _) = hold_jitter(&log, &seg("hold", 0.0, 4.0, ""), &tip);
        assert!(close(jitter[3], 1e-4, 0.1), "{jitter:?}");
        assert!([0, 1, 2, 4, 5].iter().all(|&j| jitter[j].abs() < 1e-12));
        let (short, at_tip) = hold_jitter(&log, &seg("hold", 0.0, 0.8, ""), &tip);
        assert!(short.iter().all(|x| x.is_nan()) && at_tip.is_nan());
    }

    #[test]
    fn the_free_residual_leaves_out_the_gated_and_the_prompted_rows() {
        let (t, q) = still(3.0);
        let mut log = run(&t, &q);
        for (i, &t) in t.iter().enumerate() {
            let r = if t < 0.5 {
                log.gate[i] = 0.0;
                9.0
            } else if (2.0..=2.5).contains(&t) {
                7.0
            } else {
                0.3
            };
            log.r[i] = [r; ARM_DOF];
        }
        log.segments = vec![seg("prompt", 2.0, 2.5, "p")];
        let body = read(&[log], &tip()).unwrap();
        let m = &body["metrics"]["free_residual_rms"];
        let joints = m["joints"].as_array().unwrap();
        assert!(
            joints
                .iter()
                .all(|v| (v.as_f64().unwrap() - 0.3).abs() < 1e-12),
            "{m}"
        );
    }

    #[test]
    fn free_motion_yields_zero_and_a_push_yields_its_offset() {
        let (t, q) = still(3.0);
        let mut log = run(&t, &q);
        for (i, &t) in t.iter().enumerate() {
            if (1.5..2.5).contains(&t) {
                let s = (PI * (t - 1.5)).sin();
                log.offset[i][1] = 0.02 * s;
                log.r[i][1] = -1.5 * s;
            }
        }
        let tip = tip();
        let (free, push) = (
            seg("hold", 0.0, 1.5, "free"),
            seg("prompt", 1.5, 3.0, "push"),
        );
        assert!(yield_read(&log, &free, &tip).1.abs() < 1e-9);
        let mut q_d = POSE;
        q_d[1] -= 0.02;
        let want = dist_mm(pick_point(&tip, &POSE), pick_point(&tip, &q_d));
        assert!(close(yield_read(&log, &push, &tip).1, want, 1e-3));
        assert!(drag_resistance(&log, &free).iter().all(|&x| x == 0.0));
        assert!(close(drag_resistance(&log, &push)[1], 1.5, 1e-3));
    }

    /// Two transports, each ending in a stop: the first sways 0.01 rad on joint 2, the second
    /// barely moves. The rows `lost` are ticks the rings dropped.
    fn two_stops(lost: &[usize]) -> RunLog {
        let (t, mut q) = still(4.0);
        let w = TAU * 3.5;
        for (&t, q) in t.iter().zip(&mut q) {
            for (end, amp) in [(1.0, 0.01), (3.0, 1e-5)] {
                let s = t - end;
                if (0.0..0.6).contains(&s) {
                    q[1] += amp * (-0.4 * w * s).exp() * (w * s).cos();
                }
            }
        }
        let keep: Vec<usize> = (0..t.len()).filter(|i| !lost.contains(i)).collect();
        let kept_t: Vec<f64> = keep.iter().map(|&i| t[i]).collect();
        let mut log = run(&kept_t, &pick(&q, &keep));
        log.tick = keep.iter().map(|&i| i as i64).collect();
        log.segments = vec![seg("traj", 0.0, 1.0, "a"), seg("traj", 2.0, 3.0, "b")];
        log
    }

    #[test]
    fn a_stop_with_a_gap_reads_null_and_is_counted() {
        let lost: Vec<usize> = (240..250).collect(); // 50 ms the rings dropped
        let body = read(&[two_stops(&lost)], &tip()).unwrap();
        let segs = body["segments"].as_array().unwrap();
        let stops: Vec<&Value> = segs.iter().filter(|s| s["kind"] == "stop").collect();
        let (gapped, clean) = (stops[0], stops[1]);
        assert_eq!(gapped["missing_ticks"], 10);
        assert!(gapped["max_gap_s"].as_f64().unwrap() > MAX_GAP_S);
        assert_eq!(gapped["gap_excluded"], true);
        assert_eq!(
            gapped["reads"]["stop_sway"],
            json!({"joints": null, "tip": null})
        );
        assert_eq!(clean["missing_ticks"], 0);
        assert_eq!(clean["gap_excluded"], false);
        let m = &body["metrics"]["stop_sway"];
        assert_eq!((&m["count"], &m["excluded"]), (&json!(1), &json!(1)));
        let traj = &segs[0];
        assert_eq!(
            (&traj["rows"], &traj["tracked_rows"]),
            (&json!(200), &json!(200))
        );
        assert!(traj["max_gap_s"].as_f64().unwrap() < 0.01);
    }

    #[test]
    fn a_yield_during_a_transport_reads_free_not_push() {
        let (t, q) = still(4.0);
        let mut log = run(&t, &q);
        for (i, &t) in t.iter().enumerate() {
            if (0.5..1.0).contains(&t) {
                log.offset[i][2] = 0.01; // the admittance yields in free motion
            }
        }
        log.segments = vec![seg("traj", 0.0, 1.5, "a"), seg("prompt", 2.0, 4.0, "push")];
        let tip = tip();
        let body = read(&[log], &tip).unwrap();
        let m = &body["metrics"];
        let mut q_d = POSE;
        q_d[2] -= 0.01;
        let want = dist_mm(pick_point(&tip, &POSE), pick_point(&tip, &q_d));
        assert!(close(
            m["yield_free_mm"]["tip"].as_f64().unwrap(),
            want,
            1e-3
        ));
        assert!(close(
            m["yield_free_mm"]["joints"][2].as_f64().unwrap(),
            0.01,
            1e-12
        ));
        assert!(m["yield_push_mm"]["tip"].as_f64().unwrap().abs() < 1e-9);
        assert_eq!(m["drag_push"]["count"], 1);
    }

    #[test]
    fn hold_drift_reads_the_creep_from_the_first_to_the_last_second() {
        let (t, mut q) = still(6.0);
        for (&t, q) in t.iter().zip(&mut q) {
            q[2] += 0.0005 * t; // 2 mrad from the window at 1-2 s to the one at 5-6 s
            if t < 1.0 {
                q[4] += 0.05; // the settle moves a joint, the read skips it
            }
            q[0] += 1e-5 * (TAU * 13.0 * t).sin();
        }
        let (log, tip) = (run(&t, &q), tip());
        let (drift, at_tip) = hold_drift(&log, &seg("hold", 0.0, 6.0, ""), &tip);
        assert!(close(drift[2], 0.002, 1e-3), "{drift:?}");
        assert!(drift[0] < 1e-5 && [1, 3, 4, 5].iter().all(|&j| drift[j].abs() < 1e-12));
        let at = |d: f64| {
            let mut q = POSE;
            q[2] += d;
            pick_point(&tip, &q)
        };
        assert!(close(at_tip, dist_mm(at(0.00275), at(0.00075)), 0.02));
        // A hold too short for two windows after its settle reads nothing.
        let (short, at_tip) = hold_drift(&log, &seg("hold", 0.0, 2.9, ""), &tip);
        assert!(short.iter().all(|x| x.is_nan()) && at_tip.is_nan());
    }

    #[test]
    fn the_read_pools_the_hold_drift_as_the_largest() {
        let (t, mut q) = still(10.0);
        for (&t, q) in t.iter().zip(&mut q) {
            if t >= 5.0 {
                q[1] += 0.0002 * (t - 5.0); // the second hold creeps 0.6 mrad
            }
        }
        let mut log = run(&t, &q);
        log.segments = vec![seg("hold", 0.0, 5.0, ""), seg("hold", 5.0, 10.0, "")];
        let body = read(&[log], &tip()).unwrap();
        assert_eq!(body["schema"], SCHEMA);
        let drift = &body["metrics"]["hold_drift"];
        assert_eq!(drift["count"], 2);
        assert!(close(drift["joints"][1].as_f64().unwrap(), 0.0006, 1e-3));
        assert!(drift["tip"].as_f64().unwrap() > 0.0);
        assert_eq!(
            body["units"]["hold_drift"],
            json!({"joints": "rad", "tip": "mm"})
        );
        assert!(body["pooling"]["hold_drift"]
            .as_str()
            .unwrap()
            .contains("max"));
    }

    /// Times from `start` and a reference that sweeps `joint` 0 -> +amp -> -amp -> 0 at
    /// `speed` from `POSE`, with cosine ramps of the velocity.
    fn sweep(joint: usize, speed: f64, amp: f64, start: f64) -> (Vec<f64>, Vec<JointRow>) {
        let n_r = (0.25 / DT).round() as usize;
        let up: Vec<f64> = (0..n_r)
            .map(|k| 0.5 - 0.5 * (PI * (k as f64 + 0.5) / n_r as f64).cos())
            .collect();
        let mut v = Vec::new();
        for (sign, dist) in [(1.0, amp), (-1.0, 2.0 * amp), (1.0, amp)] {
            let n_c = ((dist / speed - 0.25) / DT).round() as usize;
            let mut leg = up.clone();
            leg.resize(n_r + n_c, 1.0);
            leg.extend(up.iter().rev());
            v.extend(leg.iter().map(|u| sign * speed * u));
        }
        let mut x = 0.0;
        let q_r = v
            .iter()
            .map(|v| {
                x += v;
                let mut q = POSE;
                q[joint] += x * DT;
                q
            })
            .collect();
        ((0..v.len()).map(|i| start + i as f64 * DT).collect(), q_r)
    }

    /// The measured angles: `q_r` less a lag of 4 mrad along the motion and less `lines`
    /// (cycles per turn, amplitude, phase), a ripple fixed in the measured angle.
    fn rippled(q_r: &[JointRow], joint: usize, lines: &[(f64, f64, f64)]) -> Vec<JointRow> {
        let n = q_r.len();
        let y = |i: usize| q_r[i][joint];
        let sign = |d: f64| f64::from(i8::from(d > 0.0) - i8::from(d < 0.0));
        let lag: Vec<f64> = (0..n)
            .map(|i| 0.004 * sign(y((i + 1).min(n - 1)) - y(i.saturating_sub(1))))
            .collect();
        let mut q = q_r.to_vec();
        for _ in 0..60 {
            // q = q_r - lag - ripple(q), by fixed point
            for (i, q) in q.iter_mut().enumerate() {
                let x = q[joint];
                let ripple: f64 = lines.iter().map(|(n, a, ph)| a * (n * x + ph).sin()).sum();
                q[joint] = y(i) - lag[i] - ripple;
            }
        }
        q
    }

    #[test]
    fn slow_pulse_reads_the_ripple_lines_in_the_angle_at_any_speed() {
        // The selftest of the metric: a ripple of known size at two lines of joint 2 reads as
        // their root sum square, whatever the speed and the lag.
        let lines = [(108.5, 0.002, 0.4), (186.0, 0.001, -1.1)];
        let read_at = |t: &[f64], q_r: &[JointRow], q: &[JointRow]| {
            let mut log = run(t, q);
            log.q_r = q_r.to_vec();
            let s = seg("traj", t[0], t[t.len() - 1] + DT, "slow_j2.npz");
            slow_pulse(&log, &s, &CPR).unwrap()
        };
        for speed in [0.05, 0.25] {
            let (t, q_r) = sweep(1, speed, 0.2, 0.0);
            let pulse = read_at(&t, &q_r, &rippled(&q_r, 1, &lines));
            assert!(
                close(pulse[1], 0.002f64.hypot(0.001), 0.02),
                "{speed}: {pulse:?}"
            );
            assert!([0, 2, 3, 4, 5].iter().all(|&j| pulse[j].is_nan()));
            // No ripple reads about zero: the lag and the sweep itself are not a pulse.
            assert!(read_at(&t, &q_r, &rippled(&q_r, 1, &[]))[1] < 2e-5);
        }
        // A sweep under three periods of the first line reads nothing.
        let (t, q_r) = sweep(1, 0.05, 0.04, 0.0);
        let pulse = read_at(&t, &q_r, &rippled(&q_r, 1, &lines));
        assert!(pulse.iter().all(|x| x.is_nan()));
    }

    #[test]
    fn the_read_pools_slow_pulse_as_the_largest_over_the_sweeps() {
        // Only a `slow_` transport is a sweep, and each sweep reads its own joint.
        let (mut t, mut q_r, mut q, mut segs) = (vec![], vec![], vec![], vec![]);
        for (label, joint, amp) in [
            ("slow_j2_v015.npz", 1, 0.001),
            ("slow_j2_v025.npz", 1, 0.003),
            ("slow_j1_v015.npz", 0, 0.002),
            ("exc_00.npz", 2, 0.004),
        ] {
            let speed = if label.contains("v015") { 0.15 } else { 0.25 };
            let start = t.last().map_or(0.0, |t| t + DT);
            let (tt, rr) = sweep(joint, speed, 0.2, start);
            q.extend(rippled(&rr, joint, &[(CPR[joint], amp, 0.0)]));
            segs.push(seg("traj", tt[0], tt[tt.len() - 1] + DT, label));
            t.extend(tt);
            q_r.extend(rr);
        }
        let mut log = run(&t, &q);
        log.q_r = q_r;
        log.segments = segs;
        let body = read(&[log], &tip()).unwrap();
        let pulse = &body["metrics"]["slow_pulse"];
        assert_eq!((&pulse["count"], &pulse["tip"]), (&json!(3), &Value::Null));
        assert!(
            close(pulse["joints"][0].as_f64().unwrap(), 0.002, 0.03),
            "{pulse}"
        );
        assert!(
            close(pulse["joints"][1].as_f64().unwrap(), 0.003, 0.03),
            "{pulse}"
        );
        assert!((2..ARM_DOF).all(|j| pulse["joints"][j].is_null()));
        assert_eq!(
            body["units"]["slow_pulse"],
            json!({"joints": "rad", "tip": null})
        );
        let reads = |label: &str| {
            let segs = body["segments"].as_array().unwrap();
            let s = segs
                .iter()
                .find(|s| s["kind"] == "traj" && s["label"] == label);
            s.unwrap()["reads"].clone()
        };
        assert!(reads("exc_00.npz").get("slow_pulse").is_none());
        assert!(reads("slow_j1_v015.npz").get("slow_pulse").is_some());
    }

    #[test]
    fn several_runs_pool_as_one_set() {
        // Run A and run B of a fixed set: each metric pools the segments of both.
        let (t, mut q) = still(8.0);
        for (&t, q) in t.iter().zip(&mut q) {
            if t >= 4.0 {
                q[1] += 0.0002 * (t - 4.0);
            }
        }
        let mut a = run(&t, &q);
        a.r.fill([0.3; ARM_DOF]);
        a.segments = vec![seg("hold", 0.0, 4.0, ""), seg("hold", 4.0, 8.0, "")];
        let (t2, q_r) = sweep(1, 0.15, 0.2, 0.0);
        let mut b = run(&t2, &rippled(&q_r, 1, &[(108.5, 0.002, 0.0)]));
        b.q_r = q_r;
        b.r.fill([0.1; ARM_DOF]);
        b.segments = vec![seg("traj", t2[0], t2[t2.len() - 1] + DT, "slow_j2.npz")];
        let tip = tip();
        let one = read(std::slice::from_ref(&a), &tip).unwrap();
        let other = read(std::slice::from_ref(&b), &tip).unwrap();
        let both = read(&[a, b], &tip).unwrap();
        let m = &both["metrics"];
        assert_eq!(m["hold_drift"], one["metrics"]["hold_drift"]);
        assert_eq!(m["slow_pulse"], other["metrics"]["slow_pulse"]);
        assert_eq!(
            (&m["hold_jitter"]["count"], &m["slow_pulse"]["count"]),
            (&json!(2), &json!(1))
        );
        // The free residual is the RMS over the free rows of both runs.
        let (n1, n2) = (t.len() as f64, t2.len() as f64);
        let want = ((n1 * 0.3 * 0.3 + n2 * 0.1 * 0.1) / (n1 + n2)).sqrt();
        let free = m["free_residual_rms"]["joints"].as_array().unwrap();
        assert!(free.iter().all(|v| close(v.as_f64().unwrap(), want, 1e-12)));
        assert_eq!(m["free_residual_rms"]["count"], t.len() + t2.len());
        let segs = both["segments"].as_array().unwrap();
        let logs: Vec<u64> = segs.iter().map(|s| s["log"].as_u64().unwrap()).collect();
        assert_eq!(logs, [0, 0, 1, 1]);
        assert_eq!(both["log_meta"].as_array().unwrap().len(), 2);
        assert_eq!(both["unix_offset_s"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn a_run_with_no_tracking_rows_reads_null_where_a_read_needs_them() {
        let (t, q) = still(4.0);
        let mut log = run(&t, &q);
        log.joined.fill(false);
        log.gate.fill(f64::NAN);
        for col in [&mut log.q_r, &mut log.r, &mut log.offset] {
            col.fill([f64::NAN; ARM_DOF]);
        }
        log.segments = vec![
            seg("traj", 0.0, 1.0, "slow_j2.npz"),
            seg("hold", 1.5, 3.0, ""),
        ];
        let body = read(&[log], &tip()).unwrap();
        let m = &body["metrics"];
        for name in [
            "tracking_rms",
            "free_residual_rms",
            "slow_pulse",
            "yield_free_mm",
            "drag_free",
        ] {
            assert_eq!(m[name]["joints"], Value::Null, "{name}");
            assert_eq!(m[name]["tip"], Value::Null, "{name}");
            assert_eq!(m[name]["count"], 0, "{name}");
        }
        // The reads of q need no tracking row; a hold too short for the drift reads null.
        assert_eq!(m["stop_sway"]["count"], 1);
        assert_eq!(m["hold_jitter"]["count"], 1);
        assert_eq!(
            m["hold_drift"],
            json!({"joints": null, "tip": null, "count": 0, "excluded": 0})
        );
        let traj = &body["segments"][0];
        assert_eq!(traj["tracked_rows"], 0);
        assert_eq!(
            traj["reads"]["tracking_rms"],
            json!({"joints": null, "tip": null})
        );
        // `_vec` and `_num`: null for no finite value, and for each one inside a list.
        assert_eq!(
            vec_json(&[1.0, f64::NAN, f64::INFINITY]),
            json!([1.0, null, null])
        );
        assert_eq!(vec_json(&[f64::NAN; 2]), Value::Null);
        assert_eq!((num(f64::NAN), num(2.5)), (Value::Null, json!(2.5)));
    }

    #[test]
    fn the_tip_offset_is_three_finite_numbers() {
        assert_eq!(parse_offset("0,0,-0.0321").unwrap(), PICK);
        for bad in ["0,0", "0,0,0,0", "0,x,0", "0,inf,0", ""] {
            assert!(parse_offset(bad).is_err(), "{bad}");
        }
    }

    fn golden() -> Value {
        let text = std::fs::read_to_string(format!("{FIX}motion_golden.json")).unwrap();
        serde_json::from_str(&text).unwrap()
    }

    /// Numbers, a null being NaN.
    fn nums(v: &Value) -> Vec<f64> {
        let v = v.as_array().unwrap();
        v.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()
    }

    fn rows(v: &Value) -> Vec<Vec<f64>> {
        v.as_array().unwrap().iter().map(nums).collect()
    }

    #[test]
    fn the_tip_point_is_the_labs() {
        let g = &golden()["tip"];
        assert_eq!(nums(&g["offset"]), PICK);
        let mut tip = tip();
        for (key, offset) in [("grasp_center", [0.0; 3]), ("point", PICK)] {
            tip.offset = offset;
            for (q, want) in rows(&g["q"]).iter().zip(rows(&g[key])) {
                let got = pick_point(&tip, &q[..].try_into().unwrap());
                let ok = got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-15);
                assert!(ok, "{key}: {got:?} {want:?}");
            }
        }
    }

    #[test]
    fn the_detrend_is_the_labs() {
        for case in golden()["detrend"].as_array().unwrap() {
            let (t, x, want) = (nums(&case["t"]), rows(&case["x"]), rows(&case["out"]));
            let got = detrend(&t, &DMatrix::from_fn(x.len(), 3, |r, c| x[r][c])).unwrap();
            for (r, row) in want.iter().enumerate() {
                for (c, w) in row.iter().enumerate() {
                    assert!((got[(r, c)] - w).abs() < 1e-15, "{r} {c}: {got} {w}");
                }
            }
        }
    }

    #[test]
    fn the_window_stats_are_the_labs() {
        let g = &golden()["window_stats"];
        let t = nums(&g["t"]);
        let mut log = run(&t, &vec![POSE; t.len()]);
        let list = |k: &str| g[k].as_array().unwrap().clone();
        log.tick = list("tick").iter().map(|v| v.as_i64().unwrap()).collect();
        log.joined = list("tracked")
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        for w in list("windows") {
            let s = seg(
                "stop",
                w["start_t"].as_f64().unwrap(),
                w["end_t"].as_f64().unwrap(),
                "",
            );
            let got = window_stats(&log, &s);
            assert_eq!(w["rows"], got.rows, "{w}");
            assert_eq!(w["tracked_rows"], got.tracked_rows, "{w}");
            assert_eq!(w["missing_ticks"], got.missing_ticks, "{w}");
            assert_eq!(w["max_gap_s"], got.max_gap_s, "{w}");
        }
    }

    #[test]
    fn the_pooling_is_the_labs() {
        let g = &golden()["pool"];
        let w = nums(&g["weights"]);
        let stack: Vec<(Vec<f64>, f64)> = rows(&g["stack"]).into_iter().zip(w.clone()).collect();
        let tips: Vec<(Vec<f64>, f64)> = nums(&g["tips"]).iter().map(|&x| vec![x]).zip(w).collect();
        let same = |a: f64, b: f64| (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-14 * b.abs();
        for (name, _, _) in UNITS {
            let (got, want) = (pool(name, &stack), nums(&g["joints"][name]));
            assert!(
                got.iter().zip(&want).all(|(a, b)| same(*a, *b)),
                "{name}: {got:?} {want:?}"
            );
            let want = g["tip"][name].as_f64().unwrap_or(f64::NAN);
            assert!(same(pool(name, &tips)[0], want), "{name}");
        }
    }
}
