//! `maker_arm::client::DaemonClient` against `serve --interface sim`: the stream follows a plan
//! without help from its caller, never asks for a step that the daemon refuses, and names the
//! reason when the daemon stops following.

// This file uses part of the helpers.
#[allow(dead_code)]
mod common;

use common::Daemon;
use maker_arm::client::{DaemonClient, MAX_SPEED};
use maker_arm::tracking::{Push, Row};
use maker_arm_cli::wire::Mode;
use std::time::{Duration, Instant};

const PROFILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/sim_profile.json"
);

fn sleep(s: f64) {
    std::thread::sleep(Duration::from_secs_f64(s));
}

fn start() -> (Daemon, DaemonClient) {
    let d = Daemon::start(&["--persist", "--profile", PROFILE]);
    let c = DaemonClient::connect(&d.socket, MAX_SPEED).unwrap();
    (d, c)
}

fn pose(c: &DaemonClient) -> Row {
    c.watch().unwrap().frame.q
}

/// One row due in `s` seconds.
fn due(c: &DaemonClient, s: f64, row: Row) -> Result<(), String> {
    c.push(Push::new(c.now().unwrap() + s, 1.0, vec![row]).unwrap())
}

#[test]
fn the_stream_follows_a_plan_and_keeps_its_last_row_while_the_caller_is_busy() {
    let (_d, c) = start();
    let home = pose(&c);
    let mut row = home;
    row[0] += 0.2;
    row[6] = 0.03;
    let e = due(&c, 0.4, row).unwrap_err();
    assert!(e.contains("activate first"), "{e}");
    c.activate().unwrap();
    due(&c, 0.4, row).unwrap();
    sleep(0.2);
    // Half way: the row is due at 0.4 s, not at once.
    let q = pose(&c)[0] - home[0];
    assert!((0.03..0.17).contains(&q), "{q}");
    sleep(0.8);
    let w = c.watch().unwrap();
    assert_eq!((w.frame.mode, w.following), (Mode::Following, true));
    assert_eq!((w.frame.refused, w.slowed, w.error), (0, 0, None));
    assert!(w.age < 0.2, "{}", w.age);
    assert!((w.frame.q[0] - row[0]).abs() < 0.01, "{}", w.frame.q[0]);
    assert!((w.frame.q[6] - 0.03).abs() < 0.002, "{}", w.frame.q[6]);
    // A plan that ran out starts again from where it stands.
    due(&c, 0.4, home).unwrap();
    sleep(0.2);
    let q = pose(&c)[0] - home[0];
    assert!((0.03..0.17).contains(&q), "{q}");
    c.deactivate().unwrap();
    let w = c.watch().unwrap();
    assert_eq!((w.frame.mode, w.following), (Mode::Holding, false));
    assert!(due(&c, 0.1, home).is_err());
    // The same client can take the arm again.
    c.activate().unwrap();
    due(&c, 0.3, home).unwrap();
}

#[test]
fn a_far_row_is_approached_at_the_speed_limit_and_never_refused() {
    let (_d, c) = start();
    c.activate().unwrap();
    let home = pose(&c);
    let mut row = home;
    row[0] += 1.0;
    let begin = Instant::now();
    due(&c, 0.005, row).unwrap();
    sleep(0.1);
    let (q, t) = (pose(&c)[0] - home[0], begin.elapsed().as_secs_f64());
    assert!(q < MAX_SPEED * t + 0.05, "{q} rad after {t} s");
    sleep(0.9);
    let w = c.watch().unwrap();
    assert!(w.slowed > 10, "{}", w.slowed);
    assert_eq!((w.frame.refused, w.error), (0, None));
    assert!((w.frame.q[0] - row[0]).abs() < 0.01, "{}", w.frame.q[0]);
}

#[test]
fn a_dead_daemon_ends_the_stream_with_the_reason() {
    let (d, c) = start();
    c.activate().unwrap();
    let home = pose(&c);
    drop(d);
    sleep(0.3);
    let e = c
        .push(Push::new(0.0, 1.0, vec![home]).unwrap())
        .unwrap_err();
    assert!(e.contains("daemon") || e.contains("socket"), "{e}");
    assert!(c.now().is_none());
    assert!(!c.watch().unwrap().following);
    let again = c.activate().unwrap_err();
    assert!(again.contains("connect again"), "{again}");
    let begin = Instant::now();
    drop(c);
    assert!(begin.elapsed() < Duration::from_secs(2));
}

#[test]
fn only_one_client_holds_the_command_slot_and_a_dropped_one_leaves_the_arm_held() {
    let (d, c) = start();
    let e = DaemonClient::connect(&d.socket, MAX_SPEED).err().unwrap();
    assert!(e.contains("another command client"), "{e}");
    c.activate().unwrap();
    let home = pose(&c);
    drop(c);
    let c = DaemonClient::connect(&d.socket, MAX_SPEED).unwrap();
    let w = c.watch().unwrap();
    assert_eq!((w.frame.mode, w.frame.refused), (Mode::Holding, 0));
    assert!((w.frame.q[0] - home[0]).abs() < 0.01);
}
