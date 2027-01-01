//! Requires a vcan0 interface (CI brings one up; locally:
//!   sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && sudo ip link set up vcan0
//! Run with: cargo test -p maker-arm-transport --features socketcan -- --ignored
#![cfg(feature = "socketcan")]

use maker_arm_transport::{CanBackend, SocketCanBackend};
use socketcan::{CanFrame, CanSocket, EmbeddedFrame, ExtendedId, Socket, StandardId};
use std::sync::{mpsc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// vcan0 is a shared broadcast loopback: every socket bound to it sees every
/// frame. The rejection tests below assert that *nothing* arrives, so they
/// must not run while another test is transmitting. Serialize the whole
/// binary on one lock (poison is irrelevant — the guard protects a bus, not
/// data).
static BUS: Mutex<()> = Mutex::new(());

fn bus() -> MutexGuard<'static, ()> {
    BUS.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
#[ignore = "needs vcan0"]
fn standard_round_trip() {
    let _bus = bus();
    let mut tx = SocketCanBackend::open("vcan0").expect("open tx");
    let mut rx = SocketCanBackend::open("vcan0").expect("open rx");
    let id = 0x007;
    let data = [0x80, 0x00, 0x80, 0x00, 0x05, 0x1F, 0x33, 0x33];
    tx.send(id, &data).expect("send");
    let got = rx
        .recv(Duration::from_millis(500))
        .expect("recv")
        .expect("frame before timeout");
    assert_eq!(got, (id, data));
}

/// `recv(Duration::ZERO)` must poll, not block forever. Driven from a worker
/// thread with a join deadline so a regression fails the test instead of
/// hanging the suite (`set_read_timeout(ZERO)` used to block indefinitely,
/// because Linux reads an all-zero `SO_RCVTIMEO` as "no timeout").
#[test]
#[ignore = "needs vcan0"]
fn zero_timeout_recv_returns_promptly_on_a_quiet_bus() {
    let _bus = bus();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut sock = SocketCanBackend::open("vcan0").expect("open");
        let started = Instant::now();
        let got = sock.recv(Duration::ZERO).expect("recv");
        let _ = tx.send((got, started.elapsed()));
    });
    let (got, elapsed) = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("recv(Duration::ZERO) did not return within 5 s");
    assert_eq!(got, None, "quiet bus must yield no frame");
    assert!(
        elapsed < Duration::from_millis(250),
        "recv(Duration::ZERO) took {elapsed:?}; it must not wait"
    );
}

/// Same poll, but with a frame already queued: a zero timeout still delivers.
#[test]
#[ignore = "needs vcan0"]
fn zero_timeout_recv_still_delivers_a_queued_frame() {
    let _bus = bus();
    let mut rx = SocketCanBackend::open("vcan0").expect("open rx");
    let mut tx = SocketCanBackend::open("vcan0").expect("open tx");
    let id = 0x0FD;
    let data = [0x80, 0x00, 0x80, 0x00, 0x80, 0x00, 0x01, 0x59];
    tx.send(id, &data).expect("send");
    // Give the loopback frame a moment to land in the rx socket's queue.
    let deadline = Instant::now() + Duration::from_secs(1);
    let got = loop {
        if let Some(f) = rx.recv(Duration::ZERO).expect("recv") {
            break f;
        }
        assert!(Instant::now() < deadline, "queued frame never arrived");
    };
    assert_eq!(got, (id, data));
}

/// Raw sender for the frames `SocketCanBackend::send` refuses to build.
fn raw_send(frame: CanFrame) {
    let sock = CanSocket::open("vcan0").expect("open raw tx");
    sock.write_frame(&frame).expect("raw write");
}

#[test]
#[ignore = "needs vcan0"]
fn remote_frames_are_not_delivered_as_motor_data() {
    let _bus = bus();
    let mut rx = SocketCanBackend::open("vcan0").expect("open rx");
    // Standard-id RTR frame at the feedback id: an empty payload that would
    // zero-pad into a full-scale-negative reading if it were accepted.
    let id = StandardId::new(0x0FD).unwrap();
    raw_send(CanFrame::new_remote(id, 8).expect("build rtr"));
    assert_eq!(rx.recv(Duration::from_millis(200)).expect("recv"), None);
}

#[test]
#[ignore = "needs vcan0"]
fn extended_ids_not_delivered() {
    let _bus = bus();
    let mut rx = SocketCanBackend::open("vcan0").expect("open rx");
    // Extended id 0x00000001 must not surface as standard id 0x001.
    let eid = ExtendedId::new(0x001).unwrap();
    raw_send(CanFrame::new(eid, &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]).unwrap());
    assert_eq!(rx.recv(Duration::from_millis(200)).expect("recv"), None);
}

#[test]
#[ignore = "needs vcan0"]
fn the_power_up_announcement_is_delivered() {
    let _bus = bus();
    let mut rx = SocketCanBackend::open("vcan0").expect("open rx");
    let data = [0x50, 0x50, 0x38, 0x00, 0x90, 0x23, 0xB7, 0x03];
    raw_send(CanFrame::new(ExtendedId::new(0x7FFE).unwrap(), &data).unwrap());
    let deadline = Instant::now() + Duration::from_secs(1);
    let got = loop {
        if let Some(f) = rx.recv(Duration::from_millis(200)).expect("recv") {
            break f;
        }
        assert!(Instant::now() < deadline, "the announcement never arrived");
    };
    assert_eq!(got, (maker_arm_transport::POWER_UP_ID, data));
}

/// The rejections above must not be "nothing ever arrives": a good frame
/// sent right after a bad one still comes through.
#[test]
#[ignore = "needs vcan0"]
fn a_good_frame_after_a_rejected_one_still_arrives() {
    let _bus = bus();
    let mut rx = SocketCanBackend::open("vcan0").expect("open rx");
    raw_send(CanFrame::new_remote(StandardId::new(0x0FD).unwrap(), 8).expect("build rtr"));
    raw_send(
        CanFrame::new(ExtendedId::new(0x001).unwrap(), &[0xFF; 8]).expect("build extended frame"),
    );
    let id: u32 = 0x007;
    let data = [0x80, 0x00, 0x80, 0x00, 0x05, 0x1F, 0x33, 0x33];
    raw_send(CanFrame::new(StandardId::new(id as u16).unwrap(), &data).expect("build data frame"));
    // recv may report the rejected frames as Ok(None) before the good one,
    // so keep reading until the deadline.
    let deadline = Instant::now() + Duration::from_secs(1);
    let got = loop {
        if let Some(f) = rx.recv(Duration::from_millis(200)).expect("recv") {
            break f;
        }
        assert!(Instant::now() < deadline, "good frame never arrived");
    };
    assert_eq!(got, (id, data));
}

/// `listen` waits out its whole window on a quiet bus, and hears another
/// socket's frame at once: CAN_RAW loops a frame back to every other socket
/// on the interface, which is how one program overhears another.
#[test]
#[ignore = "needs vcan0"]
fn listen_waits_on_a_quiet_bus_and_hears_another_socket() {
    let _bus = bus();
    let mut rx = SocketCanBackend::open("vcan0").expect("open rx");
    let window = Duration::from_millis(300);
    let started = Instant::now();
    assert_eq!(rx.listen(window).expect("listen"), None);
    let quiet = started.elapsed();
    assert!(
        quiet >= window && quiet < window + Duration::from_millis(200),
        "a quiet listen took {quiet:?}"
    );
    // A socket never hears its own frames.
    rx.send(0x001, &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0xFB])
        .expect("send");
    assert_eq!(rx.listen(Duration::from_millis(50)).expect("listen"), None);
    let mut tx = SocketCanBackend::open("vcan0").expect("open tx");
    let (id, data) = (0x004, [0x80, 0x00, 0x80, 0x01, 0x33, 0x19, 0x98, 0x00]);
    tx.send(id, &data).expect("send");
    let started = Instant::now();
    assert_eq!(
        rx.listen(Duration::from_secs(2)).expect("listen"),
        Some((id, data))
    );
    assert!(started.elapsed() < Duration::from_millis(500));
}

fn now() -> Duration {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap()
}

/// `stamps(true)` reads each frame with its times and leaves the frame as it is. A vcan has
/// no adapter, so the adapter's time is missing and the kernel's is there: it lies between
/// the send and the moment `recv` had the frame.
#[test]
#[ignore = "needs vcan0"]
fn stamps_give_the_kernels_receive_time_and_the_same_frames() {
    let _bus = bus();
    let mut tx = SocketCanBackend::open("vcan0").expect("open tx");
    let mut rx = SocketCanBackend::open("vcan0").expect("open rx");
    let (id, data) = (0x007, [0x80, 0x00, 0x80, 0x00, 0x05, 0x1F, 0x33, 0x33]);
    let long = Duration::from_millis(500);

    // As opened, no frame has times.
    tx.send(id, &data).expect("send");
    assert_eq!(rx.recv(long).expect("recv"), Some((id, data)));
    assert_eq!(rx.last_stamp(), None);

    let own_clock = rx.stamps(true).expect("stamps on");
    assert!(!own_clock, "a vcan has no adapter clock");
    for _ in 0..3 {
        let before = now();
        tx.send(id, &data).expect("send");
        assert_eq!(rx.recv(long).expect("recv"), Some((id, data)));
        let after = now();
        let stamp = rx.last_stamp().expect("the frame's times");
        assert_eq!(stamp.hw, None);
        let kernel = stamp.sw.expect("the kernel's time");
        assert!(
            before <= kernel && kernel <= stamp.seen,
            "{before:?} {stamp:?}"
        );
        assert!(stamp.seen <= after, "{stamp:?} {after:?}");
    }

    // A read that times out delivers no frame and leaves no times behind.
    let started = Instant::now();
    assert_eq!(rx.recv(Duration::from_millis(20)).expect("recv"), None);
    assert!(started.elapsed() < long, "the timeout still ends the read");
    assert_eq!(rx.last_stamp(), None);

    // A poll reads the frame without its times.
    tx.send(id, &data).expect("send");
    thread::sleep(Duration::from_millis(20));
    assert_eq!(rx.recv(Duration::ZERO).expect("poll"), Some((id, data)));
    assert_eq!(rx.last_stamp(), None);

    // A frame that `recv` does not deliver leaves none either.
    let ext = CanFrame::new(ExtendedId::new(0x123).unwrap(), &data).unwrap();
    let raw = CanSocket::open("vcan0").expect("open raw");
    raw.write_frame(&ext).expect("send extended");
    assert_eq!(rx.recv(Duration::from_millis(20)).expect("recv"), None);
    assert_eq!(rx.last_stamp(), None);

    // Off again, the frames come as when the socket was opened.
    assert!(!rx.stamps(false).expect("stamps off"));
    tx.send(id, &data).expect("send");
    assert_eq!(rx.recv(long).expect("recv"), Some((id, data)));
    assert_eq!(rx.last_stamp(), None);
}
