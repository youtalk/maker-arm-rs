# maker-arm-rs

Rust SDK for the MakerMods Maker Arm (RobStride QDD actuators over CAN),
with Python bindings. The motors use the RobStride MIT protocol: standard
11-bit CAN ids at 1 Mbit/s. This code follows the vendor SDK
[maker-arm-sdk](https://github.com/makermods-robotics/maker-arm-sdk)
(Apache-2.0). The protocol layer is a Rust port of its `maker_arm/protocol.py`
at commit `a8adf2c`, and its golden vectors come from that commit and from
`0245316`, so the two agree byte for byte. The `maker_arm_v1` and
`maker_arm_pro` profiles are its YAMLs at `a8adf2c`. The session layer
follows its `arm.py` at `0245316`; later upstream changes to the session are
not ported yet. See [NOTICE](NOTICE) for the attribution details.

- `crates/maker-arm-protocol`: pure encode and decode of the RobStride MIT
  protocol, ported from `maker_arm/protocol.py`.
- `crates/maker-arm-transport`: the `CanBackend` trait, with a mock,
  candump-log replay and SocketCAN (feature `socketcan`).
- `bindings/maker-arm-py`: PyO3 bindings, Python module `maker_arm_rs`. It has
  the protocol-level `encode_control` and `parse_frame`, and the
  orchestration-mode `Arm` class (connect, enable, hold, snapshot, stop)
  described below.
- `crates/maker-arm`: the arm session layer, with the pinned `maker_arm_v1`
  profile, single-point command clamp, `Controller` trait, health monitoring with
  hold-on-fault, 200 Hz control loop, and `SimArm`, an in-memory 7-motor
  simulator for hardware-free development.
  Every motor replies on the same CAN id, so the session has one frame on the
  bus at a time: each frame waits for its motor's reply, or for
  `reply_wait_us` (3 ms), before the next frame goes out.
  Before its first frame, a session listens for 0.3 s and refuses a bus that
  another program talks on. Then it leaves every motor that is not in run mode
  on a zero-gain command, so a command that a dead program left in a motor
  cannot come back (see the hold rules of the daemon).
  Its `kinematics` module is the six-joint grasp-pose solver the lab's planner
  uses (forward kinematics over a caller-supplied URDF chain, central-difference
  Jacobian, Levenberg-Marquardt refine, multi-seed branch selection, and
  continuity-constrained paths), exposed to Python as `maker_arm_rs.Kinematics`.
- `crates/maker-arm-cli`: `scan`, `doctor`, `zero`, and `hold` (typed-RELEASE
  safety gate, then a 2 s torque ramp before the disable), against
  `--can <iface>` or `--sim`. It also has the `serve` daemon, the commands that
  make a plan and run it (`excite`, `fixed-set`, `run`) and the commands that read
  recorded runs (`ident`, `samples`, `ripple`, `friction`, `read`, `judge`), all
  described below. No command clears a motor fault. To clear one,
  fix the cause, then press and release the emergency stop, or run the vendor
  `maker-arm scan --clear-faults`.

Status: MA1 prep (hardware-independent session layer) complete. **No physical
arm has ever been driven by this code** — everything here is exercised against
`SimArm`, a virtual CAN interface, and golden vectors copied from upstream.
Golden-trace capture, live parity, the RS02 firmware check, and everything else
that needs the physical arm land in MA1 — see the design doc in the
maker-arm-lab project.

## Building

```sh
cargo build
cargo test --workspace --exclude maker-arm-py --all-features
```

The bindings crate (`maker-arm-py`) is excluded from that command because its
`extension-module` feature links against no Python interpreter, which breaks
`cargo test` at link time; it is built and tested separately, via `maturin`
(see below).

The SocketCAN tests are `#[ignore]`d because they need a virtual CAN
interface; bring one up first, then run them explicitly:

```sh
sudo modprobe vcan
sudo ip link add dev vcan0 type vcan
sudo ip link set up vcan0
cargo test -p maker-arm-transport --features socketcan -- --ignored
```

Python bindings (module name: `maker_arm_rs`):

```sh
cd bindings/maker-arm-py
python3 -m venv .venv && . .venv/bin/activate && pip install maturin pytest
maturin develop && python -m pytest tests/ -v
```

## Daemon

`maker-arm-cli serve` is a resident daemon. It owns the CAN bus and the tracking loop. One command client sends targets over a Unix socket: the ROS 2 driver of [maker_arm_ros2](https://github.com/youtalk/maker_arm_ros2), `maker-arm-cli run` (see [Run a plan](#run-a-plan)), or a Python program (see [Stream targets from Python](#stream-targets-from-python)). The daemon holds the arm when that client stops.

Install it on Ubuntu 24.04. The apt Rust 1.85 is enough.

```sh
sudo apt install rustc-1.85 cargo-1.85 git
git clone https://github.com/youtalk/maker-arm-rs
PATH=/usr/lib/rust-1.85/bin:$PATH cargo install --locked --path maker-arm-rs/crates/maker-arm-cli
```

The apt cargo cannot install from a git URL, so clone the repository first.

The daemon sets the error clamp to `0.03 / kp_scale` rad per arm joint, where `kp_scale` is the profile's `kp` over the `maker_arm_v1` value (rule R33), and it refuses a params `e_max` above that cap at load time.

The daemon is not yet verified on a real arm. Support the arm before you start `serve` on a real interface.

Five commands. For `PROFILE` and `MODEL`, use the profile and model files that ship with your arm's ROS package. Do not write them by hand.

```sh
maker-arm-cli serve --interface can0 --profile PROFILE --dynamics MODEL   # start the daemon
maker-arm-cli status --interface can0                                    # print one STATUS line
maker-arm-cli release --interface can0                                   # ramp the torque down, then disable the motors
maker-arm-cli enable --interface can0                                    # enable them again
maker-arm-cli stop --interface can0                                      # end a released daemon and free the bus
```

The socket is `--socket PATH`. If you omit it, the path is `$XDG_RUNTIME_DIR/maker-arm-<interface>.sock`. If that variable is not set, pass `--socket`. `status`, `release`, `enable` and `stop` use the same rule. They never open the bus.

`status` prints `STATUS {"mode": ..., "t": ..., "q": [7 values], "clamped": ..., "refused": ..., "fault": ..., "temp_c": [7 values], "no_reply": [...], "temp_max_c": ..., "temp_max_motor": ..., "digest": ...}` and exits 0. `clamped` counts the control loop's ticks whose command it clamped, plus each client command whose arm joints the daemon clamped into the limits. `temp_c` holds the 7 temperatures in motor order. A motor that gave no reply for more than 1 s has `null` there, and its motor id is in `no_reply` (an empty list if all motors answer). `temp_max_c` is the temperature of the hottest motor that answers, and `temp_max_motor` is its motor id. Both are `null` if no motor answers. The wire version is 2: a client of version 1 is refused, so end an old daemon after an upgrade. `status` exits 1 if no daemon runs on the socket.

### Export the daemon's files

`maker-arm-cli export` writes the profile and the dynamics model for your own arm. It takes the arm's URDF as an input. Every file passes the daemon's own loader before it is written. If a check fails, `export` prints one error line, exits non-zero and writes nothing. On success it prints each path it wrote.

```sh
# Simulation: a profile with the URDF's joint limits, and a model from the URDF's inertials
maker-arm-cli export --sim --urdf ARM.urdf --out_dir DIR
# Real arm: the v1 profile, gains and torque caps times F (0 < F <= 1), limits in your joint frame
maker-arm-cli export --calibration CAL.json --caps F --out PROFILE
# A model from an identification file (bodies, friction, armature) and the URDF's links
maker-arm-cli export --ident IDENT.json --urdf ARM.urdf --out MODEL
```

`CAL.json` holds exactly two keys: `direction` (7 values, each -1.0 or 1.0) and `offset` (7 values, each at most pi in absolute value, in radians). Any other key, or a missing key, is refused.

The vendor zero is the pose folded against the base, with the gripper fully closed. The profile limits are in the vendor zero. The default calibration for an arm set to the vendor zero is `direction` `[1, 1, 1, 1, -1, 1, 1]` and `offset` all 0. It comes from the vendor's gravity convention. The gripper keeps direction 1, because the gripper map converts its angle. Write it as `CAL.json` and run `export` with it. The profile itself keeps direction 1 on every joint, so a session without `export` runs in the motor frame.

The daemon refuses a profile with limits outside the `maker_arm_v1` limits, with one exception. The vendor's lower limit of J4 is -65.2 degrees, but a tool that points straight down over the desk needs more. On a real v1 arm, J4 reached its hard stop at -100.4 degrees (measured 2026-12-30, by hand with no torque). So a profile may set `q_lo` of J4 down to -1.6 rad (-91.7 degrees). `export` writes the vendor's limit. To go further, first fold J4 by hand and read its stop with `scan --watch`. Then edit `joints[3].q_lo` in the profile, stay 0.05 rad or more inside your stop, and check the file with `serve --check`.

For an arm with another zero, the procedure to measure `direction` and `offset` is not published yet. A guessed calibration can drive a joint into its stop. Do not enable a real arm on a profile whose calibration you did not measure. A profile with `--caps` below 1 cuts `kp`, so the daemon applies the R33 error clamp to it (`e_max = 0.03 / kp_scale`).

Hold rules:

- On a real interface, after `SERVE_READY`, the daemon does not disable the motors by itself, except after a supply drop when every motor already restarted with torque off (see the supply-drop rules below). It holds the arm when the client leaves, on SIGINT and SIGTERM, and on a fault. A signal never releases the arm. The fault hold keeps the gravity torque of the last command, so the arm does not sag.
- Before `SERVE_READY`, a start-up failure can disable the motors that the daemon just enabled. The arm can then drop.
- A short CAN error does not stop the control loop. The arm holds as on a fault. The loop stops only when the errors last longer than 0.25 s or the CAN interface is gone. The daemon then waits for the motors, as the supply-drop rules below say.
- If the control loop stops, or the daemon process is killed, nothing commands the motors. What they do then depends on the firmware. Firmware with parameter access keeps holding its last command, and only the gripper has a watchdog. Legacy firmware has no parameter access. On a v1 arm with that firmware (measured 2026-12-17), each motor drops its torque about 0.1 s after the last frame on the bus, so the arm falls. The motor keeps its enable and its last command. The next frame to that motor revives the command, whichever program sends it: one state read threw the wrist joint 19 degrees back toward the old pose in 0.2 s. A frame for another motor did not wake a motor. A control frame replaces the command. To be sure that the motors are off, support the arm and press the emergency stop.
- `serve`, `hold`, `scan`, `doctor`, `zero` and the Python binding send every motor a zero-gain frame within their first milliseconds on the bus, before anything slow, so they do not bring an old command back. The frame produces no torque. On the v1 arm the old command then acts for about 1.5 ms per motor: when `hold` was started after a killed `hold`, the wrist joint moved 0.2 degrees, with the old pose 22.6 degrees away. A motor that reports run mode gets none, because another program may hold the arm through it. Another CAN tool has no such rule: after a daemon death, do not send frames with one before one of these commands has run.
- After a daemon death, support the arm before you run any command on the bus. On legacy firmware the arm has already fallen, and a joint can still twitch when the first frames arrive. On firmware that reports the mode, the motors still hold, and `serve` and `hold` refuse to start until the emergency stop was pressed.
- After `SERVE_READY`, only `release` disables the motors, except the automatic release after a supply drop. It asks you to type `RELEASE`. Until you do, the arm holds. Release the torque only when the arm is supported. `release --yes` does not ask. It is for a script that knows the arm is supported, such as a park at `home`.
- A release ramps the torque down before it disables the motors (ruling R36). For 2 s, each motor keeps its last position target, its `kp` and its feed-forward torque fall linearly to 0, and its `kd` stays. Thus a joint that rests above its stop, such as J3 at `home`, sinks slowly onto the stop. The health checks keep running during the ramp. If a fault occurs during the ramp, the ramp stops, the arm holds as on any fault, and `release` reports that it did not release. Run `release` again: the fault hold then ramps down. A gripper that its own fault released gets no ramp frames. The reply to `release` comes after the disable, about 2 s later than before. During the ramp and the disable after it, the daemon answers the other clients at once, with mode `holding` and the last measured pose, and ignores commands. `hold` ramps the same way after the typed `RELEASE`.
- On a real interface, a release does not end the daemon. The daemon goes to mode `released`. It keeps the bus and reads the motors 5 times a second with no torque, so `status` and the ROS 2 client still see the joints move. After each read, the daemon chooses each joint's 2π wrap again, as at start: a motor that restarted, for example after the emergency stop, can report its position one turn away. A joint that fits no wrap keeps its old one, and `enable` then refuses it.
- In mode `released`, SIGINT, SIGTERM and `stop` end the daemon. It prints `SERVE_EXIT signal while released` or `SERVE_EXIT stop`, removes the socket and frees the bus lock. `stop` returns after the daemon exited, so a `scan` can follow at once. In any other mode, `stop` changes nothing and exits 1: run `release` first. The daemon outlives a ROS 2 launch, so run `release` and `stop` before you use `scan`, `doctor`, `zero` or `hold`. To start a daemon with other files, run `release`, then `stop`, then start the new one.
- `enable` enables a released arm again at the measured pose. It asks you to type `ENABLE`; `enable --yes` does not ask. The daemon runs the same checks as at start: it listens on the bus for 0.3 s, then come the motor fault query, a motor in run mode, the 2π wrap and the 0.35 rad limit window from the new positions, the temperatures, and the first tick's health check. Another program holds the arm if a frame arrives while the daemon listens, or if a motor reports run mode. A program that holds an arm with legacy firmware must send all the time, so it is heard. Only firmware with parameter access reports the mode, and it holds without any traffic. The daemon then sends no command to the motors that the program holds, because a zero-gain frame would drop the arm, and it ends with that program's torque left on. After a frame of another program it sends nothing at all. At start, it refuses to start the same way. The gripper must be below 45 C, and every other joint below its 70 C health limit. A hotter joint gets no torque. If a check fails, the daemon stays `released` and its log says why. A check that fails before any enable frame sends nothing more. If a motor got an enable frame and then does not confirm its disable, the daemon ends. After an enable the daemon holds the measured pose, and the client must send Activate again. A joint that rests past a limit is brought inside at 0.2 rad/s (see the limit rule below). Support the arm first, as before every enable.
- On `sim` or `vcan`, a release ends the daemon.
- Supply drop: the 48 V supply can drop on its own, and all motors then lose power and restart. The control loop stops on the CAN errors, and the daemon goes to mode `fault` (fault 9). It does not disable anything, but it keeps the session and sends one fault query to each motor 5 times a second. Right after a power-up, each motor sends an announcement on extended CAN id 0x7FFE with its own MCU id. A motor that sent it has its torque off. When all 7 motors sent it and every motor answered for 5 s, the daemon runs the checked disable, chooses the 2π wrap again and goes to `released`, with the log line `released after a supply drop`. It never enables by itself. Wake the arm as after a park.
- A loose CAN cable looks the same on the bus, but the motors keep power and their last command, and send no announcement. Then the daemon waits in `fault` and never disables by itself. Support the arm and run `release`, which disables at once.
- While the daemon waits after a stopped loop, do not send frames on extended id 0x7FFE with another CAN tool. On a CAN_RAW socket, frames from other processes reach the daemon too, and such a frame counts as a motor's announcement. Other frames, for example from the vendor's `maker-arm scan`, do not unlock the automatic release.
- On a real interface, a release that gets no answer does not end the daemon. It stays in `fault` and keeps waiting, and the automatic release still works. Run `release` again once the motors answer. If the CAN interface is gone, for example the USB-CAN adapter was unplugged, a failed release ends the daemon (`SERVE_EXIT release failed`) and frees the bus lock. During the wait, SIGINT and SIGTERM hold, as on any fault.
- While the daemon runs, `scan`, `doctor`, `zero`, `hold` and the Python binding refuse to open the same interface. Each one names the bus lock `maker-arm-bus-<interface>`. The lock is between the programs of this repository only. Any other program is heard instead: each of these commands, and the daemon, listens for 0.3 s before its first frame and stops with `another program is talking on the bus` if a frame arrives. A motor that powered up a moment ago also sends one frame, for example right after the emergency stop was released: then run the command again a few seconds later.
- On `sim` or `vcan`, the daemon ends with its command client. Pass `--persist` to keep it running. A release in flight ends first.
- A released arm rests on its supports, and for some joints that pose is just past a limit: on the v1 arm the shoulder by up to 0.07 rad, the elbow by 0.04 rad. An enable accepts a joint up to 0.35 rad past a limit. The control loop then brings it inside at 0.2 rad/s: the joint's first command is the pose it was measured at, and its limit window, open as far as that pose, closes at that speed. `hold`, the Python binding and a fault hold do the same, because the rule is in the loop's clamp. Before, the first command was the limit itself, and the joint went there in one step at full `kp` (the shoulder at up to 2.2 rad/s).
- The daemon clamps each arm joint of a command into its limits, as the control loop does, and Activate takes the measured pose clamped the same way. While a joint is still on its way inside after an enable, the tracking controller gets the pose inside that joint's open limit window instead, so an Activate or a command in that time does not speed the joint up. A clamped command more than 0.05 rad from the last target is refused. Each accepted command that the clamp changed adds one to `clamped` in `status`. Thus the first command at the measured pose is accepted, also for a joint that rests outside its limit. After a refusal the daemon holds until the client sends Deactivate and then Activate.

## Plan and run

Three commands make a plan and play it on the daemon, with no ROS 2. `excite` and `fixed-set` write plans and open no bus. `run` moves the arm.

A plan is a JSON file with a list of segments:

```json
{"segments": [{"traj": "settle.npz"}, {"hold": 10.0}, {"prompt": "Push the tip down for 5 s.", "record": "push_5n"}]}
```

- `hold`: the arm keeps its pose for that many seconds.
- `traj`: a trajectory file beside the plan, at 200 Hz from 0. It is a `.npz` file, as numpy's `savez` writes it. Its arrays are `t` (N), `q` (N, 6) in rad and `grip` (N). `run` does not send `grip`.
- `prompt`: the arm keeps its pose, `run` prints the text and waits for one line of input. The answer goes into the marks file under the `record` label.

### Design the excitations

```sh
maker-arm-cli excite --urdf ARM.urdf --profile PROFILE --center 0,-1.1,1.4,-0.7,0,0 --seed 1 \
    --v-max 1.8 --a-max 3.6 --run-s 150 --avoid 0.3,0,0.7,0.25 --out-dir PLANS
```

`excite` designs the runs that `ident` reads. An excitation is a Fourier series per joint that starts and ends at rest, inside the joint limits and at most `--amplitude` from `--center`. The static poses are held poses about the same center. `excite` writes `plan_fit.json` (every excitation but the last two) and `plan_heldout.json` (the last two and the static poses). `--run-s` cuts them into runs of that length, so a motor does not get too hot. The files are then `plan_fit_0.json`, `plan_fit_1.json` and so on.

`excite` refuses a design in which a link comes within 5 cm of the desk (`--desk-z`). It also refuses a link inside a sphere of `--avoid`, for a camera: x, y, z and the radius in meters. It checks the origins of the links and of the jaws, not their shapes. Look at the swept volume on your own rig before the first run.

A seed gives the same design on every machine.

### Write the fixed set

```sh
maker-arm-cli fixed-set --profile PROFILE --pose 0,-0.95,1.2,-0.7,-0.1,0 --out-dir PLANS
```

`fixed-set` writes two plans about the work pose `--pose`. Plan A holds transports between poses, a 60 s hold and two prompts for a yield test. Plan B holds slow sweeps of every joint at 0.05, 0.15 and 0.25 rad/s. `ripple`, `friction` and `read` use the sweeps. One run of plan A and one run of plan B are one set of `judge`.

### Run a plan

`run` is the command client of a `serve` daemon. Start the daemon with `--telemetry`, play the plan, then release and stop:

```sh
maker-arm-cli serve --interface can0 --profile PROFILE --dynamics MODEL --params PARAMS --telemetry NAME.jsonl
maker-arm-cli run --interface can0 --plan PLANS/plan_b.json --profile PROFILE --marks NAME.marks.json \
    --home HOME --park PARK
maker-arm-cli release --interface can0
maker-arm-cli stop --interface can0
```

`serve` turns the torque on. Support the arm, and keep a person at the emergency stop for the whole run. `run` itself never enables and never releases the motors.

What `run` does:

1. It checks the plan before it opens the socket. Each trajectory must stay inside the limits of the profile less 0.1 rad, and under `--v-max` (2.0 rad/s) and `--a-max` (4.0 rad/s^2).
2. It refuses a daemon that is in a fault or released, and a hottest motor that is not under `--start-temp` (45 C). Then it asks you to type `yes`. `--yes` skips the question.
3. It activates and sends one command every 10 ms until it leaves. The first command is the measured pose.
4. With `--home` it first walks to that pose. It refuses a start that is over 0.6 rad from `--home` in a joint. Use the pose just above the rest of your arm.
5. It plays the segments. Before a trajectory it walks to the first row with a minimum-jerk move.
6. With `--park` it walks to that pose at the end. Use a pose near the rest, because a release in a raised pose drops the arm.

`--jaw` is where one jaw goes, in meters. That is half the gap between the two jaws, and it is the unit of the jaw in the daemon's status. The jaw leaves its measured position at the start of the run and goes there along a minimum-jerk curve, at most 40 mm/s fast, while the arm plays the plan. The run does not end before the jaw is there. With no `--jaw`, it stays at the position measured at the start. A value under the closed position presses the jaws together, up to the closing torque limit of the daemon.

`run` cuts the plan and writes the reason into the marks file in these cases:

- The daemon reports a fault, a release or a refused command.
- A motor reaches `--stop-temp` (60 C). With `--park`, the arm still walks there.
- The daemon does not answer.
- The input ends at a prompt.
- You press Ctrl-C.

After every cut but the temperature cut, the arm holds where it is. `run` always sends Deactivate before it leaves, so the daemon holds the last pose and the next `run` can start.

### Stream targets from Python

`maker_arm_rs.DaemonClient` is a command client for a program that makes its targets as it goes, for example a policy. Use it instead of `maker_arm_rs.Arm` on a real arm: the daemon has the joint signs, zeros and limits of your calibration in its profile, and it holds the arm if the program dies.

```python
import maker_arm_rs

arm = maker_arm_rs.DaemonClient("can0")  # or socket=PATH; max_speed=4.0 rad/s
arm.snapshot()       # mode, positions, velocities, torques, temperatures, fault, error, ...
arm.activate()       # the stream starts at the measured pose
now = arm.now()      # the daemon's loop clock, None if the daemon does not answer
arm.push(now + 0.033, 0.033, [[q1, q2, q3, q4, q5, q6, jaw]])  # rad, and one jaw in m
arm.deactivate()     # the daemon holds the last row
```

- A thread sends one command every 10 ms, interpolated between the rows, and repeats the last row when the plan ran out. A busy Python program does not interrupt it.
- No joint of the stream moves faster than `max_speed`. The daemon refuses a command more than 0.05 rad from the last one (5 rad/s), and this limit keeps the stream under it. A far target is thus approached at `max_speed`. `slowed` in the snapshot counts the commands that the limit changed.
- If the daemon refuses a row, faults, is released or stops answering, the stream ends. `error` in the snapshot names the reason, and `push` raises it.
- The client never enables and never releases the motors, and it does not watch the temperatures: read them from the snapshot.

## Identify and tune from recorded runs

Six commands read recorded runs. They open no bus and need no arm. With them you identify the dynamics model of your arm, fit two corrections of the tracking controller, and read how well the arm tracks.

A run is two files in one directory:

- `NAME.jsonl`: the telemetry that `maker-arm-cli serve --telemetry NAME.jsonl` records. It holds every tick of the control loop and of the tracking controller. A row of the control loop also says how long after its deadline the tick started (`late`), how long the tick took (`work`) and how long each motor's reply took (`reply`, `null` where none came), all in seconds. A tick starts late when the loop's thread woke late, or when the tick before it took longer than the period. That happens when a motor's reply comes late, because a tick waits for each reply before it sends the next frame. With `serve --stamps`, a row also says where each reply was when: `reply_hw`, when the adapter received it by the adapter's own clock, `reply_sw`, when the kernel's network stack had it, and `reply_seen`, when the loop had it. The three tell a reply that was late on the bus from one that was late between the adapter and the kernel (USB, the interrupt and its deferred work), and from one that waited for the loop's thread. The two clocks count from different zeros and drift apart, so read the gaps between two motors' `reply_hw`, and `reply_sw - reply_hw` against its smallest values. The flag is off by default, and off, the frames are read exactly as before. On, each frame is read with `recvmsg` instead of `read`, and the kernel stamps every received packet of the machine while the daemon runs. An interface without a clock of its own (vcan) leaves `reply_hw` `null`, and the simulated arm has none of the three.
- `NAME.marks.json`: the marks that the run client writes. A mark is one segment of the plan, with its start and its end in unix nanoseconds.

A command takes the path of the telemetry file and finds the marks file beside it. `maker-arm-cli run` writes the marks file (see "Plan and run" below).

The marks file has this layout:

```json
{
  "schema": "maker-arm/marks/1",
  "profile": {},
  "segments": [
    {"kind": "traj", "label": "exc_00.npz", "start_unix_ns": 1796265118276570099, "end_unix_ns": 1796265119328412527}
  ],
  "records": {},
  "cut": null
}
```

The kind of a segment is `hold`, `traj`, `prompt` or `approach`. The commands select segments by the start of the label:

- `exc_`: an excitation trajectory.
- `static_`: a held pose.
- `slow_`: a sweep of one joint at constant speed, out and back.

If `profile` is not empty, it must equal the profile in the header of the telemetry file. A command never overwrites an output file.

### Identify the model

```sh
maker-arm-cli ident --urdf ARM.urdf --logs FIT_0.jsonl FIT_1.jsonl --heldout HELD_0.jsonl \
    --hold-steps none --out IDENT.json --report REPORT.json
maker-arm-cli export --ident IDENT.json --urdf ARM.urdf --out MODEL
```

`ident` fits the rigid-body parameters of the six links. Per joint it also fits the Coulomb friction, the viscous friction and the armature (the inertia of the rotor, seen at the joint). The fit is a ridge least squares toward the bodies of the URDF. It reads only the free-motion ticks of `--logs`: the controller's gate is open, the command is not clamped, and the tick is outside every prompt.

`--heldout` names runs that the fit does not read. On their `exc_` and `static_` segments `ident` compares the identified model with the URDF model. If the torque error of the identified model is lower on every joint, in both groups, the model passes. The report holds the verdict as `pass`. `ident` writes the model for a false verdict too.

`--hold-steps` says how the motor runs its PD law through one held command: `none` reads each sample as it is, `0` models a continuous law, and `N` models N steps. It has no default.

`samples` writes the ticks that `ident` reads, one JSON object per line, with the flags of the free-motion rule:

```sh
maker-arm-cli samples --logs RUN.jsonl --hold-steps none --out SAMPLES.jsonl
```

The first line is a header with the hold model and the logs: `{"header": {"hold_steps": ..., "logs": [...], "maker_arm_cli": ...}}`. A row's `segment` is the last segment of the marks that holds the tick, or null.

### Fit the torque ripple lines

A motor has a torque ripple that repeats with the joint angle. The tracking controller can feed lines forward against it (`ripple` in the parameter file). `ripple` fits those lines from `slow_` sweeps at 0.06 rad/s or slower:

```sh
maker-arm-cli ripple --logs SWEEPS.jsonl --base PARAMS.json --out PARAMS_RIPPLE.json --report REPORT.json
```

`--out` holds the parameters of `--base` plus the lines. Give it to `serve --params`. The lines change after a motor power-up, so fit them again from a run of the same power-up.

### Fit the low-speed friction

The identification reads fast excitations, so its friction law is too low under about 0.25 rad/s. `friction` fits the two values of the law that act there, `static` and `stribeck_v`, from `slow_` sweeps:

```sh
maker-arm-cli friction --logs SWEEPS.jsonl --dynamics MODEL --out MODEL_FRICTION
```

`--dynamics` is the model that the runs used. `--out` is that model with the fitted law. Give it to `serve --dynamics`.

### Read the tracking metrics

```sh
maker-arm-cli read --urdf ARM.urdf --tip-offset 0,0,-0.03 --logs RUN_A.jsonl RUN_B.jsonl --out READ.json
```

`read` pools the runs into one set and gives these metrics, per joint and at the tip:

- `tracking_rms`: the error while the arm moves.
- `stop_sway`: the sway in the half second after a stop.
- `hold_jitter` and `hold_drift`: the scatter and the drift of a held pose.
- `free_residual_rms`: the residual of the controller's observer in free motion.
- `slow_pulse`: the position error at the ripple lines on a `slow_` sweep.
- `yield_free_mm`, `yield_push_mm`, `drag_free` and `drag_push`: how far the reference yields and how much torque resists, in free motion and in a `prompt` segment.

The tip is the `grasp_center` frame of the URDF. `--tip-offset` moves the point in that frame, in meters.

### Judge a correction

`judge` says whether one correction of the controller made the arm better. It compares three sets of the reference arm with two sets of the arm with the correction. All five sets come from one session, in the order reference, correction, reference, correction, reference.

```sh
maker-arm-cli judge --reference R1.json R2.json R3.json --layer L1.json L2.json \
    --aim slow_tracking --targets TARGETS.json --out VERDICT.json
```

Each input is the output of `read` for one set. The value of an arm is the mean over its sets. The tolerance of a metric is the larger of two values: the range over the three reference sets, and a fixed share of the reference value. For an adopted correction, all of these hold:

- It is better than the tolerance on its aim (`--aim`: `slow_pulse`, `slow_tracking` or `free_residual_rms`).
- It is not worse than the tolerance on the tip tracking, the stop sway, the pulse and the slow tracking.
- It meets every target of `TARGETS.json` on the mean.
- Both yield bars of `TARGETS.json` hold in every set.

`--short` checks a change that must leave the arm the same, for example another way to play a plan. It takes two reference sets and one set with the change, in the order reference, change, reference. It reads no aim, so `--aim` is not given. The other three conditions stay. One set gives a weaker verdict than two.

`--share METRIC=VALUE` replaces the fixed share of one metric, for example `--share tracking_rms=0.06`. If the sets of your reference arm differ by more than the fixed share, give the share that you measured. The verdict file then lists the shares.

```sh
maker-arm-cli judge --short --reference R1.json R2.json --layer L1.json \
    --targets TARGETS.json --out VERDICT.json
```

`TARGETS.json` holds the targets by metric name, in the unit of `read`, and the two bars in millimeters:

```json
{
  "targets": {"slow_pulse": 0.0045, "stop_sway": 0.001, "hold_jitter": 0.0003, "free_residual_rms": 0.26},
  "bars": {"yield_free_max_mm": 0.5, "yield_push_min_mm": 2.0}
}
```

`--no-push` leaves the push bar out for a session in which nobody pushed the arm. `--session` names the reads of other sets of the same session, so that the order and the pauses are checked over all of them.

## Quick start

```python
import maker_arm_rs as m

# MIT control frame: motor 1, pos 1.0, vel 0, kp 60, kd 4, tau 0.5
can_id, data = m.encode_control(1, 1.0, 0.0, 60.0, 4.0, 0.5, "RS00")
print(can_id, data.hex())  # 1 8a2e8001ebccc849
fb = m.parse_frame(0xFD, bytes.fromhex("01BE907FD7FF00F0"), "RS00")
print(fb["kind"], fb["motor_id"], fb["temperature"])  # feedback 1 24.0
```

The same functions in Rust are `maker_arm_protocol::mit::{encode_control, parse_frame}`.
Put the frames on a bus with `maker_arm_transport::SocketCanBackend::open("can0")`
and its `CanBackend::{send, recv}`.

That raw pairing is for frame-level work and tests only — it bypasses the
single command clamp. The supported way to command a motor is through
`maker-arm`'s session and control loop (the `Arm` class below, or
`Session::start`), which passes every command through `clamp_command` before
it reaches a motor.

Before you open a real bus in Rust, take `maker_arm_transport::bus_lock("can0")` and keep it while you use the bus. It fails if a `serve` daemon holds the arm.

Orchestration mode: Python selects and steers controllers that run inside the
Rust control loop; it never commands torque itself, so every command still
passes through the Rust clamp.

```python
import time
import maker_arm_rs as m

arm = m.Arm.sim()  # or m.Arm.socketcan("can0") for a real bus
arm.enable()
arm.start_hold()  # spawns the 200 Hz loop, holding the current pose
time.sleep(0.1)
snap = arm.snapshot()
print(snap["state"], snap["positions"])
arm.stop()  # disable at once, with no ramp, and join; also aliased as arm.estop()
```

## Profile and clamp from Python

`maker_arm_rs.profile()` returns the pinned `maker_arm_v1` profile as a dict (7 joints: limits, gains, torque caps, direction/offset). `maker_arm_rs.clamp_command(cmds, profile)` applies the crate's single-point clamp to a list of 7 `(pos, vel, kp, kd, tau)` tuples and returns `(clamped_cmds, changed)`. The dict's numeric fields may be edited before the call (a simulator passes URDF joint limits this way). Names, models, and motor ids are never read from Python. The control loop's own command path always runs commands through this clamp before they reach a motor. `encode_control` is a separate low-level protocol encoder for tests and tooling, and it is not clamped.

Joint-coordinate contract: joint coordinates are the vendor URDF's
(`maker-arm-sdk/urdf/maker_arm/robot.urdf`), `link_002_joint`..`link_007_joint`
= motor ids 1..6. `direction`/`offset` map motor to URDF coordinates. The profile's
`q_lo`/`q_hi` are motor-frame values from the vendor YAML at a8adf2c. The default
calibration above turns them into URDF coordinates.

The gripper map follows the vendor. Angle 0 is closed, and the jaw opens toward negative angles. The default map is the vendor's two-point preview: closed at 0.006713 rad and fully open at -2.078984 rad.
