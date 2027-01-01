use std::io::Write;
use std::path::PathBuf;

use clap::{error::ErrorKind, CommandFactory, Parser, Subcommand};
use maker_arm::{ArmConfig, HoldController, Session, SimArm};
use maker_arm_cli::excite::{self, ExciteOptions};
use maker_arm_cli::export::{self, ExportOptions};
use maker_arm_cli::files::ServeOptions;
use maker_arm_cli::fixed_set;
use maker_arm_cli::friction;
use maker_arm_cli::ident::{self, IdentOptions};
use maker_arm_cli::judge;
use maker_arm_cli::motion;
use maker_arm_cli::ripple::{self, RippleOptions};
use maker_arm_transport::{BusLock, CanBackend};

mod run;
mod serve;
mod telemetry;

#[derive(Parser)]
#[command(
    name = "maker-arm-cli",
    about = "MakerMods Maker Arm CLI (maker-arm-rs)"
)]
struct Cli {
    /// SocketCAN interface, e.g. can0
    #[arg(long, global = true, conflicts_with = "sim")]
    can: Option<String>,
    /// Use the built-in 7-motor simulator instead of hardware
    #[arg(long, global = true)]
    sim: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Probe motors 1..=7 read-only and print what answers
    Scan {
        /// Print live joint values forever (or --count sweeps) and never enable a motor
        #[arg(long)]
        watch: bool,
        /// With --watch: a profile JSON for direction, offset and limits
        #[arg(long, requires = "watch")]
        profile: Option<PathBuf>,
        /// With --watch: the jaw map, two numbers "a,b"
        #[arg(long = "gripper_map", value_name = "A,B", requires = "watch")]
        gripper_map: Option<String>,
        /// With --watch: sweeps per second
        #[arg(long, default_value_t = 5.0, requires = "watch")]
        hz: f64,
        /// With --watch: stop after this many sweeps
        #[arg(long, requires = "watch")]
        count: Option<u64>,
    },
    /// Scan plus param reads, limit checks, and known-trap warnings
    Doctor,
    /// Zero one motor's position register (torque-free; confirm required)
    Zero {
        #[arg(long)]
        motor: u8,
        /// Skip the interactive confirmation
        #[arg(long)]
        yes: bool,
    },
    /// Connect, enable, and hold the current pose until a typed RELEASE, then ramp the torque
    /// down over 2 s and disable
    Hold,
    /// Write the profile and dynamics files that serve loads: --sim, --calibration or --ident
    Export {
        /// The URDF (with --sim and --ident)
        #[arg(long)]
        urdf: Option<PathBuf>,
        /// Joint calibration JSON: {"direction": [7], "offset": [7]}
        #[arg(long)]
        calibration: Option<PathBuf>,
        /// Identification JSON with bodies, friction and armature
        #[arg(long)]
        ident: Option<PathBuf>,
        /// Scale for kp, kd and tau_max, in (0, 1] (with --calibration)
        #[arg(long)]
        caps: Option<f64>,
        /// The output file (with --calibration and --ident)
        #[arg(long)]
        out: Option<PathBuf>,
        /// The output directory (with --sim)
        #[arg(long = "out_dir")]
        out_dir: Option<PathBuf>,
    },
    /// Fit the arm's model to runs and judge it on held-out runs (the lab's real_ident.py)
    Ident {
        /// The URDF: the chain and the nominal bodies
        #[arg(long)]
        urdf: PathBuf,
        /// Telemetry files of the runs to fit
        #[arg(long, num_args = 1.., required = true)]
        logs: Vec<PathBuf>,
        /// Telemetry files of the held-out runs
        #[arg(long, num_args = 1.., required = true)]
        heldout: Vec<PathBuf>,
        /// How the motor runs its PD law through a held command: none, 0 (continuous) or the
        /// count of integration steps
        #[arg(long, value_name = "none|N")]
        hold_steps: String,
        /// The ridge weight
        #[arg(long, default_value_t = 1e-3)]
        lam: f64,
        /// The identification file to create
        #[arg(long)]
        out: PathBuf,
        /// The report to create
        #[arg(long)]
        report: PathBuf,
    },
    /// Write every tick of runs with the fit's free-motion rule and hold model, as JSON Lines
    Samples {
        /// Telemetry files of the runs
        #[arg(long, num_args = 1.., required = true)]
        logs: Vec<PathBuf>,
        /// As for ident
        #[arg(long, value_name = "none|N")]
        hold_steps: String,
        /// The file to create
        #[arg(long)]
        out: PathBuf,
    },
    /// Fit the low-speed term of the friction law from the slow sweeps of recorded runs and write
    /// the dynamics file that carries it
    Friction {
        /// Telemetry files (NAME.jsonl, with NAME.marks.json beside them) to fit
        #[arg(long, required = true, num_args = 1..)]
        logs: Vec<PathBuf>,
        /// The dynamics file (JSON) that the runs used, as serve --dynamics reads it
        #[arg(long)]
        dynamics: PathBuf,
        /// The dynamics file to create
        #[arg(long)]
        out: PathBuf,
    },
    /// Write the two plans of the fixed trajectory set (the A/B plans) and their trajectory files
    FixedSet {
        /// The profile JSON: every trajectory is checked against it
        #[arg(long)]
        profile: PathBuf,
        /// The work pose, six joint angles in rad "q1,..,q6": every move is about it
        #[arg(long, value_name = "Q1,..,Q6", allow_hyphen_values = true)]
        pose: String,
        /// The directory to write plan_a.json, plan_b.json and the .npz files into
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Fit the torque ripple lines from the slow sweeps of recorded runs and write the tracking
    /// parameter file that carries them
    Ripple {
        /// Telemetry files (NAME.jsonl, with NAME.marks.json beside them) to fit
        #[arg(long, required = true, num_args = 1..)]
        logs: Vec<PathBuf>,
        /// Telemetry files to judge the fit on; they are not fitted
        #[arg(long, num_args = 1..)]
        heldout: Vec<PathBuf>,
        /// Tracking parameters (JSON) to add the lines to
        #[arg(long)]
        base: Option<PathBuf>,
        /// The parameter file to create, for serve --params
        #[arg(long)]
        out: PathBuf,
        /// The report file to create
        #[arg(long)]
        report: PathBuf,
    },
    /// Design the identification excitations and the plans that run them (the lab's
    /// real_excitation.py). The random draws are ChaCha8's, not numpy's: one seed gives one
    /// design on every machine, but not the design that numpy gives for that seed
    Excite {
        /// The URDF: the arm chain and the nominal bodies
        #[arg(long)]
        urdf: PathBuf,
        /// The profile (JSON) the plans run under, as serve --profile reads it
        #[arg(long)]
        profile: PathBuf,
        /// The pose to swing about, in URDF joint coordinates: Q1,..,Q6
        #[arg(long, value_parser = excite::floats::<6>)]
        center: [f64; 6],
        /// The seed of the draws
        #[arg(long)]
        seed: u64,
        /// The directory for the trajectories and plans; it holds no file of the same name yet
        #[arg(long)]
        out_dir: PathBuf,
        /// The farthest swing from the center, rad
        #[arg(long, default_value_t = excite::AMPLITUDE_RAD)]
        amplitude: f64,
        /// Excitations to design; the last two are the held-out set
        #[arg(long, default_value_t = excite::COUNT)]
        count: usize,
        /// Held poses of the held-out plan
        #[arg(long, default_value_t = excite::STATIC_POSES)]
        static_poses: usize,
        /// The fundamental, Hz
        #[arg(long, default_value_t = excite::WF_HZ)]
        wf_hz: f64,
        /// Harmonics per joint
        #[arg(long, default_value_t = excite::HARMONICS)]
        harmonics: usize,
        /// The share of the profile's max_velocity a joint may reach
        #[arg(long, default_value_t = excite::V_SCALE)]
        v_scale: f64,
        /// The length of an excitation, s: a whole number of periods
        #[arg(long, default_value_t = excite::DURATION_S)]
        duration_s: f64,
        /// A speed ceiling, rad/s
        #[arg(long)]
        v_max: Option<f64>,
        /// An acceleration ceiling, rad/s^2
        #[arg(long)]
        a_max: Option<f64>,
        /// Cut each plan into runs of at most this many seconds under torque
        #[arg(long)]
        run_s: Option<f64>,
        /// A point in the base frame (a camera, a pole) and the distance to keep every moving
        /// link origin from it, m: X,Y,Z,R. It can be given more than once
        #[arg(long, value_parser = excite::floats::<4>)]
        avoid: Vec<[f64; 4]>,
        /// The desk height: no link origin goes under it by less than 0.05 m, m
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        desk_z: f64,
    },
    /// Read the tracking metrics of recorded runs as one set (the lab's real_motion_read.py,
    /// motor side): tracking error, sway, jitter, drift, ripple, yield and drag
    Read {
        /// The URDF: the chain to the grasp_center frame
        #[arg(long)]
        urdf: PathBuf,
        /// The tip point in the grasp_center frame, meters
        #[arg(
            long,
            value_name = "X,Y,Z",
            default_value = "0,0,0",
            allow_hyphen_values = true
        )]
        tip_offset: String,
        /// Telemetry files (NAME.jsonl, with NAME.marks.json beside them) to read
        #[arg(long, required = true, num_args = 1..)]
        logs: Vec<PathBuf>,
        /// The read file to create
        #[arg(long)]
        out: PathBuf,
    },
    /// Judge one correction layer by the pre-registered A/B rule, from the motion reads of five
    /// sets (three with --short), and write the verdict
    Judge {
        /// Motion reads of the three sets of the reference arm (two with --short)
        #[arg(long, required = true, num_args = 2..=3)]
        reference: Vec<PathBuf>,
        /// Motion reads of the two sets of the arm with the layer (one with --short)
        #[arg(long, required = true, num_args = 1..=2)]
        layer: Vec<PathBuf>,
        /// The metric the layer aims at
        #[arg(long, required_unless_present = "short", conflicts_with = "short",
            value_parser = ["slow_pulse", "slow_tracking", "free_residual_rms"])]
        aim: Option<String>,
        /// The check of a change that must leave the arm the same: three sets in the order
        /// reference, layer, reference, and no aim
        #[arg(long)]
        short: bool,
        /// Replace the tolerance share of a metric, as METRIC=VALUE (tracking_rms=0.06)
        #[arg(long = "share", value_parser = judge::parse_share)]
        shares: Vec<(String, f64)>,
        /// Motion reads of the other sets of the same session
        #[arg(long, num_args = 1..)]
        session: Vec<PathBuf>,
        /// The session did not push: leave the push yield bar out
        #[arg(long)]
        no_push: bool,
        /// The targets and yield bars (JSON)
        #[arg(long)]
        targets: PathBuf,
        /// The verdict file to create
        #[arg(long)]
        out: PathBuf,
    },
    /// Ask a running serve daemon to ramp the torque down over 2 s and disable the motors,
    /// after a typed RELEASE
    Release {
        #[arg(long)]
        interface: String,
        /// Default: $XDG_RUNTIME_DIR/maker-arm-<interface>.sock
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Skip the typed RELEASE, for a script that has checked the arm is supported
        #[arg(long)]
        yes: bool,
    },
    /// Ask a released serve daemon to enable the motors at the measured pose, after a typed
    /// ENABLE
    Enable {
        #[arg(long)]
        interface: String,
        /// Default: $XDG_RUNTIME_DIR/maker-arm-<interface>.sock
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Skip the typed ENABLE
        #[arg(long)]
        yes: bool,
    },
    /// Print one STATUS line from a running serve daemon
    Status {
        #[arg(long)]
        interface: String,
        /// Default: $XDG_RUNTIME_DIR/maker-arm-<interface>.sock
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Ask a released serve daemon to exit and free the bus. A daemon that holds torque refuses
    Stop {
        #[arg(long)]
        interface: String,
        /// Default: $XDG_RUNTIME_DIR/maker-arm-<interface>.sock
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Play a plan on a serve daemon as its command client, and write the marks of its
    /// segments. It never enables and never releases
    Run {
        /// The plan (JSON): hold, traj and prompt segments
        #[arg(long)]
        plan: PathBuf,
        /// The daemon's profile file: the plan is checked against it, and the marks carry it
        #[arg(long)]
        profile: PathBuf,
        /// The marks file to create, NAME.marks.json beside the telemetry NAME.jsonl
        #[arg(long)]
        marks: PathBuf,
        /// The daemon's interface
        #[arg(long, default_value = "can0")]
        interface: String,
        /// Default: $XDG_RUNTIME_DIR/maker-arm-<interface>.sock
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Walk here first, from a measured pose at most 0.6 rad away (six joints, rad)
        #[arg(long, value_name = "Q1,..,Q6", value_parser = run::parse_pose, allow_hyphen_values = true)]
        home: Option<[f64; 6]>,
        /// Walk here at the end, and after a temperature cut (six joints, rad)
        #[arg(long, value_name = "Q1,..,Q6", value_parser = run::parse_pose, allow_hyphen_values = true)]
        park: Option<[f64; 6]>,
        /// Where one jaw goes, m: half the gap between the jaws. It moves there smoothly while the
        /// arm plays the plan. Default: the jaw stays at the position measured at the start
        #[arg(long)]
        jaw: Option<f64>,
        /// rad/s: the peak joint speed of a trajectory
        #[arg(long, default_value_t = maker_arm_cli::plan::MAX_VELOCITY)]
        v_max: f64,
        /// rad/s^2: the peak joint acceleration of a trajectory
        #[arg(long, default_value_t = maker_arm_cli::plan::MAX_ACCELERATION)]
        a_max: f64,
        /// C: refuse to start unless the hottest motor is below this
        #[arg(long, default_value_t = run::START_TEMP_C)]
        start_temp: f64,
        /// C: cut the run unless the hottest motor stays below this
        #[arg(long, default_value_t = run::STOP_TEMP_C)]
        stop_temp: f64,
        /// Skip the typed yes
        #[arg(long)]
        yes: bool,
    },
    /// Own the arm as a daemon: track the targets of one client (the ROS 2 driver or `run`) over
    /// a Unix socket, and hold when the client stops
    Serve {
        /// can0, vcan0 or sim
        #[arg(long)]
        interface: String,
        /// A profile JSON that only narrows maker_arm_v1 (J4 may go down to -1.6 rad)
        #[arg(long)]
        profile: Option<PathBuf>,
        /// The dynamics model JSON
        #[arg(long)]
        dynamics: PathBuf,
        /// The tracking parameters JSON
        #[arg(long)]
        params: Option<PathBuf>,
        /// The learned residual JSON
        #[arg(long)]
        residual: Option<PathBuf>,
        /// The measured gripper map: jaw gap (m) = a * angle + b
        #[arg(long = "gripper_map", value_name = "A,B")]
        gripper_map: Option<String>,
        /// Run the loop at SCHED_FIFO priority 80 on CPU 5
        #[arg(long)]
        rt: bool,
        /// Default: $XDG_RUNTIME_DIR/maker-arm-<interface>.sock
        #[arg(long)]
        socket: Option<PathBuf>,
        /// On sim or vcan, keep running after the command client leaves
        #[arg(long)]
        persist: bool,
        /// Load and check the files, print their digest and exit; opens no bus
        #[arg(long)]
        check: bool,
        /// Record every tick of the loop and the tracking controller to this new file
        #[arg(long)]
        telemetry: Option<PathBuf>,
        /// Read each CAN frame with its receive times and record, for each motor's reply, when
        /// the adapter, the kernel and the loop had it. Off, the frames are read as always
        #[arg(long, requires = "telemetry")]
        stamps: bool,
    },
}

/// A real bus comes with its lock, which the caller holds for the whole command: the probes of
/// scan, doctor and zero clear faults and send zero-gain frames, zero disables every motor and
/// so does a failed enable of hold, which would drop an arm that a serve daemon holds. The lock
/// keeps this CLI's own processes apart. Any other program is heard on the bus before the first
/// frame (`maker_arm_cli::listen`, `Session::connect`).
fn open_backend(
    cli: &Cli,
    config: &ArmConfig,
) -> Result<(Option<BusLock>, Box<dyn CanBackend>), String> {
    match (&cli.can, cli.sim) {
        (Some(iface), false) => {
            #[cfg(feature = "socketcan")]
            {
                let lock = maker_arm_transport::bus_lock(iface).map_err(|e| e.to_string())?;
                let b = maker_arm_transport::SocketCanBackend::open(iface)
                    .map_err(|e| format!("open {iface}: {e}"))?;
                Ok((Some(lock), Box::new(b)))
            }
            #[cfg(not(feature = "socketcan"))]
            {
                let _ = iface;
                Err("built without the socketcan feature".into())
            }
        }
        (None, true) => Ok((None, Box::new(SimArm::new(config)))),
        _ => Err("pass exactly one of --can <iface> or --sim".into()),
    }
}

/// Fault recovery is the operator's: this CLI never clears a fault.
const FAULT_KEPT: &str = "A reported fault is kept. Fix the cause, then press and release the \
                          emergency stop, or run the vendor `maker-arm scan --clear-faults`.";

/// The decoded fault word, with the raw word when there is a fault.
fn fault(word: u32) -> String {
    match word {
        0 => maker_arm_protocol::mit::fault_text(0),
        w => format!("{w:#010x} {}", maker_arm_protocol::mit::fault_text(w)),
    }
}

fn main() -> Result<(), String> {
    let cli = Cli::parse();
    if let Command::Serve {
        interface,
        profile,
        dynamics,
        params,
        residual,
        gripper_map,
        rt,
        socket,
        persist,
        check,
        telemetry,
        stamps,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            Cli::command()
                .error(
                    ErrorKind::ArgumentConflict,
                    "serve takes --interface, not --can or --sim",
                )
                .exit();
        }
        let o = ServeOptions {
            interface,
            profile,
            dynamics,
            params,
            residual,
            gripper_map,
            rt,
            socket,
            persist,
            telemetry,
            stamps,
        };
        return serve::run(&o, check);
    }
    if let Command::Run {
        plan,
        profile,
        marks,
        interface,
        socket,
        home,
        park,
        jaw,
        v_max,
        a_max,
        start_temp,
        stop_temp,
        yes,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            Cli::command()
                .error(
                    ErrorKind::ArgumentConflict,
                    "run takes --interface, not --can or --sim",
                )
                .exit();
        }
        return run::run(&run::Options {
            plan,
            profile,
            marks,
            interface,
            socket,
            home,
            park,
            jaw,
            v_max,
            a_max,
            start_temp,
            stop_temp,
            yes,
        });
    }
    if let Command::Export {
        urdf,
        calibration,
        ident,
        caps,
        out,
        out_dir,
    } = cli.command
    {
        if cli.can.is_some() {
            return Err("export takes no --can".into());
        }
        let o = ExportOptions {
            sim: cli.sim,
            urdf,
            calibration,
            ident,
            caps,
            out,
            out_dir,
        };
        for p in export::run(&o)? {
            println!("{}", p.display());
        }
        return Ok(());
    }
    if let Command::Ident {
        urdf,
        logs,
        heldout,
        hold_steps,
        lam,
        out,
        report,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            return Err("ident takes no --can or --sim".into());
        }
        let o = IdentOptions {
            urdf,
            logs,
            heldout,
            hold_steps: ident::parse_hold_steps(&hold_steps)?,
            lam,
            out,
            report,
        };
        println!("{}", ident::run(&o)?);
        return Ok(());
    }
    if let Command::Samples {
        logs,
        hold_steps,
        out,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            return Err("samples takes no --can or --sim".into());
        }
        ident::samples(&logs, ident::parse_hold_steps(&hold_steps)?, &out)?;
        println!("{}", out.display());
        return Ok(());
    }
    if let Command::Friction {
        logs,
        dynamics,
        out,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            return Err("friction takes neither --can nor --sim".into());
        }
        println!(
            "{}",
            friction::run(&friction::Options {
                logs,
                dynamics,
                out
            })?
        );
        return Ok(());
    }
    if let Command::FixedSet {
        profile,
        pose,
        out_dir,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            return Err("fixed-set takes neither --can nor --sim".into());
        }
        let o = fixed_set::Options {
            profile,
            pose: fixed_set::parse_pose(&pose)?,
            out_dir,
        };
        println!("{}", fixed_set::run(&o)?);
        return Ok(());
    }
    if let Command::Ripple {
        logs,
        heldout,
        base,
        out,
        report,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            return Err("ripple takes neither --can nor --sim".into());
        }
        let o = RippleOptions {
            logs,
            heldout,
            base,
            out,
            report,
        };
        println!("{}", ripple::run(&o)?);
        return Ok(());
    }
    if let Command::Excite {
        urdf,
        profile,
        center,
        seed,
        out_dir,
        amplitude,
        count,
        static_poses,
        wf_hz,
        harmonics,
        v_scale,
        duration_s,
        v_max,
        a_max,
        run_s,
        avoid,
        desk_z,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            return Err("excite takes neither --can nor --sim".into());
        }
        let o = ExciteOptions {
            urdf,
            profile,
            center,
            seed,
            out_dir,
            amplitude,
            count,
            static_poses,
            wf_hz,
            harmonics,
            v_scale,
            duration_s,
            v_max,
            a_max,
            run_s,
            avoid,
            desk_z,
        };
        println!("{}", excite::run(&o)?);
        return Ok(());
    }
    if let Command::Read {
        urdf,
        tip_offset,
        logs,
        out,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            return Err("read takes neither --can nor --sim".into());
        }
        let o = motion::Options {
            urdf,
            tip_offset: motion::parse_offset(&tip_offset)?,
            logs,
            out,
        };
        println!("{}", motion::run(&o)?);
        return Ok(());
    }
    if let Command::Judge {
        reference,
        layer,
        aim,
        short,
        shares,
        session,
        no_push,
        targets,
        out,
    } = cli.command
    {
        if cli.can.is_some() || cli.sim {
            return Err("judge takes neither --can nor --sim".into());
        }
        let o = judge::Options {
            reference,
            layer,
            aim,
            short,
            shares,
            session,
            no_push,
            targets,
            out,
        };
        println!("{}", judge::run(&o)?);
        return Ok(());
    }
    match &cli.command {
        Command::Release {
            interface,
            socket,
            yes,
        } => {
            return serve::release(interface, socket.as_deref(), *yes);
        }
        Command::Enable {
            interface,
            socket,
            yes,
        } => {
            return serve::enable(interface, socket.as_deref(), *yes);
        }
        Command::Status { interface, socket } => {
            return serve::status(interface, socket.as_deref());
        }
        Command::Stop { interface, socket } => {
            return serve::stop(interface, socket.as_deref());
        }
        _ => {}
    }
    let mut config = ArmConfig::maker_arm_v1();
    let mut grip = maker_arm_cli::files::GripMap::provisional();
    if let Command::Scan {
        watch: true,
        profile,
        gripper_map,
        hz,
        ..
    } = &cli.command
    {
        if !(hz.is_finite() && *hz > 0.0) {
            return Err("--hz must be a positive number".into());
        }
        if let Some(p) = profile {
            let text = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let v = serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", p.display()))?;
            let iface = cli.can.as_deref().unwrap_or("sim");
            config = maker_arm_cli::files::profile_from_json(&v, iface)
                .map_err(|e| format!("{}: {e}", p.display()))?;
        }
        if let Some(t) = gripper_map {
            grip = maker_arm_cli::files::GripMap::parse(t)?;
        }
    }
    // Declared before anything that can hold the arm, so it drops last.
    let (_bus, mut backend) = open_backend(&cli, &config)?;
    match cli.command {
        Command::Scan {
            watch: true,
            hz,
            count,
            ..
        } => {
            maker_arm_cli::listen(backend.as_mut())?;
            let (start, mut wraps) = (std::time::Instant::now(), None);
            let mut out = std::io::stdout().lock();
            // The fault word last shown per motor.
            let mut shown = [0u32; 7];
            for n in 0.. {
                if count.is_some_and(|c| n >= c) {
                    break;
                }
                let t = start.elapsed();
                let (q, faults) =
                    maker_arm_cli::watch_sweep(backend.as_mut(), &config, &grip, &mut wraps)
                        .map_err(|e| e.to_string())?;
                // A faulted motor reads nan like an absent one: name its fault once.
                for ((j, &w), s) in config.joints.iter().zip(&faults).zip(&mut shown) {
                    if w != 0 && w != *s {
                        let _ = writeln!(
                            std::io::stderr(),
                            "motor {} reports a fault: {}",
                            j.motor_id,
                            fault(w)
                        );
                    }
                    *s = w;
                }
                let vals: Vec<String> = q.iter().map(|v| v.to_string().to_lowercase()).collect();
                // A closed stdout ends the watch.
                if writeln!(out, "WATCH {:.3} {}", t.as_secs_f64(), vals.join(" ")).is_err() {
                    break;
                }
                let _ = out.flush();
                let next = t + std::time::Duration::from_secs_f64(1.0 / hz);
                std::thread::sleep(next.saturating_sub(start.elapsed()));
            }
        }
        Command::Scan { .. } => {
            maker_arm_cli::listen(backend.as_mut())?;
            let rows = maker_arm_cli::scan(backend.as_mut(), &config).map_err(|e| e.to_string())?;
            println!(
                "{:>3} {:>8} {:>5} {:>7} {:>9} {:>4} {:>6} {:>6} fault",
                "id", "name", "model", "present", "pos(rad)", "mode", "temp", "params"
            );
            for r in &rows {
                println!(
                    "{:>3} {:>8} {:>5} {:>7} {:>9.3} {:>4} {:>6.1} {:>6} {}",
                    r.motor_id,
                    r.name,
                    r.model,
                    r.present,
                    r.joint_pos,
                    r.mode,
                    r.temperature,
                    r.params,
                    fault(r.fault_word)
                );
            }
            if rows.iter().any(|r| r.fault_word != 0) {
                println!("{FAULT_KEPT}");
            }
        }
        Command::Doctor => {
            maker_arm_cli::listen(backend.as_mut())?;
            let report =
                maker_arm_cli::doctor(backend.as_mut(), &config).map_err(|e| e.to_string())?;
            for r in &report.rows {
                println!(
                    "motor {} present={} pos={:.3} in_limits={} params={} run_mode={:?} \
                     can_timeout={:?} vbus={:?} temp={:.1} fault={}",
                    r.motor_id,
                    r.present,
                    r.joint_pos,
                    r.in_limits,
                    r.params,
                    r.run_mode,
                    r.can_timeout,
                    r.vbus,
                    r.temperature,
                    fault(r.fault_word)
                );
            }
            for w in &report.warnings {
                println!("WARNING: {w}");
            }
            if report.rows.iter().any(|r| r.fault_word != 0) {
                println!("{FAULT_KEPT}");
            }
            if !report.passed() {
                return Err("doctor found problems (see rows above)".into());
            }
        }
        Command::Zero { motor, yes } => {
            // A dead daemon may have left the arm raised on enabled motors:
            // ask before the disables drop it. Input that ends aborts.
            if !yes {
                println!("every motor will be disabled: support the arm, then press ENTER");
                let mut line = String::new();
                if !matches!(std::io::stdin().read_line(&mut line), Ok(n) if n > 0) {
                    return Err("aborted".into());
                }
            }
            maker_arm_cli::listen(backend.as_mut())?;
            // Runs after every motor is disabled.
            let confirm = || {
                if yes {
                    return true;
                }
                println!(
                    "every motor is disabled: support the arm. Zeroing motor {motor} \
                     overwrites its zero position. Move the arm by hand to the vendor zero \
                     pose: folded against the base, gripper fully closed. Then type YES to \
                     continue."
                );
                let mut line = String::new();
                std::io::stdin().read_line(&mut line).is_ok() && line.trim() == "YES"
            };
            let pos = maker_arm_cli::zero_motor(backend.as_mut(), &config, motor, confirm)?;
            println!("motor {motor} zeroed; joint position now {pos:.4} rad");
            // Presentation only: `zero_motor` reports a true register
            // value, not a claim that it is a safe pose. Enable accepts a
            // joint up to `enable_limit_grace` past its range, so warn only
            // outside that window -- `Session::enable()` remains the real
            // gate.
            if let Some(j) = config.joint_by_motor_id(motor) {
                let (lo, hi) = (
                    j.q_lo - config.enable_limit_grace,
                    j.q_hi + config.enable_limit_grace,
                );
                if !(lo..=hi).contains(&pos) {
                    println!(
                        "WARNING: {pos:.4} rad is outside motor {motor}'s enable window \
                         [{lo:.3}, {hi:.3}]; enable will refuse this pose until it is moved \
                         back inside"
                    );
                }
            }
        }
        Command::Hold => {
            let mut session =
                Session::connect(backend, config.clone()).map_err(|e| e.to_string())?;
            session.enable().map_err(|e| e.to_string())?;
            let mut running = session
                .start(Box::new(HoldController::from_config(&config)), None)
                .expect("a start without rt cannot fail");
            // EVERYTHING from here to `confirm_release` runs with a live,
            // torque-on `RunningArm` on the stack, and `RunningArm`'s
            // `Drop` disables the motors. So any panic or `?` in this span
            // releases the arm with no typed RELEASE at all -- the exact
            // inversion two earlier fix rounds closed INSIDE
            // `confirm_release`. Nothing here may unwind or return early:
            // prints are best-effort (`println!` panics on a broken
            // stdout, e.g. `... --sim hold | head`), and a handler that
            // cannot be installed is a warning, not an exit.
            let _ = writeln!(
                std::io::stdout(),
                "enabled; holding at the current pose (200 Hz)."
            );
            // Ctrl-C must HOLD, never release (design §4 / upstream safety.py).
            {
                let running_hold = running.shared_hold_handle();
                if let Err(e) = ctrlc::set_handler(move || {
                    running_hold.hold_now();
                    let _ = writeln!(
                        std::io::stderr(),
                        "\ntorque remains enabled; type RELEASE when safe"
                    );
                }) {
                    // Losing the Ctrl-C convenience is strictly better than
                    // dropping a live arm because a handler could not be
                    // installed. Without it, Ctrl-C terminates this process
                    // outright and the motors keep their last command -- so
                    // say so, and continue into the gate, which is still the
                    // only way to release cleanly.
                    let _ = writeln!(
                        std::io::stderr(),
                        "WARNING: could not install the Ctrl-C handler ({e}); Ctrl-C will \
                         kill this process instead of holding, leaving the motors on their \
                         last command. Type RELEASE to release cleanly."
                    );
                }
            }
            let stdin = std::io::stdin();
            let mut input = stdin.lock();
            let mut output = std::io::stdout();
            // Past the gate, the torque ramps down and then goes off.
            // A fault during the ramp holds the arm, as any fault does:
            // back to the gate.
            let (_session, res) = loop {
                maker_arm_cli::confirm_release(&mut input, &mut output);
                match running.release() {
                    Ok(released) => break released,
                    Err(held) => {
                        running = held;
                        let _ = writeln!(
                            std::io::stderr(),
                            "a fault ended the torque ramp: torque remains enabled, holding \
                             the measured pose"
                        );
                    }
                }
            };
            // Torque is commanded off, so `?` is safe again from here on.
            res.map_err(|e| e.to_string())?;
            let _ = writeln!(std::io::stdout(), "torque released.");
        }
        Command::Serve { .. }
        | Command::Run { .. }
        | Command::Export { .. }
        | Command::Ident { .. }
        | Command::Samples { .. }
        | Command::Friction { .. }
        | Command::FixedSet { .. }
        | Command::Ripple { .. }
        | Command::Excite { .. }
        | Command::Read { .. }
        | Command::Judge { .. }
        | Command::Release { .. }
        | Command::Enable { .. }
        | Command::Status { .. }
        | Command::Stop { .. } => {
            unreachable!("handled above")
        }
    }
    Ok(())
}
