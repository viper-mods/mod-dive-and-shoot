//! Dive & Shoot (`viper_dive_and_shoot`) for GTA VI (VIper).
//!
//! Max Payne 3-style Shootdodge dive & combat roll while shooting guns on land:
//! - **Triggers**:
//!   - Dedicated hotkey `dive_shoot` (default `1`, the digit-row 1, auto-seeded into
//!     `mods/viper_dive_and_shoot.toml` under `[keys]` for VIper Launcher -> Key Bindings).
//!   - Optional **Aim + Jump (`RMB + Space` / `LT + A` / `L2 + Cross`)** auto-trigger (enabled by default)
//!     so both keyboard/mouse and controller players can dive effortlessly mid-firefight.
//! - **Directional Action Dive & Tactical Combat Roll Physics**:
//!   - Triggers only on foot (not in a vehicle, not swimming, not falling from high altitude,
//!     not dead/downed).
//!   - Computes horizontal dive direction from live movement input relative to camera yaw
//!     (forward, left, right, or backward Max Payne back-dive).
//!   - **Shootdodge Dive**: orients toward the aim direction and launches a crisp horizontal action
//!     leap via GTA VI's native Euphoria physics (`FallOver` + timed `TASK_GET_UP` recovery) with
//!     low-arc velocity suspension and controlled horizontal body pitch (`Normal` / `Long` / `Short`
//!     presets) — no teleporting, no pose flickering, and no vertical high-jump.
//!   - **Combat Roll**: launches a fast, tight 360-degree tucked tactical roll with rapid rotational
//!     spin and snap recovery back onto your feet.
//! - **Real Max Payne Shoot-While-Diving**:
//!   - Keeps your equipped firearm in hand and fires directly through GTA VI's native
//!     `CWeapon_FireFromArgs` engine path toward the live gameplay camera crosshair (with real
//!     gunshot audio, muzzle flash, tracers, shell casings, ammo use, and NPC/prop damage), with
//!     verified `SHOOT_SINGLE_BULLET_BETWEEN_COORDS_IGNORE_ENTITY_NEW` fallback.
//!   - Reads fire input across DualSense/Xbox (`INPUT_FRONTEND_RT` + raw pad RT), mouse
//!     (`INPUT_CURSOR_ACCEPT` / `INPUT_ATTACK`), and combat controls even when ragdoll suppresses
//!     standard attack actions.
//! - **Optional Bullet Time & Dodge I-Frames**:
//!   - Configurable Dive Slow-Mo (`40%` / `30%` / `Off`, default `40%`) with game-time scaled dive
//!     arcs that smoothly ramp back and ALWAYS restore `1.0` time scale on recovery, death, vehicle
//!     entry, water entry, disable, or mod unload (`on_unload`).
//!   - Brief `0.35s` grazing protection (`Dodge I-Frames`, default On) plus fall-damage protection
//!     throughout the dive, restoring pre-dive ped state cleanly afterward.

#![cfg_attr(not(test), no_std)]
#![cfg_attr(test, allow(dead_code))]

extern crate alloc;

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use viper::audio;
use viper::camera;
use viper::controls::{self, Control};
use viper::facial::SkeletonBufferView;
use viper::glb::bones as skel_bones;
use viper::menu::{Event, Menu, MenuHandler, Page, Row};
use viper::native_mesh;
use viper::query::Hits;
use viper::{
    Chord, DamageType, DeathState, Flow, Game, Key, Mod, Ped, Result, TaskId, Vec3, Weapon,
};
use viper_rt::command::{self as raw, Args, Handle};
use viper_rt::config::Config;
use viper_rt::link::game_addr;
use viper_rt::math;
#[cfg(not(test))]
use viper_rt::sys;

mod hotkeys;
mod probe;
mod roll_anim;

#[cfg(not(test))]
viper::register!(register);

const MOD_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default hotkey seeded into `mods/viper_dive_and_shoot.toml` under `[keys]`.
/// Default dive hotkey: a plain key (see `hotkeys`). Was Alt+V before 0.1.2.
const DEFAULT_KEY_DIVE_SHOOT: &str = "1";

// Verified GTA VI 1.0.2.1 native hashes (resolved dynamically at runtime via `index_running_game`).
/// `SHOOT_SINGLE_BULLET_BETWEEN_COORDS_IGNORE_ENTITY_NEW`: builds a CWeapon for the weapon hash
/// and invokes `CWeapon_FireWrapper` with real audio, tracers, and damage attribution.
const HASH_SHOOT_IGNORE_ENTITY_NEW: u64 = 0x8BF8_F9B5_401A_8A91;
const HASH_SHOOT_IGNORE_ENTITY: u64 = 0xF485_D074_1C58_8BD1;
const HASH_SHOOT_BASIC: u64 = 0x389F_90D3_7989_AB34;
/// `Native_TaskType86_FallOver_ED06E9B6`: enters GTA VI's native Euphoria dive-fall task
/// (`Task86` -> `Task439` / `TASK_RAGDOLL`) with automatic `TASK_GET_UP` recovery.
const HASH_TASK_FALL_OVER: u64 = 0xED06_E9B6_F696_C4FC;

// Verified GTA VI 1.0.2.1 frontend audio hashes for subtle dive cue.
const MENU_SOUNDS: u32 = 0xC39B_8368;
const SOUND_DIVE_WHOOSH: u32 = 0x2290_93E8;

const CTRL_ATTACK2: Control = Control::named("INPUT_ATTACK2");
const CTRL_ACCURATE_AIM: Control = Control::named("INPUT_ACCURATE_AIM");
const CTRL_DIVE: Control = Control::named("INPUT_DIVE");
/// Cross / A also reads as the menu accept action and L2 / LT as the menu left trigger (measured:
/// both hold alongside JUMP / AIM on a pad that reaches the game through the runtime, as a native
/// DualSense does). They are extra sources for when the game holds JUMP or AIM back in some state.
const CTRL_FRONTEND_ACCEPT: Control = Control::named("INPUT_FRONTEND_ACCEPT");
const CTRL_FRONTEND_LT: Control = Control::named("INPUT_FRONTEND_LT");
/// R2 / RT on DualSense & Xbox: stays active even while ragdoll disables `INPUT_ATTACK`.
const CTRL_FRONTEND_RT: Control = Control::named("INPUT_FRONTEND_RT");
/// Mouse left click fallback when ragdoll disables `INPUT_ATTACK`.
const CTRL_CURSOR_ACCEPT: Control = Control::named("INPUT_CURSOR_ACCEPT");
const CTRL_VEH_ATTACK: Control = Control::named("INPUT_VEH_ATTACK");

/// Aim stays "seen" this long (ms) after the last aim signal, so Aim + Jump/Cross still counts when
/// the game drops aim on the jump press before the mod's next tick (ticks run ~10-30 times a second).
const AIM_GRACE_MS: u64 = 300;
/// Analog trigger travel (0-255) that counts as aiming/firing on an XInput/GameInput read.
const RAW_TRIGGER_AIM: u8 = 40;
const RAW_TRIGGER_FIRE: u8 = 30;
/// Normalized analog trigger travel (`0.0..=1.0`) from the game's `PAD_DEVICES` buffer.
const RAW_ANALOG_TRIGGER_AIM: f32 = 0.18;
const RAW_ANALOG_TRIGGER_FIRE: f32 = 0.15;
/// Disabled-bypass `CControl` action value threshold (`0.0..=1.0`) for Fire detection.
const DISABLED_ATTACK_THRESHOLD: f32 = 0.15;
/// Combat Roll spin-arrest velocity damping & post-roll stabilization window.
const ROLL_ARREST_VEL_SCALE: f32 = 0.20;
const ROLL_STABILIZE_GAME_MS: u64 = 120;
const ROLL_STABILIZE_MAX_HSPEED: f32 = 1.4;

// Timing constants (game-time milliseconds during active dive; prone/standup/cooldown are real-time ms).
const LAUNCH_DURATION_MS: u64 = 120;
const SHOOTDODGE_AIRBORNE_END_MS: u64 = 620;
const SHOOTDODGE_TOTAL_MS: u64 = 920;
const ROLL_AIRBORNE_END_MS: u64 = 440;
const ROLL_TOTAL_MS: u64 = 600;
const SLOWMO_RAMP_OUT_MS: u64 = 240;
const PRONE_SLOWMO_RAMP_MS: u64 = 220;
const PRONE_GRACE_MS: u64 = 450;
const PRONE_MOVE_EXIT_MS: u64 = 350;
const MAX_PRONE_REAL_MS: u64 = 18_000;
const STANDUP_DURATION_MS: u64 = 380;
/// Smooth C2 pose blend durations (real-time ms) for Shootdodge takeoff & touchdown settle.
const SHOOTDODGE_LAUNCH_BLEND_MS: u64 = 220;
const SHOOTDODGE_LANDING_BLEND_MS: u64 = 220;

// Prone ground-crawling kinematics & safety guards (raycast-verified, zero wall/ledge clipping).
const PRONE_CRAWL_SPEED_MPS: f32 = 1.05;
const PRONE_CRAWL_DEADZONE: f32 = 0.18;
const PRONE_CRAWL_WALL_CLEARANCE_M: f32 = 0.65;
const PRONE_CRAWL_MAX_STEP_UP_M: f32 = 0.35;
const PRONE_CRAWL_MAX_DROP_M: f32 = 0.75;
/// Subtle rigid-body lateral sway (rad, ~2.4 deg) while actively crawling on the ground.
const PRONE_CRAWL_SWAY_RAD: f32 = 0.042;
const IFRAME_DURATION_MS: u64 = 350;
const COOLDOWN_DURATION_MS: u64 = 450;
/// Hard real-time safety cap (ms) for airborne launch/flight phases so slow-mo always restores.
const MAX_REAL_DIVE_MS: u64 = 4_500;
/// Maximum real-time delta per tick (ms) accumulated into game-scaled dive time.
const MAX_TICK_DT_MS: u64 = 250;

// Confident Max Payne 3 Shootdodge / Prone rigid-body pose targets.
/// Horizontal airborne dive tilt (~80.2 deg) and vertical tuck offset (m).
const SHOOTDODGE_AIR_ANGLE_RAD: f32 = 1.40;
const SHOOTDODGE_AIR_DROP_Z: f32 = -0.34;
/// Horizontal prone ground-shooting tilt (`90.0 deg`, truly flush with flat ground before live
/// terrain slope pitch) and fallback pelvis drop (m) for typical `~0.96 m` standing ped clearance.
/// Live multi-point raycast grounding adjusts `drop_z` dynamically to exact `ped_z - ground_z`
/// across Jason, Lucia, curbs, stairs, and hills so the body never hovers above the terrain.
const SHOOTDODGE_PRONE_ANGLE_RAD: f32 = core::f32::consts::FRAC_PI_2;
const SHOOTDODGE_PRONE_DROP_Z: f32 = -0.87;
/// Target pelvis bone centerline height above the terrain surface (m) while lying belly-down or
/// supine (`0.135 m`, matching human pelvis/torso half-thickness so belly, hips, thighs, and
/// boots rest flush on the pavement with zero air gap and zero floor penetration).
const PRONE_PELVIS_GROUND_HEIGHT_FLAT: f32 = 0.135;
/// Target pelvis bone centerline height above the terrain surface (m) when rolled onto the side
/// (`0.175 m`, matching lateral hip/shoulder half-width while aiming sideways).
const PRONE_PELVIS_GROUND_HEIGHT_SIDE: f32 = 0.175;
/// Longitudinal half-span (m) from pelvis to head/chest (`+0.55 m`) and knees/feet (`-0.55 m`)
/// for 3-point prone terrain slope probing (handles smooth hills, curbs, and staircases).
const PRONE_PROBE_SPAN_M: f32 = 0.55;
/// Maximum accepted vertical difference (m) between an end probe and the center pelvis hit before
/// treating that end probe as a wall/table/cliff outlier (`0.55 m` over `0.55 m` == 45 deg).
const PRONE_PROBE_MAX_STEP_M: f32 = 0.55;
/// Safe clamp range for dynamically computed prone pelvis `drop_z` (ped object space, m).
const PRONE_DROP_Z_MIN: f32 = -1.25;
const PRONE_DROP_Z_MAX: f32 = -0.45;
/// Max per-tick heading turn step (rad) for smooth 360-degree prone & airborne aim tracking.
const MAX_HEADING_STEP_RAD: f32 = 0.28;

/// Tick cadence (ms) for fast input detection, dive physics, and mid-dive shooting.
const TICK_INTERVAL_MS: u64 = 16;

// Eligibility thresholds.
const MAX_FALL_SPEED_DOWN: f32 = -4.5;
const MAX_GROUND_CLEARANCE_M: f32 = 2.2;
const WATER_SURFACE_MARGIN_M: f32 = 0.35;

// Store keys (`g.store()`).
const KEY_ENABLED: &str = "dive_shoot.enabled";
const KEY_AIM_JUMP: &str = "dive_shoot.aim_jump";
const KEY_AIM_JUMP_MODE: &str = "dive_shoot.aim_jump_mode";
const KEY_STYLE: &str = "dive_shoot.style";
const KEY_GROUND_SHOOT: &str = "dive_shoot.ground_shoot";
const KEY_SLOW_MO: &str = "dive_shoot.slow_mo";
const KEY_POWER: &str = "dive_shoot.power";
const KEY_IFRAMES: &str = "dive_shoot.iframes";

// Menu page & row constants.
const PAGE_MAIN: u32 = 0;

const ROW_ENABLED: usize = 0;
const ROW_AIM_JUMP: usize = 1;
const ROW_STYLE: usize = 2;
const ROW_GROUND_SHOOT: usize = 3;
const ROW_SLOW_MO: usize = 4;
const ROW_POWER: usize = 5;
const ROW_IFRAMES: usize = 6;
const ROW_TEST_DIVE: usize = 7;

// ---------------------------------------------------------------------------
// Pure testable domain types, math, state machine & TOML seeding
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiveStyle {
    ShootdodgeDive,
    CombatRoll,
}

impl DiveStyle {
    fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::CombatRoll,
            _ => Self::ShootdodgeDive,
        }
    }

    fn to_u64(self) -> u64 {
        match self {
            Self::ShootdodgeDive => 0,
            Self::CombatRoll => 1,
        }
    }

    fn cycle(self) -> Self {
        match self {
            Self::ShootdodgeDive => Self::CombatRoll,
            Self::CombatRoll => Self::ShootdodgeDive,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::ShootdodgeDive => "Shootdodge Dive",
            Self::CombatRoll => "Combat Roll",
        }
    }

    fn airborne_end_ms(self) -> u64 {
        match self {
            Self::ShootdodgeDive => SHOOTDODGE_AIRBORNE_END_MS,
            Self::CombatRoll => ROLL_AIRBORNE_END_MS,
        }
    }

    fn total_duration_ms(self) -> u64 {
        match self {
            Self::ShootdodgeDive => SHOOTDODGE_TOTAL_MS,
            Self::CombatRoll => ROLL_TOTAL_MS,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlowMoPreset {
    Half,
    Heavy,
    Off,
}

impl SlowMoPreset {
    fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::Heavy,
            2 => Self::Off,
            _ => Self::Half,
        }
    }

    fn to_u64(self) -> u64 {
        match self {
            Self::Half => 0,
            Self::Heavy => 1,
            Self::Off => 2,
        }
    }

    fn cycle(self) -> Self {
        match self {
            Self::Half => Self::Heavy,
            Self::Heavy => Self::Off,
            Self::Off => Self::Half,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Half => "40%",
            Self::Heavy => "30%",
            Self::Off => "Off",
        }
    }

    fn scale(self) -> Option<f32> {
        match self {
            Self::Half => Some(0.40),
            Self::Heavy => Some(0.30),
            Self::Off => None,
        }
    }
}

/// How the Aim + Jump chord triggers Dive & Shoot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AimJumpMode {
    /// Aim + Jump (`RMB+Space` / `LT+A` / `L2+Cross`) triggers your selected Dive Style.
    AimJump,
    /// Sprint + Aim + Jump triggers Dive & Shoot, leaving plain Aim + Jump untouched.
    SprintAimJump,
    /// Only the dedicated hotkey (`1`, rebindable) or menu triggers Dive & Shoot.
    HotkeyOnly,
}

impl AimJumpMode {
    fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::SprintAimJump,
            2 => Self::HotkeyOnly,
            _ => Self::AimJump,
        }
    }

    fn to_u64(self) -> u64 {
        match self {
            Self::AimJump => 0,
            Self::SprintAimJump => 1,
            Self::HotkeyOnly => 2,
        }
    }

    fn cycle(self) -> Self {
        match self {
            Self::AimJump => Self::SprintAimJump,
            Self::SprintAimJump => Self::HotkeyOnly,
            Self::HotkeyOnly => Self::AimJump,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::AimJump => "Aim + Jump",
            Self::SprintAimJump => "Sprint + Aim + Jump",
            Self::HotkeyOnly => "Hotkey Only",
        }
    }

    fn matches(self, aiming: bool, sprinting: bool) -> bool {
        match self {
            Self::AimJump => aiming,
            Self::SprintAimJump => aiming && sprinting,
            Self::HotkeyOnly => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DivePower {
    Normal,
    Long,
    Short,
}

/// Calibrated low-arc horizontal dive parameters for a `(DivePower, DiveStyle)` pair.
#[derive(Clone, Copy, Debug, PartialEq)]
struct DivePhysics {
    /// Horizontal dive speed (m/s).
    h_speed: f32,
    /// Subtle upward clearance speed at launch (m/s) — low enough that peak lift stays <= 0.25 m
    /// so the move is a true horizontal dive rather than a vertical jump.
    up_speed: f32,
    /// Angular velocity (rad/s) pitching the upper body head/shoulder-first into the dive direction.
    pitch_rate: f32,
    /// Game-time window (ms) to apply initial launch velocity and pitch torque.
    pitch_game_ms: u64,
    /// Game-time window (ms) to sustain horizontal flight momentum (stops early on wall hit).
    sustain_game_ms: u64,
    /// Euphoria ragdoll timer `(min_ms, max_ms)` in game time before `TASK_GET_UP` recovery starts.
    ragdoll_min_ms: i32,
    ragdoll_max_ms: i32,
}

impl DivePower {
    fn from_u64(v: u64) -> Self {
        match v {
            1 => Self::Long,
            2 => Self::Short,
            _ => Self::Normal,
        }
    }

    fn to_u64(self) -> u64 {
        match self {
            Self::Normal => 0,
            Self::Long => 1,
            Self::Short => 2,
        }
    }

    fn cycle(self) -> Self {
        match self {
            Self::Normal => Self::Long,
            Self::Long => Self::Short,
            Self::Short => Self::Normal,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Normal => "Normal",
            Self::Long => "Long",
            Self::Short => "Short",
        }
    }

    /// Returns calibrated horizontal action-dive or 360-degree combat-roll physics.
    /// Both styles are 100% ragdoll-free (`ragdoll_min_ms = ragdoll_max_ms = 0`, `pitch_rate = 0.0`)
    /// and drive their visuals via the 4-site orthonormal rigid-body skeleton engine.
    fn physics(self, style: DiveStyle) -> DivePhysics {
        match (style, self) {
            // Confident Max Payne 3 Shootdodge Dive: athletic low-arc horizontal leap with zero
            // Euphoria ragdoll falling, transitioning cleanly into Prone Ground Shooting.
            (DiveStyle::ShootdodgeDive, Self::Normal) => DivePhysics {
                h_speed: 8.4,
                up_speed: 2.25,
                pitch_rate: 0.0,
                pitch_game_ms: 0,
                sustain_game_ms: 420,
                ragdoll_min_ms: 0,
                ragdoll_max_ms: 0,
            },
            (DiveStyle::ShootdodgeDive, Self::Long) => DivePhysics {
                h_speed: 9.6,
                up_speed: 2.35,
                pitch_rate: 0.0,
                pitch_game_ms: 0,
                sustain_game_ms: 480,
                ragdoll_min_ms: 0,
                ragdoll_max_ms: 0,
            },
            (DiveStyle::ShootdodgeDive, Self::Short) => DivePhysics {
                h_speed: 6.8,
                up_speed: 1.95,
                pitch_rate: 0.0,
                pitch_game_ms: 0,
                sustain_game_ms: 350,
                ragdoll_min_ms: 0,
                ragdoll_max_ms: 0,
            },
            // Balanced Combat Roll: low-profile crouch posture + horizontal glide impulse (no tall
            // jump-flail animation) paired with a pure rigid-body 360-degree tucked roll across all
            // 4 `crSkeleton_UpdateObjects` call sites.
            (DiveStyle::CombatRoll, Self::Normal) => DivePhysics {
                h_speed: 6.6,
                up_speed: 0.90,
                pitch_rate: 0.0,
                pitch_game_ms: 0,
                sustain_game_ms: 460,
                ragdoll_min_ms: 0,
                ragdoll_max_ms: 0,
            },
            (DiveStyle::CombatRoll, Self::Long) => DivePhysics {
                h_speed: 7.8,
                up_speed: 1.00,
                pitch_rate: 0.0,
                pitch_game_ms: 0,
                sustain_game_ms: 520,
                ragdoll_min_ms: 0,
                ragdoll_max_ms: 0,
            },
            (DiveStyle::CombatRoll, Self::Short) => DivePhysics {
                h_speed: 5.4,
                up_speed: 0.80,
                pitch_rate: 0.0,
                pitch_game_ms: 0,
                sustain_game_ms: 380,
                ragdoll_min_ms: 0,
                ragdoll_max_ms: 0,
            },
        }
    }
}

/// Computes camera-relative horizontal crawl velocity (`m/s`) while lying prone on the ground.
/// Returns `None` inside [`PRONE_CRAWL_DEADZONE`]; scales smoothly up to [`PRONE_CRAWL_SPEED_MPS`].
fn compute_prone_crawl_velocity(cam_yaw: f32, move_lr: f32, move_ud: f32) -> Option<Vec3> {
    if !cam_yaw.is_finite() {
        return None;
    }
    let right_in = if move_lr.is_finite() {
        move_lr.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let fwd_in = if move_ud.is_finite() {
        (-move_ud).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let mag = Vec3::new(right_in, fwd_in, 0.0).length();
    if !mag.is_finite() || mag < PRONE_CRAWL_DEADZONE {
        return None;
    }
    let scale = mag.min(1.0) * PRONE_CRAWL_SPEED_MPS / mag;
    let [right, fwd, _] = math::basis(cam_yaw);
    let vx = (right.x * right_in + fwd.x * fwd_in) * scale;
    let vy = (right.y * right_in + fwd.y * fwd_in) * scale;
    if vx.is_finite() && vy.is_finite() {
        Some(Vec3::new(vx, vy, 0.0))
    } else {
        None
    }
}

/// Validates a single raycast-checked prone crawl micro-step against walls, steep rises, and ledges,
/// snapping `z` smoothly to the target ground height while preserving the ped's capsule clearance.
fn validate_prone_crawl_step(
    cur_pos: Vec3,
    cur_ground_z: f32,
    delta_xy: Vec3,
    wall_hit: bool,
    next_ground_z: Option<f32>,
) -> Option<Vec3> {
    if wall_hit
        || !cur_pos.x.is_finite()
        || !cur_pos.y.is_finite()
        || !cur_pos.z.is_finite()
        || !cur_ground_z.is_finite()
        || !delta_xy.x.is_finite()
        || !delta_xy.y.is_finite()
    {
        return None;
    }
    let ngz = next_ground_z?;
    if !ngz.is_finite() {
        return None;
    }
    let dz = ngz - cur_ground_z;
    if dz > PRONE_CRAWL_MAX_STEP_UP_M || dz < -PRONE_CRAWL_MAX_DROP_M {
        return None;
    }
    let clearance = (cur_pos.z - cur_ground_z).clamp(0.75, 1.08);
    Some(Vec3::new(
        cur_pos.x + delta_xy.x,
        cur_pos.y + delta_xy.y,
        ngz + clearance,
    ))
}

/// Computes a subtle, zero-morph rigid-body lateral crawl sway (rad) driven by distance crawled.
fn compute_crawl_sway_rad(crawl_dist_m: f32, crawling: bool) -> f32 {
    if !crawling || !crawl_dist_m.is_finite() || crawl_dist_m <= 0.0 {
        return 0.0;
    }
    // ~1.35 crawl cycles per meter (~1.4 Hz at 1.05 m/s).
    let phase = crawl_dist_m * (core::f32::consts::TAU * 1.35);
    let q = roll_anim::quat_from_axis_angle([0.0, 0.0, 1.0], phase * 2.0);
    // `q[2]` is `sin(phase)` for unit rotation around +Z by `2 * phase`.
    q[2] * PRONE_CRAWL_SWAY_RAD
}

/// Computes the signed low-crawl leg stride phase in `[-1.0, 1.0]` synchronized with distance
/// crawled (`+` = left leg forward-splay, `-` = right leg forward-splay, `0.0` when stationary).
fn compute_crawl_stride(crawl_dist_m: f32, crawling: bool) -> f32 {
    if !crawling || !crawl_dist_m.is_finite() || crawl_dist_m <= 0.0 {
        return 0.0;
    }
    let phase = crawl_dist_m * (core::f32::consts::TAU * 1.35);
    let (s, _) = roll_anim::sin_cos_f32(phase);
    s.clamp(-1.0, 1.0)
}

/// Single downward raycast hit on the ground surface under or near the prone ped.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GroundSample {
    z: f32,
    normal: Vec3,
}

/// Live terrain-hugging grounding targets computed from 3-point prone ground probes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ProneGroundTarget {
    /// Target skeleton `drop_z` (object-space m) that seats the pelvis flush on the terrain.
    drop_z: f32,
    /// Longitudinal terrain slope pitch (rad): `+` = uphill toward head, `-` = downhill toward head.
    slope_pitch_rad: f32,
    /// Lateral cross-slope roll (rad): `+` = left side higher than right side.
    slope_roll_rad: f32,
    /// Effective supporting ground Z under the pelvis (world m).
    effective_ground_z: f32,
}

/// Converts the prone dive `axis_local` (`[-dy, dx, 0]`) into the world-space horizontal unit
/// vector pointing from the ped's feet toward their head.
fn compute_prone_spine_world(axis_local: [f32; 3], ped_basis: [Vec3; 3]) -> Vec3 {
    // In entity-local space, `spine_horiz = (axis_local[1], -axis_local[0], 0)`.
    let sx = axis_local[1];
    let sy = -axis_local[0];
    let right = ped_basis[0];
    let fwd = ped_basis[1];
    let wx = right.x * sx + fwd.x * sy;
    let wy = right.y * sx + fwd.y * sy;
    let len = Vec3::new(wx, wy, 0.0).length();
    if !len.is_finite() || len <= 1e-4 {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(wx / len, wy / len, 0.0)
    }
}

/// Computes live terrain-hugging `drop_z`, longitudinal `slope_pitch_rad`, and cross-slope
/// `slope_roll_rad` from 3-point vertical ground probes (`center` under pelvis, `head_z` at
/// `+PRONE_PROBE_SPAN_M` along `spine_horiz_world`, and `feet_z` at `-PRONE_PROBE_SPAN_M`).
///
/// - Flat ground: aligns to `0 deg` slope and places pelvis centerline at `ground_z + 0.135 m`
///   (belly-down / supine) or `ground_z + 0.175 m` (side-lying) regardless of standing capsule Z.
/// - Hills / ramps / staircases: derives inclination directly from the 3-point body span so
///   staircases hug the stair angle instead of jittering flat on individual treads.
/// - Curbs / convex crests / ledges: rejects wall/cliff outlier probes (`|dz| > 0.55 m`) and
///   prevents convex crests or concave curb corners from clipping the torso.
fn compute_prone_ground_target(
    ped_z: f32,
    center: Option<GroundSample>,
    head_z: Option<f32>,
    feet_z: Option<f32>,
    spine_horiz_world: Vec3,
    side_factor: f32,
) -> ProneGroundTarget {
    if !ped_z.is_finite() {
        return ProneGroundTarget {
            drop_z: SHOOTDODGE_PRONE_DROP_Z,
            slope_pitch_rad: 0.0,
            slope_roll_rad: 0.0,
            effective_ground_z: 0.0,
        };
    }
    let Some(c) = center else {
        return ProneGroundTarget {
            drop_z: SHOOTDODGE_PRONE_DROP_Z,
            slope_pitch_rad: 0.0,
            slope_roll_rad: 0.0,
            effective_ground_z: ped_z - 0.96,
        };
    };
    if !c.z.is_finite() {
        return ProneGroundTarget {
            drop_z: SHOOTDODGE_PRONE_DROP_Z,
            slope_pitch_rad: 0.0,
            slope_roll_rad: 0.0,
            effective_ground_z: ped_z - 0.96,
        };
    }

    let spine_len = Vec3::new(spine_horiz_world.x, spine_horiz_world.y, 0.0).length();
    let spine = if spine_len.is_finite() && spine_len > 1e-4 {
        Vec3::new(spine_horiz_world.x / spine_len, spine_horiz_world.y / spine_len, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let spine_left = Vec3::new(-spine.y, spine.x, 0.0);

    // Filter end probes against wall/table/cliff outliers (> 0.55 m away from pelvis ground).
    let valid_head = head_z.filter(|z| z.is_finite() && (*z - c.z).abs() <= PRONE_PROBE_MAX_STEP_M);
    let valid_feet = feet_z.filter(|z| z.is_finite() && (*z - c.z).abs() <= PRONE_PROBE_MAX_STEP_M);

    let normal_valid = c.normal.x.is_finite()
        && c.normal.y.is_finite()
        && c.normal.z.is_finite()
        && c.normal.z >= 0.50;

    let raw_pitch = match (valid_head, valid_feet) {
        (Some(hz), Some(fz)) => roll_anim::atan2_f32(hz - fz, 2.0 * PRONE_PROBE_SPAN_M),
        (Some(hz), None) => roll_anim::atan2_f32(hz - c.z, PRONE_PROBE_SPAN_M),
        (None, Some(fz)) => roll_anim::atan2_f32(c.z - fz, PRONE_PROBE_SPAN_M),
        (None, None) => {
            if normal_valid {
                let dot_spine = c.normal.x * spine.x + c.normal.y * spine.y;
                roll_anim::atan2_f32(-dot_spine, c.normal.z)
            } else {
                0.0
            }
        }
    };
    let slope_pitch_rad = raw_pitch.clamp(
        -roll_anim::PRONE_MAX_SLOPE_PITCH_RAD,
        roll_anim::PRONE_MAX_SLOPE_PITCH_RAD,
    );

    let slope_roll_rad = if normal_valid {
        let dot_left = c.normal.x * spine_left.x + c.normal.y * spine_left.y;
        roll_anim::atan2_f32(-dot_left, c.normal.z).clamp(
            -roll_anim::PRONE_MAX_SLOPE_ROLL_RAD,
            roll_anim::PRONE_MAX_SLOPE_ROLL_RAD,
        )
    } else {
        0.0
    };

    // Support height: exact `c.z` on flat/uniform slopes & convex crests; lifts gently across
    // concave curb step-ups so torso/knees don't clip into the inner corner.
    let effective_ground_z = match (valid_head, valid_feet) {
        (Some(hz), Some(fz)) => {
            let chord_mid = 0.5 * (hz + fz);
            if chord_mid > c.z {
                c.z + (chord_mid - c.z).min(0.12) * 0.5
            } else {
                c.z
            }
        }
        _ => c.z,
    };

    let sf = if side_factor.is_finite() {
        side_factor.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let body_thickness = PRONE_PELVIS_GROUND_HEIGHT_FLAT
        + (PRONE_PELVIS_GROUND_HEIGHT_SIDE - PRONE_PELVIS_GROUND_HEIGHT_FLAT) * sf;
    let (_, cos_pitch) = roll_anim::sin_cos_f32(slope_pitch_rad);
    let vert_clearance = body_thickness / cos_pitch.clamp(0.75, 1.0);
    let raw_drop_z = (effective_ground_z + vert_clearance) - (ped_z + roll_anim::ROLL_PIVOT_Z);
    let drop_z = raw_drop_z.clamp(PRONE_DROP_Z_MIN, PRONE_DROP_Z_MAX);

    ProneGroundTarget {
        drop_z,
        slope_pitch_rad,
        slope_roll_rad,
        effective_ground_z,
    }
}

/// Wraps an angle in radians into `(-PI, PI]`.
fn wrap_angle_pi(mut a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    let tau = core::f32::consts::TAU;
    let pi = core::f32::consts::PI;
    let k = ((a + pi) / tau) as i32;
    a -= (k as f32) * tau;
    while a > pi {
        a -= tau;
    }
    while a <= -pi {
        a += tau;
    }
    a
}

/// Smoothly rotates `current_yaw` toward `target_yaw` by at most `max_step_rad` along the shortest
/// arc, enabling seamless 360-degree prone & mid-air aim tracking with zero `±PI` wrap snaps.
fn smooth_heading_toward(current_yaw: f32, target_yaw: f32, max_step_rad: f32) -> f32 {
    if !target_yaw.is_finite() {
        return if current_yaw.is_finite() {
            current_yaw
        } else {
            0.0
        };
    }
    if !current_yaw.is_finite() || !max_step_rad.is_finite() || max_step_rad <= 0.0 {
        return wrap_angle_pi(target_yaw);
    }
    let delta = wrap_angle_pi(target_yaw - current_yaw);
    if delta.abs() <= max_step_rad {
        wrap_angle_pi(target_yaw)
    } else {
        wrap_angle_pi(current_yaw + delta.signum() * max_step_rad)
    }
}

/// Computes a smooth C2 horizontal flight speed envelope (`m/s`) over `[0, sustain_ms]`:
/// - First `55 ms`: soft ramp from `0.65 -> 1.0` (no instantaneous impulse snap on takeoff).
/// - Final `28%`: smooth C2 quintic ease-out from `1.0 -> 0.28` so momentum glides naturally into
///   touchdown or roll recovery instead of slamming into an abrupt velocity brake.
fn compute_smooth_flight_hspeed(base_speed: f32, elapsed_ms: u64, sustain_ms: u64) -> f32 {
    if !base_speed.is_finite() || base_speed <= 0.0 {
        return 0.0;
    }
    let dur = sustain_ms.max(120) as f32;
    let t = (elapsed_ms as f32 / dur).clamp(0.0, 1.0);
    let ramp_in_t = (elapsed_ms as f32 / 55.0).clamp(0.0, 1.0);
    let ramp_in = 0.65 + 0.35 * roll_anim::smootherstep(ramp_in_t);
    let ease_out = if t > 0.72 {
        let u = ((t - 0.72) / 0.28).clamp(0.0, 1.0);
        1.0 - 0.72 * roll_anim::smootherstep(u)
    } else {
        1.0
    };
    base_speed * ramp_in * ease_out
}

/// Computes damped linear velocity for arresting a Combat Roll's horizontal skid before stand-up.
fn compute_roll_arrest_velocity(vel: Vec3, scale: f32) -> Vec3 {
    let s = if scale.is_finite() {
        scale.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let vx = if vel.x.is_finite() { vel.x * s } else { 0.0 };
    let vy = if vel.y.is_finite() { vel.y * s } else { 0.0 };
    let vz = if vel.z.is_finite() { vel.z.min(0.0) } else { 0.0 };
    Vec3::new(vx, vy, vz)
}

/// Caps residual horizontal skid speed during Combat Roll's brief stand-up stabilization window.
/// Returns `Some(clamped)` if speed exceeds `max_hspeed`, or `None` if already settled.
fn compute_roll_stabilize_velocity(vel: Vec3, max_hspeed: f32) -> Option<Vec3> {
    if !vel.x.is_finite() || !vel.y.is_finite() || !max_hspeed.is_finite() || max_hspeed <= 0.0 {
        return None;
    }
    let h = Vec3::new(vel.x, vel.y, 0.0).length();
    if h <= max_hspeed {
        return None;
    }
    let k = max_hspeed / h;
    let vz = if vel.z.is_finite() { vel.z.min(0.0) } else { 0.0 };
    Some(Vec3::new(vel.x * k, vel.y * k, vz))
}

/// Direct raw pad reading from GTA VI's `PAD_DEVICES` static array (populated for DualSense, Xbox,
/// and runtime-emulated pads before `CControl` or ragdoll can disable any actions).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct RawGamePad {
    lt: f32,
    rt: f32,
    buttons: u32,
    connected: bool,
}

impl RawGamePad {
    /// Game pad button index 6 is A / Cross (`PAD_DEVICE_BUTTON_BITS`).
    fn a_down(&self) -> bool {
        self.connected && (self.buttons & (1 << 6)) != 0
    }
}

/// Aggregated Fire input reading across all detectors (for both shooting and end-of-dive logs).
#[derive(Clone, Copy, Debug, PartialEq)]
struct FireReading {
    active: bool,
    source: &'static str,
    raw_rt: f32,
    dis_atk: f32,
}

fn classify_fire_input(
    raw_rt: f32,
    dis_atk: f32,
    std_atk: bool,
    front_rt: bool,
    cursor_or_veh: bool,
    xinput_rt: u8,
) -> FireReading {
    let rt = if raw_rt.is_finite() {
        raw_rt.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dis = if dis_atk.is_finite() {
        dis_atk.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let source = if rt >= RAW_ANALOG_TRIGGER_FIRE {
        "pad_rt"
    } else if dis >= DISABLED_ATTACK_THRESHOLD {
        "dis_atk"
    } else if std_atk {
        "atk"
    } else if front_rt {
        "front_rt"
    } else if xinput_rt >= RAW_TRIGGER_FIRE {
        "xinput_rt"
    } else if cursor_or_veh {
        "cursor"
    } else {
        "none"
    };
    FireReading {
        active: source != "none",
        source,
        raw_rt: rt,
        dis_atk: dis,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DiveConfig {
    enabled: bool,
    aim_jump_mode: AimJumpMode,
    style: DiveStyle,
    ground_shoot: bool,
    slow_mo: SlowMoPreset,
    power: DivePower,
    dodge_iframes: bool,
}

impl Default for DiveConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            aim_jump_mode: AimJumpMode::AimJump,
            style: DiveStyle::ShootdodgeDive,
            ground_shoot: true,
            slow_mo: SlowMoPreset::Half,
            power: DivePower::Normal,
            dodge_iframes: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiveDirKind {
    Forward,
    Left,
    Right,
    Backward,
}

impl DiveDirKind {
    fn label(self) -> &'static str {
        match self {
            Self::Forward => "Forward",
            Self::Left => "Left",
            Self::Right => "Right",
            Self::Backward => "Backward",
        }
    }
}

/// Computes the unit horizontal world-space dive direction and cardinal classification from
/// gameplay camera yaw (radians, 0 = north, counter-clockwise) and stick/WASD movement axes
/// (`move_lr`: -1 left .. +1 right; `move_ud`: -1 forward/up .. +1 backward/down).
///
/// If movement input is inside the deadzone (`< 0.15`), defaults to diving forward along `cam_yaw`.
fn compute_dive_direction(cam_yaw: f32, move_lr: f32, move_ud: f32) -> (Vec3, DiveDirKind) {
    let [right, fwd, _] = math::basis(cam_yaw);
    let mut right_in = if move_lr.is_finite() {
        move_lr.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let mut fwd_in = if move_ud.is_finite() {
        (-move_ud).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let mag_sq = right_in * right_in + fwd_in * fwd_in;
    if mag_sq < 0.15 * 0.15 {
        right_in = 0.0;
        fwd_in = 1.0;
    }

    let raw = fwd * fwd_in + right * right_in;
    let len = raw.length();
    let dir = if len.is_finite() && len > 1e-5 {
        Vec3::new(raw.x / len, raw.y / len, 0.0)
    } else {
        Vec3::new(fwd.x, fwd.y, 0.0)
    };

    let kind = if right_in.abs() > fwd_in.abs() {
        if right_in >= 0.0 {
            DiveDirKind::Right
        } else {
            DiveDirKind::Left
        }
    } else if fwd_in >= 0.0 {
        DiveDirKind::Forward
    } else {
        DiveDirKind::Backward
    };

    (dir, kind)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DivePhase {
    Idle,
    Launching,
    Airborne,
    ProneShooting,
    StandUp,
    LandingRoll,
    Cooldown,
}

impl DivePhase {
    fn is_active(self) -> bool {
        matches!(
            self,
            Self::Launching
                | Self::Airborne
                | Self::ProneShooting
                | Self::StandUp
                | Self::LandingRoll
        )
    }
}

/// Live player input sampled during `ProneShooting` to decide whether to stay prone aiming/firing
/// on the ground or smoothly stand back up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ProneInput {
    /// Player is holding Aim (`L2/LT/RMB`) or Fire (`R2/RT/LMB`).
    holding_aim_or_fire: bool,
    /// Player tapped an explicit get-up trigger (Jump or Sprint).
    exit_pressed: bool,
    /// Player is pushing movement strongly (`|move| > 0.65`) to run out of prone.
    strong_move: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TickActions {
    phase: DivePhase,
    phase_progress: f32,
    overall_progress: f32,
    apply_launch_impulse: bool,
    sustain_airborne_factor: f32,
    iframes_active: bool,
    desired_time_scale: Option<f32>,
    restore_all: bool,
    allow_shooting: bool,
}

impl TickActions {
    const fn idle() -> Self {
        Self {
            phase: DivePhase::Idle,
            phase_progress: 0.0,
            overall_progress: 0.0,
            apply_launch_impulse: false,
            sustain_airborne_factor: 0.0,
            iframes_active: false,
            desired_time_scale: None,
            restore_all: false,
            allow_shooting: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DiveStateMachine {
    phase: DivePhase,
    started_ms: u64,
    last_tick_ms: u64,
    prone_started_ms: u64,
    prone_hold_ms: u64,
    prone_move_hold_ms: u64,
    standup_started_ms: u64,
    game_elapsed_ms: f32,
    current_time_scale: f32,
    cooldown_until_ms: u64,
    launch_applied: bool,
    dir: Vec3,
    dir_kind: DiveDirKind,
    style: DiveStyle,
    ground_shoot: bool,
    slow_mo: SlowMoPreset,
    power: DivePower,
    iframes_enabled: bool,
}

impl Default for DiveStateMachine {
    fn default() -> Self {
        Self {
            phase: DivePhase::Idle,
            started_ms: 0,
            last_tick_ms: 0,
            prone_started_ms: 0,
            prone_hold_ms: 0,
            prone_move_hold_ms: 0,
            standup_started_ms: 0,
            game_elapsed_ms: 0.0,
            current_time_scale: 1.0,
            cooldown_until_ms: 0,
            launch_applied: false,
            dir: Vec3::new(0.0, 1.0, 0.0),
            dir_kind: DiveDirKind::Forward,
            style: DiveStyle::ShootdodgeDive,
            ground_shoot: true,
            slow_mo: SlowMoPreset::Half,
            power: DivePower::Normal,
            iframes_enabled: true,
        }
    }
}

impl DiveStateMachine {
    fn phase(&self) -> DivePhase {
        self.phase
    }

    fn is_active(&self) -> bool {
        self.phase.is_active()
    }

    fn game_elapsed_ms(&self) -> u64 {
        self.game_elapsed_ms.max(0.0) as u64
    }

    fn prone_hold_ms(&self) -> u64 {
        self.prone_hold_ms
    }

    fn cooldown_remaining_ms(&self, now_ms: u64) -> u64 {
        if self.phase == DivePhase::Cooldown {
            self.cooldown_until_ms.saturating_sub(now_ms)
        } else {
            0
        }
    }

    /// Returns `true` if a new dive can be started right now.
    fn can_start(&mut self, now_ms: u64) -> bool {
        if self.phase == DivePhase::Cooldown && now_ms >= self.cooldown_until_ms {
            self.phase = DivePhase::Idle;
        }
        self.phase == DivePhase::Idle
    }

    /// Starts a new dive from `Idle`. Returns `Err(remaining_cooldown_ms)` if busy or on cooldown.
    fn start(
        &mut self,
        now_ms: u64,
        dir: Vec3,
        dir_kind: DiveDirKind,
        cfg: DiveConfig,
    ) -> core::result::Result<TickActions, u64> {
        if !self.can_start(now_ms) {
            return Err(self.cooldown_remaining_ms(now_ms));
        }
        self.phase = DivePhase::Launching;
        self.started_ms = now_ms;
        self.last_tick_ms = now_ms;
        self.prone_started_ms = 0;
        self.prone_hold_ms = 0;
        self.prone_move_hold_ms = 0;
        self.standup_started_ms = 0;
        self.game_elapsed_ms = 0.0;
        self.current_time_scale = cfg.slow_mo.scale().unwrap_or(1.0);
        self.launch_applied = false;
        self.dir = dir;
        self.dir_kind = dir_kind;
        self.style = cfg.style;
        self.ground_shoot = cfg.ground_shoot;
        self.slow_mo = cfg.slow_mo;
        self.power = cfg.power;
        self.iframes_enabled = cfg.dodge_iframes;
        Ok(self.tick_with_input(now_ms, ProneInput::default()))
    }

    /// Advances the state machine to `now_ms` with default (neutral) prone input.
    #[cfg(test)]
    fn tick(&mut self, now_ms: u64) -> TickActions {
        self.tick_with_input(now_ms, ProneInput::default())
    }

    /// Advances the state machine to `now_ms` and returns the actions for this tick.
    ///
    /// - Airborne phases progress in game-scaled time (`dt_real * time_scale`), bounded by
    ///   `MAX_REAL_DIVE_MS`.
    /// - `ProneShooting` (Shootdodge on landing when `ground_shoot` is ON) runs in real time,
    ///   ramping slow-mo smoothly back to `1.0x` and staying prone while the player holds Aim or
    ///   Fire (up to `MAX_PRONE_REAL_MS`).
    /// - `StandUp` smoothly blends the prone pose back to `0 deg` over `STANDUP_DURATION_MS`.
    fn tick_with_input(&mut self, now_ms: u64, prone_in: ProneInput) -> TickActions {
        match self.phase {
            DivePhase::Idle => TickActions::idle(),
            DivePhase::Cooldown => {
                if now_ms >= self.cooldown_until_ms {
                    self.phase = DivePhase::Idle;
                    TickActions::idle()
                } else {
                    TickActions {
                        phase: DivePhase::Cooldown,
                        ..TickActions::idle()
                    }
                }
            }
            DivePhase::ProneShooting => {
                let dt_real = now_ms.saturating_sub(self.last_tick_ms).min(MAX_TICK_DT_MS);
                self.last_tick_ms = now_ms;
                let prone_elapsed = now_ms.saturating_sub(self.prone_started_ms);
                self.prone_hold_ms = prone_elapsed;

                // Crawling while holding Aim or Fire must NEVER trigger the move-exit stand-up!
                // Only count strong movement toward standing up when neither Aim nor Fire is held.
                if prone_in.strong_move && !prone_in.holding_aim_or_fire {
                    self.prone_move_hold_ms = self.prone_move_hold_ms.saturating_add(dt_real);
                } else {
                    self.prone_move_hold_ms = 0;
                }

                // Ramp Bullet Time smoothly back to 1.0x as you settle onto the ground.
                let desired_time_scale = self.slow_mo.scale().and_then(|target| {
                    if prone_elapsed < PRONE_SLOWMO_RAMP_MS {
                        let t = (prone_elapsed as f32 / PRONE_SLOWMO_RAMP_MS as f32).clamp(0.0, 1.0);
                        Some((target + (1.0 - target) * t).clamp(0.05, 1.0))
                    } else {
                        None
                    }
                });
                self.current_time_scale = desired_time_scale.unwrap_or(1.0);

                let past_grace = prone_elapsed >= PRONE_GRACE_MS;
                let should_stand = prone_elapsed >= MAX_PRONE_REAL_MS
                    || prone_in.exit_pressed
                    || self.prone_move_hold_ms >= PRONE_MOVE_EXIT_MS
                    || (past_grace && !prone_in.holding_aim_or_fire);

                if should_stand {
                    self.phase = DivePhase::StandUp;
                    self.standup_started_ms = now_ms;
                    self.current_time_scale = 1.0;
                    return TickActions {
                        phase: DivePhase::StandUp,
                        phase_progress: 0.0,
                        overall_progress: 0.85,
                        apply_launch_impulse: false,
                        sustain_airborne_factor: 0.0,
                        iframes_active: false,
                        desired_time_scale: None,
                        restore_all: false,
                        allow_shooting: true,
                    };
                }

                TickActions {
                    phase: DivePhase::ProneShooting,
                    phase_progress: (prone_elapsed as f32 / MAX_PRONE_REAL_MS as f32).clamp(0.0, 1.0),
                    overall_progress: 0.75,
                    apply_launch_impulse: false,
                    sustain_airborne_factor: 0.0,
                    iframes_active: false,
                    desired_time_scale,
                    restore_all: false,
                    allow_shooting: true,
                }
            }
            DivePhase::StandUp => {
                self.last_tick_ms = now_ms;
                let stand_elapsed = now_ms.saturating_sub(self.standup_started_ms);
                self.current_time_scale = 1.0;
                if stand_elapsed >= STANDUP_DURATION_MS {
                    self.phase = DivePhase::Cooldown;
                    self.cooldown_until_ms = now_ms.saturating_add(COOLDOWN_DURATION_MS);
                    return TickActions {
                        phase: DivePhase::Cooldown,
                        phase_progress: 1.0,
                        overall_progress: 1.0,
                        apply_launch_impulse: false,
                        sustain_airborne_factor: 0.0,
                        iframes_active: false,
                        desired_time_scale: None,
                        restore_all: true,
                        allow_shooting: false,
                    };
                }
                let p = (stand_elapsed as f32 / STANDUP_DURATION_MS as f32).clamp(0.0, 1.0);
                TickActions {
                    phase: DivePhase::StandUp,
                    phase_progress: p,
                    overall_progress: 0.85 + 0.15 * p,
                    apply_launch_impulse: false,
                    sustain_airborne_factor: 0.0,
                    iframes_active: false,
                    desired_time_scale: None,
                    restore_all: false,
                    allow_shooting: true,
                }
            }
            DivePhase::Launching | DivePhase::Airborne | DivePhase::LandingRoll => {
                let real_elapsed = now_ms.saturating_sub(self.started_ms);
                let dt_real = now_ms.saturating_sub(self.last_tick_ms).min(MAX_TICK_DT_MS);
                self.last_tick_ms = now_ms;
                self.game_elapsed_ms += dt_real as f32 * self.current_time_scale;
                let elapsed = self.game_elapsed_ms as u64;
                let air_end = self.style.airborne_end_ms();
                let total = self.style.total_duration_ms();

                if real_elapsed >= MAX_REAL_DIVE_MS
                    || (self.style == DiveStyle::CombatRoll && elapsed >= total)
                {
                    self.phase = DivePhase::Cooldown;
                    self.current_time_scale = 1.0;
                    self.cooldown_until_ms = now_ms.saturating_add(COOLDOWN_DURATION_MS);
                    return TickActions {
                        phase: DivePhase::Cooldown,
                        phase_progress: 1.0,
                        overall_progress: 1.0,
                        apply_launch_impulse: false,
                        sustain_airborne_factor: 0.0,
                        iframes_active: false,
                        desired_time_scale: None,
                        restore_all: true,
                        allow_shooting: false,
                    };
                }

                // Shootdodge Dive landing transition: enter ProneShooting (if enabled) or StandUp.
                if self.style == DiveStyle::ShootdodgeDive && elapsed >= air_end {
                    if self.ground_shoot {
                        self.phase = DivePhase::ProneShooting;
                        self.prone_started_ms = now_ms;
                        self.prone_hold_ms = 0;
                        self.prone_move_hold_ms = 0;
                        return TickActions {
                            phase: DivePhase::ProneShooting,
                            phase_progress: 0.0,
                            overall_progress: 0.75,
                            apply_launch_impulse: false,
                            sustain_airborne_factor: 0.0,
                            iframes_active: false,
                            desired_time_scale: self.slow_mo.scale(),
                            restore_all: false,
                            allow_shooting: true,
                        };
                    } else {
                        self.phase = DivePhase::StandUp;
                        self.standup_started_ms = now_ms;
                        self.current_time_scale = 1.0;
                        return TickActions {
                            phase: DivePhase::StandUp,
                            phase_progress: 0.0,
                            overall_progress: 0.85,
                            apply_launch_impulse: false,
                            sustain_airborne_factor: 0.0,
                            iframes_active: false,
                            desired_time_scale: None,
                            restore_all: false,
                            allow_shooting: true,
                        };
                    }
                }

                let overall_progress = (elapsed as f32 / total as f32).clamp(0.0, 1.0);
                let iframes_active = self.iframes_enabled && elapsed < IFRAME_DURATION_MS;

                let desired_time_scale = self.slow_mo.scale().map(|target| {
                    let ramp_start = if self.style == DiveStyle::ShootdodgeDive && self.ground_shoot {
                        air_end
                    } else {
                        total.saturating_sub(SLOWMO_RAMP_OUT_MS)
                    };
                    if elapsed >= ramp_start && SLOWMO_RAMP_OUT_MS > 0 {
                        let t = ((elapsed - ramp_start) as f32 / SLOWMO_RAMP_OUT_MS as f32)
                            .clamp(0.0, 1.0);
                        (target + (1.0 - target) * t).clamp(0.05, 1.0)
                    } else {
                        target
                    }
                });
                self.current_time_scale = desired_time_scale.unwrap_or(1.0);

                if elapsed < LAUNCH_DURATION_MS {
                    self.phase = DivePhase::Launching;
                    let apply_launch = !self.launch_applied;
                    self.launch_applied = true;
                    let phase_progress = (elapsed as f32 / LAUNCH_DURATION_MS as f32).clamp(0.0, 1.0);
                    TickActions {
                        phase: DivePhase::Launching,
                        phase_progress,
                        overall_progress,
                        apply_launch_impulse: apply_launch,
                        sustain_airborne_factor: 0.0,
                        iframes_active,
                        desired_time_scale,
                        restore_all: false,
                        allow_shooting: true,
                    }
                } else if elapsed < air_end {
                    self.phase = DivePhase::Airborne;
                    let span = (air_end - LAUNCH_DURATION_MS).max(1);
                    let phase_progress =
                        ((elapsed - LAUNCH_DURATION_MS) as f32 / span as f32).clamp(0.0, 1.0);
                    let sustain = if phase_progress < 0.65 {
                        1.0 - (phase_progress / 0.65)
                    } else {
                        0.0
                    };
                    TickActions {
                        phase: DivePhase::Airborne,
                        phase_progress,
                        overall_progress,
                        apply_launch_impulse: false,
                        sustain_airborne_factor: sustain,
                        iframes_active,
                        desired_time_scale,
                        restore_all: false,
                        allow_shooting: true,
                    }
                } else {
                    self.phase = DivePhase::LandingRoll;
                    let span = (total - air_end).max(1);
                    let phase_progress = ((elapsed - air_end) as f32 / span as f32).clamp(0.0, 1.0);
                    TickActions {
                        phase: DivePhase::LandingRoll,
                        phase_progress,
                        overall_progress,
                        apply_launch_impulse: false,
                        sustain_airborne_factor: 0.0,
                        iframes_active,
                        desired_time_scale,
                        restore_all: false,
                        allow_shooting: true,
                    }
                }
            }
        }
    }

    /// Immediately aborts an active dive (on death, vehicle entry, water, disable, or unload)
    /// and signals full restoration of time scale and dodge i-frames.
    fn abort(&mut self, now_ms: u64, enter_cooldown: bool) -> TickActions {
        let was_active = self.is_active();
        self.current_time_scale = 1.0;
        if enter_cooldown && was_active {
            self.phase = DivePhase::Cooldown;
            self.cooldown_until_ms = now_ms.saturating_add(COOLDOWN_DURATION_MS);
        } else {
            self.phase = DivePhase::Idle;
            self.cooldown_until_ms = 0;
        }
        TickActions {
            phase: self.phase,
            phase_progress: 0.0,
            overall_progress: 0.0,
            apply_launch_impulse: false,
            sustain_airborne_factor: 0.0,
            iframes_active: false,
            desired_time_scale: None,
            restore_all: was_active,
            allow_shooting: false,
        }
    }
}

/// Evaluates whether the player is eligible to start a dive on land.
fn is_dive_eligible(
    alive: bool,
    in_vehicle: bool,
    vel_z: f32,
    ground_clearance: Option<f32>,
    in_water: bool,
) -> bool {
    if !alive || in_vehicle || in_water {
        return false;
    }
    if !vel_z.is_finite() || vel_z < MAX_FALL_SPEED_DOWN {
        return false;
    }
    match ground_clearance {
        Some(dist) => dist.is_finite() && dist <= MAX_GROUND_CLEARANCE_M,
        None => false,
    }
}

// ---------------------------------------------------------------------------
// VIper Launcher Key Bindings TOML seeding (`mods/viper_dive_and_shoot.toml`)
// ---------------------------------------------------------------------------

/// Seeds missing `[keys]` entry (`dive_shoot = "1"`) into `mods/viper_dive_and_shoot.toml`
/// so VIper Launcher's Key Bindings tab displays and lets users rebind `dive_shoot` alongside
/// `menu`. Never overwrites existing user bindings or `[mod]` settings.
fn seed_missing_keybindings_toml(existing: &str) -> Option<String> {
    let (mut cfg, _) = Config::parse(existing);
    let mut changed = false;
    if cfg.get("keys.dive_shoot").is_none() {
        cfg.set("keys.dive_shoot", DEFAULT_KEY_DIVE_SHOOT);
        changed = true;
    }
    changed.then(|| cfg.to_toml())
}

#[cfg(not(test))]
fn parent_wide_dir(dir: &[u16]) -> Option<Vec<u16>> {
    let mut len = dir.len();
    while len > 0 && (dir[len - 1] == b'\\' as u16 || dir[len - 1] == b'/' as u16) {
        len -= 1;
    }
    if len == 0 {
        return None;
    }
    let cut = dir[..len]
        .iter()
        .rposition(|&c| c == b'\\' as u16 || c == b'/' as u16)?;
    Some(dir[..=cut].to_vec())
}

#[cfg(not(test))]
fn seed_keybindings_in_dir(base_dir: &[u16]) {
    if base_dir.is_empty() {
        return;
    }
    let mods_dir = sys::WidePath::join(&[base_dir], "mods");
    if sys::file_attributes(&mods_dir).is_none() {
        return;
    }
    let toml_path = sys::WidePath::join(&[base_dir], "mods\\viper_dive_and_shoot.toml");
    let existing = sys::read_file(&toml_path, 64 * 1024)
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_default();
    if let Some(updated) = seed_missing_keybindings_toml(&existing) {
        let _ = sys::write_file_atomic(&toml_path, updated.as_bytes());
    }
}

#[cfg(not(test))]
fn ensure_launcher_keybindings_seeded() {
    let dir = sys::exe_dir();
    if dir.is_empty() {
        return;
    }
    seed_keybindings_in_dir(&dir);
    if let Some(parent) = parent_wide_dir(&dir) {
        let parent_dll = sys::WidePath::join(&[&parent], "mods\\viper_dive_and_shoot.dll");
        if sys::file_attributes(&parent_dll).is_some() {
            seed_keybindings_in_dir(&parent);
        }
    }
}

// ---------------------------------------------------------------------------
// Verified GTA VI 1.0.2.1 native wrappers (shooting + Euphoria FallOver dive)
// ---------------------------------------------------------------------------

#[cfg(not(test))]
#[derive(Clone, Copy)]
struct DisabledControlSites {
    get: usize,
    lookup: usize,
    resolve: usize,
    state: usize,
    val: usize,
}

struct Natives {
    resolved: bool,
    shoot_ignore_new: Option<usize>,
    shoot_ignore: Option<usize>,
    shoot_basic: Option<usize>,
    fall_over: Option<usize>,
    #[cfg(not(test))]
    ctrl_sites: Option<DisabledControlSites>,
}

impl Natives {
    const fn new() -> Self {
        Self {
            resolved: false,
            shoot_ignore_new: None,
            shoot_ignore: None,
            shoot_basic: None,
            fall_over: None,
            #[cfg(not(test))]
            ctrl_sites: None,
        }
    }

    fn ensure(&mut self) {
        if self.resolved {
            return;
        }
        self.resolved = true;
        // SAFETY: runs inside VIper's game hook on a verified patched image.
        let idx = unsafe { raw::index_running_game() };
        let find = |h: u64| {
            idx.binary_search_by_key(&h, |e| e.0)
                .ok()
                .map(|i| game_addr(idx[i].1))
        };
        self.shoot_ignore_new = find(HASH_SHOOT_IGNORE_ENTITY_NEW);
        self.shoot_ignore = find(HASH_SHOOT_IGNORE_ENTITY);
        self.shoot_basic = find(HASH_SHOOT_BASIC);
        self.fall_over = find(HASH_TASK_FALL_OVER);
        #[cfg(not(test))]
        {
            self.ctrl_sites = verify_disabled_control_sites();
        }
        #[cfg(not(test))]
        let ctrl_ok = self.ctrl_sites.is_some();
        #[cfg(test)]
        let ctrl_ok = false;
        viper::log!(
            "dive-and-shoot v{MOD_VERSION}: resolved shoot_new={} shoot_ignore={} shoot_basic={} fall_over={} dis_ctrl={}",
            self.shoot_ignore_new.is_some(),
            self.shoot_ignore.is_some(),
            self.shoot_basic.is_some(),
            self.fall_over.is_some(),
            ctrl_ok
        );
    }

    fn read_disabled_control_value(&mut self, ctrl: Control) -> f32 {
        #[cfg(not(test))]
        {
            self.ensure();
            let Some(sites) = self.ctrl_sites else {
                return 0.0;
            };
            read_disabled_control_value_impl(sites, ctrl.hash())
        }
        #[cfg(test)]
        {
            let _ = ctrl;
            0.0
        }
    }

    fn shoot_bullet(
        &mut self,
        from: Vec3,
        to: Vec3,
        damage: i32,
        weapon_hash: u32,
        owner: Handle,
    ) -> bool {
        self.ensure();
        if let Some(handler) = self.shoot_ignore_new {
            let mut a = Args::new();
            // MISC::SHOOT_SINGLE_BULLET_BETWEEN_COORDS_IGNORE_ENTITY_NEW (17 slots, 0 ret):
            // builds a CWeapon for `weapon_hash`, sets `owner` as firer, and calls CWeapon_FireWrapper.
            a.vec3(from)
                .vec3(to)
                .i32(damage)
                .bool(true)
                .u32(weapon_hash)
                .handle(owner)
                .bool(true)
                .f32(-1.0)
                .handle(owner)
                .bool(false)
                .i32(0)
                .i32(0)
                .handle(Handle::NONE);
            // SAFETY: handler resolved by verified GTA VI 1.0.2.1 hash `0x8BF8F9B5401A8A91`.
            unsafe { raw::invoke(handler, &a, 0) };
            return true;
        }
        if let Some(handler) = self.shoot_ignore {
            let mut a = Args::new();
            // MISC::SHOOT_SINGLE_BULLET_BETWEEN_COORDS_IGNORE_ENTITY (16 slots, 0 ret)
            a.vec3(from)
                .vec3(to)
                .i32(damage)
                .bool(true)
                .u32(weapon_hash)
                .handle(owner)
                .bool(true)
                .f32(-1.0)
                .bool(false)
                .handle(owner)
                .handle(Handle::NONE);
            // SAFETY: handler resolved by hash; 16-slot layout matches verified GTA VI 1.0.2.1 natives.
            unsafe { raw::invoke(handler, &a, 0) };
            return true;
        }
        if let Some(handler) = self.shoot_basic {
            let mut a = Args::new();
            // MISC::SHOOT_SINGLE_BULLET_BETWEEN_COORDS (12 slots, 0 ret)
            a.vec3(from)
                .vec3(to)
                .i32(damage)
                .bool(true)
                .u32(weapon_hash)
                .handle(owner)
                .bool(true)
                .f32(-1.0)
                .bool(false);
            // SAFETY: handler resolved by hash; 12-slot layout matches verified GTA VI 1.0.2.1 natives.
            unsafe { raw::invoke(handler, &a, 0) };
            return true;
        }
        false
    }
}

/// Estimates fire-rate interval (ms) and bullet damage from a weapon's display name / group.
fn weapon_cadence_and_damage(name_hint: &str) -> (u64, i32) {
    let lower = name_hint.to_ascii_lowercase();
    if lower.contains("shotgun") || lower.contains("pump") || lower.contains("sawed") {
        (520, 95)
    } else if lower.contains("sniper") || lower.contains("marksman") {
        (650, 140)
    } else if lower.contains("rpg") || lower.contains("launcher") || lower.contains("grenade") {
        (900, 180)
    } else if lower.contains("smg")
        || lower.contains("uzi")
        || lower.contains("mac")
        || lower.contains("mp5")
        || lower.contains("micro")
    {
        (95, 38)
    } else if lower.contains("rifle")
        || lower.contains("carbine")
        || lower.contains("ak")
        || lower.contains("mg")
        || lower.contains("lmg")
    {
        (115, 48)
    } else {
        // Pistols and general sidearms.
        (175, 45)
    }
}

// ---------------------------------------------------------------------------
// Muzzle position (read-only skeleton query)
// ---------------------------------------------------------------------------

/// Computes the world-space position of the ped's right hand (`SKEL_R_HAND`), if available.
fn right_hand_world_pos(ped: &Ped<'_>) -> Option<Vec3> {
    let skel = native_mesh::ped_skeleton(ped);
    if skel == 0 {
        return None;
    }
    let idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_R_HAND)?;
    if idx < 0 {
        return None;
    }
    // SAFETY: `skel` is a live `crSkeleton` returned by `ped_skeleton(ped)`.
    let view = unsafe { SkeletonBufferView::from_skeleton(skel)? };
    let obj = view.read_object(view.bone_to_slot(idx as usize)?)?;
    if !obj.trans[0].is_finite() || !obj.trans[1].is_finite() || !obj.trans[2].is_finite() {
        return None;
    }
    let ped_pos = ped.position().ok()?;
    let [right, fwd, up] = ped.basis().ok()?;
    Some(ped_pos + right * obj.trans[0] + fwd * obj.trans[1] + up * obj.trans[2])
}

// ---------------------------------------------------------------------------
// Runtime state, override restoration & combat shooting
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct SavedOverrides {
    can_ragdoll: bool,
    bullet_mult: f32,
    vehicle_mult: f32,
    fall_mult: f32,
    grazing_active: bool,
}

struct ModState {
    config: DiveConfig,
    sm: DiveStateMachine,
    natives: Natives,
    tick_task: Option<TaskId>,
    prev_jump_pressed: bool,
    /// Last time (ms) any aim signal was seen: pressing Jump/Cross can end the game's aim before
    /// the next tick reads it, so a short grace keeps the chord from being missed.
    last_aim_seen_ms: u64,
    slow_mo_applied: bool,
    saved_overrides: Option<SavedOverrides>,
    active_weapon: Option<Weapon>,
    last_custom_shot_ms: u64,
    dive_shots_fired: u32,
    dive_airborne_shots: u32,
    dive_ground_shots: u32,
    dive_cweapon_shots: u32,
    dive_fallback_shots: u32,
    dive_fire_attempts: u32,
    dive_max_rt: f32,
    dive_max_dis_atk: f32,
    dive_fire_src: &'static str,
    dive_last_wep_hash: u32,
    dive_pose_stage: u8,
    dive_axis_local: [f32; 3],
    dive_crawl_m: f32,
    last_crawl_ms: u64,
    last_aim_update_ms: u64,
    cached_weapon_cadence: (u32, u64, i32),
    /// The dive key as the player reads it (their binding, else the default).
    dive_key: String,
    /// Where the running dive started (for the end-of-dive log line).
    dive_start_pos: Option<Vec3>,
    /// Last "jump without aim" log line (rate limit).
    last_jump_no_aim_log_ms: u64,
    /// The running dive's flight / roll state.
    flight: Option<Flight>,
    /// Engine tag for the current/last dive or roll (`euphoria_dive` / `balanced_jump_ik` / `balanced_jump`).
    last_engine: &'static str,
    /// Last roll animation telemetry captured on clear (`(frames, peak_deg)`).
    last_roll_stats: (u64, f32),
}

impl ModState {
    fn new() -> Self {
        Self {
            config: DiveConfig::default(),
            sm: DiveStateMachine::default(),
            natives: Natives::new(),
            tick_task: None,
            prev_jump_pressed: false,
            last_aim_seen_ms: 0,
            slow_mo_applied: false,
            saved_overrides: None,
            active_weapon: None,
            last_custom_shot_ms: 0,
            dive_shots_fired: 0,
            dive_airborne_shots: 0,
            dive_ground_shots: 0,
            dive_cweapon_shots: 0,
            dive_fallback_shots: 0,
            dive_fire_attempts: 0,
            dive_max_rt: 0.0,
            dive_max_dis_atk: 0.0,
            dive_fire_src: "none",
            dive_last_wep_hash: 0,
            dive_pose_stage: 0,
            dive_axis_local: [-1.0, 0.0, 0.0],
            dive_crawl_m: 0.0,
            last_crawl_ms: 0,
            last_aim_update_ms: 0,
            cached_weapon_cadence: (0, 175, 45),
            dive_key: String::from(DEFAULT_KEY_DIVE_SHOOT),
            dive_start_pos: None,
            last_jump_no_aim_log_ms: 0,
            flight: None,
            last_engine: "none",
            last_roll_stats: (0, 0.0),
        }
    }

    fn load_store(&mut self, g: &Game<'_>) {
        let store = g.store();
        if let Some(v) = store.get_bool(KEY_ENABLED) {
            self.config.enabled = v;
        }
        if let Some(v) = store.get_i64(KEY_AIM_JUMP_MODE) {
            self.config.aim_jump_mode = AimJumpMode::from_u64(v.max(0) as u64);
        } else if let Some(v) = store.get_bool(KEY_AIM_JUMP) {
            self.config.aim_jump_mode = if v {
                AimJumpMode::AimJump
            } else {
                AimJumpMode::HotkeyOnly
            };
        }
        if let Some(v) = store.get_i64(KEY_STYLE) {
            self.config.style = DiveStyle::from_u64(v.max(0) as u64);
        }
        if let Some(v) = store.get_bool(KEY_GROUND_SHOOT) {
            self.config.ground_shoot = v;
        }
        if let Some(v) = store.get_i64(KEY_SLOW_MO) {
            self.config.slow_mo = SlowMoPreset::from_u64(v.max(0) as u64);
        }
        if let Some(v) = store.get_i64(KEY_POWER) {
            self.config.power = DivePower::from_u64(v.max(0) as u64);
        }
        if let Some(v) = store.get_bool(KEY_IFRAMES) {
            self.config.dodge_iframes = v;
        }
    }

    fn save_store(&self, g: &Game<'_>) {
        let store = g.store();
        let _ = store.set(KEY_ENABLED, self.config.enabled);
        let _ = store.set(KEY_AIM_JUMP, self.config.aim_jump_mode != AimJumpMode::HotkeyOnly);
        let _ = store.set(KEY_AIM_JUMP_MODE, self.config.aim_jump_mode.to_u64());
        let _ = store.set(KEY_STYLE, self.config.style.to_u64());
        let _ = store.set(KEY_GROUND_SHOOT, self.config.ground_shoot);
        let _ = store.set(KEY_SLOW_MO, self.config.slow_mo.to_u64());
        let _ = store.set(KEY_POWER, self.config.power.to_u64());
        let _ = store.set(KEY_IFRAMES, self.config.dodge_iframes);
        let _ = store.save();
    }

    fn cadence_and_damage(&mut self, g: &Game<'_>, weapon: Weapon) -> (u64, i32) {
        let h = weapon.hash();
        if self.cached_weapon_cadence.0 == h {
            return (self.cached_weapon_cadence.1, self.cached_weapon_cadence.2);
        }
        let mut res = (175u64, 45i32);
        for info in g.weapons() {
            if info.weapon == weapon {
                res = weapon_cadence_and_damage(&info.name);
                break;
            }
        }
        self.cached_weapon_cadence = (h, res.0, res.1);
        res
    }
}

fn control_active(g: &Game<'_>, c: Control) -> bool {
    controls::pressed(g, c) || controls::just_pressed(g, c) || controls::value(g, c) > 0.15
}

fn control_fired(g: &Game<'_>, c: Control) -> bool {
    control_active(g, c) || controls::just_released(g, c)
}

/// Detects Fire input across all runtime-independent layers:
/// 1. Direct `PAD_DEVICES` raw analog right trigger (`dev + 0x4C`, works on DualSense/Xbox across
///    every runtime even when `FallOver` disables `INPUT_ATTACK` and even when `INPUT_FRONTEND_RT`
///    / XInput / GameInput are inactive).
/// 2. GTA VI `CControl` disabled-bypass reader (`CTRL_VAL` flag `0x08`) on `INPUT_ATTACK` and
///    `INPUT_ATTACK2` (covers mouse LMB, custom keybinds, and pads while disabled by ragdoll).
/// 3. Standard combat & frontend actions plus XInput/GameInput fallback.
fn detect_fire_input(g: &Game<'_>, natives: &mut Natives) -> FireReading {
    let raw_rt = read_game_pad_raw().map_or(0.0, |p| p.rt);
    let dis_atk = natives
        .read_disabled_control_value(controls::ATTACK)
        .max(natives.read_disabled_control_value(CTRL_ATTACK2));
    let std_atk = control_fired(g, controls::ATTACK) || control_fired(g, CTRL_ATTACK2);
    let front_rt = control_fired(g, CTRL_FRONTEND_RT);
    let cursor_or_veh = control_fired(g, CTRL_CURSOR_ACCEPT) || control_fired(g, CTRL_VEH_ATTACK);
    let xinput_rt = viper::pad::read_game_pad(viper_rt::sys::now_ms()).right_trigger;
    classify_fire_input(raw_rt, dis_atk, std_atk, front_rt, cursor_or_veh, xinput_rt)
}

/// Whether the player counts as aiming: aiming now, or within [`AIM_GRACE_MS`] of the last aim
/// signal (`last_seen_ms == 0` means never).
fn aim_recent(aim_now: bool, last_seen_ms: u64, now_ms: u64) -> bool {
    aim_now || (last_seen_ms != 0 && now_ms.saturating_sub(last_seen_ms) <= AIM_GRACE_MS)
}

fn apply_dive_overrides(
    me: &Ped<'_>,
    st: &mut ModState,
    dive_active: bool,
    allow_ragdoll: bool,
    iframes_active: bool,
) {
    if dive_active {
        let saved = st.saved_overrides.get_or_insert_with(|| {
            let s = SavedOverrides {
                can_ragdoll: me.can_ragdoll().unwrap_or(true),
                bullet_mult: me.damage_multiplier(DamageType::BULLET).unwrap_or(1.0),
                vehicle_mult: me.damage_multiplier(DamageType::VEHICLE).unwrap_or(1.0),
                fall_mult: me.damage_multiplier(DamageType::FALL).unwrap_or(1.0),
                grazing_active: false,
            };
            // Shootdodge Dive requires ragdoll enabled for Euphoria `FallOver`; Combat Roll keeps
            // ragdoll strictly OFF so the character never stumbles or loses balance.
            let _ = me.set_can_ragdoll(allow_ragdoll);
            let _ = me.set_proof(DamageType::FALL, true);
            s
        });
        if iframes_active && !saved.grazing_active {
            let _ = me.set_proof(DamageType::BULLET, true);
            let _ = me.set_proof(DamageType::VEHICLE, true);
            saved.grazing_active = true;
        } else if !iframes_active && saved.grazing_active {
            let _ = me.set_damage_multiplier(DamageType::BULLET, saved.bullet_mult);
            let _ = me.set_damage_multiplier(DamageType::VEHICLE, saved.vehicle_mult);
            saved.grazing_active = false;
        }
    } else if let Some(saved) = st.saved_overrides.take() {
        let _ = me.set_can_ragdoll(saved.can_ragdoll);
        let _ = me.set_damage_multiplier(DamageType::BULLET, saved.bullet_mult);
        let _ = me.set_damage_multiplier(DamageType::VEHICLE, saved.vehicle_mult);
        let _ = me.set_damage_multiplier(DamageType::FALL, saved.fall_mult);
    }
}

fn restore_all_overrides(g: &Game<'_>, st: &mut ModState) {
    st.last_roll_stats = roll_anim::clear_with_stats();
    if st.slow_mo_applied {
        let _ = g.set_slow_motion(None);
        st.slow_mo_applied = false;
    }
    if let Ok(me) = g.player() {
        apply_dive_overrides(&me, st, false, true, false);
        if let Some(saved_wep) = st.active_weapon {
            if me.weapon_in_hand().ok().flatten().is_none()
                && me.has_weapon(saved_wep).unwrap_or(false)
            {
                let _ = me.select_weapon(saved_wep);
            }
        }
        // Return cleanly to standing combat posture if a dive ended in prone (2) or roll in crouch (1).
        if matches!(read_posture_mode(&me), Some(1 | 2)) {
            let _ = set_posture_mode(&me, 0, 0);
        }
    } else {
        st.saved_overrides = None;
    }
    st.active_weapon = None;
}

fn check_live_eligibility(g: &Game<'_>, me: &Ped<'_>) -> bool {
    let alive = me.death_state().is_ok_and(|d| d == DeathState::Alive);
    let in_vehicle = me.vehicle().ok().flatten().is_some();
    let Ok(pos) = me.position() else {
        return false;
    };
    let vel_z = me.velocity().map(|v| v.z).unwrap_or(0.0);
    let in_water = g
        .water_height(pos)
        .ok()
        .flatten()
        .is_some_and(|wz| pos.z <= wz + WATER_SURFACE_MARGIN_M);

    let ground_clearance = g
        .raycast(
            pos + Vec3::new(0.0, 0.0, 0.25),
            pos - Vec3::new(0.0, 0.0, 12.0),
            Hits::MAP | Hits::OBJECTS | Hits::VEHICLES,
            Some(&me.entity()),
        )
        .ok()
        .flatten()
        .map(|hit| (pos.z - hit.position.z).max(0.0));

    is_dive_eligible(alive, in_vehicle, vel_z, ground_clearance, in_water)
}

/// Hotkey path: starts a dive, logs the attempt, and tells the player why when it can't.
fn trigger_dive(g: &Game<'_>, state: &Rc<RefCell<ModState>>, notify_on_reject: bool) -> Result<()> {
    match start_dive(g, state) {
        Ok(()) => viper::log!("dive-and-shoot v{MOD_VERSION}: hotkey {} -> dive", state.borrow().dive_key),
        Err(why) => {
            viper::log!(
                "dive-and-shoot v{MOD_VERSION}: hotkey {} -> no dive: {why}",
                state.borrow().dive_key
            );
            if notify_on_reject {
                let msg = match why {
                    WHY_DISABLED => "Dive & Shoot is disabled in the mod menu.",
                    WHY_INELIGIBLE => "Dive & Shoot only works on solid ground on foot.",
                    _ => "",
                };
                if !msg.is_empty() {
                    let _ = g.notify(msg);
                }
            }
        }
    }
    Ok(())
}

const WHY_DISABLED: &str = "mod disabled in its menu";
const WHY_INELIGIBLE: &str = "not on solid ground on foot (vehicle, water, falling or dead)";
const WHY_BUSY: &str = "a dive is running or cooling down";
const WHY_NO_PLAYER: &str = "no player ped";

/// Starts a dive; `Err` says why not.
fn start_dive(g: &Game<'_>, state: &Rc<RefCell<ModState>>) -> core::result::Result<(), &'static str> {
    let cfg = state.borrow().config;
    if !cfg.enabled {
        return Err(WHY_DISABLED);
    }

    let me = g.player().map_err(|_| WHY_NO_PLAYER)?;
    if !check_live_eligibility(g, &me) {
        return Err(WHY_INELIGIBLE);
    }

    let cam = g.gameplay_camera();
    let move_lr = controls::value(g, controls::MOVE_LR);
    let move_ud = controls::value(g, controls::MOVE_UD);
    let (dir, dir_kind) = compute_dive_direction(cam.rotation.yaw, move_lr, move_ud);
    let now_ms = g.now_ms();

    let weapon_in_hand = me.weapon_in_hand().ok().flatten();
    let phys = cfg.power.physics(cfg.style);

    if !state.borrow_mut().sm.can_start(now_ms) {
        return Err(WHY_BUSY);
    }

    // Orient toward the live camera aim heading so torso & weapon stay aligned with your crosshair.
    if cam.rotation.yaw.is_finite() {
        let _ = me.set_heading(cam.rotation.yaw);
    }

    let is_balanced_roll = cfg.style == DiveStyle::CombatRoll;
    let engine_tag: &'static str;
    let mut shootdodge_axis_local = [-1.0f32, 0.0, 0.0];

    // Both styles keep Euphoria ragdoll strictly OFF (`allow_ragdoll = false`) so the character
    // never flails, stumbles off-balance, or enters helpless falling tasks.
    {
        let mut st = state.borrow_mut();
        apply_dive_overrides(&me, &mut st, true, false, cfg.dodge_iframes);
    }

    if is_balanced_roll {
        // Balanced Combat Roll: smooth blended crouch tuck (`immediate = 0` avoids frame-0 snap)
        // + eased low horizontal glide impulse, paired with our 8-tier athletic tucked 360-degree
        // roll across all 4 `crSkeleton_UpdateObjects` call sites.
        let _ = set_posture_mode(&me, 1, 0);
        let init_h = compute_smooth_flight_hspeed(phys.h_speed, 0, phys.sustain_game_ms);
        let _ = me.set_velocity(Vec3::new(dir.x * init_h, dir.y * init_h, phys.up_speed));
        let scale = cfg.slow_mo.scale().unwrap_or(1.0).max(0.2);
        let roll_real_ms = (phys.sustain_game_ms as f32 / scale) as u64;
        let ik_ok = roll_anim::start_combat_roll(&me, dir, roll_real_ms);
        engine_tag = if ik_ok {
            "balanced_roll_rigid4"
        } else {
            "balanced_roll"
        };
    } else {
        // Confident Max Payne 3 Shootdodge Dive: athletic low-arc horizontal leap in aiming stance
        // (zero Euphoria `FallOver` falling!) with smooth C2 tilt into the dive direction and
        // optional 360-degree Prone Ground Shooting on landing.
        let _ = set_posture_mode(&me, 0, 0);
        let init_h = compute_smooth_flight_hspeed(phys.h_speed, 0, phys.sustain_game_ms);
        let _ = me.set_velocity(Vec3::new(dir.x * init_h, dir.y * init_h, phys.up_speed));
        let axis_local = match dir_kind {
            DiveDirKind::Forward => roll_anim::local_axis_for_cardinal(0.0, 1.0),
            DiveDirKind::Right => roll_anim::local_axis_for_cardinal(1.0, 0.0),
            DiveDirKind::Left => roll_anim::local_axis_for_cardinal(-1.0, 0.0),
            DiveDirKind::Backward => roll_anim::local_axis_for_cardinal(0.0, -1.0),
        };
        shootdodge_axis_local = axis_local;
        let pose_ok = roll_anim::start_shootdodge_pose(
            &me,
            axis_local,
            SHOOTDODGE_AIR_ANGLE_RAD,
            SHOOTDODGE_AIR_DROP_Z,
            SHOOTDODGE_LAUNCH_BLEND_MS,
        );
        engine_tag = if pose_ok {
            "shootdodge_prone_rigid4"
        } else {
            "shootdodge_prone"
        };
    }

    let actions = {
        let mut st = state.borrow_mut();
        match st.sm.start(now_ms, dir, dir_kind, cfg) {
            Ok(act) => {
                st.active_weapon = weapon_in_hand;
                st.last_custom_shot_ms = 0;
                st.dive_shots_fired = 0;
                st.dive_airborne_shots = 0;
                st.dive_ground_shots = 0;
                st.dive_cweapon_shots = 0;
                st.dive_fallback_shots = 0;
                st.dive_fire_attempts = 0;
                st.dive_max_rt = 0.0;
                st.dive_max_dis_atk = 0.0;
                st.dive_fire_src = "none";
                st.dive_last_wep_hash = weapon_in_hand.map_or(0, Weapon::hash);
                st.dive_pose_stage = 0;
                st.dive_axis_local = shootdodge_axis_local;
                st.dive_crawl_m = 0.0;
                st.last_crawl_ms = now_ms;
                st.last_aim_update_ms = now_ms;
                st.last_engine = engine_tag;
                st.last_roll_stats = (0, 0.0);
                act
            }
            Err(_) => {
                roll_anim::clear();
                apply_dive_overrides(&me, &mut st, false, true, false);
                return Err(WHY_BUSY);
            }
        }
    };

    // Subtle tactile audio cue.
    let _ = audio::play_frontend(g, MENU_SOUNDS, SOUND_DIVE_WHOOSH);

    let mut st = state.borrow_mut();
    st.dive_start_pos = me.position().ok();
    st.flight = Some(Flight {
        balanced_roll: is_balanced_roll,
        sustain_done: false,
        arrest_done: false,
        max_dz: 0.0,
    });
    apply_tick_actions(g, &me, &mut st, actions, now_ms);
    viper::log!(
        "dive-and-shoot v{MOD_VERSION}: started {} ({}, engine={}) slow_mo={} power={}",
        cfg.style.label(),
        dir_kind.label(),
        engine_tag,
        cfg.slow_mo.label(),
        cfg.power.label()
    );
    Ok(())
}

fn try_dive_shoot(g: &Game<'_>, me: &Ped<'_>, st: &mut ModState, now_ms: u64) {
    // Always sample Fire sensors first so end-of-dive diagnostics capture raw RT / disabled attack
    // even if no firearm is held or cadence is cooling down.
    let fire = detect_fire_input(g, &mut st.natives);
    if fire.raw_rt > st.dive_max_rt {
        st.dive_max_rt = fire.raw_rt;
    }
    if fire.dis_atk > st.dive_max_dis_atk {
        st.dive_max_dis_atk = fire.dis_atk;
    }
    if fire.active && st.dive_fire_src == "none" {
        st.dive_fire_src = fire.source;
    }

    // Keep equipped firearm visible and active in hand throughout the dive & ground slide.
    let current_wep = me.weapon_in_hand().ok().flatten();
    if let Some(w) = current_wep {
        st.active_weapon = Some(w);
        st.dive_last_wep_hash = w.hash();
    } else if let Some(saved) = st.active_weapon {
        if me.has_weapon(saved).unwrap_or(false) {
            let _ = me.select_weapon(saved);
        }
    }

    let Some(weapon) = st.active_weapon else {
        return;
    };

    // Only fire firearms (weapons that use an ammo type).
    if me.ammo_type(weapon).ok().flatten().is_none() {
        return;
    }

    if !fire.active {
        return;
    }

    let (cadence_ms, damage) = st.cadence_and_damage(g, weapon);
    if now_ms.saturating_sub(st.last_custom_shot_ms) < cadence_ms {
        return;
    }

    // Respect ammo when infinite ammo is OFF.
    let inf_ammo = g.player().is_ok_and(|p| p.has_infinite_ammo());
    if !inf_ammo && me.has_weapon(weapon).unwrap_or(false) && me.ammo(weapon) == Ok(0) {
        return;
    }

    st.dive_fire_attempts = st.dive_fire_attempts.saturating_add(1);

    let cam = g.gameplay_camera();
    let cam_fwd = camera::direction(cam.rotation);
    let ray_start = cam.position + cam_fwd * 1.1;
    let ray_end = cam.position + cam_fwd * 180.0;

    let target = g
        .raycast(ray_start, ray_end, Hits::EVERYTHING, Some(&me.entity()))
        .ok()
        .flatten()
        .map(|h| h.position)
        .unwrap_or(cam.position + cam_fwd * 150.0);

    // Primary path: fire directly through GTA VI's native `CWeapon_FireFromArgs` on the player's
    // own right-hand `CWeapon` for authentic gunshot audio, muzzle flash, tracers, shell casings,
    // magazine consumption, and local-player hit/damage attribution.
    if fire_cweapon_direct(me, target) {
        st.last_custom_shot_ms = now_ms;
        st.dive_cweapon_shots = st.dive_cweapon_shots.saturating_add(1);
        st.dive_shots_fired = st.dive_shots_fired.saturating_add(1);
        if st.sm.phase() == DivePhase::ProneShooting {
            st.dive_ground_shots = st.dive_ground_shots.saturating_add(1);
        } else {
            st.dive_airborne_shots = st.dive_airborne_shots.saturating_add(1);
        }
        return;
    }

    // Fallback path (e.g. if magazine emptied mid-dive with reserve ammo remaining, or gun object
    // momentarily unavailable): fire via verified owned bullet native and consume 1 round.
    let ped_pos = me.position().ok();
    let muzzle = match (right_hand_world_pos(me), ped_pos) {
        (Some(hand_pos), Some(p)) if hand_pos.distance(p) <= 2.5 => hand_pos + cam_fwd * 0.35,
        (Some(hand_pos), None) => hand_pos + cam_fwd * 0.35,
        (_, Some(p)) => p + Vec3::new(0.0, 0.0, 0.45) + cam_fwd * 0.55,
        (None, None) => return,
    };

    let Ok(owner) = me.entity().handle() else {
        return;
    };

    if st
        .natives
        .shoot_bullet(muzzle, target, damage, weapon.hash(), owner)
    {
        if !inf_ammo && me.has_weapon(weapon).unwrap_or(false) {
            if let Ok(ammo) = me.ammo(weapon) {
                let _ = me.set_ammo(weapon, ammo.saturating_sub(1));
            }
        }
        st.last_custom_shot_ms = now_ms;
        st.dive_fallback_shots = st.dive_fallback_shots.saturating_add(1);
        st.dive_shots_fired = st.dive_shots_fired.saturating_add(1);
        if st.sm.phase() == DivePhase::ProneShooting {
            st.dive_ground_shots = st.dive_ground_shots.saturating_add(1);
        } else {
            st.dive_airborne_shots = st.dive_airborne_shots.saturating_add(1);
        }
    }
}

fn apply_tick_actions(
    g: &Game<'_>,
    me: &Ped<'_>,
    st: &mut ModState,
    act: TickActions,
    now_ms: u64,
) {
    if act.restore_all {
        restore_all_overrides(g, st);
        return;
    }

    // Both Shootdodge Dive and Combat Roll keep ragdoll strictly OFF so the character stays
    // confident and controlled (no helpless falling or off-balance stumble).
    apply_dive_overrides(me, st, act.phase.is_active(), false, act.iframes_active);

    // Apply slow-mo if requested; restore if not.
    if let Some(scale) = act.desired_time_scale {
        if g.set_slow_motion(Some(scale)).is_ok() {
            st.slow_mo_applied = true;
        }
    } else if st.slow_mo_applied {
        let _ = g.set_slow_motion(None);
        st.slow_mo_applied = false;
    }

    // Advance balanced horizontal flight, rigid pose blending, prone crawling, and 360 aim tracking.
    if act.phase.is_active() {
        fly_step(g, me, st, now_ms);
    }

    // Shoot while diving, prone on the ground, and rolling.
    if act.allow_shooting {
        try_dive_shoot(g, me, st, now_ms);
    }
}

// ---------------------------------------------------------------------------
// Verified GTA VI 1.0.2.1 posture helpers
// ---------------------------------------------------------------------------

/// `CPed` entity ID offset (`ecs_id = *(ped + 0x9C)`).
#[cfg(not(test))]
const ENT_ID_OFFSET: usize = 0x9C;

/// `GetPedPostureComponent_ById` (`0x144D9F7C0`) and `PedPosture_SetMode` (`0x140A00F00`):
/// reads current posture (`0` stand, `1` crouch, `2` prone) and smoothly returns to standing after
/// a roll or dive completes.
#[cfg(not(test))]
const GET_POSTURE_RVA: u32 = 0x04D9_F7C0;
#[cfg(not(test))]
const GET_POSTURE_SIG: [u8; 16] = [
    0x89, 0xC8, 0x25, 0x00, 0x00, 0x3E, 0x00, 0x3D, 0x00, 0x00, 0x06, 0x00, 0x75, 0x3A, 0x81,
    0xE1,
];
#[cfg(not(test))]
const SET_POSTURE_MODE_RVA: u32 = 0x00A0_0F00;
#[cfg(not(test))]
const SET_POSTURE_MODE_SIG: [u8; 16] = [
    0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x44, 0x89, 0xCD, 0x44, 0x89, 0xC3, 0x89,
    0xD7,
];

#[cfg(not(test))]
fn verify_site(rva: u32, sig: &[u8]) -> Option<usize> {
    let at = game_addr(rva);
    let r = sys::query(at)?;
    if !r.readable() || at.checked_add(sig.len())? > r.base.checked_add(r.size)? {
        return None;
    }
    // SAFETY: committed, readable, and within queried region bounds.
    let code = unsafe { core::slice::from_raw_parts(at as *const u8, sig.len()) };
    (code == sig).then_some(at)
}

#[cfg(not(test))]
fn ped_ecs_id(me: &Ped<'_>) -> Option<u32> {
    let ped = me.entity().address();
    if ped < 0x10000 {
        return None;
    }
    let addr = ped.checked_add(ENT_ID_OFFSET)?;
    let r = sys::query(addr)?;
    if !r.readable() || addr.checked_add(4)? > r.base.checked_add(r.size)? {
        return None;
    }
    // SAFETY: `ped` is a live player CPed and `addr..addr+4` is committed and readable.
    Some(unsafe { (addr as *const u32).read() })
}

#[cfg(not(test))]
fn posture_component(me: &Ped<'_>) -> Option<usize> {
    let at = verify_site(GET_POSTURE_RVA, &GET_POSTURE_SIG)?;
    let ecs_id = ped_ecs_id(me)?;
    // SAFETY: prologue verified; `ecs_id` is the live player ped on the game thread.
    let comp = unsafe {
        let get_p: extern "C" fn(u32) -> usize = core::mem::transmute(at);
        get_p(ecs_id)
    };
    (comp >= 0x10000).then_some(comp)
}

#[cfg(not(test))]
fn read_posture_mode(me: &Ped<'_>) -> Option<u32> {
    let comp = posture_component(me)?;
    let addr = comp.checked_add(0x18)?;
    let r = sys::query(addr)?;
    if !r.readable() || addr.checked_add(4)? > r.base.checked_add(r.size)? {
        return None;
    }
    // SAFETY: `comp + 0x18` is committed and readable.
    Some(unsafe { (addr as *const u32).read() })
}

#[cfg(test)]
fn read_posture_mode(_me: &Ped<'_>) -> Option<u32> {
    None
}

#[cfg(not(test))]
fn set_posture_mode(me: &Ped<'_>, mode: u32, immediate: u8) -> bool {
    let Some(at) = verify_site(SET_POSTURE_MODE_RVA, &SET_POSTURE_MODE_SIG) else {
        return false;
    };
    let Some(comp) = posture_component(me) else {
        return false;
    };
    // SAFETY: prologue verified; `comp` is a live `CPedPostureComponent` on the game thread.
    unsafe {
        let set_mode: extern "C" fn(usize, u32, u8, i32) = core::mem::transmute(at);
        set_mode(comp, mode, immediate, 0);
    }
    true
}

#[cfg(test)]
fn set_posture_mode(_me: &Ped<'_>, _mode: u32, _immediate: u8) -> bool {
    false
}

/// `CWeapon_FireFromArgs(CWeapon*, FireArgs*, outHit, fireType)` (`0x140E0A0A0`) and right-hand
/// weapon lookup (`PED_WEAPON_MGR_COMPONENT` `0x144F3A1D0`, `EQUIP_SLOTS_GET_CWEAPON` `0x1450975B0`,
/// `EQUIP_COMPONENT` `0x1450E1520`): fires one real round from the player's actual equipped gun
/// with native gunshot audio, muzzle flash, shell casings, tracer, and damage attribution.
#[cfg(not(test))]
const CWEAPON_FIRE_FROM_ARGS_RVA: u32 = 0x00E0_A0A0;
#[cfg(not(test))]
const CWEAPON_FIRE_FROM_ARGS_SIG: [u8; 12] = [
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0x38, 0x02, 0x00, 0x00,
];
#[cfg(not(test))]
const PED_WEAPON_MGR_RVA: u32 = 0x04F3_A1D0;
#[cfg(not(test))]
const PED_WEAPON_MGR_SIG: [u8; 16] = [
    0x89, 0xC8, 0x25, 0x00, 0x00, 0x3E, 0x00, 0x3D, 0x00, 0x00, 0x06, 0x00, 0x75, 0x3A, 0x81,
    0xE1,
];
#[cfg(not(test))]
const EQUIP_SLOTS_GET_CWEAPON_RVA: u32 = 0x0509_75B0;
#[cfg(not(test))]
const EQUIP_SLOTS_GET_CWEAPON_SIG: [u8; 16] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0xE8, 0xC2, 0x00, 0x00, 0x00, 0x48,
    0x85,
];
#[cfg(not(test))]
const EQUIP_COMPONENT_RVA: u32 = 0x050E_1520;
#[cfg(not(test))]
const EQUIP_COMPONENT_SIG: [u8; 16] = [
    0x89, 0xC8, 0x25, 0x00, 0x00, 0x3E, 0x00, 0x3D, 0x00, 0x00, 0x06, 0x00, 0x75, 0x3A, 0x81,
    0xE1,
];
#[cfg(not(test))]
const WEAPON_MGR_EQUIP_SLOTS: usize = 0x1410;
#[cfg(not(test))]
const C25_CURRENT_RIGHT: usize = 0x88;

#[cfg(not(test))]
fn rd_u8_checked(addr: usize) -> Option<u8> {
    if addr < 0x10000 {
        return None;
    }
    let r = sys::query(addr)?;
    if !r.readable() || addr.checked_add(1)? > r.base.checked_add(r.size)? {
        return None;
    }
    // SAFETY: committed, readable, and within queried region bounds.
    Some(unsafe { (addr as *const u8).read() })
}

#[cfg(not(test))]
fn rd_u32_checked(addr: usize) -> Option<u32> {
    if addr < 0x10000 {
        return None;
    }
    let r = sys::query(addr)?;
    if !r.readable() || addr.checked_add(4)? > r.base.checked_add(r.size)? {
        return None;
    }
    // SAFETY: committed, readable, and within queried region bounds.
    Some(unsafe { (addr as *const u32).read() })
}

#[cfg(not(test))]
fn rd_usize_checked(addr: usize) -> Option<usize> {
    if addr < 0x10000 {
        return None;
    }
    let r = sys::query(addr)?;
    if !r.readable() || addr.checked_add(8)? > r.base.checked_add(r.size)? {
        return None;
    }
    // SAFETY: committed, readable, and within queried region bounds.
    Some(unsafe { (addr as *const usize).read() })
}

#[cfg(not(test))]
fn fire_cweapon_direct(me: &Ped<'_>, target: Vec3) -> bool {
    let ped = me.entity().address();
    if ped < 0x10000 {
        return false;
    }
    let Some(ecs_id) = ped_ecs_id(me) else {
        return false;
    };
    let Some(wm_at) = verify_site(PED_WEAPON_MGR_RVA, &PED_WEAPON_MGR_SIG) else {
        return false;
    };
    let Some(cw_at) = verify_site(EQUIP_SLOTS_GET_CWEAPON_RVA, &EQUIP_SLOTS_GET_CWEAPON_SIG) else {
        return false;
    };
    let Some(fire_at) = verify_site(CWEAPON_FIRE_FROM_ARGS_RVA, &CWEAPON_FIRE_FROM_ARGS_SIG) else {
        return false;
    };
    let Some(c25_at) = verify_site(EQUIP_COMPONENT_RVA, &EQUIP_COMPONENT_SIG) else {
        return false;
    };

    #[repr(C, align(16))]
    struct Buf([u8; 0x200]);
    #[repr(C, align(16))]
    struct F4([f32; 4]);

    // SAFETY: all 4 engine entry points passed prologue verification; `ped`/`ecs_id` belong to the
    // live local player ped on the game thread.
    unsafe {
        let mgr_of: extern "C" fn(u32) -> usize = core::mem::transmute(wm_at);
        let cwf: extern "C" fn(usize, u32) -> usize = core::mem::transmute(cw_at);
        let wm = mgr_of(ecs_id);
        let w = if wm >= 0x10000 {
            cwf(wm + WEAPON_MGR_EQUIP_SLOTS, 0)
        } else {
            0
        };
        if w < 0x10000 {
            return false;
        }
        let c25_of: extern "C" fn(u32) -> usize = core::mem::transmute(c25_at);
        let c25 = c25_of(ecs_id);
        let rec = if c25 >= 0x10000 {
            rd_usize_checked(c25 + C25_CURRENT_RIGHT).unwrap_or(0)
        } else {
            0
        };
        let obj_handle = if rec >= 0x10000 {
            rd_u32_checked(rec + 0x18).unwrap_or(0x1FFFF)
        } else {
            0x1FFFF
        };

        let tgt = F4([target.x, target.y, target.z, 0.0]);
        let mut a = Buf([0u8; 0x200]);
        let mut w32 = |off: usize, v: u32| a.0[off..off + 4].copy_from_slice(&v.to_le_bytes());
        w32(0x24, 1.0f32.to_bits());
        w32(0x28, (-1.0f32).to_bits());
        w32(0x30, 0xFFFF_FFFF);
        w32(0x34, 0x3C80_80EE);
        w32(0x38, 0xFFFF_FFFF);
        w32(0x3C, 0xFFFF_FFFF);
        w32(0x48, 0x4200_0002);
        w32(0x4C, 1);
        w32(0xA0, obj_handle);
        w32(0xA4, 0xFFFF_0013);
        w32(0xC4, 0xFFFF_FFFF);
        w32(0xC8, 0xFFFF_FFFF);
        w32(0xCC, 1);
        w32(0xD0, 0xFFFF_FFFF);
        w32(0xD4, 0x003F_FFFF);
        w32(0xD8, 4);
        w32(0xDC, 0xC200_0001);
        w32(0xE8, (-1.0f32).to_bits());
        w32(0xEC, 250.5f32.to_bits());
        w32(0xF0, 0xFF7F_FFFF);
        w32(0xF8, 1.0f32.to_bits());
        w32(0xFC, (-1.0f32).to_bits());
        a.0[0x50..0x58].copy_from_slice(&(ped as u64).to_le_bytes());
        a.0[0x78..0x80].copy_from_slice(&(&tgt as *const F4 as u64).to_le_bytes());
        let mut out = Buf([0u8; 0x200]);
        let fire: extern "C" fn(usize, *mut Buf, *mut Buf, u32) -> u64 =
            core::mem::transmute(fire_at);
        (fire(w, &mut a, &mut out, 0) & 0xFF) != 0
    }
}

#[cfg(test)]
fn fire_cweapon_direct(_me: &Ped<'_>, _target: Vec3) -> bool {
    false
}

/// Verified GTA VI 1.0.2.1 static `PAD_DEVICES` layout (`PadDevice::Update` `0x1407A4150` ->
/// `SetAnalogTrigger` `0x14439EEF0` writes `left_trigger` at `+0x48` and `right_trigger` at `+0x4C`).
#[cfg(not(test))]
const PAD_DEVICES_RVA: u32 = 0x09AB_1CE0;
#[cfg(not(test))]
const PAD_DEVICE_COUNT: usize = 4;
#[cfg(not(test))]
const PAD_DEVICE_STRIDE: usize = 0x4B0;
#[cfg(not(test))]
const PAD_DEVICE_VTABLE_RVA: u32 = 0x065F_1CC0;
#[cfg(not(test))]
const PAD_DEVICE_CONNECTED: usize = 0x28;
#[cfg(not(test))]
const PAD_DEVICE_LT: usize = 0x48;
#[cfg(not(test))]
const PAD_DEVICE_RT: usize = 0x4C;
#[cfg(not(test))]
const PAD_DEVICE_BUTTONS: usize = 0x4A8;

/// Reads raw hardware triggers (`lt`, `rt` in `0.0..=1.0`) and buttons directly from GTA VI's
/// `PAD_DEVICES` array (populated by the runtime before `CControl` or ragdoll disables anything).
#[cfg(not(test))]
fn read_game_pad_raw() -> Option<RawGamePad> {
    let vtable = game_addr(PAD_DEVICE_VTABLE_RVA);
    let base = game_addr(PAD_DEVICES_RVA);
    let mut out = RawGamePad::default();
    for i in 0..PAD_DEVICE_COUNT {
        let dev = base.checked_add(i * PAD_DEVICE_STRIDE)?;
        let Some(r) = sys::query(dev) else {
            continue;
        };
        let Some(end) = dev.checked_add(PAD_DEVICE_STRIDE) else {
            continue;
        };
        let Some(r_end) = r.base.checked_add(r.size) else {
            continue;
        };
        if !r.readable() || end > r_end {
            continue;
        }
        // SAFETY: `dev..dev+0x4B0` is verified committed & readable; vtable check validates the
        // `PadDevice` instance before reading connected/trigger/button fields.
        unsafe {
            if core::ptr::read_volatile(dev as *const usize) != vtable {
                continue;
            }
            if core::ptr::read_volatile((dev + PAD_DEVICE_CONNECTED) as *const u8) != 1 {
                continue;
            }
            let lt_raw = core::ptr::read_volatile((dev + PAD_DEVICE_LT) as *const f32);
            let rt_raw = core::ptr::read_volatile((dev + PAD_DEVICE_RT) as *const f32);
            let btns = core::ptr::read_volatile((dev + PAD_DEVICE_BUTTONS) as *const u32);
            let lt = if lt_raw.is_finite() {
                lt_raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let rt = if rt_raw.is_finite() {
                rt_raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            out.connected = true;
            if lt > out.lt {
                out.lt = lt;
            }
            if rt > out.rt {
                out.rt = rt;
            }
            out.buttons |= btns;
        }
    }
    out.connected.then_some(out)
}

#[cfg(test)]
fn read_game_pad_raw() -> Option<RawGamePad> {
    None
}

/// Verified GTA VI 1.0.2.1 `CControl` disabled-bypass query (`CTRL_VAL` flag `0x08` ignores
/// control disable flags set by Euphoria `FallOver`, covering mouse LMB, keybinds, and pads).
#[cfg(not(test))]
const CTRL_GET_RVA: u32 = 0x00B1_B030;
#[cfg(not(test))]
const CTRL_GET_SIG: [u8; 12] = [
    0x83, 0xF9, 0x01, 0x74, 0x0B, 0x85, 0xC9, 0x75, 0x0E, 0xB1, 0x01, 0xE9,
];
#[cfg(not(test))]
const CTRL_LOOKUP_RVA: u32 = 0x00B1_B050;
#[cfg(not(test))]
const CTRL_LOOKUP_SIG: [u8; 12] = [
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xD6,
];
#[cfg(not(test))]
const CTRL_RESOLVE_RVA: u32 = 0x0501_BDA0;
#[cfg(not(test))]
const CTRL_RESOLVE_SIG: [u8; 12] = [
    0x56, 0x48, 0x83, 0xEC, 0x20, 0x44, 0x89, 0xC8, 0x44, 0x0F, 0xB6, 0x4C,
];
#[cfg(not(test))]
const CTRL_STATE_RVA: u32 = 0x0501_BC50;
#[cfg(not(test))]
const CTRL_STATE_SIG: [u8; 12] = [
    0x48, 0x85, 0xC9, 0x74, 0x0D, 0xF6, 0x81, 0x58, 0x01, 0x00, 0x00, 0x02,
];
#[cfg(not(test))]
const CTRL_VAL_RVA: u32 = 0x04DB_8640;
#[cfg(not(test))]
const CTRL_VAL_SIG: [u8; 12] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCF, 0x44, 0x89, 0xC6,
];

#[cfg(not(test))]
fn verify_disabled_control_sites() -> Option<DisabledControlSites> {
    Some(DisabledControlSites {
        get: verify_site(CTRL_GET_RVA, &CTRL_GET_SIG)?,
        lookup: verify_site(CTRL_LOOKUP_RVA, &CTRL_LOOKUP_SIG)?,
        resolve: verify_site(CTRL_RESOLVE_RVA, &CTRL_RESOLVE_SIG)?,
        state: verify_site(CTRL_STATE_RVA, &CTRL_STATE_SIG)?,
        val: verify_site(CTRL_VAL_RVA, &CTRL_VAL_SIG)?,
    })
}

#[cfg(not(test))]
fn read_disabled_control_value_impl(sites: DisabledControlSites, ctrl_hash: u32) -> f32 {
    // SAFETY: all 5 function prologues verified once via `verify_site`; every dereferenced pointer
    // on `CControl` and `action_state` is bounds-checked via `rd_*_checked` before passing into
    // `CTRL_RESOLVE` / `CTRL_VAL` on the game thread.
    unsafe {
        let get_ctrl: extern "C" fn(i32) -> usize = core::mem::transmute(sites.get);
        let c = get_ctrl(0);
        if c < 0x10000 {
            return 0.0;
        }
        let Some(arr_ptr) = rd_usize_checked(c.wrapping_add(0x308)) else {
            return 0.0;
        };
        let Some(arr_flag) = rd_u8_checked(c.wrapping_add(0x2A45)) else {
            return 0.0;
        };
        if arr_ptr < 0x10000 {
            return 0.0;
        }
        let lookup: extern "C" fn(usize, *mut [u8; 4], u32) = core::mem::transmute(sites.lookup);
        let mut slot = [0u8; 4];
        lookup(c.wrapping_add(0x2C0), &mut slot, ctrl_hash);
        let idx = u16::from_le_bytes([slot[0], slot[1]]) as u32;
        let flag = slot[2];

        let resolve: extern "C" fn(usize, u8, *mut usize, u32, u8) =
            core::mem::transmute(sites.resolve);
        let mut action = 0usize;
        resolve(arr_ptr, arr_flag, &mut action, idx, flag);

        let get_state: extern "C" fn(usize) -> usize = core::mem::transmute(sites.state);
        let state = get_state(action);
        if state < 0x10000 {
            return 0.0;
        }
        let get_val: extern "C" fn(usize, u32, u32) -> f32 = core::mem::transmute(sites.val);
        // Flag bit 3 (`0x08`): read raw action value even while the action is disabled.
        let v = get_val(state, 0, 0x08);
        if v.is_finite() {
            v.abs().clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Live horizontal flight tracking for an active Shootdodge Dive or balanced Combat Roll.
#[derive(Clone, Copy, Debug)]
struct Flight {
    /// `true` for balanced non-ragdoll Combat Roll, `false` for Max Payne 3 Shootdodge + Prone.
    balanced_roll: bool,
    /// Horizontal sustain window finished (elapsed or stopped by a wall/obstacle).
    sustain_done: bool,
    /// Arrest & transition applied at end of sustain.
    arrest_done: bool,
    /// Peak vertical offset above dive start (m), for end-of-dive telemetry.
    max_dz: f32,
}

fn fly_step(g: &Game<'_>, me: &Ped<'_>, st: &mut ModState, now_ms: u64) {
    let Some(mut f) = st.flight else { return };
    if let (Some(start), Ok(pos)) = (st.dive_start_pos, me.position()) {
        let dz = pos.z - start.z;
        if dz.is_finite() && dz > f.max_dz {
            f.max_dz = dz;
        }
    }

    let phys = st.sm.power.physics(st.sm.style);
    let game_elapsed = st.sm.game_elapsed_ms();
    let v = me.velocity().unwrap_or(Vec3::ZERO);
    let dir = Vec3::new(st.sm.dir.x, st.sm.dir.y, 0.0);

    if f.balanced_roll {
        let roll_dur = phys.sustain_game_ms.max(150);
        // Let the visual 360-degree rigid roll complete smoothly across the full roll window even
        // if horizontal ground-carry arrests slightly earlier (zero visual snap on landing).
        let progress = (game_elapsed as f32 / roll_dur as f32).clamp(0.0, 1.0);
        let scale = st.sm.slow_mo.scale().unwrap_or(1.0);
        roll_anim::sync_roll_progress(me, progress, scale, roll_dur);
        if f.sustain_done {
            // Post-roll stabilization: keep feet planted and residual slide capped so the player
            // stays 100% upright and ready to aim/fire immediately.
            if game_elapsed < phys.sustain_game_ms.saturating_add(ROLL_STABILIZE_GAME_MS) {
                if let Some(clamped) = compute_roll_stabilize_velocity(v, ROLL_STABILIZE_MAX_HSPEED)
                {
                    let _ = me.set_velocity(clamped);
                }
            }
            st.flight = Some(f);
            return;
        }

        let blocked = wall_ahead(g, me, dir);
        if game_elapsed >= phys.sustain_game_ms || blocked {
            f.sustain_done = true;
            if !f.arrest_done {
                f.arrest_done = true;
                let _ = me.set_velocity(compute_roll_arrest_velocity(v, ROLL_ARREST_VEL_SCALE));
                let _ = set_posture_mode(me, 0, 0);
                let cam = g.gameplay_camera();
                if cam.rotation.yaw.is_finite() {
                    let cur_yaw = me.heading().unwrap_or(cam.rotation.yaw);
                    let next_yaw = smooth_heading_toward(cur_yaw, cam.rotation.yaw, MAX_HEADING_STEP_RAD);
                    let _ = me.set_heading(next_yaw);
                }
            }
            st.flight = Some(f);
            return;
        }

        // Low-profile horizontal crouch glide: tiny initial micro-lift breaks static ground
        // friction cleanly across all 4 directions, with smooth C2 ease-in & ease-out velocity.
        const ROLL_LIFT_MS: u64 = 85;
        let vz = if game_elapsed < ROLL_LIFT_MS {
            phys.up_speed * (1.0 - (game_elapsed as f32 / ROLL_LIFT_MS as f32) * 0.5)
        } else {
            v.z.min(0.15)
        };
        let cur_h = compute_smooth_flight_hspeed(phys.h_speed, game_elapsed, phys.sustain_game_ms);
        let _ = me.set_velocity(Vec3::new(dir.x * cur_h, dir.y * cur_h, vz));
        st.flight = Some(f);
        return;
    }

    // Confident Max Payne 3 Shootdodge Dive -> 360-degree Prone Ground Shooting -> Smooth Stand-Up!
    // Lower body stays cleanly anchored to the dive line (smoothly rolling belly <-> side <-> supine
    // on your back when aiming behind you), while the upper spine, head, both arms, and weapon bone
    // (`PH_R_Hand`) continuously track the live 3D camera crosshair (360-degree yaw + pitch)!
    let phase = st.sm.phase();
    let cam = g.gameplay_camera();
    let aim_dt_s = now_ms.saturating_sub(st.last_aim_update_ms).clamp(8, 80) as f32 * 0.001;
    st.last_aim_update_ms = now_ms;

    let cam_fwd = camera::direction(cam.rotation);
    let ped_basis = me.basis().unwrap_or([
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ]);
    let aim_local = roll_anim::world_dir_to_local(cam_fwd, ped_basis);
    roll_anim::update_shootdodge_aim(me, aim_local, aim_dt_s);

    // During StandUp (as the rigid body pitch smoothly eases back to 0 deg), align entity heading
    // toward the live camera yaw so the player stands right up facing their target.
    if phase == DivePhase::StandUp && cam.rotation.yaw.is_finite() {
        let cur_yaw = me.heading().unwrap_or(cam.rotation.yaw);
        let next_yaw = smooth_heading_toward(cur_yaw, cam.rotation.yaw, MAX_HEADING_STEP_RAD);
        let _ = me.set_heading(next_yaw);
    }

    match phase {
        DivePhase::ProneShooting => {
            if st.dive_pose_stage < 1 {
                st.dive_pose_stage = 1;
                st.last_crawl_ms = now_ms;
                roll_anim::transition_shootdodge_pose(
                    me,
                    SHOOTDODGE_PRONE_ANGLE_RAD,
                    SHOOTDODGE_PRONE_DROP_Z,
                    SHOOTDODGE_LANDING_BLEND_MS,
                );
            }
            // Smooth raycast-guarded prone crawling via Left Stick / WASD while aiming & shooting!
            let dt_ms = now_ms.saturating_sub(st.last_crawl_ms).clamp(8, 60);
            st.last_crawl_ms = now_ms;
            let move_lr = controls::value(g, controls::MOVE_LR);
            let move_ud = controls::value(g, controls::MOVE_UD);
            let mut crawled = false;
            let cur_pos_opt = me.position().ok();
            let mut ground_pos = cur_pos_opt;
            let mut center_sample = cur_pos_opt.and_then(|p| ground_sample_below(g, me, p));
            if let (Some(crawl_vel), Some(cur_pos)) = (
                compute_prone_crawl_velocity(cam.rotation.yaw, move_lr, move_ud),
                cur_pos_opt,
            ) {
                let speed = crawl_vel.length();
                if speed > 1e-3 {
                    let crawl_dir = Vec3::new(crawl_vel.x / speed, crawl_vel.y / speed, 0.0);
                    let dt_s = dt_ms as f32 * 0.001;
                    let step_xy = Vec3::new(crawl_vel.x * dt_s, crawl_vel.y * dt_s, 0.0);
                    let wall_hit =
                        wall_ahead_dist(g, me, cur_pos, crawl_dir, PRONE_CRAWL_WALL_CLEARANCE_M);
                    let cur_gz = center_sample.map(|s| s.z);
                    let next_probe =
                        Vec3::new(cur_pos.x + step_xy.x, cur_pos.y + step_xy.y, cur_pos.z);
                    let next_sample = ground_sample_below(g, me, next_probe);
                    let next_gz = next_sample.map(|s| s.z);
                    if let Some(next_pos) = cur_gz.and_then(|gz| {
                        validate_prone_crawl_step(cur_pos, gz, step_xy, wall_hit, next_gz)
                    }) {
                        if me.entity().set_position(next_pos).is_ok() {
                            let _ = me.set_velocity(Vec3::new(crawl_vel.x, crawl_vel.y, 0.0));
                            st.dive_crawl_m += step_xy.length();
                            roll_anim::set_crawl_sway(compute_crawl_sway_rad(st.dive_crawl_m, true));
                            ground_pos = Some(next_pos);
                            center_sample = next_sample;
                            crawled = true;
                        }
                    }
                }
            }
            if !crawled {
                roll_anim::set_crawl_sway(0.0);
                // Plant solidly on the ground (zero sliding or ragdoll flop) while aiming 360 degrees.
                let _ = me.set_velocity(Vec3::new(0.0, 0.0, v.z.min(0.0)));
            }
            // Continuously hug the live 3-point terrain surface (flat ground, curbs, stairs, and
            // slopes) on EVERY prone tick — both stationary and actively crawling — so the body
            // stays flush on the pavement with zero hovering.
            if let Some(pos) = ground_pos {
                update_live_prone_grounding(
                    g,
                    me,
                    st.dive_axis_local,
                    pos,
                    ped_basis,
                    center_sample,
                    st.dive_crawl_m,
                    crawled,
                );
            }
            st.flight = Some(f);
            return;
        }
        DivePhase::StandUp => {
            roll_anim::set_crawl_sway(0.0);
            if st.dive_pose_stage < 2 {
                st.dive_pose_stage = 2;
                roll_anim::transition_shootdodge_pose(me, 0.0, 0.0, STANDUP_DURATION_MS);
            }
            let _ = me.set_velocity(Vec3::new(0.0, 0.0, v.z.min(0.0)));
            st.flight = Some(f);
            return;
        }
        _ => {}
    }

    if f.sustain_done {
        // Descending smoothly to touchdown: arrest horizontal skid gently and start lowering
        // toward ground-resting prone height.
        if let Some(clamped) = compute_roll_stabilize_velocity(v, 2.2) {
            let _ = me.set_velocity(clamped);
        }
        st.flight = Some(f);
        return;
    }

    let hit_obstacle = wall_ahead(g, me, dir);
    if game_elapsed >= phys.sustain_game_ms || hit_obstacle {
        f.sustain_done = true;
        if !f.arrest_done {
            f.arrest_done = true;
            let _ = me.set_velocity(compute_roll_arrest_velocity(v, 0.30));
            if st.sm.ground_shoot && st.dive_pose_stage < 1 {
                st.dive_pose_stage = 1;
                roll_anim::transition_shootdodge_pose(
                    me,
                    SHOOTDODGE_PRONE_ANGLE_RAD,
                    SHOOTDODGE_PRONE_DROP_Z,
                    SHOOTDODGE_LANDING_BLEND_MS,
                );
                if let Ok(pos) = me.position() {
                    update_live_prone_grounding(
                        g,
                        me,
                        st.dive_axis_local,
                        pos,
                        ped_basis,
                        None,
                        st.dive_crawl_m,
                        false,
                    );
                }
            }
        }
        st.flight = Some(f);
        return;
    }

    // Shootdodge Launch & Airborne glide: athletic low horizontal leap with smooth C2 speed curve.
    const LIFT_WINDOW_GAME_MS: u64 = 100;
    let vz = if game_elapsed < LIFT_WINDOW_GAME_MS {
        phys.up_speed * (1.0 - (game_elapsed as f32 / LIFT_WINDOW_GAME_MS as f32) * 0.45)
    } else {
        v.z.min(0.30)
    };
    let cur_h = compute_smooth_flight_hspeed(phys.h_speed, game_elapsed, phys.sustain_game_ms);
    let _ = me.set_velocity(Vec3::new(dir.x * cur_h, dir.y * cur_h, vz));
    st.flight = Some(f);
}

/// Checks via a short horizontal raycast whether a solid wall, prop, or vehicle lies directly
/// ahead along `dir` so dives and rolls arrest cleanly against obstacles without being prematurely
/// cancelled by grounded aim-strafe or crouch friction.
fn wall_ahead(g: &Game<'_>, me: &Ped<'_>, dir: Vec3) -> bool {
    let Ok(pos) = me.position() else {
        return false;
    };
    wall_ahead_dist(g, me, pos, dir, 0.65)
}

fn wall_ahead_dist(g: &Game<'_>, me: &Ped<'_>, pos: Vec3, dir: Vec3, dist: f32) -> bool {
    let start = pos + Vec3::new(0.0, 0.0, 0.30);
    let end = start + Vec3::new(dir.x * dist, dir.y * dist, 0.0);
    g.raycast(start, end, Hits::MAP | Hits::OBJECTS | Hits::VEHICLES, Some(&me.entity()))
        .ok()
        .flatten()
        .is_some()
}

fn ground_sample_below(g: &Game<'_>, me: &Ped<'_>, pos: Vec3) -> Option<GroundSample> {
    let start = pos + Vec3::new(0.0, 0.0, 0.65);
    let end = pos - Vec3::new(0.0, 0.0, 2.5);
    g.raycast(start, end, Hits::MAP | Hits::OBJECTS | Hits::VEHICLES, Some(&me.entity()))
        .ok()
        .flatten()
        .map(|hit| GroundSample {
            z: hit.position.z,
            normal: hit.normal,
        })
}

fn ground_z_below(g: &Game<'_>, me: &Ped<'_>, pos: Vec3) -> Option<f32> {
    ground_sample_below(g, me, pos).map(|s| s.z)
}

#[allow(clippy::too_many_arguments)]
fn update_live_prone_grounding(
    g: &Game<'_>,
    me: &Ped<'_>,
    axis_local: [f32; 3],
    ped_pos: Vec3,
    ped_basis: [Vec3; 3],
    precomputed_center: Option<GroundSample>,
    crawl_dist_m: f32,
    crawling: bool,
) {
    let spine_world = compute_prone_spine_world(axis_local, ped_basis);
    let center = precomputed_center.or_else(|| ground_sample_below(g, me, ped_pos));
    let head_probe = Vec3::new(
        ped_pos.x + spine_world.x * PRONE_PROBE_SPAN_M,
        ped_pos.y + spine_world.y * PRONE_PROBE_SPAN_M,
        ped_pos.z,
    );
    let feet_probe = Vec3::new(
        ped_pos.x - spine_world.x * PRONE_PROBE_SPAN_M,
        ped_pos.y - spine_world.y * PRONE_PROBE_SPAN_M,
        ped_pos.z,
    );
    let head_z = ground_z_below(g, me, head_probe);
    let feet_z = ground_z_below(g, me, feet_probe);
    let side_factor =
        roll_anim::prone_side_lying_factor(axis_local, roll_anim::current_body_roll_rad());
    let target = compute_prone_ground_target(
        ped_pos.z,
        center,
        head_z,
        feet_z,
        spine_world,
        side_factor,
    );
    let stride = compute_crawl_stride(crawl_dist_m, crawling);
    roll_anim::update_prone_grounding(
        me,
        SHOOTDODGE_PRONE_DROP_Z,
        target.drop_z,
        target.slope_pitch_rad,
        target.slope_roll_rad,
        stride,
    );
}

fn read_prone_input(g: &Game<'_>, natives: &mut Natives) -> ProneInput {
    let pad = viper::pad::read_game_pad(viper_rt::sys::now_ms());
    let raw_pad = read_game_pad_raw().unwrap_or_default();
    let src = InputSeen::read(g, &pad, raw_pad);
    let fire = detect_fire_input(g, natives);
    let aim_held = src.aim_now()
        || natives.read_disabled_control_value(controls::AIM) > 0.15
        || natives.read_disabled_control_value(CTRL_ACCURATE_AIM) > 0.15;
    let exit_pressed = controls::just_pressed(g, controls::JUMP)
        || controls::just_pressed(g, controls::SPRINT);
    let lr = controls::value(g, controls::MOVE_LR);
    let ud = controls::value(g, controls::MOVE_UD);
    let move_mag_sq = lr * lr + ud * ud;
    ProneInput {
        holding_aim_or_fire: aim_held || fire.active,
        exit_pressed,
        strong_move: move_mag_sq > 0.65 * 0.65,
    }
}

fn tick_mod(g: &Game<'_>, state: &Rc<RefCell<ModState>>) {
    let now_ms = g.now_ms();
    let Ok(me) = g.player() else {
        let mut st = state.borrow_mut();
        let act = st.sm.abort(now_ms, false);
        if act.restore_all {
            restore_all_overrides(g, &mut st);
        }
        return;
    };

    // Check active dive abort conditions (death, vehicle entry, water, disabled).
    let active = state.borrow().sm.is_active();
    if active {
        let enabled = state.borrow().config.enabled;
        let alive = me.death_state().is_ok_and(|d| d == DeathState::Alive);
        let in_vehicle = me.vehicle().ok().flatten().is_some();
        let in_water = me
            .position()
            .ok()
            .and_then(|pos| {
                g.water_height(pos)
                    .ok()
                    .flatten()
                    .map(|wz| pos.z <= wz + WATER_SURFACE_MARGIN_M)
            })
            .unwrap_or(false);

        if !enabled || !alive || in_vehicle || in_water {
            let mut st = state.borrow_mut();
            let act = st.sm.abort(now_ms, false);
            if act.restore_all {
                restore_all_overrides(g, &mut st);
            }
            return;
        }

        let mut st = state.borrow_mut();
        let prone_in = if st.sm.phase() == DivePhase::ProneShooting {
            read_prone_input(g, &mut st.natives)
        } else {
            ProneInput::default()
        };
        let act = st.sm.tick_with_input(now_ms, prone_in);
        apply_tick_actions(g, &me, &mut st, act, now_ms);
        if !st.sm.is_active() {
            let flight = st.flight.take();
            if let (Some(from), Ok(to)) = (st.dive_start_pos.take(), me.position()) {
                let d = to - from;
                let max_dz = flight.map_or(0.0, |f| f.max_dz);
                let (secmo_ok, secmo_zeroed, secmo_orig_w, secmo_norm) = roll_anim::secmo_stats();
                let (hair_ok, hair_zeroed, hair_orig_w, hair_norm) = roll_anim::hair_stats();
                let (hb_ok, hb_refreshed) = roll_anim::hair_bounds_stats();
                let (g_drop_z, g_max_slope_deg) = roll_anim::grounding_stats();
                let (aim_frames, aim_max_deg, t1_cnt, t2_cnt, t3_cnt, ph_r_tier) =
                    roll_anim::aim_stats();
                viper::log!(
                    "dive-and-shoot v{MOD_VERSION}: {} ended (engine={}, pose_frames={}, peak_deg={:.1}, aim_frames={}, aim_max_deg={:.1}, tiers={}/{}/{} phR={}, prone_ms={}, crawl={:.2}m, ground=[drop={:.2}m max_slope={:.1}deg], secmo={}[zeroed={} orig_w={} norm={}], hair={}[zeroed={} orig_w={} norm={}], hbounds={}[refreshed={}]), moved {:.2} m (peak dz {:+.2} m, final dz {:+.2} m, shots={} [air={} ground={} cw={} fb={} att={}], max_rt={:.2}, dis_atk={:.2}, fire_src={}, wep={:#x})",
                    st.sm.style.label(),
                    st.last_engine,
                    st.last_roll_stats.0,
                    st.last_roll_stats.1,
                    aim_frames,
                    aim_max_deg,
                    t1_cnt,
                    t2_cnt,
                    t3_cnt,
                    ph_r_tier,
                    st.sm.prone_hold_ms(),
                    st.dive_crawl_m,
                    g_drop_z,
                    g_max_slope_deg,
                    if secmo_ok { "on" } else { "off" },
                    secmo_zeroed,
                    secmo_orig_w,
                    secmo_norm,
                    if hair_ok { "on" } else { "off" },
                    hair_zeroed,
                    hair_orig_w,
                    hair_norm,
                    if hb_ok { "on" } else { "off" },
                    hb_refreshed,
                    Vec3::new(d.x, d.y, 0.0).distance(Vec3::ZERO),
                    max_dz,
                    d.z,
                    st.dive_shots_fired,
                    st.dive_airborne_shots,
                    st.dive_ground_shots,
                    st.dive_cweapon_shots,
                    st.dive_fallback_shots,
                    st.dive_fire_attempts,
                    st.dive_max_rt,
                    st.dive_max_dis_atk,
                    st.dive_fire_src,
                    st.dive_last_wep_hash
                );
            }
        }
        return;
    }

    // Advance cooldown if needed.
    {
        let mut st = state.borrow_mut();
        if st.sm.phase() == DivePhase::Cooldown {
            let _ = st.sm.tick_with_input(now_ms, ProneInput::default());
        }
    }

    // Aim + Jump auto-trigger (edge-detected on Jump while aiming).
    //
    // Every controller (DualSense included) is read through several sources: the game's own
    // control actions (INPUT_JUMP / INPUT_DIVE, INPUT_AIM / INPUT_ACCURATE_AIM), the raw pad
    // (XInput plus the raw buttons other VIper mods publish on the bus), and the game's aim
    // state. A quick Cross/A tap that starts and ends between two ticks still shows up as
    // "just released", and aim is remembered for a short grace because pressing Jump while
    // aiming can end the game's aim before the next tick reads it.
    //
    // A native DualSense never shows up in XInput: the runtime hands it to the game as a pad, so
    // for it only the game's actions count. Cross / L2 drive the same actions as A / LT (JUMP and
    // FRONTEND_ACCEPT, AIM and FRONTEND_LT), and all of them are read here.
    let pad = viper::pad::read_game_pad(viper_rt::sys::now_ms());
    let raw_pad = read_game_pad_raw().unwrap_or_default();
    let src = InputSeen::read(g, &pad, raw_pad);
    let jump_down = src.jump_down();
    let aim_now = src.aim_now();
    let sprinting = control_active(g, controls::SPRINT);
    let (rising, aiming, verdict) = {
        let mut st = state.borrow_mut();
        if aim_now {
            st.last_aim_seen_ms = now_ms;
        }
        let jump_rising = (jump_down || src.jump_tapped) && !st.prev_jump_pressed;
        st.prev_jump_pressed = jump_down;
        let aiming = aim_recent(aim_now, st.last_aim_seen_ms, now_ms);
        let verdict = if !jump_rising || !aiming {
            None
        } else if !st.config.enabled {
            Some(Err(WHY_DISABLED))
        } else if !st.config.aim_jump_mode.matches(aiming, sprinting) {
            match st.config.aim_jump_mode {
                AimJumpMode::HotkeyOnly => Some(Err("Trigger Mode is \"Hotkey Only\" in the mod menu")),
                AimJumpMode::SprintAimJump => Some(Err("Trigger Mode requires Sprint + Aim + Jump")),
                AimJumpMode::AimJump => None,
            }
        } else if !st.sm.can_start(now_ms) {
            Some(Err(WHY_BUSY))
        } else {
            Some(Ok(()))
        };
        (jump_rising, aiming, verdict)
    };

    // One line per Jump/Cross press while aiming (or within the aim grace): what was seen, and
    // whether the dive started or why not.
    if rising && aiming {
        let result = match verdict {
            Some(Ok(())) => {
                controls::disable(g, controls::JUMP);
                start_dive(g, state)
            }
            Some(Err(why)) => Err(why),
            None => Ok(()),
        };
        match result {
            Ok(()) => viper::log!("dive-and-shoot v{MOD_VERSION}: aim+jump seen ({}) -> dive", src.describe()),
            Err(why) => viper::log!(
                "dive-and-shoot v{MOD_VERSION}: aim+jump seen ({}) -> no dive: {why}",
                src.describe()
            ),
        }
    } else if rising && st_logs_jump_without_aim(state, now_ms) {
        viper::log!(
            "dive-and-shoot v{MOD_VERSION}: jump seen without aim ({}) -> no dive (hold L2 / LT / right mouse first)",
            src.describe()
        );
    }
}

/// Logs a jump without aim at most once every 10 s (plain jumping is common).
fn st_logs_jump_without_aim(state: &Rc<RefCell<ModState>>, now_ms: u64) -> bool {
    let mut st = state.borrow_mut();
    if st.last_jump_no_aim_log_ms == 0 || now_ms.saturating_sub(st.last_jump_no_aim_log_ms) >= 10_000 {
        st.last_jump_no_aim_log_ms = now_ms;
        true
    } else {
        false
    }
}

/// Every Jump / Aim source read this tick, for the trigger and its log line.
struct InputSeen {
    jump: bool,
    dive: bool,
    accept: bool,
    pad_a: bool,
    raw_a: bool,
    jump_tapped: bool,
    is_aiming: bool,
    aim: bool,
    accurate_aim: bool,
    frontend_lt: bool,
    pad_lt: u8,
    raw_lt: f32,
    raw_rt: f32,
    pad_connected: bool,
    raw_connected: bool,
}

impl InputSeen {
    fn read(g: &Game<'_>, pad: &viper::PadState, raw_pad: RawGamePad) -> Self {
        let held = |c: Control| controls::pressed(g, c) || controls::just_pressed(g, c);
        Self {
            jump: held(controls::JUMP),
            dive: held(CTRL_DIVE),
            accept: held(CTRL_FRONTEND_ACCEPT),
            pad_a: pad.is_button_down(viper::PadButton::A),
            raw_a: raw_pad.a_down(),
            jump_tapped: controls::just_released(g, controls::JUMP)
                || controls::just_released(g, CTRL_DIVE),
            is_aiming: g.is_aiming(),
            aim: control_active(g, controls::AIM),
            accurate_aim: control_active(g, CTRL_ACCURATE_AIM),
            frontend_lt: control_active(g, CTRL_FRONTEND_LT),
            pad_lt: pad.left_trigger,
            raw_lt: raw_pad.lt,
            raw_rt: raw_pad.rt,
            pad_connected: pad.connected,
            raw_connected: raw_pad.connected,
        }
    }

    fn aim_now(&self) -> bool {
        self.is_aiming
            || self.aim
            || self.accurate_aim
            || self.pad_lt >= RAW_TRIGGER_AIM
            || self.raw_lt >= RAW_ANALOG_TRIGGER_AIM
            // FRONTEND_LT also reads in menus, so it only counts at the moment Jump is down.
            || (self.frontend_lt && (self.jump || self.dive || self.raw_a))
    }

    fn jump_down(&self) -> bool {
        // FRONTEND_ACCEPT is also Enter / the menu accept, so it only counts while aiming.
        self.jump
            || self.dive
            || self.pad_a
            || self.raw_a
            || (self.accept && (self.aim || self.is_aiming || self.raw_lt >= RAW_ANALOG_TRIGGER_AIM))
    }

    fn describe(&self) -> String {
        format!(
            "jump={} dive={} accept={} tapped={} pad_a={} raw_a={} | aiming={} aim={} accurate_aim={} frontend_lt={} pad_lt={} raw_lt={:.2} raw_rt={:.2} xinput_pad={} game_pad={}",
            self.jump as u8,
            self.dive as u8,
            self.accept as u8,
            self.jump_tapped as u8,
            self.pad_a as u8,
            self.raw_a as u8,
            self.is_aiming as u8,
            self.aim as u8,
            self.accurate_aim as u8,
            self.frontend_lt as u8,
            self.pad_lt,
            self.raw_lt,
            self.raw_rt,
            self.pad_connected as u8,
            self.raw_connected as u8
        )
    }
}

// ---------------------------------------------------------------------------
// Standardized Mod Menu (`Dive & Shoot v0.1.1`)
// ---------------------------------------------------------------------------

struct DiveShootMenu {
    state: Rc<RefCell<ModState>>,
}

impl DiveShootMenu {
    fn build_rows(&self) -> Vec<Row> {
        let st = self.state.borrow();
        let cfg = st.config;
        alloc::vec![
            Row::toggle("Enabled", cfg.enabled)
                .description("Master switch for Dive & Shoot"),
            Row::action("Trigger Mode")
                .detail(cfg.aim_jump_mode.label())
                .description("Aim+Jump (RMB+Space/LT+A/L2+Cross), Sprint+Aim+Jump, or Hotkey Only"),
            Row::action("Dive Style")
                .detail(cfg.style.label())
                .description("Shootdodge Dive (horizontal dive + prone shooting) or Combat Roll (360 tuck roll)"),
            Row::toggle("Ground Shooting After Dive", cfg.ground_shoot)
                .description("Stay prone crawling, aiming & shooting after Shootdodge while holding Aim or Fire"),
            Row::action("Dive Slow-Mo")
                .detail(cfg.slow_mo.label())
                .description("Bullet-time slow motion during dive (40%/30%/Off, always restores 1.0x)"),
            Row::action("Dive Power")
                .detail(cfg.power.label())
                .description("Horizontal lunge distance & launch impulse"),
            Row::toggle("Dodge I-Frames (0.35s)", cfg.dodge_iframes)
                .description("Brief bullet & vehicle grazing protection during dive launch"),
            Row::action("Test Dive / Roll Now")
                .detail(st.dive_key.clone())
                .description("Trigger your selected style immediately (or press your bound hotkey)"),
        ]
    }

    fn build_page(&self) -> Page {
        Page::new(PAGE_MAIN, format!("Dive & Shoot v{MOD_VERSION}"), self.build_rows())
    }

    fn refresh(&self, menu: &mut Menu) {
        if let Some(p) = menu.page_mut() {
            p.set_rows(self.build_rows());
        }
    }
}

impl MenuHandler for DiveShootMenu {
    fn open(&mut self, _g: &Game<'_>) -> Result<Page> {
        Ok(self.build_page())
    }

    fn event(&mut self, g: &Game<'_>, menu: &mut Menu, event: Event) -> Result<()> {
        match event {
            Event::Toggled {
                page: PAGE_MAIN,
                row: ROW_ENABLED,
                on,
            } => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.enabled = on;
                    if !on {
                        let act = st.sm.abort(g.now_ms(), false);
                        if act.restore_all {
                            restore_all_overrides(g, &mut st);
                        }
                    }
                    st.save_store(g);
                }
                self.refresh(menu);
            }
            Event::Selected {
                page: PAGE_MAIN,
                row: ROW_AIM_JUMP,
            } => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.aim_jump_mode = st.config.aim_jump_mode.cycle();
                    st.save_store(g);
                }
                self.refresh(menu);
            }
            Event::Selected {
                page: PAGE_MAIN,
                row: ROW_STYLE,
            } => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.style = st.config.style.cycle();
                    st.save_store(g);
                }
                self.refresh(menu);
            }
            Event::Toggled {
                page: PAGE_MAIN,
                row: ROW_GROUND_SHOOT,
                on,
            } => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.ground_shoot = on;
                    st.save_store(g);
                }
                self.refresh(menu);
            }
            Event::Selected {
                page: PAGE_MAIN,
                row: ROW_SLOW_MO,
            } => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.slow_mo = st.config.slow_mo.cycle();
                    st.save_store(g);
                }
                self.refresh(menu);
            }
            Event::Selected {
                page: PAGE_MAIN,
                row: ROW_POWER,
            } => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.power = st.config.power.cycle();
                    st.save_store(g);
                }
                self.refresh(menu);
            }
            Event::Toggled {
                page: PAGE_MAIN,
                row: ROW_IFRAMES,
                on,
            } => {
                {
                    let mut st = self.state.borrow_mut();
                    st.config.dodge_iframes = on;
                    st.save_store(g);
                }
                self.refresh(menu);
            }
            Event::Selected {
                page: PAGE_MAIN,
                row: ROW_TEST_DIVE,
            } => {
                menu.close();
                let _ = trigger_dive(g, &self.state, true);
            }
            _ => {}
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn register(m: &mut Mod) {
    m.author("VIper Community");
    let state = Rc::new(RefCell::new(ModState::new()));
    let probe_on = m.setting_bool("probe_controls").unwrap_or(false);

    // Standardized mod menu (launcher auto-assigns a free F5-F12 key in Key Bindings).
    m.mod_menu(DiveShootMenu {
        state: Rc::clone(&state),
    });

    // Dedicated dive hotkey (default 1, auto-seeded into mods/viper_dive_and_shoot.toml). The
    // one-time move off the old Alt+V default runs first, so a moved key works from this start on.
    let keys = hotkeys::load_and_migrate();
    state.borrow_mut().dive_key =
        hotkeys::key_label(hotkeys::key_now(m, keys.as_ref(), "dive_shoot"), DEFAULT_KEY_DIVE_SHOOT);
    let s_action = Rc::clone(&state);
    hotkeys::action_now(m, keys.as_ref(), "dive_shoot", Chord::new(Key::D1), move |g| {
        trigger_dive(g, &s_action, true)
    });

    // Startup: seed TOML keybind, load persisted settings, start fast tick loop.
    let s_start = Rc::clone(&state);
    m.on_start(move |g| {
        #[cfg(not(test))]
        ensure_launcher_keybindings_seeded();

        {
            let mut st = s_start.borrow_mut();
            st.load_store(g);
            if let Some(old) = st.tick_task.take() {
                g.cancel(old);
            }
        }

        if probe_on {
            let mut p = probe::Probe::new();
            g.every(16, move |g| {
                p.tick(g);
                Ok(Flow::Continue)
            });
        }
        let s_tick = Rc::clone(&s_start);
        let task = g.every(TICK_INTERVAL_MS, move |g| {
            tick_mod(g, &s_tick);
            Ok(Flow::Continue)
        });
        s_start.borrow_mut().tick_task = Some(task);
        viper::log!("dive-and-shoot v{MOD_VERSION} ready (hotkey {} or Aim+Jump)", s_start.borrow().dive_key);
        Ok(())
    });

    // Clean unload / hot-reload: ALWAYS restore 1.0x time scale and ped overrides.
    let s_unload = Rc::clone(&state);
    m.on_unload(move |g| {
        let mut st = s_unload.borrow_mut();
        if let Some(task) = st.tick_task.take() {
            g.cancel(task);
        }
        let _ = st.sm.abort(g.now_ms(), false);
        restore_all_overrides(g, &mut st);
        viper::log!("dive-and-shoot v{MOD_VERSION} unloaded cleanly");
        Ok(())
    });
}

// ---------------------------------------------------------------------------
// Host unit tests (`cargo test --lib --target aarch64-apple-darwin`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::FRAC_PI_2;

    fn assert_vec_near(actual: Vec3, expected: Vec3, eps: f32) {
        assert!(
            (actual.x - expected.x).abs() <= eps
                && (actual.y - expected.y).abs() <= eps
                && (actual.z - expected.z).abs() <= eps,
            "expected ({:.3}, {:.3}, {:.3}), got ({:.3}, {:.3}, {:.3})",
            expected.x,
            expected.y,
            expected.z,
            actual.x,
            actual.y,
            actual.z
        );
    }

    #[test]
    fn dive_direction_cardinals_north_facing() {
        // cam_yaw = 0 -> forward is (0, 1, 0), right is (1, 0, 0).
        let (fwd, kind) = compute_dive_direction(0.0, 0.0, -1.0);
        assert_eq!(kind, DiveDirKind::Forward);
        assert_vec_near(fwd, Vec3::new(0.0, 1.0, 0.0), 1e-4);

        let (back, kind) = compute_dive_direction(0.0, 0.0, 1.0);
        assert_eq!(kind, DiveDirKind::Backward);
        assert_vec_near(back, Vec3::new(0.0, -1.0, 0.0), 1e-4);

        let (right, kind) = compute_dive_direction(0.0, 1.0, 0.0);
        assert_eq!(kind, DiveDirKind::Right);
        assert_vec_near(right, Vec3::new(1.0, 0.0, 0.0), 1e-4);

        let (left, kind) = compute_dive_direction(0.0, -1.0, 0.0);
        assert_eq!(kind, DiveDirKind::Left);
        assert_vec_near(left, Vec3::new(-1.0, 0.0, 0.0), 1e-4);

        // Deadzone defaults to forward.
        let (neutral, kind) = compute_dive_direction(0.0, 0.05, -0.05);
        assert_eq!(kind, DiveDirKind::Forward);
        assert_vec_near(neutral, Vec3::new(0.0, 1.0, 0.0), 1e-4);
    }

    #[test]
    fn dive_direction_rotated_camera_and_diagonal() {
        // cam_yaw = +PI/2 (west): forward = (-1, 0, 0), right = (0, 1, 0).
        let (fwd, kind) = compute_dive_direction(FRAC_PI_2, 0.0, -1.0);
        assert_eq!(kind, DiveDirKind::Forward);
        assert_vec_near(fwd, Vec3::new(-1.0, 0.0, 0.0), 1e-4);

        let (right, kind) = compute_dive_direction(FRAC_PI_2, 1.0, 0.0);
        assert_eq!(kind, DiveDirKind::Right);
        assert_vec_near(right, Vec3::new(0.0, 1.0, 0.0), 1e-4);

        // Diagonal input must be normalized to unit length in XY plane.
        let (diag, _) = compute_dive_direction(0.0, 1.0, -1.0);
        assert!((diag.length() - 1.0).abs() < 1e-4);
        assert_eq!(diag.z, 0.0);
    }

    #[test]
    fn dive_physics_are_low_arc_horizontal_and_rolls_are_balanced_non_ragdoll() {
        let styles = [DiveStyle::ShootdodgeDive, DiveStyle::CombatRoll];
        let powers = [DivePower::Short, DivePower::Normal, DivePower::Long];
        for style in styles {
            let short = DivePower::Short.physics(style);
            let normal = DivePower::Normal.physics(style);
            let long = DivePower::Long.physics(style);
            assert!(short.h_speed < normal.h_speed && normal.h_speed < long.h_speed);
            assert!(short.sustain_game_ms < normal.sustain_game_ms && normal.sustain_game_ms < long.sustain_game_ms);

            for power in powers {
                let p = power.physics(style);
                // Horizontal velocity must strongly dominate vertical lift (no upright high-jump).
                assert!(
                    p.h_speed / p.up_speed >= 3.0,
                    "{style:?}/{power:?}: h/z ratio {:.2} too vertical",
                    p.h_speed / p.up_speed
                );
                // Ballistic peak rise v_z^2 / (2g) must stay low (<= 0.30 m).
                let peak_lift_m = (p.up_speed * p.up_speed) / (2.0 * 9.81);
                assert!(
                    peak_lift_m <= 0.30,
                    "{style:?}/{power:?}: peak lift {peak_lift_m:.2}m is a high jump"
                );
                // Both styles are 100% ragdoll-free (zero Euphoria FallOver falling/stumble).
                assert_eq!(p.ragdoll_min_ms, 0);
                assert_eq!(p.ragdoll_max_ms, 0);
                assert_eq!(p.pitch_rate, 0.0);
                assert_eq!(p.pitch_game_ms, 0);
            }
        }
        // Combat Roll stays lower than Shootdodge Dive across all power presets.
        for power in powers {
            let sd = power.physics(DiveStyle::ShootdodgeDive);
            let cr = power.physics(DiveStyle::CombatRoll);
            assert!(cr.up_speed < sd.up_speed);
        }
    }

    #[test]
    fn aim_jump_modes_match_expected_inputs() {
        assert!(AimJumpMode::AimJump.matches(true, false));
        assert!(AimJumpMode::AimJump.matches(true, true));
        assert!(!AimJumpMode::AimJump.matches(false, true));

        assert!(!AimJumpMode::SprintAimJump.matches(true, false));
        assert!(AimJumpMode::SprintAimJump.matches(true, true));
        assert!(!AimJumpMode::SprintAimJump.matches(false, true));

        assert!(!AimJumpMode::HotkeyOnly.matches(true, true));
        assert_eq!(AimJumpMode::AimJump.cycle(), AimJumpMode::SprintAimJump);
        assert_eq!(AimJumpMode::SprintAimJump.cycle(), AimJumpMode::HotkeyOnly);
        assert_eq!(AimJumpMode::HotkeyOnly.cycle(), AimJumpMode::AimJump);
    }

    #[test]
    fn prone_360_heading_tracking_wraps_cleanly_across_pi() {
        use core::f32::consts::PI;
        // Crossing +PI -> -PI should take the short positive step (+0.2 rad), never spin -6.0 rad.
        let cur = PI - 0.10;
        let target = -PI + 0.10;
        let next = smooth_heading_toward(cur, target, 0.25);
        assert!(wrap_angle_pi(next - target).abs() < 1e-4, "expected target, got {next}");

        // Large turn clamps to max_step_rad along the shortest direction.
        let stepped = smooth_heading_toward(0.0, PI - 0.1, MAX_HEADING_STEP_RAD);
        assert!((stepped - MAX_HEADING_STEP_RAD).abs() < 1e-4);

        let stepped_neg = smooth_heading_toward(0.0, -PI + 0.1, MAX_HEADING_STEP_RAD);
        assert!((stepped_neg + MAX_HEADING_STEP_RAD).abs() < 1e-4);

        // Non-finite inputs never produce NaN.
        assert!(smooth_heading_toward(f32::NAN, 1.0, 0.2).is_finite());
        assert!(smooth_heading_toward(0.5, f32::INFINITY, 0.2).is_finite());
    }

    fn advance_ticks_with(
        sm: &mut DiveStateMachine,
        start_ms: u64,
        end_ms: u64,
        step_ms: u64,
        input: ProneInput,
    ) -> TickActions {
        let mut t = start_ms;
        let mut last = TickActions::idle();
        while t < end_ms {
            t = (t + step_ms).min(end_ms);
            last = sm.tick_with_input(t, input);
        }
        last
    }

    fn advance_ticks(sm: &mut DiveStateMachine, start_ms: u64, end_ms: u64, step_ms: u64) -> TickActions {
        advance_ticks_with(sm, start_ms, end_ms, step_ms, ProneInput::default())
    }

    #[test]
    fn state_machine_full_lifecycle_and_slowmo_restore() {
        let mut sm = DiveStateMachine::default();
        let cfg = DiveConfig::default(); // ShootdodgeDive, ground_shoot=true, 40% slow-mo
        assert_eq!(sm.phase(), DivePhase::Idle);

        // Start dive at t = 1000ms -> Launching.
        let act0 = sm
            .start(1_000, Vec3::new(0.0, 1.0, 0.0), DiveDirKind::Forward, cfg)
            .expect("should start from Idle");
        assert_eq!(act0.phase, DivePhase::Launching);
        assert!(act0.apply_launch_impulse);
        assert!(act0.iframes_active);
        assert_eq!(act0.desired_time_scale, Some(0.40));
        assert!(act0.allow_shooting);
        assert!(!act0.restore_all);

        // Second tick during Launching must not re-apply launch impulse (40ms real = 16ms game < 120ms).
        let act1 = sm.tick(1_040);
        assert_eq!(act1.phase, DivePhase::Launching);
        assert!(!act1.apply_launch_impulse);

        // Advance in 20ms steps to t = 1500ms (500ms real * 0.4 = 200ms game -> Airborne, i-frames ON).
        let act2 = advance_ticks(&mut sm, 1_040, 1_500, 20);
        assert_eq!(act2.phase, DivePhase::Airborne);
        assert!(act2.iframes_active);
        assert!(act2.sustain_airborne_factor > 0.0);
        assert_eq!(act2.desired_time_scale, Some(0.40));
        assert!(act2.allow_shooting);

        // Advance to t = 2000ms (1000ms real * 0.4 = 400ms game >= 350ms -> i-frames expired, still Airborne).
        let act3 = advance_ticks(&mut sm, 1_500, 2_000, 20);
        assert_eq!(act3.phase, DivePhase::Airborne);
        assert!(!act3.iframes_active);

        // Landing at game_elapsed >= 620ms (~2560ms real) transitions into ProneShooting!
        let act4 = advance_ticks(&mut sm, 2_000, 2_660, 20);
        assert_eq!(act4.phase, DivePhase::ProneShooting);
        assert!(act4.allow_shooting);

        // With neutral input (not holding Aim/Fire), grace window expires -> StandUp -> Cooldown!
        let mut t = 2_660;
        let mut saw_standup = false;
        let mut done = act4;
        while done.phase != DivePhase::Cooldown && t < 5_000 {
            t += 20;
            done = sm.tick(t);
            if done.phase == DivePhase::StandUp {
                saw_standup = true;
            }
        }
        assert!(saw_standup, "must smoothly blend through StandUp before Cooldown");
        assert_eq!(done.phase, DivePhase::Cooldown);
        assert!(done.restore_all);
        assert_eq!(done.desired_time_scale, None);
        assert!(!done.iframes_active);
        assert!(!done.allow_shooting);

        // Cannot re-trigger during cooldown.
        let err = sm.start(t + 100, Vec3::new(0.0, 1.0, 0.0), DiveDirKind::Forward, cfg);
        assert!(err.is_err());
        assert_eq!(err.unwrap_err(), COOLDOWN_DURATION_MS - 100);

        // After cooldown -> returns to Idle and accepts new dive.
        let act6 = sm.tick(t + COOLDOWN_DURATION_MS);
        assert_eq!(act6.phase, DivePhase::Idle);
        assert!(sm
            .start(t + COOLDOWN_DURATION_MS, Vec3::new(1.0, 0.0, 0.0), DiveDirKind::Right, cfg)
            .is_ok());
    }

    #[test]
    fn shootdodge_airborne_to_prone_ground_shooting_and_release_standup() {
        let mut sm = DiveStateMachine::default();
        let cfg = DiveConfig {
            style: DiveStyle::ShootdodgeDive,
            ground_shoot: true,
            slow_mo: SlowMoPreset::Half,
            ..DiveConfig::default()
        };
        let hold_aim_fire = ProneInput {
            holding_aim_or_fire: true,
            exit_pressed: false,
            strong_move: false,
        };

        sm.start(1_000, Vec3::new(0.0, 1.0, 0.0), DiveDirKind::Forward, cfg)
            .unwrap();

        // Advance through Airborne into ProneShooting while holding Aim + Fire.
        let mut t = 1_000u64;
        let mut act = TickActions::idle();
        while t < 3_000 {
            t += 20;
            act = sm.tick_with_input(t, hold_aim_fire);
            if act.phase == DivePhase::ProneShooting {
                break;
            }
        }
        assert_eq!(act.phase, DivePhase::ProneShooting);

        // Stay prone for 3 full seconds while holding Aim/Fire: slow-mo ramps back to None (1.0x),
        // shooting remains allowed continuously, never forced upright!
        let prone_mid = advance_ticks_with(&mut sm, t, t + 3_000, 20, hold_aim_fire);
        assert_eq!(prone_mid.phase, DivePhase::ProneShooting);
        assert!(prone_mid.allow_shooting);
        assert_eq!(prone_mid.desired_time_scale, None);
        assert!(sm.prone_hold_ms() >= 3_000);

        // Release Aim & Fire -> immediately enters StandUp!
        let t_rel = t + 3_020;
        let stand0 = sm.tick_with_input(t_rel, ProneInput::default());
        assert_eq!(stand0.phase, DivePhase::StandUp);
        assert!(!stand0.restore_all);

        // Smooth StandUp lasts STANDUP_DURATION_MS then restores cleanly into Cooldown.
        let mid_stand = sm.tick_with_input(t_rel + STANDUP_DURATION_MS / 2, ProneInput::default());
        assert_eq!(mid_stand.phase, DivePhase::StandUp);
        assert!(mid_stand.phase_progress > 0.4 && mid_stand.phase_progress < 0.6);

        let done = sm.tick_with_input(t_rel + STANDUP_DURATION_MS, ProneInput::default());
        assert_eq!(done.phase, DivePhase::Cooldown);
        assert!(done.restore_all);
    }

    #[test]
    fn prone_exit_via_jump_or_strong_move_and_safety_cap() {
        let cfg = DiveConfig {
            style: DiveStyle::ShootdodgeDive,
            ground_shoot: true,
            slow_mo: SlowMoPreset::Off,
            ..DiveConfig::default()
        };
        let hold = ProneInput {
            holding_aim_or_fire: true,
            exit_pressed: false,
            strong_move: false,
        };

        // 1. Jump/Sprint tap exits ProneShooting immediately (even during grace window).
        let mut sm1 = DiveStateMachine::default();
        sm1.start(100, Vec3::new(0.0, 1.0, 0.0), DiveDirKind::Forward, cfg).unwrap();
        let a = advance_ticks_with(&mut sm1, 100, 760, 20, hold);
        assert_eq!(a.phase, DivePhase::ProneShooting);
        let jumped = sm1.tick_with_input(780, ProneInput { exit_pressed: true, ..hold });
        assert_eq!(jumped.phase, DivePhase::StandUp);

        // 2. Crawling (strong stick) WHILE holding Aim or Fire NEVER triggers stand-up!
        let mut sm2 = DiveStateMachine::default();
        sm2.start(100, Vec3::new(0.0, 1.0, 0.0), DiveDirKind::Forward, cfg).unwrap();
        let _ = advance_ticks_with(&mut sm2, 100, 760, 20, hold);
        let crawl_aim = ProneInput { strong_move: true, ..hold };
        let still_crawling = advance_ticks_with(&mut sm2, 760, 2_760, 20, crawl_aim);
        assert_eq!(still_crawling.phase, DivePhase::ProneShooting);
        assert!(still_crawling.allow_shooting);

        // 3. Strong stick hold when NOT holding Aim or Fire exits during grace after PRONE_MOVE_EXIT_MS.
        let mut sm2b = DiveStateMachine::default();
        sm2b.start(100, Vec3::new(0.0, 1.0, 0.0), DiveDirKind::Forward, cfg).unwrap();
        let _ = advance_ticks_with(&mut sm2b, 100, 760, 20, hold);
        let move_no_aim = ProneInput {
            holding_aim_or_fire: false,
            exit_pressed: false,
            strong_move: true,
        };
        let exited = advance_ticks_with(&mut sm2b, 760, 1_160, 20, move_no_aim);
        assert_eq!(exited.phase, DivePhase::StandUp);

        // 4. Safety cap MAX_PRONE_REAL_MS always exits even if Aim/Fire held forever.
        let mut sm3 = DiveStateMachine::default();
        sm3.start(100, Vec3::new(0.0, 1.0, 0.0), DiveDirKind::Forward, cfg).unwrap();
        let _ = advance_ticks_with(&mut sm3, 100, 760, 20, hold);
        let capped = advance_ticks_with(&mut sm3, 760, 760 + MAX_PRONE_REAL_MS + 40, 100, hold);
        assert!(matches!(capped.phase, DivePhase::StandUp | DivePhase::Cooldown));
    }

    #[test]
    fn prone_crawl_velocity_and_wall_ledge_validation() {
        // Deadzone returns None.
        assert!(compute_prone_crawl_velocity(0.0, 0.05, -0.05).is_none());

        // Forward crawl (north, cam_yaw=0, move_ud=-1) moves at PRONE_CRAWL_SPEED_MPS along +Y.
        let fwd = compute_prone_crawl_velocity(0.0, 0.0, -1.0).expect("forward crawl");
        assert_vec_near(fwd, Vec3::new(0.0, PRONE_CRAWL_SPEED_MPS, 0.0), 1e-4);

        // Diagonal crawl magnitude is capped at PRONE_CRAWL_SPEED_MPS (never 1.41x faster).
        let diag = compute_prone_crawl_velocity(0.0, 1.0, -1.0).expect("diag crawl");
        assert!((diag.length() - PRONE_CRAWL_SPEED_MPS).abs() < 1e-4);

        // Rotated camera (+PI/2 = west): forward is (-1, 0, 0), right is (0, 1, 0).
        let west_fwd = compute_prone_crawl_velocity(FRAC_PI_2, 0.0, -1.0).expect("west crawl");
        assert_vec_near(west_fwd, Vec3::new(-PRONE_CRAWL_SPEED_MPS, 0.0, 0.0), 1e-4);

        // Valid step on gentle slope (+0.10 m) preserves exact ped clearance (0.92 m).
        let cur_pos = Vec3::new(10.0, 20.0, 8.49);
        let cur_gz = 7.57; // clearance = 0.92
        let next = validate_prone_crawl_step(
            cur_pos,
            cur_gz,
            Vec3::new(0.0, 0.05, 0.0),
            false,
            Some(cur_gz + 0.10),
        )
        .expect("gentle ramp allowed");
        assert_vec_near(next, Vec3::new(10.0, 20.05, cur_gz + 0.10 + 0.92), 1e-4);

        // Wall hit -> rejected.
        assert!(validate_prone_crawl_step(
            cur_pos,
            cur_gz,
            Vec3::new(0.0, 0.05, 0.0),
            true,
            Some(cur_gz)
        )
        .is_none());

        // Steep step-up (> 0.35 m) -> rejected.
        assert!(validate_prone_crawl_step(
            cur_pos,
            cur_gz,
            Vec3::new(0.0, 0.05, 0.0),
            false,
            Some(cur_gz + 0.50)
        )
        .is_none());

        // Ledge drop (> 0.75 m) or void (None) -> rejected.
        assert!(validate_prone_crawl_step(
            cur_pos,
            cur_gz,
            Vec3::new(0.0, 0.05, 0.0),
            false,
            Some(cur_gz - 1.20)
        )
        .is_none());
        assert!(validate_prone_crawl_step(
            cur_pos,
            cur_gz,
            Vec3::new(0.0, 0.05, 0.0),
            false,
            None
        )
        .is_none());

        // Crawl sway is zero when stationary and bounded within ±PRONE_CRAWL_SWAY_RAD when crawling.
        assert_eq!(compute_crawl_sway_rad(1.2, false), 0.0);
        let sway = compute_crawl_sway_rad(0.25, true);
        assert!(sway.abs() <= PRONE_CRAWL_SWAY_RAD + 1e-5);
    }

    #[test]
    fn real_time_safety_cap_always_restores_slowmo() {
        let mut sm = DiveStateMachine::default();
        let cfg = DiveConfig {
            slow_mo: SlowMoPreset::Heavy,
            ..DiveConfig::default()
        };
        sm.start(1_000, Vec3::new(0.0, 1.0, 0.0), DiveDirKind::Forward, cfg)
            .unwrap();
        // Even if frames stall and only a single late tick arrives past MAX_REAL_DIVE_MS, restore_all fires.
        let done = sm.tick(1_000 + MAX_REAL_DIVE_MS);
        assert_eq!(done.phase, DivePhase::Cooldown);
        assert!(done.restore_all);
        assert_eq!(done.desired_time_scale, None);
    }

    #[test]
    fn abort_restores_slowmo_and_iframes_immediately() {
        let mut sm = DiveStateMachine::default();
        let cfg = DiveConfig {
            slow_mo: SlowMoPreset::Heavy,
            ..DiveConfig::default()
        };
        let start_act = sm
            .start(5_000, Vec3::new(0.0, 1.0, 0.0), DiveDirKind::Forward, cfg)
            .unwrap();
        assert_eq!(start_act.desired_time_scale, Some(0.30));
        assert!(start_act.iframes_active);

        let abort_act = sm.abort(5_150, false);
        assert_eq!(abort_act.phase, DivePhase::Idle);
        assert!(abort_act.restore_all);
        assert_eq!(abort_act.desired_time_scale, None);
        assert!(!abort_act.iframes_active);

        // Aborting when already idle is a no-op (`restore_all == false`).
        let second_abort = sm.abort(5_200, false);
        assert!(!second_abort.restore_all);
    }

    #[test]
    fn combat_roll_uses_shorter_arc_and_slowmo_off_stays_none() {
        let mut sm = DiveStateMachine::default();
        let cfg = DiveConfig {
            style: DiveStyle::CombatRoll,
            slow_mo: SlowMoPreset::Off,
            power: DivePower::Short,
            ..DiveConfig::default()
        };
        let a0 = sm
            .start(100, Vec3::new(1.0, 0.0, 0.0), DiveDirKind::Right, cfg)
            .unwrap();
        assert_eq!(a0.desired_time_scale, None);
        assert_eq!(advance_ticks(&mut sm, 100, 300, 20).phase, DivePhase::Airborne);
        assert_eq!(advance_ticks(&mut sm, 300, 560, 20).phase, DivePhase::LandingRoll);
        let done = advance_ticks(&mut sm, 560, 700, 20);
        assert_eq!(done.phase, DivePhase::Cooldown);
        assert!(done.restore_all);
    }

    #[test]
    fn eligibility_rejects_vehicle_water_high_fall_and_dead() {
        assert!(is_dive_eligible(true, false, 0.0, Some(0.9), false));
        assert!(!is_dive_eligible(false, false, 0.0, Some(0.9), false));
        assert!(!is_dive_eligible(true, true, 0.0, Some(0.9), false));
        assert!(!is_dive_eligible(true, false, 0.0, Some(0.9), true));
        assert!(!is_dive_eligible(true, false, -6.0, Some(0.9), false));
        assert!(!is_dive_eligible(true, false, 0.0, Some(4.0), false));
        assert!(!is_dive_eligible(true, false, 0.0, None, false));
    }

    #[test]
    fn toml_keybind_seeding_adds_default_without_overwriting_user_bind() {
        // Empty file -> seeds dive_shoot = "1".
        let seeded = seed_missing_keybindings_toml("").expect("should seed empty TOML");
        let (cfg, _) = Config::parse(&seeded);
        assert_eq!(cfg.get("keys.dive_shoot"), Some(DEFAULT_KEY_DIVE_SHOOT));

        // Already seeded -> no change.
        assert!(seed_missing_keybindings_toml(&seeded).is_none());

        // User customized bind & mod settings -> preserved untouched.
        let custom = "[keys]\nmenu = \"F6\"\ndive_shoot = \"X\"\n\n[mod]\nfoo = \"bar\"\n";
        assert!(seed_missing_keybindings_toml(custom).is_none());

        // Existing menu key only -> adds dive_shoot while keeping menu key.
        let menu_only = "[keys]\nmenu = \"F7\"\n";
        let updated = seed_missing_keybindings_toml(menu_only).expect("should add dive_shoot");
        let (cfg2, _) = Config::parse(&updated);
        assert_eq!(cfg2.get("keys.menu"), Some("F7"));
        assert_eq!(cfg2.get("keys.dive_shoot"), Some(DEFAULT_KEY_DIVE_SHOOT));
    }

    #[test]
    fn aim_grace_keeps_chord_when_jump_ends_aim() {
        assert!(aim_recent(true, 0, 1000));
        assert!(!aim_recent(false, 0, 1000));
        assert!(aim_recent(false, 1000, 1000 + AIM_GRACE_MS));
        assert!(!aim_recent(false, 1000, 1001 + AIM_GRACE_MS));
    }

    #[test]
    fn fire_classifier_prefers_raw_pad_and_disabled_control_bypass() {
        // Native DualSense during FallOver: standard controls off, XInput off, frontend_rt off,
        // only raw PAD_DEVICES RT is active -> fires via `pad_rt`!
        let r = classify_fire_input(0.85, 0.0, false, false, false, 0);
        assert!(r.active);
        assert_eq!(r.source, "pad_rt");
        assert!((r.raw_rt - 0.85).abs() < 1e-5);

        // Mouse LMB during FallOver: raw pad RT 0, standard ATTACK disabled, disabled-bypass sees 1.0 -> `dis_atk`!
        let r = classify_fire_input(0.0, 1.0, false, false, false, 0);
        assert!(r.active);
        assert_eq!(r.source, "dis_atk");
        assert!((r.dis_atk - 1.0).abs() < 1e-5);

        // Below threshold / idle / NaN -> inactive `none`.
        let r = classify_fire_input(0.05, 0.10, false, false, false, 10);
        assert!(!r.active);
        assert_eq!(r.source, "none");

        let r_nan = classify_fire_input(f32::NAN, f32::INFINITY, false, false, false, 0);
        assert!(!r_nan.active);
        assert_eq!(r_nan.raw_rt, 0.0);
        assert_eq!(r_nan.dis_atk, 0.0);

        // RawGamePad A/Cross button bit 6 check.
        let p_a = RawGamePad {
            lt: 0.9,
            rt: 0.0,
            buttons: 1 << 6,
            connected: true,
        };
        assert!(p_a.a_down());
        let p_disc = RawGamePad {
            connected: false,
            ..p_a
        };
        assert!(!p_disc.a_down());
    }

    #[test]
    fn combat_roll_arrest_and_stabilization_brake_skid_cleanly() {
        // Braking horizontal skid scales XY by 0.20 and kills any upward Z bounce.
        let v = Vec3::new(5.0, -3.0, 1.2);
        let braked = compute_roll_arrest_velocity(v, ROLL_ARREST_VEL_SCALE);
        assert_vec_near(braked, Vec3::new(1.0, -0.6, 0.0), 1e-4);

        // Downward Z is preserved so gravity keeps feet planted.
        let v_down = Vec3::new(4.0, 0.0, -0.8);
        let braked_down = compute_roll_arrest_velocity(v_down, ROLL_ARREST_VEL_SCALE);
        assert_vec_near(braked_down, Vec3::new(0.8, 0.0, -0.8), 1e-4);

        // Non-finite inputs sanitize safely.
        assert_vec_near(
            compute_roll_arrest_velocity(Vec3::new(f32::NAN, 1.0, f32::INFINITY), 0.2),
            Vec3::new(0.0, 0.2, 0.0),
            1e-4,
        );

        // Stabilization clamps horizontal speed > 1.4 m/s and returns None when already settled.
        let fast = Vec3::new(3.0, 4.0, 0.5); // h = 5.0 m/s
        let clamped = compute_roll_stabilize_velocity(fast, ROLL_STABILIZE_MAX_HSPEED)
            .expect("should clamp fast skid");
        assert!((Vec3::new(clamped.x, clamped.y, 0.0).length() - ROLL_STABILIZE_MAX_HSPEED).abs() < 1e-4);
        assert_eq!(clamped.z, 0.0);

        let slow = Vec3::new(0.5, 0.5, -0.2); // h ~ 0.71 m/s <= 1.4
        assert!(compute_roll_stabilize_velocity(slow, ROLL_STABILIZE_MAX_HSPEED).is_none());
    }

    #[test]
    fn roll_anim_local_axis_matches_all_four_directions() {
        use viper::facial::quat_rotate_vec3;
        // Player facing North (+Y): right = (+1,0,0), fwd = (0,+1,0), up = (0,0,+1).
        let basis_n = math::basis(0.0);
        let up = [0.0, 0.0, 1.0];

        let cases: &[(Vec3, [f32; 3])] = &[
            (Vec3::new(0.0, 1.0, 0.0), [0.0, 1.0, 0.0]),   // Forward roll: +Z pitches to +Y
            (Vec3::new(1.0, 0.0, 0.0), [1.0, 0.0, 0.0]),   // Right roll: +Z pitches to +X
            (Vec3::new(-1.0, 0.0, 0.0), [-1.0, 0.0, 0.0]), // Left roll: +Z pitches to -X
            (Vec3::new(0.0, -1.0, 0.0), [0.0, -1.0, 0.0]), // Back roll: +Z pitches to -Y
        ];
        for &(world_dir, expected_pitch_dir) in cases {
            let axis = roll_anim::compute_local_roll_axis(world_dir, basis_n);
            let q90 = roll_anim::quat_from_axis_angle(axis, core::f32::consts::FRAC_PI_2);
            let pitched = quat_rotate_vec3(q90, up);
            assert!((pitched[0] - expected_pitch_dir[0]).abs() < 1e-3);
            assert!((pitched[1] - expected_pitch_dir[1]).abs() < 1e-3);
            assert!((pitched[2] - expected_pitch_dir[2]).abs() < 1e-3);
        }

        // Player facing West (+PI/2): fwd = (-1, 0, 0), right = (0, 1, 0).
        // World West (-1, 0, 0) is player's Forward -> local axis must still be [-1, 0, 0]!
        let basis_w = math::basis(core::f32::consts::FRAC_PI_2);
        let axis_w = roll_anim::compute_local_roll_axis(Vec3::new(-1.0, 0.0, 0.0), basis_w);
        assert!((axis_w[0] + 1.0).abs() < 1e-4 && axis_w[1].abs() < 1e-4);
    }

    #[test]
    fn roll_anim_curve_starts_and_ends_upright_and_tucks_mid_roll() {
        let s0 = roll_anim::sample_roll_curve(0.0);
        assert!(s0.angle_rad.abs() < 1e-5);
        assert!(s0.drop_z.abs() < 1e-5);

        let s_mid = roll_anim::sample_roll_curve(0.5);
        assert!((s_mid.angle_rad - core::f32::consts::PI).abs() < 1e-3);
        assert!(s_mid.drop_z <= -0.29, "mid-roll should tuck toward ground: {}", s_mid.drop_z);

        let s1 = roll_anim::sample_roll_curve(1.0);
        assert!((s1.angle_rad - core::f32::consts::TAU).abs() < 1e-4);
        assert!(s1.drop_z.abs() < 1e-4);
    }

    #[test]
    fn rigid_pose_buffer_invariance_within_1e_5_across_angles_and_axes() {
        use viper::facial::{SkeletonBufferView, TransformV};

        const N: usize = 6;
        let stride = viper_rt::layout::game::native_mesh::TRANSFORM_V_SIZE;
        let mut raw = alloc::vec![0u8; SkeletonBufferView::required_buffer_bytes(N, N)];

        let rest_positions: [[f32; 3]; N] = [
            [0.00, 0.01, 0.045],   // pelvis
            [0.00, 0.02, 0.640],   // head
            [-0.18, 0.04, 0.450],  // l_shoulder
            [0.18, 0.04, 0.450],   // r_shoulder
            [-0.15, -0.05, -0.905], // l_foot
            [0.15, -0.05, -0.905],  // r_foot
        ];
        let mut rest = [TransformV::IDENTITY; N];
        for i in 0..N {
            rest[i].trans = [rest_positions[i][0], rest_positions[i][1], rest_positions[i][2], 0.0];
        }

        let write_all = |buf: &mut [u8]| unsafe {
            for (i, &xf) in rest.iter().enumerate() {
                core::ptr::write_unaligned(
                    buf.as_mut_ptr().add((N + 1 + i) * stride) as *mut TransformV,
                    xf,
                );
            }
        };
        let read_obj = |buf: &[u8], i: usize| unsafe {
            core::ptr::read_unaligned(buf.as_ptr().add((N + 1 + i) * stride) as *const TransformV)
        };
        let dist = |a: [f32; 4], b: [f32; 4]| {
            Vec3::new(a[0] - b[0], a[1] - b[1], a[2] - b[2]).length()
        };

        let axes: [[f32; 3]; 4] = [
            [-1.0, 0.0, 0.0], // Forward
            [1.0, 0.0, 0.0],  // Backward
            [0.0, -1.0, 0.0], // Left
            [0.0, 1.0, 0.0],  // Right
        ];
        let samples = [
            roll_anim::sample_roll_curve(0.25),
            roll_anim::sample_roll_curve(0.50),
            roll_anim::sample_roll_curve(0.75),
            roll_anim::RigidPoseSample {
                angle_rad: SHOOTDODGE_AIR_ANGLE_RAD,
                drop_z: SHOOTDODGE_AIR_DROP_Z,
            },
            roll_anim::RigidPoseSample {
                angle_rad: SHOOTDODGE_PRONE_ANGLE_RAD,
                drop_z: SHOOTDODGE_PRONE_DROP_Z,
            },
        ];

        for axis in axes {
            for sample in samples {
                write_all(&mut raw);
                assert!(unsafe {
                    roll_anim::apply_rigid_pose_to_buffer(raw.as_mut_ptr() as usize, N, axis, sample)
                });
                let mut out = [TransformV::IDENTITY; N];
                for i in 0..N {
                    out[i] = read_obj(&raw, i);
                    // Scale must remain strictly [1, 1, 1] (zero shearing or morphing).
                    assert_eq!(out[i].scale, rest[i].scale);
                }
                // Every single pairwise bone distance must be invariant within 1e-5 m!
                for i in 0..N {
                    for j in (i + 1)..N {
                        let d0 = dist(rest[i].trans, rest[j].trans);
                        let d1 = dist(out[i].trans, out[j].trans);
                        assert!(
                            (d1 - d0).abs() < 1e-5,
                            "bone pair ({i},{j}) stretched by {:.6}m (axis={axis:?}, sample={sample:?})",
                            (d1 - d0).abs()
                        );
                    }
                }
            }
        }

        // Prone crawl sway (+0.042 / -0.042 rad) must also stay strictly rigid (< 1e-5 m).
        let prone_sample = roll_anim::RigidPoseSample {
            angle_rad: SHOOTDODGE_PRONE_ANGLE_RAD,
            drop_z: SHOOTDODGE_PRONE_DROP_Z,
        };
        for sway in [-PRONE_CRAWL_SWAY_RAD, PRONE_CRAWL_SWAY_RAD] {
            write_all(&mut raw);
            assert!(unsafe {
                roll_anim::apply_rigid_pose_to_buffer_with_sway(
                    raw.as_mut_ptr() as usize,
                    N,
                    [-1.0, 0.0, 0.0],
                    prone_sample,
                    sway,
                )
            });
            let mut out = [TransformV::IDENTITY; N];
            for i in 0..N {
                out[i] = read_obj(&raw, i);
                assert_eq!(out[i].scale, rest[i].scale);
            }
            for i in 0..N {
                for j in (i + 1)..N {
                    let d0 = dist(rest[i].trans, rest[j].trans);
                    let d1 = dist(out[i].trans, out[j].trans);
                    assert!((d1 - d0).abs() < 1e-5, "crawl sway stretched bone pair ({i},{j})");
                }
            }
        }

        // Full 360 completion (t = 1.0) returns every bone upright to original coordinates.
        write_all(&mut raw);
        let s100 = roll_anim::sample_roll_curve(1.0);
        let _ = unsafe {
            roll_anim::apply_rigid_pose_to_buffer(raw.as_mut_ptr() as usize, N, [-1.0, 0.0, 0.0], s100)
        };
        let h100 = read_obj(&raw, 1);
        assert!((h100.trans[0] - rest[1].trans[0]).abs() < 1e-4);
        assert!((h100.trans[1] - rest[1].trans[1]).abs() < 1e-4);
        assert!((h100.trans[2] - rest[1].trans[2]).abs() < 1e-4);
    }

    #[test]
    fn secmo_bbox_merge_and_inactive_handle_dedup() {
        let mut cmin = [1e6f32; 4];
        let mut cmax = [-1e6f32; 4];
        roll_anim::merge_secmo_bbox(
            &mut cmin,
            &mut cmax,
            [-0.4, -0.3, 0.1, 0.0],
            [0.4, 0.3, 1.4, 0.0],
        );
        roll_anim::merge_secmo_bbox(
            &mut cmin,
            &mut cmax,
            [-0.6, -0.2, 0.5, 0.0],
            [0.2, 0.5, 1.6, 0.0],
        );
        assert_eq!(cmin, [-0.6, -0.3, 0.1, 0.0]);
        assert_eq!(cmax, [0.4, 0.5, 1.6, 0.0]);

        let mut handles = [0u32; 32];
        let mut flags = [1u8; 32];
        let mut count = 0u32;
        roll_anim::record_inactive_secmo_handle(&mut handles, &mut flags, &mut count, 0x101);
        roll_anim::record_inactive_secmo_handle(&mut handles, &mut flags, &mut count, 0x202);
        // Duplicate handle must not increment count or flip active flag.
        roll_anim::record_inactive_secmo_handle(&mut handles, &mut flags, &mut count, 0x101);
        assert_eq!(count, 2);
        assert_eq!(handles[0], 0x101);
        assert_eq!(handles[1], 0x202);
        assert_eq!(flags[0], 0);
        assert_eq!(flags[1], 0);

        // Must safely cap at 32 entries without panicking.
        for h in 1000u32..1050u32 {
            roll_anim::record_inactive_secmo_handle(&mut handles, &mut flags, &mut count, h);
        }
        assert_eq!(count, 32);
        for f in flags {
            assert_eq!(f, 0);
        }
    }

    #[test]
    fn shootdodge_360_upper_body_aim_tracks_forward_sideways_backward_and_pitch() {
        use viper::facial::{quat_rotate_vec3, TransformV};
        use viper_rt::layout::game::native_mesh as nm;

        // Verify `atan2_f32` and `acos_f32` accuracy across all quadrants.
        for deg in (-180..=180).step_by(15) {
            let rad = (deg as f32).to_radians();
            let got = roll_anim::atan2_f32(rad.sin(), rad.cos());
            let err = roll_anim::wrap_pi(got - rad).abs();
            assert!(err < 1e-4, "atan2 error {err} at {deg} deg");
        }
        for i in -10..=10 {
            let x = i as f32 * 0.1;
            let err = (roll_anim::acos_f32(x) - x.acos()).abs();
            assert!(err < 1e-4, "acos error {err} at {x}");
        }

        // Verify body roll-over is 0 at launch (aiming forward +Y) for ALL 4 dive directions.
        let dives = [
            ("Forward", roll_anim::local_axis_for_cardinal(0.0, 1.0)),
            ("Right", roll_anim::local_axis_for_cardinal(1.0, 0.0)),
            ("Left", roll_anim::local_axis_for_cardinal(-1.0, 0.0)),
            ("Backward", roll_anim::local_axis_for_cardinal(0.0, -1.0)),
        ];
        for (name, axis) in dives {
            let r0 = roll_anim::compute_target_body_roll_rad(axis, [0.0, 1.0, 0.0]);
            assert!(
                r0.abs() < 1e-3,
                "{name} dive must start with 0 body roll when aiming forward, got {r0}"
            );
        }
        // Forward dive aiming backward (180 deg) must roll onto back (|roll| == pi).
        let back_roll = roll_anim::compute_target_body_roll_rad(
            roll_anim::local_axis_for_cardinal(0.0, 1.0),
            [0.0, -1.0, 0.0],
        );
        assert!(
            (back_roll.abs() - core::f32::consts::PI).abs() < 1e-3,
            "Forward dive aiming backward should roll supine (+-pi), got {back_roll}"
        );

        // Synthetic 11-bone humanoid skeleton:
        // 0:Pelvis(t0), 1:L_Foot(t0), 2:R_Foot(t0),
        // 3:Spine1(t1), 4:Spine2(t1), 5:Spine3(t2),
        // 6:Spine4(t3), 7:Head(t3), 8:L_Hand(t3), 9:R_Hand(t3), 10:PH_R_Hand(t3)
        const N: usize = 11;
        let tiers: [u8; N] = [0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 3];
        let rest_pos: [[f32; 3]; N] = [
            [0.0, 0.0, 0.045],   // Pelvis
            [-0.12, 0.0, -0.88], // L_Foot
            [0.12, 0.0, -0.88],  // R_Foot
            [0.0, 0.0, 0.16],    // Spine1
            [0.0, 0.0, 0.28],    // Spine2
            [0.0, 0.0, 0.40],    // Spine3
            [0.0, 0.0, 0.50],    // Spine4
            [0.0, 0.02, 0.68],   // Head
            [-0.08, 0.48, 0.46], // L_Hand (two-handed grip)
            [0.06, 0.52, 0.46],  // R_Hand
            [0.06, 0.64, 0.47],  // PH_R_Hand (weapon attach)
        ];
        let dist = |a: [f32; 4], b: [f32; 4]| -> f32 {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            let dz = a[2] - b[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };

        let sample = roll_anim::RigidPoseSample {
            angle_rad: SHOOTDODGE_PRONE_ANGLE_RAD,
            drop_z: SHOOTDODGE_PRONE_DROP_Z,
        };
        let aim_cases: [(&str, [f32; 3]); 6] = [
            ("Forward 0", [0.0, 1.0, 0.0]),
            ("Right -90", [1.0, 0.0, 0.0]),
            ("Left +90", [-1.0, 0.0, 0.0]),
            ("Backward 180", [0.0, -1.0, 0.0]),
            ("Back-Up +30", [0.0, -0.866_025_4, 0.5]),
            ("Fwd-Down -25", [0.0, 0.906_307_8, -0.422_618_26]),
        ];

        let mut raw = vec![0u8; (2 * N + 2) * nm::TRANSFORM_V_SIZE];
        let obj_base = (N + 1) * nm::TRANSFORM_V_SIZE;
        let read_obj = |buf: &[u8], slot: usize| -> TransformV {
            unsafe {
                core::ptr::read_unaligned(
                    buf.as_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE) as *const TransformV,
                )
            }
        };

        let grip_d0 = {
            let a = [rest_pos[8][0], rest_pos[8][1], rest_pos[8][2], 0.0];
            let b = [rest_pos[9][0], rest_pos[9][1], rest_pos[9][2], 0.0];
            dist(a, b)
        };
        let wep_d0 = {
            let a = [rest_pos[9][0], rest_pos[9][1], rest_pos[9][2], 0.0];
            let b = [rest_pos[10][0], rest_pos[10][1], rest_pos[10][2], 0.0];
            dist(a, b)
        };
        let leg_d0 = {
            let a = [rest_pos[0][0], rest_pos[0][1], rest_pos[0][2], 0.0];
            let b = [rest_pos[1][0], rest_pos[1][1], rest_pos[1][2], 0.0];
            dist(a, b)
        };

        for (dive_name, axis) in dives {
            for (aim_name, aim_dir) in aim_cases {
                for slot in 0..N {
                    let xf = TransformV {
                        rot: [0.0, 0.0, 0.0, 1.0],
                        trans: [rest_pos[slot][0], rest_pos[slot][1], rest_pos[slot][2], 0.0],
                        scale: [1.0, 1.0, 1.0, 0.0],
                    };
                    unsafe {
                        core::ptr::write_unaligned(
                            raw.as_mut_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE)
                                as *mut TransformV,
                            xf,
                        );
                    }
                }
                let roll = roll_anim::compute_target_body_roll_rad(axis, aim_dir);
                let (ok, _) = unsafe {
                    roll_anim::apply_shootdodge_aim_pose_to_buffer(
                        raw.as_mut_ptr() as usize,
                        N,
                        axis,
                        sample,
                        roll,
                        0.0,
                        aim_dir,
                        &tiers,
                        3,
                        5,
                        6,
                    )
                };
                assert!(ok, "{dive_name} + {aim_name} failed to apply");

                // 1. Weapon bone (`PH_R_Hand`) forward vector must align DEAD-ON with `aim_dir`!
                let ph_r = read_obj(&raw, 10);
                let gun_fwd = quat_rotate_vec3(ph_r.rot, [0.0, 1.0, 0.0]);
                let dot = gun_fwd[0] * aim_dir[0]
                    + gun_fwd[1] * aim_dir[1]
                    + gun_fwd[2] * aim_dir[2];
                assert!(
                    dot > 0.999,
                    "{dive_name} + {aim_name}: gun_fwd={gun_fwd:?} missed aim_dir={aim_dir:?} (dot={dot})"
                );

                // 2. Two-handed grip, weapon attachment, and leg bone lengths stay 100% invariant!
                let l_hand = read_obj(&raw, 8);
                let r_hand = read_obj(&raw, 9);
                let pelvis = read_obj(&raw, 0);
                let l_foot = read_obj(&raw, 1);
                assert!((dist(l_hand.trans, r_hand.trans) - grip_d0).abs() < 1e-5);
                assert!((dist(r_hand.trans, ph_r.trans) - wep_d0).abs() < 1e-5);
                assert!((dist(pelvis.trans, l_foot.trans) - leg_d0).abs() < 1e-5);

                // 3. Exact joint continuity between tiers at Spine1, Spine3, Spine4!
                let (xfs, _) = roll_anim::compute_shootdodge_tier_xforms(
                    axis,
                    sample,
                    roll,
                    0.0,
                    aim_dir,
                    rest_pos[3],
                    rest_pos[5],
                    rest_pos[6],
                );
                for (tier, jpos) in [(1usize, rest_pos[3]), (2, rest_pos[5]), (3, rest_pos[6])] {
                    let a = xfs[tier - 1].apply_point(jpos);
                    let b = xfs[tier].apply_point(jpos);
                    let gap = ((a[0] - b[0]).powi(2)
                        + (a[1] - b[1]).powi(2)
                        + (a[2] - b[2]).powi(2))
                    .sqrt();
                    assert!(gap < 1e-5, "{dive_name} + {aim_name}: tier {tier} joint gap {gap}");
                }
            }
        }
    }

    #[test]
    fn v0118_c2_roll_and_shootdodge_transitions_are_continuous_with_bounded_angular_velocity() {
        // 1. Combat Roll curve `0.0..=1.0` sampled at 60 Hz (`dt = 1/60`):
        //    - C2 quintic `smootherstep`: zero slope & acceleration at boundaries (`t=0`, `t=1`).
        //    - Monotonically increasing angle from `0` to `2*PI`, bounded per-step angular velocity.
        //    - Tuck bell curve `sin(pi*s)^2` starts at 0, peaks at 1.0 at mid-roll, returns to 0.
        const STEPS: usize = 60;
        let mut prev = roll_anim::sample_roll_curve(0.0);
        let mut prev_tuck = roll_anim::sample_roll_tuck(0.0);
        assert!(prev.angle_rad.abs() < 1e-6);
        assert!(prev.drop_z.abs() < 1e-6);
        assert!(prev_tuck.abs() < 1e-6);

        let mut max_d_ang = 0.0f32;
        let mut max_d_drop = 0.0f32;
        for i in 1..=STEPS {
            let t = i as f32 / STEPS as f32;
            let cur = roll_anim::sample_roll_curve(t);
            let tuck = roll_anim::sample_roll_tuck(t);
            let d_ang = cur.angle_rad - prev.angle_rad;
            let d_drop = (cur.drop_z - prev.drop_z).abs();
            assert!(d_ang >= -1e-6, "roll angle decreased at step {i}: {d_ang}");
            // Max derivative of `2*pi * smootherstep(u)` is `2*pi * 1.875 = 11.78 rad/unit`,
            // so per 1/60 step it must be strictly < 0.21 rad!
            assert!(d_ang < 0.21, "roll angle jump too large at step {i}: {d_ang}");
            assert!(d_drop < 0.03, "roll drop_z jump too large at step {i}: {d_drop}");
            assert!((tuck - prev_tuck).abs() < 0.09);
            if d_ang > max_d_ang {
                max_d_ang = d_ang;
            }
            if d_drop > max_d_drop {
                max_d_drop = d_drop;
            }
            prev = cur;
            prev_tuck = tuck;
        }
        assert!(max_d_ang > 0.15 && max_d_ang < 0.21);
        assert!(max_d_drop > 0.005 && max_d_drop < 0.03);
        assert!((roll_anim::sample_roll_tuck(0.5) - 1.0).abs() < 5e-4);
        assert!(roll_anim::sample_roll_tuck(1.0).abs() < 1e-4);
        // Zero boundary velocity at start & end of roll (first & last step < 1e-3 rad).
        assert!(roll_anim::sample_roll_curve(1.0 / 60.0).angle_rad < 1e-3);
        assert!(
            (core::f32::consts::TAU - roll_anim::sample_roll_curve(59.0 / 60.0).angle_rad) < 1e-3
        );

        // 2. Full Shootdodge phase chain: Launch (0 -> Air) -> Landing (Air -> Prone) -> StandUp (Prone -> 0).
        //    Verify zero discontinuity across every phase boundary and bounded per-16ms delta!
        let phases = [
            (0.0, SHOOTDODGE_AIR_ANGLE_RAD, 0.0, SHOOTDODGE_AIR_DROP_Z, SHOOTDODGE_LAUNCH_BLEND_MS),
            (
                SHOOTDODGE_AIR_ANGLE_RAD,
                SHOOTDODGE_PRONE_ANGLE_RAD,
                SHOOTDODGE_AIR_DROP_Z,
                SHOOTDODGE_PRONE_DROP_Z,
                SHOOTDODGE_LANDING_BLEND_MS,
            ),
            (SHOOTDODGE_PRONE_ANGLE_RAD, 0.0, SHOOTDODGE_PRONE_DROP_Z, 0.0, STANDUP_DURATION_MS),
        ];
        let mut last = roll_anim::RigidPoseSample { angle_rad: 0.0, drop_z: 0.0 };
        for (sa, ta, sd, td, dur_ms) in phases {
            // Check exact C0 continuity right at boundary `u = 0.0`.
            let at0 = roll_anim::sample_pose_interp(sa, ta, sd, td, 0.0);
            assert!((at0.angle_rad - last.angle_rad).abs() < 1e-5);
            assert!((at0.drop_z - last.drop_z).abs() < 1e-5);
            let n = (dur_ms / 16).max(1) as usize;
            for step in 1..=n {
                let u = step as f32 / n as f32;
                let cur = roll_anim::sample_pose_interp(sa, ta, sd, td, u);
                assert!((cur.angle_rad - last.angle_rad).abs() < 0.25);
                assert!((cur.drop_z - last.drop_z).abs() < 0.08);
                last = cur;
            }
        }
        assert!(last.angle_rad.abs() < 1e-5 && last.drop_z.abs() < 1e-5);
    }

    #[test]
    fn v0118_tucked_combat_roll_preserves_bone_lengths_joint_continuity_and_folds_anatomically() {
        use viper::facial::TransformV;
        use viper_rt::layout::game::native_mesh as nm;

        // 13-bone humanoid skeleton covering all 8 tiers (0..=7):
        // 0:Pelvis(0), 1:Spine1(1), 2:Spine3(2), 3:Spine4(3), 4:Head(3),
        // 5:L_Hand(3), 6:R_Hand(3), 7:PH_R_Hand(3),
        // 8:L_Thigh(4), 9:L_Calf(5), 10:L_Foot(5),
        // 11:R_Thigh(6), 12:R_Calf(7)
        const N: usize = 13;
        let tiers: [u8; N] = [0, 1, 2, 3, 3, 3, 3, 3, 4, 5, 5, 6, 7];
        let rest_pos: [[f32; 3]; N] = [
            [0.0, 0.0, 0.045],    // 0 Pelvis
            [0.0, 0.0, 0.16],     // 1 Spine1
            [0.0, 0.0, 0.40],     // 2 Spine3
            [0.0, 0.0, 0.50],     // 3 Spine4
            [0.0, 0.02, 0.68],    // 4 Head
            [-0.08, 0.48, 0.46],  // 5 L_Hand
            [0.06, 0.52, 0.46],   // 6 R_Hand
            [0.06, 0.64, 0.47],   // 7 PH_R_Hand
            [-0.10, 0.0, -0.02],  // 8 L_Thigh
            [-0.10, 0.0, -0.46],  // 9 L_Calf
            [-0.10, 0.0, -0.90],  // 10 L_Foot
            [0.10, 0.0, -0.02],   // 11 R_Thigh
            [0.10, 0.0, -0.46],   // 12 R_Calf
        ];
        let dist = |a: [f32; 3], b: [f32; 3]| -> f32 {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };

        // Check anatomical tuck at `angle = 0, tuck = 1.0`:
        // - L_Calf (knee) must swing FORWARD (+Y) and UP (+Z) relative to standing!
        // - L_Foot (heel) must tuck closer to Pelvis than standing!
        // - Head must curl slightly FORWARD (+Y) toward knees!
        let flat_tuck = roll_anim::compute_tucked_roll_tier_xforms(
            [-1.0, 0.0, 0.0],
            roll_anim::RigidPoseSample { angle_rad: 0.0, drop_z: 0.0 },
            1.0,
            rest_pos[1],
            rest_pos[2],
            rest_pos[3],
            rest_pos[8],
            rest_pos[9],
            rest_pos[11],
            rest_pos[12],
        );
        let knee_tucked = flat_tuck[4].apply_point(rest_pos[9]);
        let foot_tucked = flat_tuck[5].apply_point(rest_pos[10]);
        let head_tucked = flat_tuck[3].apply_point(rest_pos[4]);
        assert!(knee_tucked[1] > 0.25, "tucked knee must swing forward (+Y), got {:?}", knee_tucked);
        assert!(knee_tucked[2] > rest_pos[9][2] + 0.10, "tucked knee must lift up (+Z)");
        assert!(
            dist(foot_tucked, rest_pos[0]) < dist(rest_pos[10], rest_pos[0]) - 0.25,
            "tucked heel must pull tightly toward pelvis"
        );
        assert!(head_tucked[1] > rest_pos[4][1] + 0.12, "tucked head must curl forward (+Y)");

        // Across all 4 roll directions and mid-roll progress points, verify exact bone lengths &
        // zero joint gaps at all 7 articulated joints!
        let axes = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
        let mut raw = vec![0u8; (2 * N + 2) * nm::TRANSFORM_V_SIZE];
        let obj_base = (N + 1) * nm::TRANSFORM_V_SIZE;
        let read_p = |buf: &[u8], slot: usize| -> [f32; 3] {
            let xf = unsafe {
                core::ptr::read_unaligned(
                    buf.as_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE) as *const TransformV,
                )
            };
            [xf.trans[0], xf.trans[1], xf.trans[2]]
        };

        let bone_pairs = [
            (1, 2),  // Spine1 -> Spine3
            (2, 3),  // Spine3 -> Spine4
            (3, 4),  // Spine4 -> Head
            (5, 6),  // Two-handed grip L_Hand <-> R_Hand
            (6, 7),  // R_Hand <-> PH_R_Hand (weapon)
            (8, 9),  // L_Thigh -> L_Calf (femur length)
            (9, 10), // L_Calf -> L_Foot (tibia length)
            (11, 12), // R_Thigh -> R_Calf
        ];

        for axis in axes {
            for &prog in &[0.25f32, 0.50, 0.75] {
                for slot in 0..N {
                    let xf = TransformV {
                        rot: [0.0, 0.0, 0.0, 1.0],
                        trans: [rest_pos[slot][0], rest_pos[slot][1], rest_pos[slot][2], 0.0],
                        scale: [1.0, 1.0, 1.0, 0.0],
                    };
                    unsafe {
                        core::ptr::write_unaligned(
                            raw.as_mut_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE)
                                as *mut TransformV,
                            xf,
                        );
                    }
                }
                let sample = roll_anim::sample_roll_curve(prog);
                let tuck = roll_anim::sample_roll_tuck(prog);
                assert!(unsafe {
                    roll_anim::apply_tucked_roll_pose_to_buffer(
                        raw.as_mut_ptr() as usize,
                        N,
                        axis,
                        sample,
                        tuck,
                        &tiers,
                        1,
                        2,
                        3,
                        8,
                        9,
                        11,
                        12,
                    )
                });
                for &(a, b) in &bone_pairs {
                    let d0 = dist(rest_pos[a], rest_pos[b]);
                    let d1 = dist(read_p(&raw, a), read_p(&raw, b));
                    assert!(
                        (d1 - d0).abs() < 1e-5,
                        "tucked roll stretched bone ({a},{b}) by {:.6}m at prog={prog}",
                        (d1 - d0).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn v0118_hair_sim_suppression_gating_and_exp_smoothing_and_flight_envelope() {
        // 1. Hair simulation suppression activates ONLY for the local player's active skeleton.
        let player_skel = 0x1234_5678usize;
        let npc_skel = 0x8765_4321usize;
        assert!(!roll_anim::should_suppress_hair_sim(0, player_skel, player_skel));
        assert!(!roll_anim::should_suppress_hair_sim(1, 0, player_skel));
        assert!(!roll_anim::should_suppress_hair_sim(1, player_skel, npc_skel));
        assert!(roll_anim::should_suppress_hair_sim(1, player_skel, player_skel));
        assert!(roll_anim::should_suppress_hair_sim(2, player_skel, player_skel));

        // 2. Exponential smoothing math accuracy & smooth convergence.
        for &x in &[0.0f32, 0.1, 0.5, 1.0, 2.5, 5.0] {
            let got = roll_anim::exp_neg_f32(x);
            let expected = (-x).exp();
            assert!((got - expected).abs() < 2e-4, "exp_neg({x})={got}, expected={expected}");
        }
        let mut dir = [0.0f32, 1.0, 0.0];
        let target = [0.0f32, -1.0, 0.0]; // 180-deg flip!
        let alpha = roll_anim::exp_smooth_alpha(18.0, 1.0 / 60.0);
        for _ in 0..30 {
            let next = roll_anim::smooth_vec3_dir(dir, target, alpha);
            let len = (next[0] * next[0] + next[1] * next[1] + next[2] * next[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "smoothed aim dir must stay unit length");
            dir = next;
        }
        assert!(dir[1] < -0.95, "180-deg smoothed aim must converge smoothly, got {dir:?}");

        // 3. Smooth flight horizontal speed envelope: soft ramp-in, plateau, smooth ease-out.
        let s0 = compute_smooth_flight_hspeed(8.0, 0, 480);
        let s_mid = compute_smooth_flight_hspeed(8.0, 200, 480);
        let s_end = compute_smooth_flight_hspeed(8.0, 480, 480);
        assert!(s0 > 4.5 && s0 < 6.0, "soft ramp-in expected, got {s0}");
        assert!((s_mid - 8.0).abs() < 1e-4, "full cruise expected mid-flight, got {s_mid}");
        assert!(s_end > 1.5 && s_end < 3.0, "smooth ease-out expected at landing, got {s_end}");
    }

    #[test]
    fn v0119_hair_bounds_cache_invalidation_and_gating() {
        let player_skel = 0x1234_5678usize;
        let npc_skel = 0x8765_4321usize;

        // Active pose (Combat Roll = 1, Shootdodge/Prone/StandUp = 2): refreshes ONLY player_skel.
        assert_eq!(
            roll_anim::should_refresh_hair_bounds(1, player_skel, player_skel, 0, player_skel),
            (true, false)
        );
        assert_eq!(
            roll_anim::should_refresh_hair_bounds(2, player_skel, player_skel, 0, player_skel),
            (true, false)
        );
        assert_eq!(
            roll_anim::should_refresh_hair_bounds(2, player_skel, player_skel, 32, npc_skel),
            (false, false)
        );
        assert_eq!(
            roll_anim::should_refresh_hair_bounds(2, player_skel, player_skel, 32, 0),
            (false, false)
        );

        // Inactive with post-clear reset budget > 0: refreshes player_skel once per groom and consumes budget.
        assert_eq!(
            roll_anim::should_refresh_hair_bounds(0, 0, player_skel, 12, player_skel),
            (true, true)
        );
        assert_eq!(
            roll_anim::should_refresh_hair_bounds(0, 0, player_skel, 12, npc_skel),
            (false, false)
        );
        // Idle standing (budget == 0): zero-overhead passthrough even for player_skel.
        assert_eq!(
            roll_anim::should_refresh_hair_bounds(0, 0, player_skel, 0, player_skel),
            (false, false)
        );

        // Stale frame stamp guarantees `cur_frame.wrapping_sub(stale) > 4` across all frames including 0 and u32::MAX.
        for &cur_frame in &[0u32, 1, 4, 255, 256, 1494, 0xFFFF_FFFE, u32::MAX] {
            let stale = roll_anim::stale_frame_stamp(cur_frame);
            assert!(
                cur_frame.wrapping_sub(stale) > 4,
                "stale stamp for frame {cur_frame} failed: diff={}",
                cur_frame.wrapping_sub(stale)
            );
            // Even if cache was already 1..3 frames behind cur_frame, invalidating still yields diff > 4.
            let behind = cur_frame.wrapping_sub(2);
            let stale_behind = roll_anim::stale_frame_stamp(behind);
            assert!(cur_frame.wrapping_sub(stale_behind) > 4);
        }
    }

    #[test]
    fn v0120_flat_ground_crawl_z_grounding_eliminates_hover_gap() {
        use viper::facial::TransformV;
        use viper_rt::layout::game::native_mesh as nm;

        const N: usize = 14;
        // 0:Pelvis, 1:Spine1, 2:Spine3, 3:Spine4, 4:Head, 5:L_Hand, 6:R_Hand, 7:PH_R_Hand,
        // 8:L_Thigh, 9:L_Calf, 10:L_Foot, 11:R_Thigh, 12:R_Calf, 13:R_Foot
        let tiers: [u8; N] = [0, 1, 2, 3, 3, 3, 3, 3, 4, 5, 5, 6, 7, 7];
        let rest_pos: [[f32; 3]; N] = [
            [0.0, 0.0, 0.045],    // 0 Pelvis
            [0.0, 0.0, 0.16],     // 1 Spine1
            [0.0, 0.0, 0.40],     // 2 Spine3
            [0.0, 0.0, 0.50],     // 3 Spine4
            [0.0, 0.02, 0.68],    // 4 Head
            [-0.08, 0.48, 0.46],  // 5 L_Hand
            [0.06, 0.52, 0.46],   // 6 R_Hand
            [0.06, 0.64, 0.47],   // 7 PH_R_Hand
            [-0.10, 0.0, -0.02],  // 8 L_Thigh
            [-0.10, 0.0, -0.46],  // 9 L_Calf
            [-0.10, 0.0, -0.90],  // 10 L_Foot
            [0.10, 0.0, -0.02],   // 11 R_Thigh
            [0.10, 0.0, -0.46],   // 12 R_Calf
            [0.10, 0.0, -0.90],   // 13 R_Foot
        ];
        let mut raw = vec![0u8; (2 * N + 2) * nm::TRANSFORM_V_SIZE];
        let obj_base = (N + 1) * nm::TRANSFORM_V_SIZE;
        let read_p = |buf: &[u8], slot: usize| -> [f32; 3] {
            let xf = unsafe {
                core::ptr::read_unaligned(
                    buf.as_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE) as *const TransformV,
                )
            };
            [xf.trans[0], xf.trans[1], xf.trans[2]]
        };

        let ground_z = 12.40f32;
        let flat_center = GroundSample {
            z: ground_z,
            normal: Vec3::new(0.0, 0.0, 1.0),
        };
        let spine_world = Vec3::new(0.0, 1.0, 0.0);

        // Across Lucia (0.92 m), Jason (0.98 m), and high-capsule crawl (1.08 m), pelvis & legs
        // must ALWAYS rest snugly at `ground_z + 0.135 m` (zero floating hover gap!).
        for &clearance in &[0.92f32, 0.98, 1.08] {
            let ped_z = ground_z + clearance;
            let tgt = compute_prone_ground_target(
                ped_z,
                Some(flat_center),
                Some(ground_z),
                Some(ground_z),
                spine_world,
                0.0,
            );
            assert!(tgt.slope_pitch_rad.abs() < 1e-4);
            assert!(tgt.slope_roll_rad.abs() < 1e-4);

            for slot in 0..N {
                let mut pos = rest_pos[slot];
                // Simulate slight underlying aim/walk lean on pelvis (+0.07 Y, +0.04 Z).
                if slot == 0 {
                    pos = [0.01, 0.07, 0.085];
                }
                let xf = TransformV {
                    rot: [0.0, 0.0, 0.0, 1.0],
                    trans: [pos[0], pos[1], pos[2], 0.0],
                    scale: [1.0, 1.0, 1.0, 0.0],
                };
                unsafe {
                    core::ptr::write_unaligned(
                        raw.as_mut_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE)
                            as *mut TransformV,
                        xf,
                    );
                }
            }

            let sample = roll_anim::RigidPoseSample {
                angle_rad: SHOOTDODGE_PRONE_ANGLE_RAD,
                drop_z: SHOOTDODGE_PRONE_DROP_Z,
            };
            let grounding = roll_anim::ProneGrounding {
                ground_w: 1.0,
                drop_adj_z: tgt.drop_z - SHOOTDODGE_PRONE_DROP_Z,
                slope_pitch_rad: tgt.slope_pitch_rad,
                slope_roll_rad: tgt.slope_roll_rad,
                crawl_stride: 0.0,
            };
            let slots = roll_anim::GroundedPoseSlots {
                pelvis: Some(0),
                l_thigh: Some(8),
                l_calf: Some(9),
                l_foot: Some(10),
                r_thigh: Some(11),
                r_calf: Some(12),
                r_foot: Some(13),
            };
            let (ok, _) = unsafe {
                roll_anim::apply_shootdodge_aim_pose_grounded_to_buffer(
                    raw.as_mut_ptr() as usize,
                    N,
                    [-1.0, 0.0, 0.0],
                    sample,
                    0.0,
                    0.0,
                    [0.0, 1.0, 0.0],
                    grounding,
                    &tiers,
                    1,
                    2,
                    3,
                    slots,
                )
            };
            assert!(ok);

            let pel_world_z = ped_z + read_p(&raw, 0)[2];
            let l_knee_world_z = ped_z + read_p(&raw, 9)[2];
            let l_foot_world_z = ped_z + read_p(&raw, 10)[2];
            assert!(
                (pel_world_z - (ground_z + PRONE_PELVIS_GROUND_HEIGHT_FLAT)).abs() < 1e-3,
                "clearance={clearance}: pelvis world Z {pel_world_z} should equal ground + 0.135"
            );
            assert!(
                l_knee_world_z > ground_z + 0.08 && l_knee_world_z < ground_z + 0.22,
                "clearance={clearance}: knee world Z {l_knee_world_z} floated or clipped (ground={ground_z})"
            );
            assert!(
                l_foot_world_z > ground_z + 0.08 && l_foot_world_z < ground_z + 0.24,
                "clearance={clearance}: foot world Z {l_foot_world_z} floated or clipped (ground={ground_z})"
            );
        }

        // Side-lying (aiming sideways, `side_factor == 1.0`) smoothly raises pelvis clearance to
        // `PRONE_PELVIS_GROUND_HEIGHT_SIDE` (0.175 m) to accommodate lateral hip/shoulder width.
        let side_f = roll_anim::prone_side_lying_factor([-1.0, 0.0, 0.0], core::f32::consts::FRAC_PI_2);
        assert!((side_f - 1.0).abs() < 1e-3);
        let belly_f = roll_anim::prone_side_lying_factor([-1.0, 0.0, 0.0], 0.0);
        assert!(belly_f.abs() < 1e-3);
        let side_tgt = compute_prone_ground_target(
            ground_z + 0.96,
            Some(flat_center),
            Some(ground_z),
            Some(ground_z),
            spine_world,
            side_f,
        );
        let side_pel_h = (ground_z + 0.96) + roll_anim::ROLL_PIVOT_Z + side_tgt.drop_z - ground_z;
        assert!((side_pel_h - PRONE_PELVIS_GROUND_HEIGHT_SIDE).abs() < 1e-3);
    }

    #[test]
    fn v0120_uphill_downhill_and_stair_slope_alignment_all_four_directions() {
        use viper::facial::{quat_rotate_vec3, TransformV};
        use viper_rt::layout::game::native_mesh as nm;

        let basis_n = math::basis(0.0);
        let dives = [
            ("Forward", roll_anim::local_axis_for_cardinal(0.0, 1.0)),
            ("Right", roll_anim::local_axis_for_cardinal(1.0, 0.0)),
            ("Left", roll_anim::local_axis_for_cardinal(-1.0, 0.0)),
            ("Backward", roll_anim::local_axis_for_cardinal(0.0, -1.0)),
        ];

        const N: usize = 11;
        let tiers: [u8; N] = [0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 3];
        let rest_pos: [[f32; 3]; N] = [
            [0.0, 0.0, 0.045],   // 0 Pelvis
            [-0.10, 0.0, -0.88], // 1 L_Foot
            [0.10, 0.0, -0.88],  // 2 R_Foot
            [0.0, 0.0, 0.16],    // 3 Spine1
            [0.0, 0.0, 0.28],    // 4 Spine2
            [0.0, 0.0, 0.40],    // 5 Spine3
            [0.0, 0.0, 0.50],    // 6 Spine4
            [0.0, 0.02, 0.68],   // 7 Head
            [-0.08, 0.48, 0.46], // 8 L_Hand
            [0.06, 0.52, 0.46],  // 9 R_Hand
            [0.06, 0.64, 0.47],  // 10 PH_R_Hand
        ];
        let mut raw = vec![0u8; (2 * N + 2) * nm::TRANSFORM_V_SIZE];
        let obj_base = (N + 1) * nm::TRANSFORM_V_SIZE;
        let read_obj = |buf: &[u8], slot: usize| -> TransformV {
            unsafe {
                core::ptr::read_unaligned(
                    buf.as_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE) as *const TransformV,
                )
            }
        };

        // Test +20 deg uphill, -20 deg downhill, and +28 deg staircase (flat tread normal [0,0,1]!).
        let slope_cases: [(&str, f32, bool); 3] = [
            ("Uphill +20deg", 20.0f32.to_radians(), false),
            ("Downhill -20deg", (-20.0f32).to_radians(), false),
            ("Stairs +28deg (flat tread normal)", 28.0f32.to_radians(), true),
        ];

        for (dive_name, axis) in dives {
            let spine_w = compute_prone_spine_world(axis, basis_n);
            for (slope_name, slope_rad, flat_tread_normal) in slope_cases {
                let gz = 5.0f32;
                let ped_z = gz + 0.96;
                let dz = PRONE_PROBE_SPAN_M * slope_rad.tan();
                let normal = if flat_tread_normal {
                    Vec3::new(0.0, 0.0, 1.0)
                } else {
                    Vec3::new(
                        -spine_w.x * slope_rad.sin(),
                        -spine_w.y * slope_rad.sin(),
                        slope_rad.cos(),
                    )
                };
                let tgt = compute_prone_ground_target(
                    ped_z,
                    Some(GroundSample { z: gz, normal }),
                    Some(gz + dz),
                    Some(gz - dz),
                    spine_w,
                    0.0,
                );
                assert!(
                    (tgt.slope_pitch_rad - slope_rad).abs() < 0.01,
                    "{dive_name} {slope_name}: expected pitch {slope_rad}, got {}",
                    tgt.slope_pitch_rad
                );

                for slot in 0..N {
                    let xf = TransformV {
                        rot: [0.0, 0.0, 0.0, 1.0],
                        trans: [rest_pos[slot][0], rest_pos[slot][1], rest_pos[slot][2], 0.0],
                        scale: [1.0, 1.0, 1.0, 0.0],
                    };
                    unsafe {
                        core::ptr::write_unaligned(
                            raw.as_mut_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE)
                                as *mut TransformV,
                            xf,
                        );
                    }
                }
                let sample = roll_anim::RigidPoseSample {
                    angle_rad: SHOOTDODGE_PRONE_ANGLE_RAD,
                    drop_z: SHOOTDODGE_PRONE_DROP_Z,
                };
                let grounding = roll_anim::ProneGrounding {
                    ground_w: 1.0,
                    drop_adj_z: tgt.drop_z - SHOOTDODGE_PRONE_DROP_Z,
                    slope_pitch_rad: tgt.slope_pitch_rad,
                    slope_roll_rad: tgt.slope_roll_rad,
                    crawl_stride: 0.0,
                };
                let aim_dir = [0.0, 1.0, 0.0];
                let body_roll = roll_anim::compute_target_body_roll_rad(axis, aim_dir);
                let (ok, _) = unsafe {
                    roll_anim::apply_shootdodge_aim_pose_grounded_to_buffer(
                        raw.as_mut_ptr() as usize,
                        N,
                        axis,
                        sample,
                        body_roll,
                        0.0,
                        aim_dir,
                        grounding,
                        &tiers,
                        3,
                        5,
                        6,
                        roll_anim::GroundedPoseSlots {
                            pelvis: Some(0),
                            ..roll_anim::GroundedPoseSlots::default()
                        },
                    )
                };
                assert!(ok);

                // Centerline Feet-midpoint -> Pelvis vector must align parallel to the slope surface!
                let pel = read_obj(&raw, 0).trans;
                let lf = read_obj(&raw, 1).trans;
                let rf = read_obj(&raw, 2).trans;
                let mid_foot = [
                    0.5 * (lf[0] + rf[0]),
                    0.5 * (lf[1] + rf[1]),
                    0.5 * (lf[2] + rf[2]),
                ];
                let dx_h = (pel[0] - mid_foot[0]) * spine_w.x + (pel[1] - mid_foot[1]) * spine_w.y;
                let dz_body = pel[2] - mid_foot[2];
                let body_pitch = dz_body.atan2(dx_h);
                assert!(
                    (body_pitch - slope_rad).abs() < 0.02,
                    "{dive_name} {slope_name}: body pitch {:.3} missed slope {:.3}",
                    body_pitch,
                    slope_rad
                );

                // Weapon bone (`PH_R_Hand`) must STILL aim dead-on the live crosshair on slopes!
                let ph_r = read_obj(&raw, 10);
                let gun_fwd = quat_rotate_vec3(ph_r.rot, [0.0, 1.0, 0.0]);
                let dot = gun_fwd[0] * aim_dir[0]
                    + gun_fwd[1] * aim_dir[1]
                    + gun_fwd[2] * aim_dir[2];
                assert!(
                    dot > 0.999,
                    "{dive_name} {slope_name}: weapon aim drifted on slope (dot={dot})"
                );
            }
        }

        // Cross-slope lateral roll (+15 deg left side higher) and cliff/wall outlier rejection.
        let side_rad = 15.0f32.to_radians();
        let cross_tgt = compute_prone_ground_target(
            10.96,
            Some(GroundSample {
                z: 10.0,
                normal: Vec3::new(side_rad.sin(), 0.0, side_rad.cos()), // normal tilts +X -> left (-X) is higher!
            }),
            Some(10.0),
            Some(10.0),
            Vec3::new(0.0, 1.0, 0.0),
            0.0,
        );
        assert!((cross_tgt.slope_roll_rad - side_rad).abs() < 0.01);

        // Cliff drop-off at head (-3.0 m) & wall spike at feet (+2.0 m) must both be rejected cleanly.
        let outlier_tgt = compute_prone_ground_target(
            10.96,
            Some(GroundSample {
                z: 10.0,
                normal: Vec3::new(0.0, 0.0, 1.0),
            }),
            Some(7.0),  // cliff drop-off (> 0.55 m) -> ignored
            Some(12.0), // wall spike (> 0.55 m) -> ignored
            Vec3::new(0.0, 1.0, 0.0),
            0.0,
        );
        assert!(outlier_tgt.slope_pitch_rad.abs() < 1e-4);
    }

    #[test]
    fn v0120_curb_stair_ema_smoothing_and_walk_leg_neutralization() {
        use viper::facial::TransformV;
        use viper_rt::layout::game::native_mesh as nm;

        // 1. Curb / stair step discontinuity smoothed at 60 FPS via exponential smoothing:
        //    no single-frame pop, smooth monotonic convergence within ~250 ms.
        let dt_s = 1.0f32 / 60.0;
        let a_drop = roll_anim::exp_smooth_alpha(14.0, dt_s);
        let a_slope = roll_anim::exp_smooth_alpha(11.0, dt_s);
        let mut cur_drop = -0.87f32;
        let target_drop = -0.71f32; // +0.16 m curb step-up
        let mut cur_pitch = 0.0f32;
        let target_pitch = 25.0f32.to_radians();
        for _ in 0..20 {
            let next_drop = cur_drop + (target_drop - cur_drop) * a_drop;
            let next_pitch = cur_pitch + (target_pitch - cur_pitch) * a_slope;
            assert!((next_drop - cur_drop).abs() < 0.04, "curb drop_z step too abrupt");
            assert!((next_pitch - cur_pitch).abs() < 0.09, "stair pitch step too abrupt");
            assert!(next_drop >= cur_drop - 1e-6);
            assert!(next_pitch >= cur_pitch - 1e-6);
            cur_drop = next_drop;
            cur_pitch = next_pitch;
        }
        assert!((cur_drop - target_drop).abs() < 0.01);
        assert!((cur_pitch - target_pitch).abs() < 0.02);

        // 2. Standing aim-walk leg scissoring (+/-25 deg thigh stride, -35 deg knee bend) must be
        //    neutralized flush onto the terrain plane during prone crawl while preserving exact
        //    femur/tibia lengths and zero floor-clipping when rolled supine.
        const N: usize = 14;
        let tiers: [u8; N] = [0, 1, 2, 3, 3, 3, 3, 3, 4, 5, 5, 6, 7, 7];
        let femur = 0.44f32;
        let tibia = 0.44f32;
        let a_l = 25.0f32.to_radians();
        let a_r = (-25.0f32).to_radians();
        let l_thigh = [-0.10f32, 0.0, -0.02];
        let l_calf = [
            l_thigh[0],
            l_thigh[1] + femur * a_l.sin(),
            l_thigh[2] - femur * a_l.cos(),
        ];
        let l_foot = [
            l_calf[0],
            l_calf[1] - tibia * (10.0f32.to_radians()).sin(),
            l_calf[2] - tibia * (10.0f32.to_radians()).cos(),
        ];
        let r_thigh = [0.10f32, 0.0, -0.02];
        let r_calf = [
            r_thigh[0],
            r_thigh[1] + femur * a_r.sin(),
            r_thigh[2] - femur * a_r.cos(),
        ];
        let r_foot = [
            r_calf[0],
            r_calf[1] - tibia * (45.0f32.to_radians()).sin(),
            r_calf[2] - tibia * (45.0f32.to_radians()).cos(),
        ];
        let walk_pos: [[f32; 3]; N] = [
            [0.0, 0.0, 0.045],   // 0 Pelvis
            [0.0, 0.0, 0.16],    // 1 Spine1
            [0.0, 0.0, 0.40],    // 2 Spine3
            [0.0, 0.0, 0.50],    // 3 Spine4
            [0.0, 0.02, 0.68],   // 4 Head
            [-0.08, 0.48, 0.46], // 5 L_Hand
            [0.06, 0.52, 0.46],  // 6 R_Hand
            [0.06, 0.64, 0.47],  // 7 PH_R_Hand
            l_thigh,             // 8 L_Thigh
            l_calf,              // 9 L_Calf
            l_foot,              // 10 L_Foot
            r_thigh,             // 11 R_Thigh
            r_calf,              // 12 R_Calf
            r_foot,              // 13 R_Foot
        ];
        let dist3 = |a: [f32; 3], b: [f32; 3]| -> f32 {
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        let mut raw = vec![0u8; (2 * N + 2) * nm::TRANSFORM_V_SIZE];
        let obj_base = (N + 1) * nm::TRANSFORM_V_SIZE;
        let read_p = |buf: &[u8], slot: usize| -> [f32; 3] {
            let xf = unsafe {
                core::ptr::read_unaligned(
                    buf.as_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE) as *const TransformV,
                )
            };
            [xf.trans[0], xf.trans[1], xf.trans[2]]
        };
        let slots = roll_anim::GroundedPoseSlots {
            pelvis: Some(0),
            l_thigh: Some(8),
            l_calf: Some(9),
            l_foot: Some(10),
            r_thigh: Some(11),
            r_calf: Some(12),
            r_foot: Some(13),
        };
        let sample = roll_anim::RigidPoseSample {
            angle_rad: SHOOTDODGE_PRONE_ANGLE_RAD,
            drop_z: SHOOTDODGE_PRONE_DROP_Z,
        };

        // Test both belly-down active crawl (`body_roll = 0`, `crawl_stride = +1.0`) AND supine
        // crawl (`body_roll = PI`, `crawl_stride = +1.0`).
        for &(label, body_roll, aim_dir) in &[
            ("Belly-down crawl", 0.0f32, [0.0f32, 1.0, 0.0]),
            ("Supine back-crawl", core::f32::consts::PI, [0.0f32, -1.0, 0.0]),
        ] {
            for slot in 0..N {
                let xf = TransformV {
                    rot: [0.0, 0.0, 0.0, 1.0],
                    trans: [walk_pos[slot][0], walk_pos[slot][1], walk_pos[slot][2], 0.0],
                    scale: [1.0, 1.0, 1.0, 0.0],
                };
                unsafe {
                    core::ptr::write_unaligned(
                        raw.as_mut_ptr().add(obj_base + slot * nm::TRANSFORM_V_SIZE)
                            as *mut TransformV,
                        xf,
                    );
                }
            }
            let grounding = roll_anim::ProneGrounding {
                ground_w: 1.0,
                drop_adj_z: 0.0,
                slope_pitch_rad: 0.0,
                slope_roll_rad: 0.0,
                crawl_stride: compute_crawl_stride(0.185, true), // peak left splay (~+1.0)
            };
            let (ok, _) = unsafe {
                roll_anim::apply_shootdodge_aim_pose_grounded_to_buffer(
                    raw.as_mut_ptr() as usize,
                    N,
                    [-1.0, 0.0, 0.0],
                    sample,
                    body_roll,
                    0.0,
                    aim_dir,
                    grounding,
                    &tiers,
                    1,
                    2,
                    3,
                    slots,
                )
            };
            assert!(ok);

            let pel = read_p(&raw, 0);
            let lt = read_p(&raw, 8);
            let lc = read_p(&raw, 9);
            let lf = read_p(&raw, 10);
            let rt = read_p(&raw, 11);
            let rc = read_p(&raw, 12);
            let rf = read_p(&raw, 13);

            // Bone lengths must remain strictly invariant (< 1e-5 m)!
            assert!((dist3(lt, lc) - femur).abs() < 1e-5, "{label}: L femur stretched");
            assert!((dist3(lc, lf) - tibia).abs() < 1e-5, "{label}: L tibia stretched");
            assert!((dist3(rt, rc) - femur).abs() < 1e-5, "{label}: R femur stretched");
            assert!((dist3(rc, rf) - tibia).abs() < 1e-5, "{label}: R tibia stretched");

            // Knees and feet must lie flush on the ground plane (NOT kicking +/-0.30 m vertically)!
            assert!(
                (lc[2] - pel[2]).abs() < 0.01,
                "{label}: L knee z drifted from pelvis plane ({} vs {})",
                lc[2],
                pel[2]
            );
            assert!(
                (rc[2] - pel[2]).abs() < 0.01,
                "{label}: R knee z drifted from pelvis plane ({} vs {})",
                rc[2],
                pel[2]
            );
            assert!(
                lf[2] >= pel[2] - 0.005 && lf[2] <= pel[2] + 0.06,
                "{label}: L foot clipped underground or floated ({} vs pelvis {})",
                lf[2],
                pel[2]
            );
            assert!(
                rf[2] >= pel[2] - 0.005 && rf[2] <= pel[2] + 0.06,
                "{label}: R foot clipped underground or floated ({} vs pelvis {})",
                rf[2],
                pel[2]
            );

            // Belly-down left crawl stride splays L knee outward (-X) parallel to the ground;
            // supine keeps both feet completely flat on the ground plane.
            if body_roll.abs() < 0.1 {
                assert!(lc[0] < lt[0] - 0.05, "belly-down crawl should splay L knee outward (-X)");
            } else {
                assert!(
                    (lf[2] - pel[2]).abs() < 1e-3 && (rf[2] - pel[2]).abs() < 1e-3,
                    "supine legs must stay completely flat on ground plane"
                );
            }
        }
    }
}
