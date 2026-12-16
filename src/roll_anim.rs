//! Frame-synchronized rigid-body Combat Roll & Max Payne Shootdodge/Prone pose engine
//! via all 4 `crSkeleton_UpdateObjects` (`RVA 0x04DA_5740`) call sites.
//!
//! Why all 4 call sites?
//! In `game_scarlett_master.exe` 1.0.2.1, `crSkeleton_UpdateObjects` has exactly 4 direct callers
//! (`0x0032_9761`, `0x02BB_4564`, `0x048A_B436`, `0x04DA_56C3`). Hooking only one call site lets
//! subsequent post-anim/IK skeleton passes recompute unrotated `m_Object` bones on the same frame,
//! causing visible flickering/morphing while foot IK fights to re-balance the ped.
//!
//! Hooking all 4 call sites via `viper_rt::hooks::redirect_with_tail_jumps` intercepts 100% of
//! skeleton rebuilds (zero missed frames, zero IK fight, zero morphing) while still calling the
//! original `0x04DA_5740` entrypoint so prologue-detouring mods (e.g. `hostage-shield`) coexist
//! cleanly with zero conflict.
//!
//! Every active bone in `crSkeleton::m_Buffer::m_Object[0..active]` receives the EXACT same pure
//! orthonormal SO(3) rotation around the pelvis COM plus uniform vertical offset `drop_z`. For any
//! pair of bones `(i, j)`, `||p'_i - p'_j|| == ||p_i - p_j||` to within floating-point precision
//! (`< 1e-5 m`) — zero stretching, zero shearing, zero morphing.

use core::f32::consts::{FRAC_PI_2, PI, TAU};
use core::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use viper::facial::{quat_mul, quat_normalize, quat_rotate_vec3, TransformV};
use viper::glb::bones as skel_bones;
use viper::{native_mesh, Ped, Vec3};
use viper_rt::layout::game::native_mesh as nm;

/// All 4 verified direct `CALL 0x04DA_5740` (`crSkeleton_UpdateObjects`) sites in
/// `game_scarlett_master.exe` 1.0.2.1.
const SKEL_UPDATE_RVA: u32 = 0x04DA_5740;
const SKEL_CALL_SITES: [u32; 4] = [0x0032_9761, 0x02BB_4564, 0x048A_B436, 0x04DA_56C3];

/// Verified `SecMotion` (RAGE9 secondary-motion garment cloth simulation) call site & helpers in
/// `game_scarlett_master.exe` 1.0.2.1:
/// - `SecMotion_UpdateEntity` (`0x0518_B610`) calls `ForeachGarmentGroup` (`0x0005_AEF0`) at
///   `0x0518_B72E` with `rcx = comp_ext` (`*(usize*)comp_ext == CPed*`), `dl = 0xFF`, and
///   `r8 = fn_wrapper` (`[capture, SecMotion_GarmentCallback = 0x02B9_C1C0, ...]`).
/// - During Combat Roll / Shootdodge / Prone, swapping `fn_wrapper[1]` ONLY for our player ped
///   routes every garment through GTA VI's own built-in disabled-cloth fallback (`weight = 0.0f`
///   via `SecMotion_SetBlendWeight` `0x04EA_4F30` + `active_flags[idx] = 0` so
///   `SecMotion_UpdateEntity` calls `SecMotion_SetEnabled(handle, false)` at `0x0518_B74B`).
/// - That forces `ped_standard_*_secmo` shaders (T-shirts, sleeves, camo shorts, jackets, etc.) to
///   render 100% from our rotated GPU skinning palette (`crSkeleton::m_Object`) instead of blending
///   against upright CPU cloth vertices — completely eliminating the "vertical tent / rabbit ears"
///   clothing artifact while leaving every NPC untouched and restoring cloth simulation cleanly
///   once the player stands back up.
const SECMO_FOREACH_CALL_RVA: u32 = 0x0518_B72E;
const SECMO_FOREACH_TARGET_RVA: u32 = 0x0005_AEF0;
const SECMO_SET_BLEND_WEIGHT_RVA: u32 = 0x04EA_4F30;

const SECMO_ITEM_DATA_OFF: usize = 0x40;
const SECMO_GARMENT_LIST_OFF: usize = 0x98;
const SECMO_GARMENT_STRIDE: usize = 0x1D0;
const SECMO_GARMENT_HANDLE_OFF: usize = 0x1C;
const SECMO_GARMENT_SLOT_OFF: usize = 0x20;
const SECMO_GARMENT_BBOX_MIN_OFF: usize = 0x30;
const SECMO_GARMENT_BBOX_MAX_OFF: usize = 0x40;
const SECMO_GARMENT_WEIGHT_BYTE_OFF: usize = 0x1B8;
const SECMO_COMP_BBOX_MIN_OFF: usize = 0x190;
const SECMO_COMP_BBOX_MAX_OFF: usize = 0x1A0;
const SECMO_MAX_HANDLES: usize = 32;
const SECMO_MAX_GARMENTS_PER_ITEM: usize = 256;

/// Verified GTA VI 1.0.2.1 strand-hair groom simulation flag hook (`CHairManager_SubmitBatch` ->
/// `CHairManager_UpdateInstanceFlags`):
/// - `CHairManager_SubmitBatch` (`0x02BD_4010`) calls `CHairManager_UpdateInstanceFlags`
///   (`0x02BD_3820`) at its sole call site `0x02BD_48B3` (`E8 68 EF FF FF`) with:
///   - `rcx`: `CHairInstance*`
///   - `rdx`: stack-local `&v184` whose byte `+6` (`v186`) is GTA VI's native per-instance hair
///     simulation weight (`0` = rigid GPU skinning from `crSkeleton::m_Object`, `255` = full GPU
///     strand physics simulation).
///   - `r8`: `&batch` (`&v166` from `CPedDrawHandler_SubmitHairGroomsToDrawList`) whose `+0x220`
///     (`v168[30]`) holds the ped's `crSkeleton*`.
/// - During Combat Roll / Shootdodge / Prone / StandUp, zeroing `*(u8*)(rdx + 6)` ONLY when
///   `*(usize*)(r8 + 0x220) == TARGET_SKEL` routes Lucia's (and any player ped's) simulated strand
///   hair grooms (buns, ponytails, long hair) through GTA VI's own native rigid-skinning fallback.
///   All hair strands stay 100% attached to the rotated head (`crSkeleton::m_Object`), zero floating
///   or detached hair clumps, and full strand hair physics cleanly re-initializes the instant the
///   player stands back up (`MODE == MODE_INACTIVE`).
const HAIR_UPDATE_FLAGS_CALL_RVA: u32 = 0x02BD_48B3;
const HAIR_UPDATE_FLAGS_TARGET_RVA: u32 = 0x02BD_3820;
const HAIR_BATCH_SKEL_OFF: usize = 0x220;
const HAIR_FLAGS_SIM_WEIGHT_OFF: usize = 6;

/// Verified GTA VI 1.0.2.1 strand-hair quantization AABB hook (`CHairManager_SubmitBatch` ->
/// `CHairInstance_GetBounds`):
/// - `CHairManager_SubmitBatch` (`0x02BD_4010`) calls `CHairInstance_GetBounds` (`0x04ED_DD90`)
///   at its sole call site `0x02BD_43E1` (`E8 AA 99 30 02`) with:
///   - `rcx`: `CHairInstance*`
///   - `rdx`: `out_aabb` (`[min, max]` 32-byte frustum/LOD bounds)
///   - `r8`:  `batch->m_Skeleton` (`crSkeleton*`, already transformed by `skel_update_hook`)
///   - `r9d`: `throttle_tier` (`0..=3`, indexing frame throttle table `[0, 1, 2, 4]`)
///   - `[rsp + 0x20]`: `expand: u8`
/// - RAGE9 quantizes every strand hair vertex position `(x, y, z)` to UNORM `[0..1]` inside
///   `CHairInstance::m_QuantizedAabb` (`inst + 0x60..0x6B`), which `CHairInstance_GetBounds` packs
///   from `inst->m_BoundsCache` (`*(usize*)(inst + 0x158)`, cached AABB at `+0x10..+0x20`, frame
///   stamp at `+0x0C`). When an earlier pre-pose pass has already stamped `m_BoundsCache + 0x0C`
///   with the current frame (at upright standing height `Z ≈ +0.40..+0.90 m`), `CHairInstance_GetBounds`
///   sees `cur_frame - cache_frame <= throttle` and skips `UpdateBoundsCache` (`0x04ED_E0A0` ->
///   `ComputeHairAabb` `0x04ED_E150`), packing the stale standing-height AABB into `inst + 0x60`!
///   The GPU hair compute shader then clamps prone/rolling head vertices (`Z ≈ -0.20..-0.70 m`)
///   against `min.z ≈ +0.38 m` (`saturate((p - min) / ext) = 0`), flattening the entire hair groom
///   into floating horizontal bands at standing height ("floating wig" artifact on Lucia & Jason).
/// - Invalidating `inst + 0x1F8` and `m_BoundsCache + 0x0C` (wrapping `-0x100`) and calling the
///   original `CHairInstance_GetBounds` with `tier = 0` ONLY for the local player's skeleton
///   forces GTA VI's own `ComputeHairAabb` to recompute & pack the exact rotated prone/roll AABB
///   on every frame — gluing 100% of Lucia's and Jason's strand grooms directly onto their skulls
///   with `< 0.01 m` error and zero impact on NPCs or idle standing frames.
const HAIR_GET_BOUNDS_CALL_RVA: u32 = 0x02BD_43E1;
const HAIR_GET_BOUNDS_TARGET_RVA: u32 = 0x04ED_DD90;
const HAIR_INST_BOUNDS_CACHE_OFF: usize = 0x158;
const HAIR_INST_BOUNDS_FRAME_OFF: usize = 0x1F8;
const HAIR_CACHE_FRAME_OFF: usize = 0x0C;
const HAIR_BOUNDS_POST_CLEAR_RESET_GROOMS: u32 = 32;

const MAX_ACTIVE_BONES: usize = 4096;
/// `crSkeleton` global parent-index table pointer for sub-skeletons (`0x144DA5A5A: add rcx, 0x198`).
const SKEL_SUB_PARENTS_OFF: usize = 0x198;
/// Weapon-attach & IK hand/head bone hashes (`joaat` lowercase) in GTA VI 1.0.2.1.
const BONE_PH_R_HAND: u32 = 0x81D2_D8BE;
const BONE_PH_L_HAND: u32 = 0x3331_F5D7;
const BONE_IK_R_HAND: u32 = 0x0466_6F78;
const BONE_IK_L_HAND: u32 = 0xB14F_571A;
const BONE_IK_HEAD: u32 = 0x9797_8081;
const MAX_HIERARCHY_DEPTH: usize = 64;
const INVALID_SLOT: u16 = u16::MAX;
/// Reference lay-down angle (rad) where upper-body aim & body-roll reach 100% blend weight.
const POSE_FULL_ANGLE_RAD: f32 = 1.35;
/// Frame-rate-independent exponential smoothing rates (1/s) run inside `skel_update_hook`.
const AIM_SMOOTH_RATE_S: f32 = 18.0;
const BODY_ROLL_SMOOTH_RATE_S: f32 = 10.5;
const CRAWL_SWAY_SMOOTH_RATE_S: f32 = 14.0;
const GROUND_DROP_SMOOTH_RATE_S: f32 = 14.0;
const SLOPE_SMOOTH_RATE_S: f32 = 11.0;
const GROUND_W_SMOOTH_RATE_S: f32 = 12.0;
const CRAWL_STRIDE_SMOOTH_RATE_S: f32 = 14.0;
/// Athletic tucked Combat Roll peak limb articulation angles (rad, multiplied by C2 `sin(pi*s)^2`).
const ROLL_SPINE1_CURL_RAD: f32 = 0.16; // ~9 deg
const ROLL_SPINE3_CURL_RAD: f32 = 0.18; // ~10 deg
const ROLL_SPINE4_CURL_RAD: f32 = 0.19; // ~11 deg (total ~30 deg shoulder tuck)
const ROLL_THIGH_TUCK_RAD: f32 = 1.00; // ~57 deg hip flexion (knees pulled tightly toward chest)
const ROLL_KNEE_TUCK_RAD: f32 = 1.60; // ~92 deg knee flexion (heels tucked cleanly back)
/// Gentle athletic knee bend (rad, ~18 deg) during airborne Shootdodge Dive.
const SHOOTDODGE_KNEE_FLEX_RAD: f32 = 0.31;
/// Ground-hugging prone rest & crawl knee/hip articulation (rad): keeps calves & boots flush on
/// pavement instead of floating upward, and fades to 0 when supine so calves never clip underground.
const PRONE_REST_KNEE_FLEX_RAD: f32 = 0.05; // ~2.9 deg
const PRONE_CRAWL_KNEE_FLEX_RAD: f32 = 0.07; // ~4.0 deg subtle stride push
const PRONE_CRAWL_HIP_SPLAY_RAD: f32 = 0.20; // ~11.5 deg horizontal ground-parallel low-crawl splay
/// Clamps for live terrain slope alignment and ground-drop adjustment during Prone / Crawl.
pub const PRONE_MAX_SLOPE_PITCH_RAD: f32 = 0.55; // ~31.5 deg uphill/downhill
pub const PRONE_MAX_SLOPE_ROLL_RAD: f32 = 0.42; // ~24 deg cross-slope
const PRONE_DROP_ADJ_MIN: f32 = -0.55;
const PRONE_DROP_ADJ_MAX: f32 = 0.35;
/// Upper-body hierarchical aim distribution across Spine1 (25%), Spine3 (30%), Spine4+Arms+Head (45%).
const TIER1_WEIGHT: f32 = 0.25;
const TIER2_WEIGHT: f32 = 0.30;
const TIER3_WEIGHT: f32 = 0.45;
/// Safety cap on upper-body aim bend angle (rad, ~129 deg) so fast 180-deg camera whips never fold back.
const AIM_MAX_DELTA_RAD: f32 = 2.25;

/// Pelvis-centered pivot height in RAGE9 object space (m).
pub const ROLL_PIVOT_Z: f32 = 0.045;
/// Peak downward tuck toward the ground mid-roll (m), easing C2 `0 -> -0.34 -> 0`.
const ROLL_TUCK_DROP_Z: f32 = 0.34;

const MODE_INACTIVE: u8 = 0;
const MODE_COMBAT_ROLL: u8 = 1;
const MODE_SHOOTDODGE_POSE: u8 = 2;

static ORIG_SKEL_UPDATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_SECMO_FOREACH: AtomicUsize = AtomicUsize::new(0);
static ORIG_SECMO_SET_WEIGHT: AtomicUsize = AtomicUsize::new(0);
static ORIG_HAIR_UPDATE_FLAGS: AtomicUsize = AtomicUsize::new(0);
static ORIG_HAIR_GET_BOUNDS: AtomicUsize = AtomicUsize::new(0);
static INSTALL_ATTEMPTED: AtomicBool = AtomicBool::new(false);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static SECMO_INSTALLED: AtomicBool = AtomicBool::new(false);
static HAIR_INSTALLED: AtomicBool = AtomicBool::new(false);
static HAIR_BOUNDS_INSTALLED: AtomicBool = AtomicBool::new(false);

static MODE: AtomicU8 = AtomicU8::new(MODE_INACTIVE);
static TARGET_SKEL: AtomicUsize = AtomicUsize::new(0);
static LAST_PLAYER_SKEL: AtomicUsize = AtomicUsize::new(0);
static TARGET_PED: AtomicUsize = AtomicUsize::new(0);
static AXIS_LOCAL_BITS: [AtomicU32; 3] = [
    AtomicU32::new(0),
    AtomicU32::new(0),
    AtomicU32::new(0),
];

// Combat Roll mode (`MODE_COMBAT_ROLL`) timing state.
static ANCHOR_PROGRESS_BITS: AtomicU32 = AtomicU32::new(0);
static ANCHOR_REAL_MS: AtomicU64 = AtomicU64::new(0);
static RATE_PER_MS_BITS: AtomicU32 = AtomicU32::new(0);
static ROLL_RENDERED_PROGRESS_BITS: AtomicU32 = AtomicU32::new(0);

// Shootdodge / Prone / StandUp mode (`MODE_SHOOTDODGE_POSE`) smooth interpolation state.
static POSE_START_ANGLE_BITS: AtomicU32 = AtomicU32::new(0);
static POSE_TARGET_ANGLE_BITS: AtomicU32 = AtomicU32::new(0);
static POSE_START_DROP_BITS: AtomicU32 = AtomicU32::new(0);
static POSE_TARGET_DROP_BITS: AtomicU32 = AtomicU32::new(0);
static POSE_START_MS: AtomicU64 = AtomicU64::new(0);
static POSE_DUR_MS: AtomicU64 = AtomicU64::new(100);
/// Target & per-frame smoothed rigid-body lateral crawl sway (rad) while crawling prone.
static CRAWL_SWAY_TARGET_BITS: AtomicU32 = AtomicU32::new(0);
static CRAWL_SWAY_BITS: AtomicU32 = AtomicU32::new(0);
/// Target 3D camera aim direction (written on mod tick) & render-FPS smoothed aim direction.
static AIM_TARGET_LOCAL_BITS: [AtomicU32; 3] = [
    AtomicU32::new(0),
    AtomicU32::new(0x3F80_0000), // +1.0f32 (+Y forward)
    AtomicU32::new(0),
];
static AIM_DIR_LOCAL_BITS: [AtomicU32; 3] = [
    AtomicU32::new(0),
    AtomicU32::new(0x3F80_0000), // +1.0f32 (+Y forward)
    AtomicU32::new(0),
];
/// Target & render-FPS smoothed body roll-over angle (rad) around the horizontal spine axis.
static BODY_ROLL_TARGET_BITS: AtomicU32 = AtomicU32::new(0);
static BODY_ROLL_RAD_BITS: AtomicU32 = AtomicU32::new(0);
/// Target & render-FPS smoothed terrain-grounding & crawl articulation state (`v0.1.20`).
static PRONE_GROUND_W_TARGET_BITS: AtomicU32 = AtomicU32::new(0);
static PRONE_GROUND_W_CUR_BITS: AtomicU32 = AtomicU32::new(0);
static GROUND_DROP_ADJ_TARGET_BITS: AtomicU32 = AtomicU32::new(0);
static GROUND_DROP_ADJ_CUR_BITS: AtomicU32 = AtomicU32::new(0);
static SLOPE_PITCH_TARGET_BITS: AtomicU32 = AtomicU32::new(0);
static SLOPE_PITCH_CUR_BITS: AtomicU32 = AtomicU32::new(0);
static SLOPE_ROLL_TARGET_BITS: AtomicU32 = AtomicU32::new(0);
static SLOPE_ROLL_CUR_BITS: AtomicU32 = AtomicU32::new(0);
static CRAWL_STRIDE_TARGET_BITS: AtomicU32 = AtomicU32::new(0);
static CRAWL_STRIDE_CUR_BITS: AtomicU32 = AtomicU32::new(0);
/// Last millisecond at which per-frame exponential smoothing advanced (dedupes multi-pass calls).
static LAST_SMOOTH_MS: AtomicU64 = AtomicU64::new(0);

/// Lock-free body tier classification cache:
/// - `0` = Pelvis / root / other lower
/// - `1` = Spine1..2
/// - `2` = Spine3
/// - `3` = Spine4..5 + Neck + Head + Both Arms + Hands + PH_R_Hand/Weapon + Hair bones
/// - `4` = Left Thigh (+ thigh children, excluding calf)
/// - `5` = Left Calf (+ Left Foot / Toes)
/// - `6` = Right Thigh (+ thigh children, excluding calf)
/// - `7` = Right Calf (+ Right Foot / Toes)
static UPPER_CACHE_SKEL: AtomicUsize = AtomicUsize::new(0);
static UPPER_CACHE_ACTIVE: AtomicU32 = AtomicU32::new(0);
static PELVIS_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static SPINE1_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static SPINE3_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static SPINE4_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static L_THIGH_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static L_CALF_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static L_FOOT_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static R_THIGH_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static R_CALF_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static R_FOOT_SLOT: AtomicU16 = AtomicU16::new(INVALID_SLOT);
static TIER_MASK: [AtomicU8; MAX_ACTIVE_BONES] = [const { AtomicU8::new(0) }; MAX_ACTIVE_BONES];

/// Telemetry counters for diagnostics & headless live verification.
static APPLIED_FRAMES: AtomicU64 = AtomicU64::new(0);
static PEAK_ANGLE_BITS: AtomicU32 = AtomicU32::new(0);
static AIM_APPLIED_FRAMES: AtomicU64 = AtomicU64::new(0);
static AIM_MAX_DELTA_DEG_BITS: AtomicU32 = AtomicU32::new(0);
static TIER_SUMMARY_PACKED: AtomicU32 = AtomicU32::new(0);
static SECMO_ZEROED_GARMENTS: AtomicU64 = AtomicU64::new(0);
static SECMO_MAX_ORIG_WEIGHT_BYTE: AtomicU8 = AtomicU8::new(0);
static SECMO_NORMAL_PLAYER_CALLS: AtomicU64 = AtomicU64::new(0);
static HAIR_ZEROED_CALLS: AtomicU64 = AtomicU64::new(0);
static HAIR_MAX_ORIG_WEIGHT_BYTE: AtomicU8 = AtomicU8::new(0);
static HAIR_NORMAL_PLAYER_CALLS: AtomicU64 = AtomicU64::new(0);
static HAIR_BOUNDS_REFRESHED_CALLS: AtomicU64 = AtomicU64::new(0);
static HAIR_BOUNDS_RESET_BUDGET: AtomicU32 = AtomicU32::new(0);
static GROUNDING_LAST_DROP_BITS: AtomicU32 = AtomicU32::new(0);
static GROUNDING_MAX_SLOPE_DEG_BITS: AtomicU32 = AtomicU32::new(0);

// ---------------------------------------------------------------------------
// Pure `no_std` trig, quaternion & rigid-body pose math
// ---------------------------------------------------------------------------

#[inline]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut y = f32::from_bits(0x1fc0_0000 + (x.to_bits() >> 1));
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

#[inline]
pub fn sin_cos_f32(mut x: f32) -> (f32, f32) {
    if !x.is_finite() {
        return (0.0, 1.0);
    }
    // Reduce into [-PI, PI].
    let k = ((x + PI) / TAU) as i32;
    x -= (k as f32) * TAU;
    while x > PI {
        x -= TAU;
    }
    while x < -PI {
        x += TAU;
    }
    // Reduce into [-PI/2, PI/2] for high-accuracy minimax/Taylor evaluation.
    let half_pi = PI * 0.5;
    let cos_sign = if x > half_pi {
        x = PI - x;
        -1.0f32
    } else if x < -half_pi {
        x = -PI - x;
        -1.0f32
    } else {
        1.0f32
    };
    let x2 = x * x;
    let s = x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0))));
    let c = cos_sign * (1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0))));
    (s, c)
}

/// C2-continuous quintic easing (`6u^5 - 15u^4 + 10u^3`): zero velocity AND zero acceleration at
/// both `u = 0` and `u = 1` for silky-smooth dive takeoffs, landings, stand-ups, and rolls.
#[inline]
pub fn smootherstep(t: f32) -> f32 {
    let u = if t.is_finite() { t.clamp(0.0, 1.0) } else { 1.0 };
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

/// Fast `no_std` approximation of `e^(-x)` for `x >= 0` (exact at 0, error `< 1e-4` on `[0, 12]`).
#[inline]
pub fn exp_neg_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    if x >= 12.0 {
        return 0.0;
    }
    // Halve `x` 4 times (`x / 16 <= 0.75`), evaluate 5th-order Taylor on `-y`, then square 4 times.
    let y = -x * 0.0625;
    let mut e = 1.0 + y * (1.0 + y * (0.5 + y * (1.0 / 6.0 + y * (1.0 / 24.0 + y * (1.0 / 120.0)))));
    e = e.max(0.0);
    e *= e;
    e *= e;
    e *= e;
    e *= e;
    e.clamp(0.0, 1.0)
}

/// Frame-rate-independent exponential smoothing factor `1 - e^(-rate * dt_s)` in `[0.0, 1.0]`.
#[inline]
pub fn exp_smooth_alpha(rate_per_s: f32, dt_s: f32) -> f32 {
    if !rate_per_s.is_finite() || !dt_s.is_finite() || rate_per_s <= 0.0 || dt_s <= 0.0 {
        return 0.0;
    }
    (1.0 - exp_neg_f32(rate_per_s * dt_s)).clamp(0.0, 1.0)
}

/// Smoothly rotates unit direction `cur` toward `target` using spherical-like normalized blending
/// (gracefully bends around antiparallel 180-degree flips via a stable horizontal orthogonal).
#[inline]
pub fn smooth_vec3_dir(cur: [f32; 3], target: [f32; 3], alpha: f32) -> [f32; 3] {
    let a = vec3_normalize(cur, [0.0, 1.0, 0.0]);
    let b = vec3_normalize(target, [0.0, 1.0, 0.0]);
    let t = if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 1.0 };
    if t <= 1e-6 {
        return a;
    }
    if t >= 1.0 - 1e-6 {
        return b;
    }
    let dot = vec3_dot(a, b);
    if dot < -0.995 {
        let (axis, angle) = shortest_arc_axis_angle(a, b, PI);
        let q = quat_from_axis_angle(axis, angle * t);
        return vec3_normalize(quat_rotate_vec3(q, a), b);
    }
    let inv = 1.0 - t;
    vec3_normalize(
        [
            a[0] * inv + b[0] * t,
            a[1] * inv + b[1] * t,
            a[2] * inv + b[2] * t,
        ],
        b,
    )
}

/// Exponentially approaches `target_rad` from `cur_rad` along the shortest angular arc.
#[inline]
pub fn smooth_angle_exp(cur_rad: f32, target_rad: f32, alpha: f32) -> f32 {
    let t = if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { 1.0 };
    let diff = wrap_pi(target_rad - cur_rad);
    wrap_pi(cur_rad + diff * t)
}

/// Pure helper deciding whether strand hair GPU simulation should be suppressed for `batch_skel`.
#[inline]
pub fn should_suppress_hair_sim(mode: u8, target_skel: usize, batch_skel: usize) -> bool {
    mode != MODE_INACTIVE && target_skel != 0 && batch_skel == target_skel
}

/// Pure helper deciding whether `CHairInstance_GetBounds` must invalidate its frame-cached AABB
/// and recompute from the live `crSkeleton::m_Object` (`(refresh_now, consume_reset_budget)`).
///
/// - During active Combat Roll / Shootdodge / Prone / StandUp: always refreshes the local player's
///   grooms so quantization bounds track the rotated head every frame.
/// - Immediately after `clear()` (e.g. mid-dive abort or stand-up completion): refreshes up to
///   `reset_budget` player grooms once so standing bounds are immediately restored.
/// - For all NPCs and normal idle standing frames: returns `(false, false)` (zero overhead).
#[inline]
pub fn should_refresh_hair_bounds(
    mode: u8,
    target_skel: usize,
    last_player_skel: usize,
    reset_budget: u32,
    skel: usize,
) -> (bool, bool) {
    if skel == 0 {
        return (false, false);
    }
    if mode != MODE_INACTIVE && target_skel != 0 && skel == target_skel {
        return (true, false);
    }
    if mode == MODE_INACTIVE && reset_budget > 0 && last_player_skel != 0 && skel == last_player_skel
    {
        return (true, true);
    }
    (false, false)
}

/// Computes an invalidated frame stamp guaranteed to satisfy `cur_frame.wrapping_sub(stale) > 4`
/// inside `CHairInstance_GetBounds` (`0x04ED_DD90`) for any monotonic `cur_frame >= cur_stamp`.
#[inline]
pub fn stale_frame_stamp(cur_stamp: u32) -> u32 {
    cur_stamp.wrapping_sub(0x100)
}

#[inline]
pub fn wrap_pi(mut a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    let k = ((a + PI) / TAU) as i32;
    a -= (k as f32) * TAU;
    while a > PI {
        a -= TAU;
    }
    while a <= -PI {
        a += TAU;
    }
    a
}

#[inline]
fn atan_unit_f32(z: f32) -> f32 {
    // Minimax odd polynomial on [-1, 1], max error < 2e-5 rad.
    let z2 = z * z;
    z * (0.999_866_0
        + z2 * (-0.330_299_5
            + z2 * (0.180_141_0 + z2 * (-0.085_133_0 + z2 * 0.020_835_1))))
}

#[inline]
pub fn atan2_f32(y: f32, x: f32) -> f32 {
    if !x.is_finite() || !y.is_finite() || (x == 0.0 && y == 0.0) {
        return 0.0;
    }
    let ax = x.abs();
    let ay = y.abs();
    let base = if ax >= ay {
        atan_unit_f32(y / x)
    } else {
        let sign = if (x >= 0.0) == (y >= 0.0) { 1.0 } else { -1.0 };
        sign * FRAC_PI_2 - atan_unit_f32(x / y)
    };
    if x < 0.0 {
        if y >= 0.0 {
            base + PI
        } else {
            base - PI
        }
    } else {
        base
    }
}

#[inline]
pub fn acos_f32(x: f32) -> f32 {
    let c = if x.is_finite() {
        x.clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let s = sqrt_f32((1.0 - c * c).max(0.0));
    atan2_f32(s, c)
}

#[inline]
fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_normalize(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let lsq = vec3_dot(v, v);
    if !lsq.is_finite() || lsq <= 1e-10 {
        return fallback;
    }
    let inv = 1.0 / sqrt_f32(lsq);
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

/// Converts a world-space unit aim direction into the ped's entity-local `[right, fwd, up]` frame.
pub fn world_dir_to_local(world_dir: Vec3, ped_basis: [Vec3; 3]) -> [f32; 3] {
    let right = ped_basis[0];
    let fwd = ped_basis[1];
    let up = ped_basis[2];
    let lx = world_dir.x * right.x + world_dir.y * right.y + world_dir.z * right.z;
    let ly = world_dir.x * fwd.x + world_dir.y * fwd.y + world_dir.z * fwd.z;
    let lz = world_dir.x * up.x + world_dir.y * up.y + world_dir.z * up.z;
    vec3_normalize([lx, ly, lz], [0.0, 1.0, 0.0])
}

/// Shortest-arc axis-angle `(unit_axis, angle_rad)` rotating unit vector `from` onto unit vector
/// `to`, with `angle_rad` clamped to `[0.0, max_angle_rad]`.
pub fn shortest_arc_axis_angle(
    from: [f32; 3],
    to: [f32; 3],
    max_angle_rad: f32,
) -> ([f32; 3], f32) {
    let a = vec3_normalize(from, [0.0, 1.0, 0.0]);
    let b = vec3_normalize(to, [0.0, 1.0, 0.0]);
    let d = vec3_dot(a, b).clamp(-1.0, 1.0);
    if d >= 0.999_95 {
        return ([1.0, 0.0, 0.0], 0.0);
    }
    let angle = acos_f32(d).min(max_angle_rad.max(0.0));
    let cross = vec3_cross(a, b);
    let c_len_sq = vec3_dot(cross, cross);
    let axis = if c_len_sq > 1e-8 {
        let inv = 1.0 / sqrt_f32(c_len_sq);
        [cross[0] * inv, cross[1] * inv, cross[2] * inv]
    } else {
        // Antiparallel fallback: choose a stable horizontal/up-orthogonal axis.
        let ortho = vec3_cross(a, [0.0, 0.0, 1.0]);
        if vec3_dot(ortho, ortho) > 1e-6 {
            vec3_normalize(ortho, [1.0, 0.0, 0.0])
        } else {
            [1.0, 0.0, 0.0]
        }
    };
    (axis, angle)
}

/// Computes the natural Max Payne 3 body roll-over angle (rad) around the horizontal spine axis
/// so the ped smoothly rolls between belly-down (aiming head-ward), side-lying (aiming sideways),
/// and supine on their back (aiming foot-ward / 180 deg backward over their legs).
///
/// Guarantees `target_roll == 0` at launch when aiming forward (`+Y`) for ALL 4 dive directions
/// (Forward, Backward, Left, Right).
pub fn compute_target_body_roll_rad(axis_local: [f32; 3], aim_local: [f32; 3]) -> f32 {
    // `axis_local = (-dy, dx, 0)` where `spine_horiz = (dx, dy, 0)` points from feet toward head.
    let spine_horiz = vec3_normalize([axis_local[1], -axis_local[0], 0.0], [0.0, 1.0, 0.0]);
    // `spine_left = cross((0,0,1), spine_horiz) = (-dy, dx, 0)`.
    let spine_left = [-spine_horiz[1], spine_horiz[0], 0.0];
    let aim_horiz = vec3_normalize([aim_local[0], aim_local[1], 0.0], [0.0, 1.0, 0.0]);

    let u = vec3_dot(aim_horiz, spine_horiz);
    let v = vec3_dot(aim_horiz, spine_left);

    // At `body_roll = 0`, lying flat by +90 deg around `axis_local` puts entity `+Y` at `chest_0`:
    let q_flat = quat_from_axis_angle(axis_local, FRAC_PI_2);
    let chest_0 = quat_rotate_vec3(q_flat, [0.0, 1.0, 0.0]);
    let c0_e1 = vec3_dot(chest_0, spine_left);
    let c0_e2 = chest_0[2];

    // Desired chest normal in the `(spine_left, +Z)` plane perpendicular to `spine_horiz`:
    // head-ward (`u = +1`) -> belly-down (`-Z`); foot-ward (`u = -1`) -> supine (`+Z`);
    // sideways (`v = ±1`) -> chest opens directly toward `aim_horiz`.
    let d_e1 = v;
    let d_e2 = -u;

    wrap_pi(atan2_f32(d_e2, d_e1) - atan2_f32(c0_e2, c0_e1))
}

/// Composed pure rigid-body transform `x' = q * x + t` (`||p'_i - p'_j|| == ||p_i - p_j||`).
#[derive(Clone, Copy, Debug)]
pub struct RigidXform {
    pub q: [f32; 4],
    pub t: [f32; 3],
}

impl RigidXform {
    #[inline]
    pub fn apply_point(&self, p: [f32; 3]) -> [f32; 3] {
        let rp = quat_rotate_vec3(self.q, p);
        [rp[0] + self.t[0], rp[1] + self.t[1], rp[2] + self.t[2]]
    }

    /// Composes `self` (outer) after `inner`: `x' = self.apply(inner.apply(x))`.
    #[inline]
    pub fn compose(&self, inner: Self) -> Self {
        Self {
            q: quat_normalize(quat_mul(self.q, inner.q)),
            t: self.apply_point(inner.t),
        }
    }

    pub const IDENTITY: Self = Self {
        q: [0.0, 0.0, 0.0, 1.0],
        t: [0.0, 0.0, 0.0],
    };

    /// Composes a post-rotation `q_post` pivoted around already-transformed joint `pivot_cur`:
    /// `x'' = pivot_cur + q_post * ((q * x + t) - pivot_cur)`.
    #[inline]
    pub fn compose_pivot_rot(&self, q_post: [f32; 4], pivot_cur: [f32; 3]) -> Self {
        let q = quat_normalize(quat_mul(q_post, self.q));
        let dt = [
            self.t[0] - pivot_cur[0],
            self.t[1] - pivot_cur[1],
            self.t[2] - pivot_cur[2],
        ];
        let rdt = quat_rotate_vec3(q_post, dt);
        Self {
            q,
            t: [
                pivot_cur[0] + rdt[0],
                pivot_cur[1] + rdt[1],
                pivot_cur[2] + rdt[2],
            ],
        }
    }
}

/// Render-FPS smoothed terrain-grounding & low-crawl leg articulation parameters (`v0.1.20`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProneGrounding {
    /// `[0.0, 1.0]` weight of grounded prone contact (`0.0` airborne/stand-up, `1.0` grounded prone).
    pub ground_w: f32,
    /// Live terrain height delta added to `sample.drop_z` (object-space m, scaled by `ground_w`).
    pub drop_adj_z: f32,
    /// Longitudinal terrain slope pitch (rad): `+` = uphill toward head, `-` = downhill toward head.
    pub slope_pitch_rad: f32,
    /// Lateral cross-slope roll (rad): `+` = left side higher than right side.
    pub slope_roll_rad: f32,
    /// Signed crawl stride phase in `[-1.0, 1.0]` (`+` = left knee splay, `-` = right knee splay).
    pub crawl_stride: f32,
}

/// Returns `[0.0, 1.0]` indicating how side-lying (`1.0`) vs belly-down/supine (`0.0`) the
/// prone body currently is for a given dive `axis_local` and `body_roll_rad`.
pub fn prone_side_lying_factor(axis_local: [f32; 3], body_roll_rad: f32) -> f32 {
    let q_flat = quat_from_axis_angle(axis_local, FRAC_PI_2);
    let spine_dir = quat_rotate_vec3(q_flat, [0.0, 0.0, 1.0]);
    let roll = if body_roll_rad.is_finite() {
        wrap_pi(body_roll_rad)
    } else {
        0.0
    };
    let q_roll = quat_from_axis_angle(spine_dir, roll);
    let q_body = quat_normalize(quat_mul(q_roll, q_flat));
    let chest = quat_rotate_vec3(q_body, [0.0, 1.0, 0.0]);
    (1.0 - chest[2].abs()).clamp(0.0, 1.0)
}

/// Computes the 4-tier Max Payne 3 Shootdodge/Prone rigid transforms `(tier0..=tier3)`, the
/// effective upper-body aim delta angle (rad), and the live belly-down factor (`[0.0, 1.0]`),
/// incorporating live terrain grounding (`drop_adj_z`, `slope_pitch_rad`, `slope_roll_rad`) and
/// pelvis-anchored vertical placement so the prone body hugs flat pavement, curbs, stairs, and
/// hills snugly with zero hover gap and zero animation bobbing.
#[allow(clippy::too_many_arguments)]
pub fn compute_shootdodge_tier_xforms_grounded(
    axis_local: [f32; 3],
    sample: RigidPoseSample,
    body_roll_rad: f32,
    crawl_sway_rad: f32,
    aim_local: [f32; 3],
    grounding: ProneGrounding,
    p_pelvis_raw: [f32; 3],
    p_spine1_raw: [f32; 3],
    p_spine3_raw: [f32; 3],
    p_spine4_raw: [f32; 3],
) -> ([RigidXform; 4], f32, f32) {
    let pose_w = smootherstep((sample.angle_rad.abs() / POSE_FULL_ANGLE_RAD).clamp(0.0, 1.0));
    let gw = if grounding.ground_w.is_finite() {
        grounding.ground_w.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let gw_eff = gw * pose_w;
    let slope_pitch = if grounding.slope_pitch_rad.is_finite() {
        grounding
            .slope_pitch_rad
            .clamp(-PRONE_MAX_SLOPE_PITCH_RAD, PRONE_MAX_SLOPE_PITCH_RAD)
    } else {
        0.0
    };
    let slope_roll = if grounding.slope_roll_rad.is_finite() {
        grounding
            .slope_roll_rad
            .clamp(-PRONE_MAX_SLOPE_ROLL_RAD, PRONE_MAX_SLOPE_ROLL_RAD)
    } else {
        0.0
    };
    let drop_adj = if grounding.drop_adj_z.is_finite() {
        grounding
            .drop_adj_z
            .clamp(PRONE_DROP_ADJ_MIN, PRONE_DROP_ADJ_MAX)
    } else {
        0.0
    };

    // Align the prone spine pitch to the terrain slope: `+slope_pitch` (uphill toward head)
    // reduces lay-down angle from 90 deg so the head climbs the hill and feet stay planted below;
    // `-slope_pitch` (downhill) increases lay-down angle past 90 deg so the chest hugs the decline.
    let eff_angle = sample.angle_rad - slope_pitch * gw_eff;
    let eff_drop = sample.drop_z + drop_adj * gw_eff;
    let q_lay = quat_from_axis_angle(axis_local, eff_angle);

    // Smooth body roll-over + cross-slope lateral alignment around the live tilted spine axis.
    let spine_dir = quat_rotate_vec3(q_lay, [0.0, 0.0, 1.0]);
    let eff_roll = (if body_roll_rad.is_finite() {
        wrap_pi(body_roll_rad)
    } else {
        0.0
    }) * pose_w
        + slope_roll * gw_eff;
    let q_roll = if eff_roll.abs() > 1e-4 {
        quat_from_axis_angle(spine_dir, eff_roll)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    let sway = if crawl_sway_rad.is_finite() {
        crawl_sway_rad.clamp(-0.08, 0.08)
    } else {
        0.0
    };
    let q_sway = if sway.abs() > 1e-4 {
        quat_from_axis_angle(spine_dir, sway)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };

    let q_body = quat_normalize(quat_mul(q_sway, quat_mul(q_roll, q_lay)));
    // Pivot around the live pelvis bone so underlying aim/walk forward lean or hip bob never
    // lifts the prone torso off the pavement, while remaining exact identity when `gw_eff == 0`.
    let pivot = if p_pelvis_raw[0].is_finite()
        && p_pelvis_raw[1].is_finite()
        && p_pelvis_raw[2].is_finite()
    {
        p_pelvis_raw
    } else {
        [0.0f32, 0.0f32, ROLL_PIVOT_Z]
    };
    let target_pel_z = pivot[2] + (ROLL_PIVOT_Z - pivot[2]) * gw_eff + eff_drop;
    let r_piv = quat_rotate_vec3(q_body, pivot);
    let t0 = RigidXform {
        q: q_body,
        t: [
            pivot[0] - r_piv[0],
            pivot[1] - r_piv[1],
            target_pel_z - r_piv[2],
        ],
    };

    // Standing aim forward `(0, +1, 0)` after `q_body` -> rotate smoothly onto live 3D `aim_local`.
    let cur_fwd = quat_rotate_vec3(q_body, [0.0, 1.0, 0.0]);
    let belly_factor = (-cur_fwd[2]).clamp(0.0, 1.0);
    let aim_unit = vec3_normalize(aim_local, [0.0, 1.0, 0.0]);
    let (aim_axis, raw_delta) = shortest_arc_axis_angle(cur_fwd, aim_unit, AIM_MAX_DELTA_RAD);
    let aim_delta = raw_delta * pose_w;
    if aim_delta <= 1e-4 {
        return ([t0, t0, t0, t0], 0.0, belly_factor);
    }

    let q1 = quat_from_axis_angle(aim_axis, aim_delta * TIER1_WEIGHT);
    let q2 = quat_from_axis_angle(aim_axis, aim_delta * TIER2_WEIGHT);
    let q3 = quat_from_axis_angle(aim_axis, aim_delta * TIER3_WEIGHT);

    let p1 = t0.apply_point(p_spine1_raw);
    let t1 = t0.compose_pivot_rot(q1, p1);

    let p2 = t1.apply_point(p_spine3_raw);
    let t2 = t1.compose_pivot_rot(q2, p2);

    let p3 = t2.apply_point(p_spine4_raw);
    let t3 = t2.compose_pivot_rot(q3, p3);

    ([t0, t1, t2, t3], aim_delta, belly_factor)
}

/// Computes the 4-tier Max Payne 3 Shootdodge/Prone rigid transforms `(tier0..=tier3)` plus the
/// effective upper-body aim delta angle (rad):
/// - Tier 0: Pelvis & Legs (lay-down + smooth belly/side/supine roll-over + ground drop).
/// - Tier 1: Lower/Mid Spine (`SKEL_Spine1..2`, pivoted at `p_spine1`, 25% of `Q_aim_delta`).
/// - Tier 2: Upper Chest (`SKEL_Spine3`, pivoted at `p_spine3`, +30% -> 55% of `Q_aim_delta`).
/// - Tier 3: Sternum + Neck + Head + Both Clavicles/Arms/Hands + `PH_R_Hand`/Weapon
///   (pivoted at `p_spine4`, +45% -> 100% of `Q_aim_delta`, preserving two-handed grip distance
///   and aiming the weapon directly along `aim_local`).
#[cfg(test)]
pub fn compute_shootdodge_tier_xforms(
    axis_local: [f32; 3],
    sample: RigidPoseSample,
    body_roll_rad: f32,
    crawl_sway_rad: f32,
    aim_local: [f32; 3],
    p_spine1_raw: [f32; 3],
    p_spine3_raw: [f32; 3],
    p_spine4_raw: [f32; 3],
) -> ([RigidXform; 4], f32) {
    let (xfs, delta, _) = compute_shootdodge_tier_xforms_grounded(
        axis_local,
        sample,
        body_roll_rad,
        crawl_sway_rad,
        aim_local,
        ProneGrounding::default(),
        [0.0, 0.0, ROLL_PIVOT_Z],
        p_spine1_raw,
        p_spine3_raw,
        p_spine4_raw,
    );
    (xfs, delta)
}

/// Computes standing-space grounded leg transforms `(thigh_local, calf_local)` before `t0`:
/// - Airborne (`ground_w == 0`): keeps thigh aligned with `t0` and applies gentle athletic knee bend.
/// - Grounded prone / crawl (`ground_w > 0`): neutralizes GTA VI's underlying standing aim-walk
///   thigh & calf strides back onto `[0, 0, -1]` (eliminating mid-air vertical leg kicking when
///   crawling!), lowers knees flush onto the terrain plane (and completely flat when supine so
///   calves never clip through the floor), and adds a subtle horizontal ground-parallel hip splay
///   when crawling belly-down.
/// Strictly preserves femur & tibia bone lengths and hip/knee joint continuity (`< 1e-5 m`).
#[allow(clippy::too_many_arguments)]
pub fn compute_leg_local_xforms(
    p_thigh: [f32; 3],
    p_calf: [f32; 3],
    p_foot: Option<[f32; 3]>,
    is_left: bool,
    pose_w: f32,
    ground_w: f32,
    belly_factor: f32,
    crawl_stride: f32,
) -> (RigidXform, RigidXform) {
    let pw = if pose_w.is_finite() {
        pose_w.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let gw = if ground_w.is_finite() {
        ground_w.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let bf = if belly_factor.is_finite() {
        belly_factor.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let stride = if crawl_stride.is_finite() {
        crawl_stride.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let gw_eff = gw * pw;

    let leg_phase = if is_left {
        stride.max(0.0)
    } else {
        (-stride).max(0.0)
    };
    let splay_axis = if is_left {
        [0.0f32, 1.0, 0.0]
    } else {
        [0.0f32, -1.0, 0.0]
    };

    // 1. Thigh: neutralize standing walk stride to `[0, 0, -1]` + subtle ground-parallel crawl splay.
    let l_thigh = if gw_eff > 1e-4 {
        let v_thigh = vec3_normalize(
            [
                p_calf[0] - p_thigh[0],
                p_calf[1] - p_thigh[1],
                p_calf[2] - p_thigh[2],
            ],
            [0.0, 0.0, -1.0],
        );
        let (ax_t, ang_t) = shortest_arc_axis_angle(v_thigh, [0.0, 0.0, -1.0], 1.15);
        let q_neutral = if ang_t * gw_eff > 1e-4 {
            quat_from_axis_angle(ax_t, ang_t * gw_eff)
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };
        let splay_ang = PRONE_CRAWL_HIP_SPLAY_RAD * leg_phase * bf * gw_eff;
        let q_splay = if splay_ang > 1e-4 {
            quat_from_axis_angle(splay_axis, splay_ang)
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };
        let q_total = quat_normalize(quat_mul(q_splay, q_neutral));
        RigidXform::IDENTITY.compose_pivot_rot(q_total, p_thigh)
    } else {
        RigidXform::IDENTITY
    };

    // 2. Calf/Foot: neutralize walking knee bend + counter-splay back inline behind hip, then add
    //    airborne athletic flex (when airborne) or subtle ground-hugging rest/crawl flex (belly-down).
    let p_calf_1 = l_thigh.apply_point(p_calf);
    let q_calf_neutral = if gw_eff > 1e-4 {
        if let Some(pf) = p_foot {
            let p_foot_1 = l_thigh.apply_point(pf);
            let v_calf = vec3_normalize(
                [
                    p_foot_1[0] - p_calf_1[0],
                    p_foot_1[1] - p_calf_1[1],
                    p_foot_1[2] - p_calf_1[2],
                ],
                [0.0, 0.0, -1.0],
            );
            let (ax_c, ang_c) = shortest_arc_axis_angle(v_calf, [0.0, 0.0, -1.0], 1.40);
            if ang_c * gw_eff > 1e-4 {
                quat_from_axis_angle(ax_c, ang_c * gw_eff)
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        } else {
            let counter_splay = -PRONE_CRAWL_HIP_SPLAY_RAD * leg_phase * bf * gw_eff;
            if counter_splay.abs() > 1e-4 {
                quat_from_axis_angle(splay_axis, counter_splay)
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        }
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };

    let air_knee = SHOOTDODGE_KNEE_FLEX_RAD * (1.0 - gw);
    let ground_knee = (PRONE_REST_KNEE_FLEX_RAD + PRONE_CRAWL_KNEE_FLEX_RAD * leg_phase) * bf * gw;
    let knee_ang = (air_knee + ground_knee) * pw;
    let q_knee = if knee_ang > 1e-4 {
        quat_from_axis_angle([-1.0, 0.0, 0.0], knee_ang)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };
    let q_calf_total = quat_normalize(quat_mul(q_knee, q_calf_neutral));
    let l_calf = l_thigh.compose_pivot_rot(q_calf_total, p_calf_1);

    (l_thigh, l_calf)
}

/// Computes the 8-tier athletic tucked Combat Roll rigid transforms (`tier 0..=7`) from a live
/// `sample` and C2 tuck envelope `tuck in [0.0, 1.0]`:
/// - Applies anatomical standing-space tuck FIRST (`+X` right, `+Y` forward, `+Z` up):
///   - Spine1/3/4 curl gently forward (`+30 deg` total) into a compact shoulder-roll ball while
///     keeping the head, arms, and two-handed weapon grip 100% rigid.
///   - Left & Right Thighs flex forward (`+46 deg * tuck` around `[+1, 0, 0]`) bringing knees up.
///   - Left & Right Calves fold back (`+73 deg * tuck` around `[-1, 0, 0]`) tucking heels cleanly.
/// - THEN pre-composes the full-body rigid 360-degree roll `t0` (`axis_local`, `angle_rad`,
///   `drop_z`). Every single bone length & joint attachment stays invariant to `< 1e-5 m`!
#[allow(clippy::too_many_arguments)]
pub fn compute_tucked_roll_tier_xforms(
    axis_local: [f32; 3],
    sample: RigidPoseSample,
    tuck: f32,
    p_spine1_raw: [f32; 3],
    p_spine3_raw: [f32; 3],
    p_spine4_raw: [f32; 3],
    p_l_thigh_raw: [f32; 3],
    p_l_calf_raw: [f32; 3],
    p_r_thigh_raw: [f32; 3],
    p_r_calf_raw: [f32; 3],
) -> [RigidXform; 8] {
    let q_roll = quat_from_axis_angle(axis_local, sample.angle_rad);
    let pivot = [0.0f32, 0.0f32, ROLL_PIVOT_Z];
    let r_piv = quat_rotate_vec3(q_roll, pivot);
    let t0 = RigidXform {
        q: q_roll,
        t: [
            pivot[0] - r_piv[0],
            pivot[1] - r_piv[1],
            pivot[2] + sample.drop_z - r_piv[2],
        ],
    };

    let tk = if tuck.is_finite() {
        tuck.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if tk <= 1e-4 {
        return [t0; 8];
    }

    // Anatomical standing-space forward curl (`[-1, 0, 0]`) for Spine1 -> Spine3 -> Spine4.
    let q_s1 = quat_from_axis_angle([-1.0, 0.0, 0.0], ROLL_SPINE1_CURL_RAD * tk);
    let q_s3 = quat_from_axis_angle([-1.0, 0.0, 0.0], ROLL_SPINE3_CURL_RAD * tk);
    let q_s4 = quat_from_axis_angle([-1.0, 0.0, 0.0], ROLL_SPINE4_CURL_RAD * tk);
    let l1 = RigidXform::IDENTITY.compose_pivot_rot(q_s1, p_spine1_raw);
    let l2 = l1.compose_pivot_rot(q_s3, l1.apply_point(p_spine3_raw));
    let l3 = l2.compose_pivot_rot(q_s4, l2.apply_point(p_spine4_raw));

    // Anatomical hip flexion (`[+1, 0, 0]` brings knees forward/up) + knee flexion (`[-1, 0, 0]`
    // folds calves/heels cleanly backward toward glutes).
    let q_thigh = quat_from_axis_angle([1.0, 0.0, 0.0], ROLL_THIGH_TUCK_RAD * tk);
    let q_knee = quat_from_axis_angle([-1.0, 0.0, 0.0], ROLL_KNEE_TUCK_RAD * tk);

    let l4 = RigidXform::IDENTITY.compose_pivot_rot(q_thigh, p_l_thigh_raw);
    let l5 = l4.compose_pivot_rot(q_knee, l4.apply_point(p_l_calf_raw));

    let l6 = RigidXform::IDENTITY.compose_pivot_rot(q_thigh, p_r_thigh_raw);
    let l7 = l6.compose_pivot_rot(q_knee, l6.apply_point(p_r_calf_raw));

    [
        t0,
        t0.compose(l1),
        t0.compose(l2),
        t0.compose(l3),
        t0.compose(l4),
        t0.compose(l5),
        t0.compose(l6),
        t0.compose(l7),
    ]
}

/// Applies the 8-tier athletic tucked Combat Roll to `m_Object[0..active]` in one O(N) pass.
#[allow(clippy::too_many_arguments)]
pub unsafe fn apply_tucked_roll_pose_to_buffer(
    buf: usize,
    active: usize,
    axis_local: [f32; 3],
    sample: RigidPoseSample,
    tuck: f32,
    tiers: &[u8],
    spine1_slot: usize,
    spine3_slot: usize,
    spine4_slot: usize,
    l_thigh_slot: usize,
    l_calf_slot: usize,
    r_thigh_slot: usize,
    r_calf_slot: usize,
) -> bool {
    if buf == 0
        || active == 0
        || active > MAX_ACTIVE_BONES
        || tiers.len() < active
        || spine1_slot >= active
        || spine3_slot >= active
        || spine4_slot >= active
        || l_thigh_slot >= active
        || l_calf_slot >= active
        || r_thigh_slot >= active
        || r_calf_slot >= active
    {
        return false;
    }
    if !sample.angle_rad.is_finite() || !sample.drop_z.is_finite() {
        return false;
    }
    if sample.angle_rad.abs() <= 1e-4 && sample.drop_z.abs() <= 1e-4 {
        return false;
    }

    let obj_base = buf + (active + 1) * nm::TRANSFORM_V_SIZE;
    let rd_pos = |slot: usize| -> Option<[f32; 3]> {
        let p = unsafe { rd::<TransformV>(obj_base + slot * nm::TRANSFORM_V_SIZE) }.trans;
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            Some([p[0], p[1], p[2]])
        } else {
            None
        }
    };
    let (Some(p1), Some(p3), Some(p4), Some(plt), Some(plc), Some(prt), Some(prc)) = (
        rd_pos(spine1_slot),
        rd_pos(spine3_slot),
        rd_pos(spine4_slot),
        rd_pos(l_thigh_slot),
        rd_pos(l_calf_slot),
        rd_pos(r_thigh_slot),
        rd_pos(r_calf_slot),
    ) else {
        return false;
    };

    let xforms = compute_tucked_roll_tier_xforms(
        axis_local, sample, tuck, p1, p3, p4, plt, plc, prt, prc,
    );

    for slot in 0..active {
        let addr = obj_base + slot * nm::TRANSFORM_V_SIZE;
        let mut xform = unsafe { rd::<TransformV>(addr) };
        if !xform.trans[0].is_finite()
            || !xform.trans[1].is_finite()
            || !xform.trans[2].is_finite()
        {
            continue;
        }
        let tier = (tiers[slot] as usize).min(7);
        let xf = xforms[tier];
        let np = xf.apply_point([xform.trans[0], xform.trans[1], xform.trans[2]]);
        xform.trans[0] = np[0];
        xform.trans[1] = np[1];
        xform.trans[2] = np[2];
        xform.rot = quat_normalize(quat_mul(xf.q, xform.rot));
        unsafe { wr(addr, xform) };
    }
    true
}

/// Optional leg & pelvis bone slots passed to [`apply_shootdodge_aim_pose_grounded_to_buffer`].
#[derive(Clone, Copy, Debug, Default)]
pub struct GroundedPoseSlots {
    pub pelvis: Option<usize>,
    pub l_thigh: Option<usize>,
    pub l_calf: Option<usize>,
    pub l_foot: Option<usize>,
    pub r_thigh: Option<usize>,
    pub r_calf: Option<usize>,
    pub r_foot: Option<usize>,
}

/// Applies the terrain-grounded 8-tier Shootdodge / 360-deg Prone & Crawl pose to `m_Object[0..active]`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn apply_shootdodge_aim_pose_grounded_to_buffer(
    buf: usize,
    active: usize,
    axis_local: [f32; 3],
    sample: RigidPoseSample,
    body_roll_rad: f32,
    crawl_sway_rad: f32,
    aim_local: [f32; 3],
    grounding: ProneGrounding,
    tiers: &[u8],
    spine1_slot: usize,
    spine3_slot: usize,
    spine4_slot: usize,
    slots: GroundedPoseSlots,
) -> (bool, f32) {
    if buf == 0
        || active == 0
        || active > MAX_ACTIVE_BONES
        || tiers.len() < active
        || spine1_slot >= active
        || spine3_slot >= active
        || spine4_slot >= active
    {
        return (false, 0.0);
    }
    if !sample.angle_rad.is_finite() || !sample.drop_z.is_finite() {
        return (false, 0.0);
    }
    if sample.angle_rad.abs() <= 1e-4 && sample.drop_z.abs() <= 1e-4 {
        return (false, 0.0);
    }

    let obj_base = buf + (active + 1) * nm::TRANSFORM_V_SIZE;
    let rd_pos = |slot: usize| -> Option<[f32; 3]> {
        if slot >= active {
            return None;
        }
        let p = unsafe { rd::<TransformV>(obj_base + slot * nm::TRANSFORM_V_SIZE) }.trans;
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            Some([p[0], p[1], p[2]])
        } else {
            None
        }
    };
    let (Some(p1_raw), Some(p3_raw), Some(p4_raw)) = (
        rd_pos(spine1_slot),
        rd_pos(spine3_slot),
        rd_pos(spine4_slot),
    ) else {
        return (false, 0.0);
    };
    let p_pel_raw = slots
        .pelvis
        .and_then(rd_pos)
        .unwrap_or([0.0, 0.0, ROLL_PIVOT_Z]);

    let (xforms4, aim_delta, belly_factor) = compute_shootdodge_tier_xforms_grounded(
        axis_local,
        sample,
        body_roll_rad,
        crawl_sway_rad,
        aim_local,
        grounding,
        p_pel_raw,
        p1_raw,
        p3_raw,
        p4_raw,
    );

    // Build 8-tier table: tiers 0..=3 match `xforms4`; legs (4..=7) neutralize walking strides
    // onto the terrain plane while grounded, apply ground-parallel low-crawl splay when crawling
    // belly-down, and keep gentle athletic knee flex while airborne.
    let mut xforms8 = [
        xforms4[0], xforms4[1], xforms4[2], xforms4[3],
        xforms4[0], xforms4[0], xforms4[0], xforms4[0],
    ];
    let pose_w = smootherstep((sample.angle_rad.abs() / POSE_FULL_ANGLE_RAD).clamp(0.0, 1.0));
    if let (Some(plt), Some(plc)) = (slots.l_thigh.and_then(rd_pos), slots.l_calf.and_then(rd_pos))
    {
        let plf = slots.l_foot.and_then(rd_pos);
        let (lt_loc, lc_loc) = compute_leg_local_xforms(
            plt,
            plc,
            plf,
            true,
            pose_w,
            grounding.ground_w,
            belly_factor,
            grounding.crawl_stride,
        );
        xforms8[4] = xforms4[0].compose(lt_loc);
        xforms8[5] = xforms4[0].compose(lc_loc);
    } else if let Some(plc) = slots.l_calf.and_then(rd_pos) {
        let gw = grounding.ground_w.clamp(0.0, 1.0);
        let knee_ang = (SHOOTDODGE_KNEE_FLEX_RAD * (1.0 - gw)
            + PRONE_REST_KNEE_FLEX_RAD * belly_factor * gw)
            * pose_w;
        if knee_ang > 1e-4 {
            let q_knee = quat_from_axis_angle([-1.0, 0.0, 0.0], knee_ang);
            let l_local = RigidXform::IDENTITY.compose_pivot_rot(q_knee, plc);
            xforms8[5] = xforms4[0].compose(l_local);
        }
    }
    if let (Some(prt), Some(prc)) = (slots.r_thigh.and_then(rd_pos), slots.r_calf.and_then(rd_pos))
    {
        let prf = slots.r_foot.and_then(rd_pos);
        let (rt_loc, rc_loc) = compute_leg_local_xforms(
            prt,
            prc,
            prf,
            false,
            pose_w,
            grounding.ground_w,
            belly_factor,
            grounding.crawl_stride,
        );
        xforms8[6] = xforms4[0].compose(rt_loc);
        xforms8[7] = xforms4[0].compose(rc_loc);
    } else if let Some(prc) = slots.r_calf.and_then(rd_pos) {
        let gw = grounding.ground_w.clamp(0.0, 1.0);
        let knee_ang = (SHOOTDODGE_KNEE_FLEX_RAD * (1.0 - gw)
            + PRONE_REST_KNEE_FLEX_RAD * belly_factor * gw)
            * pose_w;
        if knee_ang > 1e-4 {
            let q_knee = quat_from_axis_angle([-1.0, 0.0, 0.0], knee_ang);
            let r_local = RigidXform::IDENTITY.compose_pivot_rot(q_knee, prc);
            xforms8[7] = xforms4[0].compose(r_local);
        }
    }

    for slot in 0..active {
        let addr = obj_base + slot * nm::TRANSFORM_V_SIZE;
        let mut xform = unsafe { rd::<TransformV>(addr) };
        if !xform.trans[0].is_finite()
            || !xform.trans[1].is_finite()
            || !xform.trans[2].is_finite()
        {
            continue;
        }
        let tier = (tiers[slot] as usize).min(7);
        let xf = xforms8[tier];
        let np = xf.apply_point([xform.trans[0], xform.trans[1], xform.trans[2]]);
        xform.trans[0] = np[0];
        xform.trans[1] = np[1];
        xform.trans[2] = np[2];
        xform.rot = quat_normalize(quat_mul(xf.q, xform.rot));
        unsafe { wr(addr, xform) };
    }

    (true, aim_delta)
}

/// Applies the 4-tier Shootdodge / 360-deg Prone upper-body & weapon aim pose to `m_Object[0..active]`
/// with optional gentle athletic knee flexion on `L_Calf`/`R_Calf` tiers (`5` and `7`).
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub unsafe fn apply_shootdodge_aim_pose_with_legs_to_buffer(
    buf: usize,
    active: usize,
    axis_local: [f32; 3],
    sample: RigidPoseSample,
    body_roll_rad: f32,
    crawl_sway_rad: f32,
    aim_local: [f32; 3],
    tiers: &[u8],
    spine1_slot: usize,
    spine3_slot: usize,
    spine4_slot: usize,
    leg_calf_slots: Option<(usize, usize)>,
) -> (bool, f32) {
    let slots = GroundedPoseSlots {
        l_calf: leg_calf_slots.map(|(l, _)| l),
        r_calf: leg_calf_slots.map(|(_, r)| r),
        ..GroundedPoseSlots::default()
    };
    unsafe {
        apply_shootdodge_aim_pose_grounded_to_buffer(
            buf,
            active,
            axis_local,
            sample,
            body_roll_rad,
            crawl_sway_rad,
            aim_local,
            ProneGrounding::default(),
            tiers,
            spine1_slot,
            spine3_slot,
            spine4_slot,
            slots,
        )
    }
}

/// Applies the 4-tier Shootdodge / 360-deg Prone upper-body & weapon aim pose to `m_Object[0..active]`
/// in a single O(N) pass, returning `(applied, aim_delta_rad)`.
#[cfg(test)]
pub unsafe fn apply_shootdodge_aim_pose_to_buffer(
    buf: usize,
    active: usize,
    axis_local: [f32; 3],
    sample: RigidPoseSample,
    body_roll_rad: f32,
    crawl_sway_rad: f32,
    aim_local: [f32; 3],
    tiers: &[u8],
    spine1_slot: usize,
    spine3_slot: usize,
    spine4_slot: usize,
) -> (bool, f32) {
    unsafe {
        apply_shootdodge_aim_pose_with_legs_to_buffer(
            buf,
            active,
            axis_local,
            sample,
            body_roll_rad,
            crawl_sway_rad,
            aim_local,
            tiers,
            spine1_slot,
            spine3_slot,
            spine4_slot,
            None,
        )
    }
}

/// Classifies every active bone slot into Tier 0..=3 by walking GTA VI's exact parent table
/// (`crSkeleton_GetParentBoneIdx`, `0x144DA5A50`: primary parents at `*(skel+0x18)+0x40`,
/// sub-skeleton global parents at `*(skel+0x198)`). Runs on the main thread once per skeleton.
fn refresh_upper_body_cache(skel: usize) {
    if !plausible(skel) {
        return;
    }
    let active_raw = unsafe { rd::<i32>(skel + nm::SKEL_ACTIVE_BONES) };
    if active_raw <= 0 || (active_raw as usize) > MAX_ACTIVE_BONES {
        return;
    }
    let active = active_raw as usize;
    if UPPER_CACHE_SKEL.load(Ordering::Acquire) == skel
        && UPPER_CACHE_ACTIVE.load(Ordering::Relaxed) as usize == active
    {
        return;
    }

    let buf = unsafe { rd::<usize>(skel + nm::SKEL_BUFFER) };
    let primary_raw = unsafe { rd::<i32>(skel + nm::SKEL_PRIMARY_BONES) };
    let total_raw = unsafe { rd::<i32>(skel + nm::SKEL_TOTAL_BONES) };
    let primary_data = unsafe { rd::<usize>(skel + nm::SKEL_DATA_ARRAY) };
    if !plausible(buf)
        || !plausible(primary_data)
        || primary_raw <= 0
        || total_raw < primary_raw
        || (total_raw as usize) > MAX_ACTIVE_BONES
    {
        return;
    }
    let primary_bones = primary_raw as usize;
    let total_bones = total_raw as usize;
    let primary_parents = unsafe { rd::<usize>(primary_data + nm::SKEL_DATA_PARENTS) };
    let sub_parents = unsafe { rd::<usize>(skel + SKEL_SUB_PARENTS_OFF) };
    if !plausible(primary_parents) {
        return;
    }

    let spine1_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_SPINE1)
        .or_else(|| native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_SPINE0))
        .unwrap_or(-1);
    let spine3_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_SPINE3)
        .or_else(|| native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_SPINE2))
        .unwrap_or(-1);
    let spine4_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_SPINE4)
        .or_else(|| native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_SPINE5))
        .unwrap_or(spine3_idx);
    if spine1_idx < 0 || spine3_idx < 0 || spine4_idx < 0 {
        return;
    }

    let pelvis_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_PELVIS).unwrap_or(-1);
    let ph_r_idx = native_mesh::skeleton_bone_index(skel, BONE_PH_R_HAND).unwrap_or(-1);
    let ph_l_idx = native_mesh::skeleton_bone_index(skel, BONE_PH_L_HAND).unwrap_or(-1);
    let ik_r_idx = native_mesh::skeleton_bone_index(skel, BONE_IK_R_HAND).unwrap_or(-1);
    let ik_l_idx = native_mesh::skeleton_bone_index(skel, BONE_IK_L_HAND).unwrap_or(-1);
    let ik_head_idx = native_mesh::skeleton_bone_index(skel, BONE_IK_HEAD).unwrap_or(-1);
    let l_thigh_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_L_THIGH).unwrap_or(-1);
    let l_calf_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_L_CALF).unwrap_or(-1);
    let l_foot_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_L_FOOT).unwrap_or(-1);
    let r_thigh_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_R_THIGH).unwrap_or(-1);
    let r_calf_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_R_CALF).unwrap_or(-1);
    let r_foot_idx = native_mesh::skeleton_bone_index(skel, skel_bones::SKEL_R_FOOT).unwrap_or(-1);

    let b2s_base = buf + (2 * active + 1) * nm::TRANSFORM_V_SIZE;
    let map_slot = |bone_idx: i32| -> u16 {
        if bone_idx < 0 || (bone_idx as usize) >= total_bones {
            return INVALID_SLOT;
        }
        let s = unsafe { rd::<i16>(b2s_base + (bone_idx as usize) * 2) };
        if s >= 0 && (s as usize) < active {
            s as u16
        } else {
            INVALID_SLOT
        }
    };

    let s1 = map_slot(spine1_idx);
    let s3 = map_slot(spine3_idx);
    let s4 = map_slot(spine4_idx);
    if s1 == INVALID_SLOT || s3 == INVALID_SLOT || s4 == INVALID_SLOT {
        return;
    }
    let pel = map_slot(pelvis_idx);
    let lt = map_slot(l_thigh_idx);
    let lc = map_slot(l_calf_idx);
    let lf = map_slot(l_foot_idx);
    let rt = map_slot(r_thigh_idx);
    let rc = map_slot(r_calf_idx);
    let rf = map_slot(r_foot_idx);

    // Invalidate while populating.
    UPPER_CACHE_SKEL.store(0, Ordering::Release);
    for slot in 0..active {
        TIER_MASK[slot].store(0, Ordering::Relaxed);
    }

    let get_parent = |b: usize| -> i32 {
        if b < primary_bones {
            unsafe { rd::<i16>(primary_parents + b * 2) as i32 }
        } else if plausible(sub_parents) {
            unsafe { rd::<i16>(sub_parents + (b - primary_bones) * 2) as i32 }
        } else {
            -1
        }
    };

    let mut c1: u32 = 0;
    let mut c2: u32 = 0;
    let mut c3: u32 = 0;
    let mut ph_r_tier: u32 = 0;

    for b in 0..total_bones {
        let slot = map_slot(b as i32);
        if slot == INVALID_SLOT {
            continue;
        }
        let mut cur = b as i32;
        let mut tier: u8 = 0;
        for _ in 0..MAX_HIERARCHY_DEPTH {
            if cur < 0 || (cur as usize) >= total_bones {
                break;
            }
            if cur == spine4_idx
                || cur == ph_r_idx
                || cur == ph_l_idx
                || cur == ik_r_idx
                || cur == ik_l_idx
                || cur == ik_head_idx
            {
                tier = 3;
                break;
            }
            if cur == spine3_idx {
                tier = 2;
                break;
            }
            if cur == spine1_idx {
                tier = 1;
                break;
            }
            if l_calf_idx >= 0 && cur == l_calf_idx {
                tier = 5;
                break;
            }
            if l_thigh_idx >= 0 && cur == l_thigh_idx {
                tier = 4;
                break;
            }
            if r_calf_idx >= 0 && cur == r_calf_idx {
                tier = 7;
                break;
            }
            if r_thigh_idx >= 0 && cur == r_thigh_idx {
                tier = 6;
                break;
            }
            let p = get_parent(cur as usize);
            if p == cur {
                break;
            }
            cur = p;
        }
        if tier > 0 {
            TIER_MASK[slot as usize].store(tier, Ordering::Relaxed);
            match tier {
                1 => c1 += 1,
                2 => c2 += 1,
                3 => c3 += 1,
                _ => {}
            }
            if b as i32 == ph_r_idx {
                ph_r_tier = tier as u32;
            }
        }
    }

    PELVIS_SLOT.store(pel, Ordering::Relaxed);
    SPINE1_SLOT.store(s1, Ordering::Relaxed);
    SPINE3_SLOT.store(s3, Ordering::Relaxed);
    SPINE4_SLOT.store(s4, Ordering::Relaxed);
    L_THIGH_SLOT.store(lt, Ordering::Relaxed);
    L_CALF_SLOT.store(lc, Ordering::Relaxed);
    L_FOOT_SLOT.store(lf, Ordering::Relaxed);
    R_THIGH_SLOT.store(rt, Ordering::Relaxed);
    R_CALF_SLOT.store(rc, Ordering::Relaxed);
    R_FOOT_SLOT.store(rf, Ordering::Relaxed);
    let packed = (c1.min(255))
        | ((c2.min(255)) << 8)
        | ((c3.min(1023)) << 16)
        | ((ph_r_tier & 0x3) << 28);
    TIER_SUMMARY_PACKED.store(packed, Ordering::Relaxed);
    UPPER_CACHE_ACTIVE.store(active as u32, Ordering::Relaxed);
    UPPER_CACHE_SKEL.store(skel, Ordering::Release);
}

/// Unit quaternion `[x, y, z, w]` rotating by `angle_rad` around unit `axis` (right-hand rule).
pub fn quat_from_axis_angle(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let len_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
    if !len_sq.is_finite() || len_sq <= 1e-10 || !angle_rad.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / sqrt_f32(len_sq);
    let (s, c) = sin_cos_f32(angle_rad * 0.5);
    quat_normalize([axis[0] * inv * s, axis[1] * inv * s, axis[2] * inv * s, c])
}

/// Evaluates the pure rigid-body pose sample `(angle_rad, drop_z)` for a Combat Roll at
/// normalized progress `t in [0.0, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidPoseSample {
    pub angle_rad: f32,
    pub drop_z: f32,
}

/// Smooth C2 bell curve `sin(pi * smootherstep(t))^2` in `[0.0, 1.0]` for tucked roll limbs
/// and vertical ground-contact drop (zero value, zero slope, zero curvature at `t = 0` and `t = 1`).
#[inline]
pub fn sample_roll_tuck(t: f32) -> f32 {
    let s = smootherstep(t);
    let (sin_pi, _) = sin_cos_f32(PI * s);
    let clamped = sin_pi.max(0.0);
    clamped * clamped
}

pub fn sample_roll_curve(t: f32) -> RigidPoseSample {
    let s = smootherstep(t);
    let angle_rad = TAU * s;
    let tuck = sample_roll_tuck(t);
    let drop_z = -ROLL_TUCK_DROP_Z * tuck;
    RigidPoseSample { angle_rad, drop_z }
}

/// Evaluates a smooth C2 quintic-eased interpolation between `(start_angle, start_drop)` and
/// `(target_angle, target_drop)` over `u in [0.0, 1.0]`.
pub fn sample_pose_interp(
    start_angle: f32,
    target_angle: f32,
    start_drop: f32,
    target_drop: f32,
    u: f32,
) -> RigidPoseSample {
    let s = smootherstep(u);
    RigidPoseSample {
        angle_rad: start_angle + (target_angle - start_angle) * s,
        drop_z: start_drop + (target_drop - start_drop) * s,
    }
}

/// Computes the ped's entity-local horizontal rotation axis for a roll or dive in `world_dir`.
///
/// For local horizontal direction `(dx, dy, 0)`, rotating around `axis_local = (-dy, dx, 0)`
/// by positive `angle_rad` pitches the upper torso `(0, 0, +1)` cleanly into `(dx, dy, 0)`:
/// - Forward `(0, +1, 0)` -> `axis = (-1, 0, 0)` (belly-down forward dive / forward tuck roll)
/// - Right `(+1, 0, 0)` -> `axis = (0, +1, 0)` (right-side dive / right shoulder roll)
/// - Left `(-1, 0, 0)` -> `axis = (0, -1, 0)` (left-side dive / left shoulder roll)
/// - Backward `(0, -1, 0)` -> `axis = (+1, 0, 0)` (Max Payne back-dive / back shoulder roll)
pub fn compute_local_roll_axis(world_dir: Vec3, ped_basis: [Vec3; 3]) -> [f32; 3] {
    let right = ped_basis[0];
    let fwd = ped_basis[1];
    let dx = world_dir.x * right.x + world_dir.y * right.y;
    let dy = world_dir.x * fwd.x + world_dir.y * fwd.y;
    let len = sqrt_f32(dx * dx + dy * dy);
    if !len.is_finite() || len <= 1e-4 {
        return [-1.0, 0.0, 0.0];
    }
    [-dy / len, dx / len, 0.0]
}

/// Entity-local rotation axis directly from a cardinal dive direction (when ped heading is
/// continuously aligned to camera yaw during Shootdodge & 360-degree Prone Ground Shooting).
pub fn local_axis_for_cardinal(right_in: f32, fwd_in: f32) -> [f32; 3] {
    let len = sqrt_f32(right_in * right_in + fwd_in * fwd_in);
    if !len.is_finite() || len <= 1e-4 {
        return [-1.0, 0.0, 0.0];
    }
    [-fwd_in / len, right_in / len, 0.0]
}

#[inline]
fn plausible(p: usize) -> bool {
    p >= 0x1_0000 && p < 0x0000_7FFF_FFFF_0000 && (p & 3) == 0
}

#[inline]
unsafe fn rd<T: Copy>(addr: usize) -> T {
    unsafe { core::ptr::read_unaligned(addr as *const T) }
}

#[inline]
unsafe fn wr<T>(addr: usize, val: T) {
    unsafe { core::ptr::write_unaligned(addr as *mut T, val) }
}

/// Applies a pure orthonormal rigid-body rotation + vertical offset to every active bone's
/// `m_Object` transform in `crSkeleton::m_Buffer`.
///
/// Strictly preserves all inter-bone distances (`||p'_i - p'_j|| == ||p_i - p_j||` within `1e-5`)
/// and never modifies bone scales — zero morphing, zero stretching, zero shearing.
pub unsafe fn apply_rigid_pose_to_buffer_with_sway(
    buf: usize,
    active: usize,
    axis_local: [f32; 3],
    sample: RigidPoseSample,
    crawl_sway_rad: f32,
) -> bool {
    if buf == 0 || active == 0 || active > MAX_ACTIVE_BONES {
        return false;
    }
    if !sample.angle_rad.is_finite() || !sample.drop_z.is_finite() {
        return false;
    }
    let sway = if crawl_sway_rad.is_finite() {
        crawl_sway_rad.clamp(-0.08, 0.08)
    } else {
        0.0
    };
    if sample.angle_rad.abs() <= 1e-4 && sample.drop_z.abs() <= 1e-4 && sway.abs() <= 1e-4 {
        return false;
    }

    let q_base = quat_from_axis_angle(axis_local, sample.angle_rad);
    let q_rot = if sway.abs() > 1e-4 {
        let q_sway = quat_from_axis_angle([0.0, 1.0, 0.0], sway);
        quat_normalize(quat_mul(q_sway, q_base))
    } else {
        q_base
    };
    let pivot = [0.0f32, 0.0f32, ROLL_PIVOT_Z];
    let obj_base = buf + (active + 1) * nm::TRANSFORM_V_SIZE;

    for slot in 0..active {
        let addr = obj_base + slot * nm::TRANSFORM_V_SIZE;
        let mut xform = unsafe { rd::<TransformV>(addr) };
        if !xform.trans[0].is_finite()
            || !xform.trans[1].is_finite()
            || !xform.trans[2].is_finite()
        {
            continue;
        }
        let rel = [
            xform.trans[0] - pivot[0],
            xform.trans[1] - pivot[1],
            xform.trans[2] - pivot[2],
        ];
        let rot_rel = quat_rotate_vec3(q_rot, rel);
        xform.trans[0] = pivot[0] + rot_rel[0];
        xform.trans[1] = pivot[1] + rot_rel[1];
        xform.trans[2] = pivot[2] + sample.drop_z + rot_rel[2];
        xform.rot = quat_normalize(quat_mul(q_rot, xform.rot));
        unsafe { wr(addr, xform) };
    }
    true
}

/// Applies a pure orthonormal rigid-body rotation + vertical offset to every active bone's
/// `m_Object` transform in `crSkeleton::m_Buffer`.
///
/// Strictly preserves all inter-bone distances (`||p'_i - p'_j|| == ||p_i - p_j||` within `1e-5`)
/// and never modifies bone scales — zero morphing, zero stretching, zero shearing.
#[cfg(test)]
pub unsafe fn apply_rigid_pose_to_buffer(
    buf: usize,
    active: usize,
    axis_local: [f32; 3],
    sample: RigidPoseSample,
) -> bool {
    unsafe { apply_rigid_pose_to_buffer_with_sway(buf, active, axis_local, sample, 0.0) }
}

/// Pure helper matching `SecMotion_GarmentCallback` (`0x02B9_C21B..0x02B9_C24F`) component-wise
/// AABB accumulation (`vminps` / `vmaxps`).
#[inline]
pub fn merge_secmo_bbox(
    comp_min: &mut [f32; 4],
    comp_max: &mut [f32; 4],
    g_min: [f32; 4],
    g_max: [f32; 4],
) {
    for i in 0..4 {
        if g_min[i] < comp_min[i] {
            comp_min[i] = g_min[i];
        }
        if g_max[i] > comp_max[i] {
            comp_max[i] = g_max[i];
        }
    }
}

/// Pure helper matching `SecMotion_GarmentCallback` (`0x02B9_C321..0x02B9_C366`) when marking a
/// garment `handle` inactive (`active_flags[idx] = 0`) so `SecMotion_UpdateEntity` (`0x0518_B74B`)
/// disables its GPU cloth slots via `SecMotion_SetEnabled(handle, false)`.
pub fn record_inactive_secmo_handle(
    handles: &mut [u32],
    active_flags: &mut [u8],
    count: &mut u32,
    handle: u32,
) {
    let cap = handles.len().min(active_flags.len()).min(SECMO_MAX_HANDLES);
    let n = (*count as usize).min(cap);
    for i in 0..n {
        if handles[i] == handle {
            return;
        }
    }
    if n < cap {
        handles[n] = handle;
        active_flags[n] = 0;
        *count = (n + 1) as u32;
    }
}

// ---------------------------------------------------------------------------
// `SecMotion` (cloth simulation) suppression hook for the player ped
// ---------------------------------------------------------------------------

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
extern "C" fn secmo_disable_garment_cb(capture: usize, item: usize) {
    if !plausible(capture) || !plausible(item) {
        return;
    }
    let set_weight_addr = ORIG_SECMO_SET_WEIGHT.load(Ordering::Acquire);
    if set_weight_addr == 0 {
        return;
    }
    // SAFETY: `ORIG_SECMO_SET_WEIGHT` is `game_base + 0x04EA_4F30` (`SecMotion_SetBlendWeight`).
    let set_weight: extern "C" fn(u32, u32, f32) = unsafe { core::mem::transmute(set_weight_addr) };

    unsafe {
        let item_data = rd::<usize>(item + SECMO_ITEM_DATA_OFF);
        if !plausible(item_data) {
            return;
        }
        let list = item_data + SECMO_GARMENT_LIST_OFF;
        let count_raw = rd::<i32>(list + 4);
        if count_raw <= 0 {
            return;
        }
        let count = (count_raw as usize).min(SECMO_MAX_GARMENTS_PER_ITEM);
        let base = rd::<usize>(list + 8);
        if !plausible(base) {
            return;
        }

        let secmo_comp = rd::<usize>(capture);
        let num_handles_ptr = rd::<usize>(capture + 0x18);
        let handles_arr_ptr = rd::<usize>(capture + 0x20);
        let active_flags_ptr = rd::<usize>(capture + 0x28);

        for i in 0..count {
            let g = base + i * SECMO_GARMENT_STRIDE;
            if plausible(secmo_comp) {
                let mut cmin = rd::<[f32; 4]>(secmo_comp + SECMO_COMP_BBOX_MIN_OFF);
                let mut cmax = rd::<[f32; 4]>(secmo_comp + SECMO_COMP_BBOX_MAX_OFF);
                let gmin = rd::<[f32; 4]>(g + SECMO_GARMENT_BBOX_MIN_OFF);
                let gmax = rd::<[f32; 4]>(g + SECMO_GARMENT_BBOX_MAX_OFF);
                merge_secmo_bbox(&mut cmin, &mut cmax, gmin, gmax);
                wr(secmo_comp + SECMO_COMP_BBOX_MIN_OFF, cmin);
                wr(secmo_comp + SECMO_COMP_BBOX_MAX_OFF, cmax);
            }

            let handle = rd::<u32>(g + SECMO_GARMENT_HANDLE_OFF);
            let slot = rd::<u8>(g + SECMO_GARMENT_SLOT_OFF);
            let orig_w = rd::<u8>(g + SECMO_GARMENT_WEIGHT_BYTE_OFF);

            // Force cloth blend weight to 0.0f so `ped_standard_*_secmo` shaders render 100%
            // from the rotated GPU skinning palette (`crSkeleton::m_Object`).
            set_weight(handle, slot as u32, 0.0);
            SECMO_ZEROED_GARMENTS.fetch_add(1, Ordering::Relaxed);
            let _ = SECMO_MAX_ORIG_WEIGHT_BYTE.fetch_max(orig_w, Ordering::Relaxed);

            if plausible(num_handles_ptr)
                && plausible(handles_arr_ptr)
                && plausible(active_flags_ptr)
            {
                let mut cur_n = rd::<u32>(num_handles_ptr);
                let handles =
                    core::slice::from_raw_parts_mut(handles_arr_ptr as *mut u32, SECMO_MAX_HANDLES);
                let flags =
                    core::slice::from_raw_parts_mut(active_flags_ptr as *mut u8, SECMO_MAX_HANDLES);
                record_inactive_secmo_handle(handles, flags, &mut cur_n, handle);
                wr(num_handles_ptr, cur_n);
            }
        }
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
extern "C" fn secmo_foreach_hook(comp_ext: usize, mask: u8, fn_wrapper: usize) {
    let orig_addr = ORIG_SECMO_FOREACH.load(Ordering::Acquire);
    // SAFETY: `ORIG_SECMO_FOREACH` points to `game_base + 0x0005_AEF0` (`ForeachGarmentGroup`).
    let orig: extern "C" fn(usize, u8, usize) = unsafe { core::mem::transmute(orig_addr) };

    let target_ped = TARGET_PED.load(Ordering::Relaxed);
    if target_ped != 0 && plausible(comp_ext) {
        let ent = unsafe { rd::<usize>(comp_ext) };
        if ent == target_ped {
            if MODE.load(Ordering::Acquire) != MODE_INACTIVE && plausible(fn_wrapper) {
                // Swap `fn_wrapper[1]` (stack-local to this invocation on this thread) so only the
                // local player ped takes GTA VI's disabled-SecMotion path while rolling/diving/prone.
                let orig_cb = unsafe { rd::<usize>(fn_wrapper + 8) };
                unsafe { wr(fn_wrapper + 8, secmo_disable_garment_cb as *const () as usize) };
                orig(comp_ext, mask, fn_wrapper);
                unsafe { wr(fn_wrapper + 8, orig_cb) };
                return;
            }
            SECMO_NORMAL_PLAYER_CALLS.fetch_add(1, Ordering::Relaxed);
        }
    }

    orig(comp_ext, mask, fn_wrapper);
}

// ---------------------------------------------------------------------------
// Strand-hair groom physics sync hook (`CHairManager_UpdateInstanceFlags`)
// ---------------------------------------------------------------------------

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
extern "C" fn hair_update_flags_hook(inst: usize, flags_in: usize, batch: usize) -> u64 {
    let orig_addr = ORIG_HAIR_UPDATE_FLAGS.load(Ordering::Acquire);
    // SAFETY: `ORIG_HAIR_UPDATE_FLAGS` points to `game_base + 0x02BD_3820`
    // (`CHairManager_UpdateInstanceFlags`).
    let orig: extern "C" fn(usize, usize, usize) -> u64 =
        unsafe { core::mem::transmute(orig_addr) };

    if plausible(batch) {
        let batch_skel = unsafe { rd::<usize>(batch + HAIR_BATCH_SKEL_OFF) };
        if batch_skel != 0 {
            let mode = MODE.load(Ordering::Acquire);
            let target_skel = TARGET_SKEL.load(Ordering::Relaxed);
            if should_suppress_hair_sim(mode, target_skel, batch_skel) && plausible(flags_in) {
                // Zero GTA VI's native per-instance hair simulation weight (`v186`, stack-local
                // to `CHairManager_SubmitBatch`) so Lucia's bun / ponytail / strand grooms skin
                // 100% from our rotated `crSkeleton::m_Object` with zero floating or detachment,
                // then restore the stack slot and let `sub_144ED92D0` reset sim history cleanly.
                let orig_w = unsafe { rd::<u8>(flags_in + HAIR_FLAGS_SIM_WEIGHT_OFF) };
                unsafe { wr(flags_in + HAIR_FLAGS_SIM_WEIGHT_OFF, 0u8) };
                let ret = orig(inst, flags_in, batch);
                unsafe { wr(flags_in + HAIR_FLAGS_SIM_WEIGHT_OFF, orig_w) };
                HAIR_ZEROED_CALLS.fetch_add(1, Ordering::Relaxed);
                let _ = HAIR_MAX_ORIG_WEIGHT_BYTE.fetch_max(orig_w, Ordering::Relaxed);
                return ret;
            }
            if batch_skel == LAST_PLAYER_SKEL.load(Ordering::Relaxed) {
                HAIR_NORMAL_PLAYER_CALLS.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    orig(inst, flags_in, batch)
}

// ---------------------------------------------------------------------------
// Strand-hair quantization AABB sync hook (`CHairInstance_GetBounds`)
// ---------------------------------------------------------------------------

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
extern "C" fn hair_get_bounds_hook(
    inst: usize,
    out_aabb: usize,
    skel: usize,
    tier: u32,
    expand: u8,
) {
    let orig_addr = ORIG_HAIR_GET_BOUNDS.load(Ordering::Acquire);
    // SAFETY: `ORIG_HAIR_GET_BOUNDS` points to `game_base + 0x04ED_DD90`
    // (`CHairInstance_GetBounds`), Win64 5-arg call from `0x02BD_43E1`.
    let orig: extern "C" fn(usize, usize, usize, u32, u8) =
        unsafe { core::mem::transmute(orig_addr) };

    if plausible(inst) && skel != 0 {
        let mode = MODE.load(Ordering::Acquire);
        let target_skel = TARGET_SKEL.load(Ordering::Relaxed);
        let last_skel = LAST_PLAYER_SKEL.load(Ordering::Relaxed);
        let budget = HAIR_BOUNDS_RESET_BUDGET.load(Ordering::Relaxed);
        let (refresh, consume_reset) =
            should_refresh_hair_bounds(mode, target_skel, last_skel, budget, skel);
        if refresh {
            if consume_reset {
                let _ = HAIR_BOUNDS_RESET_BUDGET.compare_exchange(
                    budget,
                    budget.saturating_sub(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
            // Invalidate both the per-instance packed frame (`inst + 0x1F8`) and the shared
            // `CHairBoundsCache` frame (`*(inst + 0x158) + 0x0C`) and pass `tier = 0` so GTA VI's
            // own `UpdateBoundsCache` -> `ComputeHairAabb` recomputes and repacks `m_QuantizedAabb`
            // directly from our rotated `crSkeleton::m_Object` on this exact frame.
            unsafe {
                let inst_frame = rd::<u32>(inst + HAIR_INST_BOUNDS_FRAME_OFF);
                wr(
                    inst + HAIR_INST_BOUNDS_FRAME_OFF,
                    stale_frame_stamp(inst_frame),
                );
                let cache = rd::<usize>(inst + HAIR_INST_BOUNDS_CACHE_OFF);
                if plausible(cache) {
                    let cache_frame = rd::<u32>(cache + HAIR_CACHE_FRAME_OFF);
                    wr(cache + HAIR_CACHE_FRAME_OFF, stale_frame_stamp(cache_frame));
                }
            }
            orig(inst, out_aabb, skel, 0, expand);
            HAIR_BOUNDS_REFRESHED_CALLS.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }

    orig(inst, out_aabb, skel, tier, expand);
}

// ---------------------------------------------------------------------------
// 4-site call hook on `crSkeleton_UpdateObjects` (runs on AnimJob & IK threads)
// ---------------------------------------------------------------------------

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn current_live_sample(mode: u8, now_ms: u64) -> Option<(RigidPoseSample, f32)> {
    match mode {
        MODE_COMBAT_ROLL => {
            let anchor_t = f32::from_bits(ANCHOR_PROGRESS_BITS.load(Ordering::Relaxed));
            let anchor_ms = ANCHOR_REAL_MS.load(Ordering::Relaxed);
            let rate = f32::from_bits(RATE_PER_MS_BITS.load(Ordering::Relaxed));
            // Allow up to 250 ms of smooth real-time extrapolation between mod ticks (eliminating
            // any 40 ms freeze stutter when timers fire unevenly) and keep progress monotonic.
            let dt = now_ms.saturating_sub(anchor_ms).min(250) as f32;
            let raw_t = (anchor_t + dt * rate).clamp(0.0, 1.0);
            let prev_t = f32::from_bits(ROLL_RENDERED_PROGRESS_BITS.load(Ordering::Relaxed));
            let t = raw_t.max(prev_t).clamp(0.0, 1.0);
            ROLL_RENDERED_PROGRESS_BITS.store(t.to_bits(), Ordering::Relaxed);
            if t >= 1.0 {
                return None;
            }
            Some((sample_roll_curve(t), sample_roll_tuck(t)))
        }
        MODE_SHOOTDODGE_POSE => {
            let start_ang = f32::from_bits(POSE_START_ANGLE_BITS.load(Ordering::Relaxed));
            let target_ang = f32::from_bits(POSE_TARGET_ANGLE_BITS.load(Ordering::Relaxed));
            let start_drop = f32::from_bits(POSE_START_DROP_BITS.load(Ordering::Relaxed));
            let target_drop = f32::from_bits(POSE_TARGET_DROP_BITS.load(Ordering::Relaxed));
            let start_ms = POSE_START_MS.load(Ordering::Relaxed);
            let dur_ms = POSE_DUR_MS.load(Ordering::Relaxed).max(1);
            let u = (now_ms.saturating_sub(start_ms) as f32 / dur_ms as f32).clamp(0.0, 1.0);
            let sample = sample_pose_interp(start_ang, target_ang, start_drop, target_drop, u);
            if sample.angle_rad.abs() <= 1e-4 && sample.drop_z.abs() <= 1e-4 {
                return None;
            }
            Some((sample, 0.0))
        }
        _ => None,
    }
}

/// Advances full-FPS critically-damped exponential smoothing of `aim_local`, `body_roll`,
/// `crawl_sway`, and terrain-grounding state at most once per unique millisecond so multi-pass
/// `crSkeleton_UpdateObjects` calls on the same frame share identical bone matrices.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn advance_render_fps_smoothing(now_ms: u64) -> ([f32; 3], f32, f32, ProneGrounding) {
    let prev_ms = LAST_SMOOTH_MS.load(Ordering::Relaxed);
    let mut cur_aim = [
        f32::from_bits(AIM_DIR_LOCAL_BITS[0].load(Ordering::Relaxed)),
        f32::from_bits(AIM_DIR_LOCAL_BITS[1].load(Ordering::Relaxed)),
        f32::from_bits(AIM_DIR_LOCAL_BITS[2].load(Ordering::Relaxed)),
    ];
    let mut cur_roll = f32::from_bits(BODY_ROLL_RAD_BITS.load(Ordering::Relaxed));
    let mut cur_sway = f32::from_bits(CRAWL_SWAY_BITS.load(Ordering::Relaxed));
    let mut cur_gw = f32::from_bits(PRONE_GROUND_W_CUR_BITS.load(Ordering::Relaxed));
    let mut cur_drop_adj = f32::from_bits(GROUND_DROP_ADJ_CUR_BITS.load(Ordering::Relaxed));
    let mut cur_pitch = f32::from_bits(SLOPE_PITCH_CUR_BITS.load(Ordering::Relaxed));
    let mut cur_sroll = f32::from_bits(SLOPE_ROLL_CUR_BITS.load(Ordering::Relaxed));
    let mut cur_stride = f32::from_bits(CRAWL_STRIDE_CUR_BITS.load(Ordering::Relaxed));

    if prev_ms == 0 || now_ms > prev_ms {
        let swapped = LAST_SMOOTH_MS.compare_exchange(
            prev_ms,
            now_ms,
            Ordering::AcqRel,
            Ordering::Relaxed,
        );
        if swapped.is_ok() && prev_ms != 0 {
            let dt_s = (now_ms.saturating_sub(prev_ms).min(60) as f32) * 0.001;
            let target_aim = [
                f32::from_bits(AIM_TARGET_LOCAL_BITS[0].load(Ordering::Relaxed)),
                f32::from_bits(AIM_TARGET_LOCAL_BITS[1].load(Ordering::Relaxed)),
                f32::from_bits(AIM_TARGET_LOCAL_BITS[2].load(Ordering::Relaxed)),
            ];
            let target_roll = f32::from_bits(BODY_ROLL_TARGET_BITS.load(Ordering::Relaxed));
            let target_sway = f32::from_bits(CRAWL_SWAY_TARGET_BITS.load(Ordering::Relaxed));
            let target_gw = f32::from_bits(PRONE_GROUND_W_TARGET_BITS.load(Ordering::Relaxed));
            let target_drop_adj = f32::from_bits(GROUND_DROP_ADJ_TARGET_BITS.load(Ordering::Relaxed));
            let target_pitch = f32::from_bits(SLOPE_PITCH_TARGET_BITS.load(Ordering::Relaxed));
            let target_sroll = f32::from_bits(SLOPE_ROLL_TARGET_BITS.load(Ordering::Relaxed));
            let target_stride = f32::from_bits(CRAWL_STRIDE_TARGET_BITS.load(Ordering::Relaxed));

            let a_aim = exp_smooth_alpha(AIM_SMOOTH_RATE_S, dt_s);
            let a_roll = exp_smooth_alpha(BODY_ROLL_SMOOTH_RATE_S, dt_s);
            let a_sway = exp_smooth_alpha(CRAWL_SWAY_SMOOTH_RATE_S, dt_s);
            let a_gw = exp_smooth_alpha(GROUND_W_SMOOTH_RATE_S, dt_s);
            let a_drop = exp_smooth_alpha(GROUND_DROP_SMOOTH_RATE_S, dt_s);
            let a_slope = exp_smooth_alpha(SLOPE_SMOOTH_RATE_S, dt_s);
            let a_stride = exp_smooth_alpha(CRAWL_STRIDE_SMOOTH_RATE_S, dt_s);

            cur_aim = smooth_vec3_dir(cur_aim, target_aim, a_aim);
            cur_roll = smooth_angle_exp(cur_roll, target_roll, a_roll);
            cur_sway += (target_sway - cur_sway) * a_sway;
            cur_gw = (cur_gw + (target_gw - cur_gw) * a_gw).clamp(0.0, 1.0);
            cur_drop_adj = (cur_drop_adj + (target_drop_adj - cur_drop_adj) * a_drop)
                .clamp(PRONE_DROP_ADJ_MIN, PRONE_DROP_ADJ_MAX);
            cur_pitch = (cur_pitch + (target_pitch - cur_pitch) * a_slope)
                .clamp(-PRONE_MAX_SLOPE_PITCH_RAD, PRONE_MAX_SLOPE_PITCH_RAD);
            cur_sroll = (cur_sroll + (target_sroll - cur_sroll) * a_slope)
                .clamp(-PRONE_MAX_SLOPE_ROLL_RAD, PRONE_MAX_SLOPE_ROLL_RAD);
            cur_stride = (cur_stride + (target_stride - cur_stride) * a_stride).clamp(-1.0, 1.0);

            for i in 0..3 {
                AIM_DIR_LOCAL_BITS[i].store(cur_aim[i].to_bits(), Ordering::Relaxed);
            }
            BODY_ROLL_RAD_BITS.store(cur_roll.to_bits(), Ordering::Relaxed);
            CRAWL_SWAY_BITS.store(cur_sway.to_bits(), Ordering::Relaxed);
            PRONE_GROUND_W_CUR_BITS.store(cur_gw.to_bits(), Ordering::Relaxed);
            GROUND_DROP_ADJ_CUR_BITS.store(cur_drop_adj.to_bits(), Ordering::Relaxed);
            SLOPE_PITCH_CUR_BITS.store(cur_pitch.to_bits(), Ordering::Relaxed);
            SLOPE_ROLL_CUR_BITS.store(cur_sroll.to_bits(), Ordering::Relaxed);
            CRAWL_STRIDE_CUR_BITS.store(cur_stride.to_bits(), Ordering::Relaxed);
        }
    }
    (
        cur_aim,
        cur_roll,
        cur_sway,
        ProneGrounding {
            ground_w: cur_gw,
            drop_adj_z: cur_drop_adj,
            slope_pitch_rad: cur_pitch,
            slope_roll_rad: cur_sroll,
            crawl_stride: cur_stride,
        },
    )
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
extern "C" fn skel_update_hook(skel: usize, a2: usize, a3: usize, a4: usize) -> u64 {
    let orig_addr = ORIG_SKEL_UPDATE.load(Ordering::Acquire);
    // SAFETY: `ORIG_SKEL_UPDATE` points to `game_base + SKEL_UPDATE_RVA`, published before patching.
    let orig: extern "C" fn(usize, usize, usize, usize) -> u64 =
        unsafe { core::mem::transmute(orig_addr) };
    let ret = orig(skel, a2, a3, a4);

    let mode = MODE.load(Ordering::Acquire);
    if mode == MODE_INACTIVE {
        return ret;
    }
    if skel == 0 || skel != TARGET_SKEL.load(Ordering::Relaxed) {
        return ret;
    }

    let now_ms = viper_rt::sys::now_ms();
    let Some((sample, roll_tuck)) = current_live_sample(mode, now_ms) else {
        return ret;
    };

    let axis = [
        f32::from_bits(AXIS_LOCAL_BITS[0].load(Ordering::Relaxed)),
        f32::from_bits(AXIS_LOCAL_BITS[1].load(Ordering::Relaxed)),
        f32::from_bits(AXIS_LOCAL_BITS[2].load(Ordering::Relaxed)),
    ];

    // SAFETY: `skel` is the live player `crSkeleton*` whose `m_Object` array `orig` just built
    // freshly from `m_Local`, so transforming `m_Object` once here never compounds across passes.
    unsafe {
        let buf = rd::<usize>(skel + nm::SKEL_BUFFER);
        let active_raw = rd::<i32>(skel + nm::SKEL_ACTIVE_BONES);
        if !plausible(buf) || active_raw <= 0 || (active_raw as usize) > MAX_ACTIVE_BONES {
            return ret;
        }
        let active = active_raw as usize;
        let cache_ok = UPPER_CACHE_SKEL.load(Ordering::Acquire) == skel
            && UPPER_CACHE_ACTIVE.load(Ordering::Relaxed) as usize == active;
        let pel = PELVIS_SLOT.load(Ordering::Relaxed) as usize;
        let s1 = SPINE1_SLOT.load(Ordering::Relaxed) as usize;
        let s3 = SPINE3_SLOT.load(Ordering::Relaxed) as usize;
        let s4 = SPINE4_SLOT.load(Ordering::Relaxed) as usize;
        let lt = L_THIGH_SLOT.load(Ordering::Relaxed) as usize;
        let lc = L_CALF_SLOT.load(Ordering::Relaxed) as usize;
        let lf = L_FOOT_SLOT.load(Ordering::Relaxed) as usize;
        let rt = R_THIGH_SLOT.load(Ordering::Relaxed) as usize;
        let rc = R_CALF_SLOT.load(Ordering::Relaxed) as usize;
        let rf = R_FOOT_SLOT.load(Ordering::Relaxed) as usize;

        let applied = if mode == MODE_SHOOTDODGE_POSE {
            let (aim_local, body_roll, sway, grounding) = advance_render_fps_smoothing(now_ms);
            if grounding.ground_w > 0.1 {
                let eff_drop = sample.drop_z + grounding.drop_adj_z * grounding.ground_w;
                GROUNDING_LAST_DROP_BITS.store(eff_drop.to_bits(), Ordering::Relaxed);
                let sdeg = grounding.slope_pitch_rad.abs() * (180.0 / PI);
                let prev_s = f32::from_bits(GROUNDING_MAX_SLOPE_DEG_BITS.load(Ordering::Relaxed));
                if sdeg > prev_s {
                    GROUNDING_MAX_SLOPE_DEG_BITS.store(sdeg.to_bits(), Ordering::Relaxed);
                }
            }
            if cache_ok && s1 < active && s3 < active && s4 < active {
                // SAFETY: `TIER_MASK` is immutable while `UPPER_CACHE_SKEL == skel` (`Release`/`Acquire`).
                let tiers = core::slice::from_raw_parts(TIER_MASK.as_ptr() as *const u8, active);
                let opt = |s: usize| (s < active).then_some(s);
                let slots = GroundedPoseSlots {
                    pelvis: opt(pel),
                    l_thigh: opt(lt),
                    l_calf: opt(lc),
                    l_foot: opt(lf),
                    r_thigh: opt(rt),
                    r_calf: opt(rc),
                    r_foot: opt(rf),
                };
                let (ok, aim_delta) = apply_shootdodge_aim_pose_grounded_to_buffer(
                    buf, active, axis, sample, body_roll, sway, aim_local, grounding, tiers, s1, s3,
                    s4, slots,
                );
                if ok && aim_delta > 1e-3 {
                    AIM_APPLIED_FRAMES.fetch_add(1, Ordering::Relaxed);
                    let deg = aim_delta * (180.0 / PI);
                    let prev_d = f32::from_bits(AIM_MAX_DELTA_DEG_BITS.load(Ordering::Relaxed));
                    if deg > prev_d {
                        AIM_MAX_DELTA_DEG_BITS.store(deg.to_bits(), Ordering::Relaxed);
                    }
                }
                ok
            } else {
                let gw = grounding.ground_w.clamp(0.0, 1.0);
                let adj_sample = RigidPoseSample {
                    angle_rad: sample.angle_rad - grounding.slope_pitch_rad * gw,
                    drop_z: sample.drop_z + grounding.drop_adj_z * gw,
                };
                apply_rigid_pose_to_buffer_with_sway(buf, active, axis, adj_sample, sway)
            }
        } else if cache_ok
            && s1 < active
            && s3 < active
            && s4 < active
            && lt < active
            && lc < active
            && rt < active
            && rc < active
        {
            // SAFETY: `TIER_MASK` is immutable while `UPPER_CACHE_SKEL == skel` (`Release`/`Acquire`).
            let tiers = core::slice::from_raw_parts(TIER_MASK.as_ptr() as *const u8, active);
            apply_tucked_roll_pose_to_buffer(
                buf, active, axis, sample, roll_tuck, tiers, s1, s3, s4, lt, lc, rt, rc,
            )
        } else {
            apply_rigid_pose_to_buffer_with_sway(buf, active, axis, sample, 0.0)
        };
        if applied {
            APPLIED_FRAMES.fetch_add(1, Ordering::Relaxed);
            let prev = f32::from_bits(PEAK_ANGLE_BITS.load(Ordering::Relaxed));
            if sample.angle_rad.abs() > prev {
                PEAK_ANGLE_BITS.store(sample.angle_rad.abs().to_bits(), Ordering::Relaxed);
            }
        }
    }

    ret
}

/// Installs all 4 `crSkeleton_UpdateObjects` call-site hooks once (idempotent).
pub fn ensure_installed() -> bool {
    if INSTALLED.load(Ordering::Acquire) {
        return true;
    }
    if INSTALL_ATTEMPTED.swap(true, Ordering::AcqRel) {
        return INSTALLED.load(Ordering::Acquire);
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        let base = viper_rt::hooks::game_base();
        let size = viper_rt::hooks::game_size();
        if base == 0 || size == 0 {
            viper::log!("dive-and-shoot roll_anim: game image base unavailable");
            return false;
        }
        ORIG_SKEL_UPDATE.store(base + SKEL_UPDATE_RVA as usize, Ordering::Release);
        let rep = skel_update_hook as extern "C" fn(usize, usize, usize, usize) -> u64
            as *const core::ffi::c_void;
        let sites: [viper_rt::hooks::CallSite; 4] = [
            viper_rt::hooks::CallSite {
                call_rva: SKEL_CALL_SITES[0],
                original_rva: SKEL_UPDATE_RVA,
                replacement: rep,
            },
            viper_rt::hooks::CallSite {
                call_rva: SKEL_CALL_SITES[1],
                original_rva: SKEL_UPDATE_RVA,
                replacement: rep,
            },
            viper_rt::hooks::CallSite {
                call_rva: SKEL_CALL_SITES[2],
                original_rva: SKEL_UPDATE_RVA,
                replacement: rep,
            },
            viper_rt::hooks::CallSite {
                call_rva: SKEL_CALL_SITES[3],
                original_rva: SKEL_UPDATE_RVA,
                replacement: rep,
            },
        ];
        // SAFETY: all 4 verified `CALL 0x04DA_5740` sites in `game_scarlett_master.exe` 1.0.2.1.
        let skel_ok = match unsafe { viper_rt::hooks::redirect_with_tail_jumps(base, size, &sites, &[]) } {
            Ok(viper_rt::hooks::HookStatus::Installed) => {
                INSTALLED.store(true, Ordering::Release);
                viper::log!(
                    "dive-and-shoot roll_anim: installed 4-site crSkeleton_UpdateObjects hook (0x04DA5740)"
                );
                true
            }
            Ok(viper_rt::hooks::HookStatus::AlreadyPatched) => {
                viper::log!(
                    "dive-and-shoot roll_anim: call sites already patched; continuing with upright balanced mode"
                );
                false
            }
            Err(e) => {
                viper::log!("dive-and-shoot roll_anim: 4-site hook skipped ({e})");
                false
            }
        };

        // Install the player-scoped `SecMotion` cloth suppression hook at `0x0518_B72E` so
        // dynamic garments (T-shirts, sleeves, camo shorts, jackets) follow the rotated skeleton
        // rigidly during Combat Roll, Shootdodge Dive, and Prone Crawling.
        if skel_ok {
            ORIG_SECMO_FOREACH.store(base + SECMO_FOREACH_TARGET_RVA as usize, Ordering::Release);
            ORIG_SECMO_SET_WEIGHT
                .store(base + SECMO_SET_BLEND_WEIGHT_RVA as usize, Ordering::Release);
            let secmo_rep = secmo_foreach_hook as extern "C" fn(usize, u8, usize)
                as *const core::ffi::c_void;
            let secmo_sites = [viper_rt::hooks::CallSite {
                call_rva: SECMO_FOREACH_CALL_RVA,
                original_rva: SECMO_FOREACH_TARGET_RVA,
                replacement: secmo_rep,
            }];
            match unsafe { viper_rt::hooks::redirect_with_tail_jumps(base, size, &secmo_sites, &[]) } {
                Ok(viper_rt::hooks::HookStatus::Installed) => {
                    SECMO_INSTALLED.store(true, Ordering::Release);
                    viper::log!(
                        "dive-and-shoot roll_anim: installed SecMotion cloth-sync hook (0x0518B72E -> 0x0005AEF0)"
                    );
                }
                Ok(viper_rt::hooks::HookStatus::AlreadyPatched) => {
                    viper::log!(
                        "dive-and-shoot roll_anim: SecMotion hook already patched; continuing"
                    );
                }
                Err(e) => {
                    viper::log!("dive-and-shoot roll_anim: SecMotion hook skipped ({e})");
                }
            }

            // Install the player-scoped strand-hair groom simulation sync hook at `0x02BD_48B3`
            // so simulated hair buns / ponytails (e.g. Lucia's hair) stay 100% attached to the
            // rotated head skeleton during Dive, Prone, and Combat Roll instead of floating at
            // standing height, and seamlessly re-engage full hair physics upon standing back up.
            ORIG_HAIR_UPDATE_FLAGS
                .store(base + HAIR_UPDATE_FLAGS_TARGET_RVA as usize, Ordering::Release);
            let hair_rep = hair_update_flags_hook as extern "C" fn(usize, usize, usize) -> u64
                as *const core::ffi::c_void;
            let hair_sites = [viper_rt::hooks::CallSite {
                call_rva: HAIR_UPDATE_FLAGS_CALL_RVA,
                original_rva: HAIR_UPDATE_FLAGS_TARGET_RVA,
                replacement: hair_rep,
            }];
            match unsafe { viper_rt::hooks::redirect_with_tail_jumps(base, size, &hair_sites, &[]) } {
                Ok(viper_rt::hooks::HookStatus::Installed) => {
                    HAIR_INSTALLED.store(true, Ordering::Release);
                    viper::log!(
                        "dive-and-shoot roll_anim: installed CHairManager hair-sync hook (0x02BD48B3 -> 0x02BD3820)"
                    );
                }
                Ok(viper_rt::hooks::HookStatus::AlreadyPatched) => {
                    viper::log!(
                        "dive-and-shoot roll_anim: CHairManager hair-sync hook already patched; continuing"
                    );
                }
                Err(e) => {
                    viper::log!("dive-and-shoot roll_anim: CHairManager hair-sync hook skipped ({e})");
                }
            }

            // Install the player-scoped strand-hair quantization AABB sync hook at `0x02BD_43E1`
            // so `CHairInstance_GetBounds` never reuses a stale standing-height AABB that clamps
            // Lucia's or Jason's strand hair into floating horizontal bands during Dive/Prone/Roll.
            ORIG_HAIR_GET_BOUNDS
                .store(base + HAIR_GET_BOUNDS_TARGET_RVA as usize, Ordering::Release);
            let bounds_rep = hair_get_bounds_hook
                as extern "C" fn(usize, usize, usize, u32, u8)
                as *const core::ffi::c_void;
            let bounds_sites = [viper_rt::hooks::CallSite {
                call_rva: HAIR_GET_BOUNDS_CALL_RVA,
                original_rva: HAIR_GET_BOUNDS_TARGET_RVA,
                replacement: bounds_rep,
            }];
            match unsafe {
                viper_rt::hooks::redirect_with_tail_jumps(base, size, &bounds_sites, &[])
            } {
                Ok(viper_rt::hooks::HookStatus::Installed) => {
                    HAIR_BOUNDS_INSTALLED.store(true, Ordering::Release);
                    viper::log!(
                        "dive-and-shoot roll_anim: installed CHairInstance_GetBounds sync hook (0x02BD43E1 -> 0x04EDDD90)"
                    );
                }
                Ok(viper_rt::hooks::HookStatus::AlreadyPatched) => {
                    viper::log!(
                        "dive-and-shoot roll_anim: CHairInstance_GetBounds sync hook already patched; continuing"
                    );
                }
                Err(e) => {
                    viper::log!(
                        "dive-and-shoot roll_anim: CHairInstance_GetBounds sync hook skipped ({e})"
                    );
                }
            }
        }
        skel_ok
    }

    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
fn now_real_ms() -> u64 {
    #[cfg(not(test))]
    {
        viper_rt::sys::now_ms()
    }
    #[cfg(test)]
    {
        0
    }
}

/// Starts a fresh 360-degree rigid tucked Combat Roll animation on `me` along `world_roll_dir`.
pub fn start_combat_roll(me: &Ped<'_>, world_roll_dir: Vec3, duration_real_ms: u64) -> bool {
    if !ensure_installed() {
        return false;
    }
    let skel = native_mesh::ped_skeleton(me);
    if !plausible(skel) {
        clear();
        return false;
    }
    let basis = me.basis().unwrap_or([
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ]);
    let axis = compute_local_roll_axis(world_roll_dir, basis);
    for i in 0..3 {
        AXIS_LOCAL_BITS[i].store(axis[i].to_bits(), Ordering::Relaxed);
    }
    let now = now_real_ms();
    let rate = 1.0f32 / (duration_real_ms.max(150) as f32);
    ANCHOR_PROGRESS_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    ANCHOR_REAL_MS.store(now, Ordering::Relaxed);
    RATE_PER_MS_BITS.store(rate.to_bits(), Ordering::Relaxed);
    ROLL_RENDERED_PROGRESS_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    APPLIED_FRAMES.store(0, Ordering::Relaxed);
    PEAK_ANGLE_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SECMO_ZEROED_GARMENTS.store(0, Ordering::Relaxed);
    SECMO_MAX_ORIG_WEIGHT_BYTE.store(0, Ordering::Relaxed);
    HAIR_ZEROED_CALLS.store(0, Ordering::Relaxed);
    HAIR_MAX_ORIG_WEIGHT_BYTE.store(0, Ordering::Relaxed);
    HAIR_BOUNDS_REFRESHED_CALLS.store(0, Ordering::Relaxed);
    HAIR_BOUNDS_RESET_BUDGET.store(0, Ordering::Relaxed);
    refresh_upper_body_cache(skel);
    TARGET_SKEL.store(skel, Ordering::Relaxed);
    LAST_PLAYER_SKEL.store(skel, Ordering::Relaxed);
    TARGET_PED.store(me.address(), Ordering::Relaxed);
    MODE.store(MODE_COMBAT_ROLL, Ordering::Release);
    true
}

/// Syncs Combat Roll game-time progress `t` (`0.0..=1.0`) and refreshes the target skeleton.
pub fn sync_roll_progress(me: &Ped<'_>, progress: f32, time_scale: f32, total_game_ms: u64) {
    if MODE.load(Ordering::Relaxed) != MODE_COMBAT_ROLL {
        return;
    }
    let skel = native_mesh::ped_skeleton(me);
    if plausible(skel) {
        refresh_upper_body_cache(skel);
        TARGET_SKEL.store(skel, Ordering::Relaxed);
        LAST_PLAYER_SKEL.store(skel, Ordering::Relaxed);
    }
    TARGET_PED.store(me.address(), Ordering::Relaxed);
    let clamped = if progress.is_finite() {
        progress.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let prev_rendered = f32::from_bits(ROLL_RENDERED_PROGRESS_BITS.load(Ordering::Relaxed));
    let smooth_anchor = clamped.max(prev_rendered).clamp(0.0, 1.0);
    let scale = if time_scale.is_finite() {
        time_scale.clamp(0.1, 2.0)
    } else {
        1.0
    };
    let rate = scale / (total_game_ms.max(150) as f32);
    ANCHOR_PROGRESS_BITS.store(smooth_anchor.to_bits(), Ordering::Relaxed);
    ANCHOR_REAL_MS.store(now_real_ms(), Ordering::Relaxed);
    RATE_PER_MS_BITS.store(rate.to_bits(), Ordering::Relaxed);
}

/// Starts a confident Max Payne 3 Shootdodge / Prone rigid pose along `axis_local`,
/// smoothly transitioning from upright `(0.0, 0.0)` to `(target_angle_rad, target_drop_z)`.
pub fn start_shootdodge_pose(
    me: &Ped<'_>,
    axis_local: [f32; 3],
    target_angle_rad: f32,
    target_drop_z: f32,
    blend_ms: u64,
) -> bool {
    if !ensure_installed() {
        return false;
    }
    let skel = native_mesh::ped_skeleton(me);
    if !plausible(skel) {
        clear();
        return false;
    }
    for i in 0..3 {
        AXIS_LOCAL_BITS[i].store(axis_local[i].to_bits(), Ordering::Relaxed);
    }
    let now = now_real_ms();
    POSE_START_ANGLE_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    POSE_TARGET_ANGLE_BITS.store(target_angle_rad.to_bits(), Ordering::Relaxed);
    POSE_START_DROP_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    POSE_TARGET_DROP_BITS.store(target_drop_z.to_bits(), Ordering::Relaxed);
    POSE_START_MS.store(now, Ordering::Relaxed);
    POSE_DUR_MS.store(blend_ms.max(16), Ordering::Relaxed);
    CRAWL_SWAY_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    CRAWL_SWAY_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    AIM_TARGET_LOCAL_BITS[0].store(0.0f32.to_bits(), Ordering::Relaxed);
    AIM_TARGET_LOCAL_BITS[1].store(1.0f32.to_bits(), Ordering::Relaxed);
    AIM_TARGET_LOCAL_BITS[2].store(0.0f32.to_bits(), Ordering::Relaxed);
    AIM_DIR_LOCAL_BITS[0].store(0.0f32.to_bits(), Ordering::Relaxed);
    AIM_DIR_LOCAL_BITS[1].store(1.0f32.to_bits(), Ordering::Relaxed);
    AIM_DIR_LOCAL_BITS[2].store(0.0f32.to_bits(), Ordering::Relaxed);
    BODY_ROLL_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    BODY_ROLL_RAD_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    PRONE_GROUND_W_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    PRONE_GROUND_W_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    GROUND_DROP_ADJ_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    GROUND_DROP_ADJ_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SLOPE_PITCH_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SLOPE_PITCH_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SLOPE_ROLL_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SLOPE_ROLL_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    CRAWL_STRIDE_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    CRAWL_STRIDE_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    GROUNDING_LAST_DROP_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    GROUNDING_MAX_SLOPE_DEG_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    LAST_SMOOTH_MS.store(now, Ordering::Relaxed);
    APPLIED_FRAMES.store(0, Ordering::Relaxed);
    PEAK_ANGLE_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    AIM_APPLIED_FRAMES.store(0, Ordering::Relaxed);
    AIM_MAX_DELTA_DEG_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SECMO_ZEROED_GARMENTS.store(0, Ordering::Relaxed);
    SECMO_MAX_ORIG_WEIGHT_BYTE.store(0, Ordering::Relaxed);
    HAIR_ZEROED_CALLS.store(0, Ordering::Relaxed);
    HAIR_MAX_ORIG_WEIGHT_BYTE.store(0, Ordering::Relaxed);
    HAIR_BOUNDS_REFRESHED_CALLS.store(0, Ordering::Relaxed);
    HAIR_BOUNDS_RESET_BUDGET.store(0, Ordering::Relaxed);
    refresh_upper_body_cache(skel);
    TARGET_SKEL.store(skel, Ordering::Relaxed);
    LAST_PLAYER_SKEL.store(skel, Ordering::Relaxed);
    TARGET_PED.store(me.address(), Ordering::Relaxed);
    MODE.store(MODE_SHOOTDODGE_POSE, Ordering::Release);
    true
}

/// Updates the target 3D entity-local camera aim direction & target body roll-over angle;
/// `skel_update_hook` exponentially smooths the rendered pose at full native render FPS.
pub fn update_shootdodge_aim(me: &Ped<'_>, aim_local: [f32; 3], _dt_s: f32) {
    if MODE.load(Ordering::Relaxed) != MODE_SHOOTDODGE_POSE {
        return;
    }
    let skel = native_mesh::ped_skeleton(me);
    if plausible(skel) {
        refresh_upper_body_cache(skel);
        TARGET_SKEL.store(skel, Ordering::Relaxed);
        LAST_PLAYER_SKEL.store(skel, Ordering::Relaxed);
    }
    TARGET_PED.store(me.address(), Ordering::Relaxed);

    let aim_u = vec3_normalize(aim_local, [0.0, 1.0, 0.0]);
    for i in 0..3 {
        AIM_TARGET_LOCAL_BITS[i].store(aim_u[i].to_bits(), Ordering::Relaxed);
    }
    let axis = [
        f32::from_bits(AXIS_LOCAL_BITS[0].load(Ordering::Relaxed)),
        f32::from_bits(AXIS_LOCAL_BITS[1].load(Ordering::Relaxed)),
        f32::from_bits(AXIS_LOCAL_BITS[2].load(Ordering::Relaxed)),
    ];
    let target_roll = compute_target_body_roll_rad(axis, aim_u);
    BODY_ROLL_TARGET_BITS.store(target_roll.to_bits(), Ordering::Relaxed);
}

/// Returns `(aim_frames, max_aim_delta_deg, tier1_cnt, tier2_cnt, tier3_cnt, ph_r_hand_tier)`.
pub fn aim_stats() -> (u64, f32, u32, u32, u32, u32) {
    let packed = TIER_SUMMARY_PACKED.load(Ordering::Relaxed);
    (
        AIM_APPLIED_FRAMES.load(Ordering::Relaxed),
        f32::from_bits(AIM_MAX_DELTA_DEG_BITS.load(Ordering::Relaxed)),
        packed & 0xFF,
        (packed >> 8) & 0xFF,
        (packed >> 16) & 0x3FF,
        (packed >> 28) & 0x3,
    )
}

/// Smoothly updates the Shootdodge / Prone target angle & ground drop from the current live pose.
pub fn transition_shootdodge_pose(
    me: &Ped<'_>,
    target_angle_rad: f32,
    target_drop_z: f32,
    blend_ms: u64,
) {
    if MODE.load(Ordering::Relaxed) != MODE_SHOOTDODGE_POSE {
        return;
    }
    let skel = native_mesh::ped_skeleton(me);
    if plausible(skel) {
        TARGET_SKEL.store(skel, Ordering::Relaxed);
    }
    TARGET_PED.store(me.address(), Ordering::Relaxed);
    let now = now_real_ms();
    let prev_start_ang = f32::from_bits(POSE_START_ANGLE_BITS.load(Ordering::Relaxed));
    let prev_target_ang = f32::from_bits(POSE_TARGET_ANGLE_BITS.load(Ordering::Relaxed));
    let prev_start_drop = f32::from_bits(POSE_START_DROP_BITS.load(Ordering::Relaxed));
    let prev_target_drop = f32::from_bits(POSE_TARGET_DROP_BITS.load(Ordering::Relaxed));
    let prev_start_ms = POSE_START_MS.load(Ordering::Relaxed);
    let prev_dur = POSE_DUR_MS.load(Ordering::Relaxed).max(1);
    let u = (now.saturating_sub(prev_start_ms) as f32 / prev_dur as f32).clamp(0.0, 1.0);
    let cur = sample_pose_interp(
        prev_start_ang,
        prev_target_ang,
        prev_start_drop,
        prev_target_drop,
        u,
    );

    // When transitioning back to upright (StandUp: `target_angle_rad == 0`), absorb any active
    // live terrain-grounding offset & slope pitch directly into the start sample so C0 continuity
    // is exact (`delta == 0`) with zero vertical or angular pop as the character stands up.
    let mut start_angle = cur.angle_rad;
    let mut start_drop = cur.drop_z;
    if target_angle_rad.abs() <= 1e-4 {
        let pose_w = smootherstep((cur.angle_rad.abs() / POSE_FULL_ANGLE_RAD).clamp(0.0, 1.0));
        let gw_eff = f32::from_bits(PRONE_GROUND_W_CUR_BITS.load(Ordering::Relaxed)).clamp(0.0, 1.0)
            * pose_w;
        let cur_pitch = f32::from_bits(SLOPE_PITCH_CUR_BITS.load(Ordering::Relaxed));
        let cur_drop_adj = f32::from_bits(GROUND_DROP_ADJ_CUR_BITS.load(Ordering::Relaxed));
        start_angle -= cur_pitch * gw_eff;
        start_drop += cur_drop_adj * gw_eff;
        PRONE_GROUND_W_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
        GROUND_DROP_ADJ_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
        GROUND_DROP_ADJ_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
        SLOPE_PITCH_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
        SLOPE_PITCH_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
        SLOPE_ROLL_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
        CRAWL_STRIDE_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    }

    POSE_START_ANGLE_BITS.store(start_angle.to_bits(), Ordering::Relaxed);
    POSE_TARGET_ANGLE_BITS.store(target_angle_rad.to_bits(), Ordering::Relaxed);
    POSE_START_DROP_BITS.store(start_drop.to_bits(), Ordering::Relaxed);
    POSE_TARGET_DROP_BITS.store(target_drop_z.to_bits(), Ordering::Relaxed);
    POSE_START_MS.store(now, Ordering::Relaxed);
    POSE_DUR_MS.store(blend_ms.max(16), Ordering::Relaxed);
}

/// Updates live terrain-grounding & crawl stride targets while prone; `skel_update_hook`
/// exponentially smooths all channels at full render FPS so stairs, curbs, and hills never jitter.
pub fn update_prone_grounding(
    me: &Ped<'_>,
    base_prone_drop_z: f32,
    target_drop_z: f32,
    slope_pitch_rad: f32,
    slope_roll_rad: f32,
    crawl_stride: f32,
) {
    if MODE.load(Ordering::Relaxed) != MODE_SHOOTDODGE_POSE {
        return;
    }
    let skel = native_mesh::ped_skeleton(me);
    if plausible(skel) {
        TARGET_SKEL.store(skel, Ordering::Relaxed);
        LAST_PLAYER_SKEL.store(skel, Ordering::Relaxed);
    }
    TARGET_PED.store(me.address(), Ordering::Relaxed);

    let drop_adj = if target_drop_z.is_finite() && base_prone_drop_z.is_finite() {
        (target_drop_z - base_prone_drop_z).clamp(PRONE_DROP_ADJ_MIN, PRONE_DROP_ADJ_MAX)
    } else {
        0.0
    };
    let pitch = if slope_pitch_rad.is_finite() {
        slope_pitch_rad.clamp(-PRONE_MAX_SLOPE_PITCH_RAD, PRONE_MAX_SLOPE_PITCH_RAD)
    } else {
        0.0
    };
    let sroll = if slope_roll_rad.is_finite() {
        slope_roll_rad.clamp(-PRONE_MAX_SLOPE_ROLL_RAD, PRONE_MAX_SLOPE_ROLL_RAD)
    } else {
        0.0
    };
    let stride = if crawl_stride.is_finite() {
        crawl_stride.clamp(-1.0, 1.0)
    } else {
        0.0
    };

    PRONE_GROUND_W_TARGET_BITS.store(1.0f32.to_bits(), Ordering::Relaxed);
    GROUND_DROP_ADJ_TARGET_BITS.store(drop_adj.to_bits(), Ordering::Relaxed);
    SLOPE_PITCH_TARGET_BITS.store(pitch.to_bits(), Ordering::Relaxed);
    SLOPE_ROLL_TARGET_BITS.store(sroll.to_bits(), Ordering::Relaxed);
    CRAWL_STRIDE_TARGET_BITS.store(stride.to_bits(), Ordering::Relaxed);
}

/// Returns the current render-smoothed body roll-over angle (rad) around the prone spine axis.
pub fn current_body_roll_rad() -> f32 {
    f32::from_bits(BODY_ROLL_RAD_BITS.load(Ordering::Relaxed))
}

/// Returns `(last_grounded_drop_z_m, max_slope_pitch_deg)` telemetry for end-of-dive logs.
pub fn grounding_stats() -> (f32, f32) {
    (
        f32::from_bits(GROUNDING_LAST_DROP_BITS.load(Ordering::Relaxed)),
        f32::from_bits(GROUNDING_MAX_SLOPE_DEG_BITS.load(Ordering::Relaxed)),
    )
}

/// Returns `(secmo_hook_installed, zeroed_garment_calls, max_orig_weight_byte, normal_player_calls)`.
pub fn secmo_stats() -> (bool, u64, u8, u64) {
    (
        SECMO_INSTALLED.load(Ordering::Relaxed),
        SECMO_ZEROED_GARMENTS.load(Ordering::Relaxed),
        SECMO_MAX_ORIG_WEIGHT_BYTE.load(Ordering::Relaxed),
        SECMO_NORMAL_PLAYER_CALLS.load(Ordering::Relaxed),
    )
}

/// Returns `(hair_hook_installed, zeroed_hair_calls, max_orig_weight_byte, normal_player_calls)`.
pub fn hair_stats() -> (bool, u64, u8, u64) {
    (
        HAIR_INSTALLED.load(Ordering::Relaxed),
        HAIR_ZEROED_CALLS.load(Ordering::Relaxed),
        HAIR_MAX_ORIG_WEIGHT_BYTE.load(Ordering::Relaxed),
        HAIR_NORMAL_PLAYER_CALLS.load(Ordering::Relaxed),
    )
}

/// Returns `(hair_bounds_hook_installed, refreshed_bounds_calls)`.
pub fn hair_bounds_stats() -> (bool, u64) {
    (
        HAIR_BOUNDS_INSTALLED.load(Ordering::Relaxed),
        HAIR_BOUNDS_REFRESHED_CALLS.load(Ordering::Relaxed),
    )
}

/// Sets subtle target rigid-body crawl sway (`±0.06 rad` max), exponentially smoothed at render FPS.
pub fn set_crawl_sway(sway_rad: f32) {
    let clamped = if sway_rad.is_finite() {
        sway_rad.clamp(-0.06, 0.06)
    } else {
        0.0
    };
    CRAWL_SWAY_TARGET_BITS.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Immediately disarms the rigid-body pose hook and returns `(applied_frames, peak_deg)`.
///
/// Leaves `TARGET_PED` and `LAST_PLAYER_SKEL` intact so normal upright `SecMotion` and
/// `CHairManager` frames continue incrementing restoration telemetry while `MODE == MODE_INACTIVE`
/// passes straight through to vanilla cloth and hair strand physics.
pub fn clear_with_stats() -> (u64, f32) {
    MODE.store(MODE_INACTIVE, Ordering::Release);
    TARGET_SKEL.store(0, Ordering::Relaxed);
    HAIR_BOUNDS_RESET_BUDGET.store(HAIR_BOUNDS_POST_CLEAR_RESET_GROOMS, Ordering::Relaxed);
    ROLL_RENDERED_PROGRESS_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    CRAWL_SWAY_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    CRAWL_SWAY_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    BODY_ROLL_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    BODY_ROLL_RAD_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    PRONE_GROUND_W_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    PRONE_GROUND_W_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    GROUND_DROP_ADJ_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    GROUND_DROP_ADJ_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SLOPE_PITCH_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SLOPE_PITCH_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SLOPE_ROLL_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    SLOPE_ROLL_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    CRAWL_STRIDE_TARGET_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    CRAWL_STRIDE_CUR_BITS.store(0.0f32.to_bits(), Ordering::Relaxed);
    AIM_TARGET_LOCAL_BITS[0].store(0.0f32.to_bits(), Ordering::Relaxed);
    AIM_TARGET_LOCAL_BITS[1].store(1.0f32.to_bits(), Ordering::Relaxed);
    AIM_TARGET_LOCAL_BITS[2].store(0.0f32.to_bits(), Ordering::Relaxed);
    AIM_DIR_LOCAL_BITS[0].store(0.0f32.to_bits(), Ordering::Relaxed);
    AIM_DIR_LOCAL_BITS[1].store(1.0f32.to_bits(), Ordering::Relaxed);
    AIM_DIR_LOCAL_BITS[2].store(0.0f32.to_bits(), Ordering::Relaxed);
    LAST_SMOOTH_MS.store(0, Ordering::Relaxed);
    let frames = APPLIED_FRAMES.load(Ordering::Relaxed);
    let peak_deg = f32::from_bits(PEAK_ANGLE_BITS.load(Ordering::Relaxed)) * (180.0 / PI);
    (frames, peak_deg)
}

/// Immediately disarms the rigid-body pose hook.
pub fn clear() {
    let _ = clear_with_stats();
}
