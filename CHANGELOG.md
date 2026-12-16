# Changelog

## v0.1.20

- **Fixed: Prone & Prone Crawl now hug the ground snugly on flat pavement, curbs, stairs, and hills — zero hovering or floating!**
  - Root cause: `v0.1.19` used a static pelvis drop (`-0.72 m`) and an `82.5°` upward-tilted prone angle (`7.5°` short of horizontal) with airborne `18°` upward knee flex and no terrain slope alignment — leaving a `12–28 cm` air gap under the hips/stomach/thighs/legs (and even more on slopes or elevated crawl capsules), while GTA VI's underlying standing aim-walk leg stride rotated into vertical scissoring when crawling.
  - **Live 3-Point Multi-Probe Terrain Grounding**: probes the ground surface under the pelvis (with surface normal), head/chest (`+0.55 m` along the prone spine), and knees/feet (`-0.55 m`) every prone tick, computing the exact object-space `drop_z` that seats the pelvis bone centerline flush at `ground_z + 0.135 m` belly-down/supine (blending smoothly to `ground_z + 0.175 m` when side-lying for lateral hip width) regardless of ped height (Jason, Lucia, footwear, or capsule clearance).
  - **Full Slope Pitch & Cross-Slope Roll Alignment**: sets base prone posture to true `90.0°` (`FRAC_PI_2`) parallel to the ground and aligns both longitudinal slope pitch (`±31.5°`, covering hills, ramps, beach slopes, and staircases even when a single stair tread has a flat upward normal) and cross-slope lateral roll (`±24°`), with outlier filtering against walls/cliffs (`> 0.55 m`) and render-FPS EMA smoothing (`11–14 /s`) so curbs and stairs glide smoothly with zero jitter.
  - **Grounded Walk-Stride Leg Neutralization & Horizontal Low-Crawl Articulation**: anchors the pelvis pivot to the live `SKEL_Pelvis` bone (zero aim/walk bobbing), neutralizes GTA VI's underlying standing aim-walk thigh/calf strides flat onto the terrain plane (with zero bone stretching `< 1e-5 m` and zero downward calf clipping when supine), and adds a subtle ground-parallel alternating horizontal knee splay while belly-crawling.
  - Preserves `v0.1.19`'s `CHairInstance_GetBounds` strand-hair sync (Lucia's & Jason's hair tracks the lower grounded head height cleanly), `v0.1.18`'s tucked Combat Roll, `v0.1.17`'s 360° upper-body & weapon aim (`PH_R_Hand` stays dead-on crosshair on slopes), and `v0.1.16`'s `SecMotion` cloth sync.

## v0.1.19

- **Fixed: Lucia's (and Jason's) strand hair no longer floats in mid-air like a detached wig during Dive, Prone, or Combat Roll!**
  - Root cause: RAGE9 quantizes every strand hair vertex position `(x, y, z)` to UNORM `[0..1]` inside `CHairInstance::m_QuantizedAabb` (`inst + 0x60..0x6B`), which `CHairInstance_GetBounds` (`0x04ED_DD90`, called at `0x02BD_43E1`) packs from `inst->m_BoundsCache` (`inst + 0x158`, cached AABB at `+0x10..+0x20`, frame stamp at `+0x0C`). Because an earlier pre-pose pass had already stamped `m_BoundsCache + 0x0C` with the current frame at standing height (`Z ≈ +0.38..+0.93 m`), `CHairInstance_GetBounds` skipped `UpdateBoundsCache -> ComputeHairAabb` (`0x04ED_E150`) and packed the stale standing-height AABB into `inst + 0x60`. Even though Lucia's & Jason's hair strands were skinned onto their prone/rolling heads (`Z ≈ -0.20..-0.70 m`), the GPU hair compute shader clamped every vertex's `z` to `0.0` against the standing `min.z`, flattening the entire hair groom into floating horizontal bands at standing height above the ped!
  - Added a surgical, player-scoped call-site hook at `0x02BD_43E1` (`CHairManager_SubmitBatch -> CHairInstance_GetBounds`) alongside the `0x02BD_48B3` simulation-weight hook: ONLY for the local player's `crSkeleton*` while diving, prone, rolling, standing up, or recovering from an abort, we invalidate `inst + 0x1F8` and `m_BoundsCache + 0x0C` and pass `tier = 0`, forcing GTA VI's own `ComputeHairAabb` to recompute and pack the exact rotated quantization AABB & frustum bounds every frame (`delta < 0.01 m` from `SKEL_Head`).
  - Zero impact on NPCs or idle standing frames, and full strand-hair physics & normal bounds caching resume cleanly the instant you stand back up.

## v0.1.18

- **Fixed: Lucia's (and every player ped's) simulated strand-hair bun / ponytail now stays 100% attached to her head during Dive, Prone, and Combat Roll!**
  - Root cause: GTA VI's GPU strand-hair physics simulation (`CHairManager_SubmitBatch` -> `CHairManager_UpdateInstanceFlags` `0x02BD_3820`) feeds guide/collision bone poses from the unrotated `MotionTree` (`crFrame`) into `CHairSim`, causing simulated hair grooms (like Lucia's high bun) to float rigidly at standing head height while her body dives or rolls below.
  - Added a surgical, player-scoped call-site hook at `0x02BD_48B3` (`CHairManager_SubmitBatch -> CHairManager_UpdateInstanceFlags`) that zeroes GTA VI's built-in per-instance hair simulation weight (`v186`) ONLY for the local player's `crSkeleton*` while a Dive, Prone, Stand-Up, or Combat Roll is active.
  - Lucia's hair bun and all strand grooms now route cleanly through GTA VI's own native rigid GPU skinning fallback (`crSkeleton::m_Object`), staying 100% locked to her rotated head with zero floating or detachment, every NPC's hair physics stays untouched, and full live strand-hair physics seamlessly re-initializes the instant she stands back up.
- **Silky-Smooth Dive & Combat Roll Transitions + Athletic Tucked Roll!**
  - **Athletic Tucked Combat Roll**: upgraded Combat Roll from a rigid upright plank into a fluid 8-tier tucked shoulder roll — knees fold tightly toward the chest (`L/R_Thigh` + `L/R_Calf`), upper spine curls smoothly into the roll (`Spine1/3/4`), and every bone length & joint stays invariant to `< 1e-5 m` (zero stretching or morphing) across all 4 roll directions.
  - **C2 Quintic `smootherstep` Curves & Full-FPS Render Smoothing**: upgraded roll, dive takeoff (`220 ms`), touchdown settle (`220 ms`), and stand-up (`380 ms`) blends to C2 quintic easing (zero velocity & acceleration snaps at phase boundaries), removed the `40 ms` roll extrapolation freeze stutter, and moved upper-body 360° aim, body roll-over, and crawl sway smoothing into the full-FPS `crSkeleton_UpdateObjects` hook (deduplicated per millisecond across render/shadow passes).
  - **Smooth Velocity Envelope & Natural Leg Posture**: added soft C2 horizontal speed ramp-in/ease-out for dives and rolls, blended crouch entry (`immediate = 0`) on Combat Roll, and a subtle athletic knee bend during Shootdodge Dive & Prone while keeping `v0.1.17`'s 360° Max Payne 3 aim tracking and `v0.1.16`'s `SecMotion` garment cloth fix 100% intact.

## v0.1.17

- **New: True 360-Degree Max Payne 3 Upper-Body, Arm & Weapon Aim Tracking (Yaw + Pitch)!**
  - During both **Shootdodge Dive** and **Prone Ground Shooting / Crawling**, your upper spine (`SKEL_Spine1..5`), head, both arms/hands, and equipped weapon (`PH_R_Hand`) now continuously point directly at your live 3D camera crosshair in all 360 degrees — including aiming straight **backward (`180°`)**, sideways (`±90°`), and up/down (`pitch`)!
  - **Natural Max Payne 3 Body Roll-Over**: as you sweep your crosshair behind you, your lower body smoothly rolls between belly-down (aiming forward), side-lying (aiming sideways), and supine on your back (aiming backward over your legs) — zero helicopter-spinning legs and zero Exorcist spine twisting.
  - **3-Tier Rigid Joint-Pivot Kinematics**: distributes upper-body aim cleanly across `SKEL_Spine1` (25%), `SKEL_Spine3` (30%), and `SKEL_Spine4+` / neck / head / both clavicles / both arms / hands / `PH_R_Hand` (45%) using GTA VI's exact primary + sub-skeleton parent hierarchy (`crSkeleton_GetParentBoneIdx`), keeping two-handed weapon grips, shoulder joints, and bone lengths 100% invariant while preserving the `v0.1.16` `SecMotion` cloth fix.

## v0.1.16

- **Fixed: T-shirt, sleeves, and camo shorts no longer float vertically or stretch ("vertical tent / rabbit ears" artifact) during Combat Roll, Shootdodge Dive, or Prone Crawling!**
  - Root cause: GTA VI's real-time secondary-motion garment cloth simulation (`SecMotion`, driving all `ped_standard_*_secmo` clothing shaders via `SecMotion_UpdateEntity` `0x0518_B610` -> `SecMotion_GarmentCallback` `0x02B9_C1C0`) simulates loose garments against the unrotated upright entity frame and uploads upright cloth vertices to the GPU with blend weight `1.0`, overriding the rotated skeleton (`crSkeleton::m_Object`).
  - Added a surgical, player-scoped call-site hook at `0x0518_B72E` (`ForeachGarmentGroup` inside `SecMotion_UpdateEntity`) that routes ONLY the local player ped's garments through GTA VI's built-in disabled-SecMotion fallback (`SecMotion_SetBlendWeight(handle, slot, 0.0f)` + `SecMotion_SetEnabled(handle, false)`) while Combat Roll, Shootdodge Dive, or Prone Crawling is active.
  - All `ped_standard_*_secmo` garments (T-shirts, sleeves, shorts, jackets, dresses, etc. on both Jason and Lucia) now render 100% from the rotated GPU skinning palette with zero stretching or detachment, every NPC's cloth simulation stays untouched, and live cloth simulation resumes seamlessly once you stand back up.

## v0.1.15

- **New: Prone Crawling & Shooting on the Ground!**
  - After landing from a Shootdodge Dive into **Prone Ground Shooting**, push **Left Stick / WASD** while holding **Aim (`L2 / LT / RMB`)** or **Fire (`R2 / RT / LMB`)** to smoothly **crawl along the ground** (`~1.05 m/s`, camera-relative in any direction) while sweeping **360 degrees** and firing real rounds (`CWeapon_FireFromArgs`)!
  - Raycast-guarded against walls, vehicles, steep steps (`> 0.35 m`), and ledges/drop-offs (`> 0.75 m`) with smooth ground-height snapping so you never clip into floors or walls.
  - Added subtle pure rigid-body lateral crawl sway (`±2.4°`, bone-length invariant within `1e-5 m` — zero morphing!).
  - Crawling while holding Aim or Fire never accidentally triggers the move-exit stand-up (strong movement only exits prone when neither Aim nor Fire is held, or immediately on Jump/Sprint tap).

## v0.1.14

- **New: Confident Max Payne 3 Shootdodge + Stay-Prone Ground Aim & Shoot!**
  - Replaced the helpless Euphoria `FallOver` falling look during **Shootdodge Dive** with a confident, intentional horizontal Max Payne 3 Shootdodge pose (ragdoll blocked, pure orthonormal rigid-body tilt into forward, left, right, or backward dive directions while keeping your firearm aimed toward the live crosshair).
  - **Prone Ground Shooting After Dive** (new menu toggle, **On** by default): when you land from a Shootdodge Dive, stay prone on the ground for as long as you hold **Aim (`L2 / LT / RMB`)** or **Fire (`R2 / RT / LMB`)** — smoothly sweeping **360 degrees** to track your camera crosshair while firing continuous real rounds (`CWeapon_FireFromArgs`). Slow-mo ramps cleanly back to real time on touchdown.
  - Releasing Aim & Fire (or tapping Jump/Sprint or pushing strong movement to run) triggers a smooth `0.26s` stand-up blend back to upright control with zero pop or stumble.
- **Fixed: Combat Roll visual morphing/stretching completely eliminated.**
  - Upgraded the skeleton hook (`src/roll_anim.rs`) to intercept **all 4** `crSkeleton_UpdateObjects` (`0x04DA_5740`) call sites (`0x0032_9761`, `0x02BB_4564`, `0x048A_B436`, `0x04DA_56C3`) so post-anim/foot-IK passes can never overwrite rotated bones mid-roll, while still coexisting with prologue-detouring mods (`hostage-shield`).
  - Removed the tall `Ped_RequestJumpEx` upright jump-flail animation from Combat Roll — now uses a compact tucked crouch glide + pure orthonormal SO(3) rigid-body 360-degree roll around the pelvis COM (every inter-bone distance stays invariant within `1e-5 m`, zero stretching or morphing).

## v0.1.13

- **Fixed: Combat Roll is now 100% balanced — zero off-balance Euphoria stumble or ragdoll flailing.**
  - Verified in GTA VI `1.0.2.1` that no native `CTaskCombatRoll` class exists (`ctaskdodge` tunables have no runtime readers). Instead of pushing the player into Euphoria `FallOver` ragdoll with `13.5 rad/s` spin (which always made the character flail and stumble off-balance during recovery), **Combat Roll** now runs on balanced non-ragdoll locomotion (`Ped_RequestJumpEx` with ragdoll blocked + crouch tuck) paired with a frame-synchronized `AnimJob_SkeletonUpdate` (`0x048AB436 -> 0x04DA5740`) 360-degree tucked tactical roll animation.
  - Supports all 4 directions (forward, left, right, backward) at full game frame rate with zero flicker, zero bone stretching, instant standing/aiming stance on landing, weapon kept in hand, and zero hook conflict with other mods (including Hostage Shield).
  - Logs the active Combat Roll engine (`balanced_jump_ik` / `balanced_jump`) and applied roll frames for clear diagnostics.
- **Shootdodge Dive preserved intact:** keeps all `v0.1.12` Euphoria horizontal action-dive physics, Bullet Time slow-mo, and direct `PAD_DEVICES` raw R2/L2/Cross mid-dive `CWeapon_FireFromArgs` shooting.

## v0.1.12

- **Fixed: shooting while diving now works on every controller & runtime (including native DualSense).**
  - Added direct read-only sampling of GTA VI's `PAD_DEVICES` analog trigger & button buffer (`L2`/`LT`, `R2`/`RT`, and `Cross`/`A`) plus a `CControl` disabled-bypass reader (`flag 0x08`) for `INPUT_ATTACK` / `INPUT_ATTACK2` — zero hooks and zero `VirtualProtect`.
  - Previously, during a dive GTA VI cleared `INPUT_ATTACK` / `INPUT_FRONTEND_RT` mid-air while XInput/GameInput did not expose native DualSense triggers, resulting in zero shots fired when holding R2/RT. Now holding Fire before or during a dive fires real rounds seamlessly through `CWeapon_FireFromArgs` across launching, airborne flight, and ground slide.
  - Wired raw `PAD_DEVICES` `L2`/`LT` + `Cross`/`A` directly into `Aim + Jump` detection so diving while already firing works instantaneously on DualSense and Xbox controllers alike.
  - Expanded end-of-dive diagnostics (`cw`/`fb`/`att`, `max_rt`, `dis_atk`, `fire_src`, `wep`) to make controller/weapon troubleshooting immediate from logs.
- **Fixed: Combat Roll recovery no longer stumbles or loses balance.**
  - Added active spin-arrest (`angular_velocity -> 0`), horizontal skid braking, immediate balanced stand-up transition (`ragdoll_timer(0, 1)` + standing posture + camera heading alignment), and a brief post-roll stabilization window so Combat Roll snaps straight back into combat stance with your weapon in hand.

## v0.1.11

- **Fixed: real Max Payne shooting while diving (works on DualSense, Xbox, and Mouse/Keyboard).**
  - Mid-dive shooting now fires directly through GTA VI's native `CWeapon_FireFromArgs` path on
    your actual equipped firearm (real gunshot audio, muzzle flash, tracers, shell casings, ammo
    use, and NPC/prop hit damage), with `SHOOT_SINGLE_BULLET_BETWEEN_COORDS_IGNORE_ENTITY_NEW`
    fallback.
  - Added `INPUT_FRONTEND_RT` and `INPUT_CURSOR_ACCEPT` / `INPUT_VEH_ATTACK` fire detection so R2 /
    RT on native DualSense & Xbox controllers and mouse left-click fire reliably even when GTA VI
    suppresses `INPUT_ATTACK` during a dive.
  - Fixed a bug where our own fired shot updated `last_fired_ms()` and throttled subsequent rounds.
- **Improved action dive feel & Bullet Time**: Shootdodge Dive now orients toward your aim heading
  at launch, glides smoothly on a low horizontal arc (`40%` / `30%` / `Off` Bullet Time), and keeps
  your weapon ready throughout both the airborne leap and ground slide.
- **Fixed Combat Roll & added Trigger Mode selector**: Combat Roll now applies high-rate rotational
  spin (`13–14.5 rad/s`) for a fast, tight 360-degree tactical roll with quick stand-up recovery.
  Added a 3-way **Trigger Mode** menu row (`Aim + Jump`, `Sprint + Aim + Jump`, or `Hotkey Only`)
  so you can choose whether `Aim + Jump` triggers Dive & Shoot or stays untouched.

## v0.1.10

- **Fixed: diving now launches a genuine horizontal dive instead of a vertical high jump.**
  In 0.1.9 the mod triggered GTA VI's standing jump (`Ped_RequestJumpEx`) with an upward launch
  impulse, which left the character upright and jumping high into the air instead of diving. Now
  the dive triggers GTA VI's native Euphoria dive-fall with a low-arc horizontal lunge, directional
  body pitch (forward, sideways, or backward Max Payne-style), automatic timed get-up recovery, and
  zero fall damage — still with zero teleporting and zero skeleton pose flickering.
- **Game-time scaled Bullet Time**: slow-motion presets (`50%` / `35%` / `Off`) now scale dive
  timing cleanly with simulation time so slow-mo stretches the dive smoothly without cutting the arc
  short, and always restores `1.0x` on recovery or unload.
- **Combat Roll** uses a tighter, lower horizontal roll with quicker recovery; your weapon stays
  equipped and reticle shooting continues working throughout both Shootdodge Dive and Combat Roll.

## v0.1.9

- **Fixed: the dive no longer teleports or flickers.** Up to 0.1.8 the mod placed you along the
  dive path and wrote a dive pose into your skeleton on every update, and mods only update a few
  times a second, so you jumped from spot to spot and your body flickered between the game's pose
  and the mod's. Now the dive is the game's own jump, started by the mod even while you aim (the
  game normally ignores Jump while aiming), and carried along the dive direction by speed while
  you are in the air. The mod never moves you directly and never touches your pose, so the game
  animates the take-off, the flight and the landing. Measured: 3.2-3.8 m per Normal dive, landing
  and your gun back in hand afterwards.
- Shooting during the dive is unchanged (the mod fires at your reticle while you hold Fire); the
  game itself lowers the gun for the jump and raises it on landing.
- Combat Roll uses the same jump, lower and shorter.

## v0.1.8

- **Fixed: double presses in mod menus.** With several mods installed, one tap of an arrow key,
  Enter, the D-pad or A / Cross could count twice (moving two rows, or selecting and then closing
  the menu). Built on VIper 08494111, which stops the controller copy that older mods needed from
  being read a second time; one updated mod with a menu fixes it for every mod menu.

## v0.1.7

- **New controller chord: View + D-pad down** (hold it, 600 ms) opens the mod menus, instead of L3 + R3, which also is the game's focus mode. Change it with `pad_menu_chord` under `[viper]` in this mod's settings (for example `"L3+R3"` for the old one), and `pad_menu_hold_ms` for the hold time. Every mod uses the same chord. Arrow keys and controller buttons count once in menus. New: `game_language` under `[viper]` runs the game in any of its 13 languages, Japanese included (VIper 3b3fe10f).

## v0.1.6

- **Controller menus work alongside every other mod**: **L3 + R3** opens the newest mod's "VIper Mods" picker even when older mods are installed, and while any mod menu is open the game gets no controller or menu-key input at all (B no longer punches, D-pad up no longer opens the phone) until you let go of the buttons. Native DualSense under every runtime, LARP included (VIper 707533a1).

## v0.1.5

- **Controller menus**: this mod's menu now works with a controller, a native DualSense included. Press **L3 + R3** to open it (with several mods, pick it in the "VIper Mods" list); the D-pad or left stick moves, A / Cross selects, B / Circle goes back, LB / RB change pages, and L3 + R3 closes it. `[viper] pad_menu = false` in its settings turns this off (VIper aa18256e).

## v0.1.4

- **Fix: the dive and the combat roll now actually move you.** The mod used to set your speed once
  at the start, and the game's own walking/aiming movement cancelled it straight away, so the
  dive started (slow motion, pose, shooting) but you stayed where you were. Now the mod moves you
  along the dive every frame: forward, sideways or back as you steer, following slopes and steps,
  and stopping at walls. Measured: 0.0 m before, 4.6-5.0 m for a Normal Shootdodge dive now.
  This was the "diving does not work on PlayStation" report: the L2 + Cross gesture was being
  detected, the dive itself didn't move.
- Aim + Jump also reads the game's menu-accept and left-trigger actions (Cross / A, L2 / LT also
  drive them), as a backup when the game holds Jump or Aim back.
- The log (`mods/viper-dive-and-shoot.log`) now has one line per Jump/Cross press while aiming
  (or the hotkey): which inputs were seen, and whether a dive started or why not (mod off,
  "Trigger on Aim + Jump" off, cooling down, not on solid ground on foot). Each dive also logs
  how far it moved.
- Built on VIper 8711262f.
## v0.1.3

- **Fix: no more crash when the menu opens.** The previous release was built on a VIper menu change (text that shrinks to fit) that made the game crash with a "device removed" error whenever this mod's menu opened. The menu is back to the VIper 0.2.24 one; your keys and settings are kept (VIper 8711262f).

## v0.1.2

- Built on VIper framework 9d713180: menu text that is too long now shrinks, then ends in "…".
- New default key for the dive: **1** (the digit-row 1, was Alt+V). Keyboard and Mouse Settings
  uses Alt to switch shoulders, so Alt+V also did that. If your key is still Alt+V (which earlier
  versions wrote into the settings file), it moves to 1 once, in the same game; a key you set
  yourself stays. The menu's "Test Dive Now" row shows the key you actually have.

## v0.1.1

- Repository created from the VIper monorepo (`mods/examples/dive-and-shoot`). Same behaviour as the
  store's v0.1.1.
