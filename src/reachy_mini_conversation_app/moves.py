"""Movement system driving sequential primary moves.

Design overview
- Primary moves (emotions, dances, goto, breathing) are mutually exclusive and run
  sequentially.
- There is a single control point to the robot: `ReachyMini.set_target`.
- The control loop runs near 100 Hz and is phase-aligned via a monotonic clock.
- Idle behaviour starts an infinite `BreathingMove` after a short inactivity delay
  unless listening is active.
- Dozing replaces everything with an infinite `DozeMove` (head tucked, antennas
  folded) and rejects new moves until woken. A loud noise wakes it with a
  `LazyWakeMove` (slow rise, stretch, drowsy tilt, look left and right) instead
  of the plain rise to breathing.
- With head tracking on and a face in view, a voice from off to the side turns the
  head that way (tracking paused for the turn) so the daemon's tracker re-acquires
  the speaker. With no face in view, voices are ignored.
- Face following knows its limits: a neck held well round turns the body under the
  head, and when the head stops short of the face (a joint limit) tracking pauses
  and the pose is held instead of straining, with a retry a little later. Nose-down
  the limit is the body shell, not a joint: past `TRACK_PITCH_CAP_RAD` tracking is
  paused at once and the head backed off. Full tracking waits for measured
  clearance and fresh camera frames showing the low target has cleared. The body
  follows only a settled, centred face, rests between turns and never swings
  straight back the other way.
- A lost face leaves the head where it is: before the daemon would recentre it on
  the world front (which twists the neck once the body is turned), tracking is
  re-armed and the pose held until a face shows up again. The same hold bridges
  every hand-back to the tracker (after speaking, a turn or a limit hold). Once
  nobody has been seen or heard for a while, head and body ease back to the front
  together; a face showing up stops that and tracking takes over.
- Body yaw is held between moves: only goto moves set it, other moves offset it.

Threading model
- A dedicated worker thread owns all real-time state and issues `set_target`
  commands.
- Other threads communicate via a command queue (enqueue moves, mark activity,
  toggle listening).

Units and frames
- Antennas and `body_yaw` are in radians.

Safety
- Listening freezes antennas, then blends them back on unfreeze.
- Interpolations and blends are used to avoid jumps at all times.
- `set_target` errors are rate-limited in logs.
"""

from __future__ import annotations
import math
import time
import logging
import threading
from queue import Empty, Queue
from typing import Any, Dict, Tuple, Callable
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from reachy_mini.io.protocol import DaemonState, MotorControlMode, RobotBackendStatus
from reachy_mini.motion.move import Move
from reachy_mini.reachy_mini import SLEEP_HEAD_POSE
from reachy_mini.utils.interpolation import compose_world_offset, distance_between_poses, linear_pose_interpolation
from reachy_mini_conversation_app.attention import wrap_angle
from reachy_mini_conversation_app.antenna_guard import AntennaStallGuard
from reachy_mini_conversation_app.dance_emotion_moves import GotoQueueMove, DanceQueueMove, EmotionQueueMove


logger = logging.getLogger(__name__)

# Configuration constants
CONTROL_LOOP_FREQUENCY_HZ = 60.0  # Hz - Target frequency for the movement control loop

# Turning toward a voice
TURN_DURATION_S = 1.5  # the shortest turn; bigger ones take longer
TURN_MAX_DURATION_S = 3.0
TURN_SPEED_RAD_S = math.radians(30)  # average speed of a voice turn
TURN_COOLDOWN_S = 3.0
# A voice turn that finds no face was a TV, a radio or an echo: voices from there are ignored for a while.
VOICE_FACE_SETTLE_S = 0.5  # the tracker is paused while turning, so its face state is stale until then
VOICE_FACE_WAIT_S = 3.0
QUIET_DIRECTION_S = 600.0
MAX_HEAD_YAW_RAD = math.radians(60)
MIN_TURN_RAD = math.radians(12)  # smaller offsets are left to the tracker
SAME_SPEAKER_RAD = math.radians(25)  # DoA error band: a voice this close to the tracked face is that person
CAMERA_HALF_WIDTH_TAN = 0.96  # tan(half horizontal FOV) of the Reachy Mini camera (fx 2002 px, 3840 px wide)

# Following with the body: a neck held this far round, on a centred face, for a while turns the body under the head
BODY_FOLLOW_YAW_RAD = math.radians(40)
BODY_FOLLOW_DELAY_S = 2.0
BODY_FOLLOW_DURATION_S = 2.5
BODY_FOLLOW_FACE_OFFSET = 0.25  # the head must actually be on the face (normalised image x), not swinging to it
BODY_FOLLOW_COOLDOWN_S = 10.0  # rest after a body turn
BODY_REVERSE_COOLDOWN_S = 30.0  # no turning straight back the other way
MAX_BODY_YAW_RAD = math.radians(150)  # the daemon stops the body at ±160°

# Face lost: the daemon recentres the head on the world front 2 s after the last face; act before that.
FACE_LOST_HOLD_S = 1.0
# Nobody seen or heard for this long: ease head and body back to the front, together so the neck never twists.
RECENTER_QUIET_S = 30.0
RECENTER_DURATION_S = 4.0
RECENTER_DONE_RAD = math.radians(3)
# Commands that mean someone is interacting (speech either way, a voice direction, a requested move).
INTERACTION_COMMANDS = frozenset(
    {"queue_move", "set_moving_state", "mark_activity", "set_listening", "set_speaking", "look_toward"}
)

# Limit hold: the head is already well over to one side, the face sits further out that way, and nothing moves.
# The daemon tracker settles with the face a little above centre, so an offset alone never counts as a limit.
LIMIT_PITCH_RAD = math.radians(30)
LIMIT_NECK_YAW_RAD = math.radians(50)
LIMIT_FACE_OFFSET = 0.2  # normalised image coordinates
LIMIT_STILL_RAD = math.radians(1.5)
LIMIT_STILL_S = 0.6
LIMIT_HOLD_S = 3.0
LIMIT_HOLD_MAX_S = 12.0
LIMIT_RETRY_WINDOW_S = 1.5  # stuck again this soon after a hold: hold twice as long next time
# Shell cap: nose-down, the head meets the body shell long before the daemon's IK gives up (~52° at z=0), and
# the daemon tracker aims straight at the face with nothing in between. Past this pitch, tracking is paused
# at once. Leave room for the measured pitch to differ from the commanded pose by several degrees.
TRACK_PITCH_CAP_RAD = math.radians(25)  # provisional until measured on the robot
SHELL_BACKOFF_RAD = math.radians(18)
SHELL_CLEAR_RAD = math.radians(22)
# Zero pauses detection too. A small blend keeps new observations coming without giving the tracker the head.
SHELL_OBSERVE_WEIGHT = 0.001
# The daemon adds 15° of nose-down trim. Wait for the face to be well above the image centre.
SHELL_CLEAR_FACE_Y = -0.5
SHELL_CLEAR_S = 0.5
SHELL_MAX_FRAME_GAP_S = 2.0  # The SDK publishes face status at 1 Hz, independently of the control loop.
# Doze antennas: the SDK's sleep pose folds them to ±3.05 rad, right on the mechanical stop, and holding there
# overloaded the left antenna motor on 2026-11-05 (torque cut, error latched until a power cycle). Stop short.
DOZE_ANTENNAS_RAD = 2.9
DOZE_ANTENNAS_JOINT_POSITIONS = (-DOZE_ANTENNAS_RAD, DOZE_ANTENNAS_RAD)
# The SDK daemon's is_at_sleep_pose() radius, in millimetres plus degrees.
SLEEP_POSE_TOLERANCE = 10.0
STATUS_MAX_AGE_S = 3.0
WAKE_RISE_S = 2.0
# Antennas placed on request (the set_antennas tool) are held there, through breathing and head moves, until
# released or until the robot dozes off. Each change eases over this long by default.
ANTENNA_HOLD_BLEND_S = 1.2

# Type definitions
FullBodyPose = Tuple[NDArray[np.float32], Tuple[float, float], float]  # (head_pose_4x4, antennas, body_yaw)


class BreathingMove(Move):  # type: ignore
    """Breathing move with interpolation to neutral and then continuous breathing patterns."""

    def __init__(
        self,
        interpolation_start_pose: NDArray[np.float32],
        interpolation_start_antennas: Tuple[float, float],
        interpolation_duration: float = 1.0,
    ):
        """Initialize breathing move.

        Args:
            interpolation_start_pose: 4x4 matrix of current head pose to interpolate from
            interpolation_start_antennas: Current antenna positions to interpolate from
            interpolation_duration: Duration of interpolation to neutral (seconds)

        """
        self.interpolation_start_pose = interpolation_start_pose
        self.interpolation_start_antennas = np.array(interpolation_start_antennas)
        self.interpolation_duration = interpolation_duration

        # Neutral positions for breathing base
        self.neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        self.neutral_antennas = np.array([-0.1745, 0.1745])  # ~10° offset to reduce shaking

        # Breathing parameters: kept minimal so the robot stays calm when nobody interacts with it.
        self.breathing_z_amplitude = 0.002  # 2mm, barely visible head breathing
        self.breathing_frequency = 0.1  # Hz (6 breaths per minute)
        # Must stay below the 10° neutral offset so the antennas never cross vertical.
        self.antenna_sway_amplitude = np.deg2rad(3)  # 3 degrees around the neutral offset
        self.antenna_frequency = 0.2  # Hz (one slow sway every 5 seconds)

    @property
    def duration(self) -> float:
        """Duration property required by official Move interface."""
        return float("inf")  # Continuous breathing (never ends naturally)

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate breathing move at time t."""
        if t < self.interpolation_duration:
            # Phase 1: Interpolate to neutral base position
            interpolation_t = t / self.interpolation_duration

            # Interpolate head pose
            head_pose = linear_pose_interpolation(
                self.interpolation_start_pose,
                self.neutral_head_pose,
                interpolation_t,
            )

            # Interpolate antennas
            antennas_interp = (
                1 - interpolation_t
            ) * self.interpolation_start_antennas + interpolation_t * self.neutral_antennas
            antennas = antennas_interp.astype(np.float64)

        else:
            # Phase 2: Breathing patterns from neutral base
            breathing_time = t - self.interpolation_duration

            # Gentle z-axis breathing
            z_offset = self.breathing_z_amplitude * np.sin(2 * np.pi * self.breathing_frequency * breathing_time)
            head_pose = create_head_pose(x=0, y=0, z=z_offset, roll=0, pitch=0, yaw=0, degrees=True, mm=False)

            # Antenna sway (opposite directions) around the neutral offset, so phase 2 starts exactly
            # where phase 1 ended instead of jumping back to vertical.
            antenna_sway = self.antenna_sway_amplitude * np.sin(2 * np.pi * self.antenna_frequency * breathing_time)
            antennas = (self.neutral_antennas + np.array([antenna_sway, -antenna_sway])).astype(np.float64)

        # Return in official Move interface format: (head_pose, antennas_array, body_yaw)
        return (head_pose, antennas, 0.0)


class DozeMove(Move):  # type: ignore
    """Tuck the head and fold the antennas into the sleep pose, then hold perfectly still."""

    def __init__(
        self,
        start_pose: NDArray[np.float32],
        start_antennas: Tuple[float, float],
        transition_duration: float = 3.0,
    ):
        """Initialize the doze move from the currently commanded pose."""
        self.start_pose = start_pose
        self.start_antennas = np.array(start_antennas, dtype=np.float64)
        self.transition_duration = transition_duration
        self.sleep_pose = np.array(SLEEP_HEAD_POSE, dtype=np.float64)
        self.sleep_antennas = np.array(DOZE_ANTENNAS_JOINT_POSITIONS, dtype=np.float64)

    @property
    def duration(self) -> float:
        """Never ends on its own; waking replaces it."""
        return float("inf")

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Ease into the sleep pose, then hold it."""
        if t >= self.transition_duration:
            return (self.sleep_pose.copy(), self.sleep_antennas.copy(), 0.0)
        # Cosine easing: starts and ends slowly, like settling down to sleep.
        s = 0.5 - 0.5 * np.cos(np.pi * max(0.0, t) / self.transition_duration)
        head_pose = linear_pose_interpolation(self.start_pose, self.sleep_pose, s)
        antennas = (1 - s) * self.start_antennas + s * self.sleep_antennas
        return (head_pose, antennas.astype(np.float64), 0.0)


# (seconds from start, roll°, pitch°, yaw°, z in m, (left, right) antennas in rad); pitch > 0 looks down.
LAZY_WAKE_KEYFRAMES: Tuple[Tuple[float, float, float, float, float, Tuple[float, float]], ...] = (
    (4.0, 0.0, 14.0, 0.0, -0.015, (-0.9, 0.9)),  # slowly lift the head, still drowsy, antennas half up
    (5.2, 0.0, 6.0, 0.0, -0.005, (-0.35, 0.35)),  # stretch: antennas up
    (6.4, 9.0, 8.0, 0.0, -0.005, (-0.6, 0.25)),  # drowsy head tilt, one antenna droops
    (7.4, 0.0, 0.0, 0.0, 0.0, (-0.1745, 0.1745)),  # straighten up
    (9.0, 0.0, -2.0, 32.0, 0.0, (-0.1745, 0.1745)),  # look to the left for someone
    (10.2, 0.0, -2.0, 32.0, 0.0, (-0.2, 0.25)),  # linger
    (12.6, 0.0, -2.0, -32.0, 0.0, (-0.25, 0.2)),  # look to the right
    (13.8, 0.0, -2.0, -32.0, 0.0, (-0.1745, 0.1745)),  # linger
    (15.4, 0.0, 0.0, 0.0, 0.0, (-0.1745, 0.1745)),  # back to the middle
)


class LazyWakeMove(Move):  # type: ignore
    """Wake up slowly from the doze pose like a sleepy child, then look around for whoever made the noise."""

    def __init__(self, start_pose: NDArray[np.float32], start_antennas: Tuple[float, float]):
        """Start from the currently commanded (doze) pose."""
        self.keyframes: list[tuple[float, NDArray[np.float64], NDArray[np.float64]]] = [
            (0.0, np.array(start_pose, dtype=np.float64), np.array(start_antennas, dtype=np.float64))
        ]
        for at, roll, pitch, yaw, z, antennas in LAZY_WAKE_KEYFRAMES:
            pose = create_head_pose(x=0, y=0, z=z, roll=roll, pitch=pitch, yaw=yaw, degrees=True, mm=False)
            self.keyframes.append((at, np.array(pose, dtype=np.float64), np.array(antennas, dtype=np.float64)))

    @property
    def duration(self) -> float:
        """Total length of the wake-up."""
        return float(self.keyframes[-1][0])

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Ease between keyframes with a cosine curve so every motion starts and ends gently."""
        t = max(0.0, t)
        for (t0, pose0, ant0), (t1, pose1, ant1) in zip(self.keyframes, self.keyframes[1:]):
            if t <= t1:
                s = 0.5 - 0.5 * np.cos(np.pi * (t - t0) / (t1 - t0))
                head = linear_pose_interpolation(pose0, pose1, s)
                return (head, ((1 - s) * ant0 + s * ant1).astype(np.float64), 0.0)
        _, pose, antennas = self.keyframes[-1]
        return (pose.copy(), antennas.copy(), 0.0)


def head_yaw(pose: NDArray[np.float64]) -> float:
    """Yaw of a head pose in the world frame (positive = left)."""
    return math.atan2(pose[1, 0], pose[0, 0])


def head_pitch(pose: NDArray[np.float64]) -> float:
    """Pitch of a head pose in the world frame (positive = nose down)."""
    return -math.asin(max(-1.0, min(1.0, float(pose[2, 0]))))


def rotation_between(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Angle in radians between the orientations of two poses."""
    cos = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, float(cos))))


def clone_full_body_pose(pose: FullBodyPose) -> FullBodyPose:
    """Create a deep copy of a full body pose tuple."""
    head, antennas, body_yaw = pose
    return (head.copy(), (float(antennas[0]), float(antennas[1])), float(body_yaw))


@dataclass
class _ShellHold:
    """Require consecutive fresh observations after backing away from the shell."""

    observing: bool = False
    warned: bool = False
    last_frame: float | None = None
    clear_since: float | None = None
    detected: bool = False

    def cleared(self, ts: float | None, detected: bool, y: float | None) -> bool:
        # Camera timestamps come from the daemon's clock. Never count repeated reads of a cached frame.
        if ts is None or not math.isfinite(ts):
            self.clear_since = None
            return False
        if self.last_frame is not None and ts <= self.last_frame:
            return False
        if self.last_frame is None or ts - self.last_frame > SHELL_MAX_FRAME_GAP_S or detected != self.detected:
            self.clear_since = None
        self.last_frame, self.detected = ts, detected
        if detected and (y is None or not math.isfinite(y) or y > SHELL_CLEAR_FACE_Y):
            self.clear_since = None
            return False
        if self.clear_since is None:
            self.clear_since = ts
        return ts - self.clear_since >= (SHELL_CLEAR_S if detected else FACE_LOST_HOLD_S)


@dataclass
class MovementState:
    """State tracking for the movement system."""

    # Primary move state
    current_move: Move | None = None
    move_start_time: float | None = None
    last_activity_time: float = 0.0

    # Status flags
    last_primary_pose: FullBodyPose | None = None

    def update_activity(self) -> None:
        """Update the last activity time."""
        self.last_activity_time = time.monotonic()


@dataclass
class LoopFrequencyStats:
    """Track rolling loop frequency statistics."""

    mean: float = 0.0
    m2: float = 0.0
    min_freq: float = float("inf")
    count: int = 0
    last_freq: float = 0.0
    potential_freq: float = 0.0

    def reset(self) -> None:
        """Reset accumulators while keeping the last potential frequency."""
        self.mean = 0.0
        self.m2 = 0.0
        self.min_freq = float("inf")
        self.count = 0


class MovementManager:
    """Coordinate sequential moves and robot output at 100 Hz.

    Responsibilities:
    - Own a real-time loop that samples the current primary move (if any) and calls
      `set_target` exactly once per tick.
    - Start an idle `BreathingMove` after `idle_inactivity_delay` when not
      listening and no moves are queued.
    - Expose thread-safe APIs so other threads can enqueue moves or mark activity
      without touching internal state.

    Timing:
    - All elapsed-time calculations rely on `time.monotonic()` through `self._now`
      to avoid wall-clock jumps.
    - The loop attempts 100 Hz

    Concurrency:
    - External threads communicate via `_command_queue` messages.
    """

    # Told whenever listening toggles, so speaker attention samples DoA only while the user talks.
    on_listening: Callable[[bool], None] | None = None

    def __init__(
        self,
        current_robot: ReachyMini,
        antenna_guard: bool = True,
    ):
        """Initialize movement manager; ``antenna_guard`` yields a blocked antenna before its motor overloads."""
        self.current_robot = current_robot
        self._head_tracking = False
        self._antenna_guards: tuple[AntennaStallGuard, AntennaStallGuard] | None = (
            (AntennaStallGuard("left"), AntennaStallGuard("right")) if antenna_guard else None
        )

        # Single timing source for durations
        self._now = time.monotonic

        # Movement state
        self.state = MovementState()
        self.state.last_activity_time = self._now()
        neutral_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        self.state.last_primary_pose = (neutral_pose, (0.0, 0.0), 0.0)

        # Move queue (primary moves)
        self.move_queue: deque[Move] = deque()

        # Configuration
        self.idle_inactivity_delay = 0.3  # seconds
        self.target_frequency = CONTROL_LOOP_FREQUENCY_HZ
        self.target_period = 1.0 / self.target_frequency

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_listening = False
        # Speaking pauses tracking; the captured look-at pose anchors queued moves.
        self._is_speaking = False
        self._track_anchor: NDArray[np.float64] | None = None
        self._last_commanded_pose: FullBodyPose = clone_full_body_pose(self.state.last_primary_pose)
        self._listening_antennas: Tuple[float, float] = self._last_commanded_pose[1]
        self._antenna_unfreeze_blend = 1.0
        self._antenna_blend_duration = 0.4  # seconds to blend back after listening
        self._last_listening_blend_time = self._now()
        self._breathing_active = False  # true when breathing move is running or queued
        self._dozing = False  # true while holding the doze pose; new moves are rejected
        self._requested_dozing = False  # what the conversation last asked for, restored after a thermal hold
        self._thermal_hold = False
        self._parked = False
        self._can_enable_on_wake = False
        self._resume_pose: FullBodyPose | None = None
        self._wake_lock = threading.Lock()
        self._thermal_stop = threading.Event()
        self._turn_until: float | None = None  # end of a turn toward a voice; tracking resumes then
        self._last_turn_time = -TURN_COOLDOWN_S
        self._voice_check: tuple[float, float] | None = None  # (turn end, world yaw of the voice) awaiting a face
        self._quiet_directions: list[tuple[float, float]] = []  # (world yaw, ignored until) of faceless voices
        self._held_body_yaw = 0.0  # body yaw between goto moves, so breathing doesn't undo a body turn
        # Antennas held on request: (from, to, blend start, blend duration); None when breathing owns them.
        self._antenna_hold: tuple[Tuple[float, float], Tuple[float, float], float, float] | None = None
        self._antenna_hold_paused = False  # an expressive move (emotion, dance, wake-up) has the antennas for now
        self._body_turn_until: float | None = None
        self._neck_twisted_since: float | None = None
        self._last_body_turn: tuple[float, float] | None = None  # (time, direction sign) of the last body turn
        # Pose held while the tracker has no face, so the head stays put instead of recentring on the world front.
        self._watch_anchor: NDArray[np.float64] | None = None
        self._face_seen_at: float | None = None
        # Quiet-time recentring: last face sighting, last interaction, and the recentre in progress.
        self._last_face_at = self._now()
        self._last_interaction = self._now()
        self._recentred = False
        self._recenter_until: float | None = None
        # Head pose held, and since when, while the tracked face sits off-centre: no motion means a limit.
        self._still_since: tuple[float, NDArray[np.float64]] | None = None
        self._limit_anchor: NDArray[np.float64] | None = None  # pose held while tracking is paused at a limit
        self._limit_hold_until: float | None = None
        self._shell_hold: _ShellHold | None = None
        self._limit_hold_s = LIMIT_HOLD_S
        self._limit_retry_until: float | None = None
        self._listening_debounce_s = 0.15
        self._last_listening_toggle_time = self._now()
        self._last_set_target_err = 0.0
        self._set_target_err_interval = 1.0  # seconds between error logs
        self._set_target_err_suppressed = 0

        # Cross-thread signalling
        self._command_queue: "Queue[Tuple[str, Any]]" = Queue()

        self._shared_state_lock = threading.Lock()
        self._shared_last_activity_time = self.state.last_activity_time
        self._shared_is_listening = self._is_listening
        self._status_lock = threading.Lock()
        self._freq_stats = LoopFrequencyStats()
        self._freq_snapshot = LoopFrequencyStats()

    def queue_move(self, move: Move) -> None:
        """Queue a primary move to run after the currently executing one.

        Thread-safe: the move is enqueued via the worker command queue so the
        control loop remains the sole mutator of movement state.
        """
        self._command_queue.put(("queue_move", move))

    def clear_move_queue(self) -> None:
        """Stop the active move and discard any queued primary moves.

        Thread-safe: executed by the worker thread via the command queue.
        """
        self._command_queue.put(("clear_queue", None))

    def set_moving_state(self, duration: float) -> None:
        """Mark the robot as actively moving for the provided duration.

        Legacy hook used by goto helpers to keep inactivity and breathing logic
        aware of manual motions. Thread-safe via the command queue.
        """
        self._command_queue.put(("set_moving_state", duration))

    def is_idle(self) -> bool:
        """Return True when the robot has been inactive longer than the idle delay."""
        with self._shared_state_lock:
            last_activity = self._shared_last_activity_time
            listening = self._shared_is_listening

        if listening:
            return False

        return self._now() - last_activity >= self.idle_inactivity_delay

    def set_listening(self, listening: bool) -> None:
        """Enable or disable listening mode without touching shared state directly.

        While listening:
        - Antenna positions are frozen at the last commanded values.
        - Blending is reset so that upon unfreezing the antennas return smoothly.
        - Idle breathing is suppressed.

        Thread-safe: the change is posted to the worker command queue.
        """
        with self._shared_state_lock:
            if self._shared_is_listening == listening:
                return
        self._command_queue.put(("set_listening", listening))
        if self.on_listening is not None:
            self.on_listening(listening)

    def set_head_tracking(self, enabled: bool) -> None:
        """Start or stop following the user's face; thread-safe via the command queue."""
        self._command_queue.put(("set_head_tracking", enabled))

    def look_toward(self, yaw: float) -> None:
        """Turn toward a voice ``yaw`` radians off the head (positive = left) unless the tracked face is there.

        Thread-safe: posted to the worker command queue.
        """
        self._command_queue.put(("look_toward", float(yaw)))

    def set_dozing(self, dozing: bool) -> None:
        """Tuck into the doze pose and hold still, or wake back up to breathing.

        Thread-safe: posted to the worker command queue.
        """
        self._command_queue.put(("set_dozing", dozing))

    def wake_lazily(self) -> None:
        """Leave the doze pose with the slow, sleepy wake-up and a look around (thread-safe)."""
        self._command_queue.put(("lazy_wake", None))

    def set_thermal_hold(self, hold: bool) -> None:
        """Rest in the doze pose while motors are hot, ignoring wake-ups until released (thread-safe)."""
        if hold:
            self._thermal_stop.set()
            self._can_enable_on_wake = False
        self._command_queue.put(("thermal_hold", hold))

    def set_antennas(self, antennas: Tuple[float, float], duration: float = ANTENNA_HOLD_BLEND_S) -> None:
        """Ease the antennas to ``antennas`` (radians, left then right) and hold them there.

        The hold outlives breathing and head or body moves; emotions and dances borrow the antennas and hand
        them back; dozing drops the hold. Ignored while dozing. Thread-safe: posted to the worker command queue.
        """
        self._command_queue.put(("set_antennas", (float(antennas[0]), float(antennas[1]), float(duration))))

    def release_antennas(self) -> None:
        """Give the antennas back to breathing (thread-safe)."""
        self._command_queue.put(("release_antennas", None))

    def set_speaking(self, speaking: bool) -> None:
        """Pause head tracking while the assistant speaks, resume it afterwards.

        On speaking, the current look-at pose is captured as an anchor so queued
        moves stay on the user; when speaking stops the head is handed back to
        daemon tracking. Thread-safe: posted to the worker command queue.
        """
        self._command_queue.put(("set_speaking", speaking))

    def _poll_signals(self, current_time: float) -> None:
        """Apply queued commands."""
        while True:
            try:
                command, payload = self._command_queue.get_nowait()
            except Empty:
                break
            self._handle_command(command, payload, current_time)

    def _handle_command(self, command: str, payload: Any, current_time: float) -> None:
        """Handle a single cross-thread command."""
        if command in INTERACTION_COMMANDS:
            self._last_interaction = current_time
            self._recentred = False
        if command == "queue_move":
            if self._dozing:
                logger.debug("Dozing; ignored queued move %s", type(payload).__name__)
                return
            if isinstance(payload, Move):
                self.move_queue.append(payload)
                self.state.update_activity()
                duration = getattr(payload, "duration", None)
                if duration is not None:
                    try:
                        duration_str = f"{float(duration):.2f}"
                    except (TypeError, ValueError):
                        duration_str = str(duration)
                else:
                    duration_str = "?"
                logger.debug(
                    "Queued move with duration %ss, queue size: %s",
                    duration_str,
                    len(self.move_queue),
                )
            else:
                logger.warning("Ignored queue_move command with invalid payload: %s", payload)
        elif command == "clear_queue":
            self.move_queue.clear()
            if self._dozing:
                return  # keep holding the doze pose
            self.state.current_move = None
            self.state.move_start_time = None
            self._breathing_active = False
            logger.info("Cleared move queue and stopped current move")
        elif command == "set_moving_state":
            try:
                duration = float(payload)
            except (TypeError, ValueError):
                logger.warning("Invalid moving state duration: %s", payload)
                return
            self.state.update_activity()
        elif command == "mark_activity":
            self.state.update_activity()
        elif command == "set_listening":
            desired_state = bool(payload)
            now = self._now()
            if now - self._last_listening_toggle_time < self._listening_debounce_s:
                return
            self._last_listening_toggle_time = now

            if self._is_listening == desired_state:
                return

            self._is_listening = desired_state
            self._last_listening_blend_time = now
            if desired_state:
                # Freeze: snapshot current commanded antennas and reset blend
                self._listening_antennas = (
                    float(self._last_commanded_pose[1][0]),
                    float(self._last_commanded_pose[1][1]),
                )
                self._antenna_unfreeze_blend = 0.0
            else:
                # Unfreeze: restart blending from frozen pose
                self._antenna_unfreeze_blend = 0.0
            self.state.update_activity()
        elif command == "set_head_tracking":
            enabled = bool(payload)
            if self._head_tracking == enabled:
                return
            self._head_tracking = enabled
            self._track_anchor = None
            self._turn_until = None
            self._reset_follow_state()
            # set_speaking is gated off while disabled, so its state would go stale across a toggle.
            self._is_speaking = False
            if self._dozing:
                return  # applied on wake
            try:
                if enabled:
                    self.current_robot.start_head_tracking(weight=1.0)
                else:
                    self.current_robot.stop_head_tracking()
            except Exception as e:
                logger.warning("Head-tracking toggle failed: %s", e)
        elif command == "set_dozing":
            self._requested_dozing = bool(payload)
            if not self._thermal_hold:
                self._set_dozing(self._requested_dozing, current_time)
        elif command == "lazy_wake":
            self._requested_dozing = False
            if not self._thermal_hold:
                self._set_dozing(False, current_time, lazy=True)
        elif command == "thermal_hold":
            self._thermal_hold = bool(payload)
            if not self._thermal_hold:
                self._thermal_stop.clear()
            self._set_dozing(self._thermal_hold or self._requested_dozing, current_time)
        elif command == "look_toward":
            self._look_toward(float(payload), current_time)
        elif command == "set_antennas":
            if self._dozing:
                logger.info("Dozing; ignored set_antennas")
                return
            left, right, duration = payload
            start = (float(self._last_commanded_pose[1][0]), float(self._last_commanded_pose[1][1]))
            self._antenna_hold = (start, (left, right), current_time, max(0.0, duration))
            self._antenna_hold_paused = False
            self.state.update_activity()
            logger.info("Holding the antennas at %.0f° / %.0f°", math.degrees(left), math.degrees(right))
        elif command == "release_antennas":
            if self._antenna_hold is not None:
                self._antenna_hold = None
                logger.info("Antennas released to breathing")
        elif command == "set_speaking":
            if not self._head_tracking or self._dozing:
                return
            if self._turn_until is not None and isinstance(self.state.current_move, BreathingMove):
                return  # let the rise from the parked pose finish before enabling tracking
            speaking = bool(payload)
            if self._is_speaking == speaking:
                return
            self._is_speaking = speaking
            if self._shell_hold is not None:
                return  # do not replace the retreat pose or resume the tracker on speech end
            try:
                if speaking and self.current_robot.get_tracked_face(wait=False).detected:
                    # Pause only once a face is locked, else speech blocks acquisition.
                    self._track_anchor = self.current_robot.get_current_head_pose()
                    self.current_robot.start_head_tracking(weight=0.0)
                elif not speaking:
                    anchor = self._track_anchor
                    self._track_anchor = None
                    self._reset_follow_state()
                    # The daemon applies tracking only from its next face sighting; hold still until then.
                    self._watch_anchor = anchor
                    self.current_robot.start_head_tracking(weight=1.0)
            except Exception as e:
                logger.warning("Head-tracking speaking handoff failed: %s", e)
        else:
            logger.warning("Unknown command received by MovementManager: %s", command)

    def _look_toward(self, yaw: float, current_time: float) -> None:
        """Turn toward a voice away from the tracked face; with no face in view, stay put (worker thread only)."""
        if (
            not self._head_tracking
            or self._dozing
            or self._is_speaking
            or self._turn_until is not None
            or self._shell_hold is not None
        ):
            return
        if current_time - self._last_turn_time < TURN_COOLDOWN_S:
            return
        try:
            face = self.current_robot.get_tracked_face(wait=False)
            head_pose = self.current_robot.get_current_head_pose()
            body_yaw = self._present_body_yaw()
        except Exception as e:
            logger.warning("Cannot turn toward the voice, robot state unavailable: %s", e)
            return
        if not face.detected or face.x is None:
            return  # sound with nobody in view is mostly TV, echoes or talk elsewhere; don't swing round for it
        # Image x grows to the right, yaw to the left.
        face_yaw = -math.atan(float(face.x) * CAMERA_HALF_WIDTH_TAN)
        if abs(wrap_angle(yaw - face_yaw)) <= SAME_SPEAKER_RAD:
            return
        voice_yaw = wrap_angle(head_yaw(head_pose) + yaw)
        self._quiet_directions = [(d, until) for d, until in self._quiet_directions if until > current_time]
        if any(abs(wrap_angle(voice_yaw - d)) <= SAME_SPEAKER_RAD for d, _ in self._quiet_directions):
            return
        neck_yaw = wrap_angle(head_yaw(head_pose) - body_yaw)
        target_neck_yaw = max(-MAX_HEAD_YAW_RAD, min(MAX_HEAD_YAW_RAD, neck_yaw + yaw))
        if abs(target_neck_yaw - neck_yaw) < MIN_TURN_RAD:
            return
        target_yaw = body_yaw + target_neck_yaw
        duration = min(TURN_MAX_DURATION_S, max(TURN_DURATION_S, abs(target_neck_yaw - neck_yaw) / TURN_SPEED_RAD_S))
        try:
            # Weight 0 pauses detection but keeps the tracker's face association, so on resume it picks
            # the face nearest where the last one was: the centre, where the speaker now is.
            self.current_robot.start_head_tracking(weight=0.0)
        except Exception as e:
            logger.warning("Could not pause head tracking to turn toward the voice: %s", e)
            return
        self._reset_follow_state()
        antennas = self._last_commanded_pose[1]
        self.move_queue.clear()
        self.state.current_move = GotoQueueMove(
            target_head_pose=create_head_pose(0, 0, 0, 0, 0, target_yaw, degrees=False),
            start_head_pose=head_pose,
            target_antennas=antennas,
            start_antennas=antennas,
            target_body_yaw=body_yaw,
            start_body_yaw=body_yaw,
            duration=duration,
            ease=True,
        )
        self.state.move_start_time = current_time
        self.state.update_activity()
        self._breathing_active = False
        self._track_anchor = None
        self._turn_until = current_time + duration
        self._voice_check = (self._turn_until, voice_yaw)
        self._last_turn_time = current_time
        logger.info(
            "Voice %.0f° off the head, away from the tracked face; turning to yaw %.0f°",
            math.degrees(yaw),
            math.degrees(target_yaw),
        )

    def _present_body_yaw(self) -> float:
        return float(self.current_robot.get_current_joint_positions()[0][0])

    def _tracking_live(self) -> bool:
        """Whether the daemon tracker owns the head right now (worker thread only)."""
        return (
            self._head_tracking
            and not self._dozing
            and not self._is_speaking
            and self._turn_until is None
            and self._limit_hold_until is None
        )

    def _reset_follow_state(self) -> None:
        """Forget body-follow and limit-hold progress; callers decide whether tracking (re)starts."""
        self._body_turn_until = None
        self._neck_twisted_since = None
        self._still_since = None
        self._limit_anchor = None
        self._limit_hold_until = None
        self._shell_hold = None
        self._limit_hold_s = LIMIT_HOLD_S
        self._limit_retry_until = None
        self._watch_anchor = None
        self._face_seen_at = None

    def _watch_for_face(self, current_time: float) -> None:
        """Hold the head where it is while the tracker has no face, instead of letting it recentre."""
        if not self._tracking_live():
            self._face_seen_at = None
            return
        try:
            face = self.current_robot.get_tracked_face(wait=False)
        except Exception as e:
            logger.warning("Cannot check for a tracked face, robot state unavailable: %s", e)
            return
        if face.detected:
            self._face_seen_at = current_time
            self._last_face_at = current_time
            self._recentred = False
            self._watch_anchor = None  # the tracker has the head again
            if self._recenter_until is not None:
                self._recenter_until = None
                if isinstance(self.state.current_move, GotoQueueMove):
                    self.state.current_move = None  # stop where we are; the tracker eases on from here
                    self.state.move_start_time = None
                logger.info("Face found while recentring; following it instead")
            return
        if self._face_seen_at is None or current_time - self._face_seen_at < FACE_LOST_HOLD_S:
            self._recenter_when_quiet(current_time)
            return
        self._face_seen_at = None
        try:
            head_pose = self.current_robot.get_current_head_pose()
            # Re-arming clears the daemon's last sighting, so its 2 s recentre never fires; until the next
            # sighting it applies no tracking at all and the head holds the pose commanded here.
            self.current_robot.start_head_tracking(weight=0.0)
            self.current_robot.start_head_tracking(weight=1.0)
        except Exception as e:
            logger.warning("Could not hold the head after losing the face: %s", e)
            return
        self._watch_anchor = head_pose
        logger.info("Face lost for %.1fs; holding the head where it is", FACE_LOST_HOLD_S)

    def _recenter_when_quiet(self, current_time: float) -> None:
        """Ease head and body back to the front once nobody has been seen or heard for a while."""
        if self._recenter_until is not None:
            if current_time >= self._recenter_until:
                self._recenter_until = None
            return
        if self._recentred:
            return
        quiet_for = current_time - max(self._last_face_at, self._last_interaction)
        if quiet_for < RECENTER_QUIET_S:
            return
        move = self.state.current_move
        if (move is not None and not isinstance(move, BreathingMove)) or self.move_queue or self._is_listening:
            return
        try:
            head_pose = self.current_robot.get_current_head_pose()
            body_yaw = self._present_body_yaw()
        except Exception as e:
            logger.warning("Cannot recentre, robot state unavailable: %s", e)
            return
        self._recentred = True
        home = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        if rotation_between(head_pose, home) < RECENTER_DONE_RAD and abs(body_yaw) < RECENTER_DONE_RAD:
            return
        antennas = self._last_commanded_pose[1]
        self.state.current_move = GotoQueueMove(
            target_head_pose=home,
            start_head_pose=head_pose,
            target_antennas=antennas,
            start_antennas=antennas,
            target_body_yaw=0.0,
            start_body_yaw=body_yaw,
            duration=RECENTER_DURATION_S,
            ease=True,
        )
        self.state.move_start_time = current_time
        self._breathing_active = False
        self._watch_anchor = None  # breathing afterwards rests on the front, where the head now is
        self._recenter_until = current_time + RECENTER_DURATION_S
        logger.info(
            "Nobody seen or heard for %.0fs; easing head and body back to the front (body from %.0f°)",
            quiet_for,
            math.degrees(body_yaw),
        )

    def _follow_with_body(self, current_time: float) -> None:
        """Turn the body under the head once the neck has been held well round toward the tracked face."""
        if self._body_turn_until is not None:
            if current_time >= self._body_turn_until:
                self._body_turn_until = None
            return
        if not self._tracking_live():
            self._neck_twisted_since = None
            return
        try:
            face = self.current_robot.get_tracked_face(wait=False)
            head_pose = self.current_robot.get_current_head_pose()
            body_yaw = self._present_body_yaw()
        except Exception as e:
            logger.warning("Cannot follow with the body, robot state unavailable: %s", e)
            return
        neck_yaw = wrap_angle(head_yaw(head_pose) - body_yaw)
        # Every tick of the wait needs the head round and settled on the face: a flicker or a swing resets it.
        on_face = face.detected and face.x is not None and abs(face.x) <= BODY_FOLLOW_FACE_OFFSET
        if not on_face or abs(neck_yaw) < BODY_FOLLOW_YAW_RAD:
            self._neck_twisted_since = None
            return
        if self._last_body_turn is not None:
            turned_at, direction = self._last_body_turn
            if current_time - turned_at < BODY_FOLLOW_COOLDOWN_S:
                return
            if direction * neck_yaw < 0 and current_time - turned_at < BODY_REVERSE_COOLDOWN_S:
                return
        if self._neck_twisted_since is None:
            self._neck_twisted_since = current_time
            return
        if current_time - self._neck_twisted_since < BODY_FOLLOW_DELAY_S:
            return
        self._neck_twisted_since = None
        target_body_yaw = max(-MAX_BODY_YAW_RAD, min(MAX_BODY_YAW_RAD, body_yaw + neck_yaw))
        if abs(target_body_yaw - body_yaw) < MIN_TURN_RAD:
            return  # the body is at its own limit
        # Tracking keeps the head on the face in the world frame while the body swings round beneath it.
        antennas = self._last_commanded_pose[1]
        self.move_queue.clear()
        self.state.current_move = GotoQueueMove(
            target_head_pose=head_pose,
            start_head_pose=head_pose,
            target_antennas=antennas,
            start_antennas=antennas,
            target_body_yaw=target_body_yaw,
            start_body_yaw=body_yaw,
            duration=BODY_FOLLOW_DURATION_S,
            ease=True,
        )
        self.state.move_start_time = current_time
        self.state.update_activity()
        self._breathing_active = False
        self._body_turn_until = current_time + BODY_FOLLOW_DURATION_S
        self._last_body_turn = (current_time, math.copysign(1.0, target_body_yaw - body_yaw))
        logger.info(
            "Neck %.0f° round for %.1fs; turning the body to %.0f°",
            math.degrees(neck_yaw),
            BODY_FOLLOW_DELAY_S,
            math.degrees(target_body_yaw),
        )

    def _check_shell_clearance(self, hold: _ShellHold, current_time: float) -> None:
        """Keep the retreat pose until both the measured head and the camera allow a handoff."""
        try:
            pose = self.current_robot.get_current_head_pose()
            if not np.isfinite(pose).all():
                raise ValueError("invalid head pose")
            pitch = head_pitch(pose)
            if pitch > SHELL_CLEAR_RAD and not hold.warned:
                logger.warning(
                    "Head still %.1f° nose-down after backing off, waiting for %.0f° or less before tracking",
                    math.degrees(pitch),
                    math.degrees(SHELL_CLEAR_RAD),
                )
                hold.warned = True
            if self._is_speaking or pitch > SHELL_CLEAR_RAD:
                hold.clear_since = None
                return
            if not hold.observing:
                self.current_robot.start_head_tracking(weight=SHELL_OBSERVE_WEIGHT)
                hold.observing = True
                return
            face = self.current_robot.get_tracked_face(wait=False)
            if not hold.cleared(face.ts, face.detected, face.y):
                return
            # Discard the low-weight aim so a new full-weight frame cannot blend from an old low target.
            self.current_robot.start_head_tracking(weight=0.0)
            hold.observing = False
            self.current_robot.start_head_tracking(weight=1.0)
        except Exception as e:
            logger.warning("Cannot check or resume tracking at the shell limit: %s", e)
            self._limit_hold_until = current_time + LIMIT_HOLD_S
            hold.clear_since = None
            return
        self._watch_anchor = self._limit_anchor
        self._limit_anchor = None
        self._limit_hold_until = None
        self._shell_hold = None
        logger.info("Head clear of the shell, resuming face tracking")

    def _guard_limits(self, current_time: float) -> None:
        """Stop straining against a joint limit: hold still while the head can't reach the face, retry later."""
        if self._limit_hold_until is not None:
            if current_time < self._limit_hold_until:
                return
            if self._shell_hold is not None:
                self._check_shell_clearance(self._shell_hold, current_time)
                return
            self._limit_hold_until = None
            self._watch_anchor = self._limit_anchor  # held until the tracker sees the face again
            self._limit_anchor = None
            self._limit_retry_until = current_time + LIMIT_RETRY_WINDOW_S
            if not self._tracking_live():
                self._watch_anchor = None
                return
            try:
                self.current_robot.start_head_tracking(weight=1.0)
            except Exception as e:
                logger.warning("Could not resume head tracking after holding at a limit: %s", e)
            return
        if not self._tracking_live():
            self._still_since = None
            return
        try:
            head_pose = self.current_robot.get_current_head_pose()
        except Exception as e:
            logger.warning("Cannot check the tracking limits, robot state unavailable: %s", e)
            self._still_since = None
            return
        pitch = head_pitch(head_pose)
        if pitch >= TRACK_PITCH_CAP_RAD:
            # The measured pose can still be over the cap even if the face just left the frame.
            retreat = create_head_pose(0, 0, 0, 0, SHELL_BACKOFF_RAD, head_yaw(head_pose), degrees=False)
            self._hold_at_limit(
                retreat,
                current_time,
                "Head %.0f° nose-down at the %.0f° shell cap, backing off to %.0f°"
                % (math.degrees(pitch), math.degrees(TRACK_PITCH_CAP_RAD), math.degrees(SHELL_BACKOFF_RAD)),
                shell=True,
            )
            return
        if self._body_turn_until is not None:
            self._still_since = None
            return
        try:
            face = self.current_robot.get_tracked_face(wait=False)
            body_yaw = self._present_body_yaw()
        except Exception as e:
            logger.warning("Cannot check face and body position at a joint limit: %s", e)
            self._still_since = None
            return
        if not face.detected or face.x is None or face.y is None:
            self._still_since = None
            return
        # Image y grows downward like a nose-down pitch; image x grows to the right, against a leftward yaw.
        neck_yaw = wrap_angle(head_yaw(head_pose) - body_yaw)
        face_beyond_pitch = abs(pitch) >= LIMIT_PITCH_RAD and face.y * pitch > 0 and abs(face.y) > LIMIT_FACE_OFFSET
        face_beyond_yaw = (
            abs(neck_yaw) >= LIMIT_NECK_YAW_RAD and face.x * neck_yaw < 0 and abs(face.x) > LIMIT_FACE_OFFSET
        )
        if not (face_beyond_pitch or face_beyond_yaw):
            self._still_since = None
            self._limit_hold_s = LIMIT_HOLD_S  # the face is within reach again
            return
        if self._still_since is None or rotation_between(self._still_since[1], head_pose) > LIMIT_STILL_RAD:
            self._still_since = (current_time, head_pose)
            return
        if current_time - self._still_since[0] < LIMIT_STILL_S:
            return
        self._hold_at_limit(
            head_pose, current_time, "Face at (%.2f, %.2f) but the head stopped short" % (face.x, face.y)
        )

    def _hold_at_limit(
        self, anchor: NDArray[np.float64], current_time: float, reason: str, *, shell: bool = False
    ) -> None:
        """Pause the tracker and hold the anchor. Only ordinary joint limits retry on a timer."""
        if shell:
            self._limit_hold_s = LIMIT_HOLD_S
            self._limit_retry_until = None
        elif self._limit_retry_until is not None and current_time < self._limit_retry_until:
            self._limit_hold_s = min(self._limit_hold_s * 2, LIMIT_HOLD_MAX_S)
        try:
            self.current_robot.start_head_tracking(weight=0.0)
        except Exception as e:
            logger.warning("Could not pause head tracking at a limit: %s", e)
            self._still_since = None
            return
        self._limit_anchor = anchor
        self._shell_hold = _ShellHold() if shell else None
        self._limit_hold_until = current_time + self._limit_hold_s
        self._still_since = None
        if shell:
            logger.info("%s, waiting for clearance", reason)
        else:
            logger.info("%s; holding still for %.0fs", reason, self._limit_hold_s)

    def _finish_turn(self, current_time: float) -> None:
        """Hand the head back to the tracker once a turn toward a voice has played out."""
        if self._turn_until is None or current_time < self._turn_until:
            return
        self._turn_until = None
        if not self._head_tracking or self._dozing:
            return
        # Look where the turn ended until the tracker finds a face there (breathing would drift back to centre).
        self._watch_anchor = self._last_commanded_pose[0].astype(np.float64)
        try:
            self.current_robot.start_head_tracking(weight=1.0)
        except Exception as e:
            logger.warning("Could not resume head tracking after turning: %s", e)

    def _check_voice_turn(self, current_time: float) -> None:
        """Once a voice turn has played out, mark its direction quiet if no face turns up there."""
        if self._voice_check is None or self._turn_until is not None:
            return
        turn_end, voice_yaw = self._voice_check
        if current_time < turn_end + VOICE_FACE_SETTLE_S:
            return
        try:
            face = self.current_robot.get_tracked_face(wait=False)
        except Exception as e:
            logger.warning("Cannot check for a face after turning, robot state unavailable: %s", e)
            return
        if face.detected:
            self._voice_check = None
            return
        if current_time < turn_end + VOICE_FACE_WAIT_S:
            return
        self._voice_check = None
        self._quiet_directions.append((voice_yaw, current_time + QUIET_DIRECTION_S))
        logger.info(
            "Nobody where the voice came from (yaw %.0f°); ignoring voices from there for %.0f min",
            math.degrees(voice_yaw),
            QUIET_DIRECTION_S / 60,
        )

    def _set_dozing(self, dozing: bool, current_time: float, lazy: bool = False) -> None:
        """Enter or leave the doze pose (worker thread only)."""
        if self._dozing == dozing:
            return
        resuming = self._parked and not dozing
        if resuming:
            if self._resume_pose is None:
                return
            self._last_commanded_pose = self._resume_pose
            self._held_body_yaw = self._resume_pose[2]
            self._listening_antennas = self._resume_pose[1]
            self._resume_pose = None
            self._parked = False
        head, antennas, _ = clone_full_body_pose(self._last_commanded_pose)
        self._dozing = dozing
        self.move_queue.clear()
        self._track_anchor = None
        self._turn_until = None
        self._is_speaking = False
        self._reset_follow_state()
        if dozing:
            self._antenna_hold = None  # sleep folds the antennas; they come back up with breathing on waking
            self.state.current_move = DozeMove(start_pose=head, start_antennas=antennas)
            self._breathing_active = False
            logger.info("Dozing: tucking the head and holding still")
        elif lazy:
            # Breathing resumes by itself once the wake-up move finishes.
            self.state.current_move = LazyWakeMove(start_pose=head, start_antennas=antennas)
            self._breathing_active = False
            self.state.update_activity()
            logger.info("Waking up lazily from doze: stretching and looking around")
        else:
            # Breathing starts with a slow interpolation back to neutral, so waking up rises gently.
            self.state.current_move = BreathingMove(
                interpolation_start_pose=head,
                interpolation_start_antennas=antennas,
                interpolation_duration=WAKE_RISE_S,
            )
            self._breathing_active = True
            self.state.update_activity()
            logger.info("Waking up from doze")
        self.state.move_start_time = current_time
        if resuming:
            # Keep the tracker and pitch guard out of the initial rise from the SDK sleep pose.
            self._turn_until = current_time + WAKE_RISE_S
            return
        if self._head_tracking:
            try:
                if dozing:
                    self.current_robot.stop_head_tracking()
                else:
                    self.current_robot.start_head_tracking(weight=1.0)
            except Exception as e:
                logger.warning("Head-tracking doze toggle failed: %s", e)

    def _publish_shared_state(self) -> None:
        """Expose idle-related state for external threads."""
        with self._shared_state_lock:
            self._shared_last_activity_time = self.state.last_activity_time
            self._shared_is_listening = self._is_listening

    def _manage_move_queue(self, current_time: float) -> None:
        """Manage the primary move queue (sequential execution)."""
        if self.state.current_move is None or (
            self.state.move_start_time is not None
            and current_time - self.state.move_start_time >= self.state.current_move.duration
        ):
            self.state.current_move = None
            self.state.move_start_time = None

            if self.move_queue:
                self.state.current_move = self.move_queue.popleft()
                self.state.move_start_time = current_time
                # Any real move cancels breathing mode flag
                self._breathing_active = isinstance(self.state.current_move, BreathingMove)
                logger.debug(f"Starting new move, duration: {self.state.current_move.duration}s")

    def _manage_breathing(self, current_time: float) -> None:
        """Manage automatic breathing when idle."""
        if (
            self.state.current_move is None
            and not self.move_queue
            and not self._is_listening
            and not self._breathing_active
        ):
            idle_for = current_time - self.state.last_activity_time
            if idle_for >= self.idle_inactivity_delay:
                try:
                    # These 2 functions return the latest available sensor data from the robot, but don't perform I/O synchronously.
                    # Therefore, we accept calling them inside the control loop.
                    _, current_antennas = self.current_robot.get_current_joint_positions()
                    current_head_pose = self.current_robot.get_current_head_pose()

                    self._breathing_active = True
                    self.state.update_activity()

                    breathing_move = BreathingMove(
                        interpolation_start_pose=current_head_pose,
                        interpolation_start_antennas=current_antennas,
                        interpolation_duration=1.0,
                    )
                    self.move_queue.append(breathing_move)
                    logger.debug("Started breathing after %.1fs of inactivity", idle_for)
                except Exception as e:
                    self._breathing_active = False
                    logger.error("Failed to start breathing: %s", e)

        if isinstance(self.state.current_move, BreathingMove) and self.move_queue:
            self.state.current_move = None
            self.state.move_start_time = None
            self._breathing_active = False
            logger.debug("Stopping breathing due to new move activity")

        if self.state.current_move is not None and not isinstance(self.state.current_move, BreathingMove):
            self._breathing_active = False

    def _get_primary_pose(self, current_time: float) -> FullBodyPose:
        """Get the primary full body pose from current move or neutral."""
        # When a primary move is playing, sample it and cache the resulting pose
        if self.state.current_move is not None and self.state.move_start_time is not None:
            move_time = current_time - self.state.move_start_time
            head, antennas, body_yaw = self.state.current_move.evaluate(move_time)

            if head is None:
                head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            if antennas is None:
                antennas = np.array([-0.1745, 0.1745])  # ~10° offset
            if body_yaw is None:
                body_yaw = 0.0

            antennas_tuple = (float(antennas[0]), float(antennas[1]))
            head_copy = head.copy()
            primary_full_body_pose = (
                head_copy,
                antennas_tuple,
                float(body_yaw),
            )

            self.state.last_primary_pose = clone_full_body_pose(primary_full_body_pose)
        # Otherwise reuse the last primary pose so we avoid jumps between moves
        elif self.state.last_primary_pose is not None:
            primary_full_body_pose = clone_full_body_pose(self.state.last_primary_pose)
        else:
            neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            primary_full_body_pose = (neutral_head_pose, (0.0, 0.0), 0.0)
            self.state.last_primary_pose = clone_full_body_pose(primary_full_body_pose)

        head_pose, antennas, body_yaw = primary_full_body_pose
        move = self.state.current_move
        # Speaking, a limit or a lost face: hold the anchor (breathing too), overlay emotions, dance from neutral.
        anchor = next((a for a in (self._track_anchor, self._limit_anchor, self._watch_anchor) if a is not None), None)
        if anchor is not None:
            if move is None or isinstance(move, BreathingMove):
                head_pose = anchor.copy()
            elif isinstance(move, EmotionQueueMove):
                head_pose = compose_world_offset(anchor, head_pose)
            if self._shell_hold is not None and head_pitch(head_pose) > SHELL_BACKOFF_RAD:
                # Clip just the pitch of active gestures and turns. Keep their translation, roll and yaw.
                roll = math.atan2(head_pose[2, 1], head_pose[2, 2])
                head_pose[:3, :3] = create_head_pose(
                    roll=roll, pitch=SHELL_BACKOFF_RAD, yaw=head_yaw(head_pose), degrees=False
                )[:3, :3]
        # Only goto moves place the body; recorded choreography swings around wherever it is, idling holds it.
        if isinstance(move, GotoQueueMove):
            self._held_body_yaw = body_yaw
        elif move is not None:
            body_yaw += self._held_body_yaw
        else:
            body_yaw = self._held_body_yaw
        antennas = self._held_antennas(antennas, move, current_time)
        return (head_pose, antennas, body_yaw)

    def _held_antennas(
        self, antennas: Tuple[float, float], move: Move | None, current_time: float
    ) -> Tuple[float, float]:
        """Antennas placed on request stay put; expressive moves use them and hand them back with a short blend."""
        hold = self._antenna_hold
        if hold is None:
            return antennas
        if isinstance(move, (DozeMove, LazyWakeMove, EmotionQueueMove, DanceQueueMove)):
            self._antenna_hold_paused = True
            return antennas
        start, target, began, duration = hold
        if self._antenna_hold_paused:
            self._antenna_hold_paused = False
            start, began = (
                (float(self._last_commanded_pose[1][0]), float(self._last_commanded_pose[1][1])),
                current_time,
            )
            self._antenna_hold = (start, target, began, duration)
        s = 1.0 if duration <= 0 else min(1.0, max(0.0, (current_time - began) / duration))
        s = s * s * (3 - 2 * s)  # ease in and out
        return (start[0] + (target[0] - start[0]) * s, start[1] + (target[1] - start[1]) * s)

    def _update_primary_motion(self, current_time: float) -> None:
        """Advance queue state and idle behaviours for this tick."""
        self._finish_turn(current_time)
        self._check_voice_turn(current_time)
        self._watch_for_face(current_time)
        self._follow_with_body(current_time)
        self._guard_limits(current_time)
        self._manage_move_queue(current_time)
        self._manage_breathing(current_time)

    def _calculate_blended_antennas(self, target_antennas: Tuple[float, float]) -> Tuple[float, float]:
        """Blend target antennas with listening freeze state and update blending."""
        now = self._now()
        listening = self._is_listening
        listening_antennas = self._listening_antennas
        blend = self._antenna_unfreeze_blend
        blend_duration = self._antenna_blend_duration
        last_update = self._last_listening_blend_time
        self._last_listening_blend_time = now

        if listening:
            antennas_cmd = listening_antennas
            new_blend = 0.0
        else:
            dt = max(0.0, now - last_update)
            if blend_duration <= 0:
                new_blend = 1.0
            else:
                new_blend = min(1.0, blend + dt / blend_duration)
            antennas_cmd = (
                listening_antennas[0] * (1.0 - new_blend) + target_antennas[0] * new_blend,
                listening_antennas[1] * (1.0 - new_blend) + target_antennas[1] * new_blend,
            )

        if listening:
            self._antenna_unfreeze_blend = 0.0
        else:
            self._antenna_unfreeze_blend = new_blend
            if new_blend >= 1.0:
                self._listening_antennas = (
                    float(target_antennas[0]),
                    float(target_antennas[1]),
                )

        return antennas_cmd

    def _guard_antennas(self, antennas: Tuple[float, float], current_time: float) -> Tuple[float, float]:
        """Hold back an antenna that is blocked on its way to ``antennas`` (see antenna_guard.py)."""
        if self._antenna_guards is None:
            return antennas
        try:
            # Latest reported joint positions; no I/O, same call breathing makes inside the loop.
            _, present = self.current_robot.get_current_joint_positions()
            present = [float(p) for p in present]
        except Exception:
            return antennas
        if len(present) < 2:
            return antennas
        left, right = self._antenna_guards
        return (
            left.command(float(antennas[0]), present[0], current_time),
            right.command(float(antennas[1]), present[1], current_time),
        )

    def _issue_control_command(
        self, head: NDArray[np.float32], antennas: Tuple[float, float], body_yaw: float
    ) -> None:
        """Send the pose to the robot with throttled error logging."""
        try:
            self.current_robot.set_target(head=head, antennas=antennas, body_yaw=body_yaw)
        except Exception as e:
            now = self._now()
            if now - self._last_set_target_err >= self._set_target_err_interval:
                msg = f"Failed to set robot target: {e}"
                if self._set_target_err_suppressed:
                    msg += f" (suppressed {self._set_target_err_suppressed} repeats)"
                    self._set_target_err_suppressed = 0
                logger.error(msg)
                self._last_set_target_err = now
            else:
                self._set_target_err_suppressed += 1
        else:
            with self._status_lock:
                self._last_commanded_pose = clone_full_body_pose((head, antennas, body_yaw))

    def _update_frequency_stats(
        self,
        loop_start: float,
        prev_loop_start: float,
        stats: LoopFrequencyStats,
    ) -> LoopFrequencyStats:
        """Update frequency statistics based on the current loop start time."""
        period = loop_start - prev_loop_start
        if period > 0:
            stats.last_freq = 1.0 / period
            stats.count += 1
            delta = stats.last_freq - stats.mean
            stats.mean += delta / stats.count
            stats.m2 += delta * (stats.last_freq - stats.mean)
            stats.min_freq = min(stats.min_freq, stats.last_freq)
        return stats

    def _schedule_next_tick(self, loop_start: float, stats: LoopFrequencyStats) -> Tuple[float, LoopFrequencyStats]:
        """Compute sleep time to maintain target frequency and update potential freq."""
        computation_time = self._now() - loop_start
        stats.potential_freq = 1.0 / computation_time if computation_time > 0 else float("inf")
        sleep_time = max(0.0, self.target_period - computation_time)
        return sleep_time, stats

    def _record_frequency_snapshot(self, stats: LoopFrequencyStats) -> None:
        """Store a thread-safe snapshot of current frequency statistics."""
        with self._status_lock:
            self._freq_snapshot = LoopFrequencyStats(
                mean=stats.mean,
                m2=stats.m2,
                min_freq=stats.min_freq,
                count=stats.count,
                last_freq=stats.last_freq,
                potential_freq=stats.potential_freq,
            )

    def _maybe_log_frequency(self, loop_count: int, print_interval_loops: int, stats: LoopFrequencyStats) -> None:
        """Emit frequency telemetry when enough loops have elapsed."""
        if loop_count % print_interval_loops != 0 or stats.count == 0:
            return

        variance = stats.m2 / stats.count if stats.count > 0 else 0.0
        lowest = stats.min_freq if stats.min_freq != float("inf") else 0.0
        logger.debug(
            "Loop freq - avg: %.2fHz, variance: %.4f, min: %.2fHz, last: %.2fHz, potential: %.2fHz, target: %.1fHz",
            stats.mean,
            variance,
            lowest,
            stats.last_freq,
            stats.potential_freq,
            self.target_frequency,
        )
        stats.reset()

    def _measured_pose(self) -> FullBodyPose:
        joints, antennas = self.current_robot.get_current_joint_positions()
        head = self.current_robot.get_current_head_pose()
        return head.copy(), (float(antennas[0]), float(antennas[1])), float(joints[0])

    @staticmethod
    def _in_sleep_pose(pose: FullBodyPose) -> bool:
        head, antennas, yaw = pose
        return (
            distance_between_poses(head, SLEEP_HEAD_POSE)[2] <= SLEEP_POSE_TOLERANCE
            and np.allclose(antennas, DOZE_ANTENNAS_JOINT_POSITIONS, atol=0.2)
            and math.isfinite(yaw)
        )

    def _healthy_motor_mode(self, *, wait: bool = False) -> MotorControlMode | None:
        try:
            status = self.current_robot.client.get_status(wait=wait, timeout=2.0)
        except (TimeoutError, AssertionError, OSError, RuntimeError) as exc:
            logger.warning("Cannot verify motor state: %s", exc)
            return None
        backend = status.backend_status
        if (
            status.state != DaemonState.RUNNING
            or status.error
            or not isinstance(backend, RobotBackendStatus)
            or not backend.ready
            or backend.error
            or backend.last_alive is None
            or not 0 <= time.time() - backend.last_alive <= STATUS_MAX_AGE_S
            or backend.control_loop_stats.get("nb_error", 0) != 0
            or self._thermal_stop.is_set()
            or self._thermal_hold
            or self._stop_event.is_set()
        ):
            return None
        return MotorControlMode(backend.motor_control_mode)

    def resume_muted_start(self) -> bool:
        """On an explicit wake, restore torque once only for a healthy, parked startup."""
        with self._wake_lock:
            if self._thread is None or not self._thread.is_alive():
                return False
            mode = self._healthy_motor_mode()
            if not self._parked:
                return mode is MotorControlMode.Enabled
            if not self._can_enable_on_wake or mode != MotorControlMode.Disabled:
                return False
            self._can_enable_on_wake = False
            if not self._in_sleep_pose(self._measured_pose()) or self._thermal_stop.is_set():
                return False
            # The SDK pins the measured joints before enabling torque. Keep target writes
            # suspended until a fresh daemon status confirms it and the worker starts the rise.
            try:
                self.current_robot.enable_motors()
                # Status is published at 1 Hz. The first update may predate the command.
                for _ in range(2):
                    mode = self._healthy_motor_mode(wait=True)
                    if mode is MotorControlMode.Enabled:
                        break
                    if mode is not MotorControlMode.Disabled:
                        return False
                else:
                    return False
                pose = self._measured_pose()
                if not self._in_sleep_pose(pose):
                    return False
                self._resume_pose = pose
                return True
            finally:
                if self._resume_pose is None:
                    self.current_robot.disable_motors()

    def cancel_muted_wake(self) -> None:
        """Undo a prepared wake if the user cancels or unmute cannot be saved."""
        with self._wake_lock:
            self._can_enable_on_wake = False
            if self._parked and self._resume_pose is not None:
                self._resume_pose = None
                self.current_robot.disable_motors()

    def start(self, *, from_current_pose: bool = False) -> None:
        """Start the worker thread that drives the 100 Hz control loop."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("Move worker already running; start() ignored")
            return
        if from_current_pose:
            # A muted restart can already be in the doze pose. Never unfold to neutral first.
            self._last_commanded_pose = self._measured_pose()
            self._held_body_yaw = self._last_commanded_pose[2]
            self._listening_antennas = self._last_commanded_pose[1]
            mode = self._healthy_motor_mode()
            self._parked = mode != MotorControlMode.Enabled
            self._can_enable_on_wake = mode == MotorControlMode.Disabled and self._in_sleep_pose(
                self._last_commanded_pose
            )
            if self._parked:
                logger.info(
                    "Muted startup: target writes paused, eligible for explicit wake: %s", self._can_enable_on_wake
                )
        self._stop_event.clear()
        self._thread = threading.Thread(target=self.working_loop, daemon=True)
        self._thread.start()
        logger.debug("Move worker started")

    def stop(self, reset_to_neutral: bool = True) -> None:
        """Request the worker thread to stop and wait for it to exit.

        Optionally resets the robot to a neutral position after stopping.
        """
        if self._thread is None or not self._thread.is_alive():
            logger.debug("Move worker not running; stop() ignored")
            return

        if reset_to_neutral:
            logger.info("Stopping movement manager and resetting to neutral position...")
        else:
            logger.info("Stopping movement manager...")

        # Clear any queued moves and stop current move
        self.clear_move_queue()

        # Stop the worker thread first so it doesn't interfere
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        logger.debug("Move worker stopped")

        if self._head_tracking:
            try:
                self.current_robot.stop_head_tracking()
            except Exception as e:
                logger.warning("Failed to stop head tracking: %s", e)

        if not reset_to_neutral:
            return

        # Reset to neutral position using goto_target (same approach as wake_up)
        try:
            neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            neutral_antennas = [-0.1745, 0.1745]  # ~10° offset to reduce shaking
            neutral_body_yaw = 0.0

            # Use goto_target directly on the robot
            self.current_robot.goto_target(
                head=neutral_head_pose,
                antennas=neutral_antennas,
                duration=2.0,
                body_yaw=neutral_body_yaw,
            )

            logger.info("Reset to neutral position completed")

        except Exception as e:
            logger.error(f"Failed to reset to neutral position: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Return a lightweight status snapshot for observability."""
        with self._status_lock:
            pose_snapshot = clone_full_body_pose(self._last_commanded_pose)
            freq_snapshot = LoopFrequencyStats(
                mean=self._freq_snapshot.mean,
                m2=self._freq_snapshot.m2,
                min_freq=self._freq_snapshot.min_freq,
                count=self._freq_snapshot.count,
                last_freq=self._freq_snapshot.last_freq,
                potential_freq=self._freq_snapshot.potential_freq,
            )

        head_matrix = pose_snapshot[0].tolist() if pose_snapshot else None
        antennas = pose_snapshot[1] if pose_snapshot else None
        body_yaw = pose_snapshot[2] if pose_snapshot else None

        return {
            "queue_size": len(self.move_queue),
            "is_listening": self._is_listening,
            "breathing_active": self._breathing_active,
            "dozing": self._dozing,
            "thermal_hold": self._thermal_hold,
            "head_tracking": self._head_tracking,
            "turning": self._turn_until is not None,
            "at_limit": self._limit_hold_until is not None,
            "antenna_blocked": [g.name for g in self._antenna_guards or () if g.blocked],
            "antenna_hold": list(self._antenna_hold[1]) if self._antenna_hold is not None else None,
            "last_commanded_pose": {
                "head": head_matrix,
                "antennas": antennas,
                "body_yaw": body_yaw,
            },
            "loop_frequency": {
                "last": freq_snapshot.last_freq,
                "mean": freq_snapshot.mean,
                "min": freq_snapshot.min_freq,
                "potential": freq_snapshot.potential_freq,
                "samples": freq_snapshot.count,
            },
        }

    def working_loop(self) -> None:
        """Run the primary-move control loop with a single set_target() call per tick."""
        logger.debug("Starting enhanced movement control loop (100Hz)")

        loop_count = 0
        prev_loop_start = self._now()
        next_park_check = prev_loop_start + 0.5
        print_interval_loops = max(1, int(self.target_frequency * 2))
        freq_stats = self._freq_stats

        while not self._stop_event.is_set():
            loop_start = self._now()
            loop_count += 1

            if loop_count > 1:
                freq_stats = self._update_frequency_stats(loop_start, prev_loop_start, freq_stats)
            prev_loop_start = loop_start

            # 1) Poll external commands
            self._poll_signals(loop_start)
            if self._parked:
                # Revoke the startup permission if another controller took over and then disabled torque.
                if self._can_enable_on_wake and loop_start >= next_park_check and self._wake_lock.acquire(False):
                    try:
                        next_park_check = loop_start + 0.5
                        if self._healthy_motor_mode() in (
                            MotorControlMode.Enabled,
                            MotorControlMode.GravityCompensation,
                        ):
                            self._can_enable_on_wake = False
                            logger.info("Motor mode changed while parked, cancelling deferred enable")
                    finally:
                        self._wake_lock.release()
                self._stop_event.wait(self.target_period)
                continue

            # 2) Manage the primary move queue (start new move, end finished move, breathing)
            self._update_primary_motion(loop_start)

            # 3) Build the primary full-body pose for this tick
            head, antennas, body_yaw = self._get_primary_pose(loop_start)

            # 4) Apply listening antenna freeze or blend-back
            antennas_cmd = self._calculate_blended_antennas(antennas)

            # 4b) Yield an antenna that is blocked, before its motor overloads and shuts itself down
            antennas_cmd = self._guard_antennas(antennas_cmd, loop_start)

            # 5) Single set_target call - the only control point
            self._issue_control_command(head, antennas_cmd, body_yaw)

            # 6) Adaptive sleep to align to next tick, then publish shared state
            sleep_time, freq_stats = self._schedule_next_tick(loop_start, freq_stats)
            self._publish_shared_state()
            self._record_frequency_snapshot(freq_stats)

            # 7) Periodic telemetry on loop frequency
            self._maybe_log_frequency(loop_count, print_interval_loops, freq_stats)

            if sleep_time > 0:
                time.sleep(sleep_time)

        logger.debug("Movement control loop stopped")
