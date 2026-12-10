# Copyright (c) 2026 Duckietown contributors

"""Domain randomization for the Duckiebot lane-following workload."""

import hashlib
import json
import random
from dataclasses import dataclass

from duckietown_messages.simulation import (
    MAX_CAMERA_EXPOSURE_EV,
    CameraExposure,
    SunDirection,
    VehicleDynamics,
)
from gym_duckiematrix.episode import (
    MAX_SAMPLED_DELAY_STEPS,
    CameraEffectsSettings,
    EpisodeSeed,
    EpisodeSettings,
    FrameDeliverySettings,
)


def _stream(seed: EpisodeSeed, parameter: str) -> random.Random:
    key = json.dumps([
        seed.run_seed, seed.replica_id, seed.episode_index, parameter,
    ], separators=(",", ":")).encode()
    return random.Random(  # noqa: S311 - reproducible simulation draws
        int.from_bytes(hashlib.sha256(key).digest(), "big"),
    )


@dataclass(frozen=True, slots=True)
class _EpisodeProfile:
    exposure_ev: tuple[float, float] | None = None
    observation_delay: tuple[int, int] | None = None
    sun_azimuth_deg: tuple[float, float] | None = None
    sun_elevation_deg: tuple[float, float] | None = None
    frame_delivery: FrameDeliverySettings | None = None
    camera_effects: tuple[CameraEffectsSettings, ...] = ()
    vehicle_dynamics: tuple[VehicleDynamics, ...] = ()

    def __post_init__(self) -> None:
        if self.exposure_ev is not None:
            low, high = self.exposure_ev
            limit = MAX_CAMERA_EXPOSURE_EV
            if not -limit <= low <= high <= limit:
                message = (
                    f"--exposure-ev-range needs {-limit:g} to {limit:g} EV "
                    "in ascending order."
                )
                raise ValueError(message)
        if (self.sun_azimuth_deg is None) != (self.sun_elevation_deg is None):
            message = "Specify both sun angle ranges together."
            raise ValueError(message)
        for axis, bounds, limit in (
            ("azimuth", self.sun_azimuth_deg, 360),
            ("elevation", self.sun_elevation_deg, 90),
        ):
            if bounds is not None and not 0 <= bounds[0] <= bounds[1] <= limit:
                message = (
                    f"--sun-{axis}-deg-range requires "
                    f"0 <= MIN <= MAX <= {limit} degrees."
                )
                raise ValueError(message)
        if self.observation_delay is not None:
            first, last = self.observation_delay
            if not 0 <= first <= last <= MAX_SAMPLED_DELAY_STEPS:
                message = (
                    "--observation-delay-range requires "
                    f"0 <= MIN <= MAX <= {MAX_SAMPLED_DELAY_STEPS} steps."
                )
                raise ValueError(message)

    def __call__(self, seed: EpisodeSeed) -> EpisodeSettings:
        exposure = (
            CameraExposure(
                sensor="front_center",
                offset_ev=_stream(seed, "exposure_ev").uniform(
                    *self.exposure_ev,
                ),
            )
            if self.exposure_ev is not None else None
        )
        delay = (
            _stream(seed, "observation_delay_steps").randint(
                *self.observation_delay,
            )
            if self.observation_delay is not None else None
        )
        return EpisodeSettings(
            camera_exposure=exposure, observation_delay_steps=delay,
            sun_direction=(
                SunDirection(
                    azimuth_deg=_stream(seed, "sun_azimuth_deg").uniform(
                        *self.sun_azimuth_deg,
                    ),
                    elevation_deg=_stream(seed, "sun_elevation_deg").uniform(
                        *self.sun_elevation_deg,
                    ),
                )
                if (
                    self.sun_azimuth_deg is not None
                    and self.sun_elevation_deg is not None
                ) else None
            ),
            frame_delivery=(
                self.frame_delivery.model_copy(update={
                    "seed": _stream(seed, "frame_delivery").getrandbits(64),
                })
                if self.frame_delivery is not None else None
            ),
            camera_effects=self._camera_effects_for(seed),
            vehicle_dynamics=(
                _stream(seed, "vehicle_dynamics").choice(self.vehicle_dynamics)
                if self.vehicle_dynamics else None
            ),
        )

    def _camera_effects_for(
        self, seed: EpisodeSeed,
    ) -> CameraEffectsSettings | None:
        if not self.camera_effects:
            return None
        effects = _stream(seed, "camera_effects").choice(self.camera_effects)
        noise_seed = _stream(seed, "camera_effects_noise").getrandbits(64)
        return effects.model_copy(update={"seed": noise_seed})


def _frame_delivery_from_cli(
    values: list[str] | None,
) -> FrameDeliverySettings | None:
    if values is None:
        return None
    period, jitter, drop_probability, max_drops = values
    return FrameDeliverySettings(
        period_steps=int(period),
        jitter_steps=int(jitter),
        drop_probability=float(drop_probability),
        max_consecutive_drops=int(max_drops),
    )
