#!/usr/bin/env python3
"""Freeze final fusion output and publish each official score message once."""

import json
import os
from pathlib import Path
import threading

import rospy
from custom_msgs.msg import Category, CategoryInfo
from std_srvs.srv import Trigger, TriggerResponse
from zhihang_fleet_msgs.msg import FleetProgress
from zhihang_perception_msgs.msg import TargetTrackArray, WorldObservationArray

from zhihang_score_adapter.score_core import (
    DynamicTrackHistory,
    FallbackObservation,
    TrackRecord,
    complete_score_records,
    freeze_score_results,
    select_dynamic_score_records,
)


OFFICIAL_AUTHORIZATION = "PUBLISH_OFFICIAL_SCORE_ONCE"
OFFICIAL_STATIC_TOPIC = "/zhihang2026/static_targets/pose"
OFFICIAL_DYNAMIC_TOPIC = "/zhihang2026/dynamic_targets/pose"
ALLOWED_LATCH_ROOT = Path(
    "/home/exusiai/Desktop/zhihang_team_ws/output/score_latches"
).resolve()


class ScoreAdapterNode:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.static_message = None
        self.dynamic_message = None
        self.dynamic_history = DynamicTrackHistory()
        self.fallback_observations = {class_id: [] for class_id in range(8)}
        self.fleet_phase = ""
        self.failure_latched = False
        self.published = False
        # The fleet progress message is latched and then republished at 2 Hz.
        # Remember the exact fusion input used by the last automatic attempt so
        # an unchanged invalid result cannot flood the log after landing.  A
        # genuinely newer fusion result is still allowed one fresh attempt.
        self.last_auto_input_signature = None
        self.enable_official = bool(
            rospy.get_param("~enable_official_publish", False)
        )
        self.enable_completion_fallback = bool(
            rospy.get_param("~enable_completion_fallback", False)
        )
        authorization = str(rospy.get_param("~official_publish_authorization", ""))
        self.latch_path = Path(str(rospy.get_param("~official_latch_path", "")))
        if self.enable_official:
            if authorization != OFFICIAL_AUTHORIZATION:
                raise RuntimeError("official score publication lacks its exact token")
            if not self.latch_path.is_absolute():
                raise RuntimeError("official score publication requires an absolute latch path")
            try:
                self.latch_path.resolve().relative_to(ALLOWED_LATCH_ROOT)
            except ValueError:
                raise RuntimeError(
                    "official score latch must remain inside {}".format(
                        ALLOWED_LATCH_ROOT
                    )
                )

        self.static_shadow_pub = rospy.Publisher(
            "/team/score/static_final", CategoryInfo, queue_size=1, latch=True
        )
        self.dynamic_shadow_pub = rospy.Publisher(
            "/team/score/dynamic_final", CategoryInfo, queue_size=1, latch=True
        )
        self.static_official_pub = None
        self.dynamic_official_pub = None
        if self.enable_official:
            self.static_official_pub = rospy.Publisher(
                OFFICIAL_STATIC_TOPIC, CategoryInfo, queue_size=1, latch=True
            )
            self.dynamic_official_pub = rospy.Publisher(
                OFFICIAL_DYNAMIC_TOPIC, CategoryInfo, queue_size=1, latch=True
            )

        rospy.Subscriber(
            "/team/fusion/static_targets",
            TargetTrackArray,
            self._static_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            "/team/fusion/dynamic_tracks",
            TargetTrackArray,
            self._dynamic_callback,
            queue_size=1,
        )
        rospy.Subscriber(
            "/team/fleet/progress", FleetProgress, self._fleet_callback, queue_size=1
        )
        for uav_id in ("uav0", "uav1", "uav2"):
            rospy.Subscriber(
                "/team/localization/{}/observation_batches".format(uav_id),
                WorldObservationArray,
                self._observation_callback,
                queue_size=10,
            )
        rospy.Service("/team/score/freeze_and_publish", Trigger, self._trigger)
        rospy.loginfo(
            "score adapter ready: official_publish=%s completion_fallback=%s",
            self.enable_official,
            self.enable_completion_fallback,
        )

    def _observation_callback(self, message) -> None:
        if not bool(message.sync_valid):
            return
        with self.lock:
            if self.published:
                return
            for observation in message.observations:
                class_id = int(observation.class_id)
                if class_id not in self.fallback_observations:
                    continue
                stamp_ns = int(observation.header.stamp.to_nsec())
                if stamp_ns <= 0:
                    stamp_ns = int(message.header.stamp.to_nsec())
                try:
                    row = FallbackObservation(
                        timestamp_ns=stamp_ns,
                        class_id=class_id,
                        position_xy=(
                            float(observation.position_enu.x),
                            float(observation.position_enu.y),
                        ),
                        confidence=float(observation.confidence),
                    )
                except ValueError:
                    continue
                bucket = self.fallback_observations[class_id]
                bucket.append(row)
                if len(bucket) > 4096:
                    del bucket[:2048]

    @staticmethod
    def _record(track):
        return TrackRecord(
            track_id=int(track.track_id),
            class_id=int(track.class_id),
            class_name=str(track.class_name),
            state=int(track.state),
            first_seen_ns=int(track.first_seen_ns),
            last_seen_ns=int(track.last_seen_ns),
            position_xy=(float(track.position_enu.x), float(track.position_enu.y)),
            first_position_xy=(
                float(track.first_position_enu.x),
                float(track.first_position_enu.y),
            ),
            last_observed_position_xy=(
                float(track.last_observed_position_enu.x),
                float(track.last_observed_position_enu.y),
            ),
            hit_count=int(track.hit_count),
            confidence=float(track.confidence),
        )

    @classmethod
    def _records(cls, message):
        return tuple(cls._record(track) for track in message.tracks)

    @classmethod
    def _static_records(cls, message):
        """Choose the strongest candidate for each official static model.

        The official world has one instance of every scored static model.  A
        localization jump or a short false-positive run must therefore not
        create a second score entry for the same class.  Temporal hit count is
        the primary evidence, followed by detector confidence and stable ID.
        """
        strongest = {}
        for track in message.tracks:
            class_id = int(track.class_id)
            quality = (
                int(track.hit_count),
                float(track.confidence),
                -int(track.track_id),
            )
            current = strongest.get(class_id)
            if current is None or quality > current[0]:
                strongest[class_id] = (quality, track)
        return tuple(
            cls._record(strongest[class_id][1])
            for class_id in sorted(strongest)
        )

    @staticmethod
    def _message(header_ns, rows):
        message = CategoryInfo()
        message.header_timestamp = header_ns
        for index, row in enumerate(rows):
            category = Category()
            category.timestamp = row.timestamp
            category.model_name = row.model_name
            category.x = row.x
            category.y = row.y
            message.categories[index] = category
        return message

    def _static_callback(self, message) -> None:
        with self.lock:
            if not self.published:
                self.static_message = message
        self._auto_finalize_if_ready()

    def _dynamic_callback(self, message) -> None:
        with self.lock:
            if not self.published:
                self.dynamic_message = message
                self.dynamic_history.update(self._records(message))
        self._auto_finalize_if_ready()

    def _fleet_callback(self, message) -> None:
        with self.lock:
            self.fleet_phase = str(message.phase)
            self.failure_latched = bool(message.failure_latched)
        self._auto_finalize_if_ready(int(message.header.stamp.to_nsec()))

    def _input_signature(self):
        """Return an immutable signature for the currently frozen candidates."""

        if self.static_message is None or self.dynamic_message is None:
            return None
        static_stamp = int(self.static_message.header.stamp.to_nsec())
        dynamic_stamp = int(self.dynamic_message.header.stamp.to_nsec())
        if static_stamp != dynamic_stamp:
            # Fusion publishes both arrays from one processed observation
            # batch.  Never combine a newer half with the previous batch.
            return None
        static_records = self._static_records(self.static_message)
        return (
            static_stamp,
            static_records,
            select_dynamic_score_records(
                static_records, self.dynamic_history.snapshot()),
        )

    def _auto_finalize_if_ready(self, header_ns=None) -> None:
        with self.lock:
            if (
                self.fleet_phase != "COMPLETE"
                or self.failure_latched
                or self.published
            ):
                return
            signature = self._input_signature()
            if signature is None or signature == self.last_auto_input_signature:
                return
            # The score core deliberately rejects an empty static or dynamic
            # list.  Treat those common in-flight/transitional arrays as "not
            # ready yet" instead of an error.  The explicit service still
            # reports the precise validation reason when an operator asks.
            if (
                not self.enable_completion_fallback
                and (not signature[1] or not signature[2])
            ):
                self.last_auto_input_signature = signature
                return
            # Claim this input before finalization.  Failure leaves official
            # publishing closed, while identical latched updates stay quiet.
            self.last_auto_input_signature = signature
        if header_ns is None:
            header_ns = rospy.Time.now().to_nsec()
        self._finalize(int(header_ns))

    def _claim_official_latch(self, header_ns, static_count, dynamic_count) -> None:
        self.latch_path.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            json.dumps(
                {
                    "header_timestamp": header_ns,
                    "static_count": static_count,
                    "dynamic_category_count": dynamic_count,
                    "status": "CLAIMED_BEFORE_FIRST_PUBLICATION",
                },
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        try:
            descriptor = os.open(
                str(self.latch_path),
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError:
            raise RuntimeError("official score latch already exists; refusing a second send")
        try:
            os.write(descriptor, payload)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _finalize(self, header_ns: int):
        with self.lock:
            if self.published:
                return False, "final score was already published"
            if self.fleet_phase != "COMPLETE" or self.failure_latched:
                return False, "fleet has not completed without a latched failure"
            if self.static_message is None or self.dynamic_message is None:
                return False, "final static or dynamic fusion message is missing"
            try:
                signature = self._input_signature()
                if signature is None:
                    return False, "final static and dynamic fusion timestamps disagree"
                static_records = signature[1]
                dynamic_records = signature[2]
                fallback_diagnostics = ()
                if self.enable_completion_fallback:
                    static_records, dynamic_records, fallback_diagnostics = (
                        complete_score_records(
                            header_ns,
                            static_records,
                            dynamic_records,
                            self.fallback_observations,
                        )
                    )
                static_rows, dynamic_rows = freeze_score_results(
                    header_ns,
                    static_records,
                    dynamic_records,
                )
                static_message = self._message(header_ns, static_rows)
                dynamic_message = self._message(header_ns, dynamic_rows)
                if self.enable_official:
                    self._claim_official_latch(
                        header_ns, len(static_rows), len(dynamic_rows)
                    )
                # Claim process-local ownership before any first publication.
                # A later exception therefore fails closed instead of sending twice.
                self.published = True
                self.static_shadow_pub.publish(static_message)
                self.dynamic_shadow_pub.publish(dynamic_message)
                if self.enable_official:
                    self.static_official_pub.publish(static_message)
                    self.dynamic_official_pub.publish(dynamic_message)
                for diagnostic in fallback_diagnostics:
                    rospy.logwarn("score completion fallback used: %s", diagnostic)
            except Exception as exc:
                rospy.logerr("final score publication rejected: %s", exc)
                return False, str(exc)
        return True, "final score messages published exactly once"

    def _trigger(self, _request):
        with self.lock:
            phase = self.fleet_phase
            failed = self.failure_latched
        if phase != "COMPLETE" or failed:
            return TriggerResponse(False, "fleet is not successfully complete")
        success, reason = self._finalize(rospy.Time.now().to_nsec())
        return TriggerResponse(success, reason)


def main() -> None:
    rospy.init_node("zhihang_score_adapter", anonymous=False)
    ScoreAdapterNode()
    rospy.spin()


if __name__ == "__main__":
    main()
