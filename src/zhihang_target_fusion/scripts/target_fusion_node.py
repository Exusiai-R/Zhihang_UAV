#!/usr/bin/env python3
"""Source-aware event-time fusion for one or three UAV localizers."""

import json
import math
import threading
import time

import rospy
from std_msgs.msg import Bool, Header, String
from zhihang_perception_msgs.msg import (
    TargetTrack,
    TargetTrackArray,
    WorldObservationArray,
)
from zhihang_runtime_common import WallPeriodicTask

from zhihang_target_fusion.dynamic_tracker import DynamicMeasurement, DynamicTargetTracker
from zhihang_target_fusion.dynamic_continuity import DynamicOutputContinuity
from zhihang_target_fusion.event_time_buffer import EventTimeBuffer
from zhihang_target_fusion.liveness import successful_batch_is_live
from zhihang_target_fusion.output_policy import (
    select_dynamic_outputs,
    select_static_outputs_with_diagnostics,
)
from zhihang_target_fusion.provisional_candidates import ProvisionalCandidateArbiter
from zhihang_target_fusion.semantics import DYNAMIC_CLASS_IDS, STATIC_CLASS_IDS
from zhihang_target_fusion.spatiotemporal_gate import SpatiotemporalMotionGate
from zhihang_target_fusion.static_fusion import StaticMeasurement, StaticTargetFusion


def _stamp_ns(stamp) -> int:
    return int(stamp.secs) * 1_000_000_000 + int(stamp.nsecs)


def _normalized_frame(value: str) -> str:
    return str(value).lstrip("/")


class _SourceHealth:
    def __init__(self, source_id: str) -> None:
        self.source_id = source_id
        self.received_batches = 0
        self.processed_batches = 0
        self.rejected_batches = 0
        self.rejected_sync_batches = 0
        self.last_received_stamp_ns = None
        self.last_received_wall = None
        self.last_processed_stamp_ns = None
        self.last_processed_wall = None
        self.last_error = ""
        self.last_error_blocking = False


class TargetFusionNode:
    def __init__(self) -> None:
        self.world_frame = str(rospy.get_param("~world_frame", "map"))
        self.publish_tentative = bool(rospy.get_param("~publish_tentative", False))
        self.single_scored_target_per_class = bool(rospy.get_param(
            "~single_scored_target_per_class", False))
        self.static_output_cluster_radius_m = float(rospy.get_param(
            "~static_output_cluster_radius_m", 10.0))
        self.static_output_anchor_xy = tuple(float(value) for value in rospy.get_param(
            "~static_output_anchor_xy", [0.0, 0.0]))
        self.static_revisit_score_margin = float(rospy.get_param(
            "~static_revisit_score_margin", 0.08))
        self.static_revisit_covariance_std_m = float(rospy.get_param(
            "~static_revisit_covariance_std_m", 3.0))
        if (
            not math.isfinite(self.static_output_cluster_radius_m)
            or self.static_output_cluster_radius_m <= 0.0
            or len(self.static_output_anchor_xy) != 2
            or not all(math.isfinite(value) for value in self.static_output_anchor_xy)
            or not math.isfinite(self.static_revisit_score_margin)
            or self.static_revisit_score_margin < 0.0
            or not math.isfinite(self.static_revisit_covariance_std_m)
            or self.static_revisit_covariance_std_m <= 0.0
        ):
            raise ValueError("static output selection parameters are invalid")
        accepted = rospy.get_param("~accepted_uav_ids", ["uav0"])
        if not isinstance(accepted, list) or not accepted:
            raise ValueError("accepted_uav_ids must be a non-empty list")
        normalized_ids = tuple(str(value) for value in accepted)
        if any(not value for value in normalized_ids) or len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError("accepted_uav_ids must contain unique non-empty values")
        self.accepted_uav_ids = frozenset(normalized_ids)
        self.static_fusion = StaticTargetFusion(
            distance_gate_m=float(rospy.get_param("~static_distance_gate_m", 2.5)),
            confirm_hits=int(rospy.get_param("~confirm_hits", 3)),
        )
        self.dynamic_tracker = DynamicTargetTracker(
            process_acceleration_std=float(rospy.get_param(
                "~dynamic_process_acceleration_std", 1.5)),
            initial_velocity_std=float(rospy.get_param(
                "~dynamic_initial_velocity_std", 5.0)),
            mahalanobis_gate_sq=float(rospy.get_param(
                "~dynamic_mahalanobis_gate_sq", 9.21)),
            confirm_hits=int(rospy.get_param("~confirm_hits", 3)),
            max_misses=int(rospy.get_param("~dynamic_max_misses", 3)),
            max_coast_sec=float(rospy.get_param("~dynamic_max_coast_sec", 3.0)),
        )
        self.dynamic_output_continuity = DynamicOutputContinuity(
            maximum_reentry_speed_mps=float(rospy.get_param(
                "~dynamic_output_maximum_reentry_speed_mps", 1.5)),
            reentry_slack_m=float(rospy.get_param(
                "~dynamic_output_reentry_slack_m", 12.0)),
        )
        self.spatiotemporal_gate_enabled = bool(rospy.get_param(
            "~spatiotemporal_gate_enabled", True))
        self.spatiotemporal_gate = SpatiotemporalMotionGate(
            cluster_radius_m=float(rospy.get_param(
                "~spatiotemporal_cluster_radius_m", 15.0)),
            min_duration_sec=float(rospy.get_param(
                "~spatiotemporal_min_duration_sec", 3.0)),
            min_duration_by_class_sec=rospy.get_param(
                "~spatiotemporal_min_duration_by_class_sec", {}),
            min_speed_mps=float(rospy.get_param(
                "~spatiotemporal_min_speed_mps", 0.3)),
            max_speed_mps=float(rospy.get_param(
                "~spatiotemporal_max_speed_mps", 2.5)),
            min_straightness=float(rospy.get_param(
                "~spatiotemporal_min_straightness", 0.33)),
            cluster_timeout_sec=float(rospy.get_param(
                "~spatiotemporal_cluster_timeout_sec", 30.0)),
            max_latency_sec=float(rospy.get_param(
                "~spatiotemporal_max_latency_sec", 10.0)),
        )
        self.provisional_candidates = ProvisionalCandidateArbiter(
            normalized_ids,
            enabled_class_ids=tuple(int(value) for value in rospy.get_param(
                "~provisional_candidate_class_ids", [7])),
            required_hits=int(rospy.get_param(
                "~provisional_candidate_required_hits", 2)),
            association_radius_m=float(rospy.get_param(
                "~provisional_candidate_association_radius_m", 8.0)),
            maximum_gap_sec=float(rospy.get_param(
                "~provisional_candidate_maximum_gap_sec", 0.8)),
            ownership_timeout_sec=float(rospy.get_param(
                "~provisional_candidate_ownership_timeout_sec", 6.0)),
            minimum_confidence=float(rospy.get_param(
                "~provisional_candidate_minimum_confidence", 0.25)),
            maximum_covariance_std_m=float(rospy.get_param(
                "~provisional_candidate_maximum_covariance_std_m", 5.0)),
            static_clearance_m=float(rospy.get_param(
                "~provisional_candidate_static_clearance_m", 50.0)),
        )
        self.dynamic_output_min_displacement_m = float(rospy.get_param(
            "~dynamic_output_min_displacement_m", 0.0))
        raw_class_displacement = rospy.get_param(
            "~dynamic_output_min_displacement_by_class_m", {})
        if not isinstance(raw_class_displacement, dict):
            raise ValueError(
                "dynamic_output_min_displacement_by_class_m must be a mapping")
        self.dynamic_output_min_displacement_by_class_m = {
            str(name): float(value)
            for name, value in raw_class_displacement.items()
        }
        self.dynamic_output_max_average_speed_mps = float(rospy.get_param(
            "~dynamic_output_max_average_speed_mps", 2.5))
        raw_class_max_average_speed = rospy.get_param(
            "~dynamic_output_max_average_speed_by_class_mps", {})
        if not isinstance(raw_class_max_average_speed, dict):
            raise ValueError(
                "dynamic_output_max_average_speed_by_class_mps must be a mapping")
        self.dynamic_output_max_average_speed_by_class_mps = {
            str(name): float(value)
            for name, value in raw_class_max_average_speed.items()
        }
        self.dynamic_output_max_instantaneous_speed_mps = float(rospy.get_param(
            "~dynamic_output_max_instantaneous_speed_mps", 3.0))
        raw_class_max_instantaneous_speed = rospy.get_param(
            "~dynamic_output_max_instantaneous_speed_by_class_mps", {})
        if not isinstance(raw_class_max_instantaneous_speed, dict):
            raise ValueError(
                "dynamic_output_max_instantaneous_speed_by_class_mps must be a mapping")
        self.dynamic_output_max_instantaneous_speed_by_class_mps = {
            str(name): float(value)
            for name, value in raw_class_max_instantaneous_speed.items()
        }
        self.dynamic_output_min_average_speed_mps = float(rospy.get_param(
            "~dynamic_output_min_average_speed_mps", 0.0))
        raw_class_min_speed = rospy.get_param(
            "~dynamic_output_min_average_speed_by_class_mps", {})
        if not isinstance(raw_class_min_speed, dict):
            raise ValueError(
                "dynamic_output_min_average_speed_by_class_mps must be a mapping")
        self.dynamic_output_min_average_speed_by_class_mps = {
            str(name): float(value)
            for name, value in raw_class_min_speed.items()
        }
        raw_class_min_hits = rospy.get_param(
            "~dynamic_output_min_hits_by_class", {})
        if not isinstance(raw_class_min_hits, dict):
            raise ValueError(
                "dynamic_output_min_hits_by_class must be a mapping")
        self.dynamic_output_min_hits_by_class = {
            str(name): int(value)
            for name, value in raw_class_min_hits.items()
        }
        self.dynamic_output_static_clearance_m = float(rospy.get_param(
            "~dynamic_output_static_clearance_m", 15.0))
        if (
            not math.isfinite(self.dynamic_output_min_displacement_m)
            or self.dynamic_output_min_displacement_m < 0.0
            or not math.isfinite(self.dynamic_output_min_average_speed_mps)
            or self.dynamic_output_min_average_speed_mps < 0.0
            or any(
                not name
                or not math.isfinite(value)
                or value < 0.0
                for name, value
                in self.dynamic_output_min_displacement_by_class_m.items()
            )
            or any(
                not name
                or not math.isfinite(value)
                or value < 0.0
                for name, value
                in self.dynamic_output_min_average_speed_by_class_mps.items()
            )
            or any(
                not name
                or isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
                for name, value
                in self.dynamic_output_min_hits_by_class.items()
            )
            or not math.isfinite(self.dynamic_output_max_average_speed_mps)
            or self.dynamic_output_max_average_speed_mps <= 0.0
            or any(
                not name
                or not math.isfinite(value)
                or value <= 0.0
                for name, value
                in self.dynamic_output_max_average_speed_by_class_mps.items()
            )
            or not math.isfinite(
                self.dynamic_output_max_instantaneous_speed_mps)
            or self.dynamic_output_max_instantaneous_speed_mps <= 0.0
            or any(
                not name
                or not math.isfinite(value)
                or value <= 0.0
                for name, value
                in self.dynamic_output_max_instantaneous_speed_by_class_mps.items()
            )
            or not math.isfinite(self.dynamic_output_static_clearance_m)
            or self.dynamic_output_static_clearance_m < 0.0
        ):
            raise ValueError("dynamic output selection parameters are invalid")
        self.liveness_timeout_sec = float(rospy.get_param(
            "~liveness_timeout_sec", 2.0))
        self.event_time_max_wait_sec = float(rospy.get_param(
            "~event_time_max_wait_sec", 1.5))
        if (
            not math.isfinite(self.liveness_timeout_sec)
            or self.liveness_timeout_sec <= 0.0
            or not math.isfinite(self.event_time_max_wait_sec)
            or self.event_time_max_wait_sec <= 0.0
        ):
            raise ValueError("fusion liveness and event wait must be positive")

        source_specs = self._source_specs(normalized_ids)
        self.source_health = {
            source_id: _SourceHealth(source_id) for source_id in normalized_ids
        }
        self.event_buffer = EventTimeBuffer(
            normalized_ids, max_wait_sec=self.event_time_max_wait_sec)
        self.lock = threading.Lock()
        self.shutdown_lock = threading.Lock()
        self.shutdown_started = False
        self.fatal_task_error = False
        self.processed_batches = 0
        self.rejected_batches = 0
        self.rejected_sync_batches = 0
        self.last_batch_stamp_ns = None
        self.last_batch_wall = None
        self.last_error = ""
        self.static_selection_diagnostics = ()

        self.static_pub = rospy.Publisher(
            rospy.get_param("~static_targets_topic", "/team/fusion/static_targets"),
            TargetTrackArray,
            queue_size=2,
            latch=True,
        )
        self.dynamic_pub = rospy.Publisher(
            rospy.get_param("~dynamic_tracks_topic", "/team/fusion/dynamic_tracks"),
            TargetTrackArray,
            queue_size=2,
            latch=True,
        )
        self.static_revisit_pub = rospy.Publisher(
            rospy.get_param(
                "~static_revisit_topic", "/team/fusion/static_revisit_candidates"),
            TargetTrackArray,
            queue_size=2,
            latch=True,
        )
        self.status_pub = rospy.Publisher(
            rospy.get_param("~status_topic", "/team/fusion/status"),
            String,
            queue_size=1,
            latch=True,
        )
        self.ready_pub = rospy.Publisher(
            rospy.get_param("~ready_topic", "/team/fusion/ready"),
            Bool,
            queue_size=1,
            latch=True,
        )
        self.ready_pub.publish(Bool(data=False))
        self.source_status_pubs = {}
        self.source_ready_pubs = {}
        self.provisional_candidate_pubs = {}
        self.subscribers = []
        for spec in source_specs:
            source_id = spec["uav_id"]
            self.source_status_pubs[source_id] = rospy.Publisher(
                spec["status_topic"], String, queue_size=1, latch=True)
            self.source_ready_pubs[source_id] = rospy.Publisher(
                spec["ready_topic"], Bool, queue_size=1, latch=True)
            self.provisional_candidate_pubs[source_id] = rospy.Publisher(
                "/team/fusion/{}/dynamic_candidates".format(source_id),
                TargetTrackArray, queue_size=1, latch=True)
            self.source_ready_pubs[source_id].publish(Bool(data=False))
            self.subscribers.append(rospy.Subscriber(
                spec["topic"],
                WorldObservationArray,
                self._batch_cb,
                callback_args=source_id,
                queue_size=4,
                tcp_nodelay=True,
            ))
        self.drain_task = WallPeriodicTask(
            0.05,
            lambda: self._drain_timer(None),
            name="zhihang_fusion_drain",
            on_error=self._wall_task_error,
        )
        self.status_task = WallPeriodicTask(
            0.5,
            lambda: self._status_timer(None),
            name="zhihang_fusion_status",
            on_error=self._wall_task_error,
        )
        self.drain_task.start()
        self.status_task.start()
        rospy.on_shutdown(self.shutdown)

    def _source_specs(self, accepted_ids):
        configured = rospy.get_param("~observation_sources", None)
        if configured is None:
            if len(accepted_ids) != 1:
                raise ValueError(
                    "observation_sources is required when accepting multiple UAVs")
            source_id = accepted_ids[0]
            return ({
                "uav_id": source_id,
                "topic": rospy.get_param(
                    "~observation_batches_topic",
                    "/team/localization/{}/observation_batches".format(source_id)),
                "status_topic": "/team/fusion/{}/status".format(source_id),
                "ready_topic": "/team/fusion/{}/ready".format(source_id),
            },)
        if not isinstance(configured, list) or len(configured) != len(accepted_ids):
            raise ValueError("observation_sources must contain one entry per accepted UAV")
        result = []
        for raw in configured:
            if not isinstance(raw, dict):
                raise ValueError("observation source entries must be mappings")
            source_id = str(raw.get("uav_id", ""))
            topic = str(raw.get("topic", ""))
            if not source_id or not topic:
                raise ValueError("observation source uav_id and topic are required")
            result.append({
                "uav_id": source_id,
                "topic": topic,
                "status_topic": str(raw.get(
                    "status_topic", "/team/fusion/{}/status".format(source_id))),
                "ready_topic": str(raw.get(
                    "ready_topic", "/team/fusion/{}/ready".format(source_id))),
            })
        ids = tuple(item["uav_id"] for item in result)
        topics = tuple(item["topic"] for item in result)
        if set(ids) != set(accepted_ids) or len(set(ids)) != len(ids):
            raise ValueError("observation source IDs must equal accepted_uav_ids")
        if len(set(topics)) != len(topics):
            raise ValueError("observation source topics must be unique")
        return tuple(result)

    def _batch_cb(self, msg: WorldObservationArray, declared_source_id: str) -> None:
        now = time.monotonic()
        stamp_ns = _stamp_ns(msg.header.stamp)
        publications = []
        with self.lock:
            with self.shutdown_lock:
                if self.shutdown_started or self.fatal_task_error:
                    return
            health = self.source_health[declared_source_id]
            health.received_batches += 1
            health.last_received_wall = now
            if msg.uav_id != declared_source_id:
                self._reject_locked(
                    health, "batch uav_id disagrees with its subscribed source")
            elif not msg.sync_valid:
                self.rejected_sync_batches += 1
                health.rejected_sync_batches += 1
                self._reject_locked(
                    health, "localization batch is not time-synchronized",
                    increment_global=False,
                    blocking=False,
                )
            elif stamp_ns <= 0:
                self._reject_locked(health, "fusion batch timestamp must be positive")
            else:
                try:
                    static_items, dynamic_items = self._measurements(
                        msg, stamp_ns, declared_source_id)
                    self.event_buffer.push(
                        declared_source_id,
                        stamp_ns,
                        (msg, static_items, dynamic_items),
                        received_monotonic=now,
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    self._reject_locked(health, str(exc))
                else:
                    health.last_received_stamp_ns = stamp_ns
                    health.last_error = ""
                    publications = self._drain_locked(now)
            # Keep publication in the same critical section as event-time
            # draining. Subscriber callbacks run concurrently in rospy; if
            # publishing happens after releasing this lock, a newer callback
            # can publish before an older one even though the fusion core
            # processed them in the correct order.
            self._publish_outputs(publications)
        self._publish_status()

    def _reject_locked(
        self,
        health,
        reason: str,
        increment_global: bool = True,
        blocking: bool = True,
    ) -> None:
        if increment_global:
            self.rejected_batches += 1
        health.rejected_batches += 1
        health.last_error = str(reason)
        health.last_error_blocking = bool(blocking)
        self.last_error = "{}: {}".format(health.source_id, reason)

    def _measurements(self, msg, stamp_ns: int, source_id: str):
        if source_id not in self.accepted_uav_ids:
            raise ValueError("observation batch came from an unaccepted UAV")
        if _normalized_frame(msg.header.frame_id) != _normalized_frame(self.world_frame):
            raise ValueError("observation batch is not in the configured world frame")
        if len(msg.observations) + int(msg.rejected_count) > int(msg.input_detection_count):
            raise ValueError("observation batch counts are inconsistent")
        static_measurements = []
        dynamic_measurements = []
        for observation in msg.observations:
            if observation.uav_id != source_id:
                raise ValueError("observation UAV ID disagrees with its batch")
            common = (
                stamp_ns,
                int(observation.class_id),
                str(observation.class_name),
                (float(observation.position_enu.x), float(observation.position_enu.y)),
                tuple(float(value) for value in observation.covariance_xy),
                float(observation.confidence),
                source_id,
            )
            if int(observation.class_id) in STATIC_CLASS_IDS:
                static_measurements.append(StaticMeasurement.create(*common))
            elif int(observation.class_id) in DYNAMIC_CLASS_IDS:
                dynamic_measurements.append(DynamicMeasurement.create(*common))
            else:
                raise ValueError("observation class ID is outside the eight-class contract")
        return tuple(static_measurements), tuple(dynamic_measurements)

    def _drain_timer(self, _event) -> None:
        with self.lock:
            with self.shutdown_lock:
                if self.shutdown_started or self.fatal_task_error:
                    return
            publications = self._drain_locked(time.monotonic())
            self._publish_outputs(publications)
        if publications:
            self._publish_status()

    def _drain_locked(self, now):
        publications = []
        while True:
            group = self.event_buffer.pop_ready_group(now=now)
            if not group:
                break
            stamp_ns = group[0].stamp_ns
            static_measurements = []
            dynamic_measurements = []
            for event in group:
                _, static_items, dynamic_items = event.value
                static_measurements.extend(static_items)
                dynamic_measurements.extend(dynamic_items)
            try:
                static_tracks = self.static_fusion.step(stamp_ns, static_measurements)
                if self.single_scored_target_per_class:
                    static_tracks, self.static_selection_diagnostics = (
                        select_static_outputs_with_diagnostics(
                            static_tracks,
                            cluster_radius_m=self.static_output_cluster_radius_m,
                            anchor_xy=self.static_output_anchor_xy,
                            revisit_margin=self.static_revisit_score_margin,
                            revisit_covariance_std_m=(
                                self.static_revisit_covariance_std_m),
                        ))
                provisional = self.provisional_candidates.update(
                    stamp_ns, dynamic_measurements, static_tracks)
                if self.spatiotemporal_gate_enabled:
                    dynamic_measurements = self.spatiotemporal_gate.filter(
                        stamp_ns, dynamic_measurements)
                dynamic_tracks = self.dynamic_tracker.step(stamp_ns, dynamic_measurements)
                if self.single_scored_target_per_class:
                    dynamic_tracks = select_dynamic_outputs(
                        dynamic_tracks,
                        min_displacement_m=self.dynamic_output_min_displacement_m,
                        min_displacement_by_class_m=(
                            self.dynamic_output_min_displacement_by_class_m),
                        max_average_speed_mps=(
                            self.dynamic_output_max_average_speed_mps),
                        max_average_speed_by_class_mps=(
                            self.dynamic_output_max_average_speed_by_class_mps),
                        max_instantaneous_speed_mps=(
                            self.dynamic_output_max_instantaneous_speed_mps),
                        max_instantaneous_speed_by_class_mps=(
                            self.dynamic_output_max_instantaneous_speed_by_class_mps),
                        min_average_speed_mps=(
                            self.dynamic_output_min_average_speed_mps),
                        min_average_speed_by_class_mps=(
                            self.dynamic_output_min_average_speed_by_class_mps),
                        min_hits_by_class=(
                            self.dynamic_output_min_hits_by_class),
                        static_snapshots=static_tracks,
                        static_clearance_m=self.dynamic_output_static_clearance_m,
                    )
                    dynamic_tracks = self.dynamic_output_continuity.filter(
                        dynamic_tracks)
            except (TypeError, ValueError) as exc:
                self.rejected_batches += len(group)
                self.last_error = "event-time fusion failed: {}".format(exc)
                for event in group:
                    health = self.source_health[event.source_id]
                    health.rejected_batches += 1
                    health.last_error = self.last_error
                    health.last_error_blocking = True
                continue
            wall = time.monotonic()
            for event in group:
                health = self.source_health[event.source_id]
                health.processed_batches += 1
                health.last_processed_stamp_ns = stamp_ns
                health.last_processed_wall = wall
                health.last_error = ""
                health.last_error_blocking = False
            self.processed_batches += len(group)
            self.last_batch_stamp_ns = stamp_ns
            self.last_batch_wall = wall
            self.last_error = ""
            source_msg = group[-1].value[0]
            publications.append((
                self._static_message(source_msg, static_tracks),
                self._dynamic_message(source_msg, dynamic_tracks),
                self._static_revisit_message(
                    source_msg, static_tracks, self.static_selection_diagnostics),
                {
                    source_id: self._provisional_message(source_msg, rows)
                    for source_id, rows in provisional.items()
                },
            ))
        return publications

    def _header(self, source):
        header = Header()
        header.seq = source.header.seq
        header.stamp = source.header.stamp
        header.frame_id = self.world_frame
        return header

    def _static_message(self, source, snapshots) -> TargetTrackArray:
        output = TargetTrackArray()
        output.header = self._header(source)
        for snapshot in snapshots:
            if not self.publish_tentative and not snapshot.confirmed:
                continue
            track = TargetTrack()
            track.track_id = snapshot.track_id
            track.class_id = snapshot.class_id
            track.class_name = snapshot.class_name
            track.confidence = snapshot.confidence
            track.position_enu.x = snapshot.position_xy[0]
            track.position_enu.y = snapshot.position_xy[1]
            track.position_enu.z = 0.0
            track.first_position_enu = track.position_enu
            track.last_observed_position_enu = track.position_enu
            track.covariance_xy = list(snapshot.covariance_xy)
            track.first_seen_ns = snapshot.first_stamp_ns
            track.last_seen_ns = snapshot.last_stamp_ns
            track.hit_count = snapshot.hits
            track.miss_count = 0
            track.state = 1 if snapshot.confirmed else 0
            output.tracks.append(track)
        return output

    def _dynamic_message(self, source, snapshots) -> TargetTrackArray:
        output = TargetTrackArray()
        output.header = self._header(source)
        for snapshot in snapshots:
            if not self.publish_tentative and not snapshot.confirmed:
                continue
            track = TargetTrack()
            track.track_id = snapshot.track_id
            track.class_id = snapshot.class_id
            track.class_name = snapshot.class_name
            track.confidence = snapshot.confidence
            track.position_enu.x = snapshot.position_xy[0]
            track.position_enu.y = snapshot.position_xy[1]
            track.position_enu.z = 0.0
            track.first_position_enu.x = snapshot.first_position_xy[0]
            track.first_position_enu.y = snapshot.first_position_xy[1]
            track.first_position_enu.z = 0.0
            track.last_observed_position_enu.x = snapshot.last_observed_position_xy[0]
            track.last_observed_position_enu.y = snapshot.last_observed_position_xy[1]
            track.last_observed_position_enu.z = 0.0
            track.velocity_enu.x = snapshot.velocity_xy[0]
            track.velocity_enu.y = snapshot.velocity_xy[1]
            track.velocity_enu.z = 0.0
            covariance = snapshot.covariance
            track.covariance_xy = [
                covariance[0], covariance[1], covariance[4], covariance[5]]
            track.first_seen_ns = snapshot.first_stamp_ns
            track.last_seen_ns = snapshot.last_observation_stamp_ns
            track.hit_count = snapshot.hits
            track.miss_count = snapshot.misses
            track.state = 2 if snapshot.confirmed and snapshot.misses else (
                1 if snapshot.confirmed else 0)
            output.tracks.append(track)
        return output

    def _static_revisit_message(
            self, source, snapshots, diagnostics) -> TargetTrackArray:
        """Publish only unresolved selected hypotheses on a private topic.

        This contains no simulator truth.  It is derived solely from detector
        support, confidence, source diversity and fused covariance, and never
        enters an official scoring message.
        """
        unresolved = {
            int(row.class_id) for row in diagnostics if row.needs_revisit
        }
        return self._static_message(
            source,
            tuple(row for row in snapshots if int(row.class_id) in unresolved),
        )

    def _provisional_message(self, source, candidates) -> TargetTrackArray:
        output = TargetTrackArray()
        output.header = self._header(source)
        for row in candidates:
            track = TargetTrack()
            track.track_id = 10000 + int(row.class_id)
            track.class_id = row.class_id
            track.class_name = row.class_name
            track.confidence = row.confidence
            track.position_enu.x = row.position_xy[0]
            track.position_enu.y = row.position_xy[1]
            track.position_enu.z = 0.0
            track.first_position_enu = track.position_enu
            track.last_observed_position_enu = track.position_enu
            track.covariance_xy = list(row.covariance_xy)
            track.first_seen_ns = row.first_stamp_ns
            track.last_seen_ns = row.last_stamp_ns
            track.hit_count = row.hits
            track.miss_count = 0
            track.state = 0
            output.tracks.append(track)
        return output

    def _publish_outputs(self, publications) -> None:
        for static_message, dynamic_message, revisit_message, provisional in publications:
            self.static_pub.publish(static_message)
            self.dynamic_pub.publish(dynamic_message)
            self.static_revisit_pub.publish(revisit_message)
            for source_id, message in provisional.items():
                self.provisional_candidate_pubs[source_id].publish(message)

    def _status_timer(self, _event) -> None:
        self._publish_status()

    def _publish_status(self) -> None:
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
        now = time.monotonic()
        source_payloads = {}
        with self.lock:
            for source_id in sorted(self.source_health):
                health = self.source_health[source_id]
                age = (
                    None if health.last_processed_wall is None
                    else max(0.0, now - health.last_processed_wall))
                # A rejected/unsynchronised frame is not fused, but it must not
                # turn one recent successful stream into a false liveness
                # outage.  Sustained rejection still fails closed when the
                # last successfully processed batch exceeds the timeout.
                ready = successful_batch_is_live(
                    processed_batches=health.processed_batches,
                    last_processed_wall=health.last_processed_wall,
                    now=now,
                    timeout_sec=self.liveness_timeout_sec,
                ) and not health.last_error_blocking
                source_payloads[source_id] = {
                    "last_error": health.last_error,
                    "last_error_blocking": health.last_error_blocking,
                    "last_processed_age_sec": age,
                    "last_processed_stamp_ns": health.last_processed_stamp_ns,
                    "last_received_stamp_ns": health.last_received_stamp_ns,
                    "processed_batches": health.processed_batches,
                    "ready": ready,
                    "received_batches": health.received_batches,
                    "rejected_batches": health.rejected_batches,
                    "rejected_sync_batches": health.rejected_sync_batches,
                    "uav_id": source_id,
                }
            global_ready = all(
                payload["ready"] for payload in source_payloads.values())
            event_stats = self.event_buffer.stats
            batch_age = (
                None if self.last_batch_wall is None
                else max(0.0, now - self.last_batch_wall))
            payload = {
                "dynamic_confirmed": len(self.dynamic_tracker.export_snapshot()),
                "dynamic_output_continuity_rejected": (
                    self.dynamic_output_continuity.rejected),
                "dynamic_total": len(self.dynamic_tracker),
                "event_buffer_dropped_late": event_stats.dropped_late,
                "event_buffer_pending": event_stats.pending,
                "event_time_max_wait_sec": self.event_time_max_wait_sec,
                "last_batch_age_sec": batch_age,
                "last_batch_stamp_ns": self.last_batch_stamp_ns,
                "last_error": self.last_error,
                "processed_batches": self.processed_batches,
                "ready": global_ready,
                "rejected_batches": self.rejected_batches,
                "rejected_sync_batches": self.rejected_sync_batches,
                "sources": source_payloads,
                "static_confirmed": len(self.static_fusion.export_snapshot()),
                "static_selection": [
                    {
                        "candidate_count": row.candidate_count,
                        "class_id": row.class_id,
                        "component_count": row.component_count,
                        "covariance_std_m": row.covariance_std_m,
                        "mean_confidence": row.mean_confidence,
                        "needs_revisit": row.needs_revisit,
                        "score_margin": row.score_margin,
                        "selected_internal_track_id": (
                            row.selected_internal_track_id),
                        "selected_score": row.selected_score,
                        "source_count": row.source_count,
                        "support_hits": row.support_hits,
                    }
                    for row in self.static_selection_diagnostics
                ],
                "static_total": len(self.static_fusion),
            }
        with self.shutdown_lock:
            if self.shutdown_started or self.fatal_task_error:
                return
            for source_id, source_payload in source_payloads.items():
                self.source_ready_pubs[source_id].publish(
                    Bool(data=source_payload["ready"]))
                self.source_status_pubs[source_id].publish(
                    String(data=json.dumps(source_payload, sort_keys=True)))
            self.ready_pub.publish(Bool(data=global_ready))
            self.status_pub.publish(String(data=json.dumps(payload, sort_keys=True)))

    def _wall_task_error(self, error: BaseException) -> None:
        rospy.logfatal("fusion wall-clock task stopped: %s", error)
        message = "wall-clock fusion task stopped: {}".format(error)
        with self.lock:
            with self.shutdown_lock:
                self.fatal_task_error = True
                self.last_error = message
                for health in self.source_health.values():
                    health.last_error = message
                    health.last_error_blocking = True
                if not self.shutdown_started:
                    for publisher in self.source_ready_pubs.values():
                        publisher.publish(Bool(data=False))
                    self.ready_pub.publish(Bool(data=False))
        for task_name in ("drain_task", "status_task"):
            task = getattr(self, task_name, None)
            if task is not None:
                task.request_stop()

    def shutdown(self) -> None:
        with self.shutdown_lock:
            if self.shutdown_started:
                return
            self.shutdown_started = True
            for publisher in self.source_ready_pubs.values():
                publisher.publish(Bool(data=False))
            self.ready_pub.publish(Bool(data=False))
        tasks = tuple(
            task
            for task in (
                getattr(self, "drain_task", None),
                getattr(self, "status_task", None),
            )
            if task is not None
        )
        for task in tasks:
            task.request_stop()
        for task in tasks:
            if not task.close(2.0):
                rospy.logerr("fusion wall-clock task did not stop: %s", task)
        for publisher in self.source_ready_pubs.values():
            publisher.publish(Bool(data=False))
        self.ready_pub.publish(Bool(data=False))


def main() -> None:
    rospy.init_node("zhihang_target_fusion")
    TargetFusionNode()
    rospy.spin()


if __name__ == "__main__":
    main()
