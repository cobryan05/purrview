"""db_server routes for presence history: heatmaps, paths and camera poses.

Writes come from the watcher (`/record`, pose open/ref); reads from the Activity view.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response

from apps.helpers.consts import ApiTags, JsonValues
from apps.helpers.db.types import (
    CameraPoseRead,
    HeatmapBucketWrite,
    HeatmapSegmentRead,
    PresencePathRead,
    PresencePathWrite,
    PresenceSummaryRow,
)
from apps.helpers.presence import codec
from apps.helpers.types import Payload, StatusResponse

logger = logging.getLogger(__name__)


class RecordPresenceRequest(Payload):
    buckets: List[HeatmapBucketWrite] = []
    paths: List[PresencePathWrite] = []


class RecordPresenceResponse(StatusResponse):
    written_buckets: int = 0
    written_paths: int = 0


class PresenceHeatmapResponse(StatusResponse):
    segments: List[HeatmapSegmentRead] = []
    #: Every camera position that overlaps the range, including ones with no data —
    #: the reader warns when there is more than one.
    poses: List[CameraPoseRead] = []


class PresencePathsResponse(StatusResponse):
    paths: List[PresencePathRead] = []
    poses: List[CameraPoseRead] = []


class PresenceSummaryResponse(StatusResponse):
    rows: List[PresenceSummaryRow] = []


class CameraPosesResponse(StatusResponse):
    poses: List[CameraPoseRead] = []


class CameraPoseResponse(StatusResponse):
    pose: Optional[CameraPoseRead] = None


class PoseRefPayload(Payload):
    regime: str
    jpeg_b64: str
    width: int = 0
    height: int = 0
    captured_at: Optional[datetime] = None


class OpenCameraPoseRequest(Payload):
    source_uuid: str
    started_at: datetime
    detection: Dict[str, Any] = {}
    ref: Optional[PoseRefPayload] = None


def register_presence_routes(app: FastAPI, manager: Any) -> None:
    @app.post(
        "/api/presence/record",
        response_model=RecordPresenceResponse,
        tags=[ApiTags.PRESENCE],
        operation_id="record_presence",
    )
    async def record_presence(payload: RecordPresenceRequest) -> RecordPresenceResponse:
        try:
            buckets, paths = await manager.record_presence(payload.buckets, payload.paths)
            return RecordPresenceResponse(status=JsonValues.SUCCESS, written_buckets=buckets, written_paths=paths)
        except Exception as e:
            logger.error(e, exc_info=True)
            return RecordPresenceResponse(status=JsonValues.FAILURE, message=str(e))

    @app.get(
        "/api/presence/heatmap",
        response_model=PresenceHeatmapResponse,
        tags=[ApiTags.PRESENCE],
        operation_id="get_presence_heatmap",
    )
    async def get_presence_heatmap(
        source_uuid: str,
        label_uuid: str,
        start: datetime,
        end: datetime,
        include_descendants: bool = Query(True),
    ) -> PresenceHeatmapResponse:
        try:
            segments = await manager.presence_heatmap(source_uuid, label_uuid, include_descendants, start, end)
            poses = await manager.list_camera_poses(source_uuid, start, end)
            return PresenceHeatmapResponse(status=JsonValues.SUCCESS, segments=segments, poses=poses)
        except Exception as e:
            logger.error(e, exc_info=True)
            return PresenceHeatmapResponse(status=JsonValues.FAILURE, message=str(e))

    @app.get(
        "/api/presence/paths",
        response_model=PresencePathsResponse,
        tags=[ApiTags.PRESENCE],
        operation_id="get_presence_paths",
    )
    async def get_presence_paths(
        source_uuid: str,
        label_uuid: str,
        start: datetime,
        end: datetime,
        include_descendants: bool = Query(True),
        limit: int = Query(300, ge=1, le=5000),
    ) -> PresencePathsResponse:
        try:
            paths = await manager.presence_paths(source_uuid, label_uuid, include_descendants, start, end, limit)
            poses = await manager.list_camera_poses(source_uuid, start, end)
            return PresencePathsResponse(status=JsonValues.SUCCESS, paths=paths, poses=poses)
        except Exception as e:
            logger.error(e, exc_info=True)
            return PresencePathsResponse(status=JsonValues.FAILURE, message=str(e))

    @app.get(
        "/api/presence/summary",
        response_model=PresenceSummaryResponse,
        tags=[ApiTags.PRESENCE],
        operation_id="get_presence_summary",
    )
    async def get_presence_summary(start: datetime, end: datetime) -> PresenceSummaryResponse:
        try:
            return PresenceSummaryResponse(status=JsonValues.SUCCESS, rows=await manager.presence_summary(start, end))
        except Exception as e:
            logger.error(e, exc_info=True)
            return PresenceSummaryResponse(status=JsonValues.FAILURE, message=str(e))

    @app.get(
        "/api/presence/poses",
        response_model=CameraPosesResponse,
        tags=[ApiTags.PRESENCE],
        operation_id="list_camera_poses",
    )
    async def list_camera_poses(
        source_uuid: str, start: Optional[datetime] = None, end: Optional[datetime] = None
    ) -> CameraPosesResponse:
        try:
            poses = await manager.list_camera_poses(source_uuid, start, end)
            return CameraPosesResponse(status=JsonValues.SUCCESS, poses=poses)
        except Exception as e:
            logger.error(e, exc_info=True)
            return CameraPosesResponse(status=JsonValues.FAILURE, message=str(e))

    @app.get(
        "/api/presence/poses/current/{source_uuid}",
        response_model=CameraPoseResponse,
        tags=[ApiTags.PRESENCE],
        operation_id="get_current_camera_pose",
    )
    async def get_current_camera_pose(source_uuid: str) -> CameraPoseResponse:
        try:
            return CameraPoseResponse(status=JsonValues.SUCCESS, pose=await manager.current_camera_pose(source_uuid))
        except Exception as e:
            logger.error(e, exc_info=True)
            return CameraPoseResponse(status=JsonValues.FAILURE, message=str(e))

    @app.post(
        "/api/presence/poses",
        response_model=CameraPoseResponse,
        tags=[ApiTags.PRESENCE],
        operation_id="open_camera_pose",
    )
    async def open_camera_pose(payload: OpenCameraPoseRequest) -> CameraPoseResponse:
        try:
            ref = None
            if payload.ref is not None:
                ref = (payload.ref.regime, codec.unb64(payload.ref.jpeg_b64), payload.ref.width, payload.ref.height)
            pose = await manager.open_camera_pose(payload.source_uuid, payload.started_at, payload.detection, ref)
            return CameraPoseResponse(status=JsonValues.SUCCESS, pose=pose)
        except Exception as e:
            logger.error(e, exc_info=True)
            return CameraPoseResponse(status=JsonValues.FAILURE, message=str(e))

    @app.get(
        "/api/presence/poses/{pose_uuid}/ref",
        tags=[ApiTags.PRESENCE],
        operation_id="get_camera_pose_ref",
    )
    async def get_camera_pose_ref(pose_uuid: str, regime: Optional[str] = None):
        jpeg = await manager.camera_pose_ref(pose_uuid, regime)
        if jpeg is None:
            raise HTTPException(status_code=404, detail="No reference frame for this camera position")
        # A ref is replaced in place as the view drifts, so it must not be cached for long.
        return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "max-age=300"})

    @app.put(
        "/api/presence/poses/{pose_uuid}/ref",
        response_model=StatusResponse,
        tags=[ApiTags.PRESENCE],
        operation_id="put_camera_pose_ref",
    )
    async def put_camera_pose_ref(pose_uuid: str, payload: PoseRefPayload) -> StatusResponse:
        try:
            ok = await manager.put_camera_pose_ref(
                pose_uuid,
                payload.regime,
                codec.unb64(payload.jpeg_b64),
                payload.width,
                payload.height,
                payload.captured_at or datetime.now(timezone.utc),
            )
            if not ok:
                return StatusResponse(status=JsonValues.FAILURE, message="Camera position not found")
            return StatusResponse(status=JsonValues.SUCCESS)
        except Exception as e:
            logger.error(e, exc_info=True)
            return StatusResponse(status=JsonValues.FAILURE, message=str(e))

    @app.post(
        "/api/presence/poses/{pose_uuid}/dismiss",
        response_model=CameraPoseResponse,
        tags=[ApiTags.PRESENCE],
        operation_id="dismiss_camera_pose",
    )
    async def dismiss_camera_pose(pose_uuid: str) -> CameraPoseResponse:
        """Declare a detected move false: merge this position into the one before it."""
        try:
            pose = await manager.dismiss_camera_pose(pose_uuid)
            if pose is None:
                return CameraPoseResponse(status=JsonValues.FAILURE, message="Camera position not found")
            return CameraPoseResponse(status=JsonValues.SUCCESS, pose=pose)
        except ValueError as e:
            return CameraPoseResponse(status=JsonValues.FAILURE, message=str(e))
        except Exception as e:
            logger.error(e, exc_info=True)
            return CameraPoseResponse(status=JsonValues.FAILURE, message=str(e))
