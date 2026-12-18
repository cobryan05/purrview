"""presence heatmaps paths and camera poses

Revision ID: c3b7b0b18a51
Revises: bbd84526644c
Create Date: 2026-12-09 16:04:15.547781

"""

from typing import Sequence, Union

import sqlalchemy as sa
import sqlmodel
from alembic import op

import apps.helpers.db.types

# revision identifiers, used by Alembic.
revision: str = "c3b7b0b18a51"
down_revision: Union[str, None] = "bbd84526644c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "camera_poses",
        sa.Column("uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("source_uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("started_at", apps.helpers.db.types.UtcDateTime(timezone=True), nullable=False),
        sa.Column("ended_at", apps.helpers.db.types.UtcDateTime(timezone=True), nullable=True),
        sa.Column("detection_json", sa.JSON(), nullable=True),
        sa.Column("merged_into", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.ForeignKeyConstraint(["source_uuid"], ["sources.uuid"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("uuid"),
    )
    with op.batch_alter_table("camera_poses", schema=None) as batch_op:
        batch_op.create_index("ix_camera_poses_source_started", ["source_uuid", "started_at"], unique=False)

    op.create_table(
        "presence_heatmaps",
        sa.Column("source_uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("label_uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("pose_uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("bucket_start", apps.helpers.db.types.UtcDateTime(timezone=True), nullable=False),
        sa.Column("bucket_s", sa.Integer(), nullable=False),
        sa.Column("total_s", sa.Float(), nullable=False),
        sa.Column("grid", sa.LargeBinary(), nullable=False),
        sa.ForeignKeyConstraint(["source_uuid"], ["sources.uuid"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("source_uuid", "label_uuid", "pose_uuid", "bucket_start", "bucket_s"),
    )
    with op.batch_alter_table("presence_heatmaps", schema=None) as batch_op:
        batch_op.create_index("ix_presence_heatmaps_label_bucket", ["label_uuid", "bucket_start"], unique=False)

    op.create_table(
        "presence_paths",
        sa.Column("uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("source_uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("label_uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("pose_uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("started_at", apps.helpers.db.types.UtcDateTime(timezone=True), nullable=False),
        sa.Column("ended_at", apps.helpers.db.types.UtcDateTime(timezone=True), nullable=False),
        sa.Column("point_count", sa.Integer(), nullable=False),
        sa.Column("points", sa.LargeBinary(), nullable=False),
        sa.ForeignKeyConstraint(["source_uuid"], ["sources.uuid"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("uuid"),
    )
    with op.batch_alter_table("presence_paths", schema=None) as batch_op:
        batch_op.create_index("ix_presence_paths_label_started", ["label_uuid", "started_at"], unique=False)
        batch_op.create_index("ix_presence_paths_source_started", ["source_uuid", "started_at"], unique=False)

    op.create_table(
        "camera_pose_refs",
        sa.Column("pose_uuid", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("regime", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("captured_at", apps.helpers.db.types.UtcDateTime(timezone=True), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("jpeg", sa.LargeBinary(), nullable=False),
        sa.ForeignKeyConstraint(["pose_uuid"], ["camera_poses.uuid"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("pose_uuid", "regime"),
    )
    with op.batch_alter_table("watch_profiles", schema=None) as batch_op:
        batch_op.add_column(sa.Column("heatmap_label_uuids_json", sa.JSON(), nullable=True))
        batch_op.add_column(
            sa.Column("heatmap_include_descendants", sa.Boolean(), nullable=False, server_default=sa.true())
        )


def downgrade() -> None:
    with op.batch_alter_table("watch_profiles", schema=None) as batch_op:
        batch_op.drop_column("heatmap_include_descendants")
        batch_op.drop_column("heatmap_label_uuids_json")

    op.drop_table("camera_pose_refs")
    op.drop_table("presence_paths")
    op.drop_table("presence_heatmaps")
    op.drop_table("camera_poses")
