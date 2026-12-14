"""Backward-compatible entry point for existing radar imports."""
from radar_scan import (
    _limit_pct, _numeric, _percentile_score, _pick_column, attach_pool, build_leader_radar,
    compare_scans, normalize_boards, normalize_spot, scan_groups, score_board_members,
)
