"""Debug and error-sync helpers for video-action training.

These helpers only format and synchronize evaluation failures. They do not
change training/evaluation control flow; callers still decide whether a failure
is strict or warning-only.
"""

from __future__ import annotations

import traceback

import torch


class VideoActionDebugMixin:
    """Mixin for distributed eval error reporting."""

    def _build_eval_error_payload(self, label: str, exc: Exception) -> dict[str, str | int]:
        """Package one rank's evaluation exception for distributed gathering."""

        rank = int(getattr(self.args, "process_index", 0) or 0)
        return {
            "rank": rank,
            "label": str(label),
            "exc_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }

    def _sync_eval_error_payloads(
        self,
        payload: dict[str, str | int] | None,
        *,
        raise_on_failure: bool,
        warn_prefix: str = "[eval][warn]",
    ) -> bool:
        """Gather eval failures across ranks and optionally raise.

        Returns `True` when at least one rank reported a failure. The payload
        schema and rank-zero warning behavior match the original trainer logic.
        """

        dist_available = torch.distributed.is_available() and torch.distributed.is_initialized()
        if dist_available:
            gathered: list[dict[str, str | int] | None] = [None] * int(torch.distributed.get_world_size())
            torch.distributed.all_gather_object(gathered, payload)
        else:
            gathered = [payload]

        failures = [item for item in gathered if item is not None]
        if not failures:
            return False

        details = "\n\n".join(
            (
                f"[rank{int(item['rank'])}] {item['label']} failed with "
                f"{item['exc_type']}: {item['message']}\n{item['traceback']}"
            )
            for item in failures
        )
        summary = f"{failures[0]['label']} failed on {len(failures)} rank(s)"
        if raise_on_failure:
            raise RuntimeError(f"{summary}\n{details}")
        if self.is_world_process_zero():
            print(f"{warn_prefix} {summary}\n{details}", flush=True)
        return True
