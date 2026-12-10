"""Pure-stdlib HTTP API router and ThreadingHTTPServer for polar convoy pairing."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from .cargo_weight_step import VersionGuardError
from .packice_leg_intake import IntakeError
from .polar_epoch_store import EpochNotFoundError, StoreError, VersionConflictError
from .workflow import PolarConvoyWorkflow


ROUTE_SPECS: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active epoch digest"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {
        "method": "POST",
        "path": "/api/v1/polar/convoys",
        "summary": "Submit polar convoy candidate batch for alignment and gradient accumulation",
    },
    {
        "method": "GET",
        "path": "/api/v1/polar/state",
        "summary": "Inspect active epoch rule, weights, corridor reductions, and checkpoint",
    },
    {
        "method": "GET",
        "path": "/api/v1/polar/audit",
        "summary": "Query bounded commit history, retractions, and epoch audit trail",
    },
    {
        "method": "POST",
        "path": "/api/v1/polar/rollback",
        "summary": "Roll back active epoch rule and isolate pending micro-batch accumulators",
    },
)


class PolarApiRouter:
    """Framework-free JSON request dispatcher directly testable without sockets."""

    def __init__(self, workflow: PolarConvoyWorkflow) -> None:
        self._workflow = workflow

    @property
    def workflow(self) -> PolarConvoyWorkflow:
        return self._workflow

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                return HTTPStatus.OK, self._workflow.health()
            if upper_method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_SPECS)}
            if upper_method == "GET" and path == "/api/v1/polar/state":
                return HTTPStatus.OK, self._workflow.get_state()
            if upper_method == "GET" and path == "/api/v1/polar/audit":
                limit_str = query.get("limit", ["25"])[0]
                limit = max(1, min(200, int(limit_str)))
                return HTTPStatus.OK, self._workflow.get_audit(limit=limit)
            if upper_method == "POST" and path == "/api/v1/polar/convoys":
                payload = self._decode_json(body_bytes)
                batch_key = payload.get("batch_key", "")
                legs = payload.get("legs")
                if legs is None:
                    raise IntakeError("Request body must include 'legs' list")
                flush = bool(payload.get("flush", True))
                packing_mode = str(payload.get("packing_mode", "corridor_isolated"))
                result = self._workflow.submit_convoy_batch(
                    batch_key=batch_key,
                    raw_legs=legs,
                    flush=flush,
                    packing_mode=packing_mode,
                )
                return HTTPStatus.OK, result
            if upper_method == "POST" and path == "/api/v1/polar/rollback":
                payload = self._decode_json(body_bytes)
                target_epoch_id = str(payload.get("target_epoch_id", "")).strip()
                if not target_epoch_id:
                    raise IntakeError("Request body must include non-empty 'target_epoch_id'")
                reason = str(payload.get("reason", "api_rollback")).strip() or "api_rollback"
                result = self._workflow.rollback_epoch(
                    target_epoch_id=target_epoch_id,
                    reason=reason,
                )
                return HTTPStatus.OK, result
            return HTTPStatus.NOT_FOUND, {
                "error": "route_not_found",
                "method": upper_method,
                "path": path,
            }
        except (IntakeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)}
        except EpochNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "epoch_not_found", "detail": str(exc)}
        except (VersionConflictError, VersionGuardError) as exc:
            return HTTPStatus.CONFLICT, {"error": "version_conflict", "detail": str(exc)}
        except StoreError as exc:
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "store_error", "detail": str(exc)}

    def _decode_json(self, body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            raise IntakeError("Empty JSON request body")
        try:
            decoded = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise IntakeError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(decoded, dict):
            raise IntakeError("JSON request body must be an object")
        return decoded


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    workflow: PolarConvoyWorkflow | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer wired to PolarApiRouter."""
    active_workflow = workflow or PolarConvoyWorkflow(":memory:")
    router = PolarApiRouter(active_workflow)

    class _PolarRequestHandler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch(self.command, self.path, body)
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), _PolarRequestHandler)
    return server
