"""Standard-library ThreadingHTTPServer API for boron carbide porosity alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from .ceramic_state.contracts import (
    IdempotencyConflictError,
    RevisionConflictError,
    RuleVersionConflictError,
)
from .densify_grad.contracts import VersionLockError
from .pipeline import CeramicPorosityPipeline
from .press_rescale.contracts import ProfileVersionMismatchError


REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active rule version"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route inventory"},
    {"method": "POST", "path": "/ceramic/billets/align", "summary": "Align hot-pressed B4C billet micro-batches"},
    {"method": "GET", "path": "/ceramic/state/checkpoints", "summary": "Inspect model checkpoints and revisions"},
    {"method": "POST", "path": "/ceramic/shards/retract", "summary": "Retract defective graphite die shard and rebuild"},
    {"method": "POST", "path": "/ceramic/rules/activate", "summary": "Activate sintering rule and rescaling profile"},
    {"method": "POST", "path": "/ceramic/admission/reconcile", "summary": "Build version-scoped partition-invariant admission roster"},
    {"method": "GET", "path": "/ceramic/admission/roster", "summary": "Read back the persisted admission roster for a rule version"},
)


class CeramicAPIServer(ThreadingHTTPServer):
    """Threading HTTP server binding a CeramicPorosityPipeline instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: CeramicPorosityPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, CeramicRequestHandler)


class CeramicRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler exposing ceramic billet alignment and state endpoints."""

    server: CeramicAPIServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request payload must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/healthz":
            self._send_json(HTTPStatus.OK, self.server.pipeline.health_status())
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)})
            return
        if path == "/ceramic/state/checkpoints":
            qs = parse_qs(parsed.query)
            rule_ver = qs.get("rule_version", [None])[0]
            self._send_json(HTTPStatus.OK, self.server.pipeline.list_checkpoints(rule_ver))
            return
        if path == "/ceramic/admission/roster":
            qs = parse_qs(parsed.query)
            rule_ver = qs.get("rule_version", [None])[0]
            roster = self.server.pipeline.load_admission_roster(rule_ver)
            self._send_json(HTTPStatus.OK, roster if roster is not None else {"roster": None})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
            if path == "/ceramic/billets/align":
                result = self.server.pipeline.align_batch(
                    batch_id=str(body.get("batch_id", "")),
                    billets=body.get("billets", []),
                    micro_batch_size=int(body.get("micro_batch_size", 8)),
                    rule_version=body.get("rule_version"),
                    expected_revision=body.get("expected_revision"),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/ceramic/shards/retract":
                die_id = str(body.get("die_id", "")).strip()
                if not die_id:
                    raise ValueError("die_id is required for shard retraction")
                result = self.server.pipeline.retract_die_shard(
                    die_id=die_id,
                    reason=str(body.get("reason", "late_inspection_defect")),
                    rule_version=body.get("rule_version"),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/ceramic/rules/activate":
                rule_version = str(body.get("rule_version", "")).strip()
                profile_version = str(body.get("profile_version", "")).strip()
                if not rule_version or not profile_version:
                    raise ValueError("rule_version and profile_version are required")
                result = self.server.pipeline.activate_rule(
                    rule_version=rule_version,
                    profile_version=profile_version,
                    ridge_lambda=float(body.get("ridge_lambda", 0.08)),
                    learning_rate=float(body.get("learning_rate", 0.15)),
                    max_grad_norm=float(body.get("max_grad_norm", 2.5)),
                    channel_overrides=body.get("channel_overrides"),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/ceramic/admission/reconcile":
                if "micro_batches" in body and isinstance(body["micro_batches"], list):
                    result = self.server.pipeline.build_admission_roster_from_chunks(
                        micro_batches=body["micro_batches"],
                        rule_version=body.get("rule_version"),
                        profile_version=body.get("profile_version"),
                        persist=bool(body.get("persist", True)),
                    )
                else:
                    result = self.server.pipeline.build_admission_roster(
                        billets=body.get("billets", []),
                        micro_batch_size=int(body.get("micro_batch_size", 8)),
                        rule_version=body.get("rule_version"),
                        profile_version=body.get("profile_version"),
                        persist=bool(body.get("persist", True)),
                    )
                self._send_json(HTTPStatus.OK, result)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except (
            IdempotencyConflictError,
            RevisionConflictError,
            RuleVersionConflictError,
            VersionLockError,
            ProfileVersionMismatchError,
        ) as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {"error": str(exc), "error_type": type(exc).__name__},
            )
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": str(exc), "error_type": type(exc).__name__},
            )


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
) -> CeramicAPIServer:
    """Create a configured ThreadingHTTPServer backed by SQLite WAL state."""
    pipeline = CeramicPorosityPipeline(db_path=db_path)
    return CeramicAPIServer((host, port), pipeline)
