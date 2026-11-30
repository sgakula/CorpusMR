from __future__ import annotations

import contextvars
import sys
import time
import uuid
from functools import wraps
from typing import Any

from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from vcmr.config import settings

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")


def configure_logging() -> None:
    logger.remove()

    if settings.structured_logging:
        logger.add(
            sys.stderr,
            format="{message}",
            serialize=True,
            level="DEBUG",
        )
    else:
        logger.add(
            sys.stderr,
            format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | {message}",
            level="DEBUG",
        )

    logger.info("Logging configured", structured=settings.structured_logging)


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("X-Request-Id", uuid.uuid4().hex[:16])
        request_id_var.set(rid)

        with logger.contextualize(request_id=rid):
            response = await call_next(request)
            response.headers["X-Request-Id"] = rid
            return response


class CloudWatchMetrics:
    def __init__(
        self,
        namespace: str = settings.cloudwatch_namespace,
        enabled: bool = settings.cloudwatch_enabled,
    ):
        self.namespace = namespace
        self.enabled = enabled
        self._client = None
        self._buffer: list[dict] = []

    def _get_client(self):
        if self._client is None:
            import boto3
            self._client = boto3.client("cloudwatch", region_name=settings.s3_region)
        return self._client

    def put_metric(
        self,
        name: str,
        value: float,
        unit: str = "None",
        dimensions: dict[str, str] | None = None,
    ) -> None:
        if not self.enabled:
            return

        datum: dict[str, Any] = {
            "MetricName": name,
            "Value": value,
            "Unit": unit,
        }
        if dimensions:
            datum["Dimensions"] = [
                {"Name": k, "Value": v} for k, v in dimensions.items()
            ]

        self._buffer.append(datum)
        if len(self._buffer) >= 20:
            self.flush()

    def put_timing(self, name: str, duration_ms: float, dimensions: dict[str, str] | None = None) -> None:
        self.put_metric(name, duration_ms, unit="Milliseconds", dimensions=dimensions)

    def put_count(self, name: str, count: int = 1, dimensions: dict[str, str] | None = None) -> None:
        self.put_metric(name, float(count), unit="Count", dimensions=dimensions)

    def flush(self) -> None:
        if not self.enabled or not self._buffer:
            return

        try:
            client = self._get_client()
            client.put_metric_data(
                Namespace=self.namespace,
                MetricData=self._buffer,
            )
        except Exception as e:
            logger.warning(f"CloudWatch metric flush failed: {e}")
        finally:
            self._buffer.clear()


metrics = CloudWatchMetrics()


def timed(stage_name: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info(f"{stage_name} completed", duration_ms=round(elapsed_ms, 2), stage=stage_name)
            metrics.put_timing(stage_name, elapsed_ms)
            return result
        return wrapper
    return decorator
