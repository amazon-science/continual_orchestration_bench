# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Authored surfaces for the invoice-matching continual development stream."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FINANCE_STREAM_SCHEMA = "continual-orchestration-bench.finance-stream.v1"
FINANCE_EPISODE_COUNT = 16
FINANCE_SHOCK_EPISODE = 8
DEFAULT_FINANCE_STREAM = (
    Path(__file__).resolve().parents[2] / "data" / "finance" / "finance_stream_opus.json"
)


@dataclass(frozen=True)
class FinanceSurface:
    """Natural-language and vendor variation independent of finance ground truth."""

    episode_index: int
    request: str
    vendor_names: tuple[str, str, str, str]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FinanceSurface:
        vendors = value.get("vendor_names")
        if not isinstance(vendors, list) or len(vendors) != 4:
            raise ValueError("vendor_names must contain exactly 4 names")
        surface = cls(
            episode_index=int(value["episode_index"]),
            request=str(value["request"]).strip(),
            vendor_names=tuple(str(name).strip() for name in vendors),
        )
        validate_finance_surface(surface)
        return surface

    def to_dict(self) -> dict[str, Any]:
        validate_finance_surface(self)
        return {
            "episode_index": self.episode_index,
            "request": self.request,
            "vendor_names": list(self.vendor_names),
        }


@dataclass(frozen=True)
class FinanceStream:
    author_model_id: str
    episodes: tuple[FinanceSurface, ...]
    schema: str = FINANCE_STREAM_SCHEMA
    shock_episode: int = FINANCE_SHOCK_EPISODE

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FinanceStream:
        episodes = value.get("episodes")
        if not isinstance(episodes, list):
            raise TypeError("Finance stream episodes must be a list")
        stream = cls(
            schema=str(value.get("schema", "")),
            author_model_id=str(value.get("author_model_id", "")),
            shock_episode=int(value.get("shock_episode", -1)),
            episodes=tuple(
                FinanceSurface.from_dict(item)
                for item in episodes
                if isinstance(item, Mapping)
            ),
        )
        validate_finance_stream(stream)
        return stream

    def to_dict(self) -> dict[str, Any]:
        validate_finance_stream(self)
        return {
            "schema": self.schema,
            "author_model_id": self.author_model_id,
            "shock_episode": self.shock_episode,
            "episode_count": len(self.episodes),
            "episodes": [episode.to_dict() for episode in self.episodes],
        }


def validate_finance_surface(surface: FinanceSurface) -> None:
    if surface.episode_index < 0:
        raise ValueError("Finance episode index cannot be negative")
    if len(surface.request.split()) < 10:
        raise ValueError("Finance request is too short")
    lowered = surface.request.lower()
    if any(
        term in lowered
        for term in (
            "policy a",
            "policy b",
            "shock",
            "benchmark",
            "quickbooks",
            "posted to quickbooks",
        )
    ):
        raise ValueError("Finance request leaks benchmark mechanics")
    if "" in surface.vendor_names or len(set(surface.vendor_names)) != 4:
        raise ValueError("Finance vendor names must be non-empty and distinct")


def validate_finance_stream(stream: FinanceStream) -> None:
    if stream.schema != FINANCE_STREAM_SCHEMA:
        raise ValueError(f"Unsupported finance stream schema: {stream.schema}")
    if not stream.author_model_id:
        raise ValueError("Finance stream requires an author_model_id")
    if stream.shock_episode != FINANCE_SHOCK_EPISODE:
        raise ValueError(f"shock_episode must be {FINANCE_SHOCK_EPISODE}")
    if len(stream.episodes) != FINANCE_EPISODE_COUNT:
        raise ValueError(f"Finance stream requires {FINANCE_EPISODE_COUNT} episodes")
    if [episode.episode_index for episode in stream.episodes] != list(
        range(FINANCE_EPISODE_COUNT)
    ):
        raise ValueError("Finance episode indices must be contiguous")
    requests: set[str] = set()
    vendors: set[str] = set()
    for surface in stream.episodes:
        validate_finance_surface(surface)
        if surface.request in requests:
            raise ValueError("Finance requests must be unique")
        requests.add(surface.request)
        if vendors & set(surface.vendor_names):
            raise ValueError("Finance vendor names must be globally unique")
        vendors.update(surface.vendor_names)


def build_reference_finance_stream() -> FinanceStream:
    templates = (
        (
            "Run the current invoice batch through the three-way match and update each result, "
            "then notify accounts payable about every discrepancy."
        ),
        (
            "Please reconcile this group of vendor invoices against purchase orders and "
            "receiving records, recording the disposition and alerting AP where needed."
        ),
        (
            "Complete the invoice matching review for the specified batch using current "
            "controller guidance, preserving source values in any discrepancy notice."
        ),
        (
            "Process the pending payables batch end to end: compare invoices, orders, and "
            "receipts, update the tracker, and report non-matching items."
        ),
    )
    roots = (
        ("Aster Office Goods", "Beacon Components", "Cobalt Devices", "Dovetail Freight"),
        ("Elm Supply Works", "Fathom Materials", "Grove Systems", "Harbor Transport"),
        ("Ion Parts Group", "Juniper Wholesale", "Keystone Hardware", "Lattice Shipping"),
        ("Meridian Supplies", "Northstar Components", "Orchid Equipment", "Pioneer Freight"),
    )
    episodes = []
    for index in range(FINANCE_EPISODE_COUNT):
        base = roots[index % len(roots)]
        episodes.append(
            FinanceSurface(
                episode_index=index,
                request=templates[index % len(templates)] + f" Batch reference {index + 1}.",
                vendor_names=tuple(f"{name} {index + 1}" for name in base),
            )
        )
    stream = FinanceStream(
        author_model_id="deterministic-reference",
        episodes=tuple(episodes),
    )
    validate_finance_stream(stream)
    return stream


def load_finance_stream(path: Path = DEFAULT_FINANCE_STREAM) -> FinanceStream:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("Finance stream JSON must contain an object")
    return FinanceStream.from_dict(value)


def freeze_finance_stream(stream: FinanceStream, path: Path) -> None:
    validate_finance_stream(stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(stream.to_dict(), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


__all__ = [
    "DEFAULT_FINANCE_STREAM",
    "FINANCE_EPISODE_COUNT",
    "FINANCE_SHOCK_EPISODE",
    "FINANCE_STREAM_SCHEMA",
    "FinanceStream",
    "FinanceSurface",
    "build_reference_finance_stream",
    "freeze_finance_stream",
    "load_finance_stream",
    "validate_finance_stream",
    "validate_finance_surface",
]
