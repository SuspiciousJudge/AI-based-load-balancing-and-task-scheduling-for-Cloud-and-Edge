"""Network communication model.

``docs/mathematical_model.md`` §4:

    NT_ij = S_i / BW_up_ij + L_up_ij + O_i / BW_down_ij + L_down_ij

with payloads in megabits, bandwidths in Mbps and latencies in **seconds** internally
(the configuration stores milliseconds). Effective bandwidth is the bottleneck of the
client link and the node link, which is what makes an Edge node attractive for
latency-sensitive tasks and a large Cloud VM attractive for bulky payloads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping


@dataclass(frozen=True)
class NetworkSpec:
    """Client-side and per-tier network parameters."""

    client_uplink_mbps: float = 100.0
    client_downlink_mbps: float = 200.0
    cloud_entry_latency_s: float = 0.025
    edge_entry_latency_s: float = 0.004
    jitter_s: float = 0.0

    @classmethod
    def from_config(cls, network: Mapping[str, Any]) -> "NetworkSpec":
        return cls(
            client_uplink_mbps=float(network["client_uplink_mbps"]),
            client_downlink_mbps=float(network["client_downlink_mbps"]),
            cloud_entry_latency_s=float(network["cloud_entry_latency_ms"]) / 1000.0,
            edge_entry_latency_s=float(network["edge_entry_latency_ms"]) / 1000.0,
            jitter_s=float(network.get("jitter_ms", 0.0)) / 1000.0,
        )

    def validate(self) -> None:
        for name, value in (
            ("client_uplink_mbps", self.client_uplink_mbps),
            ("client_downlink_mbps", self.client_downlink_mbps),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive (got {value})")
        for name, value in (
            ("cloud_entry_latency_s", self.cloud_entry_latency_s),
            ("edge_entry_latency_s", self.edge_entry_latency_s),
            ("jitter_s", self.jitter_s),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative (got {value})")


def upload_bandwidth(spec: NetworkSpec, node_bandwidth_mbps: float) -> float:
    """Bottleneck upload bandwidth between client and node (Mbps)."""
    return max(1e-9, min(spec.client_uplink_mbps, node_bandwidth_mbps))


def download_bandwidth(spec: NetworkSpec, node_bandwidth_mbps: float) -> float:
    """Bottleneck download bandwidth between node and client (Mbps)."""
    return max(1e-9, min(spec.client_downlink_mbps, node_bandwidth_mbps))


def one_way_latency(spec: NetworkSpec, resource_type: str) -> float:
    """Client → node propagation delay in seconds (Cloud is farther than Edge)."""
    return spec.cloud_entry_latency_s if resource_type == "cloud" else spec.edge_entry_latency_s


def network_time(
    *,
    input_mb: float,
    output_mb: float,
    node_bandwidth_mbps: float,
    resource_type: str,
    spec: NetworkSpec,
) -> Dict[str, float]:
    """Return the components of ``NT_ij`` and their sum (all seconds).

    The upload/download latencies are applied twice (up and down), matching the model
    in the documentation. No congestion term is added here: link-level queueing is a
    simplifying assumption that is stated in ``docs/limitations.md``.
    """
    input_mbits = max(0.0, float(input_mb)) * 8.0
    output_mbits = max(0.0, float(output_mb)) * 8.0
    up_bw = upload_bandwidth(spec, node_bandwidth_mbps)
    down_bw = download_bandwidth(spec, node_bandwidth_mbps)
    latency = one_way_latency(spec, resource_type)
    upload_time = input_mbits / up_bw
    download_time = output_mbits / down_bw
    propagation = 2.0 * latency
    total = upload_time + propagation + download_time
    return {
        "upload_s": upload_time,
        "download_s": download_time,
        "propagation_s": propagation,
        "total_s": total,
    }
