"""Resource inventory construction for the four configured profiles.

Cloud VMs are created first (they are the majority tier), then Edge nodes. Every
instance carries a stable, human-readable id (``cloud-vm-0``, ``edge-node-0``) so that
logs, decisions and the dashboard can refer to the same resource consistently.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from src.config import ResourceConfig, ResourceProfile
from src.models.task import Resource, ResourceType


class ResourceManager:
    """Holds the static resource inventory of one simulation."""

    def __init__(self, resources: Sequence[Resource]) -> None:
        if not resources:
            raise ValueError("a simulation needs at least one resource")
        ids = [r.resource_id for r in resources]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate resource ids in configuration")
        for resource in resources:
            errors = resource.validate()
            if errors:
                raise ValueError("; ".join(errors))
        self._resources: List[Resource] = list(resources)

    # ---- access ----------------------------------------------------------
    @property
    def resources(self) -> List[Resource]:
        return self._resources

    def by_id(self, resource_id: str) -> Resource:
        for resource in self._resources:
            if resource.resource_id == resource_id:
                return resource
        raise KeyError(f"unknown resource '{resource_id}'")

    def ids(self) -> List[str]:
        return [r.resource_id for r in self._resources]

    def cloud(self) -> List[Resource]:
        return [r for r in self._resources if r.resource_type is ResourceType.CLOUD]

    def edge(self) -> List[Resource]:
        return [r for r in self._resources if r.resource_type is ResourceType.EDGE]

    def available(self) -> List[Resource]:
        return [r for r in self._resources if r.is_available]

    def total_mips(self) -> float:
        return float(sum(r.cpu_capacity_mips for r in self._resources))

    def total_memory_mb(self) -> float:
        return float(sum(r.memory_capacity_mb for r in self._resources))

    def copies(self) -> List[Resource]:
        """Deep-ish copies (dynamic state included) for look-ahead evaluation."""
        return [r.copy() for r in self._resources]

    def reset_dynamic_state(self) -> None:
        """Clear reservations (used between episodes and in tests)."""
        for resource in self._resources:
            resource.allocated_mips = 0.0
            resource.allocated_memory_mb = 0.0
            resource.running_tasks = 0
            resource.queue_length = 0
            resource.is_available = True

    def summary(self) -> Dict[str, object]:
        """Configuration summary used by the dashboard and result manifests."""
        return {
            "n_resources": len(self._resources),
            "n_cloud": len(self.cloud()),
            "n_edge": len(self.edge()),
            "total_mips": self.total_mips(),
            "total_memory_mb": self.total_memory_mb(),
            "resources": [
                {
                    "resource_id": r.resource_id,
                    "type": r.resource_type.value,
                    "tier": r.tier_name,
                    "mips": r.cpu_capacity_mips,
                    "cores": r.cpu_cores,
                    "memory_mb": r.memory_capacity_mb,
                    "bandwidth_mbps": r.bandwidth_mbps,
                    "latency_ms": r.network_latency_ms,
                    "cost_per_s": r.processing_cost_per_second,
                    "idle_w": r.idle_power_watts,
                    "max_w": r.maximum_power_watts,
                    "queue_capacity": r.queue_capacity_tasks,
                }
                for r in self._resources
            ],
        }


def build_resources(
    config: ResourceConfig,
    profile: ResourceProfile | str,
    *,
    cloud_tier_override: Dict[str, int] | None = None,
    edge_count_override: int | None = None,
) -> ResourceManager:
    """Instantiate the resources of a profile.

    Parameters
    ----------
    config:
        Loaded ``resources.yaml``.
    profile:
        A :class:`ResourceProfile` or its name.
    cloud_tier_override, edge_count_override:
        Experimental overrides (sensitivity study). They never change the tier specs.
    """
    prof = config.profile(profile) if isinstance(profile, str) else profile
    tier_counts = dict(prof.cloud_tier_counts)
    if cloud_tier_override is not None:
        tier_counts = dict(cloud_tier_override)
    edge_count = prof.edge_count if edge_count_override is None else int(edge_count_override)

    cloud_ids = config.raw.get("ids", {}).get("cloud_pattern", "cloud-vm-{index}")
    edge_ids = config.raw.get("ids", {}).get("edge_pattern", "edge-node-{index}")

    resources: List[Resource] = []
    cloud_index = 0
    for tier_name, count in tier_counts.items():
        spec = prof.tiers[tier_name]
        if spec.get("resource_type") != "cloud":
            raise ValueError(f"tier '{tier_name}' is not a cloud tier")
        for _ in range(int(count)):
            resources.append(
                _resource_from_spec(
                    resource_id=cloud_ids.format(index=cloud_index),
                    tier_name=tier_name,
                    spec=spec,
                    resource_type=ResourceType.CLOUD,
                )
            )
            cloud_index += 1

    edge_tiers = [k for k, v in prof.tiers.items() if v.get("resource_type") == "edge"]
    if edge_count and not edge_tiers:
        raise ValueError("profile declares edge nodes but no edge tier is configured")
    edge_tier = "edge_medium" if "edge_medium" in edge_tiers else (edge_tiers[0] if edge_tiers else "")
    for index in range(int(edge_count)):
        resources.append(
            _resource_from_spec(
                resource_id=edge_ids.format(index=index),
                tier_name=edge_tier,
                spec=prof.tiers[edge_tier],
                resource_type=ResourceType.EDGE,
            )
        )
    return ResourceManager(resources)


def _resource_from_spec(
    *, resource_id: str, tier_name: str, spec: Dict[str, object], resource_type: ResourceType
) -> Resource:
    return Resource(
        resource_id=resource_id,
        resource_type=resource_type,
        tier_name=tier_name,
        cpu_capacity_mips=float(spec["cpu_capacity_mips"]),
        cpu_cores=int(spec["cpu_cores"]),
        memory_capacity_mb=float(spec["memory_capacity_mb"]),
        bandwidth_mbps=float(spec["bandwidth_mbps"]),
        network_latency_ms=float(spec["network_latency_ms"]),
        processing_cost_per_second=float(spec["processing_cost_per_second"]),
        idle_power_watts=float(spec["idle_power_watts"]),
        maximum_power_watts=float(spec["maximum_power_watts"]),
        queue_capacity_tasks=int(spec.get("queue_capacity_tasks", 64)),
    )
