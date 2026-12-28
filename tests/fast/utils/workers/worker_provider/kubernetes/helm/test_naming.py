import re

import pytest

from miles.utils.workers.naming import DNS_LABEL_PATTERN, NAME_INDEX_PAD_WIDTH
from miles.utils.workers.worker_provider.kubernetes.helm.naming import (
    COMPONENT_NAME_BUDGET,
    KUEUE_LEADERWORKERSET_DIGEST_LENGTH,
    KUEUE_LEADERWORKERSET_NAME_BUDGET,
    KUEUE_LEADERWORKERSET_WORKLOAD_PREFIX,
    KUEUE_WORKLOAD_HASH_SUFFIX,
    LONGEST_CELL_INDEX_SUFFIX,
    LONGEST_KUEUE_REPLICA_INDEX_SUFFIX,
    LONGEST_REVISION_HASH_SUFFIX,
    MAX_OBJECT_NAME_LENGTH,
    RELEASE_DIGEST_LENGTH,
    _fit_to_budget,
    component_name,
    leaderworkerset_component_name,
    static_cell_addrs_raw,
    static_worker_host,
)
from miles.utils.workers.worker_spec import PortInfo

_LONGEST_CELL_INDEX = 10**NAME_INDEX_PAD_WIDTH - 1
_DNS_LABEL_RE = re.compile(rf"^{DNS_LABEL_PATTERN}$")


class TestTheNameBudget:
    def test_the_reserved_cell_suffix_covers_the_longest_ordinal_a_name_index_can_carry(self):
        """num_cells is an unbounded int, so the budget has to reserve room for the widest index that is padded."""
        assert LONGEST_CELL_INDEX_SUFFIX == f"-{_LONGEST_CELL_INDEX}"

    def test_the_budget_leaves_room_for_both_suffixes_inside_the_object_name_limit(self):
        """A descendant name is the component name plus both suffixes, and kubernetes rejects it past 63 characters."""
        longest = COMPONENT_NAME_BUDGET + len(LONGEST_CELL_INDEX_SUFFIX) + len(LONGEST_REVISION_HASH_SUFFIX)

        assert longest <= MAX_OBJECT_NAME_LENGTH

    def test_the_leaderworkerset_budget_leaves_room_for_kueue_workload_labels(self):
        """Kueue names a LeaderWorkerSet replica Workload 'leaderworkerset-<name>-<idx>-<5hash>' in a 63-byte label."""
        kueue_workload_label = (
            len(KUEUE_LEADERWORKERSET_WORKLOAD_PREFIX)
            + KUEUE_LEADERWORKERSET_NAME_BUDGET
            + len(LONGEST_KUEUE_REPLICA_INDEX_SUFFIX)
            + len(KUEUE_WORKLOAD_HASH_SUFFIX)
        )

        assert kueue_workload_label <= MAX_OBJECT_NAME_LENGTH


class TestComponentName:
    def test_a_run_of_a_hundred_thousand_cells_still_names_its_pods_within_the_limit(self):
        """A run past a thousand cells used to render pod descendants kubernetes refuses outright."""
        name = component_name("a" * 80, "b" * 80)

        assert len(name) <= COMPONENT_NAME_BUDGET
        assert len(f"{name}{LONGEST_CELL_INDEX_SUFFIX}{LONGEST_REVISION_HASH_SUFFIX}") <= MAX_OBJECT_NAME_LENGTH
        assert _DNS_LABEL_RE.match(name)

    def test_a_short_release_and_component_are_left_spelled_out(self):
        """Non-LeaderWorkerSet objects keep the full 46-byte pod-descendant budget."""
        assert component_name("myrun", "trainer") == "myrun-miles-run-trainer"
        assert component_name("myrun", "trainer-controller-actor") == "myrun-miles-run-trainer-controller-actor"
        assert (
            component_name("miles-run-260101-000000-000-all", "uninstall")
            == "miles-run-260101-000000-000-all-uninstall"
        )

    def test_leaderworkerset_name_fits_kueue_workload_label_and_pod_descendants(self):
        """LeaderWorkerSet object names must satisfy both Kueue's 63-byte label limit and pod descendant suffixes."""
        name = leaderworkerset_component_name("a" * 80, "b" * 80)

        assert len(name) <= KUEUE_LEADERWORKERSET_NAME_BUDGET
        assert len(f"{name}{LONGEST_CELL_INDEX_SUFFIX}{LONGEST_REVISION_HASH_SUFFIX}") <= MAX_OBJECT_NAME_LENGTH
        assert (
            len(
                f"{KUEUE_LEADERWORKERSET_WORKLOAD_PREFIX}{name}"
                f"{LONGEST_KUEUE_REPLICA_INDEX_SUFFIX}{KUEUE_WORKLOAD_HASH_SUFFIX}"
            )
            <= MAX_OBJECT_NAME_LENGTH
        )
        assert _DNS_LABEL_RE.match(name)

    def test_short_leaderworkerset_name_is_left_spelled_out(self):
        """Short LeaderWorkerSet pool names stay human-readable without hashing."""
        assert (
            leaderworkerset_component_name("myrun", "trainer-engine-actor") == "myrun-miles-run-trainer-engine-actor"
        )

    def test_long_release_with_multi_hyphen_truncation_stays_a_legal_dns_label(self):
        """Truncating right onto a run of hyphens must strip them all so no doubled hyphen precedes the digest."""
        # component is 20 chars -> release prefix budget is 16 -> prefix_budget is 7 -> value[:7] == "abc----"
        name = leaderworkerset_component_name("abc----" + "x" * 30, "trainer-engine-actor")

        assert len(name) <= KUEUE_LEADERWORKERSET_NAME_BUDGET
        assert "--" not in name
        assert _DNS_LABEL_RE.match(name)

    def test_distinct_long_releases_do_not_collide_for_leaderworkerset_pools(self):
        """Releases truncated to the same prefix must still map to distinct LeaderWorkerSet names."""
        first = leaderworkerset_component_name("long-team-release-alpha-001", "inference-engine-all-0-0")
        second = leaderworkerset_component_name("long-team-release-alpha-002", "inference-engine-all-0-0")

        assert first != second
        assert len(first) <= KUEUE_LEADERWORKERSET_NAME_BUDGET
        assert len(second) <= KUEUE_LEADERWORKERSET_NAME_BUDGET

    @pytest.mark.parametrize("fn", [component_name, leaderworkerset_component_name])
    @pytest.mark.parametrize("bad_release", ["", "   "])
    def test_rejects_empty_or_whitespace_release(self, fn, bad_release):
        """An empty or blank release would emit a malformed Kubernetes object name."""
        with pytest.raises(ValueError, match="release"):
            fn(bad_release, "trainer")

    @pytest.mark.parametrize("fn", [component_name, leaderworkerset_component_name])
    @pytest.mark.parametrize("bad_component", ["", "   "])
    def test_rejects_empty_or_whitespace_component(self, fn, bad_component):
        """An empty or blank component would emit a malformed Kubernetes object name."""
        with pytest.raises(ValueError, match="component"):
            fn("myrun", bad_component)

    def test_fit_to_budget_handles_exact_digest_budget_and_rejects_too_small_budget(self):
        """When the budget only fits the digest, return the bare digest; below that, fail loudly."""
        for digest_len in (RELEASE_DIGEST_LENGTH, KUEUE_LEADERWORKERSET_DIGEST_LENGTH):
            digest_hex_len = 2 * digest_len
            exact = _fit_to_budget(
                "very-long-name-that-needs-hashing", budget=digest_hex_len, digest_of="src", digest_length=digest_len
            )
            assert len(exact) == digest_hex_len
            assert _DNS_LABEL_RE.match(exact)

            hyphens_only = _fit_to_budget(
                "----" + "x" * 30, budget=digest_hex_len + 3, digest_of="src", digest_length=digest_len
            )
            assert not hyphens_only.startswith("-")
            assert _DNS_LABEL_RE.match(hyphens_only)

            with pytest.raises(ValueError, match="budget"):
                _fit_to_budget("very-long-name", budget=digest_hex_len - 1, digest_of="src", digest_length=digest_len)
        with pytest.raises(ValueError, match="budget"):
            _fit_to_budget("a", budget=0, digest_of="src")

    def test_the_host_of_the_last_cell_of_such_a_run_is_a_legal_dns_label(self):
        """The pod hostname is the component name and the ordinal, and every label of it is capped at 63."""
        host = static_worker_host("a" * 80, "b" * 80, _LONGEST_CELL_INDEX)

        assert all(len(label) <= MAX_OBJECT_NAME_LENGTH for label in host.split("."))


class TestStaticCellAddresses:
    def test_workers_in_one_pod_get_distinct_ports_on_the_same_cell_host(self):
        """Workers sharing a pod need distinct RPC ports while their master port stays fixed."""
        ports = [
            PortInfo(name="rpc", static_port=8000, num_consecutive=2),
            PortInfo(name="master", static_port=9000, mode="master"),
        ]

        first = static_cell_addrs_raw(name="trainer", port_infos=ports, release="run", cell_index=3)
        second = static_cell_addrs_raw(
            name="trainer", port_infos=ports, release="run", cell_index=3, worker_in_pod_index=1
        )

        assert first["rpc"].host == second["rpc"].host == static_worker_host("run", "trainer", 3)
        assert (first["rpc"].port, second["rpc"].port) == (8000, 8002)
        assert first["master"].port == second["master"].port == 9000
