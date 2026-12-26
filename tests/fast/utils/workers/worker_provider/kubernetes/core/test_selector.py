from __future__ import annotations

from miles.utils.workers.worker_provider.kubernetes.core import provider

BASE_SELECTOR = "app.kubernetes.io/instance=r"


class TestWatchedPodsSelector:
    def test_watches_nothing_when_no_pool_is_wanted(self) -> None:
        """A run with no dynamic pool must watch zero pods, so the selector names a label no pod carries."""
        selector = provider._watched_pods_selector(base_selector=BASE_SELECTOR, pool_ids=[])

        assert selector == f"{BASE_SELECTOR},{provider._NO_POD_CARRIES_THIS_LABEL}"

    def test_watches_the_whole_release_for_any_wanted_pool(self) -> None:
        """A wanted pool can be hosted in another pool's pods, whose label a selector on the wanted pool would miss."""
        assert provider._watched_pods_selector(base_selector=BASE_SELECTOR, pool_ids=["engine"]) == BASE_SELECTOR
