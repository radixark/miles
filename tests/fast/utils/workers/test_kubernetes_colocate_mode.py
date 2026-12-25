import pytest

from miles.utils.workers.types import ClusterBackend, KubernetesColocateMode, resolve_kubernetes_colocate_mode


class TestResolveKubernetesColocateMode:
    def test_a_colocated_kubernetes_run_that_names_no_mode_gets_same_pod(self):
        """The previous path is unmaintained, so nothing may land on it by default."""
        mode = resolve_kubernetes_colocate_mode(
            cluster_backend=ClusterBackend.KUBERNETES, colocate=True, requested=None
        )

        assert mode is KubernetesColocateMode.SAME_POD

    @pytest.mark.parametrize("mode", list(KubernetesColocateMode))
    def test_a_colocated_kubernetes_run_gets_the_mode_it_names(self, mode: KubernetesColocateMode):
        resolved = resolve_kubernetes_colocate_mode(
            cluster_backend=ClusterBackend.KUBERNETES, colocate=True, requested=mode.value
        )

        assert resolved is mode

    @pytest.mark.parametrize(
        ("cluster_backend", "colocate"),
        [(ClusterBackend.RAY, True), (ClusterBackend.RAY, False), (ClusterBackend.KUBERNETES, False)],
    )
    def test_any_other_run_has_no_mode_and_may_not_name_one(self, cluster_backend: ClusterBackend, colocate: bool):
        """The mode places a colocated run's engines on Kubernetes, and naming it elsewhere would do nothing."""
        assert (
            resolve_kubernetes_colocate_mode(cluster_backend=cluster_backend, colocate=colocate, requested=None)
            is None
        )
        with pytest.raises(AssertionError, match="--kubernetes-colocate-mode same-pod"):
            resolve_kubernetes_colocate_mode(cluster_backend=cluster_backend, colocate=colocate, requested="same-pod")
