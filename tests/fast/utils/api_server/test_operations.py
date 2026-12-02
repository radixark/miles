import pytest

from miles.utils.ft_utils.api_server.operations import OperationUnavailableError, RunOperationStore


class TestRunOperationStore:
    def test_a_claim_takes_each_pending_request_exactly_once(self) -> None:
        """A request the loop already claimed must not make the next step save again."""
        store = RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8)
        first, second = store.submit("checkpoint"), store.submit("checkpoint")

        claimed = store.claim_pending("checkpoint")

        assert [operation.id for operation in claimed] == [first.id, second.id]
        assert {operation.phase for operation in store.list()} == {"Running"}
        assert store.claim_pending("checkpoint") == []

    def test_success_publishes_the_result_to_the_requester(self) -> None:
        """The requester learns which step was saved from the operation it polls."""
        store = RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8)
        operation = store.submit("checkpoint")

        store.mark_succeeded(store.claim_pending("checkpoint"), result={"rollout_id": 7})

        assert store.get(operation.id).phase == "Succeeded"
        assert store.get(operation.id).result == {"rollout_id": 7}

    def test_an_unavailable_op_is_refused_at_submission(self) -> None:
        """A request this run can never carry out is refused when made, not left pending forever."""
        store = RunOperationStore(unavailable_reasons={"checkpoint": "no --save"}, num_trainer_ranks=8)

        with pytest.raises(OperationUnavailableError, match="no --save"):
            store.submit("checkpoint")
        assert store.list() == []

    def test_success_requires_a_claim(self) -> None:
        store = RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8)
        operation = store.submit("checkpoint")

        with pytest.raises(AssertionError, match="was not claimed"):
            store.mark_succeeded([operation], result={})

    def test_a_second_profile_is_refused_while_one_is_unfinished(self) -> None:
        """Profile requests carry parameters, so the run cannot fold two of them into one recording."""
        store = RunOperationStore(unavailable_reasons={}, num_trainer_ranks=8)
        first = store.submit("profile", spec={"num_microbatches": 1, "ranks": []})

        with pytest.raises(OperationUnavailableError, match=first.id):
            store.submit("profile", spec={"num_microbatches": 2, "ranks": []})

        store.mark_failed(store.claim_pending("profile"), message="refused")
        assert store.get(first.id).message == "refused"
        assert store.submit("profile", spec={"num_microbatches": 2, "ranks": []}).phase == "Pending"

    def test_a_profile_of_ranks_the_run_lacks_is_refused_at_submission(self) -> None:
        """No trainer would record such a rank, so success would point at an empty directory."""
        store = RunOperationStore(unavailable_reasons={}, num_trainer_ranks=4)

        with pytest.raises(OperationUnavailableError, match=r"ranks \[4\] are not among the 4 trainer ranks"):
            store.submit("profile", spec={"ranks": [0, 4]})
        assert store.list() == []
