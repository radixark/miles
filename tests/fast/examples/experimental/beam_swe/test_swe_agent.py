import asyncio
import unittest
from types import SimpleNamespace

from examples.experimental.beam_swe.rollout import agent


class AgentTests(unittest.TestCase):

    def test_failed_verifier_is_not_zero_reward(self):
        sample = SimpleNamespace(metadata={"status": "failed", "error": "container unavailable"})
        with self.assertRaisesRegex(ValueError, "fabricated reward"):
            asyncio.run(agent.reward(None, sample))

    def test_missing_reward_is_not_zero(self):
        sample = SimpleNamespace(metadata={"status": "completed"})
        with self.assertRaises(ValueError):
            asyncio.run(agent.reward(None, sample))

    def test_binary_rewards_preserve_valid_failure(self):
        failure = SimpleNamespace(metadata={"status": "completed", "reward": 0})
        success = SimpleNamespace(metadata={"status": "completed", "reward": 1})
        self.assertEqual(asyncio.run(agent.reward(None, [failure, success])), [0.0, 1.0])

    def test_nonfinite_reward_rejected(self):
        sample = SimpleNamespace(metadata={"status": "completed", "reward": float("nan")})
        with self.assertRaises(ValueError):
            asyncio.run(agent.reward(None, sample))


if __name__ == "__main__":
    unittest.main()
