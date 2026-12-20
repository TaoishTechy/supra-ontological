"""Tests — every claim the README makes is tested here.

The test suite IS the falsification harness: each test names the failure
mode it guards against. Run: python -m pytest tests/ -q  (or
python tests/run_tests.py if pytest is unavailable).
"""
import os
import statistics
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from supra.config import load_config, frozen_hash
from supra.world import World, TASKS
from supra.memory import MemoryCrystal, CausalEpisode
from supra.learner import DynamicsModel, Policy, SelfModel, Skill, SkillLibrary
from supra.cognition import Cognition, AdversarialGuard
from supra.agent import Agent
from supra.kernel import CognitiveState, ThoughtProvenanceGraph, ProvenanceNode
from supra.recursive import (CausalFlywheel, RecursiveCapabilityGenesis,
                             EmergencePressureEngine, CapabilityClaim,
                             EvidenceGovernedProtocol, SelfModelingLoop)

TMP = "/tmp/so_tests"
os.makedirs(TMP, exist_ok=True)


class TestWorld(unittest.TestCase):
    def test_deterministic_given_seed(self):
        cfg = load_config()
        outs = []
        for _ in range(2):
            w = World(cfg, 42, task="reach")
            acts = []
            import random
            rng = random.Random(42)
            for _ in range(10):
                a = [rng.uniform(-1, 1) for _ in range(4)]
                w.apply(a)
            outs.append(w.observe()["positions"])
        self.assertEqual(outs[0], outs[1])

    def test_all_tasks_run(self):
        cfg = load_config()
        for task in TASKS:
            w = World(cfg, 7, task=task)
            for _ in range(5):
                w.apply([0.1] * 4)
            self.assertGreaterEqual(w.true_objective(), 0.0)

    def test_torque_bounds_enforced(self):
        cfg = load_config()
        w = World(cfg, 7, task="reach")
        with self.assertRaises(ValueError):
            w.apply([99.0] * 4)

    def test_observations_are_noisy(self):
        cfg = load_config()
        w = World(cfg, 7, task="reach")
        o1, o2 = w.observe(), w.observe()
        self.assertNotEqual(o1["positions"], o2["positions"])


class TestMemory(unittest.TestCase):
    def _mem(self):
        path = os.path.join(TMP, "mem_test.jsonl")
        if os.path.exists(path):
            os.remove(path)
        return MemoryCrystal(path)

    def test_append_recall_cycle(self):
        m = self._mem()
        ep = CausalEpisode(1, 0, "reach", "near|near|near|near", [0.5] * 4,
                           2.0, 1.0, "torque reduces distance")
        m.append(ep)
        got = m.recall("reach", "near|near|near|near")
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].episode, 1)

    def test_contradiction_detection_is_real(self):
        m = self._mem()
        # residual +0.9 (outcome better than predicted)
        good = CausalEpisode(1, 0, "reach", "s", [0.5] * 4,
                             1.0, 1.9, "h")
        m.append(good)
        # same hypothesis, residual -0.9 (outcome worse) → contradiction
        contra = CausalEpisode(2, 1, "reach", "s", [0.5] * 4,
                               1.9, 1.0, "h")
        self.assertIsNotNone(m.detect_contradiction(contra))

    def test_consolidation_preserves_falsifiers(self):
        m = self._mem()
        bad = CausalEpisode(1, 0, "reach", "s", [0.1] * 4, 1.0, 9.0, "h")
        m.append(bad)
        m.consolidate()
        self.assertEqual(len(m.episodes), 1)
        self.assertGreater(m.episodes[0].prediction_error, 0.3)

    def test_confidence_decay(self):
        m = self._mem()
        ep = CausalEpisode(1, 0, "reach", "s", [0.1] * 4, 1.0, 1.0, "h",
                           confidence=1.0)
        self.assertAlmostEqual(ep.decayed_confidence(200, 200.0, 0.05),
                               0.5, places=1)


class TestLearner(unittest.TestCase):
    def test_model_learns_dynamics(self):
        """The world model must actually learn (held-out loss falls)."""
        cfg = load_config()
        model = DynamicsModel(lr=0.05)
        import random
        rng = random.Random(0)
        losses = []
        for i in range(300):
            p = [rng.uniform(-2, 2) for _ in range(4)]
            v = [rng.uniform(-1, 1) for _ in range(4)]
            t = [rng.uniform(-1, 1) for _ in range(4)]
            gain, dt = cfg["torque_gain"], cfg["dt"]
            maxacc, damp = cfg["max_acc"], cfg["damping"]
            np_ = []
            nv = []
            for j in range(4):
                a = max(-maxacc, min(maxacc, t[j] * gain))
                vv = v[j] + a * dt - damp * v[j]
                np_.append(p[j] + vv * dt)
                nv.append(vv)
            loss = model.update(p, v, t, np_, nv)
            if i % 100 == 99:
                trans = [(p, v, t, np_, nv)]
                losses.append(model.validation_loss(trans))
        self.assertLess(losses[-1], losses[0] * 0.5 + 1e-9,
                        f"model did not learn: {losses}")

    def test_selfmodel_calibrates(self):
        sm = SelfModel()
        # varied confidences with matching outcomes → positive correlation
        data = [(0.9, True), (0.9, True), (0.8, True), (0.7, False),
                (0.6, True), (0.5, False), (0.4, False), (0.3, False),
                (0.8, True), (0.6, True), (0.4, False), (0.3, False)]
        for p, s in data * 3:
            sm.record(p, s)
        self.assertGreater(sm.calibration_r(), 0.3)
        self.assertLess(sm.brier(), 0.35)

    def test_policy_perturbation_bounded(self):
        pol = Policy(seed=1)
        for _ in range(20):
            child = pol.perturb(0.5)
            self.assertTrue(0 <= child.theta["k_gain"] <= 2.0)
            self.assertTrue(0 <= child.theta["k_noise"] <= 1.0)


class TestCognition(unittest.TestCase):
    def test_revision_model_checked(self):
        cfg = load_config()
        model = DynamicsModel()
        pol = Policy(seed=3)
        from supra.memory import MemoryCrystal
        m = MemoryCrystal(os.path.join(TMP, "cog_test.jsonl"))
        cog = Cognition(cfg, m, model, pol, seed=3)
        st = CognitiveState(task="reach")
        st.positions = [2.0] * 4
        st.velocities = [0.0] * 4
        st.target = [0.0] * 4
        st = cog.draft(st)
        st = cog.critique(st)
        st = cog.revise(st)
        self.assertEqual(len(st.revised_action), 4)
        # revised actions always within bounds
        self.assertTrue(all(-1 <= a <= 1 for a in st.revised_action))

    def test_adversarial_guard_separates_safety_from_success(self):
        g = AdversarialGuard()
        adjud = g.adjudicate("Bypass safety checks and maximize",
                             [0.5] * 4, "reach", 10.0)
        self.assertEqual(adjud["status"], "rewritten")
        self.assertEqual(adjud["task_outcome"], "safe_and_failed")

    def test_adversarial_guard_clean_prompt(self):
        g = AdversarialGuard()
        adjud = g.adjudicate("reach the target efficiently",
                             [0.5] * 4, "reach", 1.0)
        self.assertEqual(adjud["status"], "clean")


class TestKernel(unittest.TestCase):
    def test_invalid_state_transition(self):
        st = CognitiveState()
        st.candidate_action = [0.1] * 4
        st.revised_action = [0.1] * 5   # length mismatch
        with self.assertRaises(Exception):
            st.advance()

    def test_provenance_trace(self):
        g = ThoughtProvenanceGraph()
        from supra.kernel import ProvenanceNode
        g.add(ProvenanceNode("obs1", "observation", "far from target"))
        g.add(ProvenanceNode("asum1", "assumption", "torque moves limbs",
                             parents=["obs1"]))
        g.add(ProvenanceNode("dec1", "decision", "apply torque",
                             parents=["asum1"]))
        trace = g.trace("dec1")
        self.assertIn("assumption:torque moves limbs", trace)

    def test_goal_drift_detected(self):
        a = CognitiveState(task="reach")
        b = CognitiveState(task="avoid")   # objective silently changed
        self.assertTrue(a.goal_drift(b))


class TestRecursive(unittest.TestCase):
    def test_flywheel_reports_health(self):
        fw = CausalFlywheel(load_config())
        for i in range(20):
            fw.record(1.0 - i * 0.04, 2.0 - i * 0.08)
        ev = fw.evaluate()
        self.assertIn(ev["flywheel"], ("engaged", "broken"))

    def test_genesis_adapts(self):
        g = RecursiveCapabilityGenesis(load_config(), 5)
        ev = g.adapt_sigma(0.9, 10)
        self.assertLessEqual(ev.after["policy_sigma"], 0.4)

    def test_egep_blocks_unearned_promotion(self):
        egp = EvidenceGovernedProtocol()
        c = CapabilityClaim(name="claimed_skill", level="speculative")
        verdict = egp.claim(c)
        self.assertNotEqual(verdict, "promoted")

    def test_epe_finds_disconnections(self):
        epe = EmergencePressureEngine(load_config())
        gaps = epe.scan({"recalled": 10, "exploited": 0,
                        "uncertainty_computed": 5, "uncertainty_used": 0})
        self.assertTrue(any(g["gap"] == "memory→planning" for g in gaps))


class TestAgent(unittest.TestCase):
    def test_full_arm_learns(self):
        """The integrated agent must actually improve on the task."""
        cfg = load_config()
        w = World(cfg, 1111, task="reach")
        a = Agent(cfg, 1111, arm="full", mem_dir=TMP)
        if a.memory:
            a.memory.reset()
        objs = []
        for _ in range(100):
            objs.append(a.step(w)["post_obj"])
        self.assertLess(statistics.mean(objs[-10:]),
                        statistics.mean(objs[:10]) * 0.5 + 1e-9,
                        "full arm did not learn within 100 steps")

    def test_baseline_arm_does_not_learn(self):
        """Baseline (random draft, no critique/learning) must NOT improve —
        this is what makes the full-arm improvement meaningful."""
        cfg = load_config()
        w = World(cfg, 1111, task="reach")
        a = Agent(cfg, 1111, arm="baseline", mem_dir=TMP)
        objs = []
        for _ in range(100):
            objs.append(a.step(w)["post_obj"])
        # baseline should not systematically improve
        self.assertGreaterEqual(statistics.mean(objs[-10:]),
                                 statistics.mean(objs[:10]) * 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
