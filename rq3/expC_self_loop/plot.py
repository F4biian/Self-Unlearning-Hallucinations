import importlib.util
import os

# The figures and tables of experiment A (expA_self_unlearning/plot.py) for the second round.

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
spec = importlib.util.spec_from_file_location("expA_plot", os.path.join(os.path.dirname(CURR_DIR), "expA_self_unlearning", "plot.py"))
expA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(expA)

expA.OUT_DIR = os.path.join(CURR_DIR, "results")
expA.PREFIX = "loop"
expA.ARMS = [("base", "Base"), ("weighted_b1_kl", "Round 1, own labels, KL"), ("loop_weighted_b1_kl", "Round 2, own labels, KL"),
             ("loop_random_b1_kl", "Round 2, random labels, KL")]
expA.TABLE_ARMS = expA.ARMS
expA.UNLEARNED = ["weighted_b1_kl", "loop_weighted_b1_kl", "loop_random_b1_kl"]
expA.MODELS = [("weighted_b1_kl", "Round 1, own labels, KL", "#CC6677"), ("loop_weighted_b1_kl", "Round 2, own labels, KL", "#AA4499"),
               ("loop_random_b1_kl", "Round 2, random labels, KL", "#999933")]
expA.main()
