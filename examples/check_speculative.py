"""Check draft acceptance and greedy equivalence for a selected verifier."""
import argparse
from test_speculative_rounds import RoundTest

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true")
    cached = parser.parse_args().cached
    case = RoundTest("test_forced_rejections")
    case.modes = (cached,)
    result = case.run()
    if not result.wasSuccessful():
        raise AssertionError(result.errors + result.failures)
    print(f"PASS: target-only tokens and first-round acceptance, cached={cached}")
