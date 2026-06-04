"""Fast sanity check for the supplementary bundle.

This runs a very small random instance through the exact DP solver to confirm
that imports and core functionality work.

Usage:
  cd python_src
  python sanity_check.py
"""

from scalability import scalability


def main() -> None:
    # Small configuration intended to finish quickly.
    scalability(
        algo_type="DP_exact",
        seed=1,
        nn=[31],
        tt=[3],
        kk=[3],
        no_of_trials=1,
        facility_prob=0.5,
        output=__import__("sys").stdout,
    )


if __name__ == "__main__":
    main()
