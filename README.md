# Web console load: raw results

Baseline `42e031eb0`, candidate `25e35f2a7`. `bench/conditions.txt` has the setup.

- `bench/1-A.json` to `bench/4-A.json`: the four runs in order. A is the baseline and B is the candidate. Each value is the median of 7 page loads.
- `bench/api-*.json`: chat requests and 50 page loads at once, on each build.
- `leaks/`: memory and live blob URLs after repeated actions.
- `scripts/`: the scripts. They need `playwright`.
