# Web console load: raw results

Baseline `42e031eb0`, candidate `6c1a744d0`. `bench/conditions.txt` has the setup.

- `bench/1-A.json` to `bench/4-A.json`: the four runs in order. A is the baseline and B is the candidate. Each value is the median of 7 page loads. `kb` here also counts the live status stream, so it changes with the time that the page is open.
- `bench/bytes.json`: downloaded bytes, with the console's files and the other requests apart.
- `pixels.json`: screenshots compared with the baseline.
- `leaks/`: live blob URLs after opening and closing the Share card.
- `before-review/`: checks on `25e35f2a7`, before the last two commits. The page text in each language, chat requests, and 50 page loads at once.
- `scripts/`: the scripts. They need `playwright`.
