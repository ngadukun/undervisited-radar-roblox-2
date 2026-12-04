# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/downloads/release/python-3.13.0/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A stdlib-only Python entry for the make.fun competition
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500, 15 paid places). Given one snapshot of Roblox games, it ranks the
under-25,000-visit games most likely to pass 100,000 visits within the next
30 days.

## How it works

A logistic regression over 19 features scores every eligible game:

- **Three growth estimators separate sustained growers from one-day
  spikes.** The plain OLS slope of log daily visits is spike-sensitive, so
  it is penalised (negative weight). The winsorised OLS slope and the
  Theil–Sen median pairwise slope are spike-robust and carry the strongest
  positive weights.
- **New launches are scored mostly on level** — mean non-zero daily visits
  against the visits still needed to reach 100,000.
- **Flat high-quality games are not chased.** Session length and favourite
  rate help, but a flat slope keeps the probability low.
- **Platform drift gates the output.** R is the whole snapshot's last-day
  visits over its first-day visits: quiet weeks drift down (~1.2), normal
  weeks are flat (~1.4–1.6), viral weeks drift up (~1.8–2.4), and
  no-breakout weeks sit near ~0.95. When R < 1.08 the answer is empty, and
  R caps how many picks may be listed (2 / 6 / 10).

The weights, means and standard deviations were fitted on the public
practice snapshots shipped with the competition kit. See the module
docstring in `main.py` for the full feature definitions.

## Practice results

Scored with the kit checker (`node examples/reference/checker/pack/main.ts`),
bar 0.4 on the practice snapshots, bar 1.0 on the brief's example:

| Case | Score | Result |
| ---- | ----- | ------ |
| ex1  | 1.00  | pass   |
| p01  | 0.00  | fail   |
| p02  | 1.00  | pass   |
| p03  | 0.30  | fail   |
| p04  | 0.34  | fail   |
| p05  | 0.42  | pass   |
| p06  | 0.52  | pass   |
| p07  | 0.65  | pass   |
| p08  | 0.80  | pass   |
| p09  | 0.61  | pass   |
| p10  | 1.00  | pass   |
| p11  | 1.00  | pass   |
| p12  | 1.00  | pass   |

10 of 13 pass.

## Usage

```sh
python3 -P -s main.py [input.json [output.json]]
```

- Reads the single sorted-first `*.in` file from `$MAKEFUN_INPUT_DIR`
  (default `/input`), or the path given as the first argument.
- Writes `{"ranked": [...]}` (compact JSON + newline) to
  `$MAKEFUN_OUTPUT_DIR/<stem>.out` (default `/output`), or the path given
  as the second argument.
- On unreadable or unparseable input it writes `{"ranked": []}`.

No network, no third-party packages, deterministic — the same input always
produces byte-identical output.

## License

MIT — see [LICENSE](LICENSE).
