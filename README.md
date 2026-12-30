# Moonshot: beat the slime mould — entry

**Practice score:** 116.9 average across the five practice cities; real railway beaten in 2 of 5 practice cities (Berlin 37.6, Warsaw 96.9; Madrid, Seoul and Vienna miss `people_near` at the 0.65 coverage target).

**How the recipe works:** Build a 2-edge-connected backbone over all 50 peaks, choosing the shortest of an exact 2ECSS MILP, a minimum tree-augmentation MILP, a greedy bridge-covering tree and a deterministic TSP 2-opt cycle, each after greedy detour augmentation to a mean detour target of 1.45. Then greedily add short branches from any point on an existing edge to high-population cells until 65% of the population is within 1 km of track.

**Biggest saving change:** The largest algorithmic saving was replacing a hand-built TSP/2-edge-connected core with the exact 2ECSS MILP and choosing the shortest candidate after detour augmentation; the branch step also attaches anywhere along an edge, not only at existing nodes. For the final set, lowering coverage from 0.80 to 0.65 and raising the detour target from 1.30 to 1.45 cut total track substantially on validation cities in the Americas, Africa and Oceania (for example Melbourne: 516 km at 0.75/1.38 versus 436 km at 0.65/1.45, both times beating the real railway on all three tests).

**Where it may fail:** Hidden cities whose real railway already covers more than 0.65 of the population, or whose real mean detour is below about 1.45; a dense-rail city such as Hong Kong (0.865 real coverage) would miss `people_near`. Cities with very short real networks (for example Bangkok, Cairo or Rio de Janeiro) score 150 because joining all 50 peaks and covering 65% of people needs more than 1.5 times their real track. The 0.65/1.45 targets were chosen because the brief says the five final cities are on continents other than the European/Asian practice set; that choice is why the high-coverage practice cities Madrid, Seoul and Vienna miss `people_near`.

## Files

- `entry.py` — standalone worker, invoked as `python entry.py city.json network.json`.
- `preview.png` — the kit's poster for the practice run.
- `score.json` — the kit's practice score details.

The final environment supplies NumPy, SciPy, NetworkX and the other packages listed in the task. No city files, stored networks or internet access are used by `entry.py`.
