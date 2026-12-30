# Moonshot: beat the slime mould — entry

**Practice score:** 76.2 average across the five practice cities; real railway beaten in 5/5 cities.

**How the recipe works:** The program builds a 2-edge-connected backbone over all 50 peaks, taking the shortest of an exact minimum 2-edge-connected spanning subgraph (MILP with cut separation), a minimum tree augmentation (MILP), a greedy bridge-covering tree, and a deterministic TSP 2-opt cycle, each after a greedy detour augmentation. It then greedily adds short branches from any point on an existing edge to high-population cells until 80% of the population is within 1 km of track.

**Biggest saving change:** Replacing a hand-built TSP/2-edge-connected core with the exact 2ECSS MILP and choosing the shortest candidate after detour augmentation; the branch step also attaches anywhere along an edge, not only at existing nodes.

**Where it may fail:** Hidden cities whose real railway already has `people_near` above 0.80, or whose real mean detour is below the fixed 1.30 target. Very compact cities with unusually cheap real rail (Warsaw is the practice example) can score above 100 because the fixed 80% coverage target adds many branches. The target was chosen for a safety margin over the practice maximum real coverage of 0.734.

## Files

- `entry.py` — standalone worker, invoked as `python entry.py city.json network.json`.
- `preview.png` — the kit's poster for the practice run.
- `score.json` — the kit's practice score details.

The final environment supplies NumPy, SciPy, NetworkX and the other packages listed in the task. No city files, stored networks or internet access are used by `entry.py`.
