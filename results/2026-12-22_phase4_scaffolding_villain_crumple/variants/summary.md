# Villain crumple tuning runs (2026-12-22, Bullet in Houdini 21.0.671 on the laptop CPU)

Each folder has its run (mp4, stills, bullet.json, hip) and `config.yaml`. The adopted run is the folder above.

| run | tubes | plank glue (inside / to frame, N·s) | clench (width, twist °/m) | what happened |
|---|---|---|---|---|
| 1_10hz_weak_planks | 10 Hz | 15 / 25 | 55-45%, 6-9 | planks in pieces and the frame wobbling like noodles by 1.0 s; squeezed to a column, slumps into a heap. Its 0.45 s release also removed 7 joints that had already turned Soft (fixed: releases act on glue only) |
| 2_20hz_planks_60 | 20 Hz | 60 / 50 | 70-60%, 6-9 | frame holds through the shudders; lower planks go at the strain, before the clench |
| 3_35hz_planks_60 | 35 Hz | 60 / 50 | 70-60%, 6-9 | crisper frame; planks still go early |
| 4_35hz_strong_planks_full_squeeze | 35 Hz | 200 / 80 | 70-60%, 6-9 | planks snap at the timed release (64 joints); the clench folds it into a tall twisted column first |
| (adopted) | 35 Hz | 200 / 80 | 80-70%, 4-6 | crumples inward and wrung, a recognisable mass; leans and goes down into a flattened tangle with loose boards |
