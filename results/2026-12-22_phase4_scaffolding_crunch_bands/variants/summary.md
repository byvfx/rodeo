# Belts tuning runs (2026-12-22, Bullet in Houdini 21.0.671 on the laptop CPU)

Each folder has its run (mp4, stills, bullet.json, hip) and `config.yaml`, the config it ran: configs/phase4_scaffolding_crunch_bands.yaml
as it stood then. Kept, failures included, to show how the belts got there.

| run | what changed | what happened |
|---|---|---|
| 1_rings_in_the_heap | bands as vertical rings round a 0.8 m ball | rings inside the 2.4 m heap, half below ground; bands turned 15-61° |
| 2_horizontal_belts | four horizontal belts round the heap's outline | off target 0.1-1.7 m, turn 8-59°: the glue never gave |
| 3_soft_from_start_40hz | wrap joints Soft from the start, 40 Hz / 1.5° | wrapped ledgers sag before the first beat; crumple |
| 4_soft_from_start_60hz | the same at 60 Hz / 1° | barely less sag |
| 5_released_20hz | glue released into Soft at 3.0 s, 20 Hz / 0.5° | belts crumple, turn 160-390° of 104-119° |
| 6_released_40hz | 40 Hz / 1.5° | turn 109-216° |
| 7_released_60hz_adopted | 60 Hz / 1.5°, the config's setting | turn 52-210°, most 64-134°; bullet_belts_closeup.mp4 shows the belt ledgers in red |
| 8_released_80hz | 80 Hz / 2.0° | bent too little, 16-109° |

Runs 1-4 wrote Bullet's Soft `enable*` switches as floats, which Bullet ignores: their Soft joints had no angular spring
and no plasticity. Runs 5-8 write them as integers.
