# Maps

`two_rooms.wad` is a single small test map (one door, one monster, an exit). It's here so you can
check your setup and run `validate.py`. It is **not** an evaluation map and won't teach an agent
much.

Evaluation uses hidden, unseen maps across four tiers (see [docs/EVALUATION.md](../docs/EVALUATION.md)).
Finding or building a varied set of training maps is part of the challenge. Any WAD that ViZDoom can
load works with `doom_env`:

```python
from doom_env import make_env
env = make_env("path/to/your.wad", "MAP01", episode_ticks=2100)
```

Evaluation runs with the `freedoom2.wad` IWAD (bundled with ViZDoom), skill 3 and the vanilla engine.

To dry-run your agent on your own maps: `python validate.py --map path/to/your.wad:MAP05`.

## Generated training suite

`manifest.json` contains 512 generated training maps, 64 dev maps, and 64 validation maps. The four
families cover open combat routes, branching navigation, key-and-lock progression, and two-lock
gauntlets. Train/dev/validation use different seeds and are checked for exact route-topology leaks.
Every map passed static graph checks plus a ViZDoom runtime reset/observation check; details are in
[`qa_report.json`](qa_report.json). Only the `train` split is eligible for training.

Regenerate the suite and run engine QA with:

```powershell
python -m tools.maps.generate --train 512 --dev 64 --val 64 --output maps/generated_v2 --manifest maps/manifest.json
python -m tools.maps.qa --manifest maps/manifest.json
```

The generator writes compact UDMF PWADs using the bundled Freedoom2 texture set. It is a useful
large curriculum, but the public [Doomworld /idgames archive](https://legacy.doomworld.com/idgames/)
contains many more human-authored WADs. Real WADs still need IWAD, engine, map-name, and runtime
compatibility checks before inclusion. The [OBSIDIAN level generator](https://github.com/obsidian-level-maker/obsidian-level-maker.github.io)
can also batch-generate vanilla-compatible maps for additional structural diversity.
