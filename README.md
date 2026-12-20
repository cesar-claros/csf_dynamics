# CSF dynamics

This project asks whether quantities computed from ID data alone can tell where unseen inputs land relative to the ID classes, well enough to choose a confidence scoring function (CSF) without OOD data. It starts with a pilot: ResNet-18 models trained from scratch on Imagenette, with checkpoints over the epochs.

The protocol, with the gates and the decision rule, is in `../documentation/imagenette_dynamics_protocol_2026-11-10.md`. Stage D has its own protocol, `../documentation/time_and_collapse_protocol_2026-11-12.md`. The paper code is a read-only submodule at `external/ood_systematic`, pinned to commit `563fb63`. This project imports its CSF and NC classes and does not copy or edit them.

## Contents

| Path | Purpose |
|---|---|
| `dynamics/config.py` | Fixed values of the protocols: checkpoints, recipes (A, B, C1 to C3, D1 to D5), stages. |
| `dynamics/data.py` | ID splits, external sets, and the ID-only stand-in sets. |
| `dynamics/model.py` | ResNet-18 and the pooled features of its four stages. |
| `dynamics/train.py` | Trains one run and keeps its checkpoints (HPC). |
| `dynamics/paper_api.py` | Calls the paper's 21 CSFs and 8 NC metrics on our features. |
| `dynamics/scores.py` | All 23 CSFs: the paper's 21, kNN distance, and feature norm. Also the CSF groups of amendment A1. |
| `dynamics/metrics.py` | AUROC, FPR@95, AURC, and AUGRC. |
| `dynamics/descriptors.py` | ID-only descriptors (with CDNV and the other collapse metrics without an inversion), placement descriptors, and the three metric conventions of Stage D. |
| `dynamics/evaluate.py` | Evaluates every checkpoint of a run (HPC). |
| `dynamics/run_stage.py` | Trains and evaluates the runs of a stage (HPC). |
| `dynamics/analyze_e.py` | Stage E gates, rosters, convergence, design-regime check, and analyses E1 to E7 (local). |
| `dynamics/analyze_step0.py` | Step 0: the two rules of amendment A4 on more OOD sets and an earlier layer (local). |
| `dynamics/analyze_checks.py` | Four checks on the Stage E and step 0 results, without new runs (local). |
| `dynamics/analyze_refcheck.py` | Reference check: the decline of each fitted score under three reference sets, and which descriptors index the scores through a reset (local). |
| `dynamics/analyze_selection.py` | Checkpoint selection with ID-only rules against a trivial rule (local). |
| `dynamics/analyze_multimetric.py` | Score selection from several ID-only metrics together, with one run or one recipe family left out (local). |
| `dynamics/rules.py` | Fits the selection rules of Stage C on the earlier runs and writes them to `dynamics/frozen/stage_c_rules.json` (local). |
| `dynamics/analyze_c.py` | Stage C: applies the frozen rules to the new runs and reads the result with the decision rule of amendment A5 (local). |
| `dynamics/analyze_c2.py` | Second test of the frozen all-metrics rule on three more recipes, amendment A6 (local). |
| `dynamics/analyze_shortlist.py` | Shortlists of scores from the frozen rules against fixed and random shortlists (local). |
| `dynamics/build_subset.py` | Builds the 100-class ImageNet subset of Stage H from parquet files (HPC). |
| `dynamics/analyze_h.py` | Stage H: the gate after phase 1, the freeze of the rules, and the test on phase 2 (local). |
| `dynamics/analyze_valonly.py` | Post hoc check: a rule from the stored validation statistics against one from training statistics (local). |
| `dynamics/analyze_t.py` | Amendment A7: freezes the rules from the wider validation statistics and tests them on four new recipes (local). |
| `dynamics/analyze_u.py` | Amendment A8: tests the frozen all-tiers rule of amendment A7 on four more recipes, with a second fit as a secondary rule (local). |
| `dynamics/analyze_v.py` | Amendments A9 and A10: freezes and tests the rules for the correct-only target of the paper. Part 1 has 10 classes, part 2 has 100 classes, and part 3 has 10 classes without label smoothing (local). |
| `dynamics/analyze_y.py` | Amendment A11: checks if the fixed NCI score stays within 1 point at a weight decay of 5e-3 with 100 classes. It has no rule (local). |
| `dynamics/analyze_r.py` | Amendment A13: applies the frozen rule of amendment A12 part 1 to runs of another architecture (ResNet-50, DenseNet-121), with no new fit (local). |
| `dynamics/draw_recipes.py` | Amendments A14, A15, and A20: draws the recipes, once, into `dynamics/frozen/a14_recipes.json`, `a15_recipes.json`, and `a20_recipes.json` (local). |
| `dynamics/build_sets_parquet.py` | Amendment A15: lists the image counts of the ImageNet classes (HPC), draws the 32 new ID class sets (local, once), and builds their folders from the parquet files, with gate D (HPC). |
| `dynamics/draw_class_sets.py` | Amendment A20: holds the official class names of Food-101 and of OrganAMNIST, and draws the class sets of both, once, into `dynamics/frozen/a20_class_sets.json` (local). |
| `dynamics/build_sets_food101.py` | Amendment A20: builds the folders of the 10 Food-101 class sets from the official folder, with gate D and a manifest (HPC). |
| `dynamics/build_sets_medmnist.py` | Amendment A20: builds the folders of the 4 OrganAMNIST class sets and the medical OOD sets from the MedMNIST files, with gate D and a manifest (HPC). |
| `dynamics/analyze_f.py`, `dynamics/frozen/stage_s_tabrule.json` | Amendment A20: applies the frozen choices of amendment A15 to the runs on Food-101 and on OrganAMNIST, with one outcome letter for the ridge rule and one for the rule with TabPFN-3.5 (`freeze`, `gates`, `room`, `export-tab`, `test`). The file holds the learner of the second rule and the hash of its 186 fit rows. Nothing is fitted for a letter (local). |
| `dynamics/zoo_list.py` | Amendment A16: makes the frozen list of the public ImageNet-1k models of torchvision, with family, lineage, and two tags (local, once). |
| `dynamics/extract_imagenet.py` | Amendment A16: writes the ImageNet validation images and a fixed training subset from the parquet files (HPC). |
| `dynamics/zoo.py` | Amendment A16: evaluates public ImageNet-1k models with the preprocessing of each weight. Nothing is trained (HPC). |
| `dynamics/analyze_i.py` | Amendment A16: the gates and the read with each architecture lineage left out (local). |
| `dynamics/zoo_timm_list.py`, `dynamics/zoo_timm_tags.py` | Amendment A17: make the frozen list of the timm models (new lineages, ResNet-50 recipes, seen lineages) with the head check, the type, and the recipe tag of each model (local, once, in an environment with timm 1.0.31). |
| `dynamics/analyze_j.py` | Amendment A17: freezes the choices that are fitted on the 100 models of amendment A16, and tests them on the timm models with no new fit (local). |
| `dynamics/standin.py`, `dynamics/standin_list.py` | Amendment A18, part 1: 15 candidate stand-in tasks made from ID validation images (finer patch grids, phase scrambling, pasted rectangles, and others), and the frozen list of the 40 models of the pilot. |
| `dynamics/zoo_pilot.py` | Amendment A18, part 1: evaluates the existing and the candidate stand-in tasks on the 40 models. No OOD set is run (HPC). |
| `dynamics/analyze_k.py` | Amendment A18, part 1: the readings of the pilot, which need no fit, and the fixed rule that accepts at most two new tasks (local). |
| `dynamics/heads.py` | Amendment A18, part 2: a classifier that is equal to one linear layer (a 1 by 1 convolution on a pooled feature, or the weighted sum of several linear layers), with the head check. |
| `dynamics/zoo_pool3.py` | Amendment A18, part 2: one loader for each library of the third pool (timm, Hugging Face `transformers`, OpenMMLab `mmpretrain`), the preprocessing of each weight, and the check of the list with random or real weights. |
| `dynamics/zoo_pool3_list.py`, `dynamics/zoo_pool3_tags.py`, `dynamics/zoo_pool3_facts.json` | Amendment A18, part 2: make the frozen list of the third pool, with the documentation facts of each weight (local, once, in an environment with the three libraries). |
| `dynamics/zoo_pool4_list.py`, `dynamics/zoo_pool4_tags.py`, `dynamics/zoo_pool4_recipes.json` | Amendment A19: the list of the new population (timm weights trained with more than the ImageNet-1k labels), its kinds by the name of the weight, the rule for a second head for distillation, and the documented recipe of each weight |
| `dynamics/analyze_l.py` | Amendment A18, part 2: freezes the choices that are fitted on the 215 models of amendments A16 and A17 and the file of a second learner (TabPFN-3.5), reads the gates of a pilot, writes the tables for the fit of the second learner, and tests every frozen choice on the third pool with no new fit (local). |
| `dynamics/analyze_m.py` | Amendment A19: the frozen rule with TabPFN of amendment A18 against eight simple choices on the new population (`gates`, `export-tab`, `test`). Nothing is fitted for the outcome |
| `dynamics/similarity_pass.py`, `dynamics/similarity_measures.py`, `dynamics/analyze_similarity.py`, `dynamics/similarity_inputs.py` | Side study (exploratory): head inputs and pullback metrics on slices between ID images for each public model, the distances between models (linear CKA, MSA), the fixed readings of their association with the choice of a score, and the tables and the reading of the fit with the similarity as extra inputs of the selector |
| `dynamics/assumption_descriptors.py`, `dynamics/analyze_matching.py` | Matching test (exploratory): validation statistics of the stored head inputs of the public models, and the test of the pairing between descriptors of assumptions and families of scores |
| `dynamics/analyze_s.py` | Amendment A15: fits and freezes a rule on runs of several ID sets and a choice from the recipe alone, and tests them on new class sets with the class set as the unit (local). |
| `dynamics/analyze_tabrule.py` | Learner swap for the selection rule: writes the tables of every fit of four earlier reads for another learner, and reads the predictions of that learner against the ridge rule (local). The learner runs in `csf_dynamics_tabpfn`. |
| `dynamics/build_class_sets.py` | Amendment A14: draws the four new ID class sets (local, once) and builds their folders from the 100-class folder, with gate D (HPC). |
| `dynamics/analyze_p.py` | Amendment A14: applies the frozen rule of amendment A12 part 1 to recipes drawn at random, on Imagenette and on new ID classes, with no new fit (local). |
| `dynamics/analyze_z.py` | Amendment A12: freezes and tests the rule from the statistics of each score, part 1 with 10 classes and part 2 with 100 classes, on the far sets and on two secondary targets (local). |
| `dynamics/analyze_loro.py` | Exploratory check, post hoc: rules from each set of ID-only metrics with one recipe left out, against choices with no metric (local). |
| `dynamics/analyze_factors.py` | Exploratory check, post hoc: how much each recipe setting changes the order of the scores, on matched pairs of recipes (local). |
| `dynamics/analyze_augrc.py` | Exploratory check, post hoc: the selection results with two other conventions for the misclassified ID images, the correct-only convention of the paper and the failure convention of the stored AUGRC (local). |
| `dynamics/interpolation.py` | Lists the training accuracy at each checkpoint of a run, for gate I of Stage D (HPC). |
| `dynamics/analyze_d.py` | Stage D: gates I, P, and M, and the rules for questions Q1 to Q4 (local). |
| `tests/` | Unit tests and an end-to-end test on tiny images. No GPU needed. |
| `requirements-hpc.txt` | The packages that an x9 image built before 2026-11-10 lacks, with exact versions. |

## Local setup

```bash
git clone --recurse-submodules <repository-url>
```

```bash
uv sync
```

```bash
uv run pytest
```

## Data on the HPC

Imagenette and Imagewoof, 160 px versions, from the fastai repository. Textures (DTD) is already on the HPC.

```bash
wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz && tar xzf imagenette2-160.tgz
```

```bash
wget https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-160.tgz && tar xzf imagewoof2-160.tgz
```

`--textures-dir` takes any folder. The code reads every image file below it.

## HPC runs

Run these from the repository folder inside the x9 container (`x9_imagenet.sif`: Python 3.12, torch 2.6.0+cu124, torchvision 0.21.0+cu124; definition in `Systematic_OOD/container/x9/`). The runs do not need `fd_shifts` or its `.env` file.

Amendment A18, part 2 needs two more libraries. The image `csf_dynamics_env.sif` (definition in `../container/`) is the x9 image with the same package versions plus these libraries. See the section of that amendment.

The paper's CSF classes import `torch-pca` and `torchmetrics`. An image built from the x9 definition on or after 2026-11-10 has both. An older x9 image lacks them. For an older image, install them once into a folder outside the container and add that folder to `PYTHONPATH`. `--no-deps` keeps pip away from the container's torch:

```bash
python -m pip install --no-deps --target /path/to/csf_dynamics_env -r requirements-hpc.txt
```

Set the paths in every new shell. Keep the output folder outside the repository folder:

```bash
export DYN_ROOT=/path/to/csf_dynamics_runs IMAGENETTE_DIR=/path/to/imagenette2-160 IMAGEWOOF_DIR=/path/to/imagewoof2-160 TEXTURES_DIR=/path/to/dtd
```

Check the environment. This prints the versions and then `ok`:

```bash
python -c "import torch, torchvision, numpy; from dynamics import paper_api; paper_api.install(); import src.csfs; print(torch.__version__, torchvision.__version__, numpy.__version__, torch.cuda.is_available()); print('ok')"
```

First run, to measure the time and check gates G1 and G2 before the other runs start:

```bash
nohup python -m dynamics.run_stage --only A_seed0 --out-root "$DYN_ROOT" --imagenette-dir "$IMAGENETTE_DIR" --imagewoof-dir "$IMAGEWOOF_DIR" --textures-dir "$TEXTURES_DIR" > dyn_first.log 2>&1 &
```

Stage E, 10 main runs:

```bash
nohup python -m dynamics.run_stage --stage e_main --out-root "$DYN_ROOT" --imagenette-dir "$IMAGENETTE_DIR" --imagewoof-dir "$IMAGEWOOF_DIR" --textures-dir "$TEXTURES_DIR" > dyn_e_main.log 2>&1 &
```

Stage E, 20 held-out-class runs:

```bash
nohup python -m dynamics.run_stage --stage e_heldout --out-root "$DYN_ROOT" --imagenette-dir "$IMAGENETTE_DIR" --imagewoof-dir "$IMAGEWOOF_DIR" --textures-dir "$TEXTURES_DIR" > dyn_e_heldout.log 2>&1 &
```

Gate G3, a second extraction of 3 checkpoints of each seed-0 main run:

```bash
nohup python -m dynamics.run_stage --stage e_main --recheck --out-root "$DYN_ROOT" --imagenette-dir "$IMAGENETTE_DIR" --imagewoof-dir "$IMAGEWOOF_DIR" --textures-dir "$TEXTURES_DIR" > dyn_recheck.log 2>&1 &
```

Run one command at a time on a GPU. A command can restart: it skips complete runs, resumes a stopped training from its last epoch, and skips evaluated checkpoints. Each run folder `$DYN_ROOT/runs/<run>/` holds `checkpoints/` (about 1 GB), `results_f64/` (one JSON file per checkpoint), `train_log.csv`, `meta.json`, and `manifest.json`.

To evaluate existing runs again without training, add `--skip-train`. This is how the Stage E runs get their float64 results:

```bash
nohup bash -c "python -m dynamics.run_stage --stage e_main --skip-train --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR && python -m dynamics.run_stage --stage e_main --recheck --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR && python -m dynamics.run_stage --stage e_heldout --skip-train --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR" > dyn_stage_e_f64.log 2>&1 &
```

### Step 0: more OOD sets and an earlier layer (amendment A4)

This evaluates the saved checkpoints of the 10 main runs again, with seven more OOD sets and with the head-free CSFs at stages 1 to 3. It trains nothing. The results go to `results_f64_step0/`. Use exactly these set names, because the analysis reads them:

```bash
export OOD=/path/to/openood/folder
```

```bash
nohup python -m dynamics.run_stage --stage e_main --skip-train --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_step0.log 2>&1 &
```

Each extra set contributes at most 5,000 images (`--extra-limit`). Local analysis:

```bash
uv run python -m dynamics.analyze_step0 --results-root dyn_results
```

Pack the results without the checkpoints:

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_e.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs
```

### Stage D: time, collapse, and conventions

Stage D trains 25 new runs: 5 arms (D1 to D5) with 5 seeds each. Each run has 500 epochs and 38 checkpoints. The learning rate falls to 0.01 by epoch 100 and then stays constant. Each run uses the step 0 evaluation, so set `OOD` as above and use exactly the same set names.

First, 2 runs (`D1_seed0` and `D2_seed0`). Read only their training logs and gate I, to find a schedule problem before the other 23 runs:

```bash
nohup python -m dynamics.run_stage --stage d_first --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_d_first.log 2>&1 &
```

Check gate I for these runs. This prints the first checkpoint with 100% accuracy on the training set without augmentation (`t0`), and the accuracy at each checkpoint from epoch 60. The training log does not show this value for D2, because its accuracy column uses augmented images:

```bash
python -m dynamics.interpolation --out-root $DYN_ROOT --runs D1_seed0 D2_seed0
```

Gate I needs `t0` of 200 or less for `D2_seed0`. If the value is larger or the run never reaches 100%, stop and report the listing. The protocol then lowers the floor of the learning rate by an amendment.

Then the full stage. It skips the 2 complete runs:

```bash
nohup python -m dynamics.run_stage --stage d --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_d.log 2>&1 &
```

Gate G3, a second extraction of 3 checkpoints of the seed-0 run of each arm:

```bash
nohup python -m dynamics.run_stage --stage d --recheck --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_d_recheck.log 2>&1 &
```

Pack the Stage D results only:

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_d.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/D*
```

Local analysis. The report goes to `dynamics/outputs/stage_d_report.md`, and the tables go to `dynamics/outputs/stage_d/`:

```bash
uv run python -m dynamics.analyze_d --results-root dyn_results
```

A question whose gate fails gets the verdict "not decided". Each run needs about 1.7 GB for its 38 checkpoints.

### Stage C: frozen selection rules on new recipes (amendment A5)

Stage C trains 15 new runs of 200 epochs: three fresh seeds of recipes A and B, and three seeds of each new recipe (C1, C2, C3). The selection rules are already fixed in `dynamics/frozen/stage_c_rules.json`. Do not build that file again after the first Stage C run: the analysis accepts only the file with the recorded hash. Set `OOD` as for step 0.

First, one run with label smoothing, to measure the time and to check the log:

```bash
nohup python -m dynamics.run_stage --only C2_seed0 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_c_first.log 2>&1 &
```

Then the full stage. It skips the complete run (about 6.5 GPU-hours, estimated):

```bash
nohup python -m dynamics.run_stage --stage c --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_c.log 2>&1 &
```

Pack the Stage C runs. The fresh seeds of A and B have the numbers 5 to 7:

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_c.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/C?_seed? runs/A_seed[567] runs/B_seed[567]
```

Local analysis, after `tar xzf dyn_stage_c.tgz -C dyn_results`. It also needs the earlier `results_f64_refcheck` folders, which are local already. The report goes to `dynamics/outputs/stage_c_report.md`:

```bash
uv run python -m dynamics.analyze_c --results-root dyn_results
```

### Second test of the all-metrics rule (amendment A6)

Nine new runs of 200 epochs: three seeds of each recipe C4, C5, and C6. The rule under test is already in `dynamics/frozen/stage_c_rules.json`, and a second rule is in `dynamics/frozen/stage_c2_rules.json`. Do not build either file again. Set `OOD` as for step 0. About 4.2 GPU-hours, estimated:

```bash
nohup python -m dynamics.run_stage --stage c2 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_c2.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_c2.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/C[456]_seed?
```

Local analysis, after `tar xzf dyn_stage_c2.tgz -C dyn_results`. The report goes to `dynamics/outputs/stage_c2_report.md`:

```bash
uv run python -m dynamics.analyze_c2 --results-root dyn_results
```

### Amendment A7: a rule from validation statistics (10 classes)

The plan is `../documentation/validation_statistics_amendment_2026-11-17.md`.

**1. Light pass on the saved checkpoints of the 36 earlier 10-class runs.** It reads the Imagenette validation set only, and it writes `results_f64_valstats/` in each run folder. It reports a run whose checkpoints are missing and continues:

```bash
nohup python -m dynamics.run_stage --stage a7_train --valstats-only --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR > dyn_a7_valstats.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_a7_valstats.tgz runs/*/results_f64_valstats
```

**2. Freeze, local, once.** After `tar xzf dyn_a7_valstats.tgz -C dyn_results`. The hash that it prints goes into the amendment and into `RULES_T_SHA256` of `dynamics/analyze_t.py`, and both go into a public commit before step 3:

```bash
uv run python -m dynamics.analyze_t freeze --results-root dyn_results
```

**3. The 8 runs with the new recipes,** about 3.7 GPU-hours. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage t --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_t.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_t.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/T?_seed?
```

```bash
uv run python -m dynamics.analyze_t test --results-root dyn_results
```

### Amendment A8: the all-tiers rule on four more recipes (10 classes)

The plan is `../documentation/all_tiers_test_amendment_2026-11-17.md`. The rule under test is the all-tiers rule in `dynamics/frozen/stage_t_rules.json`, as amendment A7 froze it. The second fit in `dynamics/frozen/stage_u_rules.json` is a secondary rule. It is frozen, and its hash is in `RULES_U_SHA256` of `dynamics/analyze_u.py`.

**1. The 8 runs with the new recipes,** about 3.7 GPU-hours. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage u --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_u.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_u.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/U?_seed?
```

**2. The test, local.** After `tar xzf dyn_stage_u.tgz -C dyn_results`. It stops if one of the two rules files does not have its frozen hash:

```bash
uv run python -m dynamics.analyze_u test --results-root dyn_results
```

**3. Exploratory check of the convention for the misclassified ID images (post hoc).** The planned tests use the AUROC of all ID images against the unseen images. This check takes two other targets from the stored values of the runs of the five tests, and it writes no rules file:

```bash
uv run python -m dynamics.analyze_augrc --results-root dyn_results
```

### Amendment A9: selection with the correct-only target (10 and 100 classes)

The plan is `../documentation/correct_only_selection_amendment_2026-11-18.md`. The target is the AUROC of the correct ID validation images against the OOD images. From this build on, every evaluation stores the correct-only values (`auroc_correct`, `fpr95_correct`, `aurc_correct`, `augrc_correct`) next to the old values. The two rules files are frozen: `dynamics/frozen/stage_v_rules.json` (part 1) and `dynamics/frozen/stage_w_rules.json` (part 2). Their hashes are in `dynamics/analyze_v.py`.

**1. Part 1, 10 classes: the 12 runs of stage `v`,** about 5.6 GPU-hours. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage v --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_v.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_v.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/V?_seed?
```

**2. Part 2, 100 classes: the 8 runs of stage `w`,** about 13 GPU-hours. It needs the subset folder of Stage H:

```bash
nohup python -m dynamics.run_stage --stage w --eval-epochs 10 20 30 40 50 60 80 100 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $IMAGENET100_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_w.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_w.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/W?_seed?
```

**3. The tests, local.** After `tar xzf dyn_stage_v.tgz -C dyn_results` and the same for part 2. Each test stops if a rules file does not have its frozen hash, or if the stored target and the target from the old values differ (gate M):

```bash
uv run python -m dynamics.analyze_v test --part 1 --results-root dyn_results
```

```bash
uv run python -m dynamics.analyze_v test --part 2 --results-root dyn_results
```

### Amendment A10: selection without label smoothing (10 classes)

The plan is `../documentation/no_label_smoothing_amendment_2026-11-18.md`. The scope is recipes without label smoothing, and the target is that of amendment A9. The rules file `dynamics/frozen/stage_x_rules.json` is frozen, and its hash is in `dynamics/analyze_v.py`.

**1. The 12 runs of stage `x`,** about 5.6 GPU-hours. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage x --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_x.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_x.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/X?_seed?
```

**2. The test, local.** After `tar xzf dyn_stage_x.tgz -C dyn_results`:

```bash
uv run python -m dynamics.analyze_v test --part 3 --results-root dyn_results
```

**3. Exploratory check of the recipe settings (post hoc).** It compares pairs of recipes that differ in one setting (augmentation, weight decay, label smoothing, or learning rate), on the 10-class runs with 200 epochs:

```bash
uv run python -m dynamics.analyze_factors --results-root dyn_results
```

### Amendment A11: the fixed score at high weight decay (100 classes)

The plan is `../documentation/fixed_score_high_weight_decay_amendment_2026-11-19.md`. The check has no rule. The fixed choices are frozen in `dynamics/frozen/stage_y_choices.json`, and the hash is in `dynamics/analyze_y.py`.

**1. The 6 runs of stage `y`,** about 9.6 GPU-hours. It needs the subset folder of Stage H:

```bash
nohup python -m dynamics.run_stage --stage y --eval-epochs 10 20 30 40 50 60 80 100 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $IMAGENET100_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_y.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_y.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/Y?_seed?
```

**2. The check, local.** After `tar xzf dyn_stage_y.tgz -C dyn_results`:

```bash
uv run python -m dynamics.analyze_y test --results-root dyn_results
```

**3. Exploratory read with one recipe left out (post hoc).** The plan and the result are in `../documentation/metrics_leave_one_recipe_out_2026-11-20.md`. The default stages are the 100-class ones. For the 10-class runs, add `--stages c c2 t u v x --out dynamics/outputs/loro_ten_report.md`:

```bash
uv run python -m dynamics.analyze_loro --results-root dyn_results
```

### Amendment A12: a rule from the statistics of each score (10 and 100 classes)

The plan is `../documentation/score_statistics_rule_amendment_2026-11-20.md`. The two rules files are frozen: `dynamics/frozen/stage_z_rules.json` (part 1) and `dynamics/frozen/stage_k_rules.json` (part 2). Their hashes are in `dynamics/analyze_z.py`.

**1. Part 1, 10 classes: the 16 runs of stage `z`,** about 7.5 GPU-hours. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage z --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_z.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_z.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/Z?_seed?
```

**2. Part 2, 100 classes: the 8 runs of stage `k`,** about 12.8 GPU-hours. It needs the subset folder of Stage H:

```bash
nohup python -m dynamics.run_stage --stage k --eval-epochs 10 20 30 40 50 60 80 100 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $IMAGENET100_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_k.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_k.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/K?_seed?
```

**3. The tests, local.** After `tar xzf dyn_stage_z.tgz -C dyn_results` and the same for part 2:

```bash
uv run python -m dynamics.analyze_z test --part 1 --results-root dyn_results
```

```bash
uv run python -m dynamics.analyze_z test --part 2 --results-root dyn_results
```

### Amendment A13: the frozen rule on other architectures (10 classes)

The plan is `../documentation/other_architecture_replication_amendment_2026-11-21.md`. The recipes R1 to R8 (ResNet-50) and N1 to N8 (DenseNet-121) are the recipes of stage `z` with another network. Nothing is fitted: the analysis reads the frozen file `dynamics/frozen/stage_z_rules.json`. Each run is evaluated at 8 checkpoints. A run saves its 23 checkpoints, so stage `r` needs about 36 GB of disk and stage `n` about 12 GB.

**1. The two first runs.** They give the time of a run and show if every score has a value on the larger features. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage r_first --eval-epochs 20 40 60 80 100 120 160 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_r_first.log 2>&1 &
```

```bash
nohup python -m dynamics.run_stage --stage n_first --eval-epochs 20 40 60 80 100 120 160 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_n_first.log 2>&1 &
```

**2. The two stages,** 16 runs each. A run that is complete is skipped, so the first runs are not repeated:

```bash
nohup python -m dynamics.run_stage --stage r --eval-epochs 20 40 60 80 100 120 160 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_r.log 2>&1 &
```

```bash
nohup python -m dynamics.run_stage --stage n --eval-epochs 20 40 60 80 100 120 160 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_n.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_r.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/R?_seed?
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_n.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/N?_seed?
```

**3. The analysis, local.** After `tar xzf dyn_stage_r.tgz -C dyn_results` and the same for stage `n`:

```bash
uv run python -m dynamics.analyze_r --part 1 --results-root dyn_results
```

```bash
uv run python -m dynamics.analyze_r --part 2 --results-root dyn_results
```

### Amendment A14: recipes drawn at random and new ID classes (10 classes)

The plan is `../documentation/random_recipes_new_classes_amendment_2026-11-22.md`. Nothing is fitted: the analysis reads the frozen file `dynamics/frozen/stage_z_rules.json`. The network is ResNet-18, and each recipe has one run.

- **Recipes.** P01 to P48 (part 1) and Q01 to Q48 (part 2) are in `dynamics/frozen/a14_recipes.json`. `dynamics/draw_recipes.py` drew them once.
- **Class sets.** The four sets of part 2 are in `dynamics/frozen/a14_class_sets.json`. Each has 10 ImageNet classes that are not Imagenette or Imagewoof classes, with 9,469 training and 3,925 validation images.
- **Checkpoints.** `--save-epochs 200` keeps only the final checkpoint, about 45 MB for a run. Without it a run keeps 23 checkpoints, about 1 GB.
- **Time.** About 7.5 minutes for a run, so about 6 GPU-hours for each part.
- **The ID folder is checked.** `run_stage` stops before any training if the classes of the ID folder are not those of the runs. So a stage of part 2 runs only with the folder of its class set.

**1. Build the four class sets, once.** It needs the 100-class folder of Stage H. The script copies about 53,600 small images (use `--link` for symbolic links). It prints the hash of the frozen file, and the image counts, the hash of the split, and gate D for each set:

```bash
export A14_SETS_DIR=/path/to/a14_class_sets
```

```bash
python -m dynamics.build_class_sets --source $IMAGENET100_DIR --out $A14_SETS_DIR
```

**2. The first run of part 2.** It shows that the new folders work and gives the accuracy on new classes. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage q_first --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $A14_SETS_DIR/set1 --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_q_first.log 2>&1 &
```

**3. Part 1: the 48 runs of stage `p`,** on Imagenette:

```bash
nohup python -m dynamics.run_stage --stage p --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_p.log 2>&1 &
```

**4. Part 2: the four stages `q1` to `q4`,** 12 runs each, each with the folder of its class set. The first run is not repeated:

```bash
nohup python -m dynamics.run_stage --stage q1 --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $A14_SETS_DIR/set1 --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_q1.log 2>&1 &
```

```bash
nohup python -m dynamics.run_stage --stage q2 --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $A14_SETS_DIR/set2 --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_q2.log 2>&1 &
```

```bash
nohup python -m dynamics.run_stage --stage q3 --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $A14_SETS_DIR/set3 --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_q3.log 2>&1 &
```

```bash
nohup python -m dynamics.run_stage --stage q4 --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $A14_SETS_DIR/set4 --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_q4.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_p.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/P??_seed0
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_q.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/Q??_seed0
```

**5. The analysis, local.** After `tar xzf dyn_stage_p.tgz -C dyn_results` and the same for stage `q`:

```bash
uv run python -m dynamics.analyze_p --part 1 --results-root dyn_results
```

```bash
uv run python -m dynamics.analyze_p --part 2 --results-root dyn_results
```

```bash
uv run python -m dynamics.analyze_p --together --results-root dyn_results
```

The analysis stops if a run of the stage has no results. A recipe is not replaced. If the training of a run failed (for example, a loss that is not finite), add `--count-missing-as-failed`: the recipe then counts as a failure of gate T.

### Amendment A15: a rule fitted on several ID sets against a choice from the recipe (10 classes)

The plan is `../documentation/several_id_sets_rule_amendment_2026-11-23.md`. The rule under test and the choice by cell are in the frozen file `dynamics/frozen/stage_s_rules.json`. They were fitted on the 186 earlier ResNet-18 runs. The test has 32 new class sets with 4 recipes each (S001 to S128, in `dynamics/frozen/a15_recipes.json`), and the class set is the unit. Each run takes about 7.5 minutes, so the stage takes about 16 GPU-hours.

**1. The image counts of the ImageNet classes, on the HPC.** The draw of the class sets needs them. The script reads the labels and the file names of the parquet files, not the images. It needs `pyarrow`, as the build of the subset of Stage H does. Set `PARQUET_DIR` as for Stage H:

```bash
python -m dynamics.build_sets_parquet --count --parquet-dir $PARQUET_DIR --out imagenet_class_counts.json
```

The file `imagenet_class_counts.json` is in the repository: 1,000 classes, of which 895 have every image.

**2. The draw of the class sets, local, once (done).** It wrote `dynamics/frozen/a15_class_sets.json` from the counts file, which is in the repository. The hash of the frozen file is `CLASS_SETS_SHA256` in `dynamics/analyze_s.py`. The script does not write the file a second time:

```bash
uv run python -m dynamics.build_sets_parquet --draw --counts imagenet_class_counts.json
```

**3. Build the 32 folders, on the HPC,** after a pull. The script reads the images of 320 classes from the parquet files and writes about 430,000 small images (about 5 GB). It prints the hash of the frozen file, and the image counts, the hash of the split, and gate D for each set:

```bash
export A15_SETS_DIR=/path/to/a15_class_sets
```

```bash
nohup python -m dynamics.build_sets_parquet --parquet-dir $PARQUET_DIR --out $A15_SETS_DIR > dyn_s_build.log 2>&1 &
```

**4. The first run.** `--id-root` gives each run the folder of its class set (`set01` to `set32`). Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage s_first --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-root $A15_SETS_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_s_first.log 2>&1 &
```

**5. The 128 runs of stage `s`.** The first run is not repeated:

```bash
nohup python -m dynamics.run_stage --stage s --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-root $A15_SETS_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_s.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_s.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/S???_seed0
```

**6. The analysis, local.** After `tar xzf dyn_stage_s.tgz -C dyn_results`:

```bash
uv run python -m dynamics.analyze_s test --results-root dyn_results
```

The analysis stops if a run of the stage has no results. If the training of a run failed, add `--count-missing-as-failed`.

**The fit, for the record (local, done).** `freeze` wrote the frozen file once and does not write it again. `read` is the check of the fit: it leaves one class set of amendment A14 out at a time and gives the numbers of the read in the plan:

```bash
uv run python -m dynamics.analyze_s read --results-root dyn_results
```

### Amendment A16: public ImageNet-1k models (1,000 classes, no training)

The plan is `../documentation/imagenet1k_public_models_protocol_2026-11-24.md`. The models are the 100 weights of `dynamics/frozen/a16_models.json`: every classification weight of torchvision 0.21.0 that was trained on ImageNet-1k only and has a linear head. Nothing is trained. The analysis leaves each architecture lineage out once.

- **Downloads.** torchvision downloads each weight on its first use, about 21 GB in total, into the folder of `TORCH_HOME` (default `~/.cache/torch`). The node needs internet access.
- **Each model has its own preprocessing** (input sizes from 224 to 600 px), so the images are stored as they are.
- **A model with a result file is skipped,** so a command can restart.

**1. Write the ImageNet images, once.** The 50,000 validation images and a fixed subset of 100 training images for each class, about 17 GB. It needs `pyarrow`. Set `PARQUET_DIR` as for Stage H:

```bash
export IMAGENET1K_DIR=/path/to/imagenet1k_a16
```

```bash
nohup python -m dynamics.extract_imagenet --parquet-dir $PARQUET_DIR --out $IMAGENET1K_DIR > dyn_i_extract.log 2>&1 &
```

**2. The pilot: three models** (ResNet-50, ViT-B/16, EfficientNet-B0). It gives the time of a model and shows if the accuracy and the scores are correct. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.zoo --models pilot --imagenet-dir $IMAGENET1K_DIR --textures-dir $TEXTURES_DIR --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT > dyn_i_pilot.log 2>&1 &
```

**3. All 100 models.** The three models of the pilot are not repeated. To use several GPUs, give each command a part of the ids of the list in place of `all`:

```bash
nohup python -m dynamics.zoo --models all --imagenet-dir $IMAGENET1K_DIR --textures-dir $TEXTURES_DIR --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT > dyn_i.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_zoo.tgz zoo
```

**4. The analysis, local.** After `tar xzf dyn_zoo.tgz -C dyn_results`:

```bash
uv run python -m dynamics.analyze_i --results-root dyn_results
```

The analysis stops if a model of the list has no result file. If the evaluation of a model failed, add `--allow-missing`: the model is then reported and left out.

### Fixed-LF fidelity pilot on A16 development images

This pilot uses `resnet18-v1` as LF with `resnet50-v1` and `vit_b_32-v1` as the two HF partners. It tests the value of evaluating a second model on the **same image**. The three models use identical preprocessing. No training or OOD data are needed.

Use a single CUDA allocation and the same x9 or `csf_dynamics_env.sif` environment as A16. Run from the code checkout with the paper submodule initialized. Keep `IMAGENET1K_DIR` set to the existing A16 image tree and `DYN_ROOT` to the results parent. If the cache was moved, set `TORCH_HOME` to its A16 location. This command checks the roster, CSFs, image lists, split hashes and cached weight files without downloading weights or forwarding images.

```bash
python -m dynamics.fidelity_pilot --check --imagenet-dir "${IMAGENET1K_DIR:?Set the A16 image root}"
```

Check for `CUDA available=True` on the compute node. Torchvision downloads uncached checkpoints during the run, so an offline node needs the three files already cached. For an older x9 image see [HPC runs](#hpc-runs) for the package overlay.

```bash
: "${DYN_ROOT:?Set the results root}" "${IMAGENET1K_DIR:?Set the A16 image root}"
nohup python -u -m dynamics.fidelity_pilot \
  --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT" \
  --batch-size 128 --workers 8 > dyn_fidelity_pilot.log 2>&1 &
tail -f dyn_fidelity_pilot.log
```

Run the Python command in the foreground inside a batch job. The default batch size is 128 and the default worker count is 8. The pilot writes only under `$DYN_ROOT/fidelity_pilot/`. Rerun the command after an interruption to reuse completed model exports. Use a fresh output root for a new extraction.

LF fits the 23 CSFs with the 100,000 A16 training references. All three models predict on the same 10,000 validation images from `zoo.standin_indices`. Only their positions and class counts are used to check the 40,000 remaining validation cases. Forward passes use float32 with AMP and TF32 off. CSFs use A16 float64 settings. The runner checks reconstructed top-1 against native predictions and matches ordered image IDs and labels across exports.

**Reading the results**

- `summary.md` reports the primary 20% rate and the development choices across budgets. `choices.csv` gives partner-specific and shared CSFs at each budget. The shared choice weights the two partners equally. All these values are exploratory since the same cases select and evaluate the scores.
- `rate_exact.csv` has 460 rows for 2 partners, 23 CSFs and 10 rates. The `budget` column gives HF use in percent, from 0 through 1, 2, 5, 10, 20, 30, 50, 75 and 100. Each score orders cases by increasing LF confidence. Both partners share that order. The reported metrics average over uniform tie breaking at the boundary.
- `compute_exact.csv` has 276 rows. Its `budget` gives total forward compute in multiples of LF cost (1, 1.25, 1.5, 2, 3, 4). LF runs on every case and each HF call adds a full forward pass. Torchvision `_ops` supplies the proxy. It excludes gate cost and does not measure latency. `hf_alone_feasible` allows a direct HF-only comparison that bypasses LF.
- `rate_ceiling.csv` and `compute_ceiling.csv` let each gate stop early. Candidates include the available capacity and all smaller counts from the rate grid, including zero. Ties go to lower spend. `calls` records actual usage, `capacity` the maximum allowed.
- Accuracies, `hf_rate`, `fixed`, `harmed` and `lf_errors_routed` are fractions of **all** development cases. Columns ending in `_pp` are percentage points. Random uses the realized number of calls. The hindsight oracle knows which cases each model gets right and respects the exact count or the ceiling.
- The three NPZs retain relative image IDs, labels, top-1 predictions and extraction metadata. Only LF stores the score matrix. `manifest.json` records the design, hashes, precision checks and row counts. A completed run prints `[pilot] complete`.

Inspect and archive a completed run, or regenerate the tables from the three NPZs on CPU.

```bash
head -n 32 "$DYN_ROOT/fidelity_pilot/summary.md"
tar -czf dyn_fidelity_pilot_results.tgz -C "$DYN_ROOT" fidelity_pilot
python -m dynamics.fidelity_pilot --replay --out-root "$DYN_ROOT"
```

**Local comparison of the 23 CSFs**

With the original HPC exports under `runs/fidelity_pilot/`, run the following from the code checkout. The analysis reads the existing files without modifying them.

```bash
python -m dynamics.analyze_fidelity --source runs/fidelity_pilot \
    --out dynamics/outputs/fidelity_pilot --draws 2000
```

The analysis verifies the model files and reproduces all five input CSVs before plotting. Open `dynamics/outputs/fidelity_pilot/fidelity_pilot.pdf` for accuracy curves, paired ranks, gaps to the leading score, rank sensitivity and matched-compute ranks. The same directory holds five individual PNGs and the following tables.

- `paired_scores.csv` matches each CSF across partners for every budget and stopping rule. Positive `places_gained_on_vit` means the score ranks higher with ViT-B/32.
- `by_budget.csv` includes all tied winners, rank agreement, strict pairwise reversals and the difference between partner-specific and shared choices. `by_score.csv` averages the eight interior exact rates with equal weight.
- `crossovers.csv` decomposes the development winners' signed margins using the cases on which the gates and HF partners disagree. `stability.csv` reports paired bootstrap rank ranges, first-place credit and differences from MSR.

The bootstrap resamples ten development images per class with replacement, recomputes cutoffs and splits first-place credit equally among tied winners. This exploratory analysis leaves the paired test outcomes untouched.

### ResNet-18 with the full 30-partner A16 panel

Run from this checkout on one CUDA node in the A16 x9 or `csf_dynamics_env.sif` container. Use the existing A16 image tree (`IMAGENET1K_DIR`), results parent (`DYN_ROOT`) and torchvision cache (`TORCH_HOME`, if set). Keep the paper submodule initialized. No model training or OOD images are needed.

**Check the inputs before launching**

```bash
python -m dynamics.fidelity_panel --check \
    --imagenet-dir "${IMAGENET1K_DIR:?Set the A16 image root}" \
    --out-root "${DYN_ROOT:?Set the results parent}"
```

On a fresh run look for all 31 cached checkpoints, CUDA availability and three verified pilot IDs. Uncached checkpoints require network access on the extraction node. The default pilot directory is `$DYN_ROOT/fidelity_pilot`. If it is elsewhere, pass `--pilot-dir /path/to/fidelity_pilot` to both check and run. The directory must include the original `manifest.json` for any NPZs to reuse. The runner checks file digests, case order, class labels, checkpoint identities, arithmetic and LF scores. Missing exports are recomputed. An inconsistent export stops the run.

**Launch the full study**

```bash
nohup python -u -m dynamics.fidelity_panel --stage all \
    --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT" \
    --batch-size 128 --workers 8 > dyn_fidelity_panel.log 2>&1 &
tail -f dyn_fidelity_panel.log
```

In a scheduled batch job run the Python command in the foreground. Use one writer per results directory. Rerun the same command after interruption to resume completed model files. A smaller forward batch can be used for memory limits. Use a fresh results parent to start a different experiment.

1. **Development.** Under `$DYN_ROOT/fidelity_panel/development/` the runner copies the verified ResNet-18 scores and predictions and the two pilot HF prediction files. Only 28 further development passes are needed with a complete pilot. All 30 partners use the same 10,000 images. The two-partner pilot choices are discarded.
2. **Freeze.** The runner writes `choices.json` before forwarding any test images. Each of five lineages receives weight 1/5, divided equally among its models. At each budget, it selects a shared CSF, partner-specific CSFs, LF-only baselines and the spending rules. Ties use the frozen score order and lower spend. Checkpoint and case checks protect resume. A changed freeze or different development files stop evaluation.
3. **Test.** All 31 models run on the complementary 40,000 images. ResNet-18 also runs on the A16 training reference again because the pilot saved per-case scores without fitted reference banks. The same 23 CSFs are evaluated in float64. The test split gets its own LF ordering with uniform boundary ties. For ceilings the chosen lower rates transfer as percentages. Full capacity is recomputed for the test sample size. The paid LF and incremental HF costs use forward proxies with zero gate overhead.
4. **Report.** The job prints `[panel] complete` after evaluating frozen policies and computing 2,000 paired bootstrap draws within class. The primary estimate is the lineage-weighted test accuracy gain in percentage points at 20% HF use (8,000 calls). Test-label rankings and hindsight gains are descriptive.

For separate allocations, replace `--stage all` with `--stage development` and then `--stage test`. The latter requires the existing freeze. The default run performs both in order.

**Resume after a test head discrepancy**

Keep the original `DYN_ROOT`, `choices.json` and both split directories. With the updated checkout, resume on one CUDA node. This verifies the frozen choices and every existing export before running the missing models.

```bash
nohup python -u -m dynamics.fidelity_panel --stage test \
    --imagenet-dir "${IMAGENET1K_DIR:?Set the original A16 image root}" \
    --out-root "${DYN_ROOT:?Set the original results parent}" \
    --batch-size 128 --workers 8 > dyn_fidelity_panel_resume.log 2>&1 &
tail -f dyn_fidelity_panel_resume.log
```

The first run stopped at `wide_resnet101_2-v1` after a single top-1 disagreement. A post-hoc check now examines HF test disagreements using the captured feature and the same classifier in float64. The original global limit stays at `1e-5`. On each disputed image, apply that limit relative to the largest absolute native logit on that image (floor `1e-12`). Every logit must agree within tolerance across all three computations. Both float32 margins between the two predictions and both classes' distances from the float64 maximum must also fit that tolerance. A failure stops the export. Development and LF test predictions still require exact top-1 agreement.

The saved prediction always comes from the float32 head on the captured feature. The log prints `verified HF near tie` for accepted cases. Their counts appear in `accuracy_check.csv`, `primary.json` and the summary. The test manifest records the IDs, predicted classes and margins under `test_checks.near_ties`. Only disputed rows add `tie_rows` and `tie_logits` to the model NPZ. Resume and replay repeat the checks using these saved logits.

**Inspect and archive**

```bash
cat "$DYN_ROOT/fidelity_panel/summary.md"
tar -czf dyn_fidelity_panel_results.tgz -C "$DYN_ROOT" fidelity_panel
```

- `panel.pdf` and `panel.png` show the selected score per partner, held-out gains over the common score and the pooled curve. `primary.json` holds the estimate and interval. Review any full-validation top-1 flags in `accuracy_check.csv` (over 0.3 pp from published accuracy).
- `primary_scores.csv` contains all 690 partner and score cells at 20%. `matched_pairs.csv` reports signed margins, paired intervals and the contribution of cases on which gates and HF correctness differ for ResNet-50 vs ViT-B/32 and DenseNet-161 vs ResNet-101.
- Each split contains 31 NPZs, a manifest, `rate_exact.csv` and `rate_ceiling.csv` (6,900 rows each), `compute_exact.csv` and `compute_ceiling.csv` (4,140 each), `policies.csv`, `pooled.csv` and `scores.csv`. Accuracy columns are fractions. Columns ending in `_pp` are percentage points.

Rebuild the analysis on CPU from the complete archive, keeping the original freeze. The following assumes the archive was extracted under `runs/`.

```bash
python -m dynamics.fidelity_panel --stage replay --out-root runs
```

### Amendment A17: the frozen ImageNet-1k rule on timm models (1,000 classes, no training)

The plan is `../documentation/imagenet1k_second_library_amendment_2026-11-26.md`. The choices are frozen in `dynamics/frozen/stage_j_rules.json` (a fit on the 100 models of amendment A16). The models are the timm weights of `dynamics/frozen/a17_models.json`. Nothing is trained and nothing is fitted for the outcome.

- **The image needs timm 1.0.31,** the version of the list. The evaluation stops with another version.
- **Downloads.** timm downloads each weight from the Hugging Face hub on its first use, into the folder of `HF_HOME` (default `~/.cache/huggingface`). Set it to a disk with space before the run:

```bash
export HF_HOME=/path/to/a/shared/disk/hf_cache
```

- **The images are those of amendment A16** (`$IMAGENET1K_DIR`). No new extraction is necessary.
- **The result files go to `$DYN_ROOT/zoo_timm`.** A model with a result file is skipped, so a command can restart.

**1. The pilot: three models** (one transformer and one convolutional model of a new lineage, and ResNet-50 with the recipe A1):

```bash
nohup python -m dynamics.zoo --list a17 --models pilot --imagenet-dir $IMAGENET1K_DIR --textures-dir $TEXTURES_DIR --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT > dyn_j_pilot.log 2>&1 &
```

**2. All models.** The three models of the pilot are not repeated:

```bash
nohup python -m dynamics.zoo --list a17 --models all --imagenet-dir $IMAGENET1K_DIR --textures-dir $TEXTURES_DIR --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT > dyn_j.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_zoo_timm.tgz zoo_timm
```

**3. The analysis, local.** After `tar xzf dyn_zoo_timm.tgz -C dyn_results`. The 100 result files of amendment A16 must be in `dyn_results/zoo`, because two planned secondary readings use them:

```bash
uv run python -m dynamics.analyze_j test --results-root dyn_results
```

The analysis stops if a model of the list has no result file. If the evaluation of a model failed, add `--allow-missing`: the model then counts as a model that leaves.

**The list and the frozen choices are made once, local.** The list needs timm 1.0.31 and the file `results/results-imagenet.csv` of the tag `v1.0.31` of the timm repository. Both commands refuse to write a file that exists:

```bash
python -m dynamics.zoo_timm_list freeze --results-file dyn_results/timm_meta/results-imagenet-v1.0.31.csv
```

```bash
uv run python -m dynamics.analyze_j freeze --results-root dyn_results
```

### Learner swap for the selection rule (no new run of a model)

The plan is `../documentation/tabpfn_rule_check_2026-11-27.md`. Another learner takes the place of the ridge regression of the rule, with the same inputs, target, and fit rows. The check uses four reads that the ridge rule already has: A17 on the new lineages (the primary one), A16 with each lineage left out, A17 with each new lineage left out of a fit on the others, and A15. This repository has no code of the learner.

**1. Tables, local.** The script writes `dynamics/outputs/rule_tables.npz` and prints a content hash. It stops if the ridge regression from the tables does not give the stored choice of the ridge rule for every test model (the path gate):

```bash
uv run python -m dynamics.analyze_tabrule export --results-root dyn_results
```

**2. Fit, on the HPC,** in the repository `csf_dynamics_tabpfn` and its image. Copy the tables file there, run `python -m dynamics.fit_tables` (see the README of that repository), and copy `rule_predictions.npz` back.

**3. Read, local.** The report goes to `dynamics/outputs/tabrule_report.md`. The script refuses predictions that come from other tables:

```bash
uv run python -m dynamics.analyze_tabrule report --results-root dyn_results --predictions rule_predictions.npz
```

### Amendment A18, part 1: pilot of new stand-in tasks (40 public models, no training)

The plan is `../documentation/standin_tasks_pilot_plan_2026-11-27.md`. The models are the 40 entries of `dynamics/frozen/a18_pilot_models.json`: 20 torchvision models of amendment A16 and 20 timm models of amendment A17. For each model the run computes the three existing stand-in tasks again and 15 candidate tasks. No OOD set is run: the targets come from the stored result files of the same models.

- **The images are those of amendment A16** (`$IMAGENET1K_DIR`), and the weights are in the caches of the earlier runs (`TORCH_HOME`, `HF_HOME`).
- **Mixed precision stays on,** as in the stored results of these models.
- **The result files go to `$DYN_ROOT/standin_pilot`.** A model with a result file is skipped.

**1. Two models first** (one of each library), to see the time and the log:

```bash
nohup python -m dynamics.zoo_pilot --models pilot --imagenet-dir $IMAGENET1K_DIR --out-root $DYN_ROOT > dyn_k_first.log 2>&1 &
```

**2. All 40 models.** The two models of step 1 are not repeated:

```bash
nohup python -m dynamics.zoo_pilot --models all --imagenet-dir $IMAGENET1K_DIR --out-root $DYN_ROOT > dyn_k.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_standin_pilot.tgz standin_pilot
```

**3. The readings, local.** After `tar xzf dyn_standin_pilot.tgz -C dyn_results`. The stored result files of the 40 models must be in `dyn_results/zoo` and `dyn_results/zoo_timm`:

```bash
uv run python -m dynamics.analyze_k --results-root dyn_results
```

**4. Three checks of the outcome.** The plan is `../documentation/tabpfn_rule_lead_checks_2026-11-29.md`. The checks are the seeds of TabPFN, a control with the statistics in a random order, and the three other targets of amendment A17 on the new lineages. Write the tables of the other targets first (`dynamics/outputs/rule_tables_targets.npz`, with their own path gate and content hash):

```bash
uv run python -m dynamics.analyze_tabrule export-targets --results-root dyn_results
```

The fits of the seeds and of the other targets run on the HPC (see the README of `csf_dynamics_tabpfn`). The control needs no fit. Then read the three checks. `--predictions` takes every file that belongs to the first tables, and `--target-predictions` the file of the other targets. The report goes to `dynamics/outputs/tabrule_checks_report.md`:

```bash
uv run python -m dynamics.analyze_tabrule checks --results-root dyn_results --predictions dynamics/outputs/rule_predictions.npz dynamics/outputs/rule_predictions_2.npz dynamics/outputs/rule_predictions_seeds.npz --target-predictions dynamics/outputs/rule_predictions_targets.npz
```

### Amendment A18, part 2: a frozen rule on a third pool of new lineages (three libraries, no training)

The plan is `../documentation/third_pool_frozen_rule_amendment_2026-11-27.md`. The choices are frozen in `dynamics/frozen/stage_l_rules.json` (a fit on the 215 models that stayed in amendments A16 and A17). The models are the 30 entries of `dynamics/frozen/a18_models.json`: timm families that amendment A17 did not use, and families of Hugging Face `transformers` and of OpenMMLab `mmpretrain`. A second learner (TabPFN-3.5 in the place of the ridge regression) is frozen in `dynamics/frozen/stage_l_tabrule.json` for one planned comparison. Nothing is trained and nothing is fitted for the outcome.

**1. The libraries.** The x9 container has timm 1.0.31 and no `transformers` and no OpenMMLab package. There are two ways to get them.

- **A new image (recommended).** `../container/` has the definition of the image `csf_dynamics_env.sif`: the x9 image plus the 30 missing packages. `constraints.txt` in that folder fixes the version of every package, so the 84 packages of the x9 image keep the versions that evaluated the models of amendments A16 and A17. The build stops if an installed package differs from the list. Build it as the header of `../container/Dockerfile` says, and check it inside the container. Do not put an overlay folder (`$DYN_ENV`, `$POOL3_ENV`) in `PYTHONPATH` with this image:

```bash
python /usr/local/share/csf_dynamics/check_image.py
```

- **Or the x9 image with an overlay folder.** Install the missing packages into a folder on a shared disk. `--no-deps` keeps pip away from the packages of the container, and `requirements-pool3.txt` has each missing package with its version. Add the folder to `PYTHONPATH` in every new shell:

```bash
export POOL3_ENV=/path/to/a/shared/disk/pool3_env
```

```bash
python -m pip install --no-deps --only-binary=:all: --target "$POOL3_ENV" -r requirements-pool3.txt
```

```bash
export PYTHONPATH="$POOL3_ENV:$PYTHONPATH"
```

With each way, check the versions. The line must be `5.24.1 1.2.0 0.10.7 2.2.0 1.0.31 2.6.0+cu124 2.5.4`:

```bash
python -c "import transformers, mmpretrain, mmengine, mmcv, timm, torch, numpy; print(transformers.__version__, mmpretrain.__version__, mmengine.__version__, mmcv.__version__, timm.__version__, torch.__version__, numpy.__version__)"
```

**2. The check of the list, with no data.** For each model, the head on its captured input must give the output of the network on a batch of noise images. The first command builds each network with random weights and downloads nothing. The second command downloads the weights (about 5 GB): timm and `transformers` use the folder of `HF_HOME`, and OpenMMLab uses the folder of `TORCH_HOME`. It gives no result on the questions of the plan:

```bash
python -m dynamics.zoo_pool3 --weights random
```

```bash
python -m dynamics.zoo_pool3 --weights real > dyn_l_check.log 2>&1
```

- **The check runs with exact float32 arithmetic.** On recent GPUs torch computes a convolution with a mantissa of 10 bits (TF32) by default. A head that is a 1 by 1 convolution then differs from its linear form by about 1e-4, which is not a defect of the head. The check turns TF32 off for its own pass. The evaluation does not change a setting of torch, and each result file of the third pool records the GPU and the TF32 settings of its pass.
- **The weight files of OpenMMLab are pickle files.** The loader reads them with the loader of torch that accepts tensors only, after the check of the hash in the file name. If a file needs the full pickle loader, the model fails with a message that says so. `--full-pickle` (in this command and in the evaluation) accepts the full loader for the files of `download.openmmlab.com`.

**3. The pilot: four models** (two timm models with different head forms, and one model of each other library). Each model runs twice: with full precision (`$DYN_ROOT/zoo_pool3_full`, the outcome) and with mixed precision (`$DYN_ROOT/zoo_pool3_mixed`). A model with a result file is skipped, so a command can restart:

```bash
nohup python -m dynamics.zoo --list a18 --models pilot --imagenet-dir $IMAGENET1K_DIR --textures-dir $TEXTURES_DIR --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT > dyn_l_pilot.log 2>&1 &
```

The pilot gives gates and times only. Read them local, after the copy of the result files to `dyn_results`. This step makes no choice and reads no regret:

```bash
uv run python -m dynamics.analyze_l gates --results-root dyn_results
```

**4. All models.** The models of the pilot are not repeated. `--precisions full` or `--precisions mixed` runs one precision only:

```bash
nohup python -m dynamics.zoo --list a18 --models all --imagenet-dir $IMAGENET1K_DIR --textures-dir $TEXTURES_DIR --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT > dyn_l.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_zoo_pool3.tgz zoo_pool3_full zoo_pool3_mixed
```

**5. The second learner, before the analysis.** After `tar xzf dyn_zoo_pool3.tgz -C dyn_results`. The result files of amendments A16 and A17 must be in `dyn_results/zoo` and `dyn_results/zoo_timm`. The first command writes the tables of the one fit to `dynamics/outputs/rule_tables_pool3.npz`: the 215 fit rows with the frozen hash, and the inputs of the models of the pool. It reads no target:

```bash
uv run python -m dynamics.analyze_l export-tab --results-root dyn_results
```

Copy the tables to the HPC, and fit there with the TabPFN image and the repository `csf_dynamics_tabpfn` (commit `4283470`), as for the learner swap:

```bash
nohup python -m dynamics.fit_tables --tables rule_tables_pool3.npz --out rule_predictions_pool3.npz --learners tabpfn_v3.5 tabpfn_v2.5 forest ridge --seeds 0 1 2 3 4 > dyn_fit_pool3.log 2>&1 &
```

**6. The analysis, local,** with the predictions in `dynamics/outputs`. The analysis stops with no predictions, so that the choices of the second learner exist before a target is read:

```bash
uv run python -m dynamics.analyze_l test --results-root dyn_results --tab-predictions dynamics/outputs/rule_predictions_pool3.npz
```

The analysis stops if a model of the list has no result file with full precision. If the evaluation of a model failed, add `--allow-missing` (in `export-tab` and in `test`): the model then counts as a model that leaves.

**The list and the frozen choices are made once, local.** The list needs an environment with the three libraries (the versions of `dynamics.zoo_pool3.VERSIONS`) and the results file of timm 1.0.31. The second command writes the choices and the file of the second learner. Both commands refuse to write a file that exists:

```bash
python -m dynamics.zoo_pool3_list freeze --results-file dyn_results/timm_meta/results-imagenet-v1.0.31.csv
```

```bash
uv run python -m dynamics.analyze_l freeze --results-root dyn_results
```

### Amendment A19: the rule with TabPFN against the simple choices, on a new population (timm weights, no training)

Protocol: `../documentation/new_population_tabpfn_rule_amendment_2026-12-02.md` (the section "Final design"). The population is public timm weights with 1,000 ImageNet classes that were trained with more than the ImageNet-1k labels from a random start (distillation, image-text pretraining, weak or semi-supervised data, more ImageNet classes, self-supervised pretraining). The lists of amendments A16, A17, and A18 excluded these weights. Nothing is fitted: the rule under test is the rule with TabPFN-3.5 of amendment A18 (`dynamics/frozen/stage_l_tabrule.json`), and the eight simple choices are frozen in `dynamics/frozen/stage_l_rules.json` or need no fit. The outcome letter is B+ (the rule holds and is below each simple choice), B0 (it holds only), or BF (it does not hold).

**1. The check of the list, with no data.** The list `dynamics/frozen/a19_models.json` has the format of the third pool, so the check of amendment A18 reads it. The second command downloads the weights:

```bash
python -m dynamics.zoo_pool3 --weights random --list-file dynamics/frozen/a19_models.json
```

```bash
python -m dynamics.zoo_pool3 --weights real --list-file dynamics/frozen/a19_models.json > dyn_m_check.log 2>&1
```

**2. The pilot: four models** (for the transformers and for the convolutional models, the first model of the list and the largest one). Each model runs twice: with full precision (`$DYN_ROOT/zoo_pool4_full`, the outcome) and with mixed precision (`$DYN_ROOT/zoo_pool4_mixed`):

```bash
nohup python -m dynamics.zoo --list a19 --models pilot --imagenet-dir $IMAGENET1K_DIR --textures-dir $TEXTURES_DIR --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT > dyn_m_pilot.log 2>&1 &
```

The pilot gives gates and times only. This step reads no regret:

```bash
uv run python -m dynamics.analyze_m gates --results-root dyn_results
```

**3. All models.** The models of the pilot are not repeated:

```bash
nohup python -m dynamics.zoo --list a19 --models all --imagenet-dir $IMAGENET1K_DIR --textures-dir $TEXTURES_DIR --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT > dyn_m.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_zoo_pool4.tgz zoo_pool4_full zoo_pool4_mixed
```

**4. The second learner, before the analysis.** After `tar xzf dyn_zoo_pool4.tgz -C dyn_results`. The result files of amendments A16 and A17 must be in `dyn_results/zoo` and `dyn_results/zoo_timm`. The step writes `dynamics/outputs/rule_tables_pool4.npz` with three sets of tables: `L` (the frozen fit and the models that pass the gates), `W` (the same, with the models that fail gate W only kept in), and `X` (one fit for each lineage left out, on the 215 models and the other lineages of this pool). Set `X` holds targets of models of this pool as fit rows. The step computes and prints no regret:

```bash
uv run python -m dynamics.analyze_m export-tab --results-root dyn_results
```

Copy the tables to the HPC, and fit there with the TabPFN image and the repository `csf_dynamics_tabpfn` (commit `4283470`). There is one fit for each lineage and two more, for each learner and seed:

```bash
nohup python -m dynamics.fit_tables --tables rule_tables_pool4.npz --out rule_predictions_pool4.npz --learners tabpfn_v3.5 tabpfn_v2.5 forest ridge --seeds 0 1 2 3 4 > dyn_fit_pool4.log 2>&1 &
```

**5. The analysis, local,** with the predictions in `dynamics/outputs`. The analysis stops with no predictions, so that the choices of the second learner exist before a target is read:

```bash
uv run python -m dynamics.analyze_m test --results-root dyn_results --tab-predictions dynamics/outputs/rule_predictions_pool4.npz
```

If the evaluation of a model failed, add `--allow-missing` (in `export-tab` and in `test`): the model then counts as a model that leaves.

**The list is made once, local,** in an environment with timm 1.0.31 and the results file of that version. `draw` prints the list and writes nothing. No weight is downloaded:

```bash
python -m dynamics.zoo_pool4_list freeze --results-file dyn_results/timm_meta/results-imagenet-v1.0.31.csv
```

### Amendment A20: the 10-class runs on other image sources (Food-101 and OrganAMNIST)

The plan is `../documentation/other_image_sources_amendment_2026-12-02.md`. The network, the training code, the settings, and the range of the recipes are those of amendments A14 and A15: ResNet-18 from a random start, 160 px, 200 epochs, and one run for each recipe. Only the ID data change, with one exception: the organ runs have no left-to-right flip (see "No flip for the organ runs" below). Steps 1 to 8 build the data and run the stages on the HPC. Steps 9 to 12 are the analysis, local, with `dynamics/analyze_f.py`.

- **Recipes.** F001 to F080 (Food-101), G001 to G032 (OrganAMNIST), and M01 to M04 (the pilot of OrganAMNIST) are in `dynamics/frozen/a20_recipes.json`, SHA-256 `99a0cab4fc32c05fe37510f5b725422b94de2da647c7c21d55df47829b0800b3`. A class set has 8 recipes, two in each cell of kind and label smoothing. Recipe number i of a letter belongs to class set (i - 1) div 8 + 1. The pilot has one recipe of each cell: M01 and M04 are on class set 1, and M02 and M03 are on class set 2.
- **Class sets.** They are in `dynamics/frozen/a20_class_sets.json`, SHA-256 `ba577fbc0908e08e27bf78722181425b2b56779daa8f7cc656d1a02ee757444b`. Food-101 has 10 sets of 10 classes, with no class in two sets. The class `gyoza` is not used. OrganAMNIST has 4 sets of 10 of its 11 organs. They leave out `femur-right`, `pancreas`, `lung-left`, and `kidney-right`.
- **Class names.** The 101 names of Food-101 are those of the dataset card `https://huggingface.co/datasets/ethz/food101`. The 11 organs and their label numbers are those of the file `medmnist/info.py` (version 3.0.2) of `https://github.com/MedMNIST/MedMNIST`. Both were read on 2026-12-07.
- **ID images.** A Food-101 set takes the official split: 7,500 training images, and the 2,500 test images as the validation images. These are fewer images than in the earlier runs (9,469 and 3,925), and the training labels have noise. An OrganAMNIST set takes its training images from the `train` split and its validation images from the `test` split, with at most 947 and 392 images for each class. Its images are grey. The data code copies the channel to three channels.
- **OOD sets.** A Food-101 run has the OOD sets of stage `s`. An OrganAMNIST run has the same sets and six medical sets. Their names in the result files are `pathmnist`, `bloodmnist`, `chestmnist` (far, test images, the same for every class set), `organ_left_out` (the test images of the organ that the class set leaves out), and `organcmnist`, `organsmnist` (the test images of the 10 organs of the class set in the coronal and the sagittal view). Each has at most 5,000 images. `run_stage` stops before any training if the command of an OrganAMNIST run does not give all six.
- **Time, estimated.** About 6 minutes for a Food-101 run, so about 8 GPU-hours for stage `f`. About half a GPU-hour for the pilot, and about 4 GPU-hours for stage `g`.
- **No flip for the organ runs.** The augmented recipes of the organ runs (M01 to M04 and G001 to G032) use the random resized crop and no left-to-right flip. Six of the 11 organs are left and right pairs, so a flip gives wrong labels. In the class sets 1, 3, and 4, the left-out organ is the partner of an ID organ, so a flip also shows the model that organ. This is a difference to amendments A14 and A15 for this dataset only: the Food-101 recipes and every earlier recipe keep the flip. The user decided it on 2026-12-07, before any run. The setting is the field `flip` of each recipe in the frozen file (true for F, false for G and M). It is fixed, not drawn. `meta.json` of a run records it, and gate D of the analysis compares it with the recipe.

**1. Download Food-101, on the HPC.** The address is the one of the dataset page `https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/` and of torchvision. The archive has 5 GB, and its MD5 in torchvision is `85eeb15f3717b99a5da872d97d918f87`. It unpacks to the folder `food-101` with `images/<class>/<id>.jpg`, `meta/train.txt`, and `meta/test.txt`:

```bash
wget http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz && md5sum food-101.tar.gz && tar xzf food-101.tar.gz
```

```bash
export FOOD101_DIR=/path/to/food-101 A20_FOOD_DIR=/path/to/a20_food101_sets
```

**2. Build the 10 Food-101 class sets, on the HPC,** after a pull. The two builders of this amendment use the resize of `build_subset.py`, so they need `pyarrow`, as the build of Stage H does. The script resizes 100,000 images to 160 px and writes `set01` to `set10`. It prints the hash of the frozen file, and the image counts, the hash of the split, and gate D for each set. It writes the same facts to `$A20_FOOD_DIR/build_manifest.json`:

```bash
nohup python -m dynamics.build_sets_food101 --source $FOOD101_DIR --out $A20_FOOD_DIR > dyn_f_build.log 2>&1 &
```

**3. The first Food-101 run,** for the gates and the time. `--id-root` gives each run the folder of its class set. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage f_first --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-root $A20_FOOD_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_f_first.log 2>&1 &
```

**4. The 80 runs of stage `f`.** The first run is not repeated:

```bash
nohup python -m dynamics.run_stage --stage f --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-root $A20_FOOD_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_f.log 2>&1 &
```

The archive takes the manifest of the build with it, for the data gate of the analysis:

```bash
cd "$DYN_ROOT" && cp $A20_FOOD_DIR/build_manifest.json a20_food101_manifest.json && tar czf dyn_stage_f.tgz --exclude=checkpoints --exclude=features --exclude=last.pt a20_food101_manifest.json runs/F???_seed0
```

**5. Download the six MedMNIST files, on the HPC.** The addresses are those of `medmnist/info.py`: the Zenodo record `https://zenodo.org/records/10519652` (MedMNIST+, version 3.0). The six files have about 21 GB together, and `pathmnist_224.npz` alone has 12.6 GB. A file holds the arrays `train_images`, `train_labels`, `val_images`, `val_labels`, `test_images`, and `test_labels`:

```bash
export MEDMNIST_DIR=/path/to/medmnist_224 A20_MED_DIR=/path/to/a20_organamnist_sets
```

```bash
mkdir -p $MEDMNIST_DIR && for name in organamnist organcmnist organsmnist pathmnist bloodmnist chestmnist; do wget -O $MEDMNIST_DIR/${name}_224.npz "https://zenodo.org/records/10519652/files/${name}_224.npz?download=1"; done
```

Check the files. The MD5 values of the record are `50747347e05c87dd3aaf92c49f9f3170` (organamnist), `050f5e875dc056f6768abf94ec9995d1` (organcmnist), `b354719e553fbbb2513d5533f52a4cb1` (organsmnist), `2c51a510bcdc9cf8ddb2af93af1eadec` (pathmnist), `b718ff6835fcbdb22ba9eacccd7b2601` (bloodmnist), and `45bd33e6f06c3e8cdb481c74a89152aa` (chestmnist):

```bash
md5sum $MEDMNIST_DIR/*_224.npz
```

**6. Build the 4 OrganAMNIST class sets and the medical OOD sets, on the HPC.** The script holds the images of one or two splits in memory at a time, at most about 3 GB. It writes PNG files of 160 px: `set01` to `set04` with `train/`, `val/`, and `ood/` (the near sets of the class set), and `ood/` with the three far sets. It stops if a file does not have the documented arrays (8-bit images, grey or with three channels, and one label for an organ image). It prints the image counts, the hash of the split, and gate D for each set. It writes the same facts to `$A20_MED_DIR/build_manifest.json`:

```bash
nohup python -m dynamics.build_sets_medmnist --source $MEDMNIST_DIR --out $A20_MED_DIR > dyn_g_build.log 2>&1 &
```

**7. The pilot: the 4 runs of stage `g_pilot`,** on the class sets 1 and 2. Write `{set}` as it is: `run_stage` replaces it with the folder name of the class set of each run. The pilot runs are not test runs:

```bash
nohup python -m dynamics.run_stage --stage g_pilot --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --extra-set pathmnist=$A20_MED_DIR/ood/pathmnist --extra-set bloodmnist=$A20_MED_DIR/ood/bloodmnist --extra-set chestmnist=$A20_MED_DIR/ood/chestmnist --extra-set organ_left_out=$A20_MED_DIR/{set}/ood/organ_left_out --extra-set organcmnist=$A20_MED_DIR/{set}/ood/organcmnist --extra-set organsmnist=$A20_MED_DIR/{set}/ood/organsmnist --out-root $DYN_ROOT --id-root $A20_MED_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_g_pilot.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && cp $A20_MED_DIR/build_manifest.json a20_organamnist_manifest.json && tar czf dyn_stage_g_pilot.tgz --exclude=checkpoints --exclude=features --exclude=last.pt a20_organamnist_manifest.json runs/M0?_seed0
```

**8. The 32 runs of stage `g`,** only for a target that the rule of the pilot leaves (see the plan):

```bash
nohup python -m dynamics.run_stage --stage g --save-epochs 200 --eval-epochs 200 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --extra-set pathmnist=$A20_MED_DIR/ood/pathmnist --extra-set bloodmnist=$A20_MED_DIR/ood/bloodmnist --extra-set chestmnist=$A20_MED_DIR/ood/chestmnist --extra-set organ_left_out=$A20_MED_DIR/{set}/ood/organ_left_out --extra-set organcmnist=$A20_MED_DIR/{set}/ood/organcmnist --extra-set organsmnist=$A20_MED_DIR/{set}/ood/organsmnist --out-root $DYN_ROOT --id-root $A20_MED_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_g.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && cp $A20_MED_DIR/build_manifest.json a20_organamnist_manifest.json && tar czf dyn_stage_g.tgz --exclude=checkpoints --exclude=features --exclude=last.pt a20_organamnist_manifest.json runs/G???_seed0
```

**The analysis has two rules, and each one has its own outcome letter.** Rule 1 is the frozen ridge rule of amendment A15 (`dynamics/frozen/stage_s_rules.json`). Rule 2 is TabPFN-3.5 with seed 0 on the 186 fit rows of that rule, with the same inputs and target (`dynamics/frozen/stage_s_tabrule.json`). The simple choices are the choice by cell and the fixed score of amendment A15, and two direct choices with no fit. Nothing is fitted for a letter. A rule holds if its mean regret is at most 1.0 point and it is above 1.0 point in fewer than half of the units. It adds if the 95% interval of its difference to the choice by cell is below 0. The letter is A (adds and holds), H (holds), or F (does not hold). The unit is the class set for Food-101 (10 units) and the recipe for OrganAMNIST. The plan has two letters for a target and no correction for the two chances. The analysis reads the results of the earlier runs too, so `dyn_results` must hold the runs of the fit of amendment A15.

**9. Gates and times (local).** After `tar xzf dyn_stage_f.tgz -C dyn_results`, which also puts `a20_food101_manifest.json` into `dyn_results`. For the first run alone, pack the manifest and `runs/F001_seed0` in the same way. The step reads no regret. Gate D: the frozen recipes and class sets have their hashes, the manifest of the builder has the hash, the classes, and the image counts of the frozen class sets, and every run has the settings of its recipe, the classes and the image counts of its class set, and the OOD sets of amendment A15. Gate S: every score has a finite value. Gate T, as in amendment A15: a run passes with a validation accuracy of at least 60%, a class set needs 3 recipes, and the test is not decided if more than a quarter of the class sets leave. Gate M: the stored and the derived target agree. The report also has the training and evaluation times:

```bash
uv run python -m dynamics.analyze_f gates --results-root dyn_results --part food
```

The same for the pilot of OrganAMNIST, after `tar xzf dyn_stage_g_pilot.tgz -C dyn_results`, and for stage `g` with `--part medmnist`:

```bash
uv run python -m dynamics.analyze_f gates --results-root dyn_results --pilot
```

**10. The room to select, from the pilot (local).** For each of the four pilot runs and for two targets, the report has the regret of the frozen fixed score of amendment A15 and the AUROC of the best score. The targets are `photo` (the four photograph far sets of amendment A15) and `medical` (`pathmnist`, `bloodmnist`, `chestmnist`). The rule was fixed in the plan: a target has no room, and gets no test, if the regret of the fixed score is at most 0.5 point in all four runs. Stage `g` (step 8) runs only if a target has room:

```bash
uv run python -m dynamics.analyze_f room --results-root dyn_results
```

**11. Rule 2, before the analysis.** After all runs of a stage are in `dyn_results`. The step writes `dynamics/outputs/rule_tables_a20_food.npz` with two sets of tables: `F` (the 186 fit rows of amendment A15, and the inputs of the runs that pass the gates) and `FX` (one fit for each class set left out, on the 186 fit rows and the Food-101 runs of the other class sets). Set `FX` holds far targets of Food-101 runs as fit rows, for a planned secondary reading. The step stops if the fit rows do not have the frozen hash, or if the ridge regression from the tables does not give the choices of the frozen rule. It computes and prints no regret:

```bash
uv run python -m dynamics.analyze_f export-tab --results-root dyn_results --part food
```

For OrganAMNIST the file is `dynamics/outputs/rule_tables_a20_medmnist.npz`, with the one set `G`:

```bash
uv run python -m dynamics.analyze_f export-tab --results-root dyn_results --part medmnist
```

Copy the tables to the HPC, and fit there with the TabPFN image and the repository `csf_dynamics_tabpfn` (commit `4283470`), as for amendments A18 and A19. Food-101 has 11 fits for each learner and seed, and OrganAMNIST has one:

```bash
nohup python -m dynamics.fit_tables --tables rule_tables_a20_food.npz --out rule_predictions_a20_food.npz --learners tabpfn_v3.5 tabpfn_v2.5 forest ridge --seeds 0 1 2 3 4 > dyn_fit_a20_food.log 2>&1 &
```

```bash
nohup python -m dynamics.fit_tables --tables rule_tables_a20_medmnist.npz --out rule_predictions_a20_medmnist.npz --learners tabpfn_v3.5 tabpfn_v2.5 forest ridge --seeds 0 1 2 3 4 > dyn_fit_a20_medmnist.log 2>&1 &
```

**12. The test (local),** with the predictions in `dynamics/outputs`. The step stops with no predictions, so that the choices of rule 2 exist before a target is read. The report has the gates, the two outcome letters, and the planned secondary readings: the difference of the two rules (P+, P0, or P-), every learner of the predictions file, the simple choices alone, the regret by cell, the inputs outside the range of the fit rows, the AUGRC, the recipe as the unit, the far target with no `openimage_o`, the near sets and textures, the fit with each class set left out, and a table of the runs:

```bash
uv run python -m dynamics.analyze_f test --results-root dyn_results --part food --tab-predictions dynamics/outputs/rule_predictions_a20_food.npz
```

The test of OrganAMNIST gives one pair of letters for each target of `--targets`. Give the targets that the pilot leaves (`photo`, `medical`, or both). If the four pilot runs are in `dyn_results`, the step stops when the targets of the command are not those of the rule of the pilot. On the target `medical` the choices of the two rules are the same choices, and the regret is on the mean AUROC of the three medical far sets:

```bash
uv run python -m dynamics.analyze_f test --results-root dyn_results --part medmnist --targets photo medical --tab-predictions dynamics/outputs/rule_predictions_a20_medmnist.npz
```

If the training of a run failed, add `--count-missing-as-failed` (in `export-tab` and in `test`): the run then counts as a failure of gate T.

**Rule 2 was frozen once, for the record (local, done).** The step wrote `dynamics/frozen/stage_s_tabrule.json`, SHA-256 `9f7071a71dff2988d170132ba1ab42bd5fe2390b4180a932232fde5376b64c13`, and does not write it again. The file has the learner (TabPFN-3.5, seed 0, tabpfn 10.2.0, no row weights), the fit script, and the hash of the 186 fit rows, `654dbfa601204b0414de477c937b49df4fd509d3eb7de2017b8fbba54be230d3`. The fit rows are those of the fit `frozen` of `analyze_tabrule.bed_a15`: the final checkpoints of the training runs of amendment A15, with the transform of its ridge rule:

```bash
uv run python -m dynamics.analyze_f freeze --results-root dyn_results
```

**A dry run on the runs of amendment A15, for the record (local).** `--stage s` reads stage `s` in the place of stage `f`, and `--ridge-stand-in` takes the ridge regression from the tables in the place of the predictions of TabPFN. The two options are for dry runs and tests only. The letters section then has the numbers of amendment A15 for both rules: 0.91 with 12 of 32 class sets above 1 point, 1.60 with 21 of 32 for the choice by cell, and a difference of -0.69 (-1.00 to -0.37):

```bash
uv run python -m dynamics.analyze_f test --results-root dyn_results --part food --stage s --ridge-stand-in --out /tmp/a20_dry_run.md
```

**The draws, for the record (local, done).** Each script wrote its frozen file once and does not write it again:

```bash
uv run python -m dynamics.draw_recipes --amendment a20
```

```bash
uv run python -m dynamics.draw_class_sets
```

### Side study (exploratory): the geometry of the representation and the choice of a score

Plan: `../documentation/representation_similarity_side_study_2026-12-16.md`. The study asks if a similarity between the representations of two models is associated with the scores that work for them. It is exploratory: the targets of the public models were read in amendments A16 to A19. It uses ID images only and computes no score.

**1. The pass, on the HPC, for each of the four lists.** For each model it stores the input of the head for the 10,000 validation images of the stand-in tasks, the head, and the pullback metrics of the head input on 500 slices between image triples. It runs with full precision and exact float32 arithmetic. A model with a file is skipped. Run `--models pilot` first for one list to see the time and the memory need:

```bash
nohup python -m dynamics.similarity_pass --list a19 --models all --imagenet-dir $IMAGENET1K_DIR --out-root $DYN_ROOT > dyn_sim_a19.log 2>&1 &
```

Repeat with `--list a16`, `--list a17`, and `--list a18`. The files go to `$DYN_ROOT/similarity/<list>/`.

**2. The measures between models, on the HPC** (linear CKA, MSA, and the descriptors of each model). The command reads no target:

```bash
python -m dynamics.similarity_measures --root $DYN_ROOT/similarity --out similarity_measures.npz
```

**3. The readings, local,** with `similarity_measures.npz` in `dynamics/outputs`:

```bash
uv run python -m dynamics.analyze_similarity --results-root dyn_results
```

**4. Reading 7: the similarity as extra inputs of the selector** (run on the decision of 2026-12-18). The first 8 principal coordinates of the CKA distance between the 215 fit models are added to the 69 inputs of the frozen rule, and the learner of the frozen rule is fitted again. A test model gets its coordinates from its distances to the fit models. The tables have three fits for each pool: `R` (77 inputs), `B` (the 69 frozen inputs again, a gate), and `N` (the coordinates in a random order of the models, a control). Write the tables, local. The command reads no target of a model of the two pools:

```bash
uv run python -m dynamics.similarity_inputs export --results-root dyn_results
```

Fit, on the HPC, in the repository `csf_dynamics_tabpfn` and its image, with `dynamics/outputs/rule_tables_similarity.npz` copied there:

```bash
nohup python -m dynamics.fit_tables --tables rule_tables_similarity.npz --out rule_predictions_similarity.npz --learners tabpfn_v3.5 ridge --seeds 0 1 2 3 4 > dyn_fit_similarity.log 2>&1 &
```

The reading, local, with `rule_predictions_similarity.npz` in `dynamics/outputs`. It needs the stored predictions of amendments A18 and A19 (`rule_predictions_pool3.npz`, `rule_predictions_pool4.npz`) in the same folder:

```bash
uv run python -m dynamics.similarity_inputs read --results-root dyn_results
```

### Matching test (exploratory): descriptors of the assumptions of the scores

Plan: `../documentation/assumption_matching_test_plan_2026-12-19.md`. The test asks if a descriptor of the assumption of a family of scores (for example, the alignment of features with class directions for NCI and CTM) tells more about the relative performance of that family than about the other families. The 23 scores are in eight families, and each family has one descriptor from the validation statistics of amendment A7. No selector is fitted.

**Part A, local:** the 314 runs of amendment A15. Their validation statistics are in the result files:

```bash
uv run python -m dynamics.analyze_matching own --results-root dyn_results
```

**Part B, the public models.** First, on the HPC, the statistics of the stored head inputs of the side study (`$DYN_ROOT/similarity`). The command loads no model and no image, and it reads no target:

```bash
nohup python -m dynamics.assumption_descriptors --root $DYN_ROOT/similarity --out assumption_descriptors.npz > dyn_assumption.log 2>&1 &
```

Then the readings, local, with `assumption_descriptors.npz` and `similarity_measures.npz` in `dynamics/outputs`:

```bash
uv run python -m dynamics.analyze_matching public --results-root dyn_results
```

### Stage H: 100 classes

Stage H repeats the selection tests with a 100-class subset of ImageNet-1k. The plan is `../documentation/imagenet100_selection_protocol_2026-11-14.md`.

**1. Build the subset, once.** It needs `pyarrow`. Check it, and install it into the overlay folder if it is missing:

```bash
python -c "import pyarrow; print(pyarrow.__version__)"
```

```bash
python -m pip install --no-deps --target $DYN_ENV pyarrow
```

Set the folder of the parquet files and a new folder for the subset, then build. The script prints the hash of the class list and the image counts, and it writes the list to `dynamics/frozen/imagenet100_classes.txt`:

```bash
export PARQUET_DIR=/work/cniel/sw/FD_Shifts/project/datasets/imagenet1k_raw/data IMAGENET100_DIR=/path/to/imagenet100-160
```

```bash
nohup python -m dynamics.build_subset --parquet-dir $PARQUET_DIR --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --out $IMAGENET100_DIR > dyn_h_build.log 2>&1 &
```

**2. First run,** to measure the time and the memory. Set `OOD` as for step 0:

```bash
nohup python -m dynamics.run_stage --stage h_first --eval-epochs 10 20 30 40 50 60 80 100 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $IMAGENET100_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_h_first.log 2>&1 &
```

**3. Phase 1,** 10 runs. It skips the complete first run:

```bash
nohup python -m dynamics.run_stage --stage h1 --eval-epochs 10 20 30 40 50 60 80 100 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $IMAGENET100_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_h1.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_h1.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/H[0-4]_seed?
```

**4. Gate and freeze, local.** Do this once, and before any phase 2 run. The hash that `freeze` prints goes into the protocol and into `RULES_H_SHA256` of `dynamics/analyze_h.py`:

```bash
uv run python -m dynamics.analyze_h gate --results-root dyn_results
```

```bash
uv run python -m dynamics.analyze_h freeze --results-root dyn_results
```

**5. Phase 2,** 6 runs, only if the gate finds room to select:

```bash
nohup python -m dynamics.run_stage --stage h2 --eval-epochs 10 20 30 40 50 60 80 100 --suite step0 --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --id-dir $IMAGENET100_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_h2.log 2>&1 &
```

```bash
cd "$DYN_ROOT" && tar czf dyn_stage_h2.tgz --exclude=checkpoints --exclude=features --exclude=last.pt runs/H[567]_seed?
```

```bash
uv run python -m dynamics.analyze_h test --results-root dyn_results
```

### Reference check on saved checkpoints

This evaluates saved checkpoints again and trains nothing. It fits every CSF on three reference sets (all training features, a training subset, and one half of the validation set) and tests each fit on the other half of the validation set. It also stores CDNV, the other collapse metrics without an inversion, and the weight norms. The results go to `results_f64_refcheck/`. Set `OOD` as for step 0.

The two first runs of Stage D (about 40 minutes for each run, estimated):

```bash
nohup python -m dynamics.run_stage --only D1_seed0 D2_seed0 --skip-train --suite refcheck --reference-check --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_refcheck.log 2>&1 &
```

Optional, the 10 main runs of the pilot, which give 5 seeds for each recipe (about 4 hours, estimated):

```bash
nohup python -m dynamics.run_stage --stage e_main --skip-train --suite refcheck --reference-check --extra-set inaturalist=$OOD/inaturalist --extra-set places=$OOD/places --extra-set sun=$OOD/sun --extra-set openimage_o=$OOD/openimage_o --extra-set ssb_hard=$OOD/ssb_hard --extra-set ninco=$OOD/ninco --extra-set imagenet_o=$OOD/imagenet_o --out-root $DYN_ROOT --imagenette-dir $IMAGENETTE_DIR --imagewoof-dir $IMAGEWOOF_DIR --textures-dir $TEXTURES_DIR > dyn_refcheck_pilot.log 2>&1 &
```

Each log line of this evaluation ends with the number of CSF errors and of reference errors. Pack only the new folders:

```bash
cd "$DYN_ROOT" && tar czf dyn_refcheck.tgz runs/*/results_f64_refcheck
```

Local analysis, after `tar xzf dyn_refcheck.tgz -C dyn_results`. The report goes to `dynamics/outputs/refcheck_report.md`:

```bash
uv run python -m dynamics.analyze_refcheck --results-root dyn_results
```

## Local analysis

Extract the archive into `dyn_results/`, so that `dyn_results/runs/` exists. Then:

```bash
uv run python -m dynamics.analyze_e --results-root dyn_results
```

The report goes to `dynamics/outputs/stage_e_report.md`, and the tables go to `dynamics/outputs/stage_e/`.

## Smoke run

A short run with small images checks the installation. Use a separate output folder. The runner marks such a run as not a protocol run.

```bash
python -m dynamics.run_stage --only A_seed0 --epochs 2 --image-size 64 --limit 400 --out-root /tmp/dyn_smoke --imagenette-dir "$IMAGENETTE_DIR" --imagewoof-dir "$IMAGEWOOF_DIR" --textures-dir "$TEXTURES_DIR"
```

## Fixed choices of the build

These were fixed on 2026-11-10, before any run. The protocol records them.

- **No tuning of CSF hyperparameters.** The paper pipeline tunes some CSFs on validation data. Here they are fixed: GEN and REN use gamma 0.1 and all classes, NNGuide uses 10% of the training features and 10 neighbors, NCI uses alpha 0.003, PCA RecError keeps 90% of the variance, KPCA RecError uses 200 landmarks and an RBF kernel with gamma 0.2, and MLS, Energy, and GradNorm use temperature 1.
- **Precision (amendment A3).** All CSFs and descriptors run in float64. The paper pipeline fits its feature CSFs in float32. On the Stage E runs, those float32 fits failed gate G3: a second extraction of identical features changed the AUROC of 7 CSFs. `--precision float32` still exists and writes to `results/`. The default writes to `results_f64/`.
- **Two rosters (amendments A1 and A2).** 10 CSFs need no fit, and 13 fit statistics of the training features. The analysis reports the no-fit roster and the full roster. On an unconverged checkpoint, the fitted CSFs are outside their design regime, and the no-fit roster is the reference. A checkpoint is converged if its own validation accuracy is at most 1 point below the final value of its run (amendment A2). So a checkpoint inside a training instability is not converged.
- **Stage D (2026-11-12).** The five arms differ from D1 in one setting each: D2 adds augmentation, D3 adds label smoothing 0.1, D4 lowers the weight decay to 5e-5, and D5 trains without mixed precision. All five use the same schedule. `meta.json` of each run records the recipe. Without `--epochs`, a run uses the length of its recipe (200 for A, B, and C; 500 for D).
- **Reference check (2026-11-12).** The validation set is split once into two class-stratified halves with seed 0. The training subset has the class counts of the first half and uses seed 1. The same split serves every checkpoint and every run with the same classes. From this date, every evaluation also stores the collapse metrics without an inversion (group `spread`) and the weight norms (group `weights`).
- **Epoch 0** is the random start. The analysis reports it and keeps it out of the roster rule and the regret tables.
- **A resumed training run** has the same data order as an uninterrupted run, but not the same augmentation draws.
- **Environment.** The HPC runs use the x9 container, not the paper container (torch 1.13.1, Python 3.10). The tests pass with torch 2.6.0 on Python 3.12, with numpy 1.26 and with numpy 2.5.
