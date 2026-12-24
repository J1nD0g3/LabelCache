# Experiments

Every run is `python -m pacache.<module> --config configs/<config>.yaml` and writes `results/<name>/<run id>/`.
Set `url` and `gpu` in the config to your server first. Results are read by name, so new runs are picked up by
`pacache.analysis.paper_numbers` and `pacache.analysis.paper_data`.

`configs/` has the final config of each experiment. `results/` also keeps earlier runs, each with the exact config it
used in its `config.yaml`; the analysis scripts choose the final ones.

## Servers

Start each server with `bash scripts/serve.sh <gpu> <port>` and these variables in front:

| Server | Variables |
| --- | --- |
| stock | none |
| patched | `VLLM_SRC=<clone>` |
| no cache | `VLLM_EXTRA=--no-enable-prefix-caching` |
| 64-token blocks | `VLLM_EXTRA="--block-size 64"` |
| N blocks | `VLLM_EXTRA="--num-gpu-blocks-override N"` |
| batch-invariant | `VLLM_BATCH_INVARIANT=1` |
| in-place hits | `VLLM_PREFIX_UPHIT=hold` |
| pinned copies | `VLLM_PREFIX_UPHIT=copy_pinned` |
| refresh on every hit | `VLLM_PREFIX_REFRESH=all` |

Every server except stock and no cache also needs `VLLM_SRC`. A patched server and its clients share a secret,
`VLLM_DB_TOKEN`, and the database derives label keys from `LABEL_SECRET`; set both to any strings in the server's and
the client's environment.

Runs marked † predate the final patch: they lack copies, or the release of a copy's source before allocation. The
difference affects only how much memory higher roles' requests use (paper, Setup).

## C1: labels (Design, C1), CPU, no data

| Name | Module | Config |
| --- | --- | --- |
| E10 fuzzer | `policy.fuzz` | `e10_c1_fuzz` |
| E22 mutants | `policy.mutation` | `e22_mutation` |
| E27 two tables | `policy.fuzz2` | `e27_fuzz_two_tables` |
| E27 mutants | `policy.mutation` | `e27_mutation_two_tables` |
| E33 adaptive | `policy.fuzz_adaptive` | `e33_adaptive_fuzz` |
| E33b adaptive, two tables | `policy.fuzz_adaptive2` | `e33b_adaptive_fuzz_two_tables` |

## Simulator, CPU, needs the datasets

`bash scripts/run_sims.sh` runs these and the fuzzers above.

| Name | Paper | Module | Config |
| --- | --- | --- | --- |
| E09 noninterference | Design, C1 | `policy.noninterference` | `e09_noninterference` |
| S4 base setting | Fig. 2, Reuse | `sim.matrix` | `s4_seeds_rows` |
| S6 all settings | Reuse | `sim.matrix` | `s6_*`, `s6b_*` |
| S2 long context | Reuse | `sim.matrix` | `s2_context` |
| E24 random policies | Reuse | `sim.policy_sweep` | `e24_policy_sweep` |
| T14 ablation | Reuse | `sim.ablation` | `t14_ablation_*` |
| E21 scheduled share | Fig. 3 | `sim.activity` | `e21_activity` |
| E11 SQL attacks | Fig. 2 | `attack.sql_attack` | `e11_sql_attack` |
| T12 CacheSolidarity | Fig. 2 | `sim.attack_sim` | `t12_attack_sim_v2` |
| E05 LRU pools | Memory Channels | `sim.eviction` | `e05_eviction_v2` |
| E38 memory attacks | Memory Channels | `sim.refresh` | `e38_refresh_v2` |
| E44 cost of copies | Memory Channels | `sim.matrix` | `e44_uphit_matrix` |
| E44 over policies | Memory Channels | `sim.policy_sweep` | `e44_uphit_policies` |

## vLLM: leakage (Evaluation, Leakage)

| Name | Module | Config | Server |
| --- | --- | --- | --- |
| E08 attacks, Fig. 2 | `attack.run_attack` | `e08_*`, `e08b_*` | patched † |
| A2 attack variants | `attack.run_attack` | `a2_attack*` | stock |
| A1 hit against miss | `client.a1_ttft` | `a1_ttft` | stock |
| E16 hidden filter | `attack.run_attack` | `e16b_*` | patched † |
| E28 SQL client | `attack.db_attack` | `e28c_*`, `e28d_*` | patched † |
| E12 P2, idle and loaded | `client.t09_timing` | `e12_*` | patched † |
| E13 P2, 64-token blocks | `client.t09_timing` | `e13_block64_timing_v2` | 64-token blocks † |
| E34 P2, 3 and 21 readers | `client.t09_timing` | `e34_*` | patched † |
| E37 P2, 4k and 8k | `client.t09_timing` | `e37_*` | patched † |
| E43 P2, connections | `client.t09_timing` | `e43_*` | patched † |
| E47 P2, controls | `client.t09_timing` | `e47_*` | patched † |
| E32 P2, batch-invariant | `client.t09_timing` | `e32_*` | batch-invariant † |

The network-jitter numbers (Related Work) need no run of their own. `pacache.analysis.jitter_analysis` adds simulated
jitter to the raw logs of E08, E28, and A1 and writes `figures/jitter.csv`.

## vLLM: latency and overhead (Fig. 4, End-to-End)

| Name | Module | Config | Server |
| --- | --- | --- | --- |
| E19 Hospital, HR | `client.llmsql` | `e19_throughput_v5_*` | patched † |
| E19 Products | `client.llmsql` | `e19_throughput_v6_fig4_*` | patched |
| E19 Products, 10 rows | `client.llmsql` | `e19_throughput_v6_lowkv_*` | patched |
| E39 scheduled queries | `client.llmsql` | `e39_*` | patched |
| E25 database in the loop | `client.e2e` | `e25b_*` | patched † |
| E46 overhead, patched | `client.llmsql` | `e46_*_patched_*` | patched |
| E46 overhead, stock | `client.llmsql` | `e46_*_stock_*` | stock |
| T09 hit path, patched | `client.t09_timing` | `t09_hitpath_final_*` | patched |
| T09 hit path, stock | `client.t09_timing` | `t09_hitpath_stock_*` | stock |
| E36 alias insertion | `client.alias_insert_bench` | `e36_*` | none |
| M1 motivation, cache on | `client.llmsql` | `m1_motivation_apc_on` | stock |
| M1 motivation, cache off | `client.llmsql` | `m1_motivation_apc_off` | no cache |

E36 imports the patched vLLM instead of calling a server: set `PYTHONPATH=<clone>`.

## vLLM: memory channels (Memory Channels)

| Name | Module | Config | Server |
| --- | --- | --- | --- |
| E18 result size | `attack.capacity_vllm` | `e18_*` | 1200 blocks † |
| E40 refresh, on every hit | `attack.refresh_vllm` | `e40_*_g1*` | 1200 blocks, refresh on every hit, in-place hits † |
| E40 refresh, scoped | `attack.refresh_vllm` | `e40_*_g0*`, `e40_*_g2*` | 1200 blocks, in-place hits † |
| E40 refresh, copies | `attack.refresh_vllm` | `e40_*_copy_r16` | 1200 blocks |
| E42 pinning, in place | `attack.pinning_vllm` | `e42_*_g0`, `_g1`, `_g2` | 1200 blocks, in-place hits † |
| E42 pinning, copies | `attack.pinning_vllm` | `e42_*_copy_r16` | 1200 blocks |
| E49 allocation, pinned | `attack.alloc_vllm` | `e49_alloc_vllm_pinned` | 1200 blocks, pinned copies |
| E49 allocation, copies | `attack.alloc_vllm` | `e49_alloc_vllm_copy` | 1200 blocks |

## vLLM: simulator validation and outputs (Setup, Outputs)

| Name | Module | Config | Server |
| --- | --- | --- | --- |
| E02 baselines | `client.replay` | `e02_vllm_baselines` | stock |
| E02 ours | `client.replay` | `e02c_vllm_alias` | patched † |
| E13 64-token blocks | `client.replay` | `e13_block64_replay` | 64-token blocks † |
| E41 half the memory | `client.replay` | `e41_*` | N blocks, in-place hits † |
| E48 half, with copies | `client.replay` | `e48_*` | N blocks |
| T09 outputs, patched | `client.output_agreement` | `t09_outputs` | patched † |
| T09 outputs, stock | `client.output_agreement` | `t09_outputs_stock` | stock |
| E50 outputs with copies | `client.output_agreement` | `e50_*` | 579 blocks |
| E20 task accuracy | `client.task_quality` | `e20_task_quality` | any |
| E29 suffix lengths | `client.kv_suffix` | `e29b_*`, `e29d_*` | patched |
| E29 batch-invariant | `client.kv_suffix` | `e29c_*`, `e29e_*` | batch-invariant |
| E30 batch-invariant cost | `client.llmsql` | `e30_*` | patched, batch-invariant |

- N is 579 for Hospital, 520 for Movies, and 2274 for Products, about half of each working set.
- E41's `all` configs also need `refresh on every hit`.
- `t09_outputs` runs four times: with and without `--labeled --policy ours_alias`, each with and without
  `--reset-each`. The stock config runs with and without `--reset-each`.
- E50 runs once per config with `--labeled --policy ours_alias`; the `hold` config uses in-place hits.

## Runs the paper does not cite

These support design choices or earlier drafts, and `paper/numbers.tex` still has their numbers.

| Name | Module | Config | Server |
| --- | --- | --- | --- |
| S1 more baselines | `sim.matrix` | `s1_baselines` | CPU |
| S5 large scans | `sim.matrix` | `s5_rows` | CPU |
| E17 strict mode | `sim.strict_mode` | `e17_strict_mode` | CPU |
| E26 exact readers | `sim.true_readers` | `e26_true_readers` | CPU |
| C1 traces | `policy.workloads` | `c1_traces` | CPU |
| C2 layouts | `layout.eval` | `c2_layout` | CPU |
| E14 C1 cost | `policy.bench` | `e14_c1_cost` | CPU |
| E35 alias hashing | `client.alias_hash_bench` | `e35_alias_hash` | none |
| T09 hashing | `client.hash_bench` | none | none |
| T09 attacks | `attack.run_attack` | `t09_attack` | patched † |
| E13 attacks | `attack.run_attack` | `e13_block64_attack` | 64-token blocks † |
| E15 repeated probes | `attack.run_attack` | `e15_attack_repeat_v2` | patched † |
| T13 output agreement | `client.layout_agreement` | `t13_agreement` | patched † |
| E31 batch-invariant load | `client.e2e` | `e31_*` | patched, batch-invariant † |

`configs/quick_c1_fuzz.yaml` is the short check in the README. `results/smoke` and `results/c3_check` are example outputs of the two server checks. `results/t09_timing`,
`t09_timing_prewarm`, and `e23_timing_long` are earlier P2 runs that E12, E34, and E37 replaced.
