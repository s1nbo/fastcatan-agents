# Deviations from EXPERIMENTS.md

Whatever was run differently from `EXPERIMENTS.md`: what, why, the command used.

1. **AZ root candidates (TOP_K).** `az_long2_s1` trained with TOP_K = 8 (`runs/az_long2_s1/config.json`), but
   `evaluate.py` loads AZ checkpoints with `alphazero.py`'s module default TOP_K = 16 (the checkpoint stores only
   `n_sims`). Every AZ evaluation before 2026-12-10 searched with 16 root candidates, including the AZ final-model
   selection (`results/az_long/select.sh`, started 2026-12-10 02:14). The user decided on 2026-12-10 that the final
   evaluations use 8, as trained; the selection keeps its 16. Consequence: the selection's last match
   (`evaluate.py vs $AZ ab --games 1000 --workers 10`) is not reused as the `ab` run; `ab` is rerun with TOP_K 8.
   Fixed on 2026-12-10 13:41: `AZAgent.load` now takes TOP_K, C_PUCT, C_VISIT and C_SCALE from the run's
   `config.json` (every AZ run so far trained with TOP_K 8, C_PUCT 1.5, C_VISIT 50, C_SCALE 0.1). Every AZ result
   of the final evaluations comes after the fix. `az_big_s1` was training then: its learning curve (`run.sh`: against
   itself 200M steps earlier, the 2 h search winner and `ab:1`) has checkpoint 0 searched with TOP_K 16 and every later
   checkpoint with 8, while az_long2_s1's whole curve used 16.
2. **AZ selection set and workers.** `select.sh` (started before this spec) plays the round robin over five
   checkpoints (300M to 700M), not the last four, and the top three against `ab:1` with `--workers 8` (the boards of
   the PPO and DQN selections), not 10.
3. **A model is trained before the evaluations.** EXPERIMENTS.md says no model is trained. On 2026-12-10 the user
   decided on one more AZ run with another network shape before the evaluations: `az_big_s1` (WIDTH 2048, DEPTH 3,
   the size of the PPO and DQN nets; otherwise the settings of az_long2_s1), started by `results/az_long/start_big.sh`
   once the az_long2_s1 selection ends. The evaluation runs start after it, so the P0 date (13 Dec) moves.
4. **`b2-training` for AZ: 1,000 games per checkpoint, not 4,000.** User decision 2026-12-10, so the run matches
   thesis Table 4.2. Command per kept checkpoint `$CK` of the final AZ run:
   `evaluate.py vs $CK $CK --trades-a on --trades-b off --games 1000 --workers 10`. PPO and DQN keep 4,000.
5. **PPO and DQN run on another machine, on the CPU.** User decision 2026-12-10: the PPO and DQN runs of section 4
   (`run_ppo_dqn.sh`, `run_b2_training.sh`) run on the user's MacBook (macOS, CPU only) while `az_big_s1` trains on
   the workstation, instead of on the workstation after it. Commands, checkpoints, game counts, seeds and workers are
   those of EXPERIMENTS.md. The checkpoints come from the Hugging Face repo `s1nbo/fastcatan-agents` (byte copies of
   `runs/`). Consequence: PPO samples its actions on the CPU from another random stream than on the GPU, so the games
   differ from those a workstation run would play, with the same distribution. DQN (greedy) and the random agents
   can differ only through floating-point ties. Machine and versions: `runlogs/env.txt`.
