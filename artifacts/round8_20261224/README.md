# Round 8 experiment archive

This directory stores the non-checkpoint results from five serial single-GPU runs on `hpc-4090-5`.

- Source branch: `SKEL-6.3astra`
- Source commit: `8f30e426ec8f5769ea965e15d711d189ddfb60e2`
- Runs: `R8B`, `R8D`, `R8C`, `R8A`, `R8E`
- Seed: `54321`
- Training: 5 epochs per run, GPU 0, serial execution
- Archive: `round8_20261224_noncheckpoint.zip`
- Archive SHA-256: `52f5259d78ada6d6abf7f83249769f9c29f1324b26817601c766fd5c99303909`

The ZIP contains the 77 non-checkpoint audit and result files. It contains no model checkpoint weights. The 16 checkpoints found during the audit (about 73.37 GiB total) were deleted from the remote round 8 result directory as requested. The ImageBind base weight was retained.

See [第八轮单卡实验汇总报告.md](第八轮单卡实验汇总报告.md) for metrics and [SHA256SUMS_round8_20261224.txt](SHA256SUMS_round8_20261224.txt) for file checksums.
