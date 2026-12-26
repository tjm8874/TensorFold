# NemoChonk CUDA 0-ULP Certified 4-bit Shadow Proxy LM Head Receipts

Hardware-verified interleaved ABBA receipts for the 0-ULP certified group-64 4-bit shadow proxy LM head and exact analytical `min_p` cutoff (`nc_head_screen.cu`, resolving #11924) on NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, LBF11 LM head + MXFP4 routed experts).

- Source tested: `2be2b8010d5a58252b3c05600818a9f9161598fa`, against `main` `d4869a5ece32fa633f68a1435bf4bf49d1435eb2`.
- Both builds ran with default settings (`TF_NEMOCHONK_HEAD_SCREEN` unset / default on for head; absent on base), fresh server starts per round, `--prompt-cache-gib 0` (for `minp-sampling-abba.json`), and `tools/perf_receipt.py` mirrored ABBA (`--pairs 2`) for the standard pack.

## Files
- [plain-standard-receipt.json](plain-standard-receipt.json) (`4ccedf916a9ed212`, `--pairs 2`, `--no-drafts`, `tools/receipt_prompts.json`): **+10.38%** aggregate (`98.536 -> 108.763 tok/s`, base-vs-base noise `1.68%`), bit-identical `exactness_sha256` (`fde55802f795cb52...`). Per prompt: `prose_greedy` **+12.52%** (`98.398 -> 110.716 tok/s`), `code_greedy` **+12.80%** (`98.206 -> 110.773 tok/s`), `reasoning_greedy` **+12.66%** (`98.032 -> 110.438 tok/s`), `prose_seeded` (`top_p=0.95` fail-closed control) `-0.07%` (`95.538 -> 95.469 tok/s`).
- [draft-standard-receipt.json](draft-standard-receipt.json) (`1ea781b0ac36d728`, `--pairs 2`, `--draft --check-draft`, `tools/receipt_prompts.json`): **+1.14%** aggregate (`142.360 -> 143.988 tok/s`, base-vs-base noise `0.31%`), bit-identical `exactness_sha256` and `draft_check.equal = true`. Per prompt: `prose_greedy` `+0.29%`, `code_greedy` **+1.92%** (`150.343 -> 153.228 tok/s`), `reasoning_greedy` **+2.94%** (`169.336 -> 174.319 tok/s`), `prose_seeded` (`top_p=0.95` fail-closed) `-0.67%`.
- [minp-sampling-abba.json](minp-sampling-abba.json) (mirrored `base,head,head,base`, seeded `min_p` + `top_k` + fail-closed `top_p` control, with distinct-seed negative control on both arms):
  - Plain (`--no-drafts`): `minp_005_plain` (`min_p=0.05, top_p=1.0, T=0.8`) **+8.89%** (`97.582 -> 106.257 tok/s`), `minp_005_topk20` (`min_p=0.05, top_k=20, top_p=1.0, T=0.8`) **+20.51%** (`88.463 -> 106.606 tok/s`), `topp_95_failclosed` (`top_p=0.95, top_k=20`) `-0.57%` (`92.544 -> 92.017 tok/s`); all `exact = true`.
  - Drafted (bundled draft on): `minp_005_plain` **+0.76%** (`61.184 -> 61.646 tok/s`), `minp_005_topk20` **+13.57%** (`47.998 -> 54.514 tok/s`), `topp_95_failclosed` `-0.50%` (`55.273 -> 54.997 tok/s`); all `exact = true`.

## Verify
```sh
python3 tools/perf_receipt.py verify docs/receipts/nemochonk-cuda-head-screen/plain-standard-receipt.json \
  --pack tools/receipt_prompts.json \
  --expect-base d4869a5ece32fa633f68a1435bf4bf49d1435eb2 \
  --expect-head 2be2b8010d5a58252b3c05600818a9f9161598fa
python3 tools/perf_receipt.py verify docs/receipts/nemochonk-cuda-head-screen/draft-standard-receipt.json \
  --pack tools/receipt_prompts.json \
  --expect-base d4869a5ece32fa633f68a1435bf4bf49d1435eb2 \
  --expect-head 2be2b8010d5a58252b3c05600818a9f9161598fa
```
