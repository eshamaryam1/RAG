# RAG evaluation results

| Config | Params | Faithfulness | Relevancy | Ctx precision | Ctx recall | Correctness | Doc hit | Page hit | Unans. abstain | Irrel. abstain | False abstain | Avg latency | P95 latency | Prompt tok | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_c256 | collection=exp_c256_o10, top_k=5 | – | – | – | – | – | 0.959 | 0.899 | 0.20 | 1.00 | 0.04 | 0.90 s | 1.68 s | 1477 | 0.00471 |
| B_baseline | collection=exp_c512_o10, top_k=5 | 0.866 | 0.773 | 0.634 | 0.759 | 0.769 | 0.974 | 0.863 | 0.80 | 1.00 | 0.08 | 1.22 s | 2.42 s | 2475 | 0.15208 |
| C_c1024 | collection=exp_c1024_o10, top_k=5 | – | – | – | – | – | 0.979 | 0.642 | 0.00 | 1.00 | 0.00 | 0.87 s | 1.28 s | 5434 | 0.01576 |
| D_o0 | collection=exp_c512_o0, top_k=5 | – | – | – | – | – | 0.967 | 0.843 | 0.00 | 1.00 | 0.04 | 1.01 s | 1.65 s | 2832 | 0.00847 |
| E_o20 | collection=exp_c512_o20, top_k=5 | – | – | – | – | – | 0.944 | 0.820 | 0.00 | 1.00 | 0.04 | 0.98 s | 1.59 s | 2911 | 0.00867 |
| F_k3 | collection=exp_c512_o10, top_k=3 | – | – | – | – | – | 0.940 | 0.814 | 0.00 | 1.00 | 0.02 | 0.89 s | 1.40 s | 1826 | 0.00564 |
| G_k10 | collection=exp_c512_o10, top_k=10 | – | – | – | – | – | 1.000 | 0.948 | 0.00 | 1.00 | 0.02 | 0.88 s | 1.37 s | 5491 | 0.01590 |
| H_rerank | collection=exp_c512_o10, top_k=5, rerank=True | – | – | – | – | – | 0.951 | 0.830 | 0.00 | 1.00 | 0.00 | 2.95 s | 4.94 s | 2816 | 0.00844 |
| I_hybrid | collection=exp_c512_o10, top_k=5, hybrid=True | – | – | – | – | – | 0.976 | 0.892 | 0.00 | 1.00 | 0.00 | 0.81 s | 1.28 s | 2856 | 0.00850 |
| I_hybrid_judged | collection=exp_c512_o10, top_k=5, hybrid=True | – | – | – | – | – | 0.922 | 0.844 | 0.50 | – | 0.06 | 1.36 s | 2.18 s | 2464 | 0.04813 |
