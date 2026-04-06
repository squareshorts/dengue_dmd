# Table 8. SPOD annual-mode summary

| metric | estimate | ci_low | ci_high | units | note |
| --- | --- | --- | --- | --- | --- |
| spod_selected_frequency_cpy | 1.000 |  |  | cycles/year | Nearest Welch frequency bin to the annual target. |
| spod_segment_length_weeks | 104.000 |  |  | weeks | Welch segment length used for SPOD. |
| spod_n_segments | 9.000 |  |  | segments | Number of overlapping Welch segments. |
| spod_leading_annual_energy_fraction | 0.819 | 0.789 | 0.896 | fraction | Share of annual-bin cross-spectral energy in the leading SPOD mode. |
| spod_vs_full_window_hankel_spearman | 0.988 |  |  | correlation | Rank agreement between SPOD and the full-window Hankel DMD phase ordering. |
| spod_vs_robust_hankel_spearman | 0.946 |  |  | correlation | Rank agreement between SPOD and the robustness-pooled DMD phase estimate. |
| spod_vs_official_week20_spearman | -0.905 | -0.969 | -0.751 | correlation | Association between SPOD annual phase and official early-season burden timing. |
| median_abs_spod_minus_full_window_hankel_weeks | 0.724 |  |  | weeks | Median absolute circular phase difference between SPOD and full-window Hankel DMD. |
| median_spod_phase_ci_width_weeks | 6.229 |  |  | weeks | Median width of the state-level 95% SPOD phase interval. |
| states_outside_spod_ci_full_window_hankel | 0.000 |  |  | states | nan |
| states_outside_spod_ci_robust_hankel | 0.000 |  |  | states | nan |
