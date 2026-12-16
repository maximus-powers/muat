## Validation ladder

| Family | Method | Branches | Rank | KL | Correct of 192 | Anchor ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| small | prior_single_slot_cyclic_choice_last2mlp | 256 | 32 | 0.01772224 | 99 | 1.00819695 |
| small | dense_utf8_clr_unpooled_last2mlp | 16384 | 64 | 0.01683088 | 98 | 0.99868596 |
| small | fisher_anchor_gsvd_multilayer_one_shot | 16384 | 64 | 0.01912222 | 137 | 0.99979204 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 64 | 0.02093770 | 147 | 1.00076923 |
| small | anchor_keyed_gated_gsvd_varpro | 16384 | 64 | 0.01678034 | 104 | 1.00000000 |
| small | unmodified_base_receiver | 0 | 0 | 0.01695903 | 98 | 1.00000000 |
| small | shuffled_stream_targets | 16384 | 64 | 0.02330419 | 114 | 0.98834250 |
| small | random_orthogonal_subspaces | 16384 | 64 | 0.01992338 | 115 | 1.00839100 |
| small | static_domain_sum | 16384 | 64 | 0.02342154 | 124 | 1.00301519 |
| compact | prior_single_slot_cyclic_choice_last2mlp | 256 | 32 | 0.01391767 | 150 | 1.00049147 |
| compact | dense_utf8_clr_unpooled_last2mlp | 16384 | 64 | 0.01414097 | 149 | 1.00665683 |
| compact | fisher_anchor_gsvd_multilayer_one_shot | 16384 | 64 | 0.01789361 | 146 | 0.99587080 |
| compact | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 64 | 0.01825147 | 143 | 0.99312837 |
| compact | anchor_keyed_gated_gsvd_varpro | 16384 | 64 | 0.01392783 | 151 | 1.00000000 |
| compact | unmodified_base_receiver | 0 | 0 | 0.01382119 | 152 | 1.00000000 |
| compact | shuffled_stream_targets | 16384 | 64 | 0.02330566 | 129 | 1.00240837 |
| compact | random_orthogonal_subspaces | 16384 | 64 | 0.02235795 | 148 | 0.98730256 |
| compact | static_domain_sum | 16384 | 64 | 0.02062997 | 129 | 0.99538663 |

## SmolLM2 native surface

| Family | Method | Branches | Rank | KL | Correct of 192 | Anchor ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| small | coupled_multilayer_gsvd_varpro_backfitting | 256 | 4 | 0.01818322 | 108 | 1.00207399 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 256 | 16 | 0.01853328 | 98 | 1.00584712 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 256 | 64 | 0.03378974 | 73 | 0.99356308 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 256 | 256 | 0.04354114 | 110 | 1.00938603 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 1024 | 4 | 0.01767712 | 120 | 0.99997072 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 1024 | 16 | 0.02110126 | 137 | 0.98951742 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 1024 | 64 | 0.02076364 | 93 | 1.00733227 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 1024 | 256 | 0.02826498 | 125 | 1.00990663 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 4096 | 4 | 0.01810753 | 121 | 1.00135304 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 4096 | 16 | 0.02007786 | 135 | 0.98393444 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 4096 | 64 | 0.02645301 | 147 | 1.00956001 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 4096 | 256 | 0.02092156 | 139 | 1.00561506 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 4 | 0.01811322 | 111 | 1.00123628 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 16 | 0.02119993 | 135 | 0.99364651 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 64 | 0.02093770 | 147 | 1.00076923 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 256 | 0.02697903 | 141 | 1.00750856 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 65536 | 4 | 0.01807193 | 110 | 1.00357517 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 65536 | 16 | 0.02069901 | 139 | 0.99202630 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 65536 | 64 | 0.02059615 | 148 | 1.00721091 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 65536 | 256 | 0.02044438 | 125 | 1.00811177 |
