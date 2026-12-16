## Validation ladder

| Family | Method | Branches | Rank | KL | Correct of 192 | Anchor ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| small | prior_single_slot_cyclic_choice_last2mlp | 256 | 32 | 0.01772224 | 99 | 1.00819695 |
| small | dense_utf8_clr_unpooled_last2mlp | 16384 | 64 | 0.01681141 | 99 | 1.00947685 |
| small | fisher_anchor_gsvd_multilayer_one_shot | 16384 | 64 | 0.01784121 | 139 | 1.00493393 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 64 | 0.01891357 | 147 | 1.00972743 |
| small | anchor_keyed_gated_gsvd_varpro | 16384 | 64 | 0.01690216 | 103 | 1.00000000 |
| small | unmodified_base_receiver | 0 | 0 | 0.01695903 | 98 | 1.00000000 |
| small | shuffled_stream_targets | 16384 | 64 | 0.02422363 | 135 | 0.99306579 |
| small | random_orthogonal_subspaces | 16384 | 64 | 0.01974396 | 111 | 1.00877762 |
| small | static_domain_sum | 16384 | 64 | 0.02372277 | 110 | 1.00470935 |
| compact | prior_single_slot_cyclic_choice_last2mlp | 256 | 32 | 0.01391767 | 150 | 1.00049147 |
| compact | dense_utf8_clr_unpooled_last2mlp | 16384 | 64 | 0.01387174 | 152 | 1.00447548 |
| compact | fisher_anchor_gsvd_multilayer_one_shot | 16384 | 64 | 0.01772041 | 143 | 0.99869834 |
| compact | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 64 | 0.01762014 | 145 | 0.99656537 |
| compact | anchor_keyed_gated_gsvd_varpro | 16384 | 64 | 0.01376524 | 151 | 1.00000000 |
| compact | unmodified_base_receiver | 0 | 0 | 0.01382119 | 152 | 1.00000000 |
| compact | shuffled_stream_targets | 16384 | 64 | 0.02609008 | 138 | 0.99875822 |
| compact | random_orthogonal_subspaces | 16384 | 64 | 0.02043943 | 147 | 0.99865993 |
| compact | static_domain_sum | 16384 | 64 | 0.02101013 | 122 | 0.99909427 |

## SmolLM2 native surface

| Family | Method | Branches | Rank | KL | Correct of 192 | Anchor ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| small | coupled_multilayer_gsvd_varpro_backfitting | 256 | 4 | 0.01793979 | 109 | 1.00047499 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 256 | 16 | 0.02153287 | 118 | 1.00713469 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 256 | 64 | 0.03290847 | 70 | 0.99196190 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 256 | 256 | 0.03604712 | 94 | 1.00836646 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 1024 | 4 | 0.01758506 | 117 | 1.00293416 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 1024 | 16 | 0.01934456 | 106 | 0.98098629 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 1024 | 64 | 0.01874909 | 126 | 1.00999126 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 1024 | 256 | 0.02483238 | 126 | 1.00844828 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 4096 | 4 | 0.01776856 | 107 | 0.99845556 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 4096 | 16 | 0.01837782 | 134 | 0.99372205 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 4096 | 64 | 0.02251661 | 131 | 1.00703236 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 4096 | 256 | 0.02015125 | 145 | 1.00765822 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 4 | 0.01762379 | 104 | 0.99739054 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 16 | 0.01954516 | 132 | 0.98572607 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 64 | 0.01891357 | 147 | 1.00972743 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 16384 | 256 | 0.02213578 | 141 | 1.00959153 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 65536 | 4 | 0.01804986 | 105 | 0.99891660 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 65536 | 16 | 0.01949703 | 130 | 0.99172973 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 65536 | 64 | 0.01857498 | 121 | 1.00634299 |
| small | coupled_multilayer_gsvd_varpro_backfitting | 65536 | 256 | 0.02116861 | 85 | 1.00762942 |
