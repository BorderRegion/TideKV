[LingBot 与 vLLM 分页写时复制的同卡比较](evidence/TideKV_LingBot_Paged_105/结论.md)。固定重试先交付与连续指令响应的结果分别报告。

KV 版本规则的正确性、收益归因及外部实现的适用边界见[机制与外部对照复核](evidence/TideKV_External_Evidence_Gaps_103.md)。

当前实验完成度可查[计划与实测逐项复核](evidence/TideKV_Experiment_Coverage_98.txt)。

最新实时输入比较包含三场景、两种运动、两种时序和四组同机实现。[逐格结果](evidence/TideKV_Grid97/cells.csv) · [配对撤销](evidence/TideKV_Grid97/matched_cancellations.csv) · [结论](evidence/TideKV_Grid97/结论与归因.txt)。

最新外部对照已完成。[六组结果](evidence/TideKV_External_95_current_comparison.txt) · [正确性](evidence/TideKV_External_95_r61_analysis.json) · [归因与范围](evidence/TideKV_External_95_r62_reflection.json) · [目标核查](evidence/TideKV_External_95_completion_audit.json)。

# TideKV 证据索引

当前事实优先于历史设计中的未来时态。下表所有路径均位于5080 `/home/ws/work/kv_video_exp`。

| 证据 | 已回答的问题 | 范围/下一步 | 远端位置 |
|---|---|---|---|
| confirmation08 | 两条新输入轨迹、四臂、两次技术重复，ROB减少200ms主机迟到；同可见边界对照分离调度作用 | 同初始场景；旧模型时间比约0.64，不是正常时间本地实时证明 | reports/Waypoint_Confirmation_08；runs/waypoint_confirmation_08 |
| masked_pool04 / live04 | 共享历史、可见性决定备份；状态审计通过；额外存储降低 | allocated下降不等于整卡容量释放 | reports/Waypoint_Masked_Live_04；runs/waypoint_masked_pool_04 |
| review04 | 用户主要对比高分、未见明显差异；UI例属于nativeP1 | 已收到口头评审，无需重交；不能替新精度/新配置背书 | research/Waypoint_Review_04_Verbal_01_conclusion.txt |
| review09 | 两对原生60播放的同输入质量视频已准备 | 尚待本批反馈；57,182,740字节，媒体留5080 | review_packages/Waypoint_Confirmation_Review_09.zip |
| timebase11 | 原生30正常时间普通路径周期全部放入133.3ms预算 | 当前维护不挡下一准入；不追加ROB | reports/Waypoint_Timebase_11 |
| opportunity12 | 原生60 FP8约55FPS，平均工作72.6–72.8ms | 生成本身超66.7ms；没有ROB比较 | reports/Waypoint_FP8_Opportunity_12 |
| presentation13 | FIFO5加一帧启动等待可以消除现有轨迹重复 | 延迟与画面年龄增加；不是ROB收益，也非真实呈现 | reports/Waypoint_Presentation_13 |
| cost14 | 96块同引擎检查；去噪63.5ms，日志只差0.05–0.13ms | 短回放成本诊断 | reports/Waypoint_Cost_14 |
| compiled14 / kernel15 | 48块检查；注意力占去噪图内核时间约62.3% | 原始追踪76.7MB留远端；后续候选见attention16/model17 | reports/Waypoint_Compiled_14；reports/Waypoint_Kernel_15 |
| attention16 | CPU索引及六种GPU状态通过；实际Flash内核、缓存不变、FP32参考误差约0.23% | 算子资格，不是模型性能或Q | reports/Waypoint_Attention_Operator_16 |
| model17 | 64块对照完成：打包路径吞吐下降5.85%–6.05%，两顺序一致 | 共同优化分支停止，不追加普通60或ROB；当前无GPU任务 | reports/Waypoint_Attention_Model_17；runs/waypoint_attention_model_17 |
| branch_value18 | 两条184块恢复轨迹、16个干预重新核对；旧8对匹配父控制均改变后继输入 | 所有年龄1/P1前史/一个后继；不支持生命周期或Q；后续19已完成 | reports/Waypoint_Branch_Value_18；NEXT_DESIGN.json |

| consumer_deferral19 | 64块同状态对照与CPU原始内容核验通过；晚校正只影响后续读取，首次后继仅部分接近立即轨迹 | 数值因果诊断，不是Q或FPS；5.20GB原始张量留5080 | reports/Waypoint_Consumer_Deferral_19；evidence/Waypoint_Consumer_Deferral_19_conclusion.txt |
| progressive20 | 64块资格通过，同可见语义24块对比精确一致；对原子ROB私有持有量减少24MiB/37.857%；8个短后继数值更接近nativeP4 | 全部24层校正相同，差异来自发布时机；无新Q/FPS，原始1.014GB留5080 | reports/Waypoint_Progressive_Qualification_20；reports/Waypoint_Progressive_Attribution_20 |

| continuation21 | 2216块连续对照完成；486个同可见语义块精确一致；两条轨迹的私有持有量均比原子ROB减少24MiB/37.857% | 连续数值距离方向混合；9.364GB原始数据留5080；本轮诊断不测FPS | reports/Waypoint_Continuation_21；runs/waypoint_continuation_21 |
| review21 | 两组三路、六段视频，用户口头反馈18分项均5/5、全部可接受、难分优劣；源视频/映射哈希核对通过 | 本批独立；同策略质量证据，不给计时22输出补逐帧评分；83,159,808字节已IPv6交付ac6 | reports/Waypoint_Review_21_Verbal_01；evidence/Waypoint_Review_21_Verbal_01_conclusion.txt |
| cost22 | 16窗口/1024计时块：对普通P4尾间隔−13.3%，吞吐−0.25%至−0.79%；同输出调度尾间隔−14.4% | 相对旧原子ROB无稳定速度增益；完整复核通过；2.517GB原始数据留远端 | reports/Waypoint_Cost_22；runs/waypoint_cost_22 |
| cost_bridge22 | 384对已有块核验，普通跨批精确，分组RGB平均差1.760/1.568（满量程255） | 无新GPU；不把数值差异直接当Q或已隔离的原因 | reports/Waypoint_Cost_Bridge_22 |
| workpoint23 | 750计时块，原生60平均57.99/58.16ms，各87次维护拖延接入 | 普通两相位播放均零稳定重复/丢帧；9.295GB原始留远端；不追加ROB/新Q包 | reports/Waypoint_Workpoint_23 |
| deadline_headroom23 | 免费维护反事实的5520显示位置全部不变；同样优化普通接入后的均值空间仅0.55–0.61ms | 条件时序分析，未生成新RGB，不是真实ROB/可见响应收益 | reports/Waypoint_Deadline_Headroom_23 |

保留的负面分支：去噪标量和早期KV误差范数没有稳定增量信息；当前动作触发clean规则没有稳定质量救援；global物理压缩没有完成有效资格；Qwen普通异步已隐藏大部分换入，额外ROB无稳定优势；Lingbot对强基线是尾部收益但快速运动质量仍差。不要因只读当前正面摘要而重启这些网格。

实际目标本地呈现仍未闭合。最后一次只读检查为5080无目标用户图形会话、显示接口断开；这是带时间的观测，开展呈现前应重新核查，不能把无头输出称为本地显示完成。


负载审计24已完成：17份公开源文件哈希与配置核查，三个直接5080部署不晋升；ReWorld缓存计算与外部性能分别注明来源，非本机实测。相关工作边界见 `evidence/Workload_Opportunity_24_summary.json`。远端 `reports/Research_Reflection_24`；下一步 `NEXT_DESIGN.json` 限定minWM源码链。


minWM审计25：11份功能源码哈希、30层双KV容量计算，真实generate控制流的5块/20前向/5刷新CPU观察器；独立5080 CPU重放完全相同。发现最后cache引用残留，属于普通修复。未晋升新GPU或下载。证据 `evidence/MinWM_Source_25_summary.json`；远端 `reports/Research_Reflection_25`（含冻结loop及上游LICENSE/NOTICE）；已有review21仍待批内反馈。


连续检查26：三轮仅状态核查，review21无新反馈；目标服务已返回blocked，完整目标未完成。无GPU任务等待，无新增实验/模型/视频传输。检查账本与状态回执见 `evidence/Research_Continuation_26_checks.json`、`evidence/Research_Continuation_26_goal_status.json`；原始证据与科学结论不变。恢复目标后重新开始阻塞计数。


review21交付更新：用户指定的压缩包已通过IPv6直传至ac6 `/home/ubuntu/ftp/Waypoint_Continuation_Review_21.zip`，源/目的SHA256一致，83,159,808字节。见 `evidence/Waypoint_Review_21_AC6_Delivery_01.json`；尚未收到本批质量反馈。

最新反馈更新：此前历史记录中的review21待评状态已解除，见Waypoint_Review_21_Verbal_01_receipt.json。完整研究未结束；NEXT_DESIGN.json已更新为27，无新GPU协议被选中。

| readiness28 | 实际maintain21四路径CPU路由与远端精确重放；明确单父任务/固定四组；四步FP8免费维护界约58.2—58.3FPS | 控制流和既有数据审计，非GPU结果；未来GPU负载尚未选定 | reports/Research_Readiness_28；evidence/Research_Reflection_28_conclusion.txt |

| core_question29 | 第一性问题与既有覆盖审查：等完整维护Q不证明选择性价值；同状态继续/取消的四对诊断已设计 | 理想选择增益未知；GPU驱动/执行协议未完成，无新运行；先简单规则、后信号、再ROB | reports/Research_Core_Question_29；evidence/Research_Core_Question_29.txt |

| value_choice29 | 385块、四对精确决策状态、两次精确重放；32→30维护组，决策点私有状态21.397MiB→0 | 整段私有峰值未变；局部诊断，无FPS/实时/人类Q新结论；首次inference-mode失败保留 | reports/Waypoint_Value_Choice_29；runs/waypoint_value_choice_29_r1 |
| review29 | 四组A/B，八段完整140帧短视频；12项UI检查和包完整性通过；15.79MB已IPv6交付ac6 | 本批待接受性；与review21分开；原始1.798GB留5080 | review_packages/Waypoint_Value_Choice_Review_29.zip；evidence/Waypoint_Review_29_AC6_Delivery_01.json |

| review29_verbal | 4组8侧全接受，无明显差别；120组简单停止等于有限事后选择，完整128组 | 无数值Q；单次局部取消，不能转为连续策略接受性；共同模糊未归因 | evidence/Waypoint_Review_29_Verbal_01_summary.json |
| fixed_budget31_numeric | 独立CPU核对5文件60张量；外围逐算子prefix全同、编译24重复全同，编译prefix/full差1.4717% | 两次原1%资格失败、一次dense-eager OOM均保留；数值差不代表Q | reports/Waypoint_Fixed_Budget_Numeric_31 |
| fixed_budget31_r2 | 两时点语义资格通过，四固定预算策略连续实验运行中 | 设计108对216组尚待全程实测；新Q、性能均未完成 | runs/waypoint_fixed_budget_31_r2 |

| fixed_budget31_r3 | 补齐按钮张量0/1等基数的预热；同一连续设计重跑，要求旧219参考行精确重放 | r2在新图检查停止且原始输出保留；r3当前运行状态见CURRENT_STATE | runs/waypoint_fixed_budget_31_r3 |

| fixed_budget31_r4 | r3跨进程219行RGB/latent不全同，但输入/噪声/工作全同；新增同进程完整219参考重复，主四策略设计不变 | 跨进程差异原因未隔离；r2/r3为失败且保留；r4运行中待原始审计 | runs/waypoint_fixed_budget_31_r4 |

| fixed_budget31_completed | 8条主轨迹完成，7008帧CPU核验，两个同进程重复通过；三个方案共享维护减半，层调用总预算-2.9032% | 新连续Q待review31；任务自有统计不等于整卡VRAM；无新FPS结论 | reports/Waypoint_Fixed_Budget_31；reports/Research_Fixed31_Completion_01 |
| review31_delivery | 两组四侧、876帧/侧，全片IPv6直传ac6，144711759B，SHA一致 | 接受性可文字回复，评分可选；不转用review29标签 | /home/ubuntu/ftp/Waypoint_Fixed_Budget_Review_31.zip |

| review31_resolved | 4侧接受、4侧拒绝；普通完整P8/完整P4均5分，两半层方法画面2分；原JSON+更正分开保留 | 普通P8预算优势已获本批接受性；不能归为ROB独有；无新FPS | reports/Waypoint_Review_31_Resolved_01 |
| completeP8_32_preparation | 三条排程219块108组、27次完整刷新，CPU资格通过 | GPU探针/协议未完成、未启动；新渐进输出需独立Q | reports/Research_Review31_Resolved_36 |

| completeP8_32 | 438同发布块、438重复块exact；876raw块CPU核验 | 108组/219块，单父任务；32评审全部borderline，Q空 | reports/Waypoint_Complete_P8_32 |
| costP8_33 | P95约121→105ms，FPS−0.095%至−0.402%；相同发布参考exact | 主机交付收益，非60FPS播放；当前私有张量降17.924% | reports/Waypoint_Cost_P8_33 |
| bridge34 | native32/33exact；渐进57/64块不同，CPU量化已有raw | 无自动质量转移，无新GPU/媒体 | reports/Waypoint_Cost_Bridge_34 |
| collection35r1 | 同进程两采集方式/重复exact；六16块窗口，156总块 | 跨进程差异未归因；失败35和修订留存 | reports/Waypoint_Collection_35_r1 |

| group_provenance36 | 35共有冻结源、记录runtime/启动配置一致 | 旧记录无每进程编译/算子输入指纹 | reports/Waypoint_Group_Provenance_36 |
| group_attribution36 | 两进程184块；首次差异在segment6内部；输入/KV相同，150编译源相同 | 实际launcher未录，调优原因仍是假说；无新FPS/Q；原始组张量留5080 | reports/Waypoint_Group_Attribution_36 |

| kernel37 | 实际launcher/二进制记录；3重复exact，距旧A的K差1极小元素 | 因果归因停止，无B、无FPS/Q | reports/Waypoint_Kernel_Replay_37 |
| extended_history38 | 实际有效globalKV16→32通过CPU；原128→256全模型首次append编译失败 | 0生成/测量块；不能评价性能 | reports/Waypoint_Extended_History_38 |
| attention39/model40 | 原/扩展独立注意力及写KV联合算子通过；新缓存整模型仍失败 | 故障根因未定，不继续原表示整段重跑 | reports/Waypoint_History_Attention_39; reports/Waypoint_History_Model_Smoke_40 |
| compact41 | 1280次有序读/逻辑状态精确CPU等价；理论扩展KV3696→1008MiB | 通用共享表示，早期Compact_Global_01扩展；GPU/质量未验证 | research/Waypoint_Compact_History_41_CPU_audit.json |

| compact42 | GPU有序KV/状态及注意力参考通过，紧凑初始append成功，实际KV1008MiB | 通用表示共用，无新吞吐/Q结论 | reports/Waypoint_Compact_GPU_42 |
| history43 | 1044生成块，750计时块/3000RGB帧审计；约63FPS服务产能；相位0各28/900重复与28丢帧 | 另一固定相位零；自动ROB门槛失败，新增策略Q未评 | reports/Waypoint_Compact_History_43; reports/Waypoint_Compact_Headroom_43 |
| uniform44 | 同均匀无损失期限：普通oracle也零损失；免维护准入差均值2.17—2.56ms，最大11.55—11.82ms | 已测时长不变的条件分析；固定守卫第1轨迹全量失败、第2通过，不改旧结论 | reports/Waypoint_Uniform_Deadline_44 |

| calendar45 | 同进程普通固定/时钟计划四段，6000RGB帧/4376事件审计；普通时钟计划两相位零损失 | 预生成CPU槽等待有可避免串行；组合守卫反例保留 | reports/Waypoint_Ordinary_Calendar_45 |
| calendar46 | 修复等待位置后原预算/原负载再次四段实测，6000RGB帧/4376事件审计 | 45/46因果普通日历实测可将偏移0的28/900重复和28丢帧降为零，两固定相位均平稳。修正46的同样平稳相位下，事件到携带帧均值增加6.164/6.525ms、输入年龄增加4.646/4.615ms；没有稳定吞吐收益。ROB下一项必须证明同期限、同维护量下输入更新的净增量，43原自动门槛失败保持不变。 | reports/Waypoint_Ordinary_Calendar_46 |

| 47/47r1 | CPU环境失败保留；一次修复后分段、版本成本和同发布对照完成 | 原生与分段数值差异先于版本管理，未评新Q | reports/Waypoint_Segmented_FP8_47_r1 |
| 48 | 已发布临时KV生命周期优化；60RGB帧及持久状态一致 | 维护减1.57%；显式瞬时内存减14.46%，整分配器峰值不降 | reports/Waypoint_Liveness_48 |
| 49 | 同普通强日历的两轨迹反序实时输入对照 | 强普通与ROB两轨迹两相位均稳态无重复/丢帧；ROB平均携带输入帧提前约2.2ms、输入年龄降低1.84至1.87ms，P95输入延迟基本不变；服务FPS下降0.27至0.40%，allocator增加约21.25MiB。生命周期优化单独降低维护1.57%和显式任务+scratch峰值14.46%，整allocator峰值不降。新FP8质量待评审50，不沿用32。 | reports/Waypoint_Freshness_Calendar_49 |

| bound51 | 现有49时序的五种同期限条件计算、逐块精确归因、双相位FIFO与暂存检查 | 51同期限条件核查：等工作理想维护拆分平均空间2.34至2.42ms，实际ROB维护成本吃掉0.07至0.14ms；双方固定守卫各有约5ms事后余量，ROB略多，未制造相对正收益。49约2.2ms携带帧实测保持；此工况的维护优化上限本来较小，新FP8接受性待50。 | reports/Waypoint_Freshness_Bound_51 |

| repeat52_prepared | 冻结反序同配置复现，计时主体/metrics一致，89源核对和CPU检查通过 | 52固定配置反序复现已实现、冻结并通过5080 CPU预检查，计时主体与49一致，尚未启动GPU；当前性能结论不变，等待50的新FP8可接受性。 | research/Waypoint_Freshness_Repeat_52_protocol.json；GPU未启动 |

| review50_dependency | 三个连续目标轮复核反馈缺失，49已终结、52未启动、GPU空闲 | goal服务blocked，等待本批接受性；无新增科学结果 | Waypoint_Review_50_Wait_Audit.json |

| review50_resolved_quality53 | 50四侧拒绝，52未启动即取消；53单变量三步/四步完成，750块配对输入/噪声一致，3600RGB帧核验 | 当前工作点不满足50质量；54已IPv6送ac6，新的质量结果未知 | evidence/Research_Reflection_45.txt；Waypoint_Quality_Steps_53_summary.json |

| review54_resolved | 原话归档与映射核对；普通三步/四步均因模糊拒绝 | 恢复四步不足，ROB未参与这批；下一原生质量参照只设计未执行 | evidence/Waypoint_Review_54_Verbal_01_summary.json；Research_Reflection_46.txt |

| historical_reconciliation47 | 核对GitHub36次提交、9个历史证据文件及5080原报告，重算历史关键增益 | 已恢复Lingbot+22.05%/额外峰值-91.19%、强基线间隔-28.88%；Waypoint21全5/-37.86%、confirmation08迟到下降、31维护减半等 | BEST_EVIDENCE_LEDGER.txt；evidence/Research_Historical_Metric_Recompute_47.json |

| TideKV_first_principles01 | 复用cost22、timebase11、23、24/25、37、41、51及历史账本 | 修订下一步为最小版本必要性审计；没有新增性能或质量结果 | evidence/TideKV_First_Principles_01.txt；evidence/TideKV_First_Principles_01_analysis.json |

| dependency02_last_reader55 | CPU最小版本读集合反事实与单父GPU提前释放 | 无保护读错；必要旧槽36MiB；已优化ROB显式峰值71.314→59.314MiB，输出一致，微计时无稳定加速 | evidence/TideKV_Reflection_02.txt；evidence/TideKV_Claim_Evidence_02.json |

| application_gate56 | 原始时间基准与已有完整服务预算核查 | 原生40触发固定源码断言；60平均超预算、30已测固定周期有余量；未启动P16或新GPU | evidence/TideKV_Application_Gate_56_summary.json；evidence/TideKV_Application_Gate_56_conclusion.txt |


| matrix_history57 | 三份原始CPU审计重跑，所有非时间字段与旧报告一致 | 恢复强普通基线约1.5%波前与约0.5%日志后净收益；原40FPS主机期限普通已全达标 | evidence/TideKV_Matrix_History_57_summary.json；metrics.json |
| matrix_borrowed_tail58 | 48回放/48恢复/4752实际生成块，输出/完整记录状态一致 | 私有日志−36.98%；对旧ROB+0.386–0.442%；对强普通净+0.997–1.051%，固定两场景技术重复 | evidence/Matrix_Borrowed_Tail_58_summary.json；TideKV_Reflection_04.txt |
| matrix_signal_history58 | 重核历史137分析/manifest四文件哈希 | 实际父细化残差同预算选择未胜固定后一次；保留停止决定，不重做 | evidence/Matrix_Paired_KV_Budget_Selection_Decision_01.json；TideKV_Signal_History_58_audit.json |

| consumer_query59 | 提前实际query与完整续算资格、四路径成本对照 | 完整分支+0.91–1.02ms，固定省略机会6.22–6.31ms；条件门槛约13–14%，未验证安全率/Q/完整FPS | evidence/Matrix_Consumer_Query_59_r1_summary.json；TideKV_Reflection_05.txt |

| consumer_counterfactual60_preparation | 旧快照/输入/去噪日程的CPU覆盖审查 | 确认需要完整原生前缀；提前信号不得使用尚未执行维护的KV差异；0新GPU运行 | evidence/Matrix_Consumer_Counterfactual_60_preparation.json；TideKV_Reflection_06.txt |

| consumer_value61_completed | 固定父状态、实际后继query关注度与简单控制 | 64回放与CPU审计完成；关注度偏差+28.46%，1/4组赢，停止；无Q/FPS结论 | evidence/Matrix_Consumer_Value_61_summary.json；TideKV_Reflection_07.txt |

| attention_value62 | 同父query关注度不足的数学反例、producer前缀源码切口 | CPU审查完成；0新GPU；候选尚无精确性/成本/Q结果，等待61 | evidence/TideKV_Attention_Value_62_analysis.json；TideKV_Attention_Value_62_reasoning.txt |

| producer_boundary63 | 真实父KV前缀的精确性与成本 | 新增完整路径约0.07ms，固定省略仍约6.1ms；选择价值待验证 | evidence/Matrix_Producer_Boundary_63_summary.json；TideKV_Reflection_08.txt |

| direct_change64 | 真实KV更新的采样输出变化信息筛查 | 精确兼容61，冻结分数未过门槛，停止 | evidence/Matrix_Direct_Change_64_summary.json；TideKV_Reflection_09.txt |

| application_closure65 | 旧Matrix人评到58精确输出及原生40/60资格审计 | racing旧两段接受性恢复；40延迟无稳定增益、60平均工作仍不足，不重跑 | evidence/TideKV_Application_Closure_65_summary.json；TideKV_Reflection_10.txt |

| requirements66 | H0–H8/E0–E7与交付核对 | 六新轨迹确认58列为下一项；未测呈现与已完成负信号分开 | evidence/TideKV_Requirements_66_summary.json |

| transfer67 | 两场景六新原生轨迹、冻结58四路成本确认 | 已启动，结果未产生；非实时呈现或新质量实验 | sources/Matrix_Transfer_67_protocol.json；evidence/Matrix_Transfer_67_launch.json |

| transfer67完成 | 六新输入确认与独立整数时间重算 | 净+1.027%/六轨迹全正；108回放/18恢复精确；owned日志−36.98% | evidence/Matrix_Transfer_67_summary.json；TideKV_Reflection_12.txt |

| evidence68 | 当前证据包与独立原始记录/整数时间核验 | 115文件、108运行、24对比、4图；原端点缺口明确保留 | evidence/TideKV_Evidence_68_receipt.json；TideKV_Reflection_13.txt |

| endpoint69/immediate70 | 旧实际回调覆盖与新即时发布资格 | 12回放/1164块/6恢复精确；390正常发布先于clean完成；71运行中 | evidence/Matrix_Immediate_70_summary.json；TideKV_Reflection_14.txt |

| browser71/closure72 | 实际原生60软件回调与当前系列停止裁决 | 六轮完成；纯波前+1.27%，保护无净在线加速；NARROW_GO机制主线 | evidence/Matrix_Browser_71_r1_summary.json；TideKV_Reflection_15.txt |

| related_work73 | 是石多模态缓存服务与ARCache等公开方法对照 | 自适应缓存方向重合；具体版本机制未见同一披露；无新实验 | evidence/TideKV_Related_Work_73.json |

- Contribution review74: [source and attribution review](evidence/TideKV_Contribution_Review_74.txt), [hashes and independent arithmetic](evidence/TideKV_Contribution_Review_74.json). Review only; experimental completion unchanged.

| elision75 | 派生BF16排列去重 | 精确释放1.46GiB；吞吐约−1%，容量选项 | evidence/TideKV_Elision_75_summary.json |
| replay_live76 | 有界重试未来读取集合 | 日志−58.680%；38恢复精确；强普通服务+1.291% | evidence/TideKV_Elision_76_summary.json；TideKV_Reflection_16.txt |
| immediate_live77 | 原即时RGB回调、单未发布候选 | KV私有备份归零；GPU日志−88.020%；强普通服务+1.338%；38恢复精确 | evidence/TideKV_Immediate_Live_77_summary.json；TideKV_Reflection_17.txt |

| default_comparison78 | 当前整体与默认/强普通同批配对 | 默认+1.548%，强普通+1.422%；完整服务、输出精确 | evidence/TideKV_Overall_Comparison_78.txt |

| paper_coverage79 | 62条Git历史、14历史正文、六组旧取消记录独立重算及远端哈希 | 已完成问题与负结果恢复；最终77桥接条件性；无新GPU/人评 | evidence/TideKV_Paper_Coverage_79.txt/json |

阶段80已有证据方法统一：evidence/TideKV_Method_80.txt/json；阶段81冻结协议与脚本：sources/Matrix_Transfer_81_*，尚无结果。

81启动回执 evidence/TideKV_Transfer_81_launch.json；82协议 sources/Matrix_Browser_82_protocol.json，尚无结果。

81完整桥接结果：evidence/TideKV_Transfer_81_summary.json / conclusion.txt。83测量语义复核与投稿问题表已备，尚未生成最终交付包。

82真实路径 evidence/TideKV_Browser_82_summary.json；83汇总/回执/反思 evidence/TideKV_Supplement_83_summary.json、TideKV_Supplement_83_receipt.json、TideKV_Final_Reflection_83.txt。远端包 deliverables/TideKV_Final77_Supplement_83。

| review84 | 全树结构/哈希与关键代码审查；当前别名、测量措辞、强对照与来源遗漏修复 | 无新GPU/新Q；TransKV具体契约对照，不宣称通用事务KV新颖 | evidence/TideKV_Repository_Review_84.txt；evidence/TideKV_Claim_Evidence_84.json |
| recovered_long129 | 旧4832位置/worker、24定向恢复、44丢弃候选；143文件重核 | 重复fixture旧实现正确性，不是最终77长期性能 | evidence/Matrix_Long129_analysis.json；evidence/Matrix_Long129_manifest.json |
| recovered_headroom | 旧长KV搬运9查询，普通异步隐藏H2D约83.35–84.29% | 单上下文profile；非任意ROB上界，无新性能实验 | evidence/Active_KV_Scheduling_Headroom_01_analysis.json |

| overlap85 | 具名相关工作按具体操作/保证/收益来源重核，纠正把共有构件扩大为核心重复的表述 | 原文方法对照、非全域新颖性证明；不新增GPU或Q | evidence/TideKV_Overlap_Reassessment_85.txt；evidence/TideKV_Overlap_Reassessment_85.json |

论文86：paper/TideKV_Draft_86.html、paper/TideKV_Draft_86.txt、paper/TideKV_Draft_86_source.txt；重算器sources/build_tidekv_paper_86.py；数据paper/TideKV_Paper_Tables_86.json；中文反思paper/TideKV_Mechanism_86_zh.txt；证据映射evidence/TideKV_Claim_Evidence_86.json；原P4强对照复核evidence/TideKV_P4_Same_Visibility_86_audit.json；完成摘要evidence/TideKV_Paper_86_summary.json。

论文87：[PDF](paper/submission/TideKV.pdf)、[数据及脚本说明](paper/submission/README.txt)、[图册](paper/submission/figures/TideKV_Figure_Atlas.pdf)；完成摘要evidence/TideKV_Paper_87_summary.json，FTP回执TideKV_Paper_87_delivery.json，反思TideKV_Paper_87_reflection.txt。47文件匿名包通过重建/数值哈希/版面检查；当前稿待作者实质审订，未投稿。

中文阅读88：[全文PDF](paper/chinese88/TideKV_Chinese_88.pdf)、[校核](paper/chinese88/TRANSLATION_AUDIT.json)；evidence/TideKV_Chinese_88_summary.json、delivery.json、reflection.txt。ac6双语ZIP约1.83MB；英文47文件原样保留，无新实验。

复核89：evidence/TideKV_Repository_Review_89.txt/json（发现、契约、五项问题）；TideKV_Related_Work_89.json（17项原文分项比较）；TideKV_Review_89_validation.json（全树完整性、81重算、336远端文件校验、协议勘误）；sources/audit_tidekv_numbers_89.py可无GPU重算。原实验与稿件未改。

材料90：evidence/TideKV_Materials_90_summary.json、TideKV_Materials_90_review.txt、TideKV_Materials_90_validation.json、TideKV_Materials_90_delivery.json；materials/writing90含写作导航、33项结果、19组513行精确CSV、44条质量记录、17篇对照/21引文、证据索引与离线重算。完整ZIP在ac6 FTP，所有大媒体/张量仍留5080。

贡献复核91：evidence/TideKV_Contribution_91_review.txt、summary.json、questions.json、analysis.json、backup_search.json、initial_diagnostic.json、validation.json、delivery.json。sources/audit_preservation_contracts_91.py和协议提供有限CPU可复核集合；analyze_contribution_91.py重算08/21/22/29/81。ac6补包TideKV_Contribution_Review_91.zip，不替换90。

导师汇报92：paper/advisor92/包含9页中文PDF、LaTeX、4矢量图、导出/绘图/核验脚本、固定Git来源与验证回执。evidence/TideKV_Report_92_summary.json、delivery.json；ac6文件TideKV_Research_Report_zh.pdf。没有新增科学结果。

历史重读93：evidence/TideKV_History_93_review.txt、audit.json、summary.json；78提交/33结果/1521来源/14历史版本核验，96取消运行六组与同可见性计时重算。报告不改，无新实验。

报告修订94：evidence/TideKV_Report_94_summary.json、revision.txt、delivery.json；paper/advisor92当前10页/5矢量图，数据与渲染验证通过。没有新科学测量。

- 外部对照来源核查与验证95（进行中）：`evidence/TideKV_External_95_protocol.json`、初版检查脚本失败记录及r1启动回执；没有可合并进主结果表的新性能数据。

External95 latest: evidence/TideKV_External_95_r8_heldout.json; attention_numeric/r5_numeric; calibration_protocol/r7_calibration; live_protocol; version_bank_check. Performance pending.

External95 active: evidence/TideKV_External_95_r13_launch.json; protocol live_protocol_v3; fused backend gate r12_numeric; prior layout/compaction failures preserved.

External95 completed BF16 pilot: evidence/TideKV_External_95_r13_live.json; reflection: TideKV_External_95_reflection.txt; active native6arm: r15_launch/native_protocol; thresholdfit: r14_calibration.

- [外部基线选择与实施来源](evidence/TideKV_External_95_baseline_plan.txt)：官方原生、Speculative Forcing、X-Cache 优先；WorldCache 与 ReelCache 按场景条件选择，内部消融单列。

- [运行时在线调优诊断](evidence/TideKV_External_95_r15_runtime_diagnostic.json)、[固定硬件配置资格](evidence/TideKV_External_95_r16_attention_check.json)、[X-Cache适配预审](evidence/TideKV_External_95_xcache_preflight.txt)。

- [计时作用域勘误](evidence/TideKV_External_95_runtime_scope_erratum.json)、[有限尺寸资格](evidence/TideKV_External_95_r19_qualification.json)、[六组固定计时协议](evidence/TideKV_External_95_bucketed_live_protocol.json)。

- [外部TF六组完整计时](evidence/TideKV_External_95_r20_live.json)、[分项归因与停止决定](evidence/TideKV_External_95_r20_reflection.json)、[X-Cache资格协议](evidence/TideKV_External_95_xcache_protocol.json)、[旧自细化审查](evidence/TideKV_External_95_prior_refinement_audit.json)。

- [X-Cache完整资格](evidence/TideKV_External_95_r24_xcache_qualification.json)、[门槛/空间偏差分解](evidence/TideKV_External_95_xcache_gate_breakdown.json)、[停止决定与反思](evidence/TideKV_External_95_xcache_reflection.json)、[新鲜历史算子剖析协议](evidence/TideKV_External_95_profile_protocol.json)。

- [剖析脚本勘误](evidence/TideKV_External_95_r25_harness_audit.json)、[R26修正启动](evidence/TideKV_External_95_r26_launch.json)、[搬运候选与边界](evidence/TideKV_External_95_copy_opportunity.json)。

- [V搬运算子实测](evidence/TideKV_External_95_r27_ring_value.json)、[完整模型资格启动](evidence/TideKV_External_95_r28_launch.json)、[范围与反思](evidence/TideKV_External_95_ring_reflection.json)、[后续四组协议](evidence/TideKV_External_95_ring_live_protocol.json)。

- [完整模型初次接入失败](evidence/TideKV_External_95_r28_failure.json)、[编译接口资格](evidence/TideKV_External_95_r29_compiled_qualification.json)、[修正模型运行](evidence/TideKV_External_95_r30_launch.json)。

- [完整模型配对失败与停止](evidence/TideKV_External_95_r30_failure.json)、[首块定位启动](evidence/TideKV_External_95_r32_launch.json)、[CTA资源约束审计](evidence/TideKV_External_95_resource_packing.json)。

- [首块逐层诊断](evidence/TideKV_External_95_r32_first_chunk.json)、[定位反思](evidence/TideKV_External_95_r32_reflection.json)、[编译前缀定位](evidence/TideKV_External_95_r33_launch.json)。

- [已编译中间量定位](evidence/TideKV_External_95_r33_math_prefix.json)、[源代码与形状提示审计](evidence/TideKV_External_95_r33_cause.json)、[相同实际形状重新编译](evidence/TideKV_External_95_r34_launch.json)。

- [重置前端图结果](evidence/TideKV_External_95_r34_math_reset.json)、[反思](evidence/TideKV_External_95_r34_reflection.json)、[禁用旧FX图复用诊断](evidence/TideKV_External_95_r35_launch.json)。

- [新编译结果](evidence/TideKV_External_95_r35_fresh_compile.json)、[反思](evidence/TideKV_External_95_r35_reflection.json)、[实际参数诊断](evidence/TideKV_External_95_r36_launch.json)、[鲜维护重试CPU条件](evidence/TideKV_External_95_fresh_retry_CPU.json)、[后续机制设计](evidence/TideKV_External_95_fresh_retry_design.json)。

- [实际参数诊断结果](evidence/TideKV_External_95_r36_kernel_args.json)、[反思与未启动单核对照](evidence/TideKV_External_95_r36_reflection.json)、[共享配置干预](evidence/TideKV_External_95_r38_launch.json)。

- [共享配置接口失败](evidence/TideKV_External_95_r38_failure.json)、[修复后结果](evidence/TideKV_External_95_r39_shared_reductions.json)、[反思与停止条件](evidence/TideKV_External_95_r39_reflection.json)、[辅助状态CPU恢复](evidence/TideKV_External_95_fresh_state_CPU.json)、[鲜维护恢复协议](evidence/TideKV_External_95_fresh_retry_protocol.json)、[真实模型资格启动](evidence/TideKV_External_95_r40_launch.json)。

- [优化单帧undo CPU对照](evidence/TideKV_External_95_fresh_controls_CPU.json)、[真实模型首次重试失败](evidence/TideKV_External_95_r40_failure.json)、[反思](evidence/TideKV_External_95_r40_reflection.json)、[原生位置重试CPU](evidence/TideKV_External_95_retry_position_CPU.json)、[三臂GPU启动](evidence/TideKV_External_95_r41_launch.json)、[有限性能设计，未启动](evidence/TideKV_External_95_fresh_performance_design.json)。

- [鲜维护完整模型资格](evidence/TideKV_External_95_r41_qualification.json)、[反思与保护存储重算](evidence/TideKV_External_95_r41_reflection.json)、[有限真实输入启动](evidence/TideKV_External_95_r42_launch.json)、[冻结协议](evidence/TideKV_External_95_fresh_performance_design.json)、[计量手算检查](evidence/TideKV_External_95_fresh_metrics_checks.json)。

- [六组真实输入完整重算](evidence/TideKV_External_95_r42_live.json)、[分项成本](evidence/TideKV_External_95_r42_components.json)、[完成及资格回执](evidence/TideKV_External_95_r42_receipt.json)、[结果反思](evidence/TideKV_External_95_r42_reflection.json)。原始状态、视频留5080。

- [全部实际取消逻辑轨迹](evidence/TideKV_External_95_r42_cancel_traces.json)、[固定工作量协议](evidence/TideKV_External_95_fresh_replay_design.json)、[启动回执](evidence/TideKV_External_95_r43_launch.json)、[回放计量手算及破坏检查](evidence/TideKV_External_95_replay_metrics_checks.json)。R43是离线成本归因，不是新在线响应结果。

- [在线结构匹配前缀审计](evidence/TideKV_External_95_r42_prefix_audit.json)、[回放源轨迹差异](evidence/TideKV_External_95_r43_failure.json)、[反思与一次对齐修复](evidence/TideKV_External_95_r43_reflection.json)、[对齐协议](evidence/TideKV_External_95_fresh_replay_aligned_design.json)、[R44启动](evidence/TideKV_External_95_r44_launch.json)、[原始未保护前缀也不一致](evidence/TideKV_External_95_r44_failure.json)。支线已关闭。

- [共同提前发布与期限取消协议](evidence/TideKV_External_95_deadline_live_design.json)、[CPU期限/发布边界检查](evidence/TideKV_External_95_deadline_policy_CPU.json)、[六组在线启动回执](evidence/TideKV_External_95_r45_launch.json)。新非周期输入与新共同端点，不能跨R42拼接速度比。

- [期限取消六组完整结果](evidence/TideKV_External_95_r45_live.json)、[成本分项](evidence/TideKV_External_95_r45_components.json)、[计时/恢复资格回执](evidence/TideKV_External_95_r45_receipt.json)、[每次响应与决策审计](evidence/TideKV_External_95_r45_deadline_outcomes.json)、[反思与机制归因](evidence/TideKV_External_95_r45_reflection.json)。同期限强普通+2.562%FPS/5→0迟到；对外部TF−4.269%FPS/16→0迟到。

External95 R54：evidence/TideKV_External_95_r54_capacity.json及analysis/reflection/visual；远端runs/external_baseline95_r54_capacity。20次运行、15正式窗口，真实RGB留5080。来源重算脚本sources/analyze_chunk_capacity_95.py，CPU抽帧脚本render_chunk_capacity_screen_95.py。

External95 R56：evidence/TideKV_External_95_r56_shared_pair.json、analysis/reflection；原始status仍failed，记录保留收尾KeyError，六个核心计时有效。R57：r57_protocol/launch，sources/lingbot_merged_pipeline_95.py和probe_merged_pipeline_95.py。

External95 R57：r57_merged_pipeline/analysis/visual/reflection；4×253RGB、延期串行全状态精确，抽帧为诊断。Merged recovery：merged_retry_CPU、r58_protocol/launch，sources/lingbot_merged_retry_95.py/check_merged_retry_95.py/probe_merged_retry_95.py。

External95 R58：r58_merged_retry/analysis/reflection，12NaN拒绝/6接受精确；R59：shared_cost_design、r59_protocol/launch，probe_merged_cost_95.py/analyze_merged_cost_95.py。终端排空与连续发布窗口分别记账。

External95 R59完成：r59_merged_cost/analysis/components/receipt/analyzer_checks/reflection；公共执行、正常/单次取消、全段/稳态分别报告。R60：r60_protocol/launch/CPU，sources/probe_paper_window_95.py；只验证发布历史24配置。

External95 R60：r60_paper_window/analysis/visual/receipt/reflection；24history三组各253帧，TF后段全四步、prefix1后段模糊。R61：published_history_retry_CPU、r61_protocol/launch；sources/prepare_published_history_95.py与probe_published_history_retry_95.py。六组成本源码已准备未启动。
