# NeMo AutoModel 接入与交叉检查

本页是[三天主任务书](../../OpenCode_DFlash2_selector_72h.md)的组成部分。只在内部独立工作区实施。先读取内部工程说明，用内部实际安装包的位置、入口脚本、提交、工作树补丁和运行时类名核对下表，保存源码快照与最小 diff。不要改共享环境、覆盖上游分支或升级依赖。公共参考实现只用合成张量自测。它没有替你接入生产模型、分布式保存或 SGLang。

## 1. 必查路径

源码对照过 NeMo AutoModel 提交 `a5f1fb2cc` 与 `2b380f910` 的相关部分。两份源码的 recipe 入口相同，Draft 生成时的缓存回滚细节有版本差异。内部已经修改过 D-PACE、anchor、尾窗与 DDP 同步，保留这些改动，优先使用上次训练实际生效的版本。核实 Python 导入路径，不能只检查 checkout。

|相对 `nemo_automodel/` 的文件|需要确认和改动的地方|
|---|---|
|`recipes/speculative_decoding/train_dflash2.py`|`TrainDFlash2Recipe` 继承 `TrainDFlashRecipe`。在子类的 `_build_dflash_config` 和 `_build_trainer_module` 传入历史范围、训练开关和权重。保留冻结 Target embedding、lm_head、层号和卷积。|
|`recipes/speculative_decoding/train_dflash.py`|`setup` 内 Draft 构造后，在 compile、activation checkpoint、DDP、TP 广播及优化器捕捉参数之前，完成新结构注册、初始化和冻结。保留正确顺序。检查 `_validate_cached_inputs`、`_prepare_target_batch`、`run_train_validation_loop`、`_save_extra_state`、`_load_extra_state`。|
|`components/speculative/dflash/dflash2_core.py`|`DFlash2TrainerModule.forward` 已有正确的 pred_hidden、pred_logits、pred_mask、target_ids 和 base_token_nll。增加只读导出钩子。J 组仅替换 selector 计分/归约。|
|`components/speculative/dflash/draft_qwen3_dflash2.py`|`CandidateSelector.pair_scores` 是并行训练路径，`walk` 是自回归选路路径。扩展两者，增加配置往返和严格权重检查。|
|`components/speculative/dflash/core.py`、`components/loss/dllm_loss.py`|复用有效 anchor、文档边界和 D-PACE，不改全局损失。验证 `forward_with_token_nll`、`position_weights`、`weighted_mean` 和 `_mean_denominator`。|
|`recipes/speculative_decoding/_spec_recipe_base.py`|`_setup_training_state` 据 epoch 与 loader 长度建调度器。显式接入成功步数上限和冻结的 LR 曲线。检查 `_maybe_save_step_checkpoint`、`save_checkpoint`、`load_checkpoint`、保留策略和异步完成。|
|实际服务加载器和 selector 算子|查内部 SGLang 的自有实现、模型导出脚本、融合算子、图分支和 fallback。AutoModel 的 walk 改动不保证服务生效。|

**推荐最小改法**。生成独立模块或内部隔离 worktree，S 阶段在 NeMo 原 forward 上导出，使用只读缓存单训 selector，可采用独立单卡 runner。J 阶段回到原 NeMo 在线 recipe，在本实验子类做局部适配。共用同一组打分、标签与损失测试。不替换通用 Checkpointer、Target 或其他模型的算子。

在 **原训练环境** 进入参考目录，运行 `python3 -B check_native.py`。它导入安装版本的 CandidateSelector 和 DFlashDecayLoss，打印生效文件路径，用 12 组合成 FP32 张量对照教师打分、greedy 选路、D-PACE 权重归约、三个参数梯度和缓存/在线损失。若模块接口不同，保留原输出并在内部副本适配；不得以 mock 代替生效版本，也不得跳过真实模型检查。

## 2. 缓存与权重

1. 这里核对到的 `_validate_cached_inputs` 在 `type(self) is not TrainDFlashRecipe` 时拒绝离线缓存；原生 `CachedDFlashRow` 保存的是序列 token、loss mask 和 **Target** 多层特征。不要把本任务的 **Draft** Top16 缓存路径直接配置到 `train_cache_path`，也不要删除原有类型校验。新设导出器和独立缓存 reader。训练数据已有 Target 自然 EOS trace 时先核实签名，避免重复生成。
2. S0/J0/J1 首启是加载 A-e3 的裸 Draft 参数，初始化新的 optimizer、schedule、步数和 RNG。核实内部已有 warm-start hook 是否真的执行，设置了字段仍需比较加载后的张量。`restore_from` 是**本组继续训练**。未显式指定时基类可能自动扫描 checkpoint_dir，首次运行必须使用空的专属目录，恢复必须传入已核验的确定路径，加载失败不能退回随机初始化。
3. 确认原始 selector 三个键 `predecessor_codebook`、`successor_codebook`、`hidden_projection.weight`。用旧结构严格加载后再扩展。只允许预声明的新增参数，禁止笼统 `strict=False`。S0 全量参数哈希相等，S1/S2 同样初始参数，S3/S4 的额外矩阵全零。先构造匹配结构，再严格加载续跑的完整状态。检查不同 rank 的参数键、顺序和指纹。任何新分支都不能在建立优化器后才挂上。
4. 在 `_selector_scores` 第一次 topk 时保留真实 unary 和 candidate_ids，不重排并列。传入的 target_ids 形状 [B,M,8]，位置零使用输入流 anchor。pred_mask 与 base_token_nll 是 [B,M,7]。调用 [nemo_bridge.cache_rows](nemo_bridge.py) 前确认 label_ids 和 input_ids 的对应关系。导出必须 detach，联合训练严禁走缓存或 detach pred_hidden/unary。所有分片绑定样本及 anchor 清单、mask、输入、模板及权重指纹。完整键及 dropped/padded 计数另存，不能用 flatten 顺序反推请求。
5. S 的优化器只收 candidate_selector 的可训练参数（S8 另加辅助头）。单卡每次更新按 32 通算，微批可调且实际有效通数一致。读缓存复现整通的 anchor 与原分母。J 的优化器收全量 Draft，Target 继续冻结。检查梯度存在、梯度有限、参数是否改变、冻结哈希、optimizer state 键和 shape。梯度累积最后一个不满窗口用实际微批数重标；DDP 最后微批跳过时保留未同步梯度的归约，TP 副本同步不能多算或漏算。对照无有效 anchor、空候选、单 rank 无效、尾批与最后一步保存。禁止 rank 单边跳过 collective。

## 3. 接入示意

以下字段分两类。`recipe_args` 是本次核对到的原路径，`selector_experiment` 是内部适配器要实现和校验的新增字段。保留上次已验证的完整 YAML，按内部 schema 合并，不能把本片段作为独立配置直接运行。

```yaml
recipe_args:
  block_size: 8
  num_anchors: 512
  selector_top_k: 16
  selector_rank: 256
  loss_type: dpace
  dpace_alpha: 0.5
  selector_loss_weight: 1.0
  ckpt_every_steps: 25
  save_checkpoint_every_epoch: true
selector_experiment:
  history: two
  rho: 0.5
  gamma: 7.0
  beta: 0.0
  seed: 72
  resume_policy: verified_explicit_only
```

```python
# 示意一：仅首启且 S0 已加载。恢复时需先按保存的 history 建结构。
draft.candidate_selector = extend(draft.candidate_selector, history="two")
# 示意二：_selector_scores 已返回 scores、target_index 和 has_target。
selector_loss, selector_loss_denominator = selector_term(
    loss_fn, scores, target_index, has_target, pred_mask, base_token_nll,
    num_anchors=self.num_anchors, rho=rho, gamma=7.0,
)
loss = loss_out.total_loss + self.selector_loss_weight * selector_loss
```

[GreedySelector](nemo_bridge.py) 保持原 pair_scores/greedy walk 参数接口；[PathSelector](selector.py) 是扁平张量研究接口，二者 walk 返回值不同。不要重复叠加旧 selector 项。训练用的 predecessor_ids 已经是 [anchor,y1,…,y6]，不能再右移。前驱嵌入每个 block 重置。首拒以前，包括首拒这一步，前驱与走真实分支时相同。之后的教师前驱只能参与平滑监督。不得用 y 或首拒标记影响实际 greedy 选路。参考实现使用 Python 循环方便审计。生产训练可向量化，但不能用参考循环时间推算吞吐。

## 4. 恢复适配

- 本版本的专用循环读取 `recipe_args.ckpt_every_steps`、`save_checkpoint_every_epoch` 和 `checkpoint.restore_from`。确认内部代码实际读取的键。通用 recipe 的 `step_scheduler.checkpoint_interval`、`step_scheduler.val_check_interval`、`validation_dataset`、`restore_from.path` 只有内部入口确实消费时才生效。用日志和一次真实保存、重载验证。
- 核对到的基类会保存 Draft、optimizer、scheduler 及 RNG，`dflash_meta.pt` 包含 global_step、epoch、block_size、mask_token_id、target_layer_ids。并未在该循环看到恢复 epoch 内下一微批的逻辑。`set_epoch` 后直接 enumerate 会重读。基类对缺 RNG 或不兼容配置可能仅警告。本实验在加载前强校验，失败返回上一个完整版本。核对真实 sampler 是否已持久化，禁止重复跳过。
- 在 optimizer、scheduler、global_step、zero_grad 都完成后、常规更新及尾窗两个位置保存事务。记录每 rank 消费的 **原始** batch_idx+1，包含已跳过微批。`resume_batches` 示范从冻结的 rank-local 计划切片；真实 sampler 在取样前设置 cursor，恢复后的 batch_idx 仍取原绝对索引，epoch 总长度保持原值，最后一批判定、梯度同步、flush 和 LR 上限不变。若最后微批已处理，保存待评测、已评测、已换 epoch 三种阶段，不能再做一次尾窗更新。
- 在重建模型、优化器、迭代器后，首次随机 anchor 采样之前恢复训练 RNG。DataLoader 另用专属可恢复 generator，worker 有随机变换则按稳定键派生或保存状态；首轮优先 num_workers=0 做等价性测试。携带 Python、NumPy、torch CPU/CUDA、各 sampler 和自定义 generator。显式检查每 rank 文件与拓扑，不能根据 step × GBS 推算 cursor。
- 为新超参、step cap、LR 原总步数和 batch plan 另设强校验元数据。保留原生 save_model/save_optimizer/RNG 机制。训练状态与附加游标同代提交，必须等异步保存和 lifecycle 完结、全 rank 成功再封存。可禁用异步后做首次验证。只保存 consolidated safetensors 不能断点续训。可选 VH 若挂在 draft 之外，必须另行持久化头、优化器映射，并验证 DDP/导出，不能假定基类覆盖。S8 限单卡探索，无需把 VH 导入服务。
- 必跑 [断电演练](RECOVERY.md)，以及内部现有 DFlash2 core、recipe、D-PACE 分布式测试和新增回归。记录运行路径、依赖、用例数、未跑原因。参考脚本通过只代表核心算术和接口可用。
