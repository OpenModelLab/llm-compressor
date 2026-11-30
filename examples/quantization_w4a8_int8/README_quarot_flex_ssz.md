# GLM53 QuaRot + FlexSmooth + SSZ W4A8

完整入口：`glm53_flash_w4a8c8_quarot_flex_ssz_example.py`。example 仅配置路径、加载模型和校准数据、声明 recipe、调用量化、保存。模型校准图、MTP、拓扑适配和严格 observer 已接入框架，复用已有 oneshot、Hadamard、FlexSmooth 搜索、observer 生命周期和 CT 保存，不依赖其他量化框架。模块位置见 [README](README.md)。

执行顺序为 QuaRot → FlexSmooth → 三组权重量化，共三次原生 oneshot：

1. 离线 QuaRot，seed=1234，FP32 构造和 dense 应用；无在线 down_proj 旋转。
2. norm-linear FlexSmooth，alpha/beta 各 21 个候选，完整激活张量搜索。
3. 单个 QuantizationModifier 声明三组：dense MLP 为 W8A8 MinMax；routed experts 为 W4A8 SSZ（step 默认 50，CT pack-quantized）；shared experts 为 W8A8 MinMax。三组均为 per-channel 对称权重、per-token 动态 INT8 激活。

三组静态权重量化分别从各层权重求 scale，没有前向激活校准或跨组参数更新，可以共用一次 datafree 生命周期。QuaRot、FlexSmooth 仍先后独立执行，避免量化 observer 提前干预平滑统计。合并改变的是调用次数，保留三组量化范围、位宽、严格 observer 和存储格式。

严格 observer 为 `glm53_strict_minmax`、`glm53_strict_ssz`。INT8 对称端点使用 /127；SSZ 的乘积与最小二乘归约保留权重存储 dtype，重建后以 FP32 评估误差，不擅自改成全 FP32 搜索。保留零行的正 scale，拒绝非有限输入。

FlexSmooth 的逐层统计使用 `propagate_error=False`：保留采集时的层输出给下一层，
平滑写回后不重放该层更新统计轨迹，避免 BF16 舍入
导致后续层统计与预定流程不同；这不关闭平滑，也不改变预处理先于权重量化的顺序。

量化范围为 backbone 与单层 MTP 的 MLP，attention、router、indexer、视觉主体、mHC、eh_proj 不量化。为保持 hidden basis 一致，视觉 merger 最后投影、router、mHC、attention 的相关浮点权重仍参与必要旋转与补偿。所有 norm 消费者必须共同处理，裸 Parameter 不改成 Linear 键名。

MTP 保持源层号，支持一个 next-token predictor：无 HC 的 DSA + MoE；enorm/hnorm 按拼接次序折叠到 eh_proj，两段输入右旋、输出左旋，独立 embedding/head 完成相应补偿。MTP 专家也参加 SSZ/MinMax 和 CT 范围审计；缺失主体权重直接报错。源模型包含 MTP 时始终保留。单进程量化与推理 TP 策略独立。

校准使用专用图：固定零索引的稀疏注意力、简化 KDA 前向（执行 forget/beta 投影但不参与其注意力输出）、仅计算路由命中专家、逐层保留平滑前输出。MTP 输入由主干多流均值、最终 norm/head 预测、删除第一个零并左移 token、预测值补尾、enorm/hnorm/eh_proj 构造。图文模式先用原生视觉编码器和 placeholder 检查/替换构造主干 embedding；图像条件隐藏状态进入 MTP，MTP 的另一半输入继续使用移位 token 的独立 embedding/enorm，不重复执行视觉塔。该图只在校准上下文存在，成功或异常均恢复所有 forward 与 offload 元数据。推理仍使用真实 KDA/Indexer，不保存校准用的简化算子。

校准 MLP 去掉 HF 的 clamp，使用 FP32 SiLU/乘积/down projection 后转回输入 dtype；仅临时提升 down 权重参与运算，不改持久权重。已核查参考 Python 路径：加载 BF16 权重，却将 FP32 乘积直接传入 Linear；校准调用链无显式 autocast 或权重提升。原始定义在 CPU BF16 下报 dtype 不匹配。本示例的 down 权重提升是明确的兼容处理，不是已核实的原路径转换。不能把 CPU FP32 对照当作完整 BF16 图逐位等价，也不据此擅自把乘积截回 BF16 或全局开启 autocast。

## 执行

直接修改 example 顶部变量，不再解析命令行参数。默认是 256 条图文校准；原 48 条文本对照可改为：

```python
MODEL_ID = "/mnt/share/models/GLM-5.3-Flash-BF16"
SAVE_DIR = "/mnt/share/models/GLM53-CT-QuaRot-Flex-SSZ-reference-mtp-v3"
OFFLOAD_DIR = None  # 使用 SAVE_DIR + "-offload"
CALIBRATION_FILE = "/mnt/share/datasets/mix_calib.jsonl"
CALIBRATION_FORMAT = "raw"
NUM_CALIBRATION_SAMPLES = 48
MAX_SEQ_LENGTH = 4096
STEP = 50
DEVICE = "npu:0"
```

```bash
cd /vllm-workspace/llm-compressor
ASCEND_RT_VISIBLE_DEVICES=0 python examples/quantization_w4a8_int8/glm53_flash_w4a8c8_quarot_flex_ssz_example.py
```

输入为 JSON 字符串列表、每行一个 JSON 字符串，或含 `inputs_pretokenized` 字段的 JSONL；逐条直接 tokenize，保留文件顺序，不加 chat template。不静默截断超长样本。对标时使用原始48条文本，样本范围或文本变更须作为独立实验记录。不要使用正式评测题校准。

以上为原48条文本的同输入对照。256图文校准已支持单层 MTP，算法链保持不变，属于数据扩展，不能称同输入对标。图文校准显式使用
`CALIBRATION_FORMAT="messages"`、`NUM_CALIBRATION_SAMPLES=256`，输入为已有的
messages JSONL，图片路径相对 JSONL 所在目录。由当前入口直接完成 processor
输入构造，每个样本都须包含真实图片，不接受纯文本与图文混合前向分支。
通过 AutoProcessor chat template 生成完整图文 tensor，不丢弃像素或图像 grid。

每个样本在实际校准加载时检查图片输入及展开后的长度，不再提前重复遍历校准集。
DataLoader 由原生 `format_calibration_data` 创建，不再维护自定义 Dataset 类。
自定义 collator 仅负责按需 tokenize/处理图片与检查输入；标准 `SequentialSampler`
保留已选样本顺序，避免原生默认长度排序改变 raw 顺序或 seed=42 图文顺序。
图文张量不提前缓存，也不增加额外 batch 维度。
图像展开后超长直接报错，不切断图片 token；不计算输入哈希。
messages 模式使用 seed=42 的确定性排序；这是
独立于原 raw 文本的校准实验，算法配方不变。

运行脚本直接执行量化，不提供预览或仅检查模式。源、输出、offload 目录须相互独立，后两者使用新目录，由使用者配置，脚本不再校验这些参数。需要同步本次配套的 llm-compressor 框架模块并安装，不能仅复制 example 到旧版本；compressed-tensors 和 Transformers 要求不变。

配方直接在 example 中声明：`config_groups` 逐项列出 dense/routed/shared 三组正则、位宽、激活格式和 observer；共用的 W8/A8 参数采用独立字典副本，避免组间共享可变配置。`recipe` 是含 QuaRot、FlexSmooth、统一量化器的普通字典，没有配方生成函数、专用 recipe 类或 per-family 执行循环。保存使用 `model.save_pretrained(..., save_compressed=True)`，随后调用导出适配器保留三组 CT 元数据和推理端匹配规则。

数据读取位于通用 `datasets/calibration.py`，严格权重量化 observer 位于 `modifiers/quantization/ssz/observer.py`。GLM 专用模块仅承担真实的模型行为：MTP 参数注册与加载收尾、临时校准前向、旋转/平滑拓扑及 CT 命名空间检查。正则只能选择层，不能完成 norm 折叠、共享消费者补偿、MTP 输入构造或改变校准前向；当前通用 QuaRot/FlexSmooth 尚不能直接覆盖这些行为，因此保留相应适配，不用名称替换冒充实现等价。

拓扑与裸参数访问集中在 `modeling/glm5_next/transforms.py`。两个 modifier 的生命周期分别位于 `modifiers/transform/quarot/glm5_next.py` 和 `modifiers/transform/flex_smooth/glm5_next.py`，由原生 modifier 工厂发现；算法目录顶层不再放混合模型模块。此调整仅改变代码位置，保留 modifier 名称、recipe 内容、数值计算与导出契约。

GLM 专用的 CT 导出元数据、MLP/MTP 范围及 checkpoint 校验集中在 `modeling/glm5_next/export.py`，与模型适配放在一起。通用 Transformers 压缩目录不再包含该模型专用文件；example 继续调用原生保存，再进行相同的导出收尾和检查。

FlexSmooth 始终执行严格 full-tensor 搜索，不提供分块选项。相对旧分块实现，峰值内存可能增加；OOM 不会自动改为近似搜索或丢弃 token。所有设备统一使用原生 `load_context` 加载和转换 MoE。

## 保存与验收

- 使用框架默认进度输出；不生成详细校准报告、输入/源码哈希、旋转矩阵或平滑尺度诊断文件，不缓存逐层搜索诊断数据。
- 离线变换已折叠进正常权重和 norm gain。导出直接写入本次配方的 dense/routed/shared 三组配置及 HF、推理端命名空间，随后只读检查实际 tensor、scale、量化配置和投影范围；不再推断或修复任意旧产物，也不生成配置备份。KV 由服务动态量化，保留 `--kv-cache-dtype int8` 及相应 indexer INT8 配置。
- sampling 保存 guard 在 top_p/temperature 非 None 且 do_sample=false 时设 true，保留原值，也覆盖中性默认值。评测请求必须显式指定采样设置。
- 输出 config.architectures 恢复为标准 `Glm5NextForConditionalGeneration`，不要求推理端导入本示例模型类；MTP 位于 `model.language_model.layers.<num_hidden_layers>`，没有重复 `mtp.*` 权重子树。
- 有 MTP 时，真实 checkpoint 包含 `rot.weight = Qᵀ diag(原最终norm gamma) Q`，config 的 `is_rot_used=true` 供后端在 MTP hnorm 前应用；这是实际模型权重，继续保留。

本地验证覆盖文本/图像浮点 logits、保存重载、真实 sequential 校准、完整示例执行、FP32/BF16 权重经 oneshot/CT 导出后 scale/整数码逐值检查。真实全模型 NPU、稀疏检索、SFA 吸收、动态 C8、TP/EP、graph 与任务精度仍须目标机器验收，不能仅从 shape 推断通过。

此前结构迁移的数学基线为 `15bbe60b411a92ba39fd224851d153d42492f35f` 的同名 example。本次简化基于 `00dd6ec48`，只改配方声明和权重量化调用的组织；旋转空间、校准前向、full-tensor 搜索、存储 dtype 的 SSZ 拟合、量化范围和预处理顺序不变。图文 256 条仍是数据扩展；上述 BF16 down projection 边界说明继续适用。

本次 GLM 回归为 34 项通过、5 项因缺少 torchvision 跳过。其中 5 组对照覆盖 FP32/BF16、MTP 开关，以及没有 dense MLP 的模型：从相同的预处理后权重出发，比较三次独立量化与一次统一量化，全部保存张量的键、dtype、数值及完整 quantization_config 均一致。独立的配方配置比对也确认三组正则、层号范围、observer 与格式不变。本次没有修改框架算法源码。此前独立对比 24 组权重求解设置的结论继续适用；全模型 NPU 耗时与任务精度仍需目标环境验收。
