# EHR-State Code Style Guide

本文档规定本项目后续新增代码和重构代码必须遵循的统一风格。适用范围包括：

- 数据预处理；
- Dataset、Sampler 和 Collator；
- 模型架构；
- 训练与评估；
- 运行用 Bash 脚本。

文档中的“必须”表示强制要求，“应该”表示除非有明确理由否则应遵守，“可以”表示按需使用。

## 1. 设计目标

代码必须满足以下目标：

1. **可读**：数据流、张量流、配置来源和副作用必须清楚。
2. **可移植**：其他人下载项目后，只需安装依赖并提供自己的配置或命令行参数即可运行。
3. **可复现**：运行配置、随机种子、输入版本、代码版本和输出位置能够追溯。
4. **可验证**：核心逻辑可以使用小型合成数据和临时命令独立验证。
5. **可恢复**：耗时的预处理、训练和评估任务中断后可以安全继续。
6. **简单**：优先使用小型函数、明确的数据结构和标准库，不为单一场景创建复杂框架。

项目的主要数据流为：

```text
原始数据 -> 预处理产物 -> Dataset/Collator -> Model -> Trainer -> Checkpoint/Results
```

各层只能依赖前一层公开的数据契约，不能依赖其内部实现。

## 2. 仓库结构

目标目录结构如下：

```text
pyproject.toml
README.md
codestyle.md

ehr_state/
  preprocessing/
  datasets/
  models/
  training/
  utils/

configs/
scripts/
```

规则：

- 可导入的项目代码统一放在 `ehr_state/` 主包下，不再增加 `src/` 层。
- 目录按真实职责创建，不提前搭建空目录。只有同一职责已有多个模块时才建立子目录；简单功能优先使用单个文件。
- 不同数据集的实现可以放在 `ehr_state/preprocessing/` 和 `ehr_state/datasets/` 下；只有单个数据集的代码确实较多时，才为其建立独立子目录。
- `scripts/` 只保存薄启动脚本，不能包含数据处理或模型业务逻辑。
- `configs/` 初始保持扁平；配置较多后再按预处理、训练或评估分组。
- Python 包、模块和目录统一使用小写 `snake_case`，例如 `renji/`，不使用 `Renji/`。
- 不使用 `1_merge.py`、`2_train.py` 这类编号文件名。使用 `build_timeline.py`、`train_classifier.py` 等表达职责的名称。
- 只读映射资源与负责读取它们的模块放在一起，运行生成的缓存和输出始终放在仓库代码目录之外。

迁移期间可以保留旧入口作为兼容包装，但包装只能调用新实现，并应标明弃用计划。

## 3. 可移植性与配置

### 3.1 路径

提交到仓库的代码和配置中禁止硬编码特定机器的绝对路径，例如：

```text
/data/...
/root/...
/home/<user>/...
```

所有数据、缓存、模型权重和输出路径必须来自以下显式来源：

1. 命令行参数；
2. 用户指定的配置文件；
3. 仓库内与机器无关的相对默认值。

命令行参数优先于配置文件。程序必须保存合并后的最终配置，以便复现实验。

相对路径必须相对于配置文件所在目录解析，而不是相对于调用命令时的当前目录解析。仓库内资源应使用 `importlib.resources` 定位，不应通过修改 `sys.path` 或猜测项目根目录定位。

原始数据路径通常没有可靠的通用默认值。缺少必需路径时，应立即给出包含参数名称的错误：

```text
Missing required setting `data.raw_dir`. Set it in the config file or pass --raw-dir.
```

### 3.2 配置内容

配置文件使用 YAML，键名统一使用 `snake_case`。配置只描述参数，不嵌入 Python 表达式、Shell 命令或业务规则。

推荐结构：

```yaml
data:
  raw_dir: null
  processed_dir: outputs/processed

runtime:
  num_workers: 8
  seed: 42

output:
  run_dir: outputs/runs/example
  overwrite: false
```

必须遵循以下规则：

- 训练、评估和预处理共享的参数只能有一个定义来源。
- 布尔值使用 YAML 的 `true` 和 `false`，不能使用字符串形式。
- 有限选项必须在加载配置时验证。
- 路径、设备数量、worker 数量和 batch size 不能假设与开发机器一致。
- 本地配置放入被 Git 忽略的目录，例如 `configs/local/`。
- 仓库提供可运行的示例配置，但不得提交凭据、私有地址或个人目录。
- 环境变量只用于分布式运行、凭据等运行环境信息；普通实验参数应进入配置文件。

### 3.3 Python 包和入口

项目应支持标准安装：

```bash
python -m pip install -e .
```

运行入口统一使用模块形式：

```bash
python -m ehr_state.preprocessing.mimic_iv.build_timeline --config CONFIG_PATH
python -m ehr_state.training.pretrain --config CONFIG_PATH
```

禁止通过以下方式解决导入问题：

```python
sys.path.append(...)
sys.path.insert(...)
```

## 4. Python 通用风格

### 4.1 格式化和静态检查

项目以 Python 3.12 为目标版本，并通过根目录的 `pyproject.toml` 统一工具配置：

- 使用 `ruff format` 格式化；
- 行宽为 100；
- 使用双引号；
- 使用 `ruff check` 检查 import、未使用代码、常见错误和现代 Python 写法；
- 禁止 `from module import *`。

所有 Python 代码必须通过：

```bash
ruff format --check .
ruff check .
```

### 4.2 命名

- 模块、函数、局部变量：`snake_case`；
- 类和数据类：`PascalCase`；
- 常量：`UPPER_SNAKE_CASE`；
- 内部实现：单下划线前缀，例如 `_load_manifest()`；
- 命令行参数：`--kebab-case`，解析后映射为 Python 的 `snake_case`；
- 稳定的任务 ID 和事件类型：小写 `snake_case`；
- 不使用含义模糊的名称，如 `data1`、`tmp2`、`do_process()`、`final_final_path`。

领域缩写只有在项目中含义稳定时才可使用。变量名应体现单位或时间语义，例如 `elapsed_hours`、`cutoff_time`、`value_mg`。

### 4.3 Import

Import 分为三组，并由 Ruff 排序：

1. Python 标准库；
2. 第三方库；
3. `ehr_state` 内部模块。

运行任务、打开文件和加载模型不能发生在模块 import 阶段。

### 4.4 类型标注

公共函数、配置对象、返回结构和模型 `forward()` 必须有类型标注。内部短小函数也应该尽量标注。

使用现代 Python 写法：

```python
def load_ids(path: Path, limit: int | None = None) -> list[str]: ...
```

优先使用 `dataclass`、`TypedDict`、`NamedTuple` 或明确的字典协议表达数据结构。跨模块传递的重要对象不能依赖未说明的任意字典键。

### 4.5 函数和类

- 一个函数只负责一个可描述的步骤。
- I/O、转换、验证和统计应该分开。
- 多个布尔参数应设为仅限关键字参数，或改用枚举/配置对象。
- 只使用一次且没有独立概念的逻辑不应抽象成通用框架。
- 不创建只有一个实现的抽象基类。
- 避免隐藏的全局可变状态。
- 不在 Dataset 构造函数中调用 `random.seed()` 修改全局随机状态。

推荐入口形式：

```python
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args)
    run(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

### 4.6 注释和文档字符串

- 注释说明“为什么”，不重复代码已经表达的“做什么”。
- 公共 API、非直观算法和带有临床时间语义的逻辑必须写文档字符串。
- 模型文档字符串必须说明输入形状、dtype、mask 语义和输出形状。
- 数据时间字段必须说明其代表发生时间、记录时间还是可用时间。
- 不保留被注释掉的大段旧代码，历史应交给 Git 管理。

### 4.7 异常处理

禁止静默吞掉错误：

```python
try:
    ...
except Exception:
    pass
```

必须捕获具体异常，并补充足够的上下文。缺少文件、字段不匹配、非法配置和 checkpoint 不兼容应尽早失败。

如果数据行允许被丢弃，必须：

- 明确定义可接受的丢弃原因；
- 记录每种原因的数量；
- 对超过阈值的异常比例报错；
- 不在日志中输出可能包含患者隐私的整行原始记录。

### 4.8 日志

库代码统一使用：

```python
import logging

logger = logging.getLogger(__name__)
```

只有 CLI 入口负责配置日志格式和等级。日志至少应包含阶段、进度、输出路径和结束摘要。

分布式训练中，普通信息只由主进程记录；错误和必要的 worker 上下文可以由对应进程记录。禁止在库代码中散布自定义 `rank0_print()`。

## 5. 预处理代码

### 5.1 职责边界

预处理代码只负责：

- 读取原始数据；
- 验证输入 schema；
- 转换为项目定义的标准事件或标签；
- 写出版本化产物和运行清单。

预处理代码不能包含模型训练逻辑。训练和 Dataset 也不能重新解释原始数据字段。

### 5.2 显式输入注册

每个数据集必须显式声明使用哪些源文件、各自用途、必需字段和转换函数。禁止扫描目录后自动把所有文件加入处理流程，也禁止依靠不断增长的 blacklist 控制输入。

推荐使用简单、不可变的注册结构：

```python
@dataclass(frozen=True)
class SourceSpec:
    relative_path: str
    role: Literal["timeline", "label", "context", "lookup"]
    required_columns: tuple[str, ...]
    transform: Callable[..., Iterable[Event]]
```

注册信息只描述输入契约。实际转换逻辑保留在普通 Python 函数中，不需要为每个源创建一个类。

### 5.3 标准事件语义

不同数据源应尽早转换为统一、明确的事件字段。至少区分：

- 患者标识；
- 就诊或住院标识；
- 事件标识；
- 事件发生时间；
- 事件对模型可用的时间；
- 数据集和来源；
- 事件类型；
- 原始 code system 和 code；
- description；
- 数值、文本值和单位。

一条事件只表达一个原子事实。区间记录应明确产生开始、结束事件，或者使用清楚命名的起止字段；不能把两种表示方式混用。

用于监督的标签必须与 Timeline 输入分开保存。缺少可靠发生时间的记录必须定义保守的可用时间，不能为了排序方便伪造早期时间。

原始 code 和标准化 code 必须分开保存。一个原始 code 对应多个标准化 code 时，应使用一对多关系表示，不能只保留第一个，也不能用不透明的拼接字符串代替结构化关系。

### 5.4 读取和写出

- 原始输入视为只读，禁止原地修改或覆盖。
- 大文件应分块、流式或按分区处理；一次性加载全部数据必须说明内存边界。
- 时间统一解析为明确的 datetime 类型，无法解析的值必须计数。
- 输出 schema、排序键和去重键必须集中定义。
- 输出先写临时文件，验证成功后再原子重命名。
- 相同输入和相同配置应产生语义一致的结果。
- 不使用 Pickle 作为需要长期共享的数据交换格式。

### 5.5 长任务和恢复

预计运行超过几分钟的任务必须提供：

- 包含阶段、已完成数、总数、速度、耗时和 ETA 的进度信息；
- 总数无法廉价获得时，明确说明没有 ETA，并至少报告已完成数和速度；
- 可安全重复执行的阶段；
- 原子写入的 checkpoint；
- 自动恢复；
- 完成标记和结束摘要。

恢复前必须验证以下信息与当前运行一致：

- 最终解析后的配置；
- 输入文件签名；
- 输出 schema 版本；
- 代码或流水线版本。

不能仅凭一个空的 `.complete` 文件判断阶段可以跳过。

每次运行应生成类似以下内容：

```text
runs/<run_id>/
  resolved_config.yaml
  manifest.json
  progress.jsonl
  logs/run.log
  checkpoints/
  validation_report.json
  RUN_COMPLETE
```

## 6. Dataset、Sampler 和 Collator

### 6.1 Dataset 职责

Dataset 只负责从已经预处理的数据构建单个样本，不负责：

- 清洗原始 CSV；
- 下载模型或数据；
- 生成全局词表；
- 启动多进程预处理；
- 隐式创建大量缓存；
- 修改全局随机种子。

`__getitem__()` 在给定索引和随机状态时必须可复现。随机裁剪和采样应使用显式传入的 generator、epoch seed 或 Sampler。

### 6.2 样本接口

Dataset 返回值必须具有稳定、文档化的结构。跨任务共享字段应保持相同名称、dtype 和含义，例如：

```text
event_ids
event_times
numeric_values
numeric_mask
sequence_mask
labels
sample_id
```

不要在不同 Dataset 中使用不同名称表达同一概念。可选字段应有明确契约，不能靠调用者捕获 `KeyError` 推断能力。

### 6.3 转换与批处理

- 原始样本解析、特征转换和 batch 拼接必须是独立函数。
- Collator 负责 padding、stacking 和 batch 级采样，不负责读取磁盘。
- Sampler 负责顺序、分布式划分和动态 batch，不修改 Dataset 内容。
- 通用加载器不应包含不断增长的 `if dataset_name == ...` 链；使用一个显式 registry 将名称映射到构造函数。
- registry 保持简单，不建立动态插件发现机制。

### 6.4 缓存

缓存必须包含或关联以下信息：

- cache schema version；
- 输入签名；
- 影响结果的配置哈希；
- 生成代码版本；
- 完整性状态。

缓存不匹配时必须重新生成或明确报错，不能静默复用。缓存写入必须是原子的。Dataset 默认读取已有缓存；只有显式启用构建模式时才能产生大型缓存。

## 7. 模型架构代码

### 7.1 职责边界

`nn.Module` 只负责张量计算和可训练状态。模型内部禁止：

- 读取 CSV、YAML 或 checkpoint 路径；
- 创建 Dataset/DataLoader；
- 修改全局随机状态；
- 硬编码 CUDA 设备；
- 调用外部日志平台；
- 根据本地文件是否存在改变网络结构。

模型配置使用有类型的 dataclass 或配置类，并与权重状态分开保存。

### 7.2 `forward()` 接口

- 参数名称必须表达语义，避免 `x1`、`input2`。
- 文档必须说明每个张量的 shape、dtype 和 mask 中 `True/1` 的含义。
- 同类模型使用一致的 batch-first 或 sequence-first 约定；本项目默认 batch-first。
- 不依赖隐式 broadcasting 完成关键运算。
- 输入 shape 不合法时给出包含期望和实际 shape 的错误。
- 返回值统一使用有名称的 dataclass、`NamedTuple` 或稳定字典；避免随配置改变 tuple 位置。
- 推理和训练共享同一个核心 `forward()`，损失计算可以放在独立函数或清楚命名的方法中。

### 7.3 Device、dtype 和数值稳定性

- 新建张量应继承相关输入的 device 和 dtype。
- 非参数持久张量使用 `register_buffer()`。
- 混合精度敏感操作应显式转为合适精度，并在必要时转回。
- 概率、对数、除法和归一化必须考虑数值稳定性。
- 模型代码不能直接调用 `.cuda()`；设备由调用者控制。
- 不为了消除报错而静默 reshape、squeeze 或截断输入。

### 7.4 Checkpoint 兼容性

模型结构或参数名称发生变化时，必须：

- 更新 checkpoint schema/version；
- 提供明确的兼容加载逻辑或迁移脚本；
- 输出 missing/unexpected keys；
- 禁止默认静默使用 `strict=False`。

## 8. 训练和评估代码

### 8.1 入口结构

训练入口应按以下阶段组织：

1. 解析并验证配置；
2. 初始化日志、随机种子和分布式环境；
3. 构建 Dataset、Sampler 和 Collator；
4. 构建模型、优化器和 scheduler；
5. 恢复 checkpoint；
6. 训练和验证；
7. 保存 checkpoint、指标和完成状态。

每个阶段应由可单独验证的函数完成。`main()` 只负责编排，不能成为包含全部逻辑的超长函数。

### 8.2 可复现性

训练必须记录：

- 完整解析配置；
- Python、PyTorch、CUDA 和关键依赖版本；
- Git commit 和工作区是否存在未提交改动；
- 全部随机种子；
- 数据 split 和输入签名；
- world size、有效 batch size 和梯度累积步数；
- checkpoint 和结果输出路径。

外部实验跟踪平台必须是可选功能。默认运行不能要求用户登录 W&B 或其他服务。

### 8.3 Checkpoint 和恢复

训练 checkpoint 至少保存：

- 模型权重；
- optimizer 和 scheduler 状态；
- AMP scaler 状态（如适用）；
- global step 和 epoch；
- 随机数生成器状态；
- 已解析配置；
- checkpoint schema version。

写 checkpoint 时先写临时文件，再原子替换。恢复时验证关键模型配置和数据配置，不兼容时明确失败。

新的运行默认不能覆盖已有输出目录。覆盖必须通过显式 `--overwrite` 开启；恢复必须通过显式 `--resume` 或兼容 checkpoint 自动识别，并在日志中说明。

### 8.4 分布式训练

- rank、world size 和 local rank 从标准分布式运行环境获取。
- 设备设置、进程组初始化和清理由统一 runtime 模块负责。
- 主进程负责写共享结果；多进程写入必须避免竞争。
- 指标聚合必须覆盖全部 rank，不能只报告 rank 0 本地样本。
- 单 GPU 和 CPU smoke test 不应要求初始化分布式环境。

### 8.5 评估

- 评估逻辑不能通过 import 训练脚本中的 CLI 主程序复用。
- 可复用的模型构建、数据构建和指标函数应放在普通模块中。
- 阈值选择只能使用验证集；测试集只用于最终报告。
- 结果文件必须记录 checkpoint、数据 split、样本数和指标定义。

## 9. 临时验证

仓库不保留 `test/`、`tests/`、`ehr_state/tests/` 或 pytest 测试文件。代码修改使用不提交到仓库的临时命令或 smoke check 验证。

- 验证使用小型合成输入，不访问网络，不依赖真实患者数据。
- 模型架构修改至少执行一次 CPU 前向；涉及 CUDA kernel 时额外执行对应 GPU 前向和反向。
- 数据处理修改核对输入输出 schema、样本数、排序键和关键统计。
- checkpoint 修改实际执行一次保存和恢复。
- 临时验证不能修改共享数据或在仓库中留下产物。
- 交付说明记录执行的验证及结果；仅通过 `py_compile` 不能视为完成验证。

## 10. Bash 脚本

Bash 只负责准备运行环境并调用 Python 入口。数据选择、模型结构、任务规则和默认实验参数不应复制到 Bash 中。

### 10.1 基本格式

所有 Bash 脚本以以下内容开始：

```bash
#!/usr/bin/env bash
set -Eeuo pipefail
```

规则：

- 所有变量引用使用双引号。
- 参数列表使用数组，禁止使用拼接后的命令字符串。
- 禁止使用 `eval`。
- 脚本变量统一使用 `snake_case`。
- 函数内部变量使用 `local`。
- 错误信息写入 stderr，失败时返回非零状态码。
- 数据路径、配置路径、worker 数量和 GPU 数量集中放在脚本顶部，并标记为用户需要编辑的值。
- 不使用共享 `runtime.sh` 或项目自定义环境变量提供数据路径和普通运行参数。
- 路径默认值使用 `/path/to/...` 形式的占位符，不能提交个人数据路径。
- 所有脚本从仓库根目录运行；安装项目后直接调用模块，不设置 `PYTHONPATH` 或 `python_bin`。

推荐模板：

```bash
#!/usr/bin/env bash
set -Eeuo pipefail

# Edit these values before running.
config_path="configs/pretrain.yaml"
num_gpus=1

deepspeed \
  --num_gpus "${num_gpus}" \
  --module \
  --no_local_rank \
  ehr_state.training.pretrain \
  --config "${config_path}"
```

凭据以及 `CUDA_VISIBLE_DEVICES`、`WORLD_SIZE`、`MASTER_ADDR` 等工具规定的运行环境信息仍可由外部设置，但脚本不能用环境变量传递数据路径、输出路径或普通实验参数。

## 11. 依赖和外部服务

- 所有 import 的第三方包必须在 `pyproject.toml` 中声明。
- 核心、训练和开发依赖应使用可选依赖组区分，例如 `train` 和 `dev`。
- 仓库应提供锁定或约束文件，记录已验证的版本组合。
- 可选库不能导致不使用该功能的模块在 import 时失败。
- 下载数据、模型或资源必须由显式命令触发，不能在 Dataset 或模型构造时自动发生。
- API key、访问令牌和账户名称只能通过安全的环境变量或外部凭据系统提供。

## 12. 输出、版本和隐私

- 输出目录结构和文件命名必须稳定并有文档。
- 数据 schema、缓存和 checkpoint 分别维护显式版本号。
- 改变字段语义、排序、标签窗口或词表构建方式时必须提升对应版本。
- 运行结果应保留机器可读的 JSON/JSONL 指标，不应只有终端文本。
- 日志、临时验证输入和错误信息禁止包含可识别患者身份的信息。
- 删除或覆盖已有产物必须由显式命令触发。

## 13. 重构规则

代码风格重构和行为修改必须尽可能分开：

1. 先用不提交的临时对照脚本固定现有行为；
2. 只做结构、命名和配置迁移；
3. 验证输出契约和关键统计保持一致；
4. 再单独实施数据范围或模型行为变化；
5. 新旧入口并存期间运行同一小型端到端样例；
6. 下游全部迁移并验证后才删除旧入口和旧缓存。

不得借代码风格重构顺便修改临床定义、标签定义、时间窗口、数据 split、损失函数或模型默认值。这些变化必须独立说明和验证。

## 14. 完成标准

新增功能或重构只有在以下条件满足时才算完成：

- [ ] 没有新增机器相关的绝对路径或 `sys.path` 修改；
- [ ] 所有参数可以通过配置或命令行设置；
- [ ] 保存了最终解析配置和输出位置；
- [ ] `ruff format --check .` 通过；
- [ ] `ruff check .` 通过；
- [ ] CLI 的 `--help` 可以在没有真实数据时运行；
- [ ] 小型 CPU smoke test 可以运行；
- [ ] 长任务具有进度、checkpoint、恢复和完成摘要；
- [ ] Dataset 与模型的输入输出 shape、dtype 和语义有文档；
- [ ] 没有静默丢弃数据或静默加载不兼容 checkpoint；
- [ ] 在另一台机器上更换配置中的路径后无需修改源码即可运行。

当某项规则确实不适用于具体模块时，代码评审说明中必须记录原因和替代的验证方式。
