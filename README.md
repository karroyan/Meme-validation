# Meme-validation

用于对 meme 生成模型进行统一推理与评估的实验仓库。核心脚本是 `inference_unified.py`，它会完成三类评估：

1. Standard Difference：对训练样本做扰动输入，计算生成文本与标注文本的语义距离。
2. Reclassification：重新生成 meme 文本并回填到图片中，再让基础 VLM 做情绪、意图、场景/主题、风格分类。
3. Scoring：对生成后的 meme 从幽默性、相关性、原创性进行打分，并额外判断更像 Human 还是 AI 生成。

仓库里的其他模块负责图片文字回填和 Azure OpenAI 辅助处理：

- `inference_unified.py`：主入口，负责模型加载、推理和三种评估流程。
- `Boxclipper.py`：根据检测框把生成文本映射回图像区域。
- `Textadder.py`：基于 `torch/torchvision` 的图像文本回填工具。
- `Textadder_CPU.py`：纯 CPU 版本文本回填工具，当前 `Boxclipper.py` 默认依赖它。
- `Azuregpt.py`：Azure OpenAI 的简单封装，供 `Boxclipper.py` 的 4o 拆分逻辑使用。

## 环境要求

建议使用 Linux + CUDA 环境，并单独创建 Python 3.10 虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
source local_env.sh
```

说明：

- `torch`、`torchvision`、`vllm` 必须和机器上的 CUDA 版本匹配，必要时请按官方源重新安装对应 wheel。
- `vllm` 一般要求 Linux + NVIDIA GPU，不建议在 macOS 或纯 CPU 环境运行主流程。

## 运行方式

主脚本参数：

```bash
python inference_unified.py \
  --model_path /path/to/your/model \
  --test_jsonl /path/to/test.jsonl \
  --output_jsonl /path/to/output.jsonl
```

脚本会自动依次运行：

- 标准差异评估
- 重新分类评估
- VLM 打分评估

输出内容包括：

- `*_standard.jsonl`
- `*_reclassify.jsonl`
- `*_scoring.jsonl`
- `./generated_meme/process_<pid>_<session>/...`
- `./logs/inference_*.log`

## 仓库外部依赖

当前仓库已经改成通过 `local_env.sh` 提供环境变量。运行前请先 `source local_env.sh`，再执行 Python 脚本。

### 1. 标签字典

`inference_unified.py` 里通过：

```python
append_required_sys_path('MEME_LABEL_DICT_DIR')
from label_dict import label_dict, label_difference_dict, keywords_list
```

也就是说需要额外提供 `label_dict.py`，其中至少包含：

- `label_dict`
- `label_difference_dict`
- `keywords_list`

### 2. 模型路径

默认配置里使用了以下外部模型目录：

- `MEME_SIMILARITY_MODEL_PATH`
- `MEME_BASE_MODEL_PATH`
- 用户传入的主生成模型 `--model_path`

### 3. 数据文件

默认还会依赖外部数据：

- 训练集 JSONL：`MEME_TRAIN_JSONL_PATH`
- 测试集 JSONL：`--test_jsonl`
- 随机采样缓存：`MEME_TEST_RANDOM_FILE` / `MEME_TRAIN_RANDOM_FILE`

### 4. 字体文件

`Textadder.py` 和 `Textadder_CPU.py` 默认从仓库相对路径读取：

```text
`$MEME_FONT_DIR/$MEME_FONT_TYPE`
```

请在仓库根目录创建 `font/` 并放入对应字体文件，否则文本回填会直接报错。

### 5. Azure OpenAI

`Azuregpt.py` 里当前写死了 `AzureOpenAI(...)` 配置。更推荐改成环境变量方式，例如：

- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_VERSION`

## 当前已确认缺失的依赖/资源

在远程环境 `/mnt/shared-storage-user/lixueyan/meme/Meme-validation` 中已确认缺少以下内容：

### Python 包缺失

- `openai`
- `torch`
- `torchvision`
- `transformers`
- `vllm`
- `qwen_vl_utils`（pip 包名通常是 `qwen-vl-utils`）
- `FlagEmbedding`

### 非 Python 资源缺失

- `font/` 目录不存在
- `label_dict.py` 对应外部路径不存在
- `split_text_sysp.txt` 对应外部路径不存在
- `map_location_sysp.txt` 对应外部路径不存在

## 已知问题

代码阅读时还发现几处值得注意的地方：

- `inference_unified.py` 中导入了 `matplotlib.pyplot as plt`，但当前脚本未实际使用。
- `get_multi_images_query()` 使用了未定义变量 `question`，目前看起来像未完成函数。
- `Boxclipper._load_detections()` 的参数名是 `detection_path`，但函数内部使用了 `detections_path`，这里存在变量名错误。
- `Azuregpt.py` 中直接写了 Azure API key，不建议继续保留在代码里。

## 建议的下一步

1. 先安装 `requirements.txt` 中的三方包。
2. 把硬编码外部路径改成命令行参数或环境变量。
3. 补齐 `font/`、`label_dict.py` 和两个 system prompt 文本文件。
4. 再进行一次最小样本 dry run，确认三种评估模式都能跑通。


## 本地配置文件

- 仓库根目录新增了 `local_env.sh`，里面存放本机 key 和路径。
- `.gitignore` 已忽略 `local_env.sh`，默认不会被提交。
- 使用前执行：`source local_env.sh`
