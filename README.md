# Handwriting Mimic — 个人手写笔迹模仿插件与局部微调管线

一个面向个人笔迹模仿的 **Antigravity 插件 + CLI 工具集**，采用 **双轨路线 A + 路线 B 混合架构**：

- **路线 A（真实多变体矢量字库 + 弹性笔画微扰）**：从 GoodNotes / Notability / Apple Pencil 矢量 PDF 或高清扫描件中提取你的真实笔画，渲染时对缩放、剪切、弯曲做微幅弹性扰动，避免重复字符呈现“复制粘贴”感。
- **路线 B（本地微调专属 FontDiffuser 扩散模型）**：在 Apple Silicon MPS（或 CUDA / CPU）上冻结 `ContentEncoder`，使用你自己的真迹汉字微调 `UNet` 与 `StyleEncoder`，从而对你**从未写过的新汉字**也能生成贴合个人运笔粗细与转折风格的手写字形。
- **可控排版与多种纸张背景**：支持解析 Markdown + 行内 LaTeX 公式（分数 `\frac`、根号 `\sqrt`、上下标 `^` `_`），并导出轻量（数百 KB）高清晰度 PDF，内置 **5 种纸张尺寸 × 8 种背景格式 × 3 种纸张色调（13 个预设）**。

---

## 核心特性

1. **三种生成模式（`--mode`）**
   - `hybrid`（**默认推荐**）：字库中已收录的清晰真迹汉字、数字、字母与电路/数学符号直接走路线 A 矢量微扰；遇到未见汉字自动调用个人微调后的 `FontDiffuser`（路线 B）补全；缺失标点与单笔画汉字 `一` 走有机 Catmull-Rom 矢量合成（`stroke_synth.py`）。
   - `diffuse`：全 AI 生成汉字 + 程序化矢量数字/字母/符号（不直接复用原字）。
   - `bank`：纯本地矢量字库模式（不加载 PyTorch，极速出图）。
2. **密排手写体有界提取（[scripts/extract_bounded_hanzi.py](scripts/extract_bounded_hanzi.py)）**
   - 针对整行紧凑手写汉字容易跨字粘连的问题，使用按最小边缘距离排序的有界并查集聚类，将每组包围盒控制在单字范围内并按行距排序，偏旁拆分字可通过 `[idx_a, idx_b]` 无损拼接。
3. **Apple M5 MPS 稳定性优化**
   - 训练前自动设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`，让 PyTorch `torchvision::_deform_conv2d_backward` 安全回退 CPU；
   - 按汉字均匀采样防止高频字主导梯度，支持 `--resume` 增量续训；
   - 推理固定 `batch_size=4` + `torch.mps.empty_cache()`，输出 `2× LANCZOS` 去白底透明 PNG 抠图并按权重签名与参考图哈希自动管理 `diffuse_cache/`。

---

## 兼容性说明（并非仅限 Antigravity）

虽然本仓库按 Antigravity 插件结构打包了 `plugin.json` 与 `SKILL.md`，但**核心提字、微调与 PDF 渲染引擎均为纯 Python 独立工具，并不绑定 Antigravity**：

- **独立命令行使用（无宿主依赖）**：macOS / Linux / Windows 终端安装 `requirements.txt` 并拉取底模后，直接通过 `python3 skills/handwriting-mimic/scripts/cli.py ...` 或 `python3 scripts/extract_bounded_hanzi.py ...` 即可完成全部提取、训练与渲染，无需任何 AI Agent 宿主。
- **跨硬件自动加速**：推理与微调引擎自动按 **`CUDA`（NVIDIA GPU）→ `MPS`（Apple Silicon）→ `CPU`** 优先级选择设备。
- **Antigravity 插件集成**：根目录 [plugin.json](plugin.json) 与 [skills/handwriting-mimic/SKILL.md](skills/handwriting-mimic/SKILL.md) 原生适配 Antigravity 插件加载、推荐提示词及 Doc Viewer 侧边栏预览。
- **兼容其他 AI 编程工具（Claude Code / Cursor / Codex 等）**：`SKILL.md` 遵循通用 Agent Skills 规范（YAML frontmatter + Markdown 工作流）。只需将本仓库或 `skills/handwriting-mimic/` 复制/软链至对应工具的 skills 目录，并按实际目录调用 `./scripts/cli.py` 即可直接使用。

---

## 目录结构

```text
handwriting-mimic/
├── plugin.json                              # Antigravity 插件清单
├── assets/logo.svg                          # 插件图标
├── requirements.txt                         # Python 依赖
├── LICENSE
├── examples/
│   ├── test_sentence.md                     # 中文 + 公式测试样张
│   └── demo_9_19.md                         # 恒流源电路解答样例
├── scripts/
│   ├── download_pretrained.py               # 从 Hugging Face 下载底模权重 (.pth)
│   └── extract_bounded_hanzi.py             # 紧凑手写文稿的有界单字提取脚本
├── profiles/                                # 个人笔迹配置目录（.gitignore 排除隐私数据）
├── skills/handwriting-mimic/
│   ├── SKILL.md                             # Antigravity Skill 工作流说明
│   └── scripts/
│       ├── cli.py                           # CLI 统一入口
│       ├── extract_strokes.py               # 矢量/光栅通用笔画提取与对照表绘制
│       ├── glyph_store.py                   # 字库读写、簇合并、中文核验图生成
│       ├── style_extractor.py               # 自动提取 96x96 纯黑风格参考图
│       ├── stroke_synth.py                  # Catmull-Rom 有机矢量符号/字母/一字合成
│       ├── finetune_fontdiffuser.py         # 个人 FontDiffuser 微调与评测网格对比
│       ├── fontdiffuser_engine.py           # DPM-Solver++ 推理与透明去底缓存引擎
│       ├── paper_templates.py               # 纸张尺寸/底纹/色调模板引擎
│       ├── parser.py                        # Markdown + LaTeX 递归下降解析器
│       └── renderer.py                      # 矢量/光栅统一排版、宽度约束与 PDF 导出
└── vendor/fontdiffuser/
    ├── src/                                 # FontDiffuser 网络结构与 DPM-Solver++
    ├── ttf/                                 # KaiXinSongA.ttf & KaiXinSongB.ttf 骨架字体
    └── ckpt/                                # 运行 download_pretrained.py 后存放底模
```

---

## 快速安装

### 1. 克隆并安装依赖

```bash
# 如作为 Antigravity 插件安装，可直接克隆到插件目录：
git clone https://github.com/w15809505066-netizen/handwriting-mimic.git ~/.gemini/config/plugins/handwriting-mimic
cd ~/.gemini/config/plugins/handwriting-mimic

pip install -r requirements.txt
```

### 2. 下载 FontDiffuser 预训练底模

由于 GitHub 单文件限制（`unet.pth` 约 301 MB），仓内不含 `.pth` 权重文件。运行一键下载脚本拉取官方底模至 `vendor/fontdiffuser/ckpt/`：

```bash
python3 scripts/download_pretrained.py
```

---

## 完整训练流程（从自己的手写 PDF 构建专属模型）

以下流程同样适用于创建全新 `--profile my_handwriting` 或向已有档案补充新语料继续微调：

### 第 1 步：提取候选字形簇与编号对照图

对于普通稀疏版面，可直接调用 CLI：
```bash
CLI=skills/handwriting-mimic/scripts/cli.py
python3 "$CLI" extract --input my_notes.pdf --pages 1,2 --out-dir out_extract
```

对于字距非常紧凑的整句中文手写稿（GoodNotes 25pt 横线），推荐使用有界聚类脚本防止跨字粘连：
```bash
python3 scripts/extract_bounded_hanzi.py \
  --pdf my_notes.pdf --pages 2,3 --out-dir out_extract --save-previews
```

### 第 2 步：人工核对映射并合并字库

查看生成的 `out_extract/sheet_*.png` 编号对照图，将确认清晰的字形编号整理为 `map.json`（格式：`{"错": [3, 5], "视": [[17, 18]]}`，拆分偏旁可用 `[idx_a, idx_b]` 合并），然后合入字库并生成核验图：

```bash
python3 "$CLI" merge-glyphs \
  --profile my_profile \
  --clusters out_extract/clusters.json \
  --map out_extract/map.json

python3 "$CLI" verify-profile \
  --profile my_profile \
  --out out_extract/verify.png
```

> **清晰度建议**：若字库中某些单字变体过于连笔草率（容易与他字混淆）或有相邻字粘连，建议直接从 `glyph_bank.json` 中剔除，交由微调后的 `FontDiffuser` 生成更工整的个人笔迹。不要把单横汉字 `一` 放进扩散训练或字库，保持由 `stroke_synth.py` 合成。

### 第 3 步：提取/准备 96×96 风格参考图

```bash
python3 "$CLI" extract-style --input my_notes.pdf --profile my_profile --num-refs 8
```

脚本会输出 `profiles/my_profile/style_refs/style_00.png..style_07.png` 及预览条 `style_refs_preview.png`。

### 第 4 步：本地微调专属 FontDiffuser（Apple MPS / CUDA / CPU）

微调脚本会 **冻结 `ContentEncoder`**（保留 20,000+ 汉字通用结构先验），同时联合微调 **`UNet` + `StyleEncoder`**：
- 自动留出部分真迹汉字作为未见验证集（`≥120` 汉字留 8 个，否则留 5 个）+ 6 个完全未见新字生成 4 行对比图 `profiles/<profile>/finetune_eval.png`（`Content` vs `Zero-Shot` vs `Fine-Tuned` vs `Real User`）；
- 采用 **按汉字均匀采样**、10% CFG Dropout、`(Content, Target)` 同步微扰（`±2px` 平移、`0.95–1.05` 缩放），`AdamW(lr=3e-5)` + 线性 Warmup + 余弦退火。

```bash
# 从官方底模开始训练 220 步（Apple MPS 需开启回退环境变量）
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 "$CLI" finetune \
  --profile my_profile --steps 220 --lr 3e-5 --batch-size 4 --seed 42

# 若后续补充新数据，可从已有个人权重继续增量微调
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 "$CLI" finetune \
  --profile my_profile --resume --steps 100 --lr 1.5e-5 --batch-size 4
```

训练完成后查看 `profiles/my_profile/finetune_eval.png` 确认未见字风格迁移与笔画完整性。

---

## 渲染手写 PDF 与纸张背景

```bash
# 查看可用纸张预设
python3 "$CLI" list-presets

# 默认 hybrid 模式导出 A4 横线 PDF
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 "$CLI" render \
  --profile my_profile \
  --mode hybrid \
  --preset a4-lined \
  --input examples/demo_9_19.md \
  --output out/demo_9_19.pdf \
  --preview-dir out/previews

# 一键导出多种纸张背景对比（横线、带红线横线、方格、点阵、空白、康奈尔、稿纸、GoodNotes）
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 "$CLI" demo-backgrounds \
  --profile my_profile \
  --input examples/test_sentence.md \
  --out-dir out/backgrounds
```

### 支持的纸张参数

- **尺寸（`--size`）**：`a4`, `b5`, `a5`, `letter`, `goodnotes`
- **底纹（`--bg`）**：`blank`, `lined`, `lined_margin`, `grid`, `dot`, `cornell`, `gaozi`, `exam`
- **色调（`--tone`）**：`white`, `cream`, `yellow_pad`
- **常用预设（`--preset`）**：`goodnotes-lined`, `a4-lined`, `a4-lined-margin`, `a4-grid`, `a4-dot`, `a4-blank`, `a4-cornell`, `a4-gaozi`, `a4-exam`, `b5-lined`, `b5-grid`, `a5-dot`, `letter-lined`

---

## 致谢

- 扩散生成核心模型与源码来自 **FontDiffuser**（Yang et al., AAAI 2024: [yeungchenwa/FontDiffuser](https://github.com/yeungchenwa/FontDiffuser)）。
- 骨架字体采用 FontDiffuser 官方配套的 `KaiXinSongA.ttf` / `KaiXinSongB.ttf`。
