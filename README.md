# QQPicVault — 百万级新版 QQ 图片智能分类、样本精筛与安全清理系统

专为 **远端 Windows 主机（8GB NVIDIA 独显 + SSD + 48GB 内存）+ 新版 NTQQ** 打造的本地/远端开箱即用 Web 管理系统。

## 核心特性

1. **新版 NTQQ 深度适配**：自动探测 `Tencent Files\<QQ号>\nt_qq\nt_data\Pic` 目录，智能配对 `Ori` 原图跳过冗余 `Thumb` 缩略图，文件头魔数修复缺失/错乱扩展名，从月份目录恢复聊天时间线。
2. **百万级极速存储底座**：`SQLite (WAL)` 元数据 + `FTS5` OCR 全文索引 + Windows 安全自增长 `LMDB` WebP 缩略图库（杜绝 NTFS 百万小文件卡顿）+ `float16 memmap` 向量库。
3. **四维价值量化评分**：
   - **无意义碎片 & 精确/感知哈希去重**（自动保高清原图，记录高频转发次数）
   - **信息量分 (`info_score`) & 空间浪费分 (`waste_score`)**：通过信息熵、锐度、边缘复杂度、WebP 压缩虚胖比精准揪出“又大又水”的空间巨无霸！
   - **美观度分 (`aesthetic_score`)**：保护高信息量、高清好看的摄影与插画大图。
4. **超细粒度文字 Tag + 四级 NSFW 独立保留**：
   - 全量 `SigLIP 2` 秒级 200+ 中文多标签 & 1 秒热增自定义新 Tag
   - 二次元/插画/CG 走 `WD14 SwinV2 v3`（10,000+ 角色/服饰/构图中文 Tag + 原生 `General / Sensitive / Questionable / Explicit` 四级分级）
   - 三次元实拍走专用 `NSFW 3D` 分级器，按载体 `2D / 2.5D / 3D` 严格区分
   - 网页内置全局 **老板键/隐私遮罩 (`P`)** 与可选口令保护
5. **给定样本精准识别实验室**：上传 1~20 张参考图 → 画布拖拽框选图内物体 → 自动 GrabCut 去背景 → `SigLIP 2 + DINOv2 (1+4 局部切片)` 精准召回 → 标几个正/负样本 **2 秒难负样本微调重排**。
6. **双通道安全归档与可撤销清理**：SFW 与 NSFW 严格分离导出（支持 NTFS 零空间硬链接 + 同名 `.txt` 标签 + Eagle 导入 JSON），清理移入隔离区支持 **100% 一键撤销**。

---

## 远端 8G N卡电脑部署指南（两种开箱即用方式）

### 方式 A：远端电脑 `git clone` 一键部署（推荐，仓库已自带预编译 `web_dist/`，免装 Node.js！）
1. 在远端 8G N卡电脑执行（或直接下载 ZIP 解压）：
   ```powershell
   git clone https://github.com/1611048264/QQImageCleaner.git
   cd QQImageCleaner
   ```
2. 双击 **`一键部署运行(远端8G_N卡).bat`** —— 自动创建虚拟环境并通过清华镜像安装 `onnxruntime-gpu` + CUDA 12 运行时（远端机**无需安装 Node.js，也无需安装 CUDA Toolkit**，只需正常 NVIDIA 驱动）。
3. 之后每次重启直接双击 **`启动工具.bat`** 或 **`后台远端启动(不弹浏览器).bat`**。
4. 用你手头电脑浏览器访问终端打印的 `http://<远端IP或Tailscale_IP>:8765`。

### 方式 B：打包全离线绿色整合包（远端机连 Python 都不用装）
在本机运行：
```powershell
.venv\Scripts\python.exe scripts\build_portable.py --zip
```
将生成的 `dist\QQPicVault_Portable_GPU_CUDA12.zip` 传到远端电脑，解压后双击 `启动工具.bat` 即可直接运行！

---

## 推荐百万图处理顺序
1. 打开网页 **「扫描 · AI · 模型」**：建议先设置远程访问密码 & NSFW 解锁口令；在下方模型管理中心一键下载 `SigLIP 2`、`DINOv2`、`WD14 v3`、`NSFW 3D`（默认走 `hf-mirror.com` 国内镜像）。
2. 选择探测到的 NTQQ `Pic` 目录，点击 **「开始增量扫描 + 信息量/虚胖度计算 + 哈希去重」**。
3. 扫描完立刻可在 **「空间体检」** 先把小图碎片、重复副本、大而水废图批量标为待删。
4. 依次运行 **2.1 提取视觉底座** → **2.2 WD14 万级精细打标** → **2.3 三次元 NSFW 分级** → **2.4 相似聚类**。
5. 使用 **「多维筛选图库」**（`K` 保留 / `D` 待删 / `P` 隐私遮罩 / `Space` 看详情）、**「相似簇」**、**「样本精筛实验室」** 完成精选。
6. 前往 **「导出与清理」** 将普通保留图与 NSFW 精品分通道归档，确认无误后再清理缓存。
