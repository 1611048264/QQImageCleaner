import React, { useEffect, useState } from "react";
import {
  FolderSearch,
  Play,
  Pause,
  Square,
  Download,
  CheckCircle2,
  Cpu,
  HardDrive,
  Settings,
  Plus,
  X,
  Sparkles,
} from "lucide-react";
import { apiFetch } from "../api";
import { DirPickerModal } from "../components/DirPickerModal";
import { JobState } from "../types";

interface Props {
  job: JobState;
  onRefreshJob: () => void;
}

export const PipelinePage: React.FC<Props> = ({ job, onRefreshJob }) => {
  const [ntqqDirs, setNtqqDirs] = useState<any[]>([]);
  const [selectedDirs, setSelectedDirs] = useState<string[]>([]);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [models, setModels] = useState<any[]>([]);
  const [hfMirror, setHfMirror] = useState("https://hf-mirror.com");
  const [sysInfo, setSysInfo] = useState<any>(null);
  const [wd14Scope, setWd14Scope] = useState("anime_and_art");
  const [nsfw3dScope, setNsfw3dScope] = useState("photos_and_3d");
  const [configDraft, setConfigDraft] = useState<any>({});

  const loadAll = async () => {
    const [dirsRes, modRes, sysRes] = await Promise.all([
      apiFetch("/api/system/ntqq-dirs"),
      apiFetch("/api/models"),
      apiFetch("/api/system/info"),
    ]);
    setNtqqDirs(dirsRes.dirs || []);
    setModels(modRes.models || []);
    setHfMirror(modRes.hf_mirror || "https://hf-mirror.com");
    setSysInfo(sysRes);
    setConfigDraft(sysRes.config || {});
  };

  useEffect(() => {
    loadAll();
  }, []);

  useEffect(() => {
    if (job.status === "done") {
      loadAll();
    }
  }, [job.status]);

  const startTask = async (endpoint: string, body?: any) => {
    try {
      await apiFetch(endpoint, {
        method: "POST",
        body: body ? JSON.stringify(body) : undefined,
      });
      onRefreshJob();
    } catch (e: any) {
      alert(e.message);
    }
  };

  const saveConfig = async () => {
    await apiFetch("/api/system/config", {
      method: "POST",
      body: JSON.stringify({
        access_password: configDraft.access_password ?? "",
        nsfw_pin: configDraft.nsfw_pin ?? "",
        batch_size_embed: Number(configDraft.batch_size_embed || 64),
        batch_size_tagger: Number(configDraft.batch_size_tagger || 48),
        thermal_throttle_ms: Number(configDraft.thermal_throttle_ms || 0),
        hf_mirror: hfMirror,
        skip_ntqq_thumb_if_ori_exists: !!configDraft.skip_ntqq_thumb_if_ori_exists,
      }),
    });
    alert("配置已保存！");
    loadAll();
  };

  const isRunning = job.status === "running" || job.status === "paused";
  const pct =
    job.progress?.total && job.progress.total > 0
      ? Math.min(100, Math.round(((job.progress.done || 0) / job.progress.total) * 100))
      : 0;

  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6">
      {/* Live Job Banner */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/80 p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-white">
              <span>后台任务引擎状态：</span>
              <span
                className={`rounded px-2 py-0.5 text-xs ${
                  job.status === "running"
                    ? "bg-indigo-600 text-white"
                    : job.status === "paused"
                    ? "bg-amber-600 text-white"
                    : job.status === "done"
                    ? "bg-emerald-600 text-white"
                    : job.status === "error"
                    ? "bg-rose-600 text-white"
                    : "bg-zinc-800 text-zinc-400"
                }`}
              >
                {job.status} {job.kind !== "idle" ? `(${job.kind})` : ""}
              </span>
            </div>
            <div className="mt-1 text-xs text-zinc-300">
              {job.progress?.message || "空闲，随时可启动扫描或 AI 打标流水线"}
              {job.progress?.speed ? ` · ${job.progress.speed} 张/秒` : ""}
              {job.progress?.speed_mb_s ? ` · ${job.progress.speed_mb_s} MB/s` : ""}
            </div>
            {job.error && <div className="mt-1 text-xs text-rose-400">错误: {job.error}</div>}
          </div>

          {isRunning && (
            <div className="flex gap-2 text-xs">
              {job.status === "running" ? (
                <button
                  onClick={() => apiFetch("/api/jobs/pause", { method: "POST" }).then(onRefreshJob)}
                  className="flex items-center gap-1 rounded-lg bg-amber-600 px-3 py-1.5 text-white hover:bg-amber-500"
                >
                  <Pause className="h-3.5 w-3.5" /> 暂停
                </button>
              ) : (
                <button
                  onClick={() => apiFetch("/api/jobs/resume", { method: "POST" }).then(onRefreshJob)}
                  className="flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-white hover:bg-emerald-500"
                >
                  <Play className="h-3.5 w-3.5" /> 继续
                </button>
              )}
              <button
                onClick={() => apiFetch("/api/jobs/cancel", { method: "POST" }).then(onRefreshJob)}
                className="flex items-center gap-1 rounded-lg bg-rose-600 px-3 py-1.5 text-white hover:bg-rose-500"
              >
                <Square className="h-3.5 w-3.5" /> 停止(保留已处理进度)
              </button>
            </div>
          )}
        </div>
        {isRunning && (
          <div className="mt-3 h-2 overflow-hidden rounded-full bg-zinc-800">
            <div
              className="h-full rounded-full bg-indigo-500 transition-all duration-300"
              style={{ width: `${Math.max(3, pct)}%` }}
            />
          </div>
        )}
      </div>

      {/* Step 1: NTQQ Directory Selection & Scanning */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-semibold text-zinc-100">
            <FolderSearch className="h-5 w-5 text-indigo-400" /> 第 1 步：选择新版 NTQQ 与旧版 Group2/C2C 图片目录（支持同时合扫并跨目录去重）
          </div>
          <button
            onClick={() => setPickerOpen(true)}
            className="flex items-center gap-1 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700"
          >
            <Plus className="h-3.5 w-3.5" /> 浏览远端磁盘添加目录
          </button>
        </div>

        {ntqqDirs.length > 0 && (
          <div className="mb-3">
            <div className="mb-1.5 flex items-center justify-between text-xs text-zinc-400">
              <span>自动探测到的本机新旧 QQ 目录（点击单个加入，或一键全选合并扫描去重）：</span>
              <button
                onClick={() => setSelectedDirs((prev) => [...new Set([...prev, ...ntqqDirs.map((d) => d.path)])])}
                className="text-indigo-400 hover:text-indigo-300"
              >
                + 一键全部加入队列
              </button>
            </div>
            <div className="flex flex-wrap gap-2">
              {ntqqDirs.map((d) => (
                <button
                  key={d.path}
                  onClick={() => setSelectedDirs((prev) => [...new Set([...prev, d.path])])}
                  className="rounded-lg border border-indigo-500/30 bg-indigo-950/25 px-3 py-1.5 text-left text-xs text-indigo-200 hover:bg-indigo-600/30"
                >
                  <div className="font-medium">{d.label}</div>
                  <div className="text-[10px] text-zinc-400">{d.path}</div>
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="space-y-1.5">
          {selectedDirs.map((dir) => (
            <div key={dir} className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs">
              <span className="truncate text-zinc-200">{dir}</span>
              <button onClick={() => setSelectedDirs((p) => p.filter((x) => x !== dir))} className="text-zinc-500 hover:text-rose-400">
                <X className="h-4 w-4" />
              </button>
            </div>
          ))}
        </div>

        <div className="mt-3 flex flex-wrap gap-2">
          <button
            disabled={isRunning || selectedDirs.length === 0}
            onClick={() => startTask("/api/pipeline/scan", { root_dirs: selectedDirs })}
            className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" /> 开始增量扫描 + 信息量/虚胖度计算 + 哈希去重
          </button>
          <button
            disabled={isRunning}
            onClick={() => startTask("/api/pipeline/dedup")}
            className="rounded-lg bg-zinc-800 px-3 py-2 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
          >
            仅重新执行去重分组
          </button>
        </div>
      </div>

      {/* Step 2: AI Feature, Multi-Tagging, NSFW & Clustering Stages */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
        <div className="mb-3 flex items-center gap-2 font-semibold text-zinc-100">
          <Sparkles className="h-5 w-5 text-violet-400" /> 第 2 步：分阶段 AI 向量化、万级打标、四级 NSFW 分级与聚类
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
          <div className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-950/70 p-3.5">
            <div>
              <div className="text-sm font-semibold text-white">2.1 提取视觉底座 + 零样本中文打标</div>
              <p className="mt-1 text-xs text-zinc-400">
                提取 SigLIP 2 + DINOv2 (1+4 局部切片)，瞬间完成大类分类、美观度评分、开放以文搜图与样本精筛底座。
              </p>
            </div>
            <div className="mt-3 flex gap-2">
              <button
                disabled={isRunning}
                onClick={() => startTask("/api/pipeline/embed")}
                className="flex-1 rounded-lg bg-indigo-600 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
              >
                运行特征提取
              </button>
              <button
                disabled={isRunning}
                onClick={() => startTask("/api/pipeline/zeroshot")}
                className="rounded-lg bg-zinc-800 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
              >
                重算Tag/美学
              </button>
            </div>
          </div>

          <div className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-950/70 p-3.5">
            <div>
              <div className="text-sm font-semibold text-white">2.2 WD14 v3 万级精细打标 + 四级 NSFW</div>
              <p className="mt-1 text-xs text-zinc-400">
                为二次元/插画/CG 打上 10,000+ 角色、服饰、构图中文 Tag 及 General/Sensitive/Questionable/Explicit 分级。
              </p>
              <select
                value={wd14Scope}
                onChange={(e) => setWd14Scope(e.target.value)}
                className="mt-2 w-full rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-200"
              >
                <option value="anime_and_art">仅二次元/插画/CG/游戏（省时推荐）</option>
                <option value="all_non_junk">全部非碎片图片（最全面）</option>
              </select>
            </div>
            <button
              disabled={isRunning}
              onClick={() => startTask("/api/pipeline/wd14", { scope: wd14Scope })}
              className="mt-3 w-full rounded-lg bg-pink-600 py-1.5 text-xs font-medium text-white hover:bg-pink-500 disabled:opacity-40"
            >
              运行 WD14 万级精细打标
            </button>
          </div>

          <div className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-950/70 p-3.5">
            <div>
              <div className="text-sm font-semibold text-white">2.3 三次元 / 实拍 NSFW 精准分级</div>
              <p className="mt-1 text-xs text-zinc-400">
                专门区分现实实拍照片、Cosplay 与 3D 渲染的四级尺度，并与二次元 NSFW 载体分离。
              </p>
              <select
                value={nsfw3dScope}
                onChange={(e) => setNsfw3dScope(e.target.value)}
                className="mt-2 w-full rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-200"
              >
                <option value="photos_and_3d">仅实拍照片/3D（省时推荐）</option>
                <option value="all_non_junk">全部非碎片图片</option>
              </select>
            </div>
            <button
              disabled={isRunning}
              onClick={() => startTask("/api/pipeline/nsfw3d", { scope: nsfw3dScope })}
              className="mt-3 w-full rounded-lg bg-rose-600 py-1.5 text-xs font-medium text-white hover:bg-rose-500 disabled:opacity-40"
            >
              运行三次元 NSFW 分级
            </button>
          </div>

          <div className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-950/70 p-3.5">
            <div>
              <div className="text-sm font-semibold text-white">2.4 视觉相似聚类（表情包整簇清理）</div>
              <p className="mt-1 text-xs text-zinc-400">
                基于视觉向量秒级聚成几百~几千个相似簇，方便在「相似簇」页面整批删表情包和重复截图。
              </p>
            </div>
            <button
              disabled={isRunning}
              onClick={() => startTask("/api/pipeline/cluster", {})}
              className="mt-3 w-full rounded-lg bg-zinc-800 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
            >
              执行相似聚类
            </button>
          </div>

          <div className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-950/70 p-3.5">
            <div>
              <div className="text-sm font-semibold text-white">2.5 截图 / 文档文字识别 (RapidOCR)</div>
              <p className="mt-1 text-xs text-zinc-400">
                提取聊天记录、教程、账单截图中的文字并建 FTS5 倒排索引，同时自动挂 #含金额订单 #含代码 标签。
              </p>
            </div>
            <button
              disabled={isRunning}
              onClick={() => startTask("/api/pipeline/ocr", { scope: "screenshots_and_docs" })}
              className="mt-3 w-full rounded-lg bg-zinc-800 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
            >
              提取截图文字索引
            </button>
          </div>
        </div>
      </div>

      {/* Model Manager (Domestic Mirror Built-in) */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-semibold text-zinc-100">
            <Download className="h-5 w-5 text-emerald-400" /> ONNX 模型管理中心（内置国内高速镜像，离线便携 `./models/`）
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span className="text-zinc-400">下载源:</span>
            <select
              value={hfMirror}
              onChange={(e) => setHfMirror(e.target.value)}
              className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200"
            >
              <option value="https://hf-mirror.com">国内高速镜像 (hf-mirror.com)</option>
              <option value="https://huggingface.co">HuggingFace 官方源</option>
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {models.map((m) => (
            <div key={m.id} className="flex items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-950/70 p-3">
              <div className="min-w-0">
                <div className="flex items-center gap-2 text-sm font-medium text-zinc-100">
                  <span>{m.name}</span>
                  {m.ready ? (
                    <span className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                      <CheckCircle2 className="h-3 w-3" /> 已就绪 ({m.disk_mb} MB)
                    </span>
                  ) : (
                    <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-400">
                      未下载 (~{m.approx_size_mb} MB)
                    </span>
                  )}
                </div>
                <p className="mt-1 text-[11px] text-zinc-400">{m.zh_desc}</p>
                <div className="mt-1 text-[10px] text-zinc-500">预估显存: ~{m.vram_mb} MB · 仓库: {m.repo_id}</div>
              </div>
              {m.id !== "rapidocr" && (
                <button
                  disabled={isRunning}
                  onClick={() => startTask(`/api/models/${m.id}/download?mirror=${encodeURIComponent(hfMirror)}`)}
                  className={`shrink-0 rounded-lg px-3 py-1.5 text-xs font-medium ${
                    m.ready
                      ? "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                      : "bg-emerald-600 text-white hover:bg-emerald-500"
                  } disabled:opacity-40`}
                >
                  {m.ready ? "校验/重下" : "一键下载"}
                </button>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Hardware Telemetry & Remote Settings */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 text-xs">
          <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <Cpu className="h-4 w-4 text-indigo-400" /> 远端宿主机硬件与存储状态
          </div>
          {sysInfo && (
            <div className="space-y-2 text-zinc-300">
              <div className="flex justify-between">
                <span className="text-zinc-500">GPU 显卡:</span>
                <span>{sysInfo.hardware.gpu_name || "未检测到 NVIDIA GPU (当前 CPU 模式)"}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">CUDA 推理后端:</span>
                <span className={sysInfo.hardware.cuda_available ? "text-emerald-400" : "text-amber-400"}>
                  {sysInfo.hardware.cuda_available ? "CUDAExecutionProvider 已激活" : "CPUExecutionProvider"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">系统内存 / CPU:</span>
                <span>
                  {sysInfo.hardware.ram_available_gb} / {sysInfo.hardware.ram_total_gb} GB RAM · {sysInfo.hardware.cpu_count} 核
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">LMDB 缩略图库:</span>
                <span>
                  {sysInfo.storage.thumbs.entries.toLocaleString()} 张 ({(sysInfo.storage.thumbs.disk_bytes / 1048576).toFixed(1)} MB)
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Memmap 向量索引:</span>
                <span>
                  {sysInfo.storage.vectors.count.toLocaleString()} 条 ({(sysInfo.storage.vectors.disk_bytes / 1048576).toFixed(1)} MB)
                </span>
              </div>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 text-xs">
          <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <Settings className="h-4 w-4 text-indigo-400" /> 远端安全密码 & 8G 显存调优
          </div>
          <div className="grid grid-cols-2 gap-2.5">
            <label className="space-y-1">
              <span className="text-zinc-400">远程网页访问密码 (留空不加密)</span>
              <input
                type="password"
                value={configDraft.access_password || ""}
                onChange={(e) => setConfigDraft({ ...configDraft, access_password: e.target.value })}
                className="w-full rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-zinc-400">NSFW 私密专区解锁口令</span>
              <input
                type="password"
                value={configDraft.nsfw_pin || ""}
                onChange={(e) => setConfigDraft({ ...configDraft, nsfw_pin: e.target.value })}
                className="w-full rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-zinc-400">特征提取 Batch Size (8G卡推荐 64)</span>
              <input
                type="number"
                value={configDraft.batch_size_embed || 64}
                onChange={(e) => setConfigDraft({ ...configDraft, batch_size_embed: e.target.value })}
                className="w-full rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
              />
            </label>
            <label className="space-y-1">
              <span className="text-zinc-400">防过热批次间隔 (毫秒, 0=全速)</span>
              <input
                type="number"
                value={configDraft.thermal_throttle_ms || 0}
                onChange={(e) => setConfigDraft({ ...configDraft, thermal_throttle_ms: e.target.value })}
                className="w-full rounded border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
              />
            </label>
          </div>
          <label className="mt-2.5 flex items-center gap-2 text-zinc-300">
            <input
              type="checkbox"
              checked={!!configDraft.skip_ntqq_thumb_if_ori_exists}
              onChange={(e) => setConfigDraft({ ...configDraft, skip_ntqq_thumb_if_ori_exists: e.target.checked })}
              className="accent-indigo-500"
            />
            自动跳过冗余缩略图（NTQQ 已存在 `Ori` 时跳过 `Thumb`；旧版 `Group2/C2C` 已存在原图时跳过 `.t` 缩略图）
          </label>
          <button
            onClick={saveConfig}
            className="mt-3 rounded-lg bg-indigo-600 px-4 py-1.5 font-medium text-white hover:bg-indigo-500"
          >
            保存配置
          </button>
        </div>
      </div>

      <DirPickerModal
        open={pickerOpen}
        title="选择远端电脑图片目录（如 NTQQ Pic 目录）"
        onClose={() => setPickerOpen(false)}
        onSelect={(dir) => setSelectedDirs((prev) => [...new Set([...prev, dir])])}
      />
    </div>
  );
};
