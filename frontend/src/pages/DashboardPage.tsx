import React, { useEffect, useState } from "react";
import {
  HardDrive,
  Sparkles,
  Trash2,
  Copy,
  Smile,
  ShieldAlert,
  ArrowRight,
  RefreshCw,
  CheckCircle2,
  Flame,
} from "lucide-react";
import { apiFetch } from "../api";
import { CATEGORY_LABELS, formatBytes, NSFW_MEDIUM_LABELS, NSFW_RATING_LABELS } from "../types";

interface Props {
  privacyMode: boolean;
  onJumpGallery: (filters: Record<string, any>) => void;
  onJumpTab: (tab: string) => void;
}

export const DashboardPage: React.FC<Props> = ({ privacyMode, onJumpGallery, onJumpTab }) => {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const res = await apiFetch("/api/dashboard");
      setData(res);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading && !data) {
    return <div className="p-10 text-center text-sm text-zinc-400">正在加载空间体检数据...</div>;
  }

  const s = data?.summary || {};
  const p = data?.presets || {};
  const totalBytes = Math.max(1, s.total_bytes || 0);
  const statusMap: Record<string, { count: number; bytes: number }> = {};
  for (const row of data?.by_status || []) {
    statusMap[row.user_status] = { count: row.count, bytes: row.bytes };
  }

  const quickMarkPreset = async (preset: string, status: string, label: string) => {
    if (!window.confirm(`确定要将「${label}」中的所有图片批量标记为【${status === "trash" ? "待删" : "保留"}】吗？\n（仅修改数据库标记，不会立即删除文件）`)) {
      return;
    }
    const res = await apiFetch("/api/images/batch-status-filter", {
      method: "POST",
      body: JSON.stringify({ preset, status }),
    });
    alert(`已批量标记 ${res.updated} 张图片！`);
    load();
  };

  const presetCards = [
    {
      key: "tiny_junk",
      title: "无意义小图碎片",
      desc: "极小尺寸 (<128px) 或极低体积碎片，建议直接清理",
      count: p.tiny_junk_count || 0,
      bytes: p.tiny_junk_bytes || 0,
      icon: Trash2,
      accent: "border-zinc-700 bg-zinc-900/80 hover:border-rose-500/50",
      actionStatus: "trash",
      actionText: "一键标记待删",
      filter: { preset: "tiny_junk", sort_by: "file_size" },
    },
    {
      key: "duplicates",
      title: "精确 / 近似重复副本",
      desc: "自动保留同组最高清原图，只清多余重复拷贝",
      count: s.dup_extra_count || 0,
      bytes: s.dup_extra_bytes || 0,
      icon: Copy,
      accent: "border-zinc-700 bg-zinc-900/80 hover:border-amber-500/50",
      actionStatus: "trash",
      actionText: "一键标记删副本",
      filter: { preset: "duplicates", sort_by: "file_size" },
    },
    {
      key: "big_low_info",
      title: "体积大但信息量低（空间重灾区）",
      desc: "大体积空白截图、拍糊大原图、虚胖PNG，按空间浪费分倒序",
      count: p.big_low_info_count || 0,
      bytes: p.big_low_info_bytes || 0,
      icon: Flame,
      accent: "border-rose-500/30 bg-rose-950/20 hover:border-rose-500/60",
      actionStatus: "trash",
      actionText: "批量标待删",
      filter: { preset: "big_low_info", sort_by: "waste_score" },
    },
    {
      key: "memes",
      title: "大量表情包 / 高频转发图",
      desc: "动图 GIF、识别为表情包及群聊重复 ≥3 次的梗图",
      count: p.memes_count || 0,
      bytes: p.memes_bytes || 0,
      icon: Smile,
      accent: "border-amber-500/30 bg-amber-950/20 hover:border-amber-500/60",
      actionStatus: "trash",
      actionText: "批量标待删",
      filter: { preset: "memes", sort_by: "dup_count" },
    },
    {
      key: "high_value",
      title: "高信息量 · 好看大图精选",
      desc: "清晰度高、内容丰富且美观度靠前的摄影/插画珍藏",
      count: p.high_value_count || 0,
      bytes: p.high_value_bytes || 0,
      icon: Sparkles,
      accent: "border-emerald-500/30 bg-emerald-950/20 hover:border-emerald-500/60",
      actionStatus: "keep",
      actionText: "一键保护保留",
      filter: { preset: "high_value", sort_by: "aesthetic_score" },
    },
    {
      key: "nsfw_hd",
      title: "NSFW 高清精选专区",
      desc: privacyMode ? "隐私模式已开启（点击顶部「隐私开关」解锁无码预览）" : "独立隔离的 R15/R18 高清图片，支持按 2D/3D 与美观度保留",
      count: p.nsfw_hd_count || 0,
      bytes: p.nsfw_hd_bytes || 0,
      icon: ShieldAlert,
      accent: "border-pink-500/30 bg-pink-950/20 hover:border-pink-500/60",
      actionStatus: "keep",
      actionText: "一键保护保留",
      filter: { preset: "nsfw_hd", sort_by: "aesthetic_score" },
    },
  ];

  return (
    <div className="mx-auto max-w-7xl space-y-6 p-6">
      {/* Header KPI Row */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">空间体检与智能分拣看板</h1>
          <p className="mt-1 text-xs text-zinc-400">
            先清「空间浪费重灾区 + 重复图 + 表情包」，再保「高信息量高清美图 + NSFW 精品」
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={() => onJumpTab("pipeline")}
            className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-500"
          >
            扫描新目录 / 运行 AI 打标
          </button>
          <button
            onClick={load}
            className="flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-2 text-xs text-zinc-300 hover:bg-zinc-800"
          >
            <RefreshCw className="h-3.5 w-3.5" /> 刷新
          </button>
        </div>
      </div>

      {/* Top Summary Cards */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span>图库总量</span>
            <HardDrive className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">{(s.total_count || 0).toLocaleString()} 张</div>
          <div className="mt-1 text-xs text-zinc-400">总占用 {formatBytes(s.total_bytes || 0)} · 坏图 {s.corrupted_count || 0}</div>
        </div>

        <div className="rounded-xl border border-emerald-500/20 bg-emerald-950/15 p-4">
          <div className="flex items-center justify-between text-xs text-emerald-300">
            <span>已标记保留</span>
            <CheckCircle2 className="h-4 w-4" />
          </div>
          <div className="mt-2 text-2xl font-bold text-emerald-200">{(statusMap.keep?.count || 0).toLocaleString()} 张</div>
          <div className="mt-1 text-xs text-emerald-400/80">约 {formatBytes(statusMap.keep?.bytes || 0)}（可双通道归档导出）</div>
        </div>

        <div className="rounded-xl border border-rose-500/20 bg-rose-950/15 p-4">
          <div className="flex items-center justify-between text-xs text-rose-300">
            <span>已标记待清理</span>
            <Trash2 className="h-4 w-4" />
          </div>
          <div className="mt-2 text-2xl font-bold text-rose-200">{(statusMap.trash?.count || 0).toLocaleString()} 张</div>
          <div className="mt-1 text-xs text-rose-400/80">预计释放 {formatBytes(statusMap.trash?.bytes || 0)}</div>
        </div>

        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="text-xs text-zinc-400">AI 流水线完成度</div>
          <div className="mt-2 grid grid-cols-2 gap-1.5 text-[11px]">
            <div className="rounded bg-zinc-950 px-2 py-1 text-zinc-300">向量: {(s.embedded_count || 0).toLocaleString()}</div>
            <div className="rounded bg-zinc-950 px-2 py-1 text-zinc-300">WD14: {(s.wd14_count || 0).toLocaleString()}</div>
            <div className="rounded bg-zinc-950 px-2 py-1 text-zinc-300">3D分级: {(s.nsfw3d_count || 0).toLocaleString()}</div>
            <div className="rounded bg-zinc-950 px-2 py-1 text-zinc-300">聚类: {(s.clustered_count || 0).toLocaleString()}</div>
          </div>
        </div>
      </div>

      {/* Empty State CTA */}
      {(s.total_count || 0) === 0 && (
        <div className="rounded-xl border border-dashed border-indigo-500/40 bg-indigo-950/10 p-8 text-center">
          <div className="text-base font-semibold text-indigo-200">当前图库为空 — 先扫描你的新版 QQ 图片目录吧！</div>
          <p className="mt-2 text-xs text-zinc-400">
            支持自动探测远端电脑的 NTQQ `Pic` 目录，全程只读扫描，先通过规则和信息量/虚胖度算法快速建立极速图库。
          </p>
          <button
            onClick={() => onJumpTab("pipeline")}
            className="mt-4 rounded-lg bg-indigo-600 px-5 py-2 text-sm font-medium text-white hover:bg-indigo-500"
          >
            前往「扫描与引擎」开始扫描
          </button>
        </div>
      )}

      {/* Smart Presets Grid */}
      <div>
        <h2 className="mb-3 text-sm font-semibold text-zinc-200">六大智能分拣快捷入口</h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {presetCards.map((c) => {
            const Icon = c.icon;
            return (
              <div key={c.key} className={`flex flex-col justify-between rounded-xl border p-4 transition ${c.accent}`}>
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-zinc-100">{c.title}</span>
                    <Icon className="h-4 w-4 text-zinc-400" />
                  </div>
                  <p className="mt-1 text-xs text-zinc-400">{c.desc}</p>
                  <div className="mt-3 flex items-baseline gap-2">
                    <span className="text-xl font-bold text-white">{c.count.toLocaleString()} 张</span>
                    <span className="text-xs text-zinc-400">({formatBytes(c.bytes)})</span>
                  </div>
                </div>
                <div className="mt-4 flex items-center gap-2">
                  <button
                    onClick={() => onJumpGallery(c.filter)}
                    className="flex flex-1 items-center justify-center gap-1 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700"
                  >
                    浏览筛选 <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                  {c.count > 0 && (
                    <button
                      onClick={() => quickMarkPreset(c.key, c.actionStatus, c.title)}
                      className={`rounded-lg px-3 py-1.5 text-xs font-medium text-white ${
                        c.actionStatus === "trash"
                          ? "bg-rose-600/80 hover:bg-rose-500"
                          : "bg-emerald-600/80 hover:bg-emerald-500"
                      }`}
                    >
                      {c.actionText}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Category Space Breakdown & 4-Level NSFW Table */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
          <h3 className="mb-3 text-sm font-semibold text-zinc-200">各类别硬盘占用 vs 数量分布</h3>
          <div className="space-y-2.5">
            {(data?.by_category || []).map((row: any) => {
              const pct = Math.min(100, (row.bytes / totalBytes) * 100);
              return (
                <button
                  key={row.primary_category}
                  onClick={() => onJumpGallery({ categories: [row.primary_category] })}
                  className="block w-full rounded-lg p-1.5 text-left hover:bg-zinc-800/70"
                >
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-zinc-200">
                      {CATEGORY_LABELS[row.primary_category] || row.primary_category}
                    </span>
                    <span className="text-zinc-400">
                      {row.count.toLocaleString()} 张 · <strong className="text-zinc-200">{formatBytes(row.bytes)}</strong> ({pct.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="mt-1 h-2 overflow-hidden rounded-full bg-zinc-800">
                    <div className="h-full rounded-full bg-indigo-500" style={{ width: `${Math.max(1.5, pct)}%` }} />
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
          <h3 className="mb-3 text-sm font-semibold text-zinc-200">四级尺度 & 载体（2D / 3D）分布</h3>
          <div className="space-y-2">
            {(data?.by_nsfw || []).map((row: any, idx: number) => {
              const info = NSFW_RATING_LABELS[row.nsfw_rating] || NSFW_RATING_LABELS.general;
              return (
                <button
                  key={`${row.nsfw_rating}-${row.nsfw_medium}-${idx}`}
                  onClick={() =>
                    onJumpGallery({
                      nsfw_ratings: [row.nsfw_rating],
                      nsfw_mediums: row.nsfw_medium && row.nsfw_medium !== "none" ? [row.nsfw_medium] : undefined,
                    })
                  }
                  className="flex w-full items-center justify-between rounded-lg border border-zinc-800/80 bg-zinc-950/60 px-3 py-2 text-xs hover:border-zinc-700"
                >
                  <div className="flex items-center gap-2">
                    <span className={`rounded border px-2 py-0.5 text-[11px] font-medium ${info.color}`}>{info.label}</span>
                    {row.nsfw_medium && row.nsfw_medium !== "none" && (
                      <span className="text-zinc-400">{NSFW_MEDIUM_LABELS[row.nsfw_medium] || row.nsfw_medium}</span>
                    )}
                  </div>
                  <span className="text-zinc-300">
                    {row.count.toLocaleString()} 张 · {formatBytes(row.bytes)}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
