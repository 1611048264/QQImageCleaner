import React, { useEffect, useState } from "react";
import { Play, Save, SlidersHorizontal, Sparkles } from "lucide-react";
import { apiFetch } from "../api";
import { JobState, LaneState } from "../types";

export interface ClusterParams {
  k_mode: "auto" | "fixed" | "target_size";
  n_clusters: number;
  target_cluster_size: number;
  dino_weight: number;
  size_weight: number;
  time_weight: number;
  merge_enabled: boolean;
  merge_threshold: number;
  merge_linkage: "average" | "complete" | "single";
  min_member_sim: number;
  within_category: boolean;
  skip_junk_tiny: boolean;
  only_unreviewed: boolean;
  kmeans_n_init: number;
}

const DEFAULT_PARAMS: ClusterParams = {
  k_mode: "auto",
  n_clusters: 300,
  target_cluster_size: 80,
  dino_weight: 0.45,
  size_weight: 0.0,
  time_weight: 0.0,
  merge_enabled: true,
  merge_threshold: 0.78,
  merge_linkage: "average",
  min_member_sim: 0.0,
  within_category: false,
  skip_junk_tiny: false,
  only_unreviewed: false,
  kmeans_n_init: 3,
};

interface PresetItem {
  id: string;
  label: string;
  desc: string;
  patch: Partial<ClusterParams>;
}

const PRESETS: PresetItem[] = [
  {
    id: "strong_merge",
    label: "防拆散 · 强合并",
    desc: "重点解决相似图被分在不同簇（合并阈值 0.72 + 外观融合 50%）",
    patch: {
      k_mode: "auto",
      dino_weight: 0.5,
      size_weight: 0.0,
      time_weight: 0.0,
      merge_enabled: true,
      merge_threshold: 0.72,
      merge_linkage: "average",
      min_member_sim: 0.0,
      within_category: false,
    },
  },
  {
    id: "balanced",
    label: "均衡推荐",
    desc: "兼顾合并拆散与簇纯度（阈值 0.78 + 语义/外观均衡）",
    patch: {
      k_mode: "auto",
      dino_weight: 0.45,
      size_weight: 0.0,
      time_weight: 0.0,
      merge_enabled: true,
      merge_threshold: 0.78,
      merge_linkage: "average",
      min_member_sim: 0.0,
      within_category: false,
    },
  },
  {
    id: "split_by_size",
    label: "按尺寸/横竖屏分层",
    desc: "融入 25% 宽高比例特征，自动把手机竖屏截图、16:9 横屏壁纸和方形表情包分开成簇",
    patch: {
      k_mode: "auto",
      dino_weight: 0.45,
      size_weight: 0.25,
      time_weight: 0.0,
      merge_enabled: true,
      merge_threshold: 0.78,
      merge_linkage: "average",
      min_member_sim: 0.0,
      within_category: false,
    },
  },
  {
    id: "split_by_time",
    label: "按修改时间/连拍分段",
    desc: "融入 25% 修改时间邻近权重，把同一时期/同一天的连拍照片和批量截图更紧密地聚在一起",
    patch: {
      k_mode: "auto",
      dino_weight: 0.45,
      size_weight: 0.0,
      time_weight: 0.25,
      merge_enabled: true,
      merge_threshold: 0.78,
      merge_linkage: "average",
      min_member_sim: 0.0,
      within_category: false,
    },
  },
  {
    id: "strict_pure",
    label: "高纯度 · 细分组",
    desc: "严格防混图、过滤离群杂图（全连接 0.85 + 期望 40 张/簇）",
    patch: {
      k_mode: "target_size",
      target_cluster_size: 40,
      dino_weight: 0.55,
      size_weight: 0.1,
      time_weight: 0.0,
      merge_enabled: true,
      merge_threshold: 0.85,
      merge_linkage: "complete",
      min_member_sim: 0.55,
      within_category: false,
    },
  },
  {
    id: "pure_kmeans",
    label: "纯 KMeans（不合并）",
    desc: "关闭质心合并，仅按初始簇数 k 划分",
    patch: {
      k_mode: "auto",
      dino_weight: 0.45,
      size_weight: 0.0,
      time_weight: 0.0,
      merge_enabled: false,
      merge_threshold: 0.78,
      merge_linkage: "average",
      min_member_sim: 0.0,
    },
  },
];

interface Props {
  job?: JobState;
  onRefreshJob?: () => void;
  compact?: boolean;
  onClose?: () => void;
}

export const ClusterParamsPanel: React.FC<Props> = ({ job, onRefreshJob, compact = false, onClose }) => {
  const [params, setParams] = useState<ClusterParams>(DEFAULT_PARAMS);
  const [vecCount, setVecCount] = useState<number>(0);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [saving, setSaving] = useState<boolean>(false);
  const [notice, setNotice] = useState<string>("");

  useEffect(() => {
    let alive = true;
    apiFetch("/api/system/info")
      .then((res) => {
        if (!alive) return;
        const c = res?.config || {};
        setVecCount(Number(res?.storage?.vectors?.count || 0));
        const mt = typeof c.cluster_merge_threshold === "number" ? c.cluster_merge_threshold : 0.78;
        setParams({
          k_mode: c.cluster_k_mode === "fixed" || c.cluster_k_mode === "target_size" ? c.cluster_k_mode : "auto",
          n_clusters: Number(c.cluster_n_clusters) > 0 ? Number(c.cluster_n_clusters) : 300,
          target_cluster_size: Number(c.cluster_target_size) >= 2 ? Number(c.cluster_target_size) : 80,
          dino_weight: typeof c.cluster_dino_weight === "number" ? c.cluster_dino_weight : 0.45,
          size_weight: typeof c.cluster_size_weight === "number" ? c.cluster_size_weight : 0.0,
          time_weight: typeof c.cluster_time_weight === "number" ? c.cluster_time_weight : 0.0,
          merge_enabled: mt > 0 && mt < 1,
          merge_threshold: mt > 0 && mt < 1 ? mt : 0.78,
          merge_linkage:
            c.cluster_merge_linkage === "complete" || c.cluster_merge_linkage === "single"
              ? c.cluster_merge_linkage
              : "average",
          min_member_sim: typeof c.cluster_min_member_sim === "number" ? c.cluster_min_member_sim : 0.0,
          within_category: !!c.cluster_within_category,
          skip_junk_tiny: !!c.cluster_skip_junk_tiny,
          only_unreviewed: !!c.cluster_only_unreviewed,
          kmeans_n_init: Number(c.cluster_kmeans_n_init) >= 1 ? Number(c.cluster_kmeans_n_init) : 3,
        });
      })
      .catch(() => {
        // ignore
      });
    return () => {
      alive = false;
    };
  }, []);

  const gpuLane: LaneState | undefined = job?.lanes?.gpu || job;
  const gpuBusy = gpuLane?.status === "running" || gpuLane?.status === "paused";
  const clusterDoneMsg =
    gpuLane?.kind === "cluster" && (gpuLane.status === "done" || gpuLane.status === "running")
      ? gpuLane.progress?.message
      : "";

  const estimatedInitialK = (() => {
    if (vecCount < 2) return 0;
    if (params.k_mode === "fixed") return Math.max(2, Math.min(5000, params.n_clusters || 100, vecCount));
    if (params.k_mode === "target_size") {
      return Math.max(2, Math.min(5000, Math.round(vecCount / Math.max(2, params.target_cluster_size || 80)), vecCount));
    }
    return Math.max(4, Math.min(2000, Math.floor(Math.sqrt(vecCount) * 1.4), vecCount));
  })();

  const buildPayload = () => ({
    k_mode: params.k_mode,
    n_clusters: params.k_mode === "fixed" ? Math.max(2, Math.min(5000, Number(params.n_clusters) || 100)) : 0,
    target_cluster_size: Math.max(2, Math.min(50000, Number(params.target_cluster_size) || 80)),
    dino_weight: Number(params.dino_weight.toFixed(2)),
    size_weight: Number(params.size_weight.toFixed(2)),
    time_weight: Number(params.time_weight.toFixed(2)),
    merge_threshold: params.merge_enabled ? Number(params.merge_threshold.toFixed(2)) : 0,
    merge_linkage: params.merge_linkage,
    min_member_sim: Number(params.min_member_sim.toFixed(2)),
    within_category: params.within_category,
    skip_junk_tiny: params.skip_junk_tiny,
    only_unreviewed: params.only_unreviewed,
    kmeans_n_init: Math.max(1, Math.min(10, Number(params.kmeans_n_init) || 3)),
    save_as_default: true,
  });

  const handleRunCluster = async () => {
    setSubmitting(true);
    setNotice("");
    try {
      await apiFetch("/api/pipeline/cluster", {
        method: "POST",
        body: JSON.stringify(buildPayload()),
      });
      setNotice("已启动重新聚类任务（几秒内完成，完成后自动刷新列表）");
      onRefreshJob?.();
    } catch (e: any) {
      alert(e.message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleSaveOnly = async () => {
    setSaving(true);
    setNotice("");
    try {
      const p = buildPayload();
      await apiFetch("/api/system/config", {
        method: "POST",
        body: JSON.stringify({
          cluster_k_mode: p.k_mode,
          cluster_n_clusters: p.n_clusters,
          cluster_target_size: p.target_cluster_size,
          cluster_dino_weight: p.dino_weight,
          cluster_size_weight: p.size_weight,
          cluster_time_weight: p.time_weight,
          cluster_merge_threshold: p.merge_threshold,
          cluster_merge_linkage: p.merge_linkage,
          cluster_min_member_sim: p.min_member_sim,
          cluster_within_category: p.within_category,
          cluster_skip_junk_tiny: p.skip_junk_tiny,
          cluster_only_unreviewed: p.only_unreviewed,
          cluster_kmeans_n_init: p.kmeans_n_init,
        }),
      });
      setNotice("聚类参数已保存为默认配置（一键合批流水线也会采用此配置）");
    } catch (e: any) {
      alert(e.message);
    } finally {
      setSaving(false);
    }
  };

  const siglipPct = Math.round((1 - params.dino_weight) * 100);
  const dinoPct = 100 - siglipPct;

  return (
    <div
      className={`rounded-xl border border-indigo-500/35 bg-zinc-900/90 text-xs ${
        compact ? "space-y-3 p-3.5" : "space-y-3.5 p-4"
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 font-semibold text-zinc-100">
          <SlidersHorizontal className="h-4 w-4 text-indigo-400" />
          <span>视觉相似聚类详细参数（无需重提向量，秒级重聚）</span>
          {vecCount > 0 && (
            <span className="rounded bg-zinc-800 px-2 py-0.5 text-[11px] font-normal text-zinc-300">
              当前向量库 {vecCount.toLocaleString()} 张 · 预计初始 {estimatedInitialK} 簇
            </span>
          )}
        </div>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            className="rounded px-2 py-0.5 text-[11px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
          >
            收起
          </button>
        )}
      </div>

      {/* Presets */}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="flex items-center gap-1 text-[11px] text-zinc-400">
          <Sparkles className="h-3 w-3 text-amber-400" /> 快捷预设:
        </span>
        {PRESETS.map((pr) => (
          <button
            key={pr.id}
            type="button"
            title={pr.desc}
            onClick={() => setParams((prev) => ({ ...prev, ...pr.patch }))}
            className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[11px] text-zinc-200 hover:border-indigo-500 hover:bg-indigo-600/20"
          >
            {pr.label}
          </button>
        ))}
      </div>

      {/* Detailed Controls Grid */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
        {/* 1. Merge Threshold (Core Anti-Splitting Control) */}
        <div className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
          <div className="flex items-center justify-between">
            <label className="flex cursor-pointer items-center gap-1.5 font-medium text-zinc-200">
              <input
                type="checkbox"
                checked={params.merge_enabled}
                onChange={(e) => setParams({ ...params, merge_enabled: e.target.checked })}
                className="accent-indigo-500"
              />
              <span>相似子簇自动合并</span>
            </label>
            <span className="font-mono text-indigo-300">
              {params.merge_enabled ? `阈值 ≥ ${params.merge_threshold.toFixed(2)}` : "已关闭"}
            </span>
          </div>
          <input
            type="range"
            min={0.5}
            max={0.95}
            step={0.01}
            disabled={!params.merge_enabled}
            value={params.merge_threshold}
            onChange={(e) => setParams({ ...params, merge_threshold: Number(e.target.value) })}
            className="w-full accent-indigo-500 disabled:opacity-40"
          />
          <div className="flex justify-between text-[10px] text-zinc-500">
            <span>0.50 极宽松合并</span>
            <span>0.75~0.80 推荐</span>
            <span>0.95 极严格</span>
          </div>
          <p className="text-[10px] leading-relaxed text-zinc-400">
            相似图被拆散时调低此阈值（如 0.70~0.76）；若不同内容混在一起则调高（如 0.84~0.90）。
          </p>
        </div>

        {/* 2. Merge Linkage Strategy */}
        <div className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
          <div className="flex items-center justify-between font-medium text-zinc-200">
            <span>合并连接策略</span>
            <span className="text-[10px] text-zinc-400">控制合并严格度</span>
          </div>
          <select
            disabled={!params.merge_enabled}
            value={params.merge_linkage}
            onChange={(e) =>
              setParams({ ...params, merge_linkage: e.target.value as "average" | "complete" | "single" })
            }
            className="w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100 disabled:opacity-40"
          >
            <option value="average">均值连接 (average · 推荐，防雪崩误合并)</option>
            <option value="complete">严格全连接 (complete · 纯度最高，绝不混图)</option>
            <option value="single">宽松链式 (single · 适合连拍/渐变长系列)</option>
          </select>
          <p className="text-[10px] leading-relaxed text-zinc-400">
            若同一系列渐变图仍分散在多个簇，可尝试「宽松链式」；若出现大杂烩簇请用「严格全连接」。
          </p>
        </div>

        {/* 3. SigLIP2 + DINOv2 Feature Fusion */}
        <div className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
          <div className="flex items-center justify-between font-medium text-zinc-200">
            <span>视觉特征融合比例</span>
            <span className="font-mono text-[11px] text-emerald-300">
              语义 {siglipPct}% / 外观 {dinoPct}%
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={params.dino_weight}
            onChange={(e) => setParams({ ...params, dino_weight: Number(e.target.value) })}
            className="w-full accent-emerald-500"
          />
          <div className="flex justify-between text-[10px] text-zinc-500">
            <span>纯 SigLIP2 语义</span>
            <span>50/50 融合</span>
            <span>纯 DINOv2 外观</span>
          </div>
          <p className="text-[10px] leading-relaxed text-zinc-400">
            表情包换字/同角色/同画风/同界面建议拉高 DINOv2（50%~75%）；按主题概念归类偏 SigLIP2。
          </p>
        </div>

        {/* 4. Initial Cluster Granularity */}
        <div className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
          <div className="flex items-center justify-between font-medium text-zinc-200">
            <span>初始粗聚规模</span>
            <span className="text-[10px] text-zinc-400">合并前的初始切分数</span>
          </div>
          <div className="flex gap-1.5">
            <select
              value={params.k_mode}
              onChange={(e) =>
                setParams({ ...params, k_mode: e.target.value as "auto" | "fixed" | "target_size" })
              }
              className="flex-1 rounded border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100"
            >
              <option value="auto">自动公式 (1.4×√N)</option>
              <option value="target_size">按期望每簇平均张数</option>
              <option value="fixed">手动指定初始簇数 k</option>
            </select>
            {params.k_mode === "target_size" && (
              <input
                type="number"
                min={2}
                max={50000}
                value={params.target_cluster_size}
                onChange={(e) => setParams({ ...params, target_cluster_size: Number(e.target.value) })}
                className="w-24 rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
                title="期望每簇平均张数"
                placeholder="张/簇"
              />
            )}
            {params.k_mode === "fixed" && (
              <input
                type="number"
                min={2}
                max={5000}
                value={params.n_clusters}
                onChange={(e) => setParams({ ...params, n_clusters: Number(e.target.value) })}
                className="w-24 rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
                title="初始 KMeans 簇数 k (2~5000)"
                placeholder="簇数 k"
              />
            )}
          </div>
          <p className="text-[10px] leading-relaxed text-zinc-400">
            配合自动合并时，初始簇数略多一些（先细切再按相似度合并）边界最干净；关闭合并时越小越粗。
          </p>
        </div>

        {/* 5. Outlier Member Pruning */}
        <div className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
          <div className="flex items-center justify-between font-medium text-zinc-200">
            <span>离群杂图过滤阈值</span>
            <span className="font-mono text-amber-300">
              {params.min_member_sim > 0 ? `≥ ${params.min_member_sim.toFixed(2)}` : "不过滤"}
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={0.85}
            step={0.05}
            value={params.min_member_sim}
            onChange={(e) => setParams({ ...params, min_member_sim: Number(e.target.value) })}
            className="w-full accent-amber-500"
          />
          <p className="text-[10px] leading-relaxed text-zinc-400">
            大于 0 时，与所属簇中心余弦相似度低于该值的单图会被移出簇，显著提升大簇纯净度。
          </p>
        </div>

        {/* 6. Scope & Stability Options */}
        <div className="space-y-1.5 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
          <div className="flex items-center justify-between font-medium text-zinc-200">
            <span>隔离范围与稳定度</span>
            <label className="flex items-center gap-1 text-[11px] font-normal text-zinc-400">
              <span>迭代次数</span>
              <select
                value={params.kmeans_n_init}
                onChange={(e) => setParams({ ...params, kmeans_n_init: Number(e.target.value) })}
                className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[11px] text-zinc-200"
              >
                <option value={1}>1 (最快)</option>
                <option value={3}>3 (推荐)</option>
                <option value={5}>5 (更稳)</option>
              </select>
            </label>
          </div>
          <div className="space-y-1 pt-0.5 text-[11px] text-zinc-300">
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={params.within_category}
                onChange={(e) => setParams({ ...params, within_category: e.target.checked })}
                className="accent-indigo-500"
              />
              <span>按图像大类隔离（动漫/实拍/截图不跨类合并）</span>
            </label>
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={params.skip_junk_tiny}
                onChange={(e) => setParams({ ...params, skip_junk_tiny: e.target.checked })}
                className="accent-indigo-500"
              />
              <span>跳过极小碎片图（junk_tiny 不参与聚类）</span>
            </label>
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={params.only_unreviewed}
                onChange={(e) => setParams({ ...params, only_unreviewed: e.target.checked })}
                className="accent-indigo-500"
              />
              <span>仅对「未审核」图片重新聚类</span>
            </label>
          </div>
        </div>

        {/* 7 & 8. Auxiliary Geometry (X/Y) & Modification Time (mtime) Weights */}
        <div className="grid grid-cols-1 gap-3 md:col-span-2 md:grid-cols-2 xl:col-span-3">
          <div className="space-y-1.5 rounded-lg border border-sky-500/25 bg-sky-950/15 p-2.5">
            <div className="flex flex-wrap items-center justify-between gap-1 font-medium text-zinc-200">
              <span>图片尺寸 / 比例权重 (X/Y)</span>
              <div className="flex items-center gap-1">
                {[
                  [0, "0%"],
                  [0.15, "15%"],
                  [0.25, "25%"],
                  [0.4, "40%"],
                ].map(([val, lbl]) => (
                  <button
                    key={String(val)}
                    type="button"
                    onClick={() => setParams({ ...params, size_weight: Number(val) })}
                    className={`rounded px-1.5 py-0.5 text-[10px] ${
                      Math.abs(params.size_weight - Number(val)) < 0.01
                        ? "bg-sky-600 text-white"
                        : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
                <span className="ml-0.5 font-mono text-sky-300">
                  {params.size_weight <= 0.001 ? "关" : `${Math.round(params.size_weight * 100)}%`}
                </span>
              </div>
            </div>
            <input
              type="range"
              min={0}
              max={0.55}
              step={0.05}
              value={params.size_weight}
              onChange={(e) => setParams({ ...params, size_weight: Number(e.target.value) })}
              className="w-full accent-sky-500"
            />
            <p className="text-[10px] leading-relaxed text-zinc-400">
              调高后手机竖屏截图（1080×2400）、16:9 横屏游戏壁纸与方形表情包自动分开成簇。
            </p>
          </div>

          <div className="space-y-1.5 rounded-lg border border-amber-500/25 bg-amber-950/15 p-2.5">
            <div className="flex flex-wrap items-center justify-between gap-1 font-medium text-zinc-200">
              <span>修改时间邻近权重 (mtime)</span>
              <div className="flex items-center gap-1">
                {[
                  [0, "0%"],
                  [0.15, "15%"],
                  [0.25, "25%"],
                  [0.4, "40%"],
                ].map(([val, lbl]) => (
                  <button
                    key={String(val)}
                    type="button"
                    onClick={() => setParams({ ...params, time_weight: Number(val) })}
                    className={`rounded px-1.5 py-0.5 text-[10px] ${
                      Math.abs(params.time_weight - Number(val)) < 0.01
                        ? "bg-amber-600 text-white"
                        : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
                <span className="ml-0.5 font-mono text-amber-300">
                  {params.time_weight <= 0.001 ? "关" : `${Math.round(params.time_weight * 100)}%`}
                </span>
              </div>
            </div>
            <input
              type="range"
              min={0}
              max={0.55}
              step={0.05}
              value={params.time_weight}
              onChange={(e) => setParams({ ...params, time_weight: Number(e.target.value) })}
              className="w-full accent-amber-500"
            />
            <p className="text-[10px] leading-relaxed text-zinc-400">
              调高后同一时期/同天保存的连拍照片与批量截图会聚拢，不同年代的图片更容易分开。
            </p>
          </div>
        </div>
      </div>

      {/* Action Buttons & Live Diagnostic Output */}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={gpuBusy || submitting}
            onClick={handleRunCluster}
            className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" />
            {gpuBusy ? "GPU/聚类任务运行中..." : "按当前参数立即重新聚类"}
          </button>
          <button
            type="button"
            disabled={saving}
            onClick={handleSaveOnly}
            className="flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
          >
            <Save className="h-3.5 w-3.5" /> 仅保存为默认
          </button>
        </div>

        {(clusterDoneMsg || notice) && (
          <div className="text-[11px] text-emerald-300">{clusterDoneMsg || notice}</div>
        )}
      </div>
    </div>
  );
};
