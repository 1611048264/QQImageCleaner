import React, { useEffect, useState } from "react";
import { Layers, Copy, Check, Trash2, ArrowRight, ChevronLeft, ChevronRight, EyeOff } from "lucide-react";
import { apiFetch, thumbUrl } from "../api";
import { LightboxModal } from "../components/LightboxModal";
import { CATEGORY_LABELS, formatBytes, isNsfwRating } from "../types";

interface Props {
  privacyMode: boolean;
  onOpenClusterInGallery: (clusterId: number) => void;
  onOpenDupGroupInGallery: (dupGroupId: number) => void;
}

const CLUSTERS_PAGE_SIZE_KEY = "qqvault_clusters_page_size";
const CLUSTERS_PAGE_SIZE_OPTIONS = [12, 18, 36, 60, 100] as const;

export const ClustersPage: React.FC<Props> = ({ privacyMode, onOpenClusterInGallery, onOpenDupGroupInGallery }) => {
  const [mode, setMode] = useState<"clusters" | "duplicates">("clusters");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem(CLUSTERS_PAGE_SIZE_KEY));
      if (CLUSTERS_PAGE_SIZE_OPTIONS.includes(saved as (typeof CLUSTERS_PAGE_SIZE_OPTIONS)[number])) {
        return saved;
      }
    } catch {
      // ignore storage errors
    }
    return 18;
  });
  const [data, setData] = useState<any>({ total: 0, items: [] });
  const [loading, setLoading] = useState(false);
  const [lightboxId, setLightboxId] = useState<number | null>(null);

  const handlePageSizeChange = (nextSize: number) => {
    setPageSize(nextSize);
    setPage(1);
    try {
      localStorage.setItem(CLUSTERS_PAGE_SIZE_KEY, String(nextSize));
    } catch {
      // ignore storage errors
    }
  };

  const load = async () => {
    setLoading(true);
    try {
      const url =
        mode === "clusters"
          ? `/api/clusters?page=${page}&page_size=${pageSize}&hide_nsfw=${privacyMode}`
          : `/api/duplicates?page=${page}&page_size=${pageSize}&hide_nsfw=${privacyMode}`;
      const res = await apiFetch(url);
      setData(res);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [mode, page, pageSize, privacyMode]);

  const markCluster = async (clusterId: number, status: string) => {
    await apiFetch("/api/images/batch-status-filter", {
      method: "POST",
      body: JSON.stringify({ cluster_id: clusterId, status }),
    });
    load();
  };

  const markDupTrash = async (dupGroupId: number) => {
    await apiFetch("/api/images/batch-status-filter", {
      method: "POST",
      body: JSON.stringify({ dup_group_id: dupGroupId, status: "trash", keep_primary_in_dup: true }),
    });
    load();
  };

  const totalPages = Math.max(1, Math.ceil((data.total || 0) / pageSize));

  return (
    <div className="mx-auto max-w-7xl space-y-5 p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-white">相似簇批量清理 & 重复图治理</h1>
          <p className="mt-1 text-xs text-zinc-400">
            相似表情包、连拍照片、同一游戏截图会自动抱团——一次操作处理一整批，效率提升百倍
          </p>
        </div>
        <div className="flex rounded-lg border border-zinc-800 bg-zinc-900 p-1 text-xs">
          <button
            onClick={() => { setMode("clusters"); setPage(1); }}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium ${
              mode === "clusters" ? "bg-indigo-600 text-white" : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Layers className="h-3.5 w-3.5" /> 视觉相似簇
          </button>
          <button
            onClick={() => { setMode("duplicates"); setPage(1); }}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium ${
              mode === "duplicates" ? "bg-indigo-600 text-white" : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <Copy className="h-3.5 w-3.5" /> 精确 / 近似重复组
          </button>
        </div>
      </div>

      {loading ? (
        <div className="py-16 text-center text-sm text-zinc-500">正在加载分组...</div>
      ) : (data.items || []).length === 0 ? (
        <div className="rounded-xl border border-dashed border-zinc-800 p-12 text-center text-sm text-zinc-500">
          {mode === "clusters"
            ? "暂无聚类结果，请先在「扫描与引擎」完成特征提取并点击「执行相似聚类」"
            : "当前未发现重复图片组"}
        </div>
      ) : mode === "clusters" ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {data.items.map((g: any) => (
            <div key={g.cluster_id} className="flex flex-col rounded-xl border border-zinc-800 bg-zinc-900/70 p-3">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-semibold text-zinc-100">
                  簇 #{g.cluster_id} · {CATEGORY_LABELS[g.sample_category] || g.sample_category}
                </span>
                <span className="text-zinc-400">
                  {g.count} 张 · {formatBytes(g.total_bytes)}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {(g.preview_ids || []).map((pid: number) => (
                  <img key={pid} src={thumbUrl(pid)} className="h-24 w-full rounded-lg bg-zinc-950 object-cover" loading="lazy" />
                ))}
              </div>
              <div className="mt-2.5 flex items-center justify-between text-[11px] text-zinc-400">
                <span>均信息 {g.avg_info} · 均美观 {g.avg_aesthetic}</span>
                <span>留 {g.keep_count} / 删 {g.trash_count}</span>
              </div>
              <div className="mt-3 flex gap-1.5 text-xs">
                <button
                  onClick={() => onOpenClusterInGallery(g.cluster_id)}
                  className="flex flex-1 items-center justify-center gap-1 rounded-lg bg-zinc-800 py-1.5 text-zinc-200 hover:bg-zinc-700"
                >
                  查看明细 <ArrowRight className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => markCluster(g.cluster_id, "keep")}
                  className="flex items-center gap-1 rounded-lg bg-emerald-600/80 px-2.5 py-1.5 text-white hover:bg-emerald-500"
                >
                  <Check className="h-3.5 w-3.5" /> 全留
                </button>
                <button
                  onClick={() => markCluster(g.cluster_id, "trash")}
                  className="flex items-center gap-1 rounded-lg bg-rose-600/80 px-2.5 py-1.5 text-white hover:bg-rose-500"
                >
                  <Trash2 className="h-3.5 w-3.5" /> 全删
                </button>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {data.items.map((g: any) => (
            <div key={g.dup_group_id} className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-semibold text-zinc-100">重复组 #{g.dup_group_id}（{g.count} 张）</span>
                <span className="text-amber-300">可释放 {formatBytes(g.reclaimable_bytes)}</span>
              </div>
              <div className="grid grid-cols-4 gap-2">
                {(g.members || []).map((m: any) => {
                  const blur = privacyMode && isNsfwRating(m.nsfw_rating);
                  return (
                    <div
                      key={m.id}
                      onClick={() => setLightboxId(m.id)}
                      className="cursor-pointer overflow-hidden rounded-lg border border-zinc-800 bg-zinc-950 transition hover:border-indigo-500"
                      title="点击放大查看详情"
                    >
                      <div className="relative h-24 w-full">
                        <img
                          src={thumbUrl(m.id)}
                          className={`h-full w-full object-cover ${blur ? "blur-xl brightness-50" : ""}`}
                          loading="lazy"
                        />
                        {blur && <EyeOff className="absolute left-1/2 top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 text-rose-300" />}
                      </div>
                      <div className="p-1 text-[10px]">
                        <div className={m.is_primary_in_dup ? "font-semibold text-emerald-400" : "text-rose-400"}>
                          {m.is_primary_in_dup ? "★ 保留主图" : "重复副本"}
                        </div>
                        <div className="text-zinc-400">
                          {m.width}×{m.height} · {formatBytes(m.file_size)}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="mt-3 flex gap-2">
                <button
                  onClick={() => onOpenDupGroupInGallery(g.dup_group_id)}
                  className="flex flex-1 items-center justify-center gap-1 rounded-lg bg-zinc-800 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700"
                >
                  查看组内全部 ({g.count} 张) <ArrowRight className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => markDupTrash(g.dup_group_id)}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-rose-600/80 py-1.5 text-xs font-medium text-white hover:bg-rose-500"
                >
                  <Trash2 className="h-3.5 w-3.5" /> 仅留主图，删其余副本
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Pagination */}
      <div className="flex flex-wrap items-center justify-center gap-3 text-xs">
        <label className="flex items-center gap-1.5 text-zinc-400">
          <span>每页</span>
          <select
            value={pageSize}
            onChange={(e) => handlePageSizeChange(Number(e.target.value))}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
          >
            {CLUSTERS_PAGE_SIZE_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {opt} 组
              </option>
            ))}
          </select>
        </label>
        <button
          disabled={page <= 1}
          onClick={() => setPage((p) => p - 1)}
          className="flex items-center gap-1 rounded bg-zinc-800 px-3 py-1.5 text-zinc-200 disabled:opacity-40"
        >
          <ChevronLeft className="h-3.5 w-3.5" /> 上一页
        </button>
        <span className="text-zinc-400">
          第 {page} / {totalPages} 页 (共 {data.total || 0} 组)
        </span>
        <button
          disabled={page >= totalPages}
          onClick={() => setPage((p) => p + 1)}
          className="flex items-center gap-1 rounded bg-zinc-800 px-3 py-1.5 text-zinc-200 disabled:opacity-40"
        >
          下一页 <ChevronRight className="h-3.5 w-3.5" />
        </button>
      </div>

      <LightboxModal
        imageId={lightboxId}
        onClose={() => setLightboxId(null)}
        onSelectImageId={(id) => setLightboxId(id)}
        onStatusChanged={() => load()}
      />
    </div>
  );
};
