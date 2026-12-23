import React, { useEffect, useRef, useState } from "react";
import {
  Crosshair,
  Plus,
  Upload,
  Trash2,
  Search,
  ThumbsUp,
  ThumbsDown,
  Sparkles,
  Check,
  Scissors,
  EyeOff,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import { apiFetch, sampleItemImgUrl, thumbUrl } from "../api";
import { formatBytes, isNsfwRating, SampleItem, SampleProject, STATUS_LABELS } from "../types";

interface Props {
  privacyMode: boolean;
}

/** Interactive drag-to-box crop selector for each uploaded reference sample. */
const SampleCropCard: React.FC<{
  item: SampleItem;
  onUpdate: (box: [number, number, number, number], useFg: boolean) => void;
  onDelete: () => void;
}> = ({ item, onUpdate, onDelete }) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState<[number, number, number, number]>(item.crop_box || [0, 0, 1, 1]);
  const [useFg, setUseFg] = useState<boolean>(!!item.use_fg_mask);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);

  const relPos = (e: React.MouseEvent) => {
    const rect = containerRef.current!.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return { x, y };
  };

  const onMouseDown = (e: React.MouseEvent) => {
    e.preventDefault();
    const p = relPos(e);
    setDragStart(p);
    setBox([p.x, p.y, p.x, p.y]);
  };

  const onMouseMove = (e: React.MouseEvent) => {
    if (!dragStart) return;
    const p = relPos(e);
    setBox([
      Math.min(dragStart.x, p.x),
      Math.min(dragStart.y, p.y),
      Math.max(dragStart.x, p.x),
      Math.max(dragStart.y, p.y),
    ]);
  };

  const onMouseUp = () => {
    if (!dragStart) return;
    setDragStart(null);
    const [x1, y1, x2, y2] = box;
    const finalBox: [number, number, number, number] =
      x2 - x1 < 0.04 || y2 - y1 < 0.04 ? [0, 0, 1, 1] : [
        Number(x1.toFixed(3)),
        Number(y1.toFixed(3)),
        Number(x2.toFixed(3)),
        Number(y2.toFixed(3)),
      ];
    setBox(finalBox);
    onUpdate(finalBox, useFg);
  };

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900 p-2">
      <div
        ref={containerRef}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={onMouseUp}
        className="relative h-40 w-full cursor-crosshair select-none overflow-hidden rounded-lg bg-zinc-950"
        title="按住鼠标左键拖拽框选图片里的目标物体（单击重置为全图）"
      >
        <img src={sampleItemImgUrl(item.id)} draggable={false} className="h-full w-full object-contain" />
        {/* Drawn Bounding Box Overlay */}
        <div
          style={{
            left: `${box[0] * 100}%`,
            top: `${box[1] * 100}%`,
            width: `${(box[2] - box[0]) * 100}%`,
            height: `${(box[3] - box[1]) * 100}%`,
          }}
          className="pointer-events-none absolute border-2 border-emerald-400 bg-emerald-400/15 shadow"
        />
      </div>
      <div className="mt-2 flex items-center justify-between text-[11px]">
        <label className="flex cursor-pointer items-center gap-1 text-zinc-300">
          <input
            type="checkbox"
            checked={useFg}
            onChange={(e) => {
              setUseFg(e.target.checked);
              onUpdate(box, e.target.checked);
            }}
            className="accent-indigo-500"
          />
          <Scissors className="h-3 w-3 text-indigo-400" /> 自动抠图去背景
        </label>
        <button onClick={onDelete} className="text-zinc-500 hover:text-rose-400" title="删除样本">
          <Trash2 className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
};

const SAMPLE_PAGE_SIZE_KEY = "qqvault_sample_page_size";
const SAMPLE_PAGE_SIZE_OPTIONS = [60, 120, 180, 400, 1000] as const;

export const SampleLabPage: React.FC<Props> = ({ privacyMode }) => {
  const [projects, setProjects] = useState<SampleProject[]>([]);
  const [activeId, setActiveId] = useState<number | null>(null);
  const [newName, setNewName] = useState("");
  const [results, setResults] = useState<any[]>([]);
  const [searchMeta, setSearchMeta] = useState<any>(null);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState("");
  const [minScore, setMinScore] = useState<number>(0.55);
  const [applyWithTag, setApplyWithTag] = useState<boolean>(true);
  const [page, setPage] = useState<number>(1);
  const [pageSize, setPageSize] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem(SAMPLE_PAGE_SIZE_KEY));
      if (SAMPLE_PAGE_SIZE_OPTIONS.includes(saved as (typeof SAMPLE_PAGE_SIZE_OPTIONS)[number])) {
        return saved;
      }
    } catch {
      // ignore storage errors
    }
    return 180;
  });

  const handlePageSizeChange = (nextSize: number) => {
    setPageSize(nextSize);
    setPage(1);
    try {
      localStorage.setItem(SAMPLE_PAGE_SIZE_KEY, String(nextSize));
    } catch {
      // ignore storage errors
    }
  };

  const loadProjects = async () => {
    const res = await apiFetch("/api/samples/projects");
    const list: SampleProject[] = res.projects || [];
    setProjects(list);
    if (activeId === null && list.length > 0) setActiveId(list[0].id);
  };

  useEffect(() => {
    loadProjects();
  }, []);

  const activeProject = projects.find((p) => p.id === activeId) || null;

  const createProject = async () => {
    if (!newName.trim()) return;
    try {
      const res = await apiFetch("/api/samples/projects", {
        method: "POST",
        body: JSON.stringify({ name: newName.trim() }),
      });
      setNewName("");
      await loadProjects();
      setActiveId(res.id);
      setResults([]);
    } catch (e: any) {
      alert(e.message);
    }
  };

  const deleteProject = async (id: number) => {
    if (!window.confirm("确定删除该样本识别任务吗？")) return;
    await apiFetch(`/api/samples/projects/${id}`, { method: "DELETE" });
    setActiveId(null);
    setResults([]);
    loadProjects();
  };

  const uploadSamples = async (files: FileList | null) => {
    if (!files || !activeProject) return;
    for (const f of Array.from(files)) {
      const fd = new FormData();
      fd.append("file", f);
      fd.append("crop_box", "[0,0,1,1]");
      fd.append("use_fg_mask", "false");
      await apiFetch(`/api/samples/projects/${activeProject.id}/items`, {
        method: "POST",
        body: fd,
      });
    }
    loadProjects();
  };

  const runSearch = async (useActiveLearning = true) => {
    if (!activeProject) return;
    setSearching(true);
    setError("");
    try {
      const res = await apiFetch(`/api/samples/projects/${activeProject.id}/search`, {
        method: "POST",
        body: JSON.stringify({ top_k: Math.max(600, pageSize), use_active_learning: useActiveLearning }),
      });
      setResults(res.results || []);
      setSearchMeta(res);
      setPage(1);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setSearching(false);
    }
  };

  const labelHit = async (imageId: number, label: number) => {
    if (!activeProject) return;
    await apiFetch(`/api/samples/projects/${activeProject.id}/label`, {
      method: "POST",
      body: JSON.stringify({ image_id: imageId, label }),
    });
    setResults((prev) => prev.map((r) => (r.id === imageId ? { ...r, sample_label: label } : r)));
    loadProjects();
  };

  const applyHits = async (targetStatus: "keep" | "trash" | "none") => {
    if (!activeProject) return;
    const matchedIds = results.filter((r) => r.match_score >= minScore).map((r) => r.id);
    if (!matchedIds.length) {
      alert("当前分数阈值以上没有图片，请调低阈值");
      return;
    }
    const actionLabel =
      targetStatus === "keep"
        ? "标记为【保留】"
        : targetStatus === "trash"
        ? "标记为【待删/丢弃】"
        : "仅打标签（不改审核状态）";
    const tagHint = applyWithTag || targetStatus === "none" ? `并打上标签 #${activeProject.name}` : "（不打标签）";
    if (
      !window.confirm(
        `将对分数 ≥ ${(minScore * 100).toFixed(0)}% 的 ${matchedIds.length} 张图执行：${actionLabel}${tagHint}，确认？`
      )
    ) {
      return;
    }
    const res = await apiFetch(`/api/samples/projects/${activeProject.id}/apply`, {
      method: "POST",
      body: JSON.stringify({
        image_ids: matchedIds,
        target_status: targetStatus,
        mark_keep: targetStatus === "keep",
        add_tag: targetStatus === "none" ? true : applyWithTag,
      }),
    });
    if (targetStatus === "keep" || targetStatus === "trash") {
      const idSet = new Set(matchedIds);
      setResults((prev) => prev.map((r) => (idSet.has(r.id) ? { ...r, user_status: targetStatus } : r)));
    }
    alert(
      `完成！${res.tagged ? `已打标 ${res.tagged} 张` : "未打标签"}${
        targetStatus === "keep"
          ? `，标记保留 ${res.kept} 张`
          : targetStatus === "trash"
          ? `，标记待删/丢弃 ${res.trashed} 张`
          : ""
      }。`
    );
  };

  const setSingleStatus = async (imageId: number, status: "keep" | "trash" | "unreviewed") => {
    await apiFetch("/api/images/batch-status", {
      method: "POST",
      body: JSON.stringify({ image_ids: [imageId], status }),
    });
    setResults((prev) => prev.map((r) => (r.id === imageId ? { ...r, user_status: status } : r)));
  };

  const filteredResults = results.filter((r) => r.match_score >= minScore);
  const totalPages = Math.max(1, Math.ceil(filteredResults.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pagedResults = filteredResults.slice((safePage - 1) * pageSize, safePage * pageSize);

  return (
    <div className="mx-auto max-w-7xl space-y-5 p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <Crosshair className="h-5 w-5 text-emerald-400" /> 给定样本精准识别实验室（局部框选 + 难负样本微调）
          </h1>
          <p className="mt-1 text-xs text-zinc-400">
            上传 1~20 张样本 → 拖拽框选图片内的目标物体 → 1+4 局部切片召回 → 标几个正/负样本 2 秒重训，百万图精准度拉升至 95%+
          </p>
        </div>
        <div className="flex gap-2">
          <input
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && createProject()}
            placeholder="新建识别目标（如：我家橘猫 / 某角色）"
            className="w-64 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
          />
          <button
            onClick={createProject}
            className="flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
          >
            <Plus className="h-4 w-4" /> 新建任务
          </button>
        </div>
      </div>

      {/* Project Tabs */}
      <div className="flex flex-wrap gap-2">
        {projects.map((p) => (
          <div
            key={p.id}
            onClick={() => {
              setActiveId(p.id);
              setResults([]);
              setSearchMeta(null);
            }}
            className={`flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-1.5 text-xs ${
              p.id === activeId
                ? "border-indigo-500 bg-indigo-600/20 text-indigo-200"
                : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
            }`}
          >
            <span className="font-medium">{p.name}</span>
            <span className="text-[10px] text-zinc-400">
              ({p.items.length} 样本 · +{p.pos_count}/-{p.neg_count})
            </span>
            <button
              onClick={(e) => {
                e.stopPropagation();
                deleteProject(p.id);
              }}
              className="text-zinc-500 hover:text-rose-400"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          </div>
        ))}
      </div>

      {!activeProject ? (
        <div className="rounded-xl border border-dashed border-zinc-800 p-12 text-center text-sm text-zinc-500">
          请在右上角新建一个样本识别目标（例如：特定人物、某只宠物、某动漫角色、某款手办）
        </div>
      ) : (
        <div className="space-y-5">
          {/* Step 1: Sample Upload & Interactive Box Drawing */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-zinc-100">第 1 步：上传参考样本并拖拽框选图内物体</h2>
                <p className="text-[11px] text-zinc-400">直接用鼠标在样本图上拉框选中目标，避免背景干扰；勾选「自动抠图去背景」效果更佳</p>
              </div>
              <div className="flex gap-2">
                <label className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700">
                  <Upload className="h-3.5 w-3.5" /> 上传样本图 (可多选)
                  <input type="file" multiple accept="image/*" className="hidden" onChange={(e) => uploadSamples(e.target.files)} />
                </label>
                <button
                  disabled={searching || activeProject.items.length === 0}
                  onClick={() => runSearch(true)}
                  className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
                >
                  <Search className="h-3.5 w-3.5" />
                  {searching
                    ? "正在精准匹配..."
                    : activeProject.pos_count >= 2 && activeProject.neg_count >= 2
                    ? "2 秒难负样本微调并重排"
                    : "开始 1+4 局部精准搜图"}
                </button>
              </div>
            </div>

            {activeProject.items.length === 0 ? (
              <div className="rounded-lg border border-dashed border-zinc-800 py-8 text-center text-xs text-zinc-500">
                还没有参考样本，点击右上角「上传样本图」添加 1~20 张不同角度的目标图
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-5">
                {activeProject.items.map((it) => (
                  <SampleCropCard
                    key={it.id}
                    item={it}
                    onUpdate={async (box, useFg) => {
                      await apiFetch(`/api/samples/items/${it.id}`, {
                        method: "PATCH",
                        body: JSON.stringify({ crop_box: box, use_fg_mask: useFg }),
                      });
                    }}
                    onDelete={async () => {
                      await apiFetch(`/api/samples/items/${it.id}`, { method: "DELETE" });
                      loadProjects();
                    }}
                  />
                ))}
              </div>
            )}
          </div>

          {error && <div className="rounded-lg bg-rose-500/15 px-4 py-2 text-xs text-rose-300">{error}</div>}

          {/* Step 2 & 3: Active Learning Results & One-Click Apply */}
          {results.length > 0 && (
            <div className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2 text-xs">
                  <Sparkles className="h-4 w-4 text-amber-400" />
                  <span className="font-semibold text-zinc-100">
                    匹配结果：{filteredResults.length} / {results.length} 张
                  </span>
                  {searchMeta?.active_learning_used ? (
                    <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-[11px] text-emerald-300">
                      已启用难负样本专属分类器 (正 {searchMeta.pos_count} / 负 {searchMeta.neg_count})
                    </span>
                  ) : (
                    <span className="text-zinc-400">
                      提示：在下方点选至少 2 张 👍 和 2 张 👎 误报，再点「微调重排」可大幅去误报！
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <label className="flex items-center gap-2 text-zinc-300">
                    置信度阈值: <b>{(minScore * 100).toFixed(0)}%</b>
                    <input
                      type="range"
                      min={0.1}
                      max={0.95}
                      step={0.05}
                      value={minScore}
                      onChange={(e) => {
                        setMinScore(Number(e.target.value));
                        setPage(1);
                      }}
                      className="w-28 accent-indigo-500"
                    />
                  </label>
                  <label className="flex items-center gap-1.5 text-zinc-300">
                    <span>每页</span>
                    <select
                      value={pageSize}
                      onChange={(e) => handlePageSizeChange(Number(e.target.value))}
                      className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
                    >
                      {SAMPLE_PAGE_SIZE_OPTIONS.map((opt) => (
                        <option key={opt} value={opt}>
                          {opt} 张
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="flex cursor-pointer items-center gap-1.5 text-zinc-300">
                    <input
                      type="checkbox"
                      checked={applyWithTag}
                      onChange={(e) => setApplyWithTag(e.target.checked)}
                      className="accent-indigo-500"
                    />
                    <span>同时打标签 #{activeProject.name}</span>
                  </label>
                  <button
                    onClick={() => applyHits("keep")}
                    className="flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
                  >
                    <Check className="h-3.5 w-3.5" /> 阈值以上保留 ({filteredResults.length})
                  </button>
                  <button
                    onClick={() => applyHits("trash")}
                    className="flex items-center gap-1 rounded-lg bg-rose-600 px-3 py-1.5 font-medium text-white hover:bg-rose-500"
                  >
                    <Trash2 className="h-3.5 w-3.5" /> 阈值以上丢弃/待删 ({filteredResults.length})
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-5 lg:grid-cols-6">
                {pagedResults.map((r) => {
                  const blur = privacyMode && isNsfwRating(r.nsfw_rating);
                  return (
                    <div
                      key={r.id}
                      className={`overflow-hidden rounded-xl border bg-zinc-950 ${
                        r.sample_label === 1
                          ? "border-emerald-500 ring-1 ring-emerald-500/40"
                          : r.sample_label === -1
                          ? "border-rose-500 opacity-60"
                          : "border-zinc-800"
                      }`}
                    >
                      <div className="relative h-36 bg-zinc-900">
                        <img
                          src={thumbUrl(r.id)}
                          loading="lazy"
                          className={`h-full w-full object-cover ${blur ? "blur-xl brightness-50" : ""}`}
                        />
                        {blur && <EyeOff className="absolute left-1/2 top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 text-rose-300" />}
                        <span className="absolute left-1.5 top-1.5 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                          {(r.match_score * 100).toFixed(1)}%
                        </span>
                        <span className="absolute right-1.5 top-1.5 rounded bg-indigo-600/80 px-1.5 py-0.5 text-[10px] text-white">
                          {r.best_tile_label}
                        </span>
                        {r.user_status && r.user_status !== "unreviewed" && (
                          <span
                            className={`absolute bottom-1.5 left-1.5 rounded px-1.5 py-0.5 text-[10px] font-medium ${
                              (STATUS_LABELS[r.user_status] || STATUS_LABELS.unreviewed).color
                            }`}
                          >
                            {(STATUS_LABELS[r.user_status] || STATUS_LABELS.unreviewed).label}
                          </span>
                        )}
                      </div>
                      <div className="p-2 text-[10px]">
                        <div className="mb-1.5 flex justify-between text-zinc-400">
                          <span>{r.width}×{r.height}</span>
                          <span>{formatBytes(r.file_size)}</span>
                        </div>
                        <div className="grid grid-cols-2 gap-1">
                          <button
                            onClick={() => labelHit(r.id, r.sample_label === 1 ? 0 : 1)}
                            className={`flex items-center justify-center gap-1 rounded py-1 ${
                              r.sample_label === 1 ? "bg-emerald-600 text-white" : "bg-zinc-800 text-zinc-300 hover:bg-emerald-600/40"
                            }`}
                          >
                            <ThumbsUp className="h-3 w-3" /> 对
                          </button>
                          <button
                            onClick={() => labelHit(r.id, r.sample_label === -1 ? 0 : -1)}
                            className={`flex items-center justify-center gap-1 rounded py-1 ${
                              r.sample_label === -1 ? "bg-rose-600 text-white" : "bg-zinc-800 text-zinc-300 hover:bg-rose-600/40"
                            }`}
                          >
                            <ThumbsDown className="h-3 w-3" /> 误报
                          </button>
                        </div>
                        <div className="mt-1 grid grid-cols-2 gap-1">
                          <button
                            onClick={() => setSingleStatus(r.id, r.user_status === "keep" ? "unreviewed" : "keep")}
                            className={`flex items-center justify-center gap-0.5 rounded py-0.5 ${
                              r.user_status === "keep"
                                ? "bg-emerald-600/90 text-white"
                                : "bg-zinc-900 text-zinc-400 hover:bg-emerald-600/30 hover:text-emerald-200"
                            }`}
                          >
                            <Check className="h-2.5 w-2.5" /> 保留
                          </button>
                          <button
                            onClick={() => setSingleStatus(r.id, r.user_status === "trash" ? "unreviewed" : "trash")}
                            className={`flex items-center justify-center gap-0.5 rounded py-0.5 ${
                              r.user_status === "trash"
                                ? "bg-rose-600/90 text-white"
                                : "bg-zinc-900 text-zinc-400 hover:bg-rose-600/30 hover:text-rose-200"
                            }`}
                          >
                            <Trash2 className="h-2.5 w-2.5" /> 丢弃
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>

              {totalPages > 1 && (
                <div className="flex items-center justify-center gap-3 pt-2 text-xs">
                  <button
                    disabled={safePage <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    className="flex items-center gap-1 rounded bg-zinc-800 px-3 py-1.5 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" /> 上一页
                  </button>
                  <span className="font-mono text-zinc-300">
                    第 {safePage} / {totalPages} 页
                  </span>
                  <button
                    disabled={safePage >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                    className="flex items-center gap-1 rounded bg-zinc-800 px-3 py-1.5 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
                  >
                    下一页 <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
