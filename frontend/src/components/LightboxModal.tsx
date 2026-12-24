import React, { useEffect, useState } from "react";
import {
  X,
  ChevronLeft,
  ChevronRight,
  Check,
  Trash2,
  RotateCcw,
  ExternalLink,
  Plus,
  Sparkles,
  Gauge,
  AlertTriangle,
  Copy,
  FolderOpen,
  Crosshair,
  ThumbsUp,
  ThumbsDown,
} from "lucide-react";
import { apiFetch, originalUrl, previewUrl, thumbUrl } from "../api";
import {
  CATEGORY_LABELS,
  EDITABLE_CATEGORIES,
  formatBytes,
  formatMtime,
  ImageItem,
  NSFW_MEDIUM_LABELS,
  NSFW_RATING_LABELS,
  SampleProject,
  SOURCE_TYPE_LABELS,
  STATUS_LABELS,
} from "../types";

interface Props {
  imageId: number | null;
  onClose: () => void;
  onPrev?: () => void;
  onNext?: () => void;
  onSelectImageId?: (id: number) => void;
  onStatusChanged?: (id: number, status: string) => void;
  onNsfwChanged?: (id: number, rating: string) => void;
  onCategoryChanged?: (id: number, category: string) => void;
  onTagsChanged?: (id: number) => void;
  onFeatureProjectsChanged?: () => void;
}

export const LightboxModal: React.FC<Props> = ({
  imageId,
  onClose,
  onPrev,
  onNext,
  onSelectImageId,
  onStatusChanged,
  onNsfwChanged,
  onCategoryChanged,
  onTagsChanged,
  onFeatureProjectsChanged,
}) => {
  const [detail, setDetail] = useState<ImageItem | null>(null);
  const [newTag, setNewTag] = useState("");
  const [showOriginal, setShowOriginal] = useState(false);
  const [copiedId, setCopiedId] = useState<number | null>(null);
  const [featureProjects, setFeatureProjects] = useState<SampleProject[]>([]);
  const [activeFeatureProjId, setActiveFeatureProjId] = useState<number | "">("");
  const [featureStatusMsg, setFeatureStatusMsg] = useState<string>("");
  const [showNewFeatureInput, setShowNewFeatureInput] = useState<boolean>(false);
  const [newFeatureName, setNewFeatureName] = useState<string>("");

  const loadFeatureProjects = async (preferredId?: number) => {
    try {
      const res = await apiFetch("/api/samples/projects");
      const list: SampleProject[] = res.projects || [];
      setFeatureProjects(list);
      setActiveFeatureProjId((prev) => {
        if (preferredId && list.some((p) => p.id === preferredId)) return preferredId;
        if (prev && list.some((p) => p.id === prev)) return prev;
        try {
          const saved = Number(sessionStorage.getItem("qqvault_active_feature_proj"));
          if (saved && list.some((p) => p.id === saved)) return saved;
        } catch {
          // ignore
        }
        return list.length > 0 ? list[0].id : "";
      });
    } catch {
      // ignore
    }
  };

  const isOpen = imageId != null;
  useEffect(() => {
    if (isOpen) {
      loadFeatureProjects();
    }
  }, [isOpen]);

  const load = async (id: number) => {
    try {
      const d = await apiFetch<ImageItem>(`/api/images/${id}`);
      setDetail(d);
    } catch {
      setDetail(null);
    }
  };

  useEffect(() => {
    if (imageId != null) {
      setShowOriginal(false);
      setFeatureStatusMsg("");
      load(imageId);
    }
  }, [imageId]);

  const setStatus = async (status: string, targetId?: number) => {
    if (!detail) return;
    const tid = targetId ?? detail.id;
    await apiFetch("/api/images/batch-status", {
      method: "POST",
      body: JSON.stringify({ image_ids: [tid], status }),
    });
    if (tid === detail.id) {
      setDetail((prev) =>
        prev
          ? {
              ...prev,
              user_status: status,
              duplicates: prev.duplicates?.map((d) => (d.id === tid ? { ...d, user_status: status } : d)),
            }
          : prev
      );
    } else {
      setDetail((prev) =>
        prev
          ? {
              ...prev,
              duplicates: prev.duplicates?.map((d) => (d.id === tid ? { ...d, user_status: status } : d)),
            }
          : prev
      );
    }
    onStatusChanged?.(tid, status);
  };

  const trashDupExtras = async () => {
    if (!detail || !detail.dup_group_id) return;
    const res = await apiFetch("/api/images/batch-status-filter", {
      method: "POST",
      body: JSON.stringify({ dup_group_id: detail.dup_group_id, status: "trash", keep_primary_in_dup: true }),
    });
    alert(`已将本重复组除主图外的 ${res.updated} 份副本标记为待删！`);
    load(detail.id);
    onStatusChanged?.(detail.id, detail.user_status);
  };

  const copyPath = (id: number, text: string) => {
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedId(id);
    setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
  };

  const addTag = async () => {
    if (!detail || !newTag.trim()) return;
    await apiFetch("/api/images/batch-tag", {
      method: "POST",
      body: JSON.stringify({ image_ids: [detail.id], tag_name: newTag.trim(), zh_name: newTag.trim(), action: "add" }),
    });
    setNewTag("");
    onTagsChanged?.(detail.id);
    load(detail.id);
  };

  const removeTag = async (tagName: string) => {
    if (!detail) return;
    await apiFetch("/api/images/batch-tag", {
      method: "POST",
      body: JSON.stringify({ image_ids: [detail.id], tag_name: tagName, action: "remove" }),
    });
    setDetail((prev) =>
      prev ? { ...prev, tags: (prev.tags || []).filter((t) => t.name !== tagName) } : prev
    );
    onTagsChanged?.(detail.id);
  };

  const setManualNsfw = async (rating: "general" | "sensitive" | "questionable" | "explicit") => {
    if (!detail) return;
    await apiFetch("/api/nsfw/manual-label", {
      method: "POST",
      body: JSON.stringify({ image_ids: [detail.id], rating }),
    });
    setDetail((prev) => (prev ? { ...prev, nsfw_rating: rating, nsfw_manual: true } : prev));
    onNsfwChanged?.(detail.id, rating);
    load(detail.id);
  };

  const setManualCategory = async (category: string) => {
    if (!detail || !category) return;
    await apiFetch("/api/category/manual-label", {
      method: "POST",
      body: JSON.stringify({ image_ids: [detail.id], category }),
    });
    setDetail((prev) => (prev ? { ...prev, primary_category: category, category_manual: true } : prev));
    onCategoryChanged?.(detail.id, category);
    load(detail.id);
  };

  const labelForFeature = async (label: 1 | -1) => {
    if (!detail || !activeFeatureProjId) return;
    const pid = Number(activeFeatureProjId);
    try {
      const res = await apiFetch(`/api/samples/projects/${pid}/labels/batch`, {
        method: "POST",
        body: JSON.stringify({ image_ids: [detail.id], label }),
      });
      const proj = featureProjects.find((p) => p.id === pid);
      setFeatureProjects((prev) =>
        prev.map((p) =>
          p.id === pid
            ? { ...p, pos_count: res.pos_count ?? p.pos_count, neg_count: res.neg_count ?? p.neg_count }
            : p
        )
      );
      setFeatureStatusMsg(
        `${label > 0 ? "✓ 已加入正样本" : "✓ 已加入负样本"} · ${proj?.name || ""} (+${res.pos_count}/-${res.neg_count})`
      );
      onFeatureProjectsChanged?.();
    } catch (e: any) {
      setFeatureStatusMsg(`标注失败: ${e.message}`);
    }
  };

  const createFeatureProjectInline = async () => {
    const name = newFeatureName.trim();
    if (!name) return;
    try {
      const res = await apiFetch("/api/samples/projects", {
        method: "POST",
        body: JSON.stringify({ name, target_tag: `user:${name}` }),
      });
      setNewFeatureName("");
      setShowNewFeatureInput(false);
      try {
        sessionStorage.setItem("qqvault_active_feature_proj", String(res.id));
      } catch {
        // ignore
      }
      await loadFeatureProjects(res.id);
      onFeatureProjectsChanged?.();
    } catch (e: any) {
      setFeatureStatusMsg(`新建失败: ${e.message}`);
    }
  };

  useEffect(() => {
    if (imageId == null) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft") onPrev?.();
      else if (e.key === "ArrowRight") onNext?.();
      else if (e.key.toLowerCase() === "k") setStatus("keep");
      else if (e.key.toLowerCase() === "d") setStatus("trash");
      else if (e.key.toLowerCase() === "u") setStatus("unreviewed");
      else if (e.key === "1") setManualNsfw("general");
      else if (e.key === "2") setManualNsfw("sensitive");
      else if (e.key === "3") setManualNsfw("questionable");
      else if (e.key === "4") setManualNsfw("explicit");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [imageId, detail, onClose, onPrev, onNext]);

  if (imageId == null) return null;

  const ratingInfo = NSFW_RATING_LABELS[detail?.nsfw_rating || "general"] || NSFW_RATING_LABELS.general;
  const statusInfo = STATUS_LABELS[detail?.user_status || "unreviewed"] || STATUS_LABELS.unreviewed;

  return (
    <div className="fixed inset-0 z-[60] flex bg-black/90 backdrop-blur-md">
      {/* Image Canvas */}
      <div className="relative flex flex-1 items-center justify-center overflow-hidden p-6">
        <button
          onClick={onClose}
          className="absolute left-4 top-4 z-10 rounded-full bg-zinc-900/80 p-2 text-zinc-200 hover:bg-zinc-700"
        >
          <X className="h-5 w-5" />
        </button>

        {onPrev && (
          <button
            onClick={onPrev}
            className="absolute left-4 top-1/2 -translate-y-1/2 rounded-full bg-zinc-900/80 p-3 text-zinc-200 hover:bg-zinc-700"
          >
            <ChevronLeft className="h-6 w-6" />
          </button>
        )}

        <img
          src={showOriginal ? originalUrl(imageId) : previewUrl(imageId)}
          alt={detail?.filename || ""}
          className="max-h-full max-w-full rounded-lg object-contain shadow-2xl"
        />

        {onNext && (
          <button
            onClick={onNext}
            className="absolute right-4 top-1/2 -translate-y-1/2 rounded-full bg-zinc-900/80 p-3 text-zinc-200 hover:bg-zinc-700"
          >
            <ChevronRight className="h-6 w-6" />
          </button>
        )}

        <div className="absolute bottom-4 left-1/2 flex -translate-x-1/2 items-center gap-2 rounded-full border border-zinc-800 bg-zinc-900/90 px-4 py-2 text-xs shadow-xl">
          <button
            onClick={() => setStatus("keep")}
            className="flex items-center gap-1 rounded-full bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
          >
            <Check className="h-3.5 w-3.5" /> 保留 (K)
          </button>
          <button
            onClick={() => setStatus("trash")}
            className="flex items-center gap-1 rounded-full bg-rose-600 px-3 py-1.5 font-medium text-white hover:bg-rose-500"
          >
            <Trash2 className="h-3.5 w-3.5" /> 待删 (D)
          </button>
          <button
            onClick={() => setStatus("unreviewed")}
            className="flex items-center gap-1 rounded-full bg-zinc-700 px-3 py-1.5 text-zinc-200 hover:bg-zinc-600"
          >
            <RotateCcw className="h-3.5 w-3.5" /> 重置 (U)
          </button>
          <span className="mx-1 h-4 w-px bg-zinc-700" />
          <button
            onClick={() => setShowOriginal((v) => !v)}
            className="rounded-full bg-zinc-800 px-3 py-1.5 text-zinc-300 hover:bg-zinc-700"
          >
            {showOriginal ? "切回省流预览" : "加载原始原图"}
          </button>
          <a
            href={originalUrl(imageId)}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1 rounded-full bg-zinc-800 px-3 py-1.5 text-zinc-300 hover:bg-zinc-700"
          >
            <ExternalLink className="h-3.5 w-3.5" /> 新标签打开
          </a>
        </div>
      </div>

      {/* Right Metadata & Detailed Tag Inspector */}
      {detail && (
        <div className="flex w-[430px] flex-col overflow-y-auto border-l border-zinc-800 bg-zinc-950 p-4 text-sm">
          <div className="flex items-center justify-between gap-2">
            <span className={`rounded-md px-2 py-0.5 text-xs font-medium ${statusInfo.color}`}>{statusInfo.label}</span>
            <span className={`rounded-md border px-2 py-0.5 text-xs font-medium ${ratingInfo.color}`}>
              {ratingInfo.label} {detail.nsfw_medium !== "none" ? `· ${NSFW_MEDIUM_LABELS[detail.nsfw_medium] || detail.nsfw_medium}` : ""}
              {detail.nsfw_manual ? " · ✓人工" : ""}
            </span>
          </div>

          {/* Manual NSFW Calibration (adds directly to custom trainer dataset) */}
          <div className="mt-2.5 rounded-lg border border-zinc-800 bg-zinc-900/70 p-2">
            <div className="mb-1.5 flex items-center justify-between text-[11px] text-zinc-400">
              <span>手动校准 NSFW 尺度（快捷键 1~4，同步加入训练集）</span>
              {detail.nsfw_manual && <span className="text-emerald-400">已锁定人工标注</span>}
            </div>
            <div className="grid grid-cols-4 gap-1 text-[11px]">
              {(
                [
                  ["general", "1 全年龄", "bg-emerald-600 text-white"],
                  ["sensitive", "2 微擦边", "bg-amber-600 text-white"],
                  ["questionable", "3 R15", "bg-orange-600 text-white"],
                  ["explicit", "4 R18", "bg-rose-600 text-white"],
                ] as const
              ).map(([rk, rlbl, activeCls]) => {
                const isActive = detail.nsfw_rating === rk && detail.nsfw_manual;
                return (
                  <button
                    key={rk}
                    type="button"
                    onClick={() => setManualNsfw(rk)}
                    className={`rounded py-1 font-medium transition ${
                      isActive ? activeCls : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                    }`}
                  >
                    {rlbl}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Direct Custom Feature Labeling (feeds SampleLab custom classifier) */}
          <div className="mt-2 rounded-lg border border-emerald-500/25 bg-emerald-950/15 p-2">
            <div className="mb-1.5 flex items-center justify-between text-[11px]">
              <span className="flex items-center gap-1 text-emerald-300">
                <Crosshair className="h-3 w-3" /> 加入自定义特征训练
              </span>
              <button
                type="button"
                onClick={() => setShowNewFeatureInput((v) => !v)}
                className="text-[10px] text-indigo-300 hover:text-indigo-200"
              >
                {showNewFeatureInput ? "取消" : "+ 新建特征"}
              </button>
            </div>
            {showNewFeatureInput && (
              <div className="mb-1.5 flex gap-1">
                <input
                  value={newFeatureName}
                  onChange={(e) => setNewFeatureName(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && createFeatureProjectInline()}
                  placeholder="特征名（如：戴眼镜 / 猫耳 / 水印）"
                  className="min-w-0 flex-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-100 focus:border-indigo-500 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={createFeatureProjectInline}
                  className="rounded bg-indigo-600 px-2 py-1 text-[11px] text-white hover:bg-indigo-500"
                >
                  创建
                </button>
              </div>
            )}
            {featureProjects.length > 0 ? (
              <div className="flex items-center gap-1.5">
                <select
                  value={activeFeatureProjId}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setActiveFeatureProjId(v);
                    try {
                      sessionStorage.setItem("qqvault_active_feature_proj", String(v));
                    } catch {
                      // ignore
                    }
                  }}
                  className="min-w-0 flex-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-200 focus:border-emerald-500 focus:outline-none"
                >
                  {featureProjects.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name} (+{p.pos_count}/-{p.neg_count})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => labelForFeature(1)}
                  className="flex shrink-0 items-center gap-1 rounded bg-emerald-600/85 px-2 py-1 text-[11px] font-medium text-white hover:bg-emerald-500"
                >
                  <ThumbsUp className="h-3 w-3" /> 正样本
                </button>
                <button
                  type="button"
                  onClick={() => labelForFeature(-1)}
                  className="flex shrink-0 items-center gap-1 rounded bg-rose-600/85 px-2 py-1 text-[11px] font-medium text-white hover:bg-rose-500"
                >
                  <ThumbsDown className="h-3 w-3" /> 负样本
                </button>
              </div>
            ) : (
              !showNewFeatureInput && (
                <div className="text-[10px] text-zinc-400">
                  暂无特征任务，点击右上角「+ 新建特征」即可直接收集正/负样本
                </div>
              )
            )}
            {featureStatusMsg && <div className="mt-1 text-[10px] text-emerald-300">{featureStatusMsg}</div>}
          </div>

          <div className="mt-3 break-all text-xs font-medium text-zinc-200">{detail.filename}</div>
          <div className="mt-1 break-all text-[11px] text-zinc-500">{detail.path}</div>

          {/* Core Specs */}
          <div className="mt-4 grid grid-cols-2 gap-2 rounded-lg border border-zinc-800 bg-zinc-900/60 p-3 text-xs">
            <div>
              <span className="text-zinc-500">分辨率: </span>
              <span className="text-zinc-200">{detail.width} × {detail.height}</span>
            </div>
            <div>
              <span className="text-zinc-500">体积: </span>
              <span className="text-zinc-200">{formatBytes(detail.file_size)}</span>
            </div>
            <div className="col-span-2">
              <span className="text-zinc-500">修改时间: </span>
              <span className="font-mono text-zinc-200">{formatMtime(detail.mtime)}</span>
            </div>
            <div className="col-span-2 flex items-center justify-between gap-2">
              <span className="shrink-0 text-zinc-500">
                图像大类{detail.category_manual ? <span className="ml-1 text-emerald-400">✓人工</span> : ""}:
              </span>
              <select
                value={detail.primary_category || "uncategorized"}
                onChange={(e) => setManualCategory(e.target.value)}
                title="手动修正该图的图像大类并加入大类训练集"
                className="min-w-0 flex-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-xs font-medium text-indigo-300 focus:border-indigo-500 focus:outline-none"
              >
                {!EDITABLE_CATEGORIES.includes(detail.primary_category as any) && (
                  <option value={detail.primary_category || "uncategorized"}>
                    {CATEGORY_LABELS[detail.primary_category] || detail.primary_category || "待分类"}
                  </option>
                )}
                {EDITABLE_CATEGORIES.map((ck) => (
                  <option key={ck} value={ck}>
                    {CATEGORY_LABELS[ck]}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <span className="text-zinc-500">重复次数: </span>
              <span className="text-zinc-200">{detail.dup_count} 次</span>
            </div>
            <div>
              <span className="text-zinc-500">真实格式: </span>
              <span className="text-zinc-200">{detail.real_ext} {detail.is_animated ? "(动图)" : ""}</span>
            </div>
            <div>
              <span className="text-zinc-500">月份/源: </span>
              <span className="text-zinc-200">{detail.rel_month || "-"} / {SOURCE_TYPE_LABELS[detail.source_type] || detail.source_type}</span>
            </div>
          </div>

          {/* Duplicate Sibling Files & Directories */}
          {detail.duplicates && detail.duplicates.length > 0 && (
            <div className="mt-4 space-y-2 rounded-lg border border-amber-500/30 bg-amber-950/15 p-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-200">
                  <Copy className="h-3.5 w-3.5 text-amber-400" />
                  <span>
                    重复文件与所在目录 (组 #{detail.dup_group_id} · 共 {detail.dup_count} 份)
                  </span>
                </div>
                <button
                  onClick={trashDupExtras}
                  className="rounded bg-rose-600/80 px-2 py-0.5 text-[10px] font-medium text-white hover:bg-rose-500"
                >
                  删其余副本
                </button>
              </div>
              <div className="max-h-64 space-y-2 overflow-y-auto pr-1">
                {detail.duplicates.map((dup) => {
                  const stMeta = STATUS_LABELS[dup.user_status] || STATUS_LABELS.unreviewed;
                  return (
                    <div
                      key={dup.id}
                      className={`rounded-lg border p-2 text-[11px] ${
                        dup.is_current
                          ? "border-indigo-500/60 bg-indigo-950/30"
                          : "border-zinc-800 bg-zinc-950/80 hover:border-zinc-700"
                      }`}
                    >
                      <div className="flex items-start gap-2">
                        <img
                          src={thumbUrl(dup.id)}
                          onClick={() => !dup.is_current && onSelectImageId?.(dup.id)}
                          className={`h-11 w-11 shrink-0 rounded bg-zinc-900 object-cover ${
                            dup.is_current ? "" : "cursor-pointer hover:ring-1 hover:ring-indigo-400"
                          }`}
                          title={dup.is_current ? "当前正在查看" : "点击切换到此文件详情"}
                        />
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-1">
                            {dup.is_primary_in_dup ? (
                              <span className="rounded bg-emerald-600/80 px-1.5 py-0.5 text-[9px] font-semibold text-white">
                                ★ 主图
                              </span>
                            ) : (
                              <span className="rounded bg-zinc-700 px-1.5 py-0.5 text-[9px] text-zinc-200">副本</span>
                            )}
                            <span
                              className={`rounded px-1.5 py-0.5 text-[9px] ${
                                dup.match_type === "exact"
                                  ? "bg-sky-500/20 text-sky-300"
                                  : "bg-amber-500/20 text-amber-300"
                              }`}
                            >
                              {dup.match_type === "exact" ? "字节完全相同" : "视觉近似"}
                            </span>
                            {dup.is_current && (
                              <span className="rounded bg-indigo-600/80 px-1.5 py-0.5 text-[9px] text-white">当前</span>
                            )}
                            {dup.user_status !== "unreviewed" && (
                              <span className={`rounded px-1.5 py-0.5 text-[9px] ${stMeta.color}`}>{stMeta.label}</span>
                            )}
                          </div>

                          <div className="mt-1 flex items-center justify-between gap-1 text-zinc-200">
                            <span className="truncate font-medium" title={dup.filename}>
                              {dup.filename}
                            </span>
                            <span className="shrink-0 font-mono text-[10px] text-zinc-400">
                              {dup.width}×{dup.height} · {formatBytes(dup.file_size)}
                            </span>
                          </div>

                          <div className="mt-0.5 flex flex-wrap items-center gap-1 text-[10px] text-zinc-400">
                            <span className="shrink-0 text-indigo-300">
                              {SOURCE_TYPE_LABELS[dup.source_type] || dup.source_type}
                            </span>
                            <span>·</span>
                            <span className="font-mono text-zinc-300" title="文件修改时间 (mtime)">
                              {formatMtime(dup.mtime)}
                            </span>
                            {dup.rel_month && (
                              <>
                                <span>·</span>
                                <span className="truncate">{dup.rel_month}</span>
                              </>
                            )}
                          </div>
                        </div>
                      </div>

                      {/* Full Directory & Path */}
                      <div className="mt-1.5 flex items-start justify-between gap-1.5 rounded bg-zinc-900/90 px-2 py-1 text-[10px]">
                        <div className="min-w-0 flex-1 break-all font-mono text-zinc-400">
                          <FolderOpen className="mr-1 inline h-3 w-3 text-amber-400/80" />
                          {dup.directory}
                        </div>
                        <button
                          onClick={() => copyPath(dup.id, dup.path)}
                          className="shrink-0 rounded bg-zinc-800 px-1.5 py-0.5 text-[9px] text-zinc-300 hover:bg-zinc-700"
                          title={`复制完整路径: ${dup.path}`}
                        >
                          {copiedId === dup.id ? "已复制" : "复制路径"}
                        </button>
                      </div>

                      <div className="mt-1.5 flex items-center justify-end gap-1.5 text-[10px]">
                        {!dup.is_current && onSelectImageId && (
                          <button
                            onClick={() => onSelectImageId(dup.id)}
                            className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-200 hover:bg-zinc-700"
                          >
                            查看此图
                          </button>
                        )}
                        <button
                          onClick={() => setStatus("keep", dup.id)}
                          className="rounded bg-emerald-600/70 px-2 py-0.5 text-white hover:bg-emerald-500"
                        >
                          留
                        </button>
                        <button
                          onClick={() => setStatus("trash", dup.id)}
                          className="rounded bg-rose-600/70 px-2 py-0.5 text-white hover:bg-rose-500"
                        >
                          删
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* 4-Axis Value Scores */}
          <div className="mt-4 space-y-2.5 rounded-lg border border-zinc-800 bg-zinc-900/60 p-3">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-zinc-300">
              <Gauge className="h-4 w-4 text-indigo-400" /> 信息量 · 美观度 · 空间性价比
            </div>
            {[
              { label: "信息量分 (Info)", val: detail.info_score, color: "bg-sky-500", sub: `熵 ${detail.entropy} · 边缘 ${detail.edge_density}` },
              { label: "美观度分 (Aesthetic)", val: detail.aesthetic_score, color: "bg-violet-500", sub: `清晰度 ${detail.sharpness}` },
              { label: "空间浪费分 (Waste)", val: Math.min(100, detail.waste_score * 5), color: "bg-rose-500", sub: `虚胖比 ${detail.bloat_ratio}x · 浪费 ${detail.waste_score}` },
            ].map((m) => (
              <div key={m.label}>
                <div className="flex justify-between text-xs">
                  <span className="text-zinc-400">{m.label}</span>
                  <span className="font-mono text-zinc-200">{m.val.toFixed(1)}</span>
                </div>
                <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-zinc-800">
                  <div className={`h-full rounded-full ${m.color}`} style={{ width: `${Math.min(100, Math.max(2, m.val))}%` }} />
                </div>
                <div className="mt-0.5 text-[10px] text-zinc-500">{m.sub}</div>
              </div>
            ))}
            {detail.waste_score >= 4 && (
              <div className="flex items-center gap-1.5 rounded bg-rose-500/15 px-2 py-1 text-[11px] text-rose-300">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" /> 典型“体积大但信息量低”的空间消耗图
              </div>
            )}
            {detail.info_score >= 65 && detail.aesthetic_score >= 68 && (
              <div className="flex items-center gap-1.5 rounded bg-emerald-500/15 px-2 py-1 text-[11px] text-emerald-300">
                <Sparkles className="h-3.5 w-3.5 shrink-0" /> 高信息量高美观度珍藏推荐
              </div>
            )}
          </div>

          {/* All Multi-Dimensional Tags */}
          <div className="mt-4">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-semibold text-zinc-300">文字标签 ({detail.tags?.length || 0})</span>
              <span className="text-[10px] text-zinc-500">点标签右侧 × 可删除错标</span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {(detail.tags || []).map((t) => {
                const isCore = t.namespace === "rating" || t.namespace === "nsfw" || t.namespace === "cat";
                return (
                  <span
                    key={t.name}
                    title={`${t.name} (${t.source}, 置信度 ${((t.score || 1) * 100).toFixed(0)}%)`}
                    className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] ${
                      t.namespace === "rating" || t.namespace === "nsfw"
                        ? "border-rose-500/40 bg-rose-500/15 text-rose-200"
                        : t.namespace === "char"
                        ? "border-pink-500/40 bg-pink-500/15 text-pink-200"
                        : t.namespace === "user"
                        ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                        : "border-zinc-700 bg-zinc-900 text-zinc-300"
                    }`}
                  >
                    <span>#{t.zh_name || t.name}</span>
                    {!isCore && (
                      <button
                        type="button"
                        onClick={() => removeTag(t.name)}
                        title={`移除错误标签 #${t.zh_name || t.name}`}
                        className="-mr-0.5 rounded p-0.5 text-zinc-400 hover:bg-rose-500/30 hover:text-rose-200"
                      >
                        <X className="h-2.5 w-2.5" />
                      </button>
                    )}
                  </span>
                );
              })}
            </div>

            <div className="mt-3 flex gap-1.5">
              <input
                value={newTag}
                onChange={(e) => setNewTag(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && addTag()}
                placeholder="手动添加自定义 Tag..."
                className="flex-1 rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              />
              <button
                onClick={addTag}
                className="flex items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs text-white hover:bg-indigo-500"
              >
                <Plus className="h-3.5 w-3.5" /> 添加
              </button>
            </div>
          </div>

          {detail.ocr_text && (
            <div className="mt-4">
              <div className="mb-1 text-xs font-semibold text-zinc-300">OCR 识别文字</div>
              <div className="max-h-32 overflow-y-auto rounded-lg border border-zinc-800 bg-zinc-900 p-2 text-xs text-zinc-400">
                {detail.ocr_text}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
