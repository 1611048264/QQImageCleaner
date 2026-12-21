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
} from "lucide-react";
import { apiFetch, originalUrl, previewUrl } from "../api";
import {
  CATEGORY_LABELS,
  formatBytes,
  ImageItem,
  NSFW_MEDIUM_LABELS,
  NSFW_RATING_LABELS,
  STATUS_LABELS,
} from "../types";

interface Props {
  imageId: number | null;
  onClose: () => void;
  onPrev?: () => void;
  onNext?: () => void;
  onStatusChanged?: (id: number, status: string) => void;
}

export const LightboxModal: React.FC<Props> = ({ imageId, onClose, onPrev, onNext, onStatusChanged }) => {
  const [detail, setDetail] = useState<ImageItem | null>(null);
  const [newTag, setNewTag] = useState("");
  const [showOriginal, setShowOriginal] = useState(false);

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
      load(imageId);
    }
  }, [imageId]);

  const setStatus = async (status: string) => {
    if (!detail) return;
    await apiFetch("/api/images/batch-status", {
      method: "POST",
      body: JSON.stringify({ image_ids: [detail.id], status }),
    });
    setDetail({ ...detail, user_status: status });
    onStatusChanged?.(detail.id, status);
  };

  const addTag = async () => {
    if (!detail || !newTag.trim()) return;
    await apiFetch("/api/images/batch-tag", {
      method: "POST",
      body: JSON.stringify({ image_ids: [detail.id], tag_name: newTag.trim(), zh_name: newTag.trim(), action: "add" }),
    });
    setNewTag("");
    load(detail.id);
  };

  useEffect(() => {
    if (imageId == null) return;
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft") onPrev?.();
      else if (e.key === "ArrowRight") onNext?.();
      else if (e.key.toLowerCase() === "k") setStatus("keep");
      else if (e.key.toLowerCase() === "d") setStatus("trash");
      else if (e.key.toLowerCase() === "u") setStatus("unreviewed");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [imageId, detail, onClose, onPrev, onNext]);

  if (imageId == null) return null;

  const ratingInfo = NSFW_RATING_LABELS[detail?.nsfw_rating || "general"] || NSFW_RATING_LABELS.general;
  const statusInfo = STATUS_LABELS[detail?.user_status || "unreviewed"] || STATUS_LABELS.unreviewed;

  return (
    <div className="fixed inset-0 z-50 flex bg-black/90 backdrop-blur-md">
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
        <div className="flex w-96 flex-col overflow-y-auto border-l border-zinc-800 bg-zinc-950 p-4 text-sm">
          <div className="flex items-center justify-between gap-2">
            <span className={`rounded-md px-2 py-0.5 text-xs font-medium ${statusInfo.color}`}>{statusInfo.label}</span>
            <span className={`rounded-md border px-2 py-0.5 text-xs font-medium ${ratingInfo.color}`}>
              {ratingInfo.label} {detail.nsfw_medium !== "none" ? `· ${NSFW_MEDIUM_LABELS[detail.nsfw_medium] || detail.nsfw_medium}` : ""}
            </span>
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
            <div>
              <span className="text-zinc-500">分类: </span>
              <span className="text-indigo-300">{CATEGORY_LABELS[detail.primary_category] || detail.primary_category}</span>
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
              <span className="text-zinc-200">{detail.rel_month || "-"} / {detail.source_type}</span>
            </div>
          </div>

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
            <div className="mb-2 text-xs font-semibold text-zinc-300">文字标签 ({detail.tags?.length || 0})</div>
            <div className="flex flex-wrap gap-1.5">
              {(detail.tags || []).map((t) => (
                <span
                  key={t.name}
                  title={`${t.name} (${t.source}, 置信度 ${((t.score || 1) * 100).toFixed(0)}%)`}
                  className={`rounded-md border px-2 py-0.5 text-[11px] ${
                    t.namespace === "rating" || t.namespace === "nsfw"
                      ? "border-rose-500/40 bg-rose-500/15 text-rose-200"
                      : t.namespace === "char"
                      ? "border-pink-500/40 bg-pink-500/15 text-pink-200"
                      : t.namespace === "user"
                      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                      : "border-zinc-700 bg-zinc-900 text-zinc-300"
                  }`}
                >
                  #{t.zh_name || t.name}
                </span>
              ))}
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
