import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  X,
  ChevronLeft,
  ChevronRight,
  Check,
  Trash2,
  RotateCcw,
  ExternalLink,
  Download,
  ZoomIn,
  ZoomOut,
  Maximize,
  Plus,
  Sparkles,
  Gauge,
  AlertTriangle,
  Copy,
  FolderOpen,
  Crosshair,
  ThumbsUp,
  ThumbsDown,
  Film,
  Sun,
  Cpu,
  Camera,
  ChevronDown,
  ChevronUp,
  Eye,
} from "lucide-react";
import { apiFetch, embeddedVideoUrl, hdrGainmapUrl, originalUrl, pairedVideoUrl, previewUrl, thumbUrl } from "../api";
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

export interface LightboxSkipContext {
  reason?: string;
  reasonLabel?: string;
  orig_bytes?: number;
  new_bytes?: number;
  saving_ratio?: number;
  ssim?: number;
  min_block_ssim?: number;
  psnr?: number;
}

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
  skipContext?: LightboxSkipContext | null;
  onOpenCompare?: (id: number) => void;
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
  skipContext,
  onOpenCompare,
}) => {
  const [detail, setDetail] = useState<ImageItem | null>(null);
  const [newTag, setNewTag] = useState("");
  const [showOriginal, setShowOriginal] = useState(false);
  const [origCompat, setOrigCompat] = useState(false);
  const [origLoaded, setOrigLoaded] = useState(false);
  const [origNotice, setOrigNotice] = useState("");
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [viewMode, setViewMode] = useState<"fit" | "custom">("fit");
  const [zoomScale, setZoomScale] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [dragging, setDragging] = useState<boolean>(false);
  const canvasRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const [copiedId, setCopiedId] = useState<number | null>(null);
  const [featureProjects, setFeatureProjects] = useState<SampleProject[]>([]);
  const [activeFeatureProjId, setActiveFeatureProjId] = useState<number | "">("");
  const [featureStatusMsg, setFeatureStatusMsg] = useState<string>("");
  const [showNewFeatureInput, setShowNewFeatureInput] = useState<boolean>(false);
  const [newFeatureName, setNewFeatureName] = useState<string>("");
  const [embeddedMeta, setEmbeddedMeta] = useState<any>(null);
  const [embeddedLoading, setEmbeddedLoading] = useState<boolean>(false);
  const [embeddedErr, setEmbeddedErr] = useState<string>("");
  const [copiedField, setCopiedField] = useState<string>("");
  const [showRawAi, setShowRawAi] = useState<boolean>(false);
  const [pairedVideoErr, setPairedVideoErr] = useState<boolean>(false);
  const embedReqSeqRef = useRef<number>(0);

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

  const loadEmbeddedMeta = async (id: number) => {
    const seq = ++embedReqSeqRef.current;
    setEmbeddedLoading(true);
    setEmbeddedErr("");
    setEmbeddedMeta(null);
    setShowRawAi(false);
    try {
      const info = await apiFetch(`/api/images/${id}/embedded-meta`);
      if (seq !== embedReqSeqRef.current) return;
      setEmbeddedMeta(info);
      if (Array.isArray(info?.synced_tags) && info.synced_tags.length > 0) {
        load(id);
        onTagsChanged?.(id);
      }
    } catch (e: any) {
      if (seq !== embedReqSeqRef.current) return;
      setEmbeddedErr(e?.message || "探测失败");
    } finally {
      if (seq === embedReqSeqRef.current) setEmbeddedLoading(false);
    }
  };

  useEffect(() => {
    if (imageId != null) {
      setShowOriginal(false);
      setOrigCompat(false);
      setOrigLoaded(false);
      setOrigNotice("");
      setNaturalSize({ w: 0, h: 0 });
      setViewMode("fit");
      setZoomScale(1);
      setPan({ x: 0, y: 0 });
      setFeatureStatusMsg("");
      setPairedVideoErr(false);
      load(imageId);
      loadEmbeddedMeta(imageId);
    } else {
      embedReqSeqRef.current += 1;
      setEmbeddedMeta(null);
    }
  }, [imageId]);

  const natW = naturalSize.w || detail?.width || 1000;
  const natH = naturalSize.h || detail?.height || 1000;

  const getFitScale = useCallback(() => {
    const el = canvasRef.current;
    const availW = Math.max(200, (el?.clientWidth || window.innerWidth - 460) - 48);
    const availH = Math.max(200, (el?.clientHeight || window.innerHeight) - 104);
    return Math.min(availW / Math.max(1, natW), availH / Math.max(1, natH), 1);
  }, [natW, natH]);

  const requestOriginal = useCallback(() => {
    setShowOriginal((prev) => {
      if (!prev) {
        setOrigLoaded(false);
        setOrigCompat(false);
        setOrigNotice("");
      }
      return true;
    });
  }, []);

  const resetToFit = useCallback(() => {
    setViewMode("fit");
    setPan({ x: 0, y: 0 });
  }, []);

  const zoomToActual = useCallback(() => {
    const el = canvasRef.current;
    const availH = Math.max(200, (el?.clientHeight || window.innerHeight) - 104);
    requestOriginal();
    setViewMode("custom");
    setZoomScale(1.0);
    if (natH > availH && natH > natW * 1.6) {
      setPan({ x: 0, y: Math.max(0, natH / 2 - availH / 2 + 24) });
    } else {
      setPan({ x: 0, y: 0 });
    }
  }, [natW, natH, requestOriginal]);

  const zoomFitWidthTop = useCallback(() => {
    const el = canvasRef.current;
    const availW = Math.max(200, (el?.clientWidth || window.innerWidth - 460) - 64);
    const availH = Math.max(200, (el?.clientHeight || window.innerHeight) - 104);
    const wScale = Math.min(2.5, availW / Math.max(1, natW));
    const dispH = natH * wScale;
    requestOriginal();
    setViewMode("custom");
    setZoomScale(wScale);
    setPan({ x: 0, y: Math.max(0, dispH / 2 - availH / 2 + 24) });
  }, [natW, natH, requestOriginal]);

  const stepZoom = useCallback(
    (factor: number) => {
      const fitS = getFitScale();
      const curS = viewMode === "fit" ? fitS : zoomScale;
      const minS = Math.min(0.05, fitS * 0.4);
      const nextS = Math.max(minS, Math.min(8.0, curS * factor));
      const previewScale = Math.min(1.0, 1600 / Math.max(1, natW, natH));
      if (nextS > previewScale * 1.05 && Math.max(natW, natH) > 1600) {
        requestOriginal();
      }
      setViewMode("custom");
      setZoomScale(nextS);
    },
    [getFitScale, viewMode, zoomScale, natW, natH, requestOriginal]
  );

  // Non-passive mouse-wheel zoom anchored around cursor
  useEffect(() => {
    const el = canvasRef.current;
    if (!el || imageId == null) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const cx = e.clientX - (rect.left + rect.width / 2);
      const cy = e.clientY - (rect.top + rect.height / 2);
      const fitS = getFitScale();
      const curS = viewMode === "fit" ? fitS : zoomScale;
      const curPan = viewMode === "fit" ? { x: 0, y: 0 } : pan;
      const factor = e.deltaY < 0 ? 1.22 : 1 / 1.22;
      const minS = Math.min(0.05, fitS * 0.4);
      const nextS = Math.max(minS, Math.min(8.0, curS * factor));
      const ratio = nextS / Math.max(1e-6, curS);
      const previewScale = Math.min(1.0, 1600 / Math.max(1, natW, natH));
      if (nextS > previewScale * 1.05 && Math.max(natW, natH) > 1600) {
        requestOriginal();
      }
      setViewMode("custom");
      setZoomScale(nextS);
      setPan({
        x: cx - (cx - curPan.x) * ratio,
        y: cy - (cy - curPan.y) * ratio,
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [imageId, viewMode, zoomScale, pan, getFitScale, natW, natH, requestOriginal]);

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

  const copyTextField = (fieldKey: string, text: string) => {
    if (!text) return;
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedField(fieldKey);
    setTimeout(() => setCopiedField((prev) => (prev === fieldKey ? "" : prev)), 1500);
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
      if (tag === "VIDEO") {
        if (e.key === "Escape") onClose();
        return;
      }
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft") onPrev?.();
      else if (e.key === "ArrowRight") onNext?.();
      else if (e.key === "ArrowUp" && viewMode === "custom") {
        e.preventDefault();
        setPan((p) => ({ ...p, y: p.y + 180 }));
      } else if (e.key === "ArrowDown" && viewMode === "custom") {
        e.preventDefault();
        setPan((p) => ({ ...p, y: p.y - 180 }));
      } else if (e.key === "+" || e.key === "=") stepZoom(1.25);
      else if (e.key === "-") stepZoom(1 / 1.25);
      else if (e.key === "0") resetToFit();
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
  }, [imageId, detail, viewMode, stepZoom, resetToFit, onClose, onPrev, onNext]);

  if (imageId == null) return null;

  const ratingInfo = NSFW_RATING_LABELS[detail?.nsfw_rating || "general"] || NSFW_RATING_LABELS.general;
  const statusInfo = STATUS_LABELS[detail?.user_status || "unreviewed"] || STATUS_LABELS.unreviewed;
  const currentEffectiveScale = viewMode === "fit" ? getFitScale() : zoomScale;
  const isTallImage = natH > natW * 1.5;
  const origSrc = originalUrl(imageId, origCompat ? { compat: true } : undefined);

  const handleCanvasMouseDown = (e: React.MouseEvent) => {
    if (viewMode !== "custom" || e.button !== 0) return;
    e.preventDefault();
    setDragging(true);
    dragRef.current = { startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y };
  };

  const handleCanvasMouseMove = (e: React.MouseEvent) => {
    if (!dragRef.current) return;
    setPan({
      x: dragRef.current.origX + (e.clientX - dragRef.current.startX),
      y: dragRef.current.origY + (e.clientY - dragRef.current.startY),
    });
  };

  const handleCanvasMouseUp = () => {
    if (dragRef.current) {
      dragRef.current = null;
      setDragging(false);
    }
  };

  const handleOrigError = () => {
    if (!origCompat) {
      setOrigCompat(true);
      setOrigLoaded(false);
      setOrigNotice("浏览器无法直接解码该超大/特殊格式原图，已自动切换为 12K 高清兼容原图流（也可点「下载」本地查看）");
    } else {
      setOrigNotice("原图加载失败，当前保持预览图显示（可点「下载」查看本地原文件）");
      setShowOriginal(false);
    }
  };

  return (
    <div className="fixed inset-0 z-[60] flex bg-black/90 backdrop-blur-md">
      {/* Interactive Zoomable & Pannable Image Canvas */}
      <div
        ref={canvasRef}
        onMouseDown={handleCanvasMouseDown}
        onMouseMove={handleCanvasMouseMove}
        onMouseUp={handleCanvasMouseUp}
        onMouseLeave={handleCanvasMouseUp}
        onDoubleClick={() => {
          if (viewMode === "fit") {
            if (isTallImage) zoomFitWidthTop();
            else zoomToActual();
          } else {
            resetToFit();
          }
        }}
        className={`relative flex flex-1 select-none items-center justify-center overflow-hidden p-6 ${
          viewMode === "custom" ? (dragging ? "cursor-grabbing" : "cursor-grab") : "cursor-zoom-in"
        }`}
      >
        <button
          onClick={onClose}
          className="absolute left-4 top-4 z-20 rounded-full bg-zinc-900/85 p-2 text-zinc-200 hover:bg-zinc-700"
        >
          <X className="h-5 w-5" />
        </button>

        {/* Top Loading / Mode Status Pill */}
        <div className="pointer-events-none absolute left-1/2 top-4 z-20 flex -translate-x-1/2 flex-col items-center gap-1">
          {showOriginal && !origLoaded && (
            <div className="rounded-full border border-indigo-500/40 bg-zinc-950/90 px-3 py-1 text-[11px] text-indigo-200 shadow-lg">
              正在加载无损原图 ({detail ? `${detail.width}×${detail.height} · ${formatBytes(detail.file_size)}` : "..."})...
            </div>
          )}
          {origNotice && (
            <div className="max-w-lg rounded-full border border-amber-500/40 bg-amber-950/90 px-3 py-1 text-center text-[11px] text-amber-200 shadow-lg">
              {origNotice}
            </div>
          )}
        </div>

        {onPrev && (
          <button
            onClick={(e) => {
              e.stopPropagation();
              onPrev();
            }}
            className="absolute left-4 top-1/2 z-20 -translate-y-1/2 rounded-full bg-zinc-900/80 p-3 text-zinc-200 hover:bg-zinc-700"
          >
            <ChevronLeft className="h-6 w-6" />
          </button>
        )}

        {/* Image Wrapper: Fit mode or Exact Scaled/Panned Custom mode */}
        {viewMode === "fit" ? (
          <div className="relative flex h-full w-full items-center justify-center">
            {(!showOriginal || !origLoaded) && (
              <img
                src={previewUrl(imageId)}
                alt={detail?.filename || ""}
                draggable={false}
                onLoad={(e) => {
                  const im = e.currentTarget;
                  if (!detail?.width && im.naturalWidth) {
                    setNaturalSize({ w: im.naturalWidth, h: im.naturalHeight });
                  }
                }}
                className="max-h-full max-w-full rounded-lg object-contain shadow-2xl"
              />
            )}
            {showOriginal && (
              <img
                src={origSrc}
                alt={detail?.filename || ""}
                draggable={false}
                onLoad={(e) => {
                  const im = e.currentTarget;
                  if (im.naturalWidth > 0) setNaturalSize({ w: im.naturalWidth, h: im.naturalHeight });
                  setOrigLoaded(true);
                }}
                onError={handleOrigError}
                className={`max-h-full max-w-full rounded-lg object-contain shadow-2xl ${
                  origLoaded ? "" : "pointer-events-none absolute opacity-0"
                }`}
              />
            )}
          </div>
        ) : (
          <div
            style={{
              width: `${Math.max(1, Math.round(natW * zoomScale))}px`,
              height: `${Math.max(1, Math.round(natH * zoomScale))}px`,
              transform: `translate3d(${Math.round(pan.x)}px, ${Math.round(pan.y)}px, 0)`,
              flexShrink: 0,
            }}
            className="relative"
          >
            {(!showOriginal || !origLoaded) && (
              <img
                src={previewUrl(imageId)}
                alt={detail?.filename || ""}
                draggable={false}
                className="h-full w-full rounded object-contain shadow-2xl"
              />
            )}
            {showOriginal && (
              <img
                src={origSrc}
                alt={detail?.filename || ""}
                draggable={false}
                onLoad={(e) => {
                  const im = e.currentTarget;
                  if (im.naturalWidth > 0) setNaturalSize({ w: im.naturalWidth, h: im.naturalHeight });
                  setOrigLoaded(true);
                }}
                onError={handleOrigError}
                className={`absolute inset-0 h-full w-full rounded object-contain shadow-2xl ${
                  origLoaded ? "opacity-100" : "opacity-0"
                }`}
              />
            )}
          </div>
        )}

        {onNext && (
          <button
            onClick={(e) => {
              e.stopPropagation();
              onNext();
            }}
            className="absolute right-4 top-1/2 z-20 -translate-y-1/2 rounded-full bg-zinc-900/80 p-3 text-zinc-200 hover:bg-zinc-700"
          >
            <ChevronRight className="h-6 w-6" />
          </button>
        )}

        {/* Bottom Action & High-Res Zoom Toolbar */}
        <div
          onMouseDown={(e) => e.stopPropagation()}
          onDoubleClick={(e) => e.stopPropagation()}
          className="absolute bottom-4 left-1/2 z-20 flex max-w-[95%] -translate-x-1/2 flex-wrap items-center justify-center gap-1.5 rounded-2xl border border-zinc-800 bg-zinc-900/92 px-3 py-1.5 text-xs shadow-xl backdrop-blur-md"
        >
          <button
            onClick={() => setStatus("keep")}
            className="flex items-center gap-1 rounded-full bg-emerald-600 px-2.5 py-1 font-medium text-white hover:bg-emerald-500"
          >
            <Check className="h-3.5 w-3.5" /> 保留 (K)
          </button>
          <button
            onClick={() => setStatus("trash")}
            className="flex items-center gap-1 rounded-full bg-rose-600 px-2.5 py-1 font-medium text-white hover:bg-rose-500"
          >
            <Trash2 className="h-3.5 w-3.5" /> 待删 (D)
          </button>
          <button
            onClick={() => setStatus("unreviewed")}
            className="flex items-center gap-1 rounded-full bg-zinc-700 px-2.5 py-1 text-zinc-200 hover:bg-zinc-600"
          >
            <RotateCcw className="h-3.5 w-3.5" /> 重置 (U)
          </button>

          <span className="mx-0.5 h-4 w-px bg-zinc-700" />

          {/* Zoom Controls */}
          <button
            onClick={() => stepZoom(1 / 1.25)}
            title="缩小 (-)"
            className="rounded-full bg-zinc-800 p-1.5 text-zinc-200 hover:bg-zinc-700"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={zoomToActual}
            title="切换 1:1 原始像素尺寸并加载无损原图（滚轮可自由缩放，拖拽平移）"
            className={`rounded-full px-2 py-1 font-mono text-[11px] ${
              viewMode === "custom" && Math.abs(zoomScale - 1) < 0.03
                ? "bg-indigo-600 font-semibold text-white"
                : "bg-zinc-800 text-zinc-200 hover:bg-zinc-700"
            }`}
          >
            {Math.round(currentEffectiveScale * 100)}% · 1:1
          </button>
          <button
            onClick={() => stepZoom(1.25)}
            title="放大 (+)"
            className="rounded-full bg-zinc-800 p-1.5 text-zinc-200 hover:bg-zinc-700"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={zoomFitWidthTop}
            title="按窗口宽度铺满并从顶部开始查看（特别适合超长手机聊天截图）"
            className="rounded-full bg-zinc-800 px-2.5 py-1 text-zinc-200 hover:bg-zinc-700"
          >
            适宽{isTallImage ? "看长图" : ""}
          </button>
          <button
            onClick={resetToFit}
            title="恢复适应窗口 (0)"
            className={`flex items-center gap-1 rounded-full px-2 py-1 ${
              viewMode === "fit" ? "bg-zinc-700 text-white" : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
            }`}
          >
            <Maximize className="h-3 w-3" /> 适应
          </button>

          <span className="mx-0.5 h-4 w-px bg-zinc-700" />

          <button
            onClick={() => {
              if (showOriginal) {
                setShowOriginal(false);
                setOrigLoaded(false);
                setOrigNotice("");
              } else {
                requestOriginal();
              }
            }}
            className={`rounded-full px-2.5 py-1 ${
              showOriginal ? "bg-emerald-600/25 text-emerald-200 ring-1 ring-emerald-500/50" : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
            }`}
          >
            {showOriginal ? (origLoaded ? "✓ 无损原图" : "加载原图中...") : "加载原图"}
          </button>
          <a
            href={originalUrl(imageId)}
            target="_blank"
            rel="noreferrer"
            title="在新浏览器标签页直接内联查看原始图片"
            className="flex items-center gap-1 rounded-full bg-zinc-800 px-2.5 py-1 text-zinc-300 hover:bg-zinc-700"
          >
            <ExternalLink className="h-3.5 w-3.5" /> 新标签看原图
          </a>
          <a
            href={originalUrl(imageId, { download: true })}
            title="下载原始未压缩图片文件"
            className="flex items-center gap-1 rounded-full bg-zinc-800 px-2 py-1 text-zinc-300 hover:bg-zinc-700"
          >
            <Download className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>

      {/* Right Metadata & Detailed Tag Inspector */}
      {detail && (
        <div className="flex w-[430px] flex-col overflow-y-auto border-l border-zinc-800 bg-zinc-950 p-4 text-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <span className={`rounded-md px-2 py-0.5 text-xs font-medium ${statusInfo.color}`}>{statusInfo.label}</span>
              {(detail.is_animated === 1 || detail.real_ext === ".gif") && (
                <span className="rounded-md border border-sky-500/40 bg-sky-500/15 px-2 py-0.5 text-[11px] font-medium text-sky-200">
                  {detail.real_ext === ".gif" && !detail.filename.toLowerCase().endsWith(".gif")
                    ? `动图 GIF（伪装 ${detail.filename.slice(detail.filename.lastIndexOf("."))} · ${detail.frame_count || "?"}帧）`
                    : `动图 ${(detail.real_ext || "").replace(".", "").toUpperCase()} · ${detail.frame_count || "?"}帧`}
                </span>
              )}
              {detail.compressed === 1 && (() => {
                const origB = Number(detail.orig_file_size || 0);
                const pct = origB > detail.file_size ? Math.round(((origB - detail.file_size) / origB) * 100) : 0;
                return (
                  <span className="rounded-md border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-200">
                    {pct > 0 ? `已压缩瘦身 -${pct}%` : "已压缩瘦身"}
                  </span>
                );
              })()}
              {detail.paired_video_path && (
                <span className="inline-flex items-center gap-1 rounded-md border border-cyan-500/45 bg-cyan-500/15 px-2 py-0.5 text-[11px] font-medium text-cyan-200">
                  <Film className="h-3 w-3" /> 关联视频 {detail.paired_video_size ? formatBytes(detail.paired_video_size) : ""}
                </span>
              )}
              {embeddedMeta?.motion_photo?.detected && (
                <span className="inline-flex items-center gap-1 rounded-md border border-violet-500/40 bg-violet-500/15 px-2 py-0.5 text-[11px] font-medium text-violet-200">
                  <Film className="h-3 w-3" /> 实况 MP4
                </span>
              )}
              {embeddedMeta?.hdr_gainmap?.detected && (
                <span className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-[11px] font-medium text-amber-200">
                  <Sun className="h-3 w-3" /> HDR 增益
                </span>
              )}
              {embeddedMeta?.ai_meta?.detected && (
                <span className="inline-flex items-center gap-1 rounded-md border border-fuchsia-500/40 bg-fuchsia-500/15 px-2 py-0.5 text-[11px] font-medium text-fuchsia-200">
                  <Cpu className="h-3 w-3" /> AI 绘图
                </span>
              )}
            </div>
            <span className={`rounded-md border px-2 py-0.5 text-xs font-medium ${ratingInfo.color}`}>
              {ratingInfo.label} {detail.nsfw_medium !== "none" ? `· ${NSFW_MEDIUM_LABELS[detail.nsfw_medium] || detail.nsfw_medium}` : ""}
              {detail.nsfw_manual ? " · ✓人工" : ""}
            </span>
          </div>

          {/* Paired Original Video Player Card (QQ Video Cover <-> MP4 / Live Photo HEIC <-> MOV) */}
          {detail.paired_video_path && (
            <div className="mt-2.5 space-y-2 rounded-lg border border-cyan-500/40 bg-cyan-950/20 p-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span className="flex items-center gap-1.5 font-semibold text-cyan-200">
                  <Film className="h-3.5 w-3.5 text-cyan-400" />
                  配对原视频
                  {(detail.paired_video_size || 0) > 0 && (
                    <span className="font-mono text-[11px] text-cyan-300">
                      ({formatBytes(detail.paired_video_size || 0)})
                    </span>
                  )}
                </span>
                {detail.paired_video_exists !== false && (
                  <div className="flex items-center gap-1">
                    <a
                      href={pairedVideoUrl(detail.id)}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-0.5 rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-cyan-200 hover:bg-zinc-700"
                    >
                      <ExternalLink className="h-3 w-3" /> 新标签
                    </a>
                    <a
                      href={pairedVideoUrl(detail.id, { download: true })}
                      className="inline-flex items-center gap-0.5 rounded bg-cyan-600/85 px-2 py-0.5 text-[10px] font-medium text-white hover:bg-cyan-500"
                    >
                      <Download className="h-3 w-3" /> 下载视频
                    </a>
                  </div>
                )}
              </div>

              {detail.paired_video_exists === false ? (
                <div className="rounded bg-rose-950/40 px-2 py-1.5 text-[11px] text-rose-300">
                  配对的原视频文件已不在磁盘上（可能已被移动或删除）。
                </div>
              ) : pairedVideoErr ? (
                <div className="rounded border border-amber-500/35 bg-amber-950/30 p-2 text-[11px] text-amber-200">
                  浏览器暂不支持直接解码该视频编码（{detail.paired_video_ext || "非 MP4/WebM"} 或特殊 HEVC/音轨），请点上方「下载视频」或复制路径用本地播放器打开。
                </div>
              ) : (
                <video
                  key={`pv-${detail.id}-${detail.paired_video_path}`}
                  src={pairedVideoUrl(detail.id)}
                  controls
                  playsInline
                  preload="metadata"
                  onError={() => setPairedVideoErr(true)}
                  className="max-h-60 w-full rounded border border-cyan-500/25 bg-black"
                />
              )}

              <div className="flex items-start justify-between gap-1.5 rounded bg-zinc-950/80 px-2 py-1 text-[10px]">
                <span className="min-w-0 flex-1 break-all font-mono text-zinc-400" title={detail.paired_video_path}>
                  {detail.paired_video_path}
                </span>
                <button
                  type="button"
                  onClick={() => copyTextField("paired_vid_path", detail.paired_video_path || "")}
                  className="shrink-0 rounded bg-zinc-800 px-1.5 py-0.5 text-[9px] text-zinc-300 hover:bg-zinc-700"
                >
                  {copiedField === "paired_vid_path" ? "已复制" : "复制路径"}
                </button>
              </div>
            </div>
          )}

          {/* Compression Skip / Trial Context Banner when opened from ExportPage */}
          {skipContext && (
            <div className="mt-2.5 rounded-lg border border-amber-500/35 bg-amber-950/25 p-2.5 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-amber-200">
                  瘦身状态：{skipContext.reasonLabel || skipContext.reason || "已跳过"}
                </span>
                {onOpenCompare && (
                  <button
                    type="button"
                    onClick={() => onOpenCompare(detail.id)}
                    className="inline-flex items-center gap-1 rounded bg-sky-600/85 px-2 py-0.5 text-[10px] font-medium text-white hover:bg-sky-500"
                  >
                    <Eye className="h-3 w-3" /> 画质对比试调
                  </button>
                )}
              </div>
              <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10px] text-amber-100/80">
                {(skipContext.orig_bytes || 0) > 0 && (
                  <span>
                    原体积 {formatBytes(skipContext.orig_bytes || 0)}
                    {(skipContext.new_bytes || 0) > 0 && (
                      <>
                        {" "}
                        → 试压 {formatBytes(skipContext.new_bytes || 0)} (
                        {(skipContext.saving_ratio || 0) >= 0
                          ? `-${((skipContext.saving_ratio || 0) * 100).toFixed(1)}%`
                          : `+${Math.abs((skipContext.saving_ratio || 0) * 100).toFixed(1)}%`}
                        )
                      </>
                    )}
                  </span>
                )}
                {(skipContext.ssim || 0) > 0 && (skipContext.ssim || 0) < 1 && (
                  <span>
                    SSIM {(skipContext.ssim || 0).toFixed(4)} (块 {(skipContext.min_block_ssim || 0).toFixed(3)}) ·{" "}
                    {(skipContext.psnr || 0).toFixed(1)}dB
                  </span>
                )}
              </div>
            </div>
          )}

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
            {detail.compressed === 1 && (
              <div className="col-span-2 rounded-md border border-sky-500/30 bg-sky-950/25 px-2.5 py-1.5 text-[11px]">
                <div className="flex flex-wrap items-center justify-between gap-1">
                  <span className="text-zinc-400">压缩前体积:</span>
                  {(detail.orig_file_size || 0) > 0 ? (
                    <span className="font-mono text-sky-200">
                      <span className="text-zinc-400 line-through">{formatBytes(detail.orig_file_size || 0)}</span>
                      <span className="mx-1 text-zinc-500">→</span>
                      <span className="font-semibold text-emerald-300">{formatBytes(detail.file_size)}</span>
                      {(detail.orig_file_size || 0) > detail.file_size && (
                        <span className="ml-1.5 text-emerald-400">
                          (省 {formatBytes((detail.orig_file_size || 0) - detail.file_size)} / -
                          {(((detail.orig_file_size || 0) - detail.file_size) / (detail.orig_file_size || 1) * 100).toFixed(1)}%)
                        </span>
                      )}
                    </span>
                  ) : (
                    <span className="text-sky-300">已标记为已压缩</span>
                  )}
                </div>
                {detail.compress_note && (
                  <div className="mt-0.5 text-[10px] text-zinc-400">
                    瘦身记录：{detail.compress_note}
                    {detail.compressed_at ? ` · ${formatMtime(detail.compressed_at)}` : ""}
                  </div>
                )}
              </div>
            )}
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
              <span className="text-zinc-200">
                {detail.real_ext} {detail.is_animated ? "(动图)" : ""}
                {(() => {
                  const dotIdx = detail.filename.lastIndexOf(".");
                  const fnExt = dotIdx >= 0 ? detail.filename.slice(dotIdx).toLowerCase() : "";
                  const realExt = (detail.real_ext || "").toLowerCase();
                  if (realExt && fnExt && fnExt !== realExt && !(fnExt === ".jpeg" && realExt === ".jpg")) {
                    return <span className="ml-1 text-[10px] text-amber-300">(后缀 {fnExt})</span>;
                  }
                  return null;
                })()}
              </span>
            </div>
            <div>
              <span className="text-zinc-500">月份/源: </span>
              <span className="text-zinc-200">{detail.rel_month || "-"} / {SOURCE_TYPE_LABELS[detail.source_type] || detail.source_type}</span>
            </div>
          </div>

          {/* Embedded Media & Hidden Metadata Inspector (Motion Photo MP4 / HDR GainMap / AI Prompt / EXIF) */}
          <div className="mt-4 space-y-2.5 rounded-lg border border-zinc-800 bg-zinc-900/60 p-3 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-1.5 font-semibold text-zinc-200">
                <Film className="h-3.5 w-3.5 text-sky-400" /> 内嵌数据探测（实况视频 / HDR / AI / EXIF）
              </span>
              {embeddedMeta?.image_mode && (
                <span className="font-mono text-[10px] text-zinc-500">
                  {embeddedMeta.image_mode}
                  {embeddedMeta.icc_size > 0 ? ` · ICC ${formatBytes(embeddedMeta.icc_size)}` : ""}
                </span>
              )}
            </div>

            {embeddedLoading && (
              <div className="text-[11px] text-zinc-400">正在解析文件尾与元信息（视频 / HDR 增益图 / AI 参数）...</div>
            )}
            {embeddedErr && <div className="text-[11px] text-rose-400">{embeddedErr}</div>}

            {embeddedMeta && (() => {
              const mp = embeddedMeta.motion_photo || {};
              const hdr = embeddedMeta.hdr_gainmap || {};
              const ai = embeddedMeta.ai_meta || {};
              const ex = embeddedMeta.exif || {};
              const hasExifKeys = Object.keys(ex).length > 0;
              const hasAnything = Boolean(mp.detected || mp.is_empty_flag || hdr.detected || ai.detected || hasExifKeys);

              if (!hasAnything) {
                return (
                  <div className="text-[11px] text-zinc-500">
                    普通静态图像：未检测到尾嵌 MP4 实况视频、HDR 增益图、AI 绘图参数或相机 EXIF。
                  </div>
                );
              }

              const METHOD_LABELS: Record<string, string> = {
                xmp_container_v2: "XMP Container v2",
                xmp_microvideo: "GCamera MicroVideo",
                samsung_motionphoto: "三星 MotionPhoto",
                post_eoi_mp4: "JPEG 尾嵌 MP4",
              };

              return (
                <div className="space-y-2.5">
                  {/* 1. Motion Photo Embedded MP4 Video */}
                  {mp.detected && (
                    <div className="space-y-1.5 rounded-lg border border-violet-500/35 bg-violet-950/20 p-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <span className="flex items-center gap-1 font-medium text-violet-200">
                          <Film className="h-3.5 w-3.5 text-violet-400" />
                          实况内嵌视频 ({formatBytes(mp.size || 0)} · {mp.brand || "MP4"})
                        </span>
                        <a
                          href={embeddedVideoUrl(detail.id, { download: true })}
                          className="inline-flex items-center gap-1 rounded bg-violet-600/80 px-2 py-0.5 text-[10px] font-medium text-white hover:bg-violet-500"
                        >
                          <Download className="h-3 w-3" /> 下载 MP4
                        </a>
                      </div>
                      <video
                        key={`mp-${detail.id}`}
                        src={embeddedVideoUrl(detail.id)}
                        controls
                        playsInline
                        loop
                        preload="metadata"
                        className="max-h-56 w-full rounded border border-violet-500/25 bg-black"
                      />
                      <div className="font-mono text-[10px] text-violet-300/75">
                        定位方式: {METHOD_LABELS[mp.method] || mp.method} · 偏移 {Number(mp.offset || 0).toLocaleString()} B
                      </div>
                    </div>
                  )}

                  {!mp.detected && mp.is_empty_flag && (
                    <div className="rounded-md border border-zinc-700/80 bg-zinc-950/70 px-2.5 py-1.5 text-[11px] text-zinc-400">
                      ℹ 检测到空壳实况 XMP 标记（<code className="text-zinc-300">MotionPhoto={mp.xmp_flag || "0"}</code>），文件尾无真实视频载荷，瘦身压缩时不会被误跳过。
                    </div>
                  )}

                  {/* 2. HDR Gain Map Preview & Parameters */}
                  {hdr.detected && (
                    <div className="space-y-2 rounded-lg border border-amber-500/35 bg-amber-950/20 p-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <span className="flex items-center gap-1 font-medium text-amber-200">
                          <Sun className="h-3.5 w-3.5 text-amber-400" />
                          {hdr.hdr_type || "HDR 增益图"}
                        </span>
                        {hdr.has_gainmap_image && (
                          <div className="flex items-center gap-1">
                            <a
                              href={hdrGainmapUrl(detail.id)}
                              target="_blank"
                              rel="noreferrer"
                              className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-amber-200 hover:bg-zinc-700"
                            >
                              大图查看
                            </a>
                            <a
                              href={hdrGainmapUrl(detail.id, { download: true })}
                              className="inline-flex items-center gap-1 rounded bg-amber-600/80 px-2 py-0.5 text-[10px] font-medium text-white hover:bg-amber-500"
                            >
                              <Download className="h-3 w-3" /> 下载增益图
                            </a>
                          </div>
                        )}
                      </div>
                      {hdr.has_gainmap_image && (
                        <div className="space-y-1">
                          <a href={hdrGainmapUrl(detail.id)} target="_blank" rel="noreferrer" title="点击在新标签页查看完整 HDR 增益图">
                            <img
                              src={hdrGainmapUrl(detail.id)}
                              alt="HDR Gain Map"
                              className="max-h-40 w-full rounded border border-amber-500/30 bg-black object-contain"
                            />
                          </a>
                          <div className="font-mono text-[10px] text-amber-200/80">
                            增益图帧：{hdr.gainmap_width}×{hdr.gainmap_height} · 通道 {hdr.gainmap_mode} · {formatBytes(hdr.gainmap_size || 0)}
                          </div>
                        </div>
                      )}
                      {hdr.params && Object.keys(hdr.params).length > 0 && (
                        <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                          {Object.entries(hdr.params).map(([k, v]) => (
                            <span
                              key={k}
                              className="rounded border border-amber-500/25 bg-black/35 px-1.5 py-0.5 text-amber-100"
                            >
                              <span className="text-amber-400/80">{k}:</span> {String(v)}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {/* 3. AI Generation Metadata (SD WebUI / Forge / ComfyUI / NovelAI) */}
                  {ai.detected && (
                    <div className="space-y-2 rounded-lg border border-fuchsia-500/35 bg-fuchsia-950/20 p-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <span className="flex items-center gap-1 font-medium text-fuchsia-200">
                          <Cpu className="h-3.5 w-3.5 text-fuchsia-400" />
                          AI 绘图参数 · {ai.generator || "AI Metadata"}
                        </span>
                        {(ai.raw_text || ai.comfy_prompt || ai.comfy_workflow) && (
                          <button
                            type="button"
                            onClick={() =>
                              copyTextField("ai_all", ai.raw_text || ai.comfy_prompt || ai.comfy_workflow || "")
                            }
                            className="inline-flex items-center gap-1 rounded bg-fuchsia-600/80 px-2 py-0.5 text-[10px] font-medium text-white hover:bg-fuchsia-500"
                          >
                            <Copy className="h-3 w-3" /> {copiedField === "ai_all" ? "已复制" : "复制全部"}
                          </button>
                        )}
                      </div>

                      {ai.positive_prompt && (
                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[10px] text-emerald-300">
                            <span>正向提示词 (Prompt)</span>
                            <button
                              type="button"
                              onClick={() => copyTextField("ai_pos", ai.positive_prompt)}
                              className="text-zinc-400 hover:text-white"
                            >
                              {copiedField === "ai_pos" ? "✓ 已复制" : "复制"}
                            </button>
                          </div>
                          <div className="max-h-28 overflow-y-auto whitespace-pre-wrap break-words rounded border border-zinc-800 bg-zinc-950/90 p-2 font-mono text-[10px] text-zinc-200">
                            {ai.positive_prompt}
                          </div>
                        </div>
                      )}

                      {ai.negative_prompt && (
                        <div className="space-y-1">
                          <div className="flex items-center justify-between text-[10px] text-rose-300">
                            <span>负向提示词 (Negative)</span>
                            <button
                              type="button"
                              onClick={() => copyTextField("ai_neg", ai.negative_prompt)}
                              className="text-zinc-400 hover:text-white"
                            >
                              {copiedField === "ai_neg" ? "✓ 已复制" : "复制"}
                            </button>
                          </div>
                          <div className="max-h-20 overflow-y-auto whitespace-pre-wrap break-words rounded border border-zinc-800 bg-zinc-950/90 p-2 font-mono text-[10px] text-zinc-400">
                            {ai.negative_prompt}
                          </div>
                        </div>
                      )}

                      {ai.params && Object.keys(ai.params).length > 0 && (
                        <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                          {Object.entries(ai.params).map(([k, v]) => (
                            <span
                              key={k}
                              className="max-w-full truncate rounded border border-fuchsia-500/25 bg-black/40 px-1.5 py-0.5 text-fuchsia-100"
                              title={`${k}: ${String(v)}`}
                            >
                              <span className="text-fuchsia-300/80">{k}:</span> {String(v)}
                            </span>
                          ))}
                        </div>
                      )}

                      {ai.comfy_summary && (
                        <div className="space-y-1 rounded border border-zinc-800 bg-zinc-950/70 p-2 text-[10px] text-zinc-300">
                          <div>ComfyUI 节点数: <b className="font-mono text-fuchsia-300">{ai.comfy_summary.node_count}</b></div>
                          {ai.comfy_summary.checkpoints?.length > 0 && (
                            <div className="break-all">模型: <span className="font-mono text-sky-300">{ai.comfy_summary.checkpoints.join(", ")}</span></div>
                          )}
                          {ai.comfy_summary.loras?.length > 0 && (
                            <div className="break-all">LoRA: <span className="font-mono text-amber-300">{ai.comfy_summary.loras.join(", ")}</span></div>
                          )}
                          {ai.comfy_summary.samplers?.length > 0 && (
                            <div>采样: <span className="font-mono text-zinc-200">{ai.comfy_summary.samplers.join(" | ")}</span></div>
                          )}
                        </div>
                      )}

                      {(ai.comfy_prompt || ai.comfy_workflow || (ai.raw_text && !ai.positive_prompt)) && (
                        <div>
                          <button
                            type="button"
                            onClick={() => setShowRawAi((v) => !v)}
                            className="inline-flex items-center gap-1 text-[10px] text-fuchsia-300 hover:text-fuchsia-200"
                          >
                            {showRawAi ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                            {showRawAi ? "收起原始 AI JSON / 参数" : "展开原始 AI JSON / 参数"}
                          </button>
                          {showRawAi && (
                            <div className="mt-1.5 space-y-1.5">
                              {ai.comfy_prompt && (
                                <div>
                                  <div className="mb-0.5 flex justify-between text-[10px] text-zinc-400">
                                    <span>ComfyUI prompt JSON</span>
                                    <button
                                      type="button"
                                      onClick={() => copyTextField("comfy_p", ai.comfy_prompt)}
                                      className="text-fuchsia-300 hover:text-white"
                                    >
                                      {copiedField === "comfy_p" ? "✓ 已复制" : "复制"}
                                    </button>
                                  </div>
                                  <pre className="max-h-40 overflow-auto rounded bg-black/70 p-2 font-mono text-[10px] text-zinc-300">
                                    {ai.comfy_prompt}
                                  </pre>
                                </div>
                              )}
                              {ai.comfy_workflow && (
                                <div>
                                  <div className="mb-0.5 flex justify-between text-[10px] text-zinc-400">
                                    <span>ComfyUI workflow JSON</span>
                                    <button
                                      type="button"
                                      onClick={() => copyTextField("comfy_w", ai.comfy_workflow)}
                                      className="text-fuchsia-300 hover:text-white"
                                    >
                                      {copiedField === "comfy_w" ? "✓ 已复制" : "复制"}
                                    </button>
                                  </div>
                                  <pre className="max-h-40 overflow-auto rounded bg-black/70 p-2 font-mono text-[10px] text-zinc-300">
                                    {ai.comfy_workflow}
                                  </pre>
                                </div>
                              )}
                              {!ai.comfy_prompt && !ai.comfy_workflow && ai.raw_text && (
                                <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words rounded bg-black/70 p-2 font-mono text-[10px] text-zinc-300">
                                  {ai.raw_text}
                                </pre>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {/* 4. Camera EXIF Summary */}
                  {hasExifKeys && (
                    <div className="space-y-1 rounded-lg border border-zinc-800 bg-zinc-950/75 p-2 text-[11px]">
                      <div className="flex items-center gap-1 text-[10px] font-medium text-zinc-400">
                        <Camera className="h-3 w-3 text-sky-400" /> 相机 EXIF 拍摄信息
                      </div>
                      <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-[10px] text-zinc-300">
                        {(ex.make || ex.model) && (
                          <span className="font-medium text-zinc-100">
                            {[ex.make, ex.model].filter(Boolean).join(" ")}
                          </span>
                        )}
                        {ex.lens && <span className="text-zinc-400">{ex.lens}</span>}
                        {ex.focal_length && <span className="font-mono">{ex.focal_length}</span>}
                        {ex.f_number && <span className="font-mono">{ex.f_number}</span>}
                        {ex.exposure_time && <span className="font-mono">{ex.exposure_time}</span>}
                        {ex.iso && <span className="font-mono">{ex.iso}</span>}
                        {ex.datetime && <span className="font-mono text-zinc-400">拍摄 {ex.datetime}</span>}
                        {ex.has_gps && (
                          <span className="font-mono text-emerald-300">
                            GPS {ex.gps_lat}, {ex.gps_lon}
                          </span>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              );
            })()}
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
                        : t.name === "quality:high_density" || t.name === "quality:ultra_detail" || t.name === "quality:compact_dense"
                        ? "border-amber-400/50 bg-amber-500/15 text-amber-200 font-medium"
                        : t.name === "attr:has_paired_video"
                        ? "border-cyan-400/50 bg-cyan-500/15 text-cyan-200 font-medium"
                        : t.name === "attr:video_cover_orphan"
                        ? "border-zinc-500/50 bg-zinc-800 text-zinc-300"
                        : t.name === "attr:motion_photo" || t.name === "attr:hdr_gainmap" || t.name === "attr:ai_generated"
                        ? "border-violet-400/50 bg-violet-500/15 text-violet-200"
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
