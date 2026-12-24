import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  X,
  ChevronLeft,
  ChevronRight,
  ZoomIn,
  ZoomOut,
  Maximize2,
  Columns2,
  SlidersHorizontal,
  Eye,
  RefreshCw,
  Check,
  AlertTriangle,
} from "lucide-react";
import { apiFetch, authMediaUrl, originalUrl } from "../api";
import { formatBytes } from "../types";

export interface CompareParams {
  target_format: "webp" | "jpeg" | "keep_format" | "webp_lossless" | "lossless_to_webp" | "lossless_only_webp";
  keep_extension?: boolean;
  min_ssim: number;
  min_psnr: number;
  min_saving_ratio: number;
  max_long_edge: number;
  protect_long_strips: boolean;
  skip_ai_meta: boolean;
  allow_lossless_fallback: boolean;
  compress_animated_gif?: boolean;
  allow_strip_motion_photo?: boolean;
  allow_strip_hdr_gainmap?: boolean;
  speed_preset?: "fast" | "balanced";
}

export interface CompareSampleRef {
  id: number;
  filename?: string;
}

interface Props {
  open: boolean;
  items: CompareSampleRef[];
  initialIndex: number;
  initialParams: CompareParams;
  skipReasonLabels: Record<string, string>;
  onClose: () => void;
  onApplyParams?: (params: CompareParams) => void;
}

type CompareMode = "split" | "blink" | "side";

export const CompressCompareModal: React.FC<Props> = ({
  open,
  items,
  initialIndex,
  initialParams,
  skipReasonLabels,
  onClose,
  onApplyParams,
}) => {
  const [idx, setIdx] = useState<number>(initialIndex);
  const [params, setParams] = useState<CompareParams>(initialParams);
  const [paramsDirty, setParamsDirty] = useState<boolean>(false);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>("");
  const [result, setResult] = useState<any>(null);
  const [origCompat, setOrigCompat] = useState<boolean>(false);

  // Comparison view controls: scale is in REAL image pixels (1.0 = 1:1 original pixel, 2.0 = 200%, 4.0 = 400%)
  const [mode, setMode] = useState<CompareMode>("split");
  const [splitPct, setSplitPct] = useState<number>(50);
  const [blinkShowOrig, setBlinkShowOrig] = useState<boolean>(false);
  const [viewMode, setViewMode] = useState<"fit" | "custom">("fit");
  const [zoomScale, setZoomScale] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [vpSize, setVpSize] = useState<{ w: number; h: number }>({ w: 960, h: 640 });
  const [natOrig, setNatOrig] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [draggingSplit, setDraggingSplit] = useState<boolean>(false);
  const [draggingPan, setDraggingPan] = useState<boolean>(false);

  const vpRef = useRef<HTMLDivElement>(null);
  const panStartRef = useRef<{ mx: number; my: number; px: number; py: number; moved: boolean }>({
    mx: 0,
    my: 0,
    px: 0,
    py: 0,
    moved: false,
  });
  const reqSeqRef = useRef<number>(0);

  // Sync on open + lock background document scroll so wheel zoom never scrolls underlying ExportPage
  useEffect(() => {
    if (!open) return;
    setIdx(Math.max(0, Math.min(initialIndex, Math.max(0, items.length - 1))));
    setParams(initialParams);
    setParamsDirty(false);
    setViewMode("fit");
    setZoomScale(1);
    setPan({ x: 0, y: 0 });
    setSplitPct(50);
    setBlinkShowOrig(false);
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = prevOverflow;
    };
  }, [open, initialIndex, items.length]);

  const currentItem = items[idx] || null;

  // Measure viewport reliably on mount, resize, and mode switch
  useEffect(() => {
    if (!open) return;
    const el = vpRef.current;
    if (!el) return;
    const update = () => {
      const r = el.getBoundingClientRect();
      if (r.width > 50 && r.height > 50) {
        setVpSize({ w: Math.round(r.width), h: Math.round(r.height) });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    window.addEventListener("resize", update);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", update);
    };
  }, [open, currentItem?.id, mode]);

  // Fetch compressed candidate in memory for current image + params
  const runCompare = useCallback(async (imageId: number, p: CompareParams) => {
    const seq = ++reqSeqRef.current;
    setLoading(true);
    setError("");
    setOrigCompat(false);
    try {
      const res = await apiFetch("/api/compress/compare", {
        method: "POST",
        body: JSON.stringify({
          image_id: imageId,
          target_format: p.target_format,
          min_ssim: p.min_ssim,
          min_psnr: p.min_psnr,
          min_saving_ratio: p.min_saving_ratio,
          max_long_edge: p.max_long_edge,
          protect_long_strips: p.protect_long_strips,
          skip_ai_meta: p.skip_ai_meta,
          allow_lossless_fallback: p.allow_lossless_fallback,
          compress_animated_gif: Boolean(p.compress_animated_gif),
          allow_strip_motion_photo: Boolean(p.allow_strip_motion_photo),
          allow_strip_hdr_gainmap: Boolean(p.allow_strip_hdr_gainmap),
          speed_preset: p.speed_preset || "fast",
        }),
      });
      if (seq !== reqSeqRef.current) return;
      setResult(res);
      setNatOrig((prev) => (prev.w > 0 && prev.h > 0 ? prev : { w: Number(res.width) || 0, h: Number(res.height) || 0 }));
    } catch (e: any) {
      if (seq !== reqSeqRef.current) return;
      setError(e.message || "试压对比失败");
      setResult(null);
    } finally {
      if (seq === reqSeqRef.current) setLoading(false);
    }
  }, []);

  // Reset cached natural dimensions whenever switching to a different image
  useEffect(() => {
    setNatOrig({ w: 0, h: 0 });
  }, [currentItem?.id]);

  useEffect(() => {
    if (!open || !currentItem) return;
    runCompare(currentItem.id, params);
  }, [open, currentItem?.id, params, runCompare]);

  // Canonical image natural dimensions & fit scale
  const imgDims = useMemo(() => {
    const ow = Math.max(1, natOrig.w || Number(result?.width) || 1000);
    const oh = Math.max(1, natOrig.h || Number(result?.height) || 1000);
    const paneW = mode === "side" ? Math.max(160, Math.floor(vpSize.w / 2)) : Math.max(200, vpSize.w);
    const paneH = Math.max(180, vpSize.h);
    const availW = Math.max(120, paneW - 32);
    const availH = Math.max(120, paneH - 32);
    const fitScale = Math.min(availW / ow, availH / oh, 1);
    return { ow, oh, paneW, paneH, fitScale };
  }, [natOrig, result?.width, result?.height, vpSize, mode]);

  const effectiveScale = viewMode === "fit" ? imgDims.fitScale : zoomScale;
  const minScale = Math.min(0.05, imgDims.fitScale * 0.4);
  const maxScale = 8.0;
  const actualPixelPct = Math.max(1, Math.round(effectiveScale * 100));

  const resetToFit = useCallback(() => {
    setViewMode("fit");
    setZoomScale(imgDims.fitScale);
    setPan({ x: 0, y: 0 });
  }, [imgDims.fitScale]);

  const setExactScale = useCallback(
    (targetScale: number, anchorClientX?: number, anchorClientY?: number) => {
      const nextS = Math.max(minScale, Math.min(maxScale, targetScale));
      const curS = viewMode === "fit" ? imgDims.fitScale : zoomScale;
      const curPan = viewMode === "fit" ? { x: 0, y: 0 } : pan;
      if (anchorClientX !== undefined && anchorClientY !== undefined && vpRef.current) {
        const rect = vpRef.current.getBoundingClientRect();
        let localX = anchorClientX - rect.left;
        const localY = anchorClientY - rect.top;
        if (mode === "side" && localX > rect.width / 2) {
          localX -= rect.width / 2;
        }
        const cx = localX - imgDims.paneW / 2;
        const cy = localY - imgDims.paneH / 2;
        const ratio = nextS / Math.max(1e-6, curS);
        setPan({
          x: cx - (cx - curPan.x) * ratio,
          y: cy - (cy - curPan.y) * ratio,
        });
      } else {
        // Keep current view center anchored while scaling via toolbar buttons
        const ratio = nextS / Math.max(1e-6, curS);
        setPan({
          x: curPan.x * ratio,
          y: curPan.y * ratio,
        });
      }
      setViewMode("custom");
      setZoomScale(nextS);
    },
    [minScale, maxScale, viewMode, imgDims, zoomScale, pan, mode]
  );

  const stepZoom = useCallback(
    (factor: number) => {
      const curS = viewMode === "fit" ? imgDims.fitScale : zoomScale;
      setExactScale(curS * factor);
    },
    [viewMode, imgDims.fitScale, zoomScale, setExactScale]
  );

  // Native non-passive wheel listener anchored right under mouse pointer!
  useEffect(() => {
    const el = vpRef.current;
    if (!open || !el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const factor = e.deltaY < 0 ? 1.25 : 1 / 1.25;
      const curS = viewMode === "fit" ? imgDims.fitScale : zoomScale;
      setExactScale(curS * factor, e.clientX, e.clientY);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [open, currentItem?.id, viewMode, imgDims.fitScale, zoomScale, setExactScale]);

  // Keyboard shortcuts: Esc, Left/Right navigate, Space hold peek original, +/-/0 zoom
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === "Escape") {
        onClose();
      } else if (e.key === "ArrowLeft" && idx > 0) {
        setIdx((i) => i - 1);
        setViewMode("fit");
        setPan({ x: 0, y: 0 });
      } else if (e.key === "ArrowRight" && idx < items.length - 1) {
        setIdx((i) => i + 1);
        setViewMode("fit");
        setPan({ x: 0, y: 0 });
      } else if (e.code === "Space") {
        e.preventDefault();
        setBlinkShowOrig(true);
      } else if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        stepZoom(1.25);
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        stepZoom(1 / 1.25);
      } else if (e.key === "0") {
        e.preventDefault();
        resetToFit();
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        setBlinkShowOrig(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [open, idx, items.length, onClose, stepZoom, resetToFit]);

  // Global mouse listeners while dragging split handle or panning
  useEffect(() => {
    if (!draggingSplit && !draggingPan) return;
    const onMove = (e: MouseEvent) => {
      if (draggingSplit && vpRef.current) {
        const rect = vpRef.current.getBoundingClientRect();
        const pct = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
        setSplitPct(Math.max(2, Math.min(98, pct)));
      } else if (draggingPan) {
        const dx = e.clientX - panStartRef.current.mx;
        const dy = e.clientY - panStartRef.current.my;
        if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
          panStartRef.current.moved = true;
        }
        setPan({ x: panStartRef.current.px + dx, y: panStartRef.current.py + dy });
      }
    };
    const onUp = () => {
      if (draggingPan && mode === "blink" && !panStartRef.current.moved) {
        setBlinkShowOrig((v) => !v);
      }
      setDraggingSplit(false);
      setDraggingPan(false);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [draggingSplit, draggingPan, mode]);

  const startPan = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    panStartRef.current = {
      mx: e.clientX,
      my: e.clientY,
      px: viewMode === "fit" ? 0 : pan.x,
      py: viewMode === "fit" ? 0 : pan.y,
      moved: false,
    };
    if (viewMode === "fit") {
      // Allow dragging even if currently in fit mode by switching cleanly to current fit scale
      setViewMode("custom");
      setZoomScale(imgDims.fitScale);
    }
    setDraggingPan(true);
  };

  const handleDoubleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (viewMode === "fit" || effectiveScale < 1.0 - 0.05) {
      setExactScale(1.0, e.clientX, e.clientY);
    } else if (effectiveScale < 1.95) {
      setExactScale(2.0, e.clientX, e.clientY);
    } else {
      resetToFit();
    }
  };

  if (!open || !currentItem) return null;

  const origSrc = originalUrl(currentItem.id, { compat: origCompat });
  const compSrc = result?.compressed_url ? authMediaUrl(result.compressed_url) : "";
  const canCompareVisual = Boolean(compSrc);

  // Compute exact CSS pixel box & absolute center coordinates (zero transform:scale blur, zero flex-shrink clipping!)
  const dispW = Math.max(16, Math.round(imgDims.ow * effectiveScale));
  const dispH = Math.max(16, Math.round(imgDims.oh * effectiveScale));
  const curPanX = viewMode === "fit" ? 0 : pan.x;
  const curPanY = viewMode === "fit" ? 0 : pan.y;
  const posLeft = Math.round(imgDims.paneW / 2 - dispW / 2 + curPanX);
  const posTop = Math.round(imgDims.paneH / 2 - dispH / 2 + curPanY);

  const handleOrigLoaded = (e: React.SyntheticEvent<HTMLImageElement>) => {
    const nw = e.currentTarget.naturalWidth;
    const nh = e.currentTarget.naturalHeight;
    if (nw > 0 && nh > 0 && (natOrig.w !== nw || natOrig.h !== nh)) {
      setNatOrig({ w: nw, h: nh });
    }
  };

  const imgBoxStyle: React.CSSProperties = {
    position: "absolute",
    left: `${posLeft}px`,
    top: `${posTop}px`,
    width: `${dispW}px`,
    height: `${dispH}px`,
    maxWidth: "none",
    maxHeight: "none",
    objectFit: "contain",
    imageRendering: actualPixelPct >= 200 ? "pixelated" : "auto",
  };

  const updateParam = <K extends keyof CompareParams>(key: K, val: CompareParams[K]) => {
    setParams((prev) => {
      const next = { ...prev, [key]: val };
      if (key === "min_ssim") {
        const v = Number(val);
        next.min_psnr = v >= 0.99 ? 41 : v >= 0.985 ? 38 : 35;
      }
      return next;
    });
    setParamsDirty(true);
  };

  const savingPct = result ? (Number(result.saving_ratio || 0) * 100).toFixed(1) : "0.0";
  const isPassed = result?.status === "ok";

  return (
    <div
      style={{ position: "fixed", top: 0, right: 0, bottom: 0, left: 0 }}
      className="z-[70] flex flex-col bg-black/95 text-zinc-100 select-none"
    >
      {/* Top Info & Mode Bar */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-950/95 px-4 py-2 text-xs">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span className="max-w-52 truncate font-semibold text-white" title={result?.path || currentItem.filename}>
            {result?.filename || currentItem.filename || `#${currentItem.id}`}
          </span>

          {result && (
            <>
              <span className="font-mono text-[11px] text-zinc-400">
                {result.width}×{result.height}
                {result.downscaled ? ` → ${result.new_width}×${result.new_height}` : ""}
              </span>
              {canCompareVisual && (
                <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
                  {formatBytes(result.orig_bytes)} → {formatBytes(result.new_bytes)} (
                  {Number(result.saving_ratio) >= 0 ? `-${savingPct}%` : `+${Math.abs(Number(savingPct))}%`})
                </span>
              )}
              {result.ssim > 0 && canCompareVisual && (
                <span className="font-mono text-[11px] text-sky-300">
                  SSIM {result.ssim} (最差块 {result.min_block_ssim}) · PSNR {result.psnr} dB
                </span>
              )}
              {isPassed ? (
                <span className="rounded bg-emerald-600/25 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                  ✓ 通过门禁 · {result.used_quality}
                </span>
              ) : (
                <span className="flex items-center gap-1 rounded bg-amber-500/20 px-2 py-0.5 text-[11px] text-amber-300">
                  <AlertTriangle className="h-3 w-3" />
                  跳过: {skipReasonLabels[result.reason] || result.reason}
                  {result.used_quality ? ` (${result.used_quality})` : ""}
                </span>
              )}
            </>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {/* Compare View Modes */}
          <div className="flex rounded-lg border border-zinc-800 bg-zinc-900 p-0.5">
            {(
              [
                ["split", "卷帘对比", SlidersHorizontal],
                ["blink", "点击/空格闪切", Eye],
                ["side", "左右并排", Columns2],
              ] as const
            ).map(([m, label, Icon]) => (
              <button
                key={m}
                type="button"
                onClick={() => setMode(m)}
                className={`flex items-center gap-1 rounded px-2 py-1 text-[11px] transition ${
                  mode === m ? "bg-sky-600 font-medium text-white" : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Icon className="h-3 w-3" /> {label}
              </button>
            ))}
          </div>

          {/* Zoom Controls */}
          <div className="flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 text-[11px]">
            <button
              type="button"
              onClick={resetToFit}
              className={`rounded px-1.5 py-0.5 ${
                viewMode === "fit" ? "bg-sky-600 text-white" : "text-zinc-300 hover:bg-zinc-800"
              }`}
              title="适应窗口 (0)"
            >
              <Maximize2 className="h-3 w-3" />
            </button>
            <button
              type="button"
              onClick={() => setExactScale(1.0)}
              className={`rounded px-1.5 py-0.5 ${
                viewMode === "custom" && actualPixelPct >= 95 && actualPixelPct <= 105
                  ? "bg-sky-600 text-white"
                  : "text-zinc-300 hover:bg-zinc-800"
              }`}
              title="1:1 原像素"
            >
              1:1
            </button>
            <button
              type="button"
              onClick={() => setExactScale(2.0)}
              className={`rounded px-1.5 py-0.5 ${
                viewMode === "custom" && actualPixelPct >= 195 && actualPixelPct <= 205
                  ? "bg-sky-600 text-white"
                  : "text-zinc-300 hover:bg-zinc-800"
              }`}
              title="放大 200% 看像素细节"
            >
              200%
            </button>
            <button
              type="button"
              onClick={() => setExactScale(4.0)}
              className={`rounded px-1.5 py-0.5 ${
                viewMode === "custom" && actualPixelPct >= 390 && actualPixelPct <= 410
                  ? "bg-sky-600 text-white"
                  : "text-zinc-300 hover:bg-zinc-800"
              }`}
              title="放大 400% 看边缘压缩噪点"
            >
              400%
            </button>
            <button
              type="button"
              onClick={() => stepZoom(1 / 1.25)}
              className="rounded p-0.5 text-zinc-400 hover:bg-zinc-800 hover:text-white"
              title="缩小 (-)"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <input
              type="range"
              min={Math.max(10, Math.round(minScale * 100))}
              max={600}
              value={Math.min(600, actualPixelPct)}
              onChange={(e) => setExactScale(Number(e.target.value) / 100)}
              title="拖动滑块自由缩放倍率"
              className="hidden w-20 accent-sky-500 sm:block"
            />
            <span className="min-w-10 text-center font-mono text-[10px] text-sky-300">{actualPixelPct}%</span>
            <button
              type="button"
              onClick={() => stepZoom(1.25)}
              className="rounded p-0.5 text-zinc-400 hover:bg-zinc-800 hover:text-white"
              title="放大 (+)"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
          </div>

          {/* Sample Prev / Next */}
          {items.length > 1 && (
            <div className="flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 text-[11px]">
              <button
                type="button"
                disabled={idx <= 0}
                onClick={() => {
                  setIdx((i) => Math.max(0, i - 1));
                  setViewMode("fit");
                  setPan({ x: 0, y: 0 });
                }}
                className="rounded p-0.5 text-zinc-300 hover:bg-zinc-800 disabled:opacity-30"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <span className="font-mono text-[10px] text-zinc-400">
                {idx + 1}/{items.length}
              </span>
              <button
                type="button"
                disabled={idx >= items.length - 1}
                onClick={() => {
                  setIdx((i) => Math.min(items.length - 1, i + 1));
                  setViewMode("fit");
                  setPan({ x: 0, y: 0 });
                }}
                className="rounded p-0.5 text-zinc-300 hover:bg-zinc-800 disabled:opacity-30"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg bg-zinc-800 p-1.5 text-zinc-300 hover:bg-zinc-700 hover:text-white"
            title="关闭 (Esc)"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Live Parameter Tweaker Strip */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 bg-zinc-900/80 px-4 py-1.5 text-[11px]">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-zinc-400">实时调参试看（不改原图）:</span>
          <select
            value={params.target_format}
            onChange={(e) => updateParam("target_format", e.target.value as CompareParams["target_format"])}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-zinc-100"
          >
            <option value="webp">WebP 高画质</option>
            <option value="lossless_only_webp">仅原生无损(PNG/BMP)转 WebP</option>
            <option value="lossless_to_webp">原生无损转 WebP / 其余保持</option>
            <option value="jpeg">4:4:4 JPEG</option>
            <option value="keep_format">保持原格式</option>
            <option value="webp_lossless">WebP 无损</option>
          </select>

          <select
            disabled={params.target_format === "webp_lossless"}
            value={params.min_ssim}
            onChange={(e) => updateParam("min_ssim", Number(e.target.value))}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-zinc-100 disabled:opacity-40"
          >
            <option value={0.99}>SSIM ≥ 0.99 (极严)</option>
            <option value={0.985}>SSIM ≥ 0.985 (视觉无损)</option>
            <option value={0.975}>SSIM ≥ 0.975 (高省空间)</option>
            <option value={0.96}>SSIM ≥ 0.96 (强压)</option>
          </select>

          <select
            value={params.max_long_edge}
            onChange={(e) => updateParam("max_long_edge", Number(e.target.value))}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-zinc-100"
          >
            <option value={0}>不降分辨率</option>
            <option value={3840}>限 4K (3840px)</option>
            <option value={2560}>限 2K (2560px)</option>
            <option value={1920}>限 1080P (1920px)</option>
          </select>

          <label className="flex cursor-pointer items-center gap-1 text-zinc-300">
            <input
              type="checkbox"
              checked={params.protect_long_strips}
              onChange={(e) => updateParam("protect_long_strips", e.target.checked)}
              className="accent-sky-500"
            />
            长图保护
          </label>

          <label
            className="flex cursor-pointer items-center gap-1 text-zinc-300"
            title="取消勾选即可对含 AI 绘图参数的 PNG 试压对比（预览不改原图）"
          >
            <input
              type="checkbox"
              checked={params.skip_ai_meta}
              onChange={(e) => updateParam("skip_ai_meta", e.target.checked)}
              className="accent-sky-500"
            />
            保护 AI 信息
          </label>

          <label
            className="flex cursor-pointer items-center gap-1 text-zinc-300"
            title="勾选后可将真动图 GIF/APNG 实时试转为动态 WebP 对比（预览不改原图）"
          >
            <input
              type="checkbox"
              checked={Boolean(params.compress_animated_gif)}
              onChange={(e) => updateParam("compress_animated_gif", e.target.checked)}
              className="accent-sky-500"
            />
            动图转动态 WebP
          </label>
        </div>

        <div className="flex items-center gap-2">
          {mode === "split" && canCompareVisual && (
            <div className="hidden items-center gap-1.5 text-[10px] text-zinc-400 md:flex">
              <span>卷帘:</span>
              <input
                type="range"
                min={2}
                max={98}
                value={Math.round(splitPct)}
                onChange={(e) => setSplitPct(Number(e.target.value))}
                className="w-24 accent-sky-500"
              />
            </div>
          )}
          {mode === "blink" && canCompareVisual && (
            <button
              type="button"
              onMouseDown={() => setBlinkShowOrig(true)}
              onMouseUp={() => setBlinkShowOrig(false)}
              onMouseLeave={() => setBlinkShowOrig(false)}
              className="rounded bg-amber-600/80 px-2.5 py-0.5 text-[11px] font-medium text-white hover:bg-amber-500"
            >
              按住看原图 (Space)
            </button>
          )}
          {paramsDirty && onApplyParams && (
            <button
              type="button"
              onClick={() => {
                onApplyParams(params);
                setParamsDirty(false);
              }}
              className="flex items-center gap-1 rounded bg-emerald-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-emerald-500"
            >
              <Check className="h-3 w-3" /> 应用此参数回通道三
            </button>
          )}
        </div>
      </div>

      {/* Main Comparison Canvas */}
      <div
        ref={vpRef}
        onMouseDown={startPan}
        onDoubleClick={handleDoubleClick}
        className={`relative min-h-0 flex-1 overflow-hidden bg-[radial-gradient(#27272a_1px,transparent_1px)] [background-size:18px_18px] ${
          draggingPan ? "cursor-grabbing" : "cursor-grab"
        }`}
      >
        {loading && (
          <div className="pointer-events-none absolute inset-0 z-30 flex items-center justify-center bg-black/45">
            <div className="flex items-center gap-2 rounded-xl border border-zinc-700 bg-zinc-950/90 px-4 py-2.5 text-xs text-sky-300 shadow-xl">
              <RefreshCw className="h-4 w-4 animate-spin" /> 正在内存实时试压并计算 SSIM / PSNR...
            </div>
          </div>
        )}

        {error && !loading && (
          <div className="flex h-full items-center justify-center p-6 text-sm text-rose-400">{error}</div>
        )}

        {/* Protected/skipped image without candidate blob: still full zoom & pan! */}
        {!error && result && !canCompareVisual && !loading && (
          <>
            <img
              src={origSrc}
              alt={result.filename}
              draggable={false}
              onLoad={handleOrigLoaded}
              onError={() => !origCompat && setOrigCompat(true)}
              style={imgBoxStyle}
              className="pointer-events-none"
            />
            <div className="pointer-events-auto absolute left-1/2 top-3 z-20 flex max-w-[90vw] -translate-x-1/2 flex-wrap items-center justify-center gap-2 rounded-lg border border-amber-500/40 bg-amber-950/90 px-4 py-2 text-xs text-amber-100 shadow-xl backdrop-blur">
              <span>
                此图当前命中安全护栏未生成压缩图：<b>{skipReasonLabels[result.reason] || result.reason}</b>
              </span>
              {result.reason === "animated" && (
                <button
                  type="button"
                  onMouseDown={(e) => e.stopPropagation()}
                  onClick={() => updateParam("compress_animated_gif", true)}
                  className="rounded bg-sky-600 px-2.5 py-0.5 text-[11px] font-medium text-white hover:bg-sky-500"
                >
                  试转动态 WebP 卷帘对比（保留动效 · 不改原图）
                </button>
              )}
              {result.reason === "ai_meta_protected" && (
                <button
                  type="button"
                  onMouseDown={(e) => e.stopPropagation()}
                  onClick={() => updateParam("skip_ai_meta", false)}
                  className="rounded bg-sky-600 px-2.5 py-0.5 text-[11px] font-medium text-white hover:bg-sky-500"
                >
                  忽略 AI 保护试看卷帘对比（不改原图）
                </button>
              )}
              {result.reason === "alpha_channel_jpeg" && (
                <button
                  type="button"
                  onMouseDown={(e) => e.stopPropagation()}
                  onClick={() => updateParam("target_format", "webp")}
                  className="rounded bg-sky-600 px-2.5 py-0.5 text-[11px] font-medium text-white hover:bg-sky-500"
                >
                  切 WebP 保留透明并试看对比（不改原图）
                </button>
              )}
              {items.length > 1 && idx < items.length - 1 && (
                <button
                  type="button"
                  onMouseDown={(e) => e.stopPropagation()}
                  onClick={() => {
                    setIdx((i) => Math.min(items.length - 1, i + 1));
                    setViewMode("fit");
                    setPan({ x: 0, y: 0 });
                  }}
                  className="rounded bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-200 hover:bg-zinc-700"
                >
                  看下一张 →
                </button>
              )}
            </div>
          </>
        )}

        {/* Mode 1: Split Curtain (Pure overflow:hidden clipping with explicit top/bottom for full browser compat!) */}
        {!error && canCompareVisual && mode === "split" && (
          <>
            {/* Bottom Layer: Compressed (Right side) */}
            <div
              style={{ position: "absolute", top: 0, right: 0, bottom: 0, left: 0, overflow: "hidden" }}
              className="pointer-events-none"
            >
              <img src={compSrc} alt="压缩后" draggable={false} style={imgBoxStyle} />
            </div>

            {/* Top Layer: Original (Left side, clipped cleanly by outer width + overflow:hidden) */}
            <div
              className="pointer-events-none"
              style={{
                position: "absolute",
                top: 0,
                bottom: 0,
                left: 0,
                width: blinkShowOrig ? "100%" : `${splitPct}%`,
                overflow: "hidden",
              }}
            >
              <div style={{ position: "relative", width: `${vpSize.w}px`, height: "100%" }}>
                <img
                  src={origSrc}
                  alt="原图"
                  draggable={false}
                  onLoad={handleOrigLoaded}
                  onError={() => !origCompat && setOrigCompat(true)}
                  style={imgBoxStyle}
                />
              </div>
            </div>

            {/* Corner Floating Labels */}
            <div className="pointer-events-none absolute left-3 top-3 z-20 rounded-md border border-amber-500/50 bg-black/80 px-2.5 py-1 text-[11px] font-medium text-amber-200 backdrop-blur">
              ← 左侧：原图 · {formatBytes(result.orig_bytes)} ({result.width}×{result.height})
            </div>
            <div className="pointer-events-none absolute right-3 top-3 z-20 rounded-md border border-sky-500/60 bg-black/80 px-2.5 py-1 text-[11px] font-medium text-sky-200 backdrop-blur">
              右侧：压缩后 · {formatBytes(result.new_bytes)} ({result.new_width}×{result.new_height} · {result.used_quality}) →
            </div>

            {/* High-Contrast Draggable Vertical Split Curtain Divider + Moving Labels */}
            {!blinkShowOrig && (
              <div
                onMouseDown={(e) => {
                  e.stopPropagation();
                  setDraggingSplit(true);
                }}
                onDoubleClick={(e) => {
                  e.stopPropagation();
                  setSplitPct(50);
                }}
                title="左右拖动分界线对比原图与压缩后（双击复位到 50%）"
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  left: `${splitPct}%`,
                  width: "36px",
                  marginLeft: "-18px",
                  zIndex: 25,
                  cursor: "ew-resize",
                }}
              >
                {/* Dual-stroke high-contrast vertical line (always visible on pure white OR pure black!) */}
                <div
                  style={{
                    position: "absolute",
                    top: 0,
                    bottom: 0,
                    left: "50%",
                    width: "3px",
                    marginLeft: "-1.5px",
                    backgroundColor: "#38bdf8",
                    boxShadow: "0 0 0 1px rgba(0,0,0,0.95), 0 0 10px rgba(0,0,0,0.9)",
                  }}
                />
                {/* Moving inline tags right next to the divider so you always know which side is which */}
                <div
                  style={{
                    position: "absolute",
                    top: "44px",
                    right: "22px",
                    whiteSpace: "nowrap",
                  }}
                  className="pointer-events-none rounded bg-amber-600/90 px-1.5 py-0.5 text-[10px] font-bold text-white shadow"
                >
                  ◀ 原图
                </div>
                <div
                  style={{
                    position: "absolute",
                    top: "44px",
                    left: "22px",
                    whiteSpace: "nowrap",
                  }}
                  className="pointer-events-none rounded bg-sky-600/90 px-1.5 py-0.5 text-[10px] font-bold text-white shadow"
                >
                  压缩后 ▶
                </div>
                {/* Center Circular Grab Handle */}
                <div
                  style={{
                    position: "absolute",
                    top: "50%",
                    left: "50%",
                    width: "40px",
                    height: "40px",
                    marginTop: "-20px",
                    marginLeft: "-20px",
                    boxShadow: "0 0 0 2px rgba(0,0,0,0.85), 0 4px 16px rgba(0,0,0,0.7)",
                  }}
                  className="flex items-center justify-center rounded-full border-2 border-white bg-sky-500 text-xs font-extrabold text-white"
                >
                  ◄►
                </div>
              </div>
            )}
          </>
        )}

        {/* Mode 2: Blink Toggle (click toggles orig/compressed, drag pans, Space peeks original!) */}
        {!error && canCompareVisual && mode === "blink" && (
          <>
            <div
              style={{ position: "absolute", top: 0, right: 0, bottom: 0, left: 0, overflow: "hidden" }}
              className="pointer-events-none"
            >
              <img
                src={compSrc}
                alt="压缩后"
                draggable={false}
                style={{ ...imgBoxStyle, opacity: blinkShowOrig ? 0 : 1 }}
              />
              <img
                src={origSrc}
                alt="原图"
                draggable={false}
                onLoad={handleOrigLoaded}
                onError={() => !origCompat && setOrigCompat(true)}
                style={{ ...imgBoxStyle, opacity: blinkShowOrig ? 1 : 0 }}
              />
            </div>

            <div className="pointer-events-none absolute left-1/2 top-3 z-20 -translate-x-1/2 rounded-full border border-zinc-700 bg-black/80 px-4 py-1 text-xs font-semibold backdrop-blur">
              {blinkShowOrig ? (
                <span className="text-amber-300">
                  当前显示：原图 ({formatBytes(result.orig_bytes)} · {result.width}×{result.height}) — 单击或松开空格回压缩图
                </span>
              ) : (
                <span className="text-sky-300">
                  当前显示：压缩后 ({formatBytes(result.new_bytes)} · {result.used_quality}) — 单击/空格切原图 · 拖拽可平移
                </span>
              )}
            </div>
          </>
        )}

        {/* Mode 3: Side-by-Side Synchronized Zoom & Pan */}
        {!error && canCompareVisual && mode === "side" && (
          <div className="grid h-full w-full grid-cols-2 divide-x divide-zinc-700">
            <div className="relative h-full overflow-hidden">
              <img
                src={origSrc}
                alt="原图"
                draggable={false}
                onLoad={handleOrigLoaded}
                onError={() => !origCompat && setOrigCompat(true)}
                style={imgBoxStyle}
                className="pointer-events-none"
              />
              <div className="pointer-events-none absolute left-3 top-3 z-20 rounded bg-black/75 px-2.5 py-1 text-[11px] font-medium text-zinc-100">
                原图 · {formatBytes(result.orig_bytes)} ({result.width}×{result.height})
              </div>
            </div>
            <div className="relative h-full overflow-hidden">
              <img
                src={compSrc}
                alt="压缩后"
                draggable={false}
                style={imgBoxStyle}
                className="pointer-events-none"
              />
              <div className="pointer-events-none absolute left-3 top-3 z-20 rounded bg-black/75 px-2.5 py-1 text-[11px] font-medium text-sky-200">
                压缩后 · {formatBytes(result.new_bytes)} ({result.new_width}×{result.new_height} · {result.used_quality})
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Always-visible Split Curtain Slider Bar in split mode */}
      {canCompareVisual && mode === "split" && (
        <div className="flex shrink-0 items-center justify-center gap-3 border-t border-zinc-800 bg-zinc-900/95 px-4 py-2 text-xs">
          <span className="font-medium text-amber-300">◀ 原图 ({Math.round(splitPct)}%)</span>
          <input
            type="range"
            min={0}
            max={100}
            value={Math.round(splitPct)}
            onChange={(e) => setSplitPct(Number(e.target.value))}
            className="w-64 max-w-[55vw] cursor-ew-resize accent-sky-400"
          />
          <span className="font-medium text-sky-300">压缩后 ({100 - Math.round(splitPct)}%) ▶</span>
          <button
            type="button"
            onClick={() => setSplitPct(50)}
            className="rounded bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-300 hover:bg-zinc-700"
          >
            居中 50%
          </button>
        </div>
      )}

      {/* Bottom Tip Strip */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-t border-zinc-800 bg-zinc-950 px-4 py-1.5 text-[11px] text-zinc-400">
        <span>
          操作提示：滚轮定点缩放 / 双击切 1:1⇄200%⇄适屏 / 键 +/- 缩放 / 键 0 复原 · 拖动画布平移 · 拖动中间 ◄► 滑动卷帘 · 按住空格瞬看原图 · ←/→ 切图
        </span>
        <span className="text-zinc-500">所有试压均在内存中实时完成，原文件零改动</span>
      </div>
    </div>
  );
};
