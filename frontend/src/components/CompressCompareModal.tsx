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
  target_format: "webp" | "jpeg" | "keep_format" | "webp_lossless";
  min_ssim: number;
  min_psnr: number;
  min_saving_ratio: number;
  max_long_edge: number;
  protect_long_strips: boolean;
  skip_ai_meta: boolean;
  allow_lossless_fallback: boolean;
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

  // Comparison view controls
  const [mode, setMode] = useState<CompareMode>("split");
  const [splitPct, setSplitPct] = useState<number>(50);
  const [blinkShowOrig, setBlinkShowOrig] = useState<boolean>(false);
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [vpSize, setVpSize] = useState<{ w: number; h: number }>({ w: 960, h: 640 });
  const [natOrig, setNatOrig] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [draggingSplit, setDraggingSplit] = useState<boolean>(false);
  const [draggingPan, setDraggingPan] = useState<boolean>(false);

  const vpRef = useRef<HTMLDivElement>(null);
  const panStartRef = useRef<{ mx: number; my: number; px: number; py: number }>({ mx: 0, my: 0, px: 0, py: 0 });
  const reqSeqRef = useRef<number>(0);

  // Sync on open
  useEffect(() => {
    if (!open) return;
    setIdx(Math.max(0, Math.min(initialIndex, Math.max(0, items.length - 1))));
    setParams(initialParams);
    setParamsDirty(false);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setSplitPct(50);
  }, [open, initialIndex, items.length]);

  const currentItem = items[idx] || null;

  // Measure viewport cleanly for pixel-exact 1:1 / 200% / 400% zoom
  useEffect(() => {
    if (!open || !vpRef.current) return;
    const el = vpRef.current;
    const update = () => {
      setVpSize({ w: Math.max(200, el.clientWidth), h: Math.max(200, el.clientHeight) });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [open, mode]);

  // Fetch compressed candidate in memory for current image + params
  const runCompare = useCallback(
    async (imageId: number, p: CompareParams) => {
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
          }),
        });
        if (seq !== reqSeqRef.current) return;
        setResult(res);
        setNatOrig({ w: Number(res.width) || 0, h: Number(res.height) || 0 });
      } catch (e: any) {
        if (seq !== reqSeqRef.current) return;
        setError(e.message || "试压对比失败");
        setResult(null);
      } finally {
        if (seq === reqSeqRef.current) setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (!open || !currentItem) return;
    runCompare(currentItem.id, params);
  }, [open, currentItem?.id, params, runCompare]);

  // Keyboard shortcuts: Esc, Left/Right navigate, Space hold blink, 1/2/4 zoom
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === "Escape") {
        onClose();
      } else if (e.key === "ArrowLeft" && idx > 0) {
        setIdx((i) => i - 1);
        setZoom(1);
        setPan({ x: 0, y: 0 });
      } else if (e.key === "ArrowRight" && idx < items.length - 1) {
        setIdx((i) => i + 1);
        setZoom(1);
        setPan({ x: 0, y: 0 });
      } else if (e.code === "Space") {
        e.preventDefault();
        setBlinkShowOrig(true);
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
  }, [open, idx, items.length, mode, onClose]);

  // Canonical fitted box dimensions so original & compressed (even downscaled) overlap pixel-for-pixel
  const fitBox = useMemo(() => {
    const availW = mode === "side" ? Math.max(160, vpSize.w / 2 - 24) : Math.max(180, vpSize.w - 32);
    const availH = Math.max(180, vpSize.h - 32);
    const ow = natOrig.w || result?.width || 1000;
    const oh = natOrig.h || result?.height || 1000;
    const scaleFit = Math.min(availW / ow, availH / oh, 1);
    const baseW = Math.max(60, Math.round(ow * scaleFit));
    const baseH = Math.max(60, Math.round(oh * scaleFit));
    const oneToOneZoom = ow / Math.max(1, baseW);
    return { baseW, baseH, ow, oh, oneToOneZoom };
  }, [vpSize, natOrig, result?.width, result?.height, mode]);

  const actualPixelPct = Math.round((zoom / Math.max(0.01, fitBox.oneToOneZoom)) * 100);

  const setPixelZoom = (factor: number | "fit") => {
    if (factor === "fit") {
      setZoom(1);
      setPan({ x: 0, y: 0 });
      return;
    }
    const nextZ = Math.max(0.25, Math.min(fitBox.oneToOneZoom * 6, fitBox.oneToOneZoom * factor));
    setZoom(nextZ);
    setPan({ x: 0, y: 0 });
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
    const maxZ = Math.max(8, fitBox.oneToOneZoom * 6);
    setZoom((prev) => {
      const next = Math.max(0.5, Math.min(maxZ, prev * factor));
      if (next <= 1.01) setPan({ x: 0, y: 0 });
      return next;
    });
  };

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
        setPan({ x: panStartRef.current.px + dx, y: panStartRef.current.py + dy });
      }
    };
    const onUp = () => {
      setDraggingSplit(false);
      setDraggingPan(false);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [draggingSplit, draggingPan]);

  const startPan = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    if (mode === "blink") {
      setBlinkShowOrig(true);
      return;
    }
    panStartRef.current = { mx: e.clientX, my: e.clientY, px: pan.x, py: pan.y };
    setDraggingPan(true);
  };

  const endMouseInViewport = () => {
    if (mode === "blink") setBlinkShowOrig(false);
  };

  if (!open || !currentItem) return null;

  const origSrc = originalUrl(currentItem.id, { compat: origCompat });
  const compSrc = result?.compressed_url ? authMediaUrl(result.compressed_url) : "";
  const canCompareVisual = Boolean(compSrc);
  const imgTransform = `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`;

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
    <div className="fixed inset-0 z-[70] flex flex-col bg-black/95 text-zinc-100 select-none">
      {/* Top Info & Mode Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-950/95 px-4 py-2.5 text-xs">
        <div className="flex min-w-0 flex-wrap items-center gap-2.5">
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
                ["blink", "按住闪切", Eye],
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

          {/* Zoom Quick Buttons */}
          <div className="flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => setPixelZoom("fit")}
              className="rounded px-1.5 py-0.5 text-zinc-300 hover:bg-zinc-800"
              title="适应窗口"
            >
              <Maximize2 className="h-3 w-3" />
            </button>
            <button
              type="button"
              onClick={() => setPixelZoom(1)}
              className="rounded px-1.5 py-0.5 text-zinc-300 hover:bg-zinc-800"
              title="1:1 原像素"
            >
              1:1
            </button>
            <button
              type="button"
              onClick={() => setPixelZoom(2)}
              className="rounded px-1.5 py-0.5 text-zinc-300 hover:bg-zinc-800"
              title="放大 200% 看像素细节"
            >
              200%
            </button>
            <button
              type="button"
              onClick={() => setPixelZoom(4)}
              className="rounded px-1.5 py-0.5 text-zinc-300 hover:bg-zinc-800"
              title="放大 400% 看边缘压缩噪点"
            >
              400%
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, z / 1.25))}
              className="rounded p-0.5 text-zinc-400 hover:bg-zinc-800 hover:text-white"
            >
              <ZoomOut className="h-3 w-3" />
            </button>
            <span className="min-w-10 text-center font-mono text-[10px] text-sky-300">{actualPixelPct}%</span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(Math.max(8, fitBox.oneToOneZoom * 6), z * 1.25))}
              className="rounded p-0.5 text-zinc-400 hover:bg-zinc-800 hover:text-white"
            >
              <ZoomIn className="h-3 w-3" />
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
                  setZoom(1);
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
                  setZoom(1);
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
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 bg-zinc-900/80 px-4 py-1.5 text-[11px]">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-zinc-400">实时调参试看（不改原图）:</span>
          <select
            value={params.target_format}
            onChange={(e) => updateParam("target_format", e.target.value as CompareParams["target_format"])}
            className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-zinc-100"
          >
            <option value="webp">WebP 高画质</option>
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
        </div>

        <div className="flex items-center gap-2">
          {mode === "split" && (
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
        onWheel={handleWheel}
        onMouseDown={startPan}
        onMouseUp={endMouseInViewport}
        onMouseLeave={endMouseInViewport}
        className={`relative flex-1 overflow-hidden bg-[radial-gradient(#27272a_1px,transparent_1px)] [background-size:18px_18px] ${
          mode === "blink" ? "cursor-pointer" : draggingPan ? "cursor-grabbing" : "cursor-grab"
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

        {!error && result && !canCompareVisual && !loading && (
          <div className="flex h-full flex-col items-center justify-center gap-3 p-6 text-center">
            <img
              src={origSrc}
              alt={result.filename}
              onError={() => !origCompat && setOrigCompat(true)}
              className="max-h-[65vh] max-w-[80vw] rounded border border-zinc-800 object-contain"
            />
            <div className="rounded-lg border border-amber-500/40 bg-amber-950/30 px-4 py-2 text-xs text-amber-200">
              此图受安全护栏保护，不会压缩：<b>{skipReasonLabels[result.reason] || result.reason}</b>
            </div>
          </div>
        )}

        {!error && canCompareVisual && mode === "split" && (
          <>
            {/* Bottom layer: Compressed (Right side) */}
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <img
                src={compSrc}
                alt="压缩后"
                draggable={false}
                style={{
                  width: fitBox.baseW,
                  height: fitBox.baseH,
                  transform: imgTransform,
                  imageRendering: actualPixelPct >= 200 ? "pixelated" : "auto",
                }}
                className="max-w-none object-fill"
              />
            </div>

            {/* Top layer: Original (Left side, clipped in viewport space; hold Space peeks 100% original!) */}
            <div
              className="pointer-events-none absolute inset-0 flex items-center justify-center"
              style={{ clipPath: blinkShowOrig ? "inset(0 0% 0 0)" : `inset(0 ${100 - splitPct}% 0 0)` }}
            >
              <img
                src={origSrc}
                alt="原图"
                draggable={false}
                onLoad={(e) => {
                  const nw = e.currentTarget.naturalWidth;
                  const nh = e.currentTarget.naturalHeight;
                  if (nw > 0 && nh > 0 && (natOrig.w === 0 || natOrig.h === 0)) {
                    setNatOrig({ w: nw, h: nh });
                  }
                }}
                onError={() => !origCompat && setOrigCompat(true)}
                style={{
                  width: fitBox.baseW,
                  height: fitBox.baseH,
                  transform: imgTransform,
                  imageRendering: actualPixelPct >= 200 ? "pixelated" : "auto",
                }}
                className="max-w-none object-fill"
              />
            </div>

            {/* Corner Floating Labels */}
            <div className="pointer-events-none absolute left-3 top-3 z-20 rounded-md border border-zinc-700/80 bg-black/75 px-2.5 py-1 text-[11px] font-medium text-zinc-100 backdrop-blur">
              ← 原图 · {formatBytes(result.orig_bytes)} ({result.width}×{result.height})
            </div>
            <div className="pointer-events-none absolute right-3 top-3 z-20 rounded-md border border-sky-500/50 bg-black/75 px-2.5 py-1 text-[11px] font-medium text-sky-200 backdrop-blur">
              压缩后 · {formatBytes(result.new_bytes)} ({result.new_width}×{result.new_height} · {result.used_quality}) →
            </div>

            {/* Draggable Vertical Split Curtain Handle */}
            <div
              onMouseDown={(e) => {
                e.stopPropagation();
                setDraggingSplit(true);
              }}
              style={{ left: `${splitPct}%` }}
              className="absolute inset-y-0 z-20 -ml-4 flex w-8 cursor-ew-resize items-center justify-center"
            >
              <div className="h-full w-0.5 bg-white/90 shadow-[0_0_8px_rgba(0,0,0,0.9)]" />
              <div className="absolute flex h-9 w-9 items-center justify-center rounded-full border-2 border-white bg-sky-600/95 text-[11px] font-bold text-white shadow-xl">
                ◄►
              </div>
            </div>
          </>
        )}

        {!error && canCompareVisual && mode === "blink" && (
          <>
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <img
                src={compSrc}
                alt="压缩后"
                draggable={false}
                style={{
                  width: fitBox.baseW,
                  height: fitBox.baseH,
                  transform: imgTransform,
                  opacity: blinkShowOrig ? 0 : 1,
                  imageRendering: actualPixelPct >= 200 ? "pixelated" : "auto",
                }}
                className="absolute max-w-none object-fill"
              />
              <img
                src={origSrc}
                alt="原图"
                draggable={false}
                onError={() => !origCompat && setOrigCompat(true)}
                style={{
                  width: fitBox.baseW,
                  height: fitBox.baseH,
                  transform: imgTransform,
                  opacity: blinkShowOrig ? 1 : 0,
                  imageRendering: actualPixelPct >= 200 ? "pixelated" : "auto",
                }}
                className="absolute max-w-none object-fill"
              />
            </div>

            <div className="pointer-events-none absolute left-1/2 top-3 z-20 -translate-x-1/2 rounded-full border border-zinc-700 bg-black/80 px-4 py-1 text-xs font-semibold backdrop-blur">
              {blinkShowOrig ? (
                <span className="text-amber-300">
                  当前显示：原图 ({formatBytes(result.orig_bytes)} · {result.width}×{result.height})
                </span>
              ) : (
                <span className="text-sky-300">
                  当前显示：压缩后 ({formatBytes(result.new_bytes)} · {result.used_quality}) — 按住鼠标左键或空格键瞬切原图
                </span>
              )}
            </div>
          </>
        )}

        {!error && canCompareVisual && mode === "side" && (
          <div className="grid h-full w-full grid-cols-2 divide-x divide-zinc-700">
            <div className="relative flex items-center justify-center overflow-hidden">
              <img
                src={origSrc}
                alt="原图"
                draggable={false}
                onError={() => !origCompat && setOrigCompat(true)}
                style={{
                  width: fitBox.baseW,
                  height: fitBox.baseH,
                  transform: imgTransform,
                  imageRendering: actualPixelPct >= 200 ? "pixelated" : "auto",
                }}
                className="max-w-none object-fill"
              />
              <div className="pointer-events-none absolute left-3 top-3 rounded bg-black/75 px-2.5 py-1 text-[11px] font-medium text-zinc-100">
                原图 · {formatBytes(result.orig_bytes)} ({result.width}×{result.height})
              </div>
            </div>
            <div className="relative flex items-center justify-center overflow-hidden">
              <img
                src={compSrc}
                alt="压缩后"
                draggable={false}
                style={{
                  width: fitBox.baseW,
                  height: fitBox.baseH,
                  transform: imgTransform,
                  imageRendering: actualPixelPct >= 200 ? "pixelated" : "auto",
                }}
                className="max-w-none object-fill"
              />
              <div className="pointer-events-none absolute left-3 top-3 rounded bg-black/75 px-2.5 py-1 text-[11px] font-medium text-sky-200">
                压缩后 · {formatBytes(result.new_bytes)} ({result.new_width}×{result.new_height} · {result.used_quality})
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Bottom Tip Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 bg-zinc-950 px-4 py-1.5 text-[11px] text-zinc-400">
        <span>
          操作提示：滚轮缩放（支持 1:1 / 200% / 400% 看像素细节）· 拖动画布平移 · 拖动中间 ◄► 滑块滑动卷帘 · 按住空格键闪切原图 · ←/→ 切换抽测样本
        </span>
        <span className="text-zinc-500">所有试压均在内存中实时完成，原文件零改动</span>
      </div>
    </div>
  );
};
