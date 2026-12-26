import React, { useEffect, useRef, useState } from "react";
import {
  Archive,
  ShieldAlert,
  Trash2,
  RotateCcw,
  FolderOpen,
  CheckCircle2,
  X,
  Gauge,
  Play,
  Pause,
  Square,
  Sparkles,
  Crosshair,
  ArrowLeft,
  Eye,
} from "lucide-react";
import { apiFetch } from "../api";
import { CompressCompareModal, CompareParams, CompareSampleRef } from "../components/CompressCompareModal";
import { DirPickerModal } from "../components/DirPickerModal";
import { LightboxModal, LightboxSkipContext } from "../components/LightboxModal";
import {
  CATEGORY_LABELS,
  CompressTarget,
  EDITABLE_CATEGORIES,
  formatBytes,
  formatMtime,
  JobState,
  LaneState,
} from "../types";

const HISTORY_MODE_LABELS: Record<string, string> = {
  quarantine: "安全隔离批次",
  compress: "画质门禁瘦身备份",
  export_hardlink: "硬链接归档导出",
  export_copy: "完整复制导出",
};

const SKIP_REASON_LABELS: Record<string, string> = {
  quality_below_gate: "画质未达门禁(已保原图)",
  saving_too_small: "省空间不足门槛(已跳过)",
  animated: "动图跳过",
  animated_too_many_frames: "动图帧数过多(>450帧)跳过",
  motion_photo: "实况/动态照片跳过",
  hdr_gainmap: "HDR 增益图跳过",
  hdr_16bit: "16-bit HDR 跳过",
  ai_meta_protected: "含AI生成信息跳过",
  alpha_channel_jpeg: "含透明通道跳过JPEG",
  not_native_lossless: "非原生无损格式(跳过)",
  exceeds_webp_max_dim: "超WebP单边上限",
  below_min_size: "实际体积低于门槛",
  missing_file: "原文件缺失",
};

const SKIP_REASON_TIPS: Record<string, string> = {
  saving_too_small: "原图本身已很紧凑（例如已是高压缩 JPG/WebP 或高熵致密画面），按当前画质压缩后缩小比例未达到设定的「最小省空间门槛」；批量运行时会自动打标 #难压缩·真高信息量，也可调低门槛或启用降分辨率",
  quality_below_gate: "实测全图 SSIM、局部块 SSIM 或 PSNR 低于设定的画质门禁，说明图像细节/纹理密度极高，已自动保原图并打标 #难压缩·真高信息量；可点击行预览或点「对比试调」肉眼确认",
  animated: "检测为多帧动图（GIF/APNG/动态WebP），未勾选「大体积动图转动态 WebP 瘦身」所以已跳过",
  animated_too_many_frames: "动图超过 450 帧或解码占用超 320MB 内存，为防止卡死自动跳过",
  motion_photo: "检测到手机实况/动态照片（文件尾内嵌真实 MP4 视频），已安全跳过并打标 #实况动态照；点击该行即可直接播放/下载内嵌视频，如需剥离视频转为静图可勾选「允许压缩实况照」",
  hdr_gainmap: "检测到手机 HDR GainMap 增益图，已安全跳过并打标 #HDR增益图；点击该行即可查看增益图与 XMP 参数，如需转为普通 SDR 可勾选「允许压缩 HDR 增益图」",
  hdr_16bit: "检测到 16-bit 高色深 HDR 图片，已安全跳过并打标 #HDR增益图",
  ai_meta_protected: "内含 SD/ComfyUI/NovelAI 绘图提示词参数，已安全跳过并打标 #含AI绘图参数；点击该行即可查看和复制完整提示词，如需压缩可取消勾选「保护含 AI 生成信息」",
  alpha_channel_jpeg: "图片含透明通道，JPEG 不支持透明；可改选 WebP 目标格式",
  not_native_lossless: "当前目标格式选了「仅原生无损转 WebP」，已跳过 JPG/WebP 等非无损源图",
  exceeds_webp_max_dim: "单边像素超过 WebP 16383px 硬上限且含透明通道，无法直转 WebP",
  below_min_size: "磁盘实际文件体积小于设定的最小体积门槛",
  missing_file: "磁盘上找不到原文件（可能已被外部移动或删除，可在扫描页同步已删文件）",
};

function formatSkipReasonLabel(code: string): string {
  if (SKIP_REASON_LABELS[code]) return SKIP_REASON_LABELS[code];
  if (code.startsWith("io_error:")) return `文件读写失败 (${code.slice(9)})`;
  if (code.startsWith("error:")) return `解码异常 (${code.slice(6)})`;
  return code;
}

interface Props {
  active?: boolean;
  job?: JobState;
  onRefreshJob?: () => void;
  compressTarget?: CompressTarget | null;
  onClearCompressTarget?: () => void;
  onBackToGallery?: () => void;
  onJumpGalleryWithTag?: (tagName: string) => void;
}

const EXPORT_PREFS_KEY = "qqvault_export_prefs_v1";
const VALID_COMP_FORMATS = new Set([
  "webp",
  "jpeg",
  "keep_format",
  "webp_lossless",
  "lossless_to_webp",
  "lossless_only_webp",
]);

function readExportPrefs(): Record<string, any> {
  try {
    const raw = localStorage.getItem(EXPORT_PREFS_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

export const ExportPage: React.FC<Props> = ({
  active = true,
  job,
  onRefreshJob,
  compressTarget,
  onClearCompressTarget,
  onBackToGallery,
  onJumpGalleryWithTag,
}) => {
  const initPrefs = useRef<Record<string, any>>(readExportPrefs()).current;
  const prevActiveRef = useRef<boolean>(active);
  const savedMinSizeBeforeTargetRef = useRef<number | null>(null);

  const [sfwDir, setSfwDir] = useState(() => localStorage.getItem("qqvault_sfw_dir") || "");
  const [nsfwDir, setNsfwDir] = useState(() => localStorage.getItem("qqvault_nsfw_dir") || "");
  const [transferMode, setTransferMode] = useState<"hardlink" | "copy">(() =>
    initPrefs.transferMode === "copy" ? "copy" : "hardlink"
  );
  const [separateNsfw, setSeparateNsfw] = useState<boolean>(() =>
    typeof initPrefs.separateNsfw === "boolean" ? initPrefs.separateNsfw : true
  );
  const [writeTagTxt, setWriteTagTxt] = useState<boolean>(() =>
    typeof initPrefs.writeTagTxt === "boolean" ? initPrefs.writeTagTxt : true
  );
  const [writeEagleJson, setWriteEagleJson] = useState<boolean>(() =>
    typeof initPrefs.writeEagleJson === "boolean" ? initPrefs.writeEagleJson : true
  );
  const [exportIncludeVideos, setExportIncludeVideos] = useState<boolean>(() =>
    typeof initPrefs.exportIncludeVideos === "boolean" ? initPrefs.exportIncludeVideos : true
  );
  const [quarantineIncludeVideos, setQuarantineIncludeVideos] = useState<boolean>(() =>
    typeof initPrefs.quarantineIncludeVideos === "boolean" ? initPrefs.quarantineIncludeVideos : true
  );
  const [exportResult, setExportResult] = useState<any>(null);

  const [quarantineDir, setQuarantineDir] = useState(() => localStorage.getItem("qqvault_quarantine_dir") || "");
  const [savedHint, setSavedHint] = useState("");
  const [dryRunResult, setDryRunResult] = useState<any>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [pickerTarget, setPickerTarget] = useState<"sfw" | "nsfw" | "quarantine" | null>(null);
  const [busy, setBusy] = useState(false);

  // Quality-Gated Batch Compression Options (persisted to localStorage so choices survive tab switch & refresh)
  const [compMinSizeMb, setCompMinSizeMb] = useState<number>(() =>
    typeof initPrefs.compMinSizeMb === "number" ? initPrefs.compMinSizeMb : 2
  );
  const [compFormat, setCompFormat] = useState<
    "webp" | "jpeg" | "keep_format" | "webp_lossless" | "lossless_to_webp" | "lossless_only_webp"
  >(() => (VALID_COMP_FORMATS.has(initPrefs.compFormat) ? initPrefs.compFormat : "webp"));
  const [compKeepExt, setCompKeepExt] = useState<boolean>(() => Boolean(initPrefs.compKeepExt));
  const [compMinSsim, setCompMinSsim] = useState<number>(() =>
    typeof initPrefs.compMinSsim === "number" ? initPrefs.compMinSsim : 0.985
  );
  const [compMinPsnr, setCompMinPsnr] = useState<number>(() =>
    typeof initPrefs.compMinPsnr === "number" ? initPrefs.compMinPsnr : 38
  );
  const [compMinSaving, setCompMinSaving] = useState<number>(() =>
    typeof initPrefs.compMinSaving === "number" ? initPrefs.compMinSaving : 0.2
  );
  const [compScope, setCompScope] = useState<"non_trash" | "keep" | "unreviewed">(() =>
    initPrefs.compScope === "keep" || initPrefs.compScope === "unreviewed" ? initPrefs.compScope : "non_trash"
  );
  const [compCategories, setCompCategories] = useState<string[]>(() =>
    Array.isArray(initPrefs.compCategories) ? initPrefs.compCategories.filter((x: any) => typeof x === "string") : []
  );
  const [compMaxEdgePreset, setCompMaxEdgePreset] = useState<string>(() =>
    typeof initPrefs.compMaxEdgePreset === "string" ? initPrefs.compMaxEdgePreset : "0"
  );
  const [compCustomEdge, setCompCustomEdge] = useState<number>(() =>
    typeof initPrefs.compCustomEdge === "number" ? initPrefs.compCustomEdge : 3000
  );
  const [compProtectLong, setCompProtectLong] = useState<boolean>(() =>
    typeof initPrefs.compProtectLong === "boolean" ? initPrefs.compProtectLong : true
  );
  const [compSkipAiMeta, setCompSkipAiMeta] = useState<boolean>(() =>
    typeof initPrefs.compSkipAiMeta === "boolean" ? initPrefs.compSkipAiMeta : true
  );
  const [compSkipCompressed, setCompSkipCompressed] = useState<boolean>(() =>
    typeof initPrefs.compSkipCompressed === "boolean" ? initPrefs.compSkipCompressed : true
  );
  const [compLosslessFallback, setCompLosslessFallback] = useState<boolean>(() =>
    typeof initPrefs.compLosslessFallback === "boolean" ? initPrefs.compLosslessFallback : true
  );
  const [compAnimatedGif, setCompAnimatedGif] = useState<boolean>(() => Boolean(initPrefs.compAnimatedGif));
  const [compTagHard, setCompTagHard] = useState<boolean>(() =>
    typeof initPrefs.compTagHard === "boolean" ? initPrefs.compTagHard : true
  );
  const [compStripMotion, setCompStripMotion] = useState<boolean>(() => Boolean(initPrefs.compStripMotion));
  const [compStripHdr, setCompStripHdr] = useState<boolean>(() => Boolean(initPrefs.compStripHdr));
  const [compSpeedPreset, setCompSpeedPreset] = useState<"fast" | "balanced">(() =>
    initPrefs.compSpeedPreset === "balanced" ? "balanced" : "fast"
  );
  const [procRssMb, setProcRssMb] = useState<number | null>(null);
  const [trimBusy, setTrimBusy] = useState<boolean>(false);
  const [backfillBusy, setBackfillBusy] = useState<boolean>(false);
  const [backfillMsg, setBackfillMsg] = useState<string>("");
  const [compPreviewBusy, setCompPreviewBusy] = useState<boolean>(false);
  const [compPreview, setCompPreview] = useState<any>(null);
  const [showPreviewRows, setShowPreviewRows] = useState<boolean>(false);
  const [showSkipSamples, setShowSkipSamples] = useState<boolean>(false);
  const [skipReasonFilter, setSkipReasonFilter] = useState<string>("all");
  const [compareOpen, setCompareOpen] = useState<boolean>(false);
  const [compareItems, setCompareItems] = useState<CompareSampleRef[]>([]);
  const [compareIdx, setCompareIdx] = useState<number>(0);
  const [lightboxList, setLightboxList] = useState<
    Array<{ id: number; filename?: string; skipContext?: LightboxSkipContext | null }>
  >([]);
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);
  const prevCompStatusRef = useRef<string>("idle");
  const compressSectionRef = useRef<HTMLDivElement>(null);

  // Persist all Export & Compression toggle/select choices to localStorage
  useEffect(() => {
    try {
      localStorage.setItem(
        EXPORT_PREFS_KEY,
        JSON.stringify({
          transferMode,
          separateNsfw,
          writeTagTxt,
          writeEagleJson,
          exportIncludeVideos,
          quarantineIncludeVideos,
          compMinSizeMb: compressTarget ? (savedMinSizeBeforeTargetRef.current ?? compMinSizeMb) : compMinSizeMb,
          compFormat,
          compKeepExt,
          compMinSsim,
          compMinPsnr,
          compMinSaving,
          compScope,
          compCategories,
          compMaxEdgePreset,
          compCustomEdge,
          compProtectLong,
          compSkipAiMeta,
          compSkipCompressed,
          compLosslessFallback,
          compAnimatedGif,
          compTagHard,
          compStripMotion,
          compStripHdr,
          compSpeedPreset,
        })
      );
    } catch {
      // ignore
    }
  }, [
    transferMode,
    separateNsfw,
    writeTagTxt,
    writeEagleJson,
    exportIncludeVideos,
    quarantineIncludeVideos,
    compressTarget,
    compMinSizeMb,
    compFormat,
    compKeepExt,
    compMinSsim,
    compMinPsnr,
    compMinSaving,
    compScope,
    compCategories,
    compMaxEdgePreset,
    compCustomEdge,
    compProtectLong,
    compSkipAiMeta,
    compSkipCompressed,
    compLosslessFallback,
    compAnimatedGif,
    compTagHard,
    compStripMotion,
    compStripHdr,
    compSpeedPreset,
  ]);

  // Silently refresh history when returning to kept-alive Export tab
  useEffect(() => {
    if (active && !prevActiveRef.current) {
      loadHistory().catch(() => {});
    }
    prevActiveRef.current = active;
  }, [active]);

  // When arriving with a targeted selection or filter from Gallery, remove size floor & scroll right to Channel 3
  useEffect(() => {
    if (!compressTarget) return;
    if (savedMinSizeBeforeTargetRef.current === null && compMinSizeMb > 0) {
      savedMinSizeBeforeTargetRef.current = compMinSizeMb;
    }
    setCompMinSizeMb(0);
    setCompPreview(null);
    const t = setTimeout(() => {
      compressSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 60);
    return () => clearTimeout(t);
  }, [compressTarget]);

  const cpuLane: LaneState | undefined = job?.lanes?.cpu;
  const compressRunning =
    cpuLane?.kind === "compress" && (cpuLane.status === "running" || cpuLane.status === "paused");
  const cpuBusy = cpuLane?.status === "running" || cpuLane?.status === "paused";

  const persistDirConfig = async (patch: {
    default_sfw_export_dir?: string;
    default_nsfw_export_dir?: string;
    default_quarantine_dir?: string;
  }) => {
    try {
      if (patch.default_sfw_export_dir !== undefined) {
        localStorage.setItem("qqvault_sfw_dir", patch.default_sfw_export_dir);
      }
      if (patch.default_nsfw_export_dir !== undefined) {
        localStorage.setItem("qqvault_nsfw_dir", patch.default_nsfw_export_dir);
      }
      if (patch.default_quarantine_dir !== undefined) {
        localStorage.setItem("qqvault_quarantine_dir", patch.default_quarantine_dir);
      }
      await apiFetch("/api/system/config", {
        method: "POST",
        body: JSON.stringify(patch),
      });
      setSavedHint("目录已自动记住");
      setTimeout(() => setSavedHint(""), 2000);
    } catch {
      // ignore
    }
  };

  const loadHistory = async () => {
    const res = await apiFetch("/api/export/history");
    setHistory(res.history || []);
  };

  useEffect(() => {
    loadHistory();
    apiFetch("/api/system/info")
      .then((info) => {
        if (typeof info?.memory?.rss_mb === "number") {
          setProcRssMb(info.memory.rss_mb);
        }
        const cfg = info?.config || {};
        if (cfg.default_sfw_export_dir) {
          setSfwDir(cfg.default_sfw_export_dir);
          localStorage.setItem("qqvault_sfw_dir", cfg.default_sfw_export_dir);
        }
        if (cfg.default_nsfw_export_dir) {
          setNsfwDir(cfg.default_nsfw_export_dir);
          localStorage.setItem("qqvault_nsfw_dir", cfg.default_nsfw_export_dir);
        }
        if (cfg.default_quarantine_dir) {
          setQuarantineDir(cfg.default_quarantine_dir);
          localStorage.setItem("qqvault_quarantine_dir", cfg.default_quarantine_dir);
        }
      })
      .catch(() => {
        // ignore
      });
  }, []);

  const handleTrimMemory = async () => {
    setTrimBusy(true);
    try {
      const res = await apiFetch("/api/system/trim-memory", { method: "POST" });
      if (typeof res?.after_rss_mb === "number") {
        setProcRssMb(res.after_rss_mb);
      }
      setSavedHint(
        `内存已清理：${res.before_rss_mb} → ${res.after_rss_mb} MB${
          res.closed_db_conns > 0 ? `（回收 ${res.closed_db_conns} 个闲置连接）` : ""
        }`
      );
      setTimeout(() => setSavedHint(""), 3500);
    } catch (e: any) {
      alert(e.message);
    } finally {
      setTrimBusy(false);
    }
  };

  const handleBackfillCompressed = async () => {
    setBackfillBusy(true);
    setBackfillMsg("");
    try {
      const res = await apiFetch("/api/compress/backfill-marks", {
        method: "POST",
        body: JSON.stringify({ backup_dir: quarantineDir.trim() }),
      });
      setBackfillMsg(res.message || "历史压缩标记补标完成");
    } catch (e: any) {
      alert(e.message);
    } finally {
      setBackfillBusy(false);
    }
  };

  const doExport = async () => {
    if (!sfwDir.trim()) {
      alert("请先选择普通保留图导出目录");
      return;
    }
    setBusy(true);
    try {
      const res = await apiFetch("/api/export/keep", {
        method: "POST",
        body: JSON.stringify({
          sfw_dir: sfwDir,
          nsfw_dir: nsfwDir,
          transfer_mode: transferMode,
          separate_nsfw: separateNsfw,
          write_tag_txt: writeTagTxt,
          write_eagle_json: writeEagleJson,
          include_paired_videos: exportIncludeVideos,
        }),
      });
      setExportResult(res);
      loadHistory();
    } catch (e: any) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  const doQuarantine = async (dryRun: boolean) => {
    if (!quarantineDir.trim()) {
      alert("请先选择隔离区目录");
      return;
    }
    const vidWarn = quarantineIncludeVideos ? "（同时将关联的配对原视频一并移入隔离区）" : "（仅移动图片本身，不动配对视频）";
    if (!dryRun && !window.confirm(`确认将所有标记为【待删】的图片移入隔离区吗？${vidWarn}\n（可随时点击撤销恢复原路径，不会立即永久删除）`)) {
      return;
    }
    setBusy(true);
    try {
      const res = await apiFetch("/api/export/quarantine", {
        method: "POST",
        body: JSON.stringify({
          quarantine_dir: quarantineDir,
          dry_run: dryRun,
          include_paired_videos: quarantineIncludeVideos,
        }),
      });
      setDryRunResult(res);
      if (!dryRun) loadHistory();
    } catch (e: any) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    const st = cpuLane?.kind === "compress" ? cpuLane.status : "idle";
    if (
      (prevCompStatusRef.current === "running" || prevCompStatusRef.current === "paused") &&
      (st === "done" || st === "cancelled")
    ) {
      loadHistory();
    }
    prevCompStatusRef.current = st;
  }, [cpuLane?.kind, cpuLane?.status]);

  const buildCompressPayload = () => {
    const maxLongEdge =
      compMaxEdgePreset === "custom" ? Math.max(0, Number(compCustomEdge) || 0) : Number(compMaxEdgePreset) || 0;
    const basePayload: Record<string, any> = {
      backup_dir: quarantineDir.trim(),
      min_size_mb: compMinSizeMb,
      target_format: compFormat,
      keep_extension: compKeepExt,
      min_ssim: compMinSsim,
      min_psnr: compMinPsnr,
      min_saving_ratio: compMinSaving,
      max_long_edge: maxLongEdge,
      protect_long_strips: compProtectLong,
      skip_ai_meta: compSkipAiMeta,
      skip_compressed: compSkipCompressed,
      allow_lossless_fallback: compLosslessFallback,
      compress_animated_gif: compAnimatedGif,
      allow_strip_motion_photo: compStripMotion,
      allow_strip_hdr_gainmap: compStripHdr,
      tag_hard_to_compress: compTagHard,
      speed_preset: compSpeedPreset,
      sample_limit: 16,
    };
    if (compressTarget?.mode === "ids" && compressTarget.ids && compressTarget.ids.length > 0) {
      basePayload.image_ids = compressTarget.ids;
    } else if (compressTarget?.mode === "filter" && compressTarget.filter) {
      basePayload.gallery_filter = compressTarget.filter;
    } else {
      const statuses =
        compScope === "keep"
          ? ["keep"]
          : compScope === "unreviewed"
          ? ["unreviewed"]
          : ["unreviewed", "keep", "ignore"];
      basePayload.user_statuses = statuses;
      basePayload.categories = compCategories.length > 0 ? compCategories : null;
    }
    return basePayload;
  };

  const currentCompareParams = (): CompareParams => ({
    target_format: compFormat,
    keep_extension: compKeepExt,
    min_ssim: compMinSsim,
    min_psnr: compMinPsnr,
    min_saving_ratio: compMinSaving,
    max_long_edge:
      compMaxEdgePreset === "custom" ? Math.max(0, Number(compCustomEdge) || 0) : Number(compMaxEdgePreset) || 0,
    protect_long_strips: compProtectLong,
    skip_ai_meta: compSkipAiMeta,
    allow_lossless_fallback: compLosslessFallback,
    compress_animated_gif: compAnimatedGif,
    allow_strip_motion_photo: compStripMotion,
    allow_strip_hdr_gainmap: compStripHdr,
    speed_preset: compSpeedPreset,
  });

  const openCompareModal = (list: CompareSampleRef[], startIndex = 0) => {
    if (!list.length) return;
    setCompareItems(list);
    setCompareIdx(Math.max(0, Math.min(startIndex, list.length - 1)));
    setCompareOpen(true);
  };

  const openPreviewLightbox = (
    list: Array<{ id: number; filename?: string; skipContext?: LightboxSkipContext | null }>,
    startIndex = 0
  ) => {
    if (!list.length) return;
    setLightboxList(list);
    setLightboxIdx(Math.max(0, Math.min(startIndex, list.length - 1)));
  };

  const applyParamsFromCompare = (p: CompareParams) => {
    setCompFormat(p.target_format);
    setCompMinSsim(p.min_ssim);
    setCompMinPsnr(p.min_psnr);
    setCompMinSaving(p.min_saving_ratio);
    if (p.max_long_edge === 0 || p.max_long_edge === 3840 || p.max_long_edge === 2560 || p.max_long_edge === 1920) {
      setCompMaxEdgePreset(String(p.max_long_edge));
    } else {
      setCompMaxEdgePreset("custom");
      setCompCustomEdge(p.max_long_edge);
    }
    setCompProtectLong(p.protect_long_strips);
    setCompSkipAiMeta(p.skip_ai_meta);
    setCompLosslessFallback(p.allow_lossless_fallback);
    setCompAnimatedGif(Boolean(p.compress_animated_gif));
    if (p.speed_preset === "fast" || p.speed_preset === "balanced") setCompSpeedPreset(p.speed_preset);
    setCompPreview(null);
  };

  const runCompressPreview = async () => {
    setCompPreviewBusy(true);
    try {
      const res = await apiFetch("/api/compress/preview", {
        method: "POST",
        body: JSON.stringify(buildCompressPayload()),
      });
      setCompPreview(res);
    } catch (e: any) {
      alert(e.message);
    } finally {
      setCompPreviewBusy(false);
    }
  };

  const startCompressBatch = async () => {
    if (!quarantineDir.trim()) {
      alert("请先在上方「安全隔离区目录」选择一个用于存放可撤销原图备份的目录");
      return;
    }
    const maxEdge =
      compMaxEdgePreset === "custom" ? Math.max(0, Number(compCustomEdge) || 0) : Number(compMaxEdgePreset) || 0;
    const dimHint = maxEdge > 0 ? `，并将超大普通图长边降至 ≤ ${maxEdge}px` : "，保持原分辨率";
    const scopeHint = compressTarget
      ? `锁定范围：${compressTarget.summary}（约 ${compressTarget.count.toLocaleString()} 张）\n`
      : "";
    const sizeHint = compMinSizeMb <= 0 ? "不限体积" : `体积 ≥ ${compMinSizeMb} MB`;
    const keepExtHint = compKeepExt ? " · 保留原扩展名(仅改内部编码)" : "";
    if (
      !window.confirm(
        `确认启动后台全自动大图瘦身吗？\n\n${scopeHint}条件：${sizeHint} · 格式 ${compFormat}${keepExtHint} · 最低 SSIM ${compMinSsim}${dimHint}\n\n所有被替换的原图都会先安全移入备份目录（${quarantineDir}），支持 100% 一键撤销恢复！`
      )
    ) {
      return;
    }
    try {
      await apiFetch("/api/compress/run", {
        method: "POST",
        body: JSON.stringify(buildCompressPayload()),
      });
      onRefreshJob?.();
    } catch (e: any) {
      alert(e.message);
    }
  };

  const undoBatch = async (item: any) => {
    const isComp = item.mode === "compress";
    const promptTxt = isComp
      ? "确定要撤销这一批次的画质瘦身，删除压缩新图并将所有原始大图 100% 还原回原路径吗？"
      : "确定要把这一批次移入隔离区的图片全部恢复回原始路径吗？";
    if (!window.confirm(promptTxt)) return;
    setBusy(true);
    try {
      const res = await apiFetch("/api/export/undo", {
        method: "POST",
        body: JSON.stringify({ manifest_path: item.manifest_path || "", history_id: item.id }),
      });
      await loadHistory();
      if (res.already_empty) {
        alert("该批次备份文件此前已全部恢复或不存在，已从列表中移除。");
      } else if (isComp) {
        alert(`已恢复 ${res.restored} 张原始大图回原位（失败 ${res.failed}），数据库体积/尺寸记录已还原，空备份目录已清理。`);
      } else {
        const vidHint = res.restored_videos > 0 ? ` + 配对视频 ${res.restored_videos} 个` : "";
        const dbHint = res.db_restored > 0 ? `，同步恢复图库记录 ${res.db_restored} 条（状态已重置为未审）` : "";
        alert(`已恢复 ${res.restored} 个图片文件${vidHint}（失败 ${res.failed}）${dbHint}`);
      }
    } catch (e: any) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  const restoreBatchExtensions = async (item?: any) => {
    const label = item ? `该批次（${item.item_count} 张）` : "全部历史瘦身批次";
    if (
      !window.confirm(
        `确认将${label}中已改名（如 .webp）的图片改回压缩前的原文件名与原扩展名吗？\n\n• 不会重新压缩，保留已省下的空间（几秒完成）\n• 仅原地重命名（例如 a.webp → a.png），数据库同步记录真实格式 .webp\n• 之后依然可以随时点「撤销恢复原图」还原未压缩原始文件`
      )
    ) {
      return;
    }
    setBusy(true);
    try {
      const res = await apiFetch("/api/compress/restore-extensions", {
        method: "POST",
        body: JSON.stringify(
          item ? { manifest_path: item.manifest_path, history_id: item.id } : {}
        ),
      });
      alert(res.message || `已改回原后缀 ${res.renamed || 0} 张`);
      await loadHistory();
    } catch (e: any) {
      alert(e.message);
    } finally {
      setBusy(false);
    }
  };

  const deleteHistoryItem = async (id: number) => {
    if (!window.confirm("仅删除这条历史显示记录（不会删除磁盘文件），确认？")) return;
    try {
      await apiFetch(`/api/export/history/${id}`, { method: "DELETE" });
      await loadHistory();
    } catch (e: any) {
      alert(e.message);
    }
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-6">
      <div>
        <h1 className="text-xl font-bold text-white">双通道安全归档导出 & 可撤销清理中心</h1>
        <p className="mt-1 text-xs text-zinc-400">
          对于新版 NTQQ，最安全的方式是：先用下方「双通道导出」将保留的普通图与 NSFW 精品分别归档，确认无误后再用 QQ 客户端清理缓存或移入隔离区。
        </p>
      </div>

      {/* Dual-Channel Export */}
      <div className="space-y-4 rounded-xl border border-emerald-500/30 bg-zinc-900/70 p-5">
        <div className="flex items-center gap-2 text-base font-semibold text-emerald-300">
          <Archive className="h-5 w-5" /> 通道一：导出所有标记「保留」的精选图片（SFW / NSFW 严格隔离）
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 text-xs">
          <div className="space-y-1">
            <label className="text-zinc-300">SFW 普通珍藏导出根目录</label>
            <div className="flex gap-1.5">
              <input
                value={sfwDir}
                onChange={(e) => setSfwDir(e.target.value)}
                onBlur={(e) => persistDirConfig({ default_sfw_export_dir: e.target.value.trim() })}
                placeholder="如 D:\QQ_Archive_Keep"
                className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
              />
              <button
                onClick={() => setPickerTarget("sfw")}
                className="rounded-lg bg-zinc-800 px-3 text-zinc-200 hover:bg-zinc-700"
              >
                <FolderOpen className="h-4 w-4" />
              </button>
            </div>
          </div>

          <div className="space-y-1">
            <label className="text-pink-300">NSFW 私密珍藏独立导出目录（留空则放主目录下 Archive_NSFW）</label>
            <div className="flex gap-1.5">
              <input
                value={nsfwDir}
                onChange={(e) => setNsfwDir(e.target.value)}
                onBlur={(e) => persistDirConfig({ default_nsfw_export_dir: e.target.value.trim() })}
                placeholder="如 E:\Private_Vault_NSFW"
                className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
              />
              <button
                onClick={() => setPickerTarget("nsfw")}
                className="rounded-lg bg-zinc-800 px-3 text-zinc-200 hover:bg-zinc-700"
              >
                <FolderOpen className="h-4 w-4" />
              </button>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap gap-4 text-xs text-zinc-300">
          <label className="flex items-center gap-1.5">
            <input type="radio" checked={transferMode === "hardlink"} onChange={() => setTransferMode("hardlink")} />
            NTFS 硬链接（同盘秒级完成，0 额外占用，跨盘自动降级为复制）
          </label>
          <label className="flex items-center gap-1.5">
            <input type="radio" checked={transferMode === "copy"} onChange={() => setTransferMode("copy")} />
            完整独立复制（适合拷贝到移动硬盘/新盘）
          </label>
        </div>

        <div className="flex flex-wrap gap-5 text-xs text-zinc-300">
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={separateNsfw} onChange={(e) => setSeparateNsfw(e.target.checked)} className="accent-pink-500" />
            严格分离 NSFW（按 2D/3D → 尺度级别 → 角色/月份 自动建子目录）
          </label>
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={writeTagTxt} onChange={(e) => setWriteTagTxt(e.target.checked)} className="accent-indigo-500" />
            生成同名 `.txt` 中文 Tag 伴随文件
          </label>
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={writeEagleJson} onChange={(e) => setWriteEagleJson(e.target.checked)} className="accent-indigo-500" />
            生成 Eagle/Billfish 兼容标签导入清单 JSON
          </label>
          <label className="flex items-center gap-1.5" title="若保留的封面图关联了同目录/Ori 下的配对原视频（如 QQ 视频 .mp4 / Live Photo .mov），导出时自动将原视频一并归档到同位置">
            <input
              type="checkbox"
              checked={exportIncludeVideos}
              onChange={(e) => setExportIncludeVideos(e.target.checked)}
              className="accent-cyan-500"
            />
            <span className="text-cyan-200">同步导出配对的原视频文件（.mp4 / .mov 等）</span>
          </label>
        </div>

        <button
          disabled={busy}
          onClick={doExport}
          className="rounded-lg bg-emerald-600 px-5 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
        >
          立即归档导出「保留」图片（自动修复 NTQQ 缺失后缀）
        </button>

        {exportResult && (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-950/30 p-3 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>
              导出成功！普通图 {exportResult.exported_sfw} 张，NSFW 私密图 {exportResult.exported_nsfw} 张
              {exportResult.exported_videos > 0 ? `，同步导出配对原视频 ${exportResult.exported_videos} 个` : ""}，共 {formatBytes(exportResult.total_bytes)}。清单：{exportResult.manifest_path}
            </span>
          </div>
        )}
      </div>

      {/* Reversible Quarantine Cleanup */}
      <div className="space-y-4 rounded-xl border border-rose-500/30 bg-zinc-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-base font-semibold text-rose-300">
            <ShieldAlert className="h-5 w-5" /> 通道二：安全隔离区清理（将「待删」图片移至隔离区，支持 100% 撤销）
          </div>
          {savedHint ? (
            <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-[11px] text-emerald-300">✓ {savedHint}</span>
          ) : quarantineDir ? (
            <span className="text-[11px] text-zinc-500">已持久保存至服务端配置，下次自动填充</span>
          ) : null}
        </div>
        <div className="flex gap-2 text-xs">
          <input
            value={quarantineDir}
            onChange={(e) => setQuarantineDir(e.target.value)}
            onBlur={(e) => persistDirConfig({ default_quarantine_dir: e.target.value.trim() })}
            placeholder="选择同盘隔离回收区目录（如 D:\QQ_Trash_Quarantine，设置一次自动永久记住）"
            className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100"
          />
          <button
            onClick={() => setPickerTarget("quarantine")}
            className="rounded-lg bg-zinc-800 px-3 text-zinc-200 hover:bg-zinc-700"
          >
            <FolderOpen className="h-4 w-4" />
          </button>
          <button
            disabled={busy}
            onClick={() => doQuarantine(true)}
            className="rounded-lg bg-zinc-800 px-4 py-2 font-medium text-zinc-200 hover:bg-zinc-700"
          >
            预演统计 (Dry-Run)
          </button>
          <button
            disabled={busy}
            onClick={() => doQuarantine(false)}
            className="flex items-center gap-1 rounded-lg bg-rose-600 px-4 py-2 font-medium text-white hover:bg-rose-500"
          >
            <Trash2 className="h-3.5 w-3.5" /> 移入隔离区
          </button>
        </div>

        <label
          className="flex cursor-pointer items-center gap-1.5 text-xs text-zinc-300"
          title="若标记「待删」的封面图关联了配对的原视频文件（如 QQ Video 下的 .mp4），一并移入隔离区并记录到撤销清单，点撤销时连图带视频一起恢复原位"
        >
          <input
            type="checkbox"
            checked={quarantineIncludeVideos}
            onChange={(e) => setQuarantineIncludeVideos(e.target.checked)}
            className="accent-cyan-500"
          />
          <span className={quarantineIncludeVideos ? "text-cyan-200" : ""}>
            同步隔离配对的原视频文件（支持一键撤销连带恢复）
          </span>
        </label>

        {dryRunResult && (
          <div className="rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs text-zinc-300">
            {dryRunResult.dry_run ? (
              <span>
                预演结果：将移动 <b className="text-rose-300">{dryRunResult.would_move}</b> 张待删图片
                {dryRunResult.would_move_videos > 0 && (
                  <>
                    {" "}
                    + <b className="text-cyan-300">{dryRunResult.would_move_videos}</b> 个配对原视频 (
                    {formatBytes(dryRunResult.reclaimable_video_bytes || 0)})
                  </>
                )}
                ，预计共释放 <b className="text-emerald-300">{formatBytes(dryRunResult.reclaimable_bytes)}</b> 空间。
              </span>
            ) : (
              <span>
                已安全移入隔离区 <b className="text-rose-300">{dryRunResult.moved_count}</b> 张图片
                {dryRunResult.moved_videos > 0 && (
                  <>
                    {" "}
                    + <b className="text-cyan-300">{dryRunResult.moved_videos}</b> 个配对原视频 (
                    {formatBytes(dryRunResult.reclaimed_video_bytes || 0)})
                  </>
                )}
                （共释放 <b className="text-emerald-300">{formatBytes(dryRunResult.reclaimed_bytes)}</b>）。确认无误后手动清空该目录即可彻底释放磁盘！
              </span>
            )}
          </div>
        )}
      </div>

      {/* Quality-Gated Reversible Batch Compression */}
      <div
        ref={compressSectionRef}
        className="space-y-4 rounded-xl border border-sky-500/30 bg-zinc-900/70 p-5"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="flex items-center gap-2 text-base font-semibold text-sky-300">
              <Gauge className="h-5 w-5" /> 通道三：画质门禁大图批量瘦身（保留全元数据 · 可选降分辨率 · 100% 可撤销）
            </div>
            <p className="mt-0.5 text-[11px] text-zinc-400">
              后台多核全自动试压并逐张验收 SSIM / 局部块 SSIM / PSNR，完整保留 EXIF、ICC 色彩、XMP 与原始修改时间；不达标自动升档或跳过，替换前的原图自动备份至隔离区目录，支持整批一键恢复
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={backfillBusy}
              onClick={handleBackfillCompressed}
              title="扫描历史压缩记录与隔离备份目录下的 undo_manifest.json，为之前已经压缩过的图片自动补标「已压缩瘦身」并恢复压缩前原始大小（绝不改动原图）"
              className="flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-600/15 px-2.5 py-1.5 text-[11px] font-medium text-emerald-200 hover:bg-emerald-600/25 disabled:opacity-40"
            >
              <span>{backfillBusy ? "补标扫描中..." : "从历史清单补标已压缩"}</span>
            </button>
            <button
              type="button"
              disabled={trimBusy}
              onClick={handleTrimMemory}
              title="清理闲置 SQLite 连接、对比预览缓存并触发 Python 垃圾回收与系统内存释放"
              className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-[11px] text-zinc-300 hover:border-sky-500/50 hover:text-white disabled:opacity-40"
            >
              <span>{procRssMb != null ? `Python 内存 ${procRssMb} MB` : "Python 内存"}</span>
              <span className="text-sky-400">{trimBusy ? "清理中..." : "· 释放"}</span>
            </button>
            {!compressTarget && onBackToGallery && (
              <button
                type="button"
                onClick={onBackToGallery}
                className="flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-600/15 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-600/30"
              >
                <Crosshair className="h-3.5 w-3.5" /> 去图库手动挑图 / 按筛选精准瘦身
              </button>
            )}
          </div>
        </div>

        {/* Locked Targeted Scope Banner (Manual Selection or Gallery Filter) */}
        {compressTarget && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-sky-500/50 bg-sky-950/35 px-3.5 py-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-2 text-sky-100">
              <Crosshair className="h-4 w-4 shrink-0 text-sky-400" />
              <span className="font-semibold">
                {compressTarget.mode === "ids" ? "已锁定手动选图范围：" : "已锁定图库筛选范围："}
              </span>
              <span className="text-sky-200">{compressTarget.summary}</span>
              <span className="rounded bg-sky-500/25 px-2 py-0.5 font-mono text-[11px] text-sky-200">
                {compressTarget.count.toLocaleString()} 张
                {compressTarget.totalBytes ? ` · ${formatBytes(compressTarget.totalBytes)}` : ""}
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              {compressTarget.mode === "ids" && compressTarget.ids && compressTarget.ids.length > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    openCompareModal(
                      compressTarget.ids!.slice(0, 60).map((id) => ({ id })),
                      0
                    )
                  }
                  className="flex items-center gap-1 rounded bg-sky-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-sky-500"
                >
                  <Eye className="h-3 w-3" /> 直接对比画质
                </button>
              )}
              {onBackToGallery && (
                <button
                  type="button"
                  onClick={onBackToGallery}
                  className="flex items-center gap-1 rounded bg-zinc-800 px-2.5 py-1 text-[11px] text-zinc-200 hover:bg-zinc-700"
                >
                  <ArrowLeft className="h-3 w-3" /> 返回图库重选
                </button>
              )}
              {onClearCompressTarget && (
                <button
                  type="button"
                  onClick={() => {
                    onClearCompressTarget();
                    setCompMinSizeMb(savedMinSizeBeforeTargetRef.current ?? 2);
                    savedMinSizeBeforeTargetRef.current = null;
                    setCompPreview(null);
                  }}
                  className="flex items-center gap-1 rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 hover:text-white"
                >
                  <X className="h-3 w-3" /> 清除锁定（切回按全库条件）
                </button>
              )}
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 gap-3 text-xs md:grid-cols-2 lg:grid-cols-4">
          <label className="space-y-1">
            <span className="text-zinc-400">仅处理大于此体积的图片</span>
            <select
              value={compMinSizeMb}
              onChange={(e) => setCompMinSizeMb(Number(e.target.value))}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
            >
              <option value={0}>不限体积（处理范围内全部图片）</option>
              <option value={0.5}>≥ 512 KB（全量深扫）</option>
              <option value={1}>≥ 1 MB（较全面）</option>
              <option value={2}>≥ 2 MB（推荐 · 抓虚胖大图）</option>
              <option value={5}>≥ 5 MB（仅超大文件）</option>
              <option value={10}>≥ 10 MB（仅巨型原图）</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-zinc-400">压缩目标格式</span>
            <select
              value={compFormat}
              onChange={(e) => setCompFormat(e.target.value as any)}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
            >
              <option value="webp">WebP 智能高画质（推荐 · 省最多且保透明）</option>
              <option value="lossless_only_webp">仅原生无损(PNG/BMP/TIFF)转 WebP（按文件头识别 · 跳过JPG）</option>
              <option value="lossless_to_webp">原生无损(PNG/BMP/TIFF)转 WebP，其余保持原格式</option>
              <option value="jpeg">高质量 4:4:4 JPEG（最通用 · 透明图自动跳过）</option>
              <option value="keep_format">保持原格式优化（不改后缀）</option>
              <option value="webp_lossless">WebP 100% 数学无损（0 画质损失）</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-zinc-400">画质损失硬门禁（不达标不替换）</span>
            <select
              disabled={compFormat === "webp_lossless"}
              value={compMinSsim}
              onChange={(e) => {
                const v = Number(e.target.value);
                setCompMinSsim(v);
                setCompMinPsnr(v >= 0.99 ? 41 : v >= 0.985 ? 38 : 35);
              }}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100 disabled:opacity-40"
            >
              <option value={0.99}>极严：损失 ≤ 1% (SSIM≥0.99 · PSNR≥41)</option>
              <option value={0.985}>视觉无损：损失 ≤ 1.5% (SSIM≥0.985 · 推荐)</option>
              <option value={0.975}>高省空间：损失 ≤ 2.5% (SSIM≥0.975 · PSNR≥35)</option>
              <option value={0.96}>强压档：损失 ≤ 4% (SSIM≥0.96)</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-zinc-400">最小省空间门槛（省太少则跳过）</span>
            <select
              value={compMinSaving}
              onChange={(e) => setCompMinSaving(Number(e.target.value))}
              className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
            >
              <option value={0.1}>至少缩小 ≥ 10%</option>
              <option value={0.2}>至少缩小 ≥ 20%（推荐）</option>
              <option value={0.3}>至少缩小 ≥ 30%（只压很虚胖的图）</option>
              <option value={0.45}>至少缩小 ≥ 45%</option>
            </select>
          </label>
        </div>

        <div className="grid grid-cols-1 gap-3 text-xs md:grid-cols-3">
          <label className="space-y-1">
            <span className="text-zinc-400">可选降分辨率上限（默认保持原像素）</span>
            <div className="flex gap-1.5">
              <select
                value={compMaxEdgePreset}
                onChange={(e) => setCompMaxEdgePreset(e.target.value)}
                className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
              >
                <option value="0">不降分辨率（保留原始宽高）</option>
                <option value="3840">限 4K（长边 ≤ 3840px）</option>
                <option value="2560">限 2K（长边 ≤ 2560px）</option>
                <option value="1920">限 1080P（长边 ≤ 1920px）</option>
                <option value="custom">自定义最大边像素...</option>
              </select>
              {compMaxEdgePreset === "custom" && (
                <input
                  type="number"
                  min={640}
                  max={12000}
                  value={compCustomEdge}
                  onChange={(e) => setCompCustomEdge(Number(e.target.value))}
                  className="w-24 rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-zinc-100"
                  placeholder="px"
                />
              )}
            </div>
          </label>

          {compressTarget ? (
            <div className="flex flex-col justify-center rounded-lg border border-sky-500/25 bg-zinc-950/70 px-3 py-2 text-[11px] text-sky-200">
              <div className="font-medium">当前作用范围：按上方图库锁定名单执行</div>
              <div className="mt-0.5 text-[10px] text-zinc-400">
                不会波及其他未选图片；如需改为全库规则，点上方「清除锁定」即可
              </div>
            </div>
          ) : (
            <label className="space-y-1">
              <span className="text-zinc-400">作用范围（审核状态）</span>
              <select
                value={compScope}
                onChange={(e) => setCompScope(e.target.value as any)}
                className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
              >
                <option value="non_trash">全部非待删图片（未审 + 保留 + 忽略）</option>
                <option value="keep">仅压缩已标记「保留」的图</option>
                <option value="unreviewed">仅压缩「未审」图片</option>
              </select>
            </label>
          )}

          <div className="flex flex-col justify-end gap-1.5 text-[11px] text-zinc-300">
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={compProtectLong}
                onChange={(e) => setCompProtectLong(e.target.checked)}
                className="accent-sky-500"
              />
              <span>超长图保护（长截图降分辨率时仅限短边不压糊）</span>
            </label>
            <div className="flex flex-wrap gap-3">
              <label
                className="flex cursor-pointer items-center gap-1.5"
                title="自动跳过已标记为「已压缩瘦身」的图片，防止反复有损二次压缩导致画质劣化（需要强行重压时可取消勾选）"
              >
                <input
                  type="checkbox"
                  checked={compSkipCompressed}
                  onChange={(e) => setCompSkipCompressed(e.target.checked)}
                  className="accent-sky-500"
                />
                <span>跳过已压缩图片（防二次有损）</span>
              </label>
              <label className="flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={compSkipAiMeta}
                  onChange={(e) => setCompSkipAiMeta(e.target.checked)}
                  className="accent-sky-500"
                />
                <span>保护含 AI 生成信息 PNG</span>
              </label>
              {(compFormat === "webp" || compFormat === "lossless_to_webp" || compFormat === "lossless_only_webp") && (
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={compLosslessFallback}
                    onChange={(e) => setCompLosslessFallback(e.target.checked)}
                    className="accent-sky-500"
                  />
                  <span>有损不达标试 WebP 无损兜底</span>
                </label>
              )}
              <label
                className="flex cursor-pointer items-center gap-1.5"
                title="不修改文件名和扩展名（例如 a.png 仍叫 a.png），仅把文件内容按真实格式转码为目标编码（如 WebP）。适合 QQ/NTQQ 缓存目录避免聊天记录断链；注意 Photoshop 等严格按后缀识别的软件可能报错，可随时一键撤销恢复"
              >
                <input
                  type="checkbox"
                  checked={compKeepExt}
                  onChange={(e) => setCompKeepExt(e.target.checked)}
                  className="accent-amber-500"
                />
                <span className={compKeepExt ? "font-medium text-amber-300" : ""}>
                  保持原扩展名不变（仅改内容编码 · 防 QQ 断链）
                </span>
              </label>
              <label
                className="flex cursor-pointer items-center gap-1.5"
                title="将体积虚胖的多帧 GIF / APNG 转为高压缩率动态 WebP（保留全部帧与循环播放，同样支持一键撤销）"
              >
                <input
                  type="checkbox"
                  checked={compAnimatedGif}
                  onChange={(e) => setCompAnimatedGif(e.target.checked)}
                  className="accent-sky-500"
                />
                <span>大体积动图转动态 WebP 瘦身</span>
              </label>
              <label
                className="flex cursor-pointer items-center gap-1.5"
                title="批量瘦身时，因「画质未达门禁」或「省空间不足门槛」而难以压缩跳过的图片会自动打上 #难压缩·真高信息量 标签（同时自动为遇到的实况/HDR/AI图打上对应标签），方便在图库一键筛选真正高信息量/高品质原图"
              >
                <input
                  type="checkbox"
                  checked={compTagHard}
                  onChange={(e) => setCompTagHard(e.target.checked)}
                  className="accent-amber-500"
                />
                <span className={compTagHard ? "text-amber-200" : ""}>
                  难压缩图自动打标 #真高信息量（并标注实况/HDR/AI）
                </span>
              </label>
              <label
                className="flex cursor-pointer items-center gap-1.5"
                title="默认安全跳过实况照片以防丢失内嵌短视频；勾选后将剥离尾嵌 MP4 视频并按普通静图压缩（仍保留备份可一键撤销）"
              >
                <input
                  type="checkbox"
                  checked={compStripMotion}
                  onChange={(e) => setCompStripMotion(e.target.checked)}
                  className="accent-violet-500"
                />
                <span className={compStripMotion ? "text-violet-300" : "text-zinc-400"}>
                  允许压缩实况照（丢弃短视频转静图）
                </span>
              </label>
              <label
                className="flex cursor-pointer items-center gap-1.5"
                title="默认安全跳过 HDR GainMap 照片以保留高亮动态范围；勾选后将丢弃增益层转为普通 SDR 静图（仍可一键撤销）"
              >
                <input
                  type="checkbox"
                  checked={compStripHdr}
                  onChange={(e) => setCompStripHdr(e.target.checked)}
                  className="accent-amber-500"
                />
                <span className={compStripHdr ? "text-amber-300" : "text-zinc-400"}>
                  允许压缩 HDR 增益图（转普通 SDR）
                </span>
              </label>
              <label className="flex items-center gap-1 text-zinc-400">
                <span>编码速度:</span>
                <select
                  value={compSpeedPreset}
                  onChange={(e) => setCompSpeedPreset(e.target.value as "fast" | "balanced")}
                  className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-[11px] text-zinc-200"
                >
                  <option value="fast">极速档（推荐 · 快 3 倍）</option>
                  <option value="balanced">极致压缩（体积略小 · 较慢）</option>
                </select>
              </label>
            </div>
          </div>
        </div>

        {/* Optional Category Filter Chips (only in full-library rule mode) */}
        {!compressTarget && (
        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <span className="text-zinc-400">限定大类（不选 = 全部大类）:</span>
          {EDITABLE_CATEGORIES.map((ck) => {
            const active = compCategories.includes(ck);
            return (
              <button
                key={ck}
                type="button"
                onClick={() =>
                  setCompCategories((prev) =>
                    prev.includes(ck) ? prev.filter((x) => x !== ck) : [...prev, ck]
                  )
                }
                className={`rounded px-2 py-0.5 transition ${
                  active ? "bg-sky-600 font-medium text-white" : "bg-zinc-950 text-zinc-400 hover:bg-zinc-800"
                }`}
              >
                {CATEGORY_LABELS[ck]}
              </button>
            );
          })}
          {compCategories.length > 0 && (
            <button
              type="button"
              onClick={() => setCompCategories([])}
              className="text-[10px] text-sky-400 hover:text-sky-300"
            >
              清空
            </button>
          )}
        </div>
        )}

        {/* Action Buttons */}
        {compKeepExt && (
          <div className="rounded-lg border border-amber-500/35 bg-amber-950/25 px-3 py-2 text-[11px] text-amber-200">
            ⚠ 已开启「保持原扩展名不变」：例如真实内容为 PNG 的文件将按文件头魔数识别并原地压缩为 WebP 内容，但保留 <code className="rounded bg-black/40 px-1">.png</code> 等原后缀（数据库真实格式会更新为 <code className="rounded bg-black/40 px-1">.webp</code>）。QQ/浏览器与本工具可按内容正常识别；Photoshop/旧版画图可能无法直接打开，建议先挑 1~2 张图实测后再批量执行（随时支持一键撤销）。
          </div>
        )}
        {backfillMsg && (
          <div className="flex items-center justify-between rounded-lg border border-emerald-500/35 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-200">
            <span>✓ {backfillMsg}</span>
            <button type="button" onClick={() => setBackfillMsg("")} className="text-emerald-300 hover:text-white">
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            disabled={compPreviewBusy || cpuBusy}
            onClick={runCompressPreview}
            className="flex items-center gap-1.5 rounded-lg bg-zinc-800 px-4 py-2 font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
          >
            <Sparkles className="h-3.5 w-3.5 text-sky-400" />
            {compPreviewBusy ? "正在抽样试压并评估 SSIM..." : "随机抽样预演（先看画质与预估省多少 GB）"}
          </button>
          <button
            type="button"
            disabled={cpuBusy}
            onClick={startCompressBatch}
            className="flex items-center gap-1.5 rounded-lg bg-sky-600 px-5 py-2 font-semibold text-white hover:bg-sky-500 disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" />
            {compressRunning ? "后台批量瘦身运行中..." : "后台一键全自动批量瘦身（可撤销）"}
          </button>
          {quarantineDir && (
            <span className="text-[11px] text-zinc-500">原图备份目录：{quarantineDir}</span>
          )}
        </div>

        {/* Live Background Compression Progress & Skip Reasons Breakdown */}
        {cpuLane?.kind === "compress" && (cpuLane.status === "running" || cpuLane.status === "paused" || cpuLane.status === "done" || cpuLane.status === "cancelled" || cpuLane.status === "error") && (() => {
          const skipMap: Record<string, number> =
            (cpuLane.result?.skipped_reasons && Object.keys(cpuLane.result.skipped_reasons).length > 0
              ? cpuLane.result.skipped_reasons
              : cpuLane.progress?.skipped_reasons) || {};
          const skipEntries = Object.entries(skipMap).sort((a, b) => Number(b[1]) - Number(a[1]));
          const totalSkippedInMap = skipEntries.reduce((acc, [, n]) => acc + Number(n || 0), 0);
          const skipSamples: any[] =
            (Array.isArray(cpuLane.result?.skipped_samples) && cpuLane.result.skipped_samples.length > 0
              ? cpuLane.result.skipped_samples
              : cpuLane.progress?.skipped_samples) || [];
          const autoTagged: Record<string, number> =
            (cpuLane.result?.auto_tagged_counts && Object.values(cpuLane.result.auto_tagged_counts).some((v: any) => Number(v) > 0)
              ? cpuLane.result.auto_tagged_counts
              : cpuLane.progress?.auto_tagged_counts) || {};
          const filteredSkipSamples =
            skipReasonFilter === "all"
              ? skipSamples
              : skipSamples.filter((it) => it.reason === skipReasonFilter);
          const statReplaced = Number(cpuLane.result?.replaced ?? cpuLane.progress?.replaced ?? 0);
          const statSkipped = Number(cpuLane.result?.skipped ?? cpuLane.progress?.skipped ?? 0);
          const statOrigBytes = Number(cpuLane.result?.orig_bytes ?? cpuLane.progress?.orig_bytes ?? 0);
          const statNewBytes = Number(cpuLane.result?.new_bytes ?? cpuLane.progress?.new_bytes ?? 0);
          const statSavedBytes = Number(
            cpuLane.result?.saved_bytes ?? cpuLane.progress?.saved_bytes ?? Math.max(0, statOrigBytes - statNewBytes)
          );
          const statSavedPct = statOrigBytes > 0 ? ((statSavedBytes / statOrigBytes) * 100).toFixed(1) : "";
          const statAvgSsim = Number(cpuLane.result?.avg_ssim ?? 0);
          const statAvgPsnr = Number(cpuLane.result?.avg_psnr ?? 0);
          const statElapsed = Number(cpuLane.result?.elapsed_sec ?? 0);
          const headlineMsg =
            (cpuLane.status === "done" || cpuLane.status === "cancelled") && cpuLane.result?.message
              ? cpuLane.result.message
              : cpuLane.progress?.message || cpuLane.result?.message || cpuLane.status;

          return (
          <div className="space-y-2.5 rounded-lg border border-sky-500/35 bg-sky-950/20 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-medium text-sky-200">{headlineMsg}</span>
              <div className="flex items-center gap-1.5">
                {cpuLane.status === "running" && (
                  <button
                    type="button"
                    onClick={async () => {
                      await apiFetch("/api/jobs/pause?lane=cpu", { method: "POST" });
                      onRefreshJob?.();
                    }}
                    className="flex items-center gap-1 rounded bg-zinc-800 px-2 py-1 text-[11px] text-zinc-200 hover:bg-zinc-700"
                  >
                    <Pause className="h-3 w-3" /> 暂停
                  </button>
                )}
                {cpuLane.status === "paused" && (
                  <button
                    type="button"
                    onClick={async () => {
                      await apiFetch("/api/jobs/resume?lane=cpu", { method: "POST" });
                      onRefreshJob?.();
                    }}
                    className="flex items-center gap-1 rounded bg-emerald-600 px-2 py-1 text-[11px] text-white hover:bg-emerald-500"
                  >
                    <Play className="h-3 w-3" /> 继续
                  </button>
                )}
                {(cpuLane.status === "running" || cpuLane.status === "paused") && (
                  <button
                    type="button"
                    onClick={async () => {
                      await apiFetch("/api/jobs/cancel?lane=cpu", { method: "POST" });
                      onRefreshJob?.();
                    }}
                    className="flex items-center gap-1 rounded bg-rose-600/85 px-2 py-1 text-[11px] text-white hover:bg-rose-500"
                  >
                    <Square className="h-3 w-3" /> 停止（已完成部分保留可撤销）
                  </button>
                )}
              </div>
            </div>
            {(cpuLane.progress?.total || 0) > 0 && (
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-sky-500 transition-all"
                  style={{
                    width: `${Math.min(100, Math.round(((cpuLane.progress?.done || 0) / Math.max(1, cpuLane.progress?.total || 1)) * 100))}%`,
                  }}
                />
              </div>
            )}

            {/* Persistent Saved-Space & Compression Result Summary Bar (visible during AND after completion!) */}
            {(statReplaced > 0 || statSkipped > 0 || cpuLane.status === "done" || cpuLane.status === "cancelled") && (
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-lg border border-emerald-500/30 bg-emerald-950/20 px-3 py-2 text-[11px]">
                <span className="text-zinc-300">
                  已替换 <b className="font-mono text-white">{statReplaced.toLocaleString()}</b> 张 · 跳过{" "}
                  <b className="font-mono text-amber-300">{statSkipped.toLocaleString()}</b> 张
                </span>
                <span className="text-emerald-200">
                  共节省空间：
                  <b className="font-mono text-sm font-bold text-emerald-300">{formatBytes(statSavedBytes)}</b>
                  {statSavedPct && (
                    <span className="ml-1 font-mono text-emerald-400">(-{statSavedPct}%)</span>
                  )}
                </span>
                {statOrigBytes > 0 && statReplaced > 0 && (
                  <span className="font-mono text-[10px] text-zinc-400">
                    ({formatBytes(statOrigBytes)} → {formatBytes(statNewBytes)})
                  </span>
                )}
                {statReplaced > 0 && statAvgSsim > 0 && (
                  <span className="font-mono text-[10px] text-sky-300">
                    均 SSIM {statAvgSsim.toFixed(4)}
                    {statAvgPsnr > 0 ? ` · PSNR ${statAvgPsnr.toFixed(1)} dB` : ""}
                  </span>
                )}
                {statElapsed > 0 && (
                  <span className="font-mono text-[10px] text-zinc-400">耗时 {statElapsed}s</span>
                )}
              </div>
            )}

            {/* Auto-Tagged Summary Pills (Click to jump straight to Gallery with that tag!) */}
            {Object.values(autoTagged).some((v) => Number(v) > 0) && (
              <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-amber-500/25 bg-amber-950/15 px-2.5 py-1.5 text-[11px]">
                <span className="text-amber-200/90">已自动打标（点击去图库查看）：</span>
                {Number(autoTagged.hard_to_compress || 0) > 0 && (
                  <button
                    type="button"
                    onClick={() => onJumpGalleryWithTag?.("quality:high_density")}
                    className="rounded border border-amber-400/50 bg-amber-500/20 px-2 py-0.5 font-medium text-amber-100 hover:bg-amber-500/35"
                  >
                    ★ 难压缩·真高信息量 ({Number(autoTagged.hard_to_compress).toLocaleString()}) →
                  </button>
                )}
                {Number(autoTagged.motion_photo || 0) > 0 && (
                  <button
                    type="button"
                    onClick={() => onJumpGalleryWithTag?.("attr:motion_photo")}
                    className="rounded border border-violet-400/50 bg-violet-500/20 px-2 py-0.5 text-violet-100 hover:bg-violet-500/35"
                  >
                    🎬 实况动态照 ({Number(autoTagged.motion_photo).toLocaleString()}) →
                  </button>
                )}
                {Number(autoTagged.hdr_gainmap || 0) > 0 && (
                  <button
                    type="button"
                    onClick={() => onJumpGalleryWithTag?.("attr:hdr_gainmap")}
                    className="rounded border border-orange-400/50 bg-orange-500/20 px-2 py-0.5 text-orange-100 hover:bg-orange-500/35"
                  >
                    ☀️ HDR增益图 ({Number(autoTagged.hdr_gainmap).toLocaleString()}) →
                  </button>
                )}
                {Number(autoTagged.ai_meta || 0) > 0 && (
                  <button
                    type="button"
                    onClick={() => onJumpGalleryWithTag?.("attr:ai_generated")}
                    className="rounded border border-fuchsia-400/50 bg-fuchsia-500/20 px-2 py-0.5 text-fuchsia-100 hover:bg-fuchsia-500/35"
                  >
                    🤖 含AI绘图参数 ({Number(autoTagged.ai_meta).toLocaleString()}) →
                  </button>
                )}
              </div>
            )}

            {/* Live & Final Skip Reason Breakdown */}
            {skipEntries.length > 0 && (
              <div className="space-y-2 rounded-lg border border-zinc-800/90 bg-zinc-950/75 p-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[11px] font-medium text-amber-300">
                    跳过原因分布（共跳过 {totalSkippedInMap.toLocaleString()} 张 · 点击原因可筛选明细，悬停看调参建议）
                  </span>
                  {skipSamples.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setShowSkipSamples((v) => !v)}
                      className="text-[11px] text-sky-400 hover:text-sky-300"
                    >
                      {showSkipSamples ? "收起跳过明细" : `查看跳过图片抽样 (${skipSamples.length} 张)`}
                    </button>
                  )}
                </div>

                <div className="flex flex-wrap gap-1.5 text-[11px]">
                  {skipEntries.map(([rk, cnt]) => {
                    const n = Number(cnt || 0);
                    const pct = totalSkippedInMap > 0 ? Math.round((n / totalSkippedInMap) * 100) : 0;
                    const active = showSkipSamples && skipReasonFilter === rk;
                    return (
                      <button
                        key={rk}
                        type="button"
                        onClick={() => {
                          if (active) {
                            setSkipReasonFilter("all");
                          } else {
                            setSkipReasonFilter(rk);
                            setShowSkipSamples(true);
                          }
                        }}
                        title={SKIP_REASON_TIPS[rk] || formatSkipReasonLabel(rk)}
                        className={`flex items-center gap-1 rounded-md border px-2 py-0.5 transition ${
                          active
                            ? "border-amber-400 bg-amber-500/25 text-amber-100"
                            : "border-zinc-700/80 bg-zinc-900 text-zinc-300 hover:border-amber-500/50 hover:text-white"
                        }`}
                      >
                        <span>{formatSkipReasonLabel(rk)}</span>
                        <b className="font-mono text-amber-300">{n.toLocaleString()}</b>
                        <span className="text-[10px] text-zinc-500">({pct}%)</span>
                      </button>
                    );
                  })}
                  {showSkipSamples && skipReasonFilter !== "all" && (
                    <button
                      type="button"
                      onClick={() => setSkipReasonFilter("all")}
                      className="rounded px-1.5 py-0.5 text-[10px] text-sky-400 hover:text-sky-300"
                    >
                      显示全部原因
                    </button>
                  )}
                </div>

                {/* Top Reason Actionable Hint */}
                {(() => {
                  const focusRk = skipReasonFilter !== "all" ? skipReasonFilter : skipEntries[0]?.[0];
                  const tip = focusRk ? SKIP_REASON_TIPS[focusRk] : "";
                  if (!tip) return null;
                  return (
                    <div className="text-[10px] text-zinc-400">
                      说明（{formatSkipReasonLabel(focusRk)}）：{tip}
                    </div>
                  );
                })()}

                {/* Expandable Skipped Image Samples Table with Direct Click-to-Preview & 1-Click Visual Compare */}
                {showSkipSamples && filteredSkipSamples.length > 0 && (
                  <div className="max-h-64 overflow-y-auto rounded border border-zinc-800/80">
                    <table className="w-full text-left text-[11px]">
                      <thead className="sticky top-0 bg-zinc-900 text-zinc-400">
                        <tr>
                          <th className="px-2 py-1">文件名（点击直接预览 & 探视频/HDR/AI）</th>
                          <th className="px-2 py-1">格式 / 分辨率</th>
                          <th className="px-2 py-1">原体积 / 试压体积</th>
                          <th className="px-2 py-1">实测画质</th>
                          <th className="px-2 py-1">跳过原因</th>
                          <th className="px-2 py-1 text-right">操作</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-zinc-800/70">
                        {filteredSkipSamples.map((it: any, rIdx: number) => {
                          const openThisSkipPreview = () =>
                            openPreviewLightbox(
                              filteredSkipSamples.map((x: any) => ({
                                id: x.id,
                                filename: x.filename,
                                skipContext: {
                                  reason: x.reason,
                                  reasonLabel: formatSkipReasonLabel(x.reason),
                                  orig_bytes: x.orig_bytes,
                                  new_bytes: x.new_bytes,
                                  saving_ratio: x.saving_ratio,
                                  ssim: x.ssim,
                                  min_block_ssim: x.min_block_ssim,
                                  psnr: x.psnr,
                                },
                              })),
                              rIdx
                            );
                          return (
                            <tr
                              key={`${it.id}-${rIdx}`}
                              onClick={openThisSkipPreview}
                              className="cursor-pointer hover:bg-zinc-900/70"
                            >
                              <td
                                className="max-w-44 truncate px-2 py-1 text-sky-200 underline-offset-2 hover:underline"
                                title={`点击预览原图与内嵌信息：${it.path}`}
                              >
                                {it.filename}
                              </td>
                              <td className="px-2 py-1 font-mono text-[10px] text-zinc-400">
                                {(it.real_ext || "").replace(/^\./, "").toUpperCase() || "?"} · {it.width}×{it.height}
                              </td>
                              <td className="px-2 py-1 font-mono text-[10px] text-zinc-300">
                                {formatBytes(it.orig_bytes)}
                                {it.new_bytes > 0 && (
                                  <span className="ml-1 text-zinc-400">
                                    → {formatBytes(it.new_bytes)} ({it.saving_ratio >= 0 ? `-${(it.saving_ratio * 100).toFixed(0)}%` : `+${Math.abs(it.saving_ratio * 100).toFixed(0)}%`})
                                  </span>
                                )}
                              </td>
                              <td className="px-2 py-1 font-mono text-[10px] text-zinc-400">
                                {it.ssim > 0 && it.ssim < 1
                                  ? `SSIM ${it.ssim.toFixed(4)} (块${(it.min_block_ssim || 0).toFixed(3)}) / ${(it.psnr || 0).toFixed(1)}dB`
                                  : "-"}
                              </td>
                              <td className="px-2 py-1">
                                <span
                                  className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-amber-200"
                                  title={SKIP_REASON_TIPS[it.reason] || it.reason}
                                >
                                  {formatSkipReasonLabel(it.reason)}
                                </span>
                              </td>
                              <td className="px-2 py-1 text-right">
                                <div className="inline-flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                                  <button
                                    type="button"
                                    onClick={openThisSkipPreview}
                                    className="inline-flex items-center gap-1 rounded bg-zinc-800 px-2 py-0.5 text-[10px] text-zinc-200 hover:bg-zinc-700 hover:text-white"
                                    title="直接预览原图并探测内嵌实况视频 / HDR 增益图 / AI 提示词"
                                  >
                                    预览
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() =>
                                      openCompareModal(
                                        filteredSkipSamples.map((x: any) => ({ id: x.id, filename: x.filename })),
                                        rIdx
                                      )
                                    }
                                    className="inline-flex items-center gap-1 rounded bg-sky-600/20 px-2 py-0.5 text-[10px] text-sky-300 hover:bg-sky-600 hover:text-white"
                                  >
                                    <Eye className="h-3 w-3" /> 对比试调
                                  </button>
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
          );
        })()}

        {/* Dry-Run Sample Estimation Summary */}
        {compPreview && (
          <div className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-3 text-zinc-300">
                <span>
                  候选大图 <b className="text-white">{compPreview.total_candidates.toLocaleString()}</b> 张 (
                  {formatBytes(compPreview.total_candidate_bytes)})
                </span>
                <span>
                  抽测 <b className="text-sky-300">{compPreview.sampled}</b> 张 → 通过门禁{" "}
                  <b className="text-emerald-300">{compPreview.passed_count}</b> / 跳过{" "}
                  <b className="text-zinc-400">{compPreview.skipped_count}</b>
                </span>
                <span>
                  预计总释放{" "}
                  <b className="text-emerald-300">
                    {formatBytes(compPreview.estimated_total_saved_bytes)} (
                    {(compPreview.estimated_saving_ratio * 100).toFixed(1)}%)
                  </b>
                </span>
                {compPreview.passed_count > 0 && (
                  <span className="font-mono text-[11px] text-sky-300">
                    实测均 SSIM {compPreview.avg_ssim} (最低 {compPreview.min_ssim_seen}) · PSNR {compPreview.avg_psnr} dB
                  </span>
                )}
              </div>
              {Array.isArray(compPreview.items) && compPreview.items.length > 0 && (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      const list: CompareSampleRef[] = compPreview.items.map((it: any) => ({
                        id: it.id,
                        filename: it.filename,
                      }));
                      const firstOk = compPreview.items.findIndex((it: any) => it.status === "ok");
                      openCompareModal(list, firstOk >= 0 ? firstOk : 0);
                    }}
                    className="flex items-center gap-1 rounded bg-sky-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-sky-500"
                  >
                    <Eye className="h-3.5 w-3.5" /> 压缩前后画质对比
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowPreviewRows((v) => !v)}
                    className="text-[11px] text-sky-400 hover:text-sky-300"
                  >
                    {showPreviewRows ? "收起抽测明细" : `查看 ${compPreview.items.length} 张抽测明细`}
                  </button>
                </div>
              )}
            </div>

            {compPreview.skipped_reasons && Object.keys(compPreview.skipped_reasons).length > 0 && (
              <div className="flex flex-wrap gap-1.5 text-[10px]">
                {Object.entries(compPreview.skipped_reasons)
                  .sort((a, b) => Number(b[1]) - Number(a[1]))
                  .map(([k, cnt]) => (
                    <span
                      key={k}
                      title={SKIP_REASON_TIPS[k] || formatSkipReasonLabel(k)}
                      className="rounded bg-zinc-900 px-1.5 py-0.5 text-amber-200/90"
                    >
                      {formatSkipReasonLabel(k)}: {String(cnt)}
                    </span>
                  ))}
              </div>
            )}

            {showPreviewRows && Array.isArray(compPreview.items) && (
              <div className="max-h-56 overflow-y-auto rounded border border-zinc-800/80">
                <table className="w-full text-left text-[11px]">
                  <thead className="sticky top-0 bg-zinc-900 text-zinc-400">
                    <tr>
                      <th className="px-2 py-1">文件名</th>
                      <th className="px-2 py-1">分辨率</th>
                      <th className="px-2 py-1">体积变化</th>
                      <th className="px-2 py-1">画质 SSIM / PSNR</th>
                      <th className="px-2 py-1">结论</th>
                      <th className="px-2 py-1 text-right">视觉对比</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/70">
                    {compPreview.items.map((it: any, rowIdx: number) => {
                      const openRowPreview = () =>
                        openPreviewLightbox(
                          compPreview.items.map((x: any) => ({
                            id: x.id,
                            filename: x.filename,
                            skipContext:
                              x.status === "ok"
                                ? {
                                    reason: "ok",
                                    reasonLabel: `抽测通过 · ${x.used_quality || ""}`,
                                    orig_bytes: x.orig_bytes,
                                    new_bytes: x.new_bytes,
                                    saving_ratio: x.saving_ratio,
                                    ssim: x.ssim,
                                    min_block_ssim: x.min_block_ssim,
                                    psnr: x.psnr,
                                  }
                                : {
                                    reason: x.reason,
                                    reasonLabel: formatSkipReasonLabel(x.reason),
                                    orig_bytes: x.orig_bytes,
                                    new_bytes: x.new_bytes,
                                    saving_ratio: x.saving_ratio,
                                    ssim: x.ssim,
                                    min_block_ssim: x.min_block_ssim,
                                    psnr: x.psnr,
                                  },
                          })),
                          rowIdx
                        );
                      return (
                        <tr key={it.id} onClick={openRowPreview} className="cursor-pointer hover:bg-zinc-900/70">
                          <td
                            className="max-w-44 truncate px-2 py-1 text-sky-200 underline-offset-2 hover:underline"
                            title={`点击预览原图与内嵌信息：${it.path}`}
                          >
                            {it.filename}
                          </td>
                          <td className="px-2 py-1 font-mono text-zinc-400">
                            {it.width}×{it.height}
                            {it.downscaled ? ` → ${it.new_width}×${it.new_height}` : ""}
                          </td>
                          <td className="px-2 py-1 font-mono">
                            {it.status === "ok" ? (
                              <span className="text-emerald-300">
                                {formatBytes(it.orig_bytes)} → {formatBytes(it.new_bytes)} (-
                                {(it.saving_ratio * 100).toFixed(0)}%)
                              </span>
                            ) : (
                              <span className="text-zinc-500">{formatBytes(it.orig_bytes)}</span>
                            )}
                          </td>
                          <td className="px-2 py-1 font-mono text-zinc-300">
                            {it.status === "ok"
                              ? `${it.ssim} (块${it.min_block_ssim}) / ${it.psnr}dB`
                              : it.ssim > 0 && it.ssim < 1
                              ? `${it.ssim} / ${it.psnr}dB`
                              : "-"}
                          </td>
                          <td className="px-2 py-1">
                            {it.status === "ok" ? (
                              <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                                ✓ {it.used_quality}
                              </span>
                            ) : (
                              <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-400">
                                {SKIP_REASON_LABELS[it.reason] || it.reason}
                              </span>
                            )}
                          </td>
                          <td className="px-2 py-1 text-right">
                            <div className="inline-flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                              <button
                                type="button"
                                onClick={openRowPreview}
                                className="rounded bg-zinc-800 px-2 py-0.5 text-[10px] text-zinc-200 hover:bg-zinc-700 hover:text-white"
                              >
                                预览
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  openCompareModal(
                                    compPreview.items.map((x: any) => ({ id: x.id, filename: x.filename })),
                                    rowIdx
                                  )
                                }
                                className="inline-flex items-center gap-1 rounded bg-sky-600/25 px-2 py-0.5 text-[10px] font-medium text-sky-200 hover:bg-sky-600 hover:text-white"
                              >
                                <Eye className="h-3 w-3" /> 对比
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>

      {/* History & Undo */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-zinc-200">历史导出与隔离记录</h2>
          {history.some((h) => h.mode === "compress" && h.manifest_path) && (
            <button
              type="button"
              disabled={busy || cpuBusy}
              onClick={() => restoreBatchExtensions()}
              title="扫描所有压缩批次清单，把已改为 .webp 等后缀的图片原地改回原文件名与原后缀（保留瘦身后的小体积内容，不重压）"
              className="rounded-lg border border-sky-500/40 bg-sky-600/15 px-2.5 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-600/30 disabled:opacity-40"
            >
              全部瘦身批次改回原后缀（保留瘦身）
            </button>
          )}
        </div>
        {history.length === 0 ? (
          <div className="py-6 text-center text-xs text-zinc-500">暂无记录</div>
        ) : (
          <div className="space-y-2 text-xs">
            {history.map((h) => (
              <div key={h.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2">
                <div>
                  <span className="font-medium text-zinc-200">{HISTORY_MODE_LABELS[h.mode] || h.mode}</span> · {h.item_count} 张{" "}
                  {h.mode === "compress" ? (
                    <span className="font-mono font-medium text-emerald-300">(已省 {formatBytes(h.total_bytes)})</span>
                  ) : (
                    <span>({formatBytes(h.total_bytes)})</span>
                  )}
                  {h.created_at > 86400 && (
                    <span className="ml-2 font-mono text-[10px] text-zinc-500">{formatMtime(h.created_at)}</span>
                  )}
                  <div className="text-[11px] text-zinc-500">{h.target_dir}</div>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {h.mode === "compress" && h.manifest_path && (
                    <button
                      type="button"
                      disabled={busy || cpuBusy}
                      onClick={() => restoreBatchExtensions(h)}
                      title="仅把该批次改名后的文件改回原文件名与扩展名（保留已压缩的 WebP 内容不重压，且仍可随时撤销恢复原图）"
                      className="rounded border border-sky-500/40 bg-sky-600/20 px-2.5 py-1 text-sky-200 hover:bg-sky-600/35 disabled:opacity-40"
                    >
                      改回原后缀
                    </button>
                  )}
                  {(h.mode === "quarantine" || h.mode === "compress") && h.manifest_path && (
                    <button
                      disabled={busy}
                      onClick={() => undoBatch(h)}
                      className="flex items-center gap-1 rounded bg-amber-600/80 px-2.5 py-1 text-white hover:bg-amber-500 disabled:opacity-40"
                    >
                      <RotateCcw className="h-3.5 w-3.5" /> {h.mode === "compress" ? "撤销恢复原图" : "撤销恢复原位"}
                    </button>
                  )}
                  <button
                    disabled={busy}
                    onClick={() => deleteHistoryItem(h.id)}
                    title="移除该条历史记录（不删磁盘文件）"
                    className="rounded bg-zinc-800 p-1 text-zinc-400 hover:bg-zinc-700 hover:text-zinc-200 disabled:opacity-40"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <CompressCompareModal
        open={compareOpen}
        items={compareItems}
        initialIndex={compareIdx}
        initialParams={currentCompareParams()}
        skipReasonLabels={SKIP_REASON_LABELS}
        onClose={() => setCompareOpen(false)}
        onApplyParams={applyParamsFromCompare}
      />

      <LightboxModal
        imageId={lightboxIdx !== null ? (lightboxList[lightboxIdx]?.id ?? null) : null}
        skipContext={lightboxIdx !== null ? (lightboxList[lightboxIdx]?.skipContext ?? null) : null}
        onClose={() => setLightboxIdx(null)}
        onPrev={
          lightboxIdx !== null && lightboxIdx > 0 ? () => setLightboxIdx((i) => (i !== null && i > 0 ? i - 1 : i)) : undefined
        }
        onNext={
          lightboxIdx !== null && lightboxIdx < lightboxList.length - 1
            ? () => setLightboxIdx((i) => (i !== null && i < lightboxList.length - 1 ? i + 1 : i))
            : undefined
        }
        onSelectImageId={(id) => {
          const foundIdx = lightboxList.findIndex((x) => x.id === id);
          if (foundIdx >= 0) setLightboxIdx(foundIdx);
          else {
            setLightboxList([{ id }]);
            setLightboxIdx(0);
          }
        }}
        onOpenCompare={(id) => {
          const curList = lightboxList.map((x) => ({ id: x.id, filename: x.filename }));
          const idxFound = curList.findIndex((x) => x.id === id);
          setLightboxIdx(null);
          openCompareModal(curList.length ? curList : [{ id }], idxFound >= 0 ? idxFound : 0);
        }}
      />

      <DirPickerModal
        open={pickerTarget !== null}
        title="选择远端目录"
        onClose={() => setPickerTarget(null)}
        onSelect={(dir) => {
          if (pickerTarget === "sfw") {
            setSfwDir(dir);
            persistDirConfig({ default_sfw_export_dir: dir });
          } else if (pickerTarget === "nsfw") {
            setNsfwDir(dir);
            persistDirConfig({ default_nsfw_export_dir: dir });
          } else if (pickerTarget === "quarantine") {
            setQuarantineDir(dir);
            persistDirConfig({ default_quarantine_dir: dir });
          }
        }}
      />
    </div>
  );
};
