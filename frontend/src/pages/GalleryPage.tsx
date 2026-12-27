import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  Search,
  Check,
  Trash2,
  RotateCcw,
  Tag,
  SlidersHorizontal,
  Sparkles,
  Plus,
  ChevronLeft,
  ChevronRight,
  X,
  Brain,
  Crosshair,
  ThumbsUp,
  ThumbsDown,
  Unlink,
  Gauge,
  Layers,
} from "lucide-react";
import { apiFetch, thumbUrl } from "../api";
import { CategoryTrainerModal } from "../components/CategoryTrainerModal";
import { LightboxModal } from "../components/LightboxModal";
import { NsfwTrainerModal } from "../components/NsfwTrainerModal";
import {
  CATEGORY_LABELS,
  ClusterBatchFocus,
  CompressTarget,
  EDITABLE_CATEGORIES,
  FORMAT_FILTER_OPTIONS,
  FORMAT_LABELS,
  formatBytes,
  formatMtime,
  formatMtimeShort,
  ImageItem,
  isNsfwRating,
  NSFW_MEDIUM_LABELS,
  NSFW_RATING_LABELS,
  SampleProject,
  STATUS_LABELS,
  TagItem,
} from "../types";

interface Props {
  active?: boolean;
  initialFilters?: Record<string, any> | null;
  onConsumeInitialFilters?: () => void;
  backToClustersLabel?: string | null;
  onBackToClusters?: () => void;
  onSendToCompress?: (target: CompressTarget) => void;
  onClusterSubsetCreated?: (focus: ClusterBatchFocus) => void;
}

const GALLERY_PAGE_SIZE_KEY = "qqvault_gallery_page_size";
const GALLERY_PAGE_SIZE_OPTIONS = [60, 120, 240, 500, 1000, 2000] as const;

export const GalleryPage: React.FC<Props> = ({
  active = true,
  initialFilters,
  onConsumeInitialFilters,
  backToClustersLabel,
  onBackToClusters,
  onSendToCompress,
  onClusterSubsetCreated,
}) => {
  // Filters (initialize directly from initialFilters so the first query already uses deep-link filters)
  const [userStatus, setUserStatus] = useState<string>(() => initialFilters?.user_status || "all");
  const [categories, setCategories] = useState<string[]>(() => initialFilters?.categories || []);
  const [nsfwRatings, setNsfwRatings] = useState<string[]>(() => initialFilters?.nsfw_ratings || []);
  const [nsfwMediums, setNsfwMediums] = useState<string[]>(() => initialFilters?.nsfw_mediums || []);
  const [includeTags, setIncludeTags] = useState<string[]>(() => initialFilters?.include_tags || []);
  const [excludeTags, setExcludeTags] = useState<string[]>(() => initialFilters?.exclude_tags || []);
  const [includeMode, setIncludeMode] = useState<"AND" | "OR">("AND");
  const [minSizeKb, setMinSizeKb] = useState<string>("");
  const [maxSizeKb, setMaxSizeKb] = useState<string>("");
  const [minInfo, setMinInfo] = useState<string>("");
  const [maxInfo, setMaxInfo] = useState<string>("");
  const [minAes, setMinAes] = useState<string>("");
  const [minDup, setMinDup] = useState<string>("");
  const [minWidth, setMinWidth] = useState<string>("");
  const [maxWidth, setMaxWidth] = useState<string>("");
  const [minHeight, setMinHeight] = useState<string>("");
  const [maxHeight, setMaxHeight] = useState<string>("");
  const [minAspect, setMinAspect] = useState<string>("");
  const [maxAspect, setMaxAspect] = useState<string>("");
  const [orientation, setOrientation] = useState<string>("");
  const [mtimeFromDate, setMtimeFromDate] = useState<string>("");
  const [mtimeToDate, setMtimeToDate] = useState<string>("");
  const [timelineMonths, setTimelineMonths] = useState<
    Array<{
      month: string;
      start_date: string;
      end_date: string;
      start_ts: number;
      end_ts: number;
      count: number;
      total_bytes: number;
    }>
  >([]);
  const [topResolutions, setTopResolutions] = useState<
    Array<{ width: number; height: number; label: string; aspect_ratio: number; count: number; total_bytes: number }>
  >([]);
  const [bulkFilterCat, setBulkFilterCat] = useState<string>("");
  const [bulkFilterStatus, setBulkFilterStatus] = useState<string>("none");
  const [bulkFilterBusy, setBulkFilterBusy] = useState<boolean>(false);
  const [subsetClusterModal, setSubsetClusterModal] = useState<{
    mode: "ids" | "filter";
    count: number;
    summary: string;
    ids?: number[];
    filter?: Record<string, any>;
  } | null>(null);
  const [scTargetSize, setScTargetSize] = useState<number>(12);
  const [scMergeTh, setScMergeTh] = useState<number>(0.80);
  const [scDinoW, setScDinoW] = useState<number>(0.45);
  const [scSizeW, setScSizeW] = useState<number>(0.0);
  const [scTimeW, setScTimeW] = useState<number>(0.0);
  const [scWithinCat, setScWithinCat] = useState<boolean>(false);
  const [scBusy, setScBusy] = useState<boolean>(false);
  const [scErr, setScErr] = useState<string>("");
  const [preset, setPreset] = useState<string>(() => initialFilters?.preset || "");
  const [dupMode, setDupMode] = useState<"all" | "only_dup" | "extra_dup" | "primary">("all");
  const [compressMode, setCompressMode] = useState<"all" | "compressed" | "uncompressed">(
    () => (initialFilters?.compress_mode === "compressed" || initialFilters?.compress_mode === "uncompressed" ? initialFilters.compress_mode : "all")
  );
  const [formats, setFormats] = useState<string[]>(() => initialFilters?.formats || []);
  const [extMismatch, setExtMismatch] = useState<boolean>(() => Boolean(initialFilters?.ext_mismatch));
  const [animMode, setAnimMode] = useState<"all" | "static" | "animated">(
    () => (initialFilters?.is_animated === true ? "animated" : initialFilters?.is_animated === false ? "static" : "all")
  );
  const [clusterId, setClusterId] = useState<number | null>(() => initialFilters?.cluster_id ?? null);
  const [dupGroupId, setDupGroupId] = useState<number | null>(() => initialFilters?.dup_group_id ?? null);
  const [semanticQuery, setSemanticQuery] = useState<string>("");
  const [ocrQuery, setOcrQuery] = useState<string>("");
  const [sortBy, setSortBy] = useState<string>(() => initialFilters?.sort_by || "id");
  const [sortDir, setSortDir] = useState<"desc" | "asc">("desc");
  const [page, setPage] = useState<number>(1);
  const [pageSize, setPageSize] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem(GALLERY_PAGE_SIZE_KEY));
      if (GALLERY_PAGE_SIZE_OPTIONS.includes(saved as (typeof GALLERY_PAGE_SIZE_OPTIONS)[number])) {
        return saved;
      }
    } catch {
      // ignore storage errors
    }
    return 120;
  });

  const handlePageSizeChange = (nextSize: number) => {
    setPageSize(nextSize);
    setPage(1);
    setLightboxIdx(null);
    setLightboxOverrideId(null);
    try {
      localStorage.setItem(GALLERY_PAGE_SIZE_KEY, String(nextSize));
    } catch {
      // ignore storage errors
    }
  };

  // Data
  const [items, setItems] = useState<ImageItem[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [totalBytes, setTotalBytes] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>("");

  // Tags facet
  const [tagSearch, setTagSearch] = useState("");
  const [tagNs, setTagNs] = useState("all");
  const [availableTags, setAvailableTags] = useState<TagItem[]>([]);
  const [showCustomZeroShot, setShowCustomZeroShot] = useState(false);
  const [customTagName, setCustomTagName] = useState("");
  const [customTagPrompt, setCustomTagPrompt] = useState("");

  // Selection & Lightbox
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [lastClickedIdx, setLastClickedIdx] = useState<number | null>(null);
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);
  const [lightboxOverrideId, setLightboxOverrideId] = useState<number | null>(null);
  const [batchTagInput, setBatchTagInput] = useState("");
  const [nsfwTrainerOpen, setNsfwTrainerOpen] = useState(false);
  const [catTrainerOpen, setCatTrainerOpen] = useState(false);
  const [catTrainerClusterId, setCatTrainerClusterId] = useState<number | null>(null);

  // Custom feature training projects for direct batch labeling
  const [sampleProjects, setSampleProjects] = useState<SampleProject[]>([]);
  const [selectedFeatureProjId, setSelectedFeatureProjId] = useState<number | "">("");
  const [featureNotice, setFeatureNotice] = useState<string>("");

  // Virtual Grid Layout
  const scrollParentRef = useRef<HTMLDivElement>(null);
  const savedScrollTopRef = useRef<number>(0);
  const [cols, setCols] = useState<number>(5);

  useEffect(() => {
    if (!active) return;
    const updateCols = () => {
      const cw = scrollParentRef.current?.clientWidth || 0;
      const w = cw > 100 ? cw : Math.max(400, window.innerWidth - 320);
      setCols(Math.max(2, Math.floor(w / 205)));
    };
    updateCols();
    window.addEventListener("resize", updateCols);
    return () => window.removeEventListener("resize", updateCols);
  }, [active]);

  // Track initialFilters already consumed on mount + latest query request to prevent stale responses overwriting newer ones
  const initialFiltersOnMountRef = useRef<Record<string, any> | null>(initialFilters ?? null);
  const fetchReqIdRef = useRef<number>(0);
  const fetchAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      fetchAbortRef.current?.abort();
    };
  }, []);

  // Consume deep-link filters from Dashboard or Clusters
  useEffect(() => {
    if (!initialFilters) return;
    if (initialFiltersOnMountRef.current === initialFilters) {
      initialFiltersOnMountRef.current = null;
      onConsumeInitialFilters?.();
      return;
    }
    setUserStatus(initialFilters.user_status || "all");
    setPreset(initialFilters.preset || "");
    setCategories(initialFilters.categories || []);
    setNsfwRatings(initialFilters.nsfw_ratings || []);
    setNsfwMediums(initialFilters.nsfw_mediums || []);
    setIncludeTags(initialFilters.include_tags || []);
    setExcludeTags(initialFilters.exclude_tags || []);
    setMinSizeKb(initialFilters.min_size != null ? String(Math.round(Number(initialFilters.min_size) / 1024)) : "");
    setMaxSizeKb(initialFilters.max_size != null ? String(Math.round(Number(initialFilters.max_size) / 1024)) : "");
    setMinInfo(initialFilters.min_info != null ? String(initialFilters.min_info) : "");
    setMaxInfo(initialFilters.max_info != null ? String(initialFilters.max_info) : "");
    setMinAes(initialFilters.min_aesthetic != null ? String(initialFilters.min_aesthetic) : "");
    setMinDup(initialFilters.min_dup_count != null ? String(initialFilters.min_dup_count) : "");
    setMinWidth(initialFilters.min_width != null ? String(initialFilters.min_width) : "");
    setMaxWidth(initialFilters.max_width != null ? String(initialFilters.max_width) : "");
    setMinHeight(initialFilters.min_height != null ? String(initialFilters.min_height) : "");
    setMaxHeight(initialFilters.max_height != null ? String(initialFilters.max_height) : "");
    setMinAspect(initialFilters.min_aspect != null ? String(initialFilters.min_aspect) : "");
    setMaxAspect(initialFilters.max_aspect != null ? String(initialFilters.max_aspect) : "");
    setOrientation(initialFilters.orientation || "");
    setMtimeFromDate("");
    setMtimeToDate("");
    setDupMode(
      initialFilters.only_duplicates
        ? "only_dup"
        : initialFilters.only_extra_duplicates
        ? "extra_dup"
        : initialFilters.primary_only
        ? "primary"
        : "all"
    );
    setSemanticQuery("");
    setOcrQuery(initialFilters.ocr_query || "");
    setFormats(initialFilters.formats || []);
    setExtMismatch(Boolean(initialFilters.ext_mismatch));
    setAnimMode(
      initialFilters.is_animated === true ? "animated" : initialFilters.is_animated === false ? "static" : "all"
    );
    setCompressMode(
      initialFilters.compress_mode === "compressed" || initialFilters.compress_mode === "uncompressed"
        ? initialFilters.compress_mode
        : "all"
    );
    setClusterId(initialFilters.cluster_id ?? null);
    setDupGroupId(initialFilters.dup_group_id ?? null);
    setSortBy(initialFilters.sort_by || "id");
    setPage(1);
    savedScrollTopRef.current = 0;
    onConsumeInitialFilters?.();
  }, [initialFilters]);

  const buildActiveFilterPayload = useCallback(() => {
    const payload: Record<string, any> = {
      user_status: userStatus,
      include_tags_mode: includeMode,
    };
    if (categories.length) payload.categories = categories;
    if (nsfwRatings.length) payload.nsfw_ratings = nsfwRatings;
    if (nsfwMediums.length) payload.nsfw_mediums = nsfwMediums;
    if (includeTags.length) payload.include_tags = includeTags;
    if (excludeTags.length) payload.exclude_tags = excludeTags;
    if (minSizeKb !== "") payload.min_size = Number(minSizeKb) * 1024;
    if (maxSizeKb !== "") payload.max_size = Number(maxSizeKb) * 1024;
    if (minInfo !== "") payload.min_info = Number(minInfo);
    if (maxInfo !== "") payload.max_info = Number(maxInfo);
    if (minAes !== "") payload.min_aesthetic = Number(minAes);
    if (minDup !== "") payload.min_dup_count = Number(minDup);
    if (minWidth !== "") payload.min_width = Number(minWidth);
    if (maxWidth !== "") payload.max_width = Number(maxWidth);
    if (minHeight !== "") payload.min_height = Number(minHeight);
    if (maxHeight !== "") payload.max_height = Number(maxHeight);
    if (minAspect !== "") payload.min_aspect = Number(minAspect);
    if (maxAspect !== "") payload.max_aspect = Number(maxAspect);
    if (orientation) payload.orientation = orientation;
    if (mtimeFromDate) {
      const ts = new Date(`${mtimeFromDate}T00:00:00`).getTime();
      if (!Number.isNaN(ts)) payload.mtime_from = ts / 1000;
    }
    if (mtimeToDate) {
      const ts = new Date(`${mtimeToDate}T23:59:59.999`).getTime();
      if (!Number.isNaN(ts)) payload.mtime_to = ts / 1000;
    }
    if (preset) payload.preset = preset;
    if (dupMode === "only_dup") payload.only_duplicates = true;
    else if (dupMode === "extra_dup") payload.only_extra_duplicates = true;
    else if (dupMode === "primary") payload.primary_only = true;
    if (compressMode !== "all") payload.compress_mode = compressMode;
    if (formats.length) payload.formats = formats;
    if (extMismatch) payload.ext_mismatch = true;
    if (animMode === "animated") payload.is_animated = true;
    else if (animMode === "static") payload.is_animated = false;
    if (clusterId != null) payload.cluster_id = clusterId;
    if (dupGroupId != null) payload.dup_group_id = dupGroupId;
    if (ocrQuery.trim()) payload.ocr_query = ocrQuery.trim();
    return payload;
  }, [
    userStatus, categories, nsfwRatings, nsfwMediums, includeTags, excludeTags, includeMode,
    minSizeKb, maxSizeKb, minInfo, maxInfo, minAes, minDup, minWidth, maxWidth, minHeight, maxHeight,
    minAspect, maxAspect, orientation, mtimeFromDate, mtimeToDate, preset, dupMode, compressMode,
    formats, extMismatch, animMode, clusterId, dupGroupId, ocrQuery,
  ]);

  const sendSelectedToCompress = () => {
    if (!onSendToCompress || selected.size === 0) return;
    const ids = Array.from(selected);
    const selBytes = items.reduce((acc, it) => (selected.has(it.id) ? acc + (it.file_size || 0) : acc), 0);
    onSendToCompress({
      mode: "ids",
      ids,
      count: ids.length,
      totalBytes: selBytes,
      summary: `图库手动勾选的 ${ids.length} 张指定图片`,
    });
  };

  const sendFilterToCompress = () => {
    if (!onSendToCompress || total <= 0) return;
    if (semanticQuery.trim()) {
      const ids = items.map((x) => x.id);
      const sumB = items.reduce((acc, it) => acc + (it.file_size || 0), 0);
      onSendToCompress({
        mode: "ids",
        ids,
        count: ids.length,
        totalBytes: sumB,
        summary: `语义检索「${semanticQuery.trim()}」当前命中 ${ids.length} 张`,
      });
      return;
    }
    const parts: string[] = [];
    if (clusterId != null) parts.push(`相似簇 #${clusterId}`);
    if (dupGroupId != null) parts.push(`重复组 #${dupGroupId}`);
    if (userStatus !== "all") parts.push(`状态:${STATUS_LABELS[userStatus]?.label || userStatus}`);
    if (categories.length) parts.push(`大类:${categories.map((c) => CATEGORY_LABELS[c] || c).join("/")}`);
    if (includeTags.length) parts.push(`含Tag:${includeTags.slice(0, 3).join(",")}`);
    if (excludeTags.length) parts.push(`排除Tag:${excludeTags.slice(0, 3).join(",")}`);
    if (minSizeKb !== "") parts.push(`≥${minSizeKb}KB`);
    if (maxSizeKb !== "") parts.push(`≤${maxSizeKb}KB`);
    if (minWidth !== "" || maxWidth !== "" || minHeight !== "" || maxHeight !== "") parts.push("自定义尺寸");
    if (mtimeFromDate || mtimeToDate) parts.push(`时间:${mtimeFromDate || ".."}~${mtimeToDate || ".."}`);
    if (ocrQuery.trim()) parts.push(`OCR:${ocrQuery.trim()}`);
    if (formats.length) parts.push(`格式:${formats.map((f) => FORMAT_LABELS[f] || f.toUpperCase()).join("/")}`);
    if (extMismatch) parts.push("伪装/不符后缀");
    if (animMode === "animated") parts.push("仅动图");
    else if (animMode === "static") parts.push("仅静图");
    if (compressMode === "compressed") parts.push("仅已压缩");
    else if (compressMode === "uncompressed") parts.push("仅未压缩");
    if (preset) parts.push(`预设:${preset}`);
    onSendToCompress({
      mode: "filter",
      filter: buildActiveFilterPayload(),
      count: total,
      totalBytes,
      summary: parts.length > 0 ? `图库筛选（${parts.join(" · ")}）` : "图库当前全部命中图片",
    });
  };

  const buildFilterSummaryLabel = () => {
    const parts: string[] = [];
    if (clusterId != null) parts.push(`相似簇 #${clusterId}`);
    if (dupGroupId != null) parts.push(`重复组 #${dupGroupId}`);
    if (userStatus !== "all") parts.push(`状态:${STATUS_LABELS[userStatus]?.label || userStatus}`);
    if (categories.length) parts.push(`大类:${categories.map((c) => CATEGORY_LABELS[c] || c).join("/")}`);
    if (includeTags.length) parts.push(`含Tag:${includeTags.slice(0, 3).join(",")}`);
    if (excludeTags.length) parts.push(`排除Tag:${excludeTags.slice(0, 3).join(",")}`);
    if (minSizeKb !== "") parts.push(`≥${minSizeKb}KB`);
    if (maxSizeKb !== "") parts.push(`≤${maxSizeKb}KB`);
    if (minWidth !== "" || maxWidth !== "" || minHeight !== "" || maxHeight !== "") parts.push("自定义尺寸");
    if (mtimeFromDate || mtimeToDate) parts.push(`时间:${mtimeFromDate || ".."}~${mtimeToDate || ".."}`);
    if (ocrQuery.trim()) parts.push(`OCR:${ocrQuery.trim()}`);
    if (formats.length) parts.push(`格式:${formats.map((f) => FORMAT_LABELS[f] || f.toUpperCase()).join("/")}`);
    if (extMismatch) parts.push("不符后缀");
    if (animMode === "animated") parts.push("仅动图");
    else if (animMode === "static") parts.push("仅静图");
    if (compressMode === "compressed") parts.push("仅已压缩");
    else if (compressMode === "uncompressed") parts.push("仅未压缩");
    if (preset) parts.push(`预设:${preset}`);
    return parts.length > 0 ? parts.join(" · ") : "当前全部筛选结果";
  };

  const openSubsetClusterModal = (mode: "ids" | "filter") => {
    setScErr("");
    if (mode === "ids") {
      const ids = Array.from(selected);
      if (ids.length < 2) {
        alert("请至少勾选 2 张图片后再分组为相似簇");
        return;
      }
      setScTargetSize(Math.max(3, Math.min(24, Math.round(Math.sqrt(ids.length)))));
      setSubsetClusterModal({
        mode: "ids",
        ids,
        count: ids.length,
        summary: `手动勾选的 ${ids.length} 张图片`,
      });
      return;
    }
    if (total < 2) {
      alert("当前筛选结果不足 2 张，无法分组");
      return;
    }
    if (semanticQuery.trim()) {
      const ids = items.map((x) => x.id);
      if (ids.length < 2) {
        alert("语义检索当前页不足 2 张，无法分组");
        return;
      }
      setScTargetSize(Math.max(4, Math.min(25, Math.round(Math.sqrt(ids.length)))));
      setSubsetClusterModal({
        mode: "ids",
        ids,
        count: ids.length,
        summary: `语义搜图「${semanticQuery.trim()}」命中 ${ids.length} 张`,
      });
      return;
    }
    setScTargetSize(Math.max(4, Math.min(35, Math.round(Math.sqrt(total)))));
    setSubsetClusterModal({
      mode: "filter",
      filter: buildActiveFilterPayload(),
      count: total,
      summary: buildFilterSummaryLabel(),
    });
  };

  const runSubsetCluster = async () => {
    if (!subsetClusterModal || scBusy) return;
    setScBusy(true);
    setScErr("");
    try {
      const payload: Record<string, any> = {
        k_mode: "target_size",
        target_cluster_size: Math.max(2, Math.min(500, scTargetSize)),
        dino_weight: scDinoW,
        size_weight: scSizeW,
        time_weight: scTimeW,
        merge_threshold: scMergeTh,
        within_category: scWithinCat,
      };
      if (subsetClusterModal.mode === "ids") {
        payload.image_ids = subsetClusterModal.ids;
      } else {
        payload.gallery_filter = subsetClusterModal.filter;
      }
      const res = await apiFetch("/api/clusters/from-filter", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      const summary = subsetClusterModal.summary;
      setSubsetClusterModal(null);
      if (typeof res.cluster_id_min === "number" && typeof res.cluster_id_max === "number") {
        onClusterSubsetCreated?.({
          minClusterId: res.cluster_id_min,
          maxClusterId: res.cluster_id_max,
          nClusters: Number(res.n_clusters || 0),
          clustered: Number(res.clustered || 0),
          summary,
          message: res.message,
        });
      } else {
        setFeatureNotice(res.message || "分组完成");
      }
    } catch (e: any) {
      setScErr(e?.message || "分组相似簇失败");
    } finally {
      setScBusy(false);
    }
  };

  const fetchImages = useCallback(async () => {
    fetchAbortRef.current?.abort();
    const controller = new AbortController();
    fetchAbortRef.current = controller;
    const reqId = ++fetchReqIdRef.current;

    setLoading(true);
    setError("");
    try {
      const payload: Record<string, any> = {
        ...buildActiveFilterPayload(),
        page,
        page_size: pageSize,
        sort_by: sortBy,
        sort_dir: sortDir,
      };
      if (semanticQuery.trim()) payload.semantic_query = semanticQuery.trim();

      const res = await apiFetch("/api/images/query", {
        method: "POST",
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      if (reqId !== fetchReqIdRef.current) return;
      setItems(res.items || []);
      setTotal(res.total || 0);
      setTotalBytes(res.total_bytes || 0);
      setSelected(new Set());
      savedScrollTopRef.current = 0;
      scrollParentRef.current?.scrollTo({ top: 0 });
    } catch (e: any) {
      if (e?.name === "AbortError" || reqId !== fetchReqIdRef.current) return;
      setError(e.message);
    } finally {
      if (reqId === fetchReqIdRef.current) {
        setLoading(false);
      }
    }
  }, [buildActiveFilterPayload, page, pageSize, semanticQuery, sortBy, sortDir]);

  useEffect(() => {
    fetchImages();
  }, [fetchImages]);

  useEffect(() => {
    const loadTags = async () => {
      try {
        const res = await apiFetch(`/api/tags?namespace=${encodeURIComponent(tagNs)}&search=${encodeURIComponent(tagSearch)}&limit=100`);
        setAvailableTags(res.tags || []);
      } catch {
        // ignore
      }
    };
    const t = setTimeout(loadTags, 150);
    return () => clearTimeout(t);
  }, [tagNs, tagSearch]);

  const loadSampleProjects = useCallback(async () => {
    try {
      const res = await apiFetch("/api/samples/projects");
      const list: SampleProject[] = res.projects || [];
      setSampleProjects(list);
      setSelectedFeatureProjId((prev) => {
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
  }, []);

  useEffect(() => {
    loadSampleProjects();
    apiFetch("/api/resolutions/top?limit=24")
      .then((res) => setTopResolutions(res.resolutions || []))
      .catch(() => {
        // ignore
      });
    apiFetch("/api/timeline/months?limit=48")
      .then((res) => setTimelineMonths(res.months || []))
      .catch(() => {
        // ignore
      });
  }, [loadSampleProjects]);

  const rows = useMemo(() => {
    const r: ImageItem[][] = [];
    for (let i = 0; i < items.length; i += cols) {
      r.push(items.slice(i, i + cols));
    }
    return r;
  }, [items, cols]);

  const rowVirtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollParentRef.current,
    estimateSize: () => 260,
    overscan: 3,
  });

  // Restore scroll position & virtualizer geometry when switching back to kept-alive Gallery tab
  useLayoutEffect(() => {
    if (!active) return;
    const targetY = savedScrollTopRef.current;
    rowVirtualizer.measure();
    if (scrollParentRef.current && targetY > 0) {
      scrollParentRef.current.scrollTop = targetY;
      const raf = requestAnimationFrame(() => {
        rowVirtualizer.measure();
        if (scrollParentRef.current) {
          scrollParentRef.current.scrollTop = targetY;
        }
      });
      return () => cancelAnimationFrame(raf);
    }
  }, [active, rowVirtualizer]);

  const handleCardClick = (e: React.MouseEvent, idx: number, id: number) => {
    if (e.shiftKey && lastClickedIdx !== null) {
      const start = Math.min(lastClickedIdx, idx);
      const end = Math.max(lastClickedIdx, idx);
      const next = new Set(selected);
      for (let i = start; i <= end; i++) {
        next.add(items[i].id);
      }
      setSelected(next);
    } else if (e.ctrlKey || e.metaKey) {
      const next = new Set(selected);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      setSelected(next);
      setLastClickedIdx(idx);
    } else {
      const next = new Set(selected);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      setSelected(next);
      setLastClickedIdx(idx);
    }
  };

  const batchStatus = async (status: string) => {
    const ids = Array.from(selected);
    if (!ids.length) return;
    await apiFetch("/api/images/batch-status", {
      method: "POST",
      body: JSON.stringify({ image_ids: ids, status }),
    });
    setItems((prev) => prev.map((it) => (selected.has(it.id) ? { ...it, user_status: status } : it)));
    setSelected(new Set());
  };

  const showNotice = (msg: string, ms = 4000) => {
    setFeatureNotice(msg);
    window.setTimeout(() => setFeatureNotice((cur) => (cur === msg ? "" : cur)), ms);
  };

  const batchManualNsfw = async (
    rating: "general" | "sensitive" | "questionable" | "explicit",
    targetIds?: number[]
  ) => {
    const ids = targetIds ?? Array.from(selected);
    if (!ids.length) return;
    try {
      await apiFetch("/api/nsfw/manual-label", {
        method: "POST",
        body: JSON.stringify({ image_ids: ids, rating }),
      });
      const idSet = new Set(ids);
      setItems((prev) =>
        prev.map((it) => (idSet.has(it.id) ? { ...it, nsfw_rating: rating, nsfw_manual: true } : it))
      );
      if (!targetIds) setSelected(new Set());
      const lbl = NSFW_RATING_LABELS[rating]?.label || rating;
      showNotice(`已将 ${ids.length} 张图 NSFW 尺度标为「${lbl}」并加入训练集（左侧「NSFW → 校准/训练」可 2 秒重评全库）`);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const batchManualCategory = async (category: string) => {
    const ids = Array.from(selected);
    if (!ids.length || !category) return;
    try {
      await apiFetch("/api/category/manual-label", {
        method: "POST",
        body: JSON.stringify({ image_ids: ids, category }),
      });
      setItems((prev) =>
        prev.map((it) => (selected.has(it.id) ? { ...it, primary_category: category, category_manual: true } : it))
      );
      setSelected(new Set());
      const msg = `已将 ${ids.length} 张图大类修正为「${CATEGORY_LABELS[category] || category}」并加入专属大类训练集（可点左侧「图像大类 → 校准/训练」2秒重评全库）`;
      setFeatureNotice(msg);
      window.setTimeout(() => setFeatureNotice((cur) => (cur === msg ? "" : cur)), 4500);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const batchRemoveFromCluster = async (createNewCluster = false) => {
    const ids = Array.from(selected);
    if (!ids.length) return;
    try {
      const res = await apiFetch("/api/clusters/remove-images", {
        method: "POST",
        body: JSON.stringify({ image_ids: ids, create_new_cluster: createNewCluster }),
      });
      if (clusterId !== null) {
        const idSet = new Set(ids);
        setItems((prev) => prev.filter((it) => !idSet.has(it.id)));
        setTotal((t) => Math.max(0, t - ids.length));
      }
      setSelected(new Set());
      const msg = createNewCluster
        ? `已将 ${res.updated} 张图拆出到新相似簇 #${res.new_cluster_id}`
        : `已将 ${res.updated} 张离群/误分图移出相似簇 #${clusterId}`;
      setFeatureNotice(msg);
      window.setTimeout(() => setFeatureNotice((cur) => (cur === msg ? "" : cur)), 4500);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const batchAddTag = async () => {
    const ids = Array.from(selected);
    const t = batchTagInput.trim();
    if (!ids.length || !t) return;
    try {
      await apiFetch("/api/images/batch-tag", {
        method: "POST",
        body: JSON.stringify({ image_ids: ids, tag_name: t, zh_name: t, action: "add" }),
      });
      setBatchTagInput("");
      showNotice(`已为选中的 ${ids.length} 张图添加标签 #${t}`);
      fetchImages();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const batchRemoveTag = async (explicitTag?: string) => {
    const ids = Array.from(selected);
    const t = (explicitTag ?? batchTagInput).trim();
    if (!ids.length || !t) return;
    try {
      const res = await apiFetch("/api/images/batch-tag", {
        method: "POST",
        body: JSON.stringify({ image_ids: ids, tag_name: t, action: "remove" }),
      });
      if (!explicitTag) setBatchTagInput("");
      const removed = Number(res.removed_links || 0);
      showNotice(
        removed > 0
          ? `已从选中的 ${ids.length} 张图移除错误标签 #${t}（清除 ${removed} 条标签关联）`
          : `选中的 ${ids.length} 张图中未找到标签 #${t}`
      );
      if (removed > 0) fetchImages();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const batchLabelFeature = async (label: 1 | -1) => {
    const ids = Array.from(selected);
    if (!ids.length || !selectedFeatureProjId) return;
    const pid = Number(selectedFeatureProjId);
    try {
      const res = await apiFetch(`/api/samples/projects/${pid}/labels/batch`, {
        method: "POST",
        body: JSON.stringify({ image_ids: ids, label }),
      });
      const proj = sampleProjects.find((p) => p.id === pid);
      setSampleProjects((prev) =>
        prev.map((p) =>
          p.id === pid
            ? { ...p, pos_count: res.pos_count ?? p.pos_count, neg_count: res.neg_count ?? p.neg_count }
            : p
        )
      );
      setSelected(new Set());
      const msg = `已将 ${ids.length} 张图标为特征「${proj?.name || pid}」${
        label > 0 ? "正样本 👍" : "负样本 👎"
      }（当前累计 +${res.pos_count} / -${res.neg_count}，可随时切到「样本精筛实验室」一键训练并扫描全库）`;
      setFeatureNotice(msg);
      window.setTimeout(() => setFeatureNotice((cur) => (cur === msg ? "" : cur)), 4500);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const runCustomZeroShot = async () => {
    if (!customTagName.trim() || !customTagPrompt.trim()) return;
    try {
      const res = await apiFetch("/api/tags/custom-zeroshot", {
        method: "POST",
        body: JSON.stringify({ tag_name: customTagName.trim(), zh_name: customTagName.trim(), prompt: customTagPrompt.trim() }),
      });
      alert(`已瞬间为全库匹配到 ${res.matched} 张带标签 #${customTagName} 的图片！`);
      setIncludeTags((prev) => [...new Set([...prev, res.tag_name])]);
      setShowCustomZeroShot(false);
      setCustomTagName("");
      setCustomTagPrompt("");
    } catch (e: any) {
      alert(e.message);
    }
  };

  // Keyboard shortcuts when tab is active and lightbox & trainer modals are closed
  useEffect(() => {
    if (!active || lightboxIdx !== null || lightboxOverrideId !== null || nsfwTrainerOpen || catTrainerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key.toLowerCase() === "k" && selected.size > 0) batchStatus("keep");
      else if (e.key.toLowerCase() === "d" && selected.size > 0) batchStatus("trash");
      else if (e.key === "1" && selected.size > 0) batchManualNsfw("general");
      else if (e.key === "2" && selected.size > 0) batchManualNsfw("sensitive");
      else if (e.key === "3" && selected.size > 0) batchManualNsfw("questionable");
      else if (e.key === "4" && selected.size > 0) batchManualNsfw("explicit");
      else if (e.key.toLowerCase() === "a" && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        setSelected(new Set(items.map((x) => x.id)));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [active, lightboxIdx, lightboxOverrideId, nsfwTrainerOpen, catTrainerOpen, selected, items]);

  const applyBulkCategoryByFilter = async () => {
    if (!bulkFilterCat || total <= 0) return;
    if (semanticQuery.trim()) {
      alert("当前开启了开放语义搜图，请先清空语义搜索框，再按尺寸/精确筛选条件执行全量归类。");
      return;
    }
    const catLabel = CATEGORY_LABELS[bulkFilterCat] || bulkFilterCat;
    const statusText =
      bulkFilterStatus === "keep"
        ? "，并同时标记为【保留】"
        : bulkFilterStatus === "trash"
        ? "，并同时标记为【待删】"
        : "";
    if (
      !window.confirm(
        `确定将当前筛选命中的全部 ${total.toLocaleString()} 张图片统一归类为「${catLabel}」${statusText}，并锁定加入专属大类训练集吗？`
      )
    ) {
      return;
    }
    setBulkFilterBusy(true);
    setError("");
    try {
      const res = await apiFetch("/api/images/batch-category-filter", {
        method: "POST",
        body: JSON.stringify({
          ...buildActiveFilterPayload(),
          category: bulkFilterCat,
          target_status: bulkFilterStatus === "none" ? null : bulkFilterStatus,
        }),
      });
      const msg = `已按当前筛选全量归类 ${Number(res.updated || 0).toLocaleString()} 张为「${catLabel}」${
        res.status_updated ? `（同步更新审核状态 ${Number(res.status_updated).toLocaleString()} 张）` : ""
      }并锁定加入大类训练集`;
      setFeatureNotice(msg);
      window.setTimeout(() => setFeatureNotice((cur) => (cur === msg ? "" : cur)), 5500);
      fetchImages();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBulkFilterBusy(false);
    }
  };

  const resetFilters = () => {
    setUserStatus("all");
    setCategories([]);
    setNsfwRatings([]);
    setNsfwMediums([]);
    setIncludeTags([]);
    setExcludeTags([]);
    setMinSizeKb("");
    setMaxSizeKb("");
    setMinInfo("");
    setMaxInfo("");
    setMinAes("");
    setMinDup("");
    setMinWidth("");
    setMaxWidth("");
    setMinHeight("");
    setMaxHeight("");
    setMinAspect("");
    setMaxAspect("");
    setOrientation("");
    setMtimeFromDate("");
    setMtimeToDate("");
    setPreset("");
    setDupMode("all");
    setCompressMode("all");
    setFormats([]);
    setExtMismatch(false);
    setAnimMode("all");
    setClusterId(null);
    setDupGroupId(null);
    setSemanticQuery("");
    setOcrQuery("");
    setSortBy("id");
    setPage(1);
  };

  const toggleArr = (arr: string[], setter: (v: string[]) => void, val: string) => {
    setter(arr.includes(val) ? arr.filter((x) => x !== val) : [...arr, val]);
    setPage(1);
  };

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <div className="flex h-[calc(100vh-56px)] overflow-hidden">
      {/* Left Multi-Dimensional Facet Filter Sidebar */}
      <aside className="flex w-72 shrink-0 flex-col overflow-y-auto border-r border-zinc-800 bg-zinc-950 p-3 text-xs">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-1.5 font-semibold text-zinc-200">
            <SlidersHorizontal className="h-4 w-4 text-indigo-400" /> 多维精准筛选
          </div>
          <button onClick={resetFilters} className="text-[11px] text-zinc-400 hover:text-white">
            重置全部
          </button>
        </div>

        {/* Semantic & OCR Search */}
        <div className="space-y-2 border-b border-zinc-800 pb-3">
          <div className="relative">
            <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-zinc-500" />
            <input
              value={semanticQuery}
              onChange={(e) => setSemanticQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && (setPage(1), fetchImages())}
              placeholder="开放以文搜图（如：海边晚霞猫）"
              className="w-full rounded-lg border border-zinc-800 bg-zinc-900 py-1.5 pl-8 pr-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
            />
          </div>
          <input
            value={ocrQuery}
            onChange={(e) => setOcrQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && (setPage(1), fetchImages())}
            placeholder="搜截图文字/文件名 (OCR FTS5)..."
            className="w-full rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        {/* Active Preset / Cluster / Dup Group Badge */}
        {(preset || clusterId !== null || dupGroupId !== null) && (
          <div className="mt-2 flex flex-wrap gap-1">
            {preset && (
              <span className="inline-flex items-center gap-1 rounded bg-indigo-500/20 px-2 py-0.5 text-indigo-200">
                预设: {preset}
                <X className="h-3 w-3 cursor-pointer" onClick={() => setPreset("")} />
              </span>
            )}
            {clusterId !== null && (
              <span className="inline-flex items-center gap-1 rounded bg-indigo-500/20 px-2 py-0.5 text-indigo-200">
                相似簇 #{clusterId}
                <X
                  className="h-3 w-3 cursor-pointer"
                  onClick={() => {
                    setClusterId(null);
                    if (sortBy === "cluster_sim") setSortBy("id");
                  }}
                />
              </span>
            )}
            {dupGroupId !== null && (
              <span className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-2 py-0.5 text-amber-200">
                重复组 #{dupGroupId} (全部成员)
                <X className="h-3 w-3 cursor-pointer" onClick={() => setDupGroupId(null)} />
              </span>
            )}
          </div>
        )}

        {/* Review Status */}
        <div className="mt-3 border-b border-zinc-800 pb-3">
          <div className="mb-1.5 font-medium text-zinc-400">审核状态</div>
          <div className="grid grid-cols-4 gap-1">
            {[
              ["all", "全部"],
              ["unreviewed", "未审"],
              ["keep", "保留"],
              ["trash", "待删"],
            ].map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => {
                  setUserStatus(k);
                  setPage(1);
                }}
                className={`rounded py-1 text-center ${
                  userStatus === k ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        {/* Duplicate File Filter */}
        <div className="mt-3 border-b border-zinc-800 pb-3">
          <div className="mb-1.5 font-medium text-zinc-400">重复文件筛选</div>
          <div className="grid grid-cols-2 gap-1">
            {[
              ["all", "不限 (全部)"],
              ["only_dup", "全部重复图 (成对看)"],
              ["extra_dup", "仅多余副本 (待清)"],
              ["primary", "去重仅主图 (不重复)"],
            ].map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => {
                  const next = k as "all" | "only_dup" | "extra_dup" | "primary";
                  setDupMode(next);
                  if (next === "only_dup") setSortBy("dup_group");
                  else if (next === "extra_dup" && sortBy === "id") setSortBy("file_size");
                  setPage(1);
                }}
                className={`rounded px-1.5 py-1 text-center text-[11px] ${
                  dupMode === k ? "bg-amber-600 text-white font-medium" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        {/* Compression Status Filter */}
        <div className="mt-3 border-b border-zinc-800 pb-3">
          <div className="mb-1.5 font-medium text-zinc-400">压缩瘦身状态</div>
          <div className="grid grid-cols-3 gap-1">
            {(
              [
                ["all", "全部"],
                ["compressed", "仅已压缩"],
                ["uncompressed", "仅未压缩"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => {
                  setCompressMode(k);
                  if (k === "compressed" && sortBy === "id") setSortBy("orig_file_size");
                  setPage(1);
                }}
                className={`rounded px-1.5 py-1 text-center text-[11px] ${
                  compressMode === k ? "bg-sky-600 font-medium text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
          {/* Quick Special Media & High-Information Density Tag Pills (3-State: Include -> Exclude -> Clear, Right-click = Exclude) */}
          <div className="mt-2 space-y-1">
            <div className="flex items-center justify-between text-[10px] text-zinc-500">
              <span>品质 & 特殊介质快筛（单击:含→排→关 · 右键:排除）</span>
            </div>
            <div className="flex flex-wrap gap-1">
              {(
                [
                  ["quality:high_density", "★ 真高信息量(难压)", "bg-amber-600 text-white", "text-amber-300"],
                  ["attr:has_paired_video", "🎬 关联原视频", "bg-cyan-600 text-white", "text-cyan-300"],
                  ["attr:video_cover_orphan", "🎞️ 仅封面(无原片)", "bg-zinc-600 text-white", "text-zinc-300"],
                  ["attr:motion_photo", "🎬 实况动态照", "bg-violet-600 text-white", "text-violet-300"],
                  ["attr:hdr_gainmap", "☀️ HDR增益图", "bg-orange-600 text-white", "text-orange-300"],
                  ["attr:ai_generated", "🤖 含AI绘图参数", "bg-fuchsia-600 text-white", "text-fuchsia-300"],
                ] as const
              ).map(([tagKey, lbl, activeCls, idleText]) => {
                const isInc = includeTags.includes(tagKey);
                const isExc = excludeTags.includes(tagKey);
                const cycleTriState = () => {
                  if (!isInc && !isExc) {
                    setIncludeTags((prev) => (prev.includes(tagKey) ? prev : [...prev, tagKey]));
                  } else if (isInc) {
                    setIncludeTags((prev) => prev.filter((x) => x !== tagKey));
                    setExcludeTags((prev) => (prev.includes(tagKey) ? prev : [...prev, tagKey]));
                  } else {
                    setExcludeTags((prev) => prev.filter((x) => x !== tagKey));
                  }
                  setPage(1);
                };
                const toggleExcludeDirect = (e: React.MouseEvent) => {
                  e.preventDefault();
                  if (isExc) {
                    setExcludeTags((prev) => prev.filter((x) => x !== tagKey));
                  } else {
                    setIncludeTags((prev) => prev.filter((x) => x !== tagKey));
                    setExcludeTags((prev) => (prev.includes(tagKey) ? prev : [...prev, tagKey]));
                  }
                  setPage(1);
                };
                return (
                  <button
                    key={tagKey}
                    type="button"
                    onClick={cycleTriState}
                    onContextMenu={toggleExcludeDirect}
                    title={
                      isInc
                        ? `当前：仅包含（再点切为「排除」，右键直接排除）`
                        : isExc
                        ? `当前：已排除此标签（再点或右键取消）`
                        : `单击：仅包含 · 再点：排除 · 右键：直接排除`
                    }
                    className={`rounded px-2 py-0.5 text-[10px] transition ${
                      isInc
                        ? `${activeCls} font-medium`
                        : isExc
                        ? "bg-rose-600/90 font-medium text-white line-through decoration-rose-200/80"
                        : `bg-zinc-900 ${idleText} hover:bg-zinc-800`
                    }`}
                  >
                    {isExc ? `✕ 排·${lbl}` : isInc ? `+ ${lbl}` : lbl}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Image Real Format & Animation Filter */}
        <div className="mt-3 border-b border-zinc-800 pb-3">
          <div className="mb-1.5 flex items-center justify-between gap-1">
            <span className="font-medium text-zinc-400">图片真实格式（按文件头）</span>
            {(formats.length > 0 || extMismatch || animMode !== "all") && (
              <button
                type="button"
                onClick={() => {
                  setFormats([]);
                  setExtMismatch(false);
                  setAnimMode("all");
                  setPage(1);
                }}
                className="text-[10px] text-zinc-400 hover:text-white"
              >
                清除
              </button>
            )}
          </div>
          <div className="grid grid-cols-4 gap-1">
            {FORMAT_FILTER_OPTIONS.map((fk) => {
              const active = formats.includes(fk);
              return (
                <button
                  key={fk}
                  type="button"
                  onClick={() => toggleArr(formats, setFormats, fk)}
                  className={`rounded py-1 text-center font-mono text-[10px] ${
                    active ? "bg-violet-600 font-semibold text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                  }`}
                >
                  {FORMAT_LABELS[fk] || fk.toUpperCase()}
                </button>
              );
            })}
          </div>
          <div className="mt-1.5 flex flex-wrap gap-1">
            {(() => {
              const losslessActive =
                formats.length === 3 &&
                formats.includes("png") &&
                formats.includes("bmp") &&
                formats.includes("tiff");
              return (
                <button
                  type="button"
                  onClick={() => {
                    setFormats(losslessActive ? [] : ["png", "bmp", "tiff"]);
                    setPage(1);
                  }}
                  title="一键筛选 PNG / BMP / TIFF 原生无损大图（最适合批量瘦身）"
                  className={`rounded px-2 py-0.5 text-[10px] ${
                    losslessActive
                      ? "bg-violet-600 font-medium text-white"
                      : "bg-zinc-900 text-violet-300 hover:bg-zinc-800"
                  }`}
                >
                  原生无损 (PNG/BMP/TIFF)
                </button>
              );
            })()}
            <button
              type="button"
              onClick={() => {
                setExtMismatch((v) => !v);
                setPage(1);
              }}
              title="筛选文件名后缀与文件头真实格式不一致的图片（例如 .jpg 伪装的 GIF/PNG，或保留原后缀压成的 WebP）"
              className={`rounded px-2 py-0.5 text-[10px] ${
                extMismatch ? "bg-rose-600 font-medium text-white" : "bg-zinc-900 text-rose-300 hover:bg-zinc-800"
              }`}
            >
              后缀与内容不符
            </button>
          </div>
          <div className="mt-1.5 grid grid-cols-3 gap-1">
            {(
              [
                ["all", "动静不限"],
                ["static", "仅静图"],
                ["animated", "仅动图"],
              ] as const
            ).map(([ak, albl]) => (
              <button
                key={ak}
                type="button"
                onClick={() => {
                  setAnimMode(ak);
                  setPage(1);
                }}
                className={`rounded py-1 text-center text-[10px] ${
                  animMode === ak ? "bg-sky-600 font-medium text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                }`}
              >
                {albl}
              </button>
            ))}
          </div>
        </div>

        {/* 4-Level NSFW Rating & Medium */}
        <div className="mt-3 border-b border-zinc-800 pb-3">
          <div className="mb-1.5 flex items-center justify-between gap-1">
            <span className="font-medium text-zinc-400">四级内容尺度 (NSFW)</span>
            <button
              type="button"
              onClick={() => setNsfwTrainerOpen(true)}
              className="flex items-center gap-1 rounded bg-pink-600/20 px-1.5 py-0.5 text-[10px] font-medium text-pink-300 hover:bg-pink-600/35"
              title="手动纠正误判图片并训练您的专属 NSFW 分类器"
            >
              <Brain className="h-3 w-3" /> 校准 / 训练
            </button>
          </div>
          <div className="grid grid-cols-2 gap-1">
            {Object.entries(NSFW_RATING_LABELS).map(([k, info]) => {
              const active = nsfwRatings.includes(k);
              return (
                <button
                  key={k}
                  onClick={() => toggleArr(nsfwRatings, setNsfwRatings, k)}
                  className={`rounded border px-2 py-1 text-left text-[11px] ${
                    active ? info.color : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                  }`}
                >
                  {info.label}
                </button>
              );
            })}
          </div>
          <div className="mt-2 flex flex-wrap gap-1">
            {["2d_anime", "2.5d_cg", "3d_photo"].map((m) => (
              <button
                key={m}
                onClick={() => toggleArr(nsfwMediums, setNsfwMediums, m)}
                className={`rounded px-2 py-0.5 text-[11px] ${
                  nsfwMediums.includes(m) ? "bg-pink-600 text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                }`}
              >
                {NSFW_MEDIUM_LABELS[m]}
              </button>
            ))}
          </div>
        </div>

        {/* Categories */}
        <div className="mt-3 border-b border-zinc-800 pb-3">
          <div className="mb-1.5 flex items-center justify-between gap-1">
            <span className="font-medium text-zinc-400">图像大类</span>
            <button
              type="button"
              onClick={() => {
                setCatTrainerClusterId(null);
                setCatTrainerOpen(true);
              }}
              className="flex items-center gap-1 rounded bg-indigo-600/20 px-1.5 py-0.5 text-[10px] font-medium text-indigo-300 hover:bg-indigo-600/35"
              title="手动纠正误判大类并训练专属大类分类器"
            >
              <Brain className="h-3 w-3" /> 校准 / 训练
            </button>
          </div>
          <div className="flex flex-wrap gap-1">
            {Object.entries(CATEGORY_LABELS).map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => toggleArr(categories, setCategories, k)}
                className={`rounded px-2 py-1 text-[11px] ${
                  categories.includes(k) ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        {/* Numeric Value Filters */}
        <div className="mt-3 space-y-2 border-b border-zinc-800 pb-3">
          <div className="flex items-center justify-between">
            <span className="font-medium text-zinc-400">体积 · 信息量 · 美观度阈值</span>
            {(minSizeKb || maxSizeKb || minInfo || maxInfo || minAes || minDup) && (
              <button
                type="button"
                onClick={() => {
                  setMinSizeKb("");
                  setMaxSizeKb("");
                  setMinInfo("");
                  setMaxInfo("");
                  setMinAes("");
                  setMinDup("");
                  setPage(1);
                }}
                className="text-[10px] text-zinc-400 hover:text-white"
              >
                清除
              </button>
            )}
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <input
              type="number"
              min={0}
              value={minSizeKb}
              onChange={(e) => { setMinSizeKb(e.target.value); setPage(1); }}
              placeholder="最小体积(KB)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              min={0}
              value={maxSizeKb}
              onChange={(e) => { setMaxSizeKb(e.target.value); setPage(1); }}
              placeholder="最大体积(KB)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              value={minInfo}
              onChange={(e) => { setMinInfo(e.target.value); setPage(1); }}
              placeholder="信息量 ≥ (0-100)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              value={maxInfo}
              onChange={(e) => { setMaxInfo(e.target.value); setPage(1); }}
              placeholder="信息量 ≤ (0-100)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              value={minAes}
              onChange={(e) => { setMinAes(e.target.value); setPage(1); }}
              placeholder="美观度 ≥ (0-100)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              min={0}
              value={minDup}
              onChange={(e) => { setMinDup(e.target.value); setPage(1); }}
              placeholder="最少重复次"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
          </div>
        </div>

        {/* Image Dimensions (X/Y), Aspect Ratio, Top Resolutions & Bulk Filter Classify */}
        <div className="mt-3 space-y-2 border-b border-zinc-800 pb-3">
          <div className="flex items-center justify-between">
            <span className="font-medium text-zinc-400">尺寸 (X / Y) · 比例 · 高频分辨率</span>
            {(minWidth || maxWidth || minHeight || maxHeight || minAspect || maxAspect || orientation) && (
              <button
                type="button"
                onClick={() => {
                  setMinWidth("");
                  setMaxWidth("");
                  setMinHeight("");
                  setMaxHeight("");
                  setMinAspect("");
                  setMaxAspect("");
                  setOrientation("");
                  setPage(1);
                }}
                className="text-[10px] text-sky-400 hover:text-sky-300"
              >
                清除尺寸
              </button>
            )}
          </div>
          <div className="grid grid-cols-3 gap-1">
            {[
              ["", "全部方向"],
              ["landscape", "横图 X>Y"],
              ["portrait", "竖图 Y>X"],
              ["square", "方图 1:1"],
              ["long_vertical", "长竖图"],
              ["wide_banner", "超宽图"],
            ].map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => {
                  setOrientation(k);
                  setPage(1);
                }}
                className={`rounded px-1 py-1 text-center text-[10px] ${
                  orientation === k
                    ? "bg-sky-600 font-medium text-white"
                    : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <input
              type="number"
              value={minWidth}
              onChange={(e) => { setMinWidth(e.target.value); setPage(1); }}
              placeholder="宽 X ≥ (px)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              value={maxWidth}
              onChange={(e) => { setMaxWidth(e.target.value); setPage(1); }}
              placeholder="宽 X ≤ (px)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              value={minHeight}
              onChange={(e) => { setMinHeight(e.target.value); setPage(1); }}
              placeholder="高 Y ≥ (px)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              value={maxHeight}
              onChange={(e) => { setMaxHeight(e.target.value); setPage(1); }}
              placeholder="高 Y ≤ (px)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              step="0.1"
              value={minAspect}
              onChange={(e) => { setMinAspect(e.target.value); setPage(1); }}
              placeholder="宽/高 ≥ (如 1.7)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
            <input
              type="number"
              step="0.1"
              value={maxAspect}
              onChange={(e) => { setMaxAspect(e.target.value); setPage(1); }}
              placeholder="宽/高 ≤ (如 0.6)"
              className="rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs text-zinc-100"
            />
          </div>

          {topResolutions.length > 0 && (
            <div className="space-y-1">
              <div className="text-[10px] text-zinc-500">高频精确分辨率（单击锁定 / 再点取消）:</div>
              <div className="flex max-h-24 flex-wrap gap-1 overflow-y-auto pr-0.5">
                {topResolutions.map((r) => {
                  const isExact =
                    minWidth === String(r.width) &&
                    maxWidth === String(r.width) &&
                    minHeight === String(r.height) &&
                    maxHeight === String(r.height);
                  return (
                    <button
                      key={r.label}
                      type="button"
                      title={`比例 ${r.aspect_ratio}:1 · 共 ${r.count.toLocaleString()} 张 (${formatBytes(r.total_bytes)})`}
                      onClick={() => {
                        if (isExact) {
                          setMinWidth("");
                          setMaxWidth("");
                          setMinHeight("");
                          setMaxHeight("");
                        } else {
                          setMinWidth(String(r.width));
                          setMaxWidth(String(r.width));
                          setMinHeight(String(r.height));
                          setMaxHeight(String(r.height));
                          setOrientation("");
                        }
                        setPage(1);
                      }}
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                        isExact
                          ? "bg-sky-600 font-semibold text-white"
                          : "bg-zinc-900 text-zinc-300 hover:bg-zinc-800"
                      }`}
                    >
                      {r.label} <span className={isExact ? "text-sky-100" : "text-zinc-500"}>({r.count})</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Modification Time (mtime) Filter & Timeline Months */}
          <div className="space-y-1.5 border-t border-zinc-800/80 pt-2">
            <div className="flex items-center justify-between">
              <span className="font-medium text-zinc-400">修改时间 (mtime) 筛选</span>
              {(mtimeFromDate || mtimeToDate) && (
                <button
                  type="button"
                  onClick={() => {
                    setMtimeFromDate("");
                    setMtimeToDate("");
                    setPage(1);
                  }}
                  className="text-[10px] text-amber-400 hover:text-amber-300"
                >
                  清除时间
                </button>
              )}
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <input
                type="date"
                value={mtimeFromDate}
                onChange={(e) => { setMtimeFromDate(e.target.value); setPage(1); }}
                title="修改时间起始日期（含当天）"
                className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-[11px] text-zinc-100"
              />
              <input
                type="date"
                value={mtimeToDate}
                onChange={(e) => { setMtimeToDate(e.target.value); setPage(1); }}
                title="修改时间截止日期（含当天）"
                className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-[11px] text-zinc-100"
              />
            </div>
            <div className="grid grid-cols-3 gap-1">
              {[
                [7, "近 7 天"],
                [30, "近 30 天"],
                [365, "近 1 年"],
              ].map(([days, lbl]) => (
                <button
                  key={String(days)}
                  type="button"
                  onClick={() => {
                    const now = new Date();
                    const past = new Date(now.getTime() - Number(days) * 86400 * 1000);
                    const fmt = (d: Date) =>
                      `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
                    setMtimeFromDate(fmt(past));
                    setMtimeToDate(fmt(now));
                    setPage(1);
                  }}
                  className="rounded bg-zinc-900 py-0.5 text-center text-[10px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                >
                  {lbl}
                </button>
              ))}
            </div>
            {timelineMonths.length > 0 && (
              <div className="space-y-1">
                <div className="text-[10px] text-zinc-500">按修改月份快选（单击锁定 / 再点取消）:</div>
                <div className="flex max-h-20 flex-wrap gap-1 overflow-y-auto pr-0.5">
                  {timelineMonths.map((m) => {
                    const active = mtimeFromDate === m.start_date && mtimeToDate === m.end_date;
                    return (
                      <button
                        key={m.month}
                        type="button"
                        title={`${m.month} · 共 ${m.count.toLocaleString()} 张 (${formatBytes(m.total_bytes)})`}
                        onClick={() => {
                          if (active) {
                            setMtimeFromDate("");
                            setMtimeToDate("");
                          } else {
                            setMtimeFromDate(m.start_date);
                            setMtimeToDate(m.end_date);
                          }
                          setPage(1);
                        }}
                        className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                          active
                            ? "bg-amber-600 font-semibold text-white"
                            : "bg-zinc-900 text-zinc-300 hover:bg-zinc-800"
                        }`}
                      >
                        {m.month} <span className={active ? "text-amber-100" : "text-zinc-500"}>({m.count})</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* One-click Bulk Classify for ALL images matching active filters */}
          {total > 0 && (
            <div className="space-y-1.5 rounded-lg border border-sky-500/25 bg-sky-950/15 p-2">
              <div className="text-[10px] font-medium text-sky-300">
                命中 {total.toLocaleString()} 张一键全量归类（含翻页外）:
              </div>
              <div className="flex gap-1">
                <select
                  value={bulkFilterCat}
                  onChange={(e) => setBulkFilterCat(e.target.value)}
                  className="min-w-0 flex-1 rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-[11px] text-zinc-200"
                >
                  <option value="">选择目标大类...</option>
                  {EDITABLE_CATEGORIES.map((ck) => (
                    <option key={ck} value={ck}>
                      {CATEGORY_LABELS[ck]}
                    </option>
                  ))}
                </select>
                <select
                  value={bulkFilterStatus}
                  onChange={(e) => setBulkFilterStatus(e.target.value)}
                  title="归类时是否同步修改审核状态"
                  className="w-20 rounded border border-zinc-700 bg-zinc-950 px-1 py-1 text-[10px] text-zinc-300"
                >
                  <option value="none">仅改大类</option>
                  <option value="keep">+保留</option>
                  <option value="trash">+待删</option>
                </select>
              </div>
              <button
                type="button"
                disabled={!bulkFilterCat || bulkFilterBusy}
                onClick={applyBulkCategoryByFilter}
                className="w-full rounded bg-sky-600 py-1 text-[11px] font-medium text-white hover:bg-sky-500 disabled:opacity-40"
              >
                {bulkFilterBusy ? "正在全量归类..." : `全量归类当前 ${total.toLocaleString()} 张`}
              </button>
              {onSendToCompress && (
                <button
                  type="button"
                  onClick={sendFilterToCompress}
                  title="把当前多维筛选命中的所有图片（含翻页外）送往画质门禁批量瘦身"
                  className="flex w-full items-center justify-center gap-1 rounded border border-sky-500/40 bg-sky-600/20 py-1 text-[11px] font-medium text-sky-200 hover:bg-sky-600/35"
                >
                  <Gauge className="h-3 w-3" /> 送去画质瘦身（当前 {total.toLocaleString()} 张）
                </button>
              )}
              {onClusterSubsetCreated && total >= 2 && (
                <button
                  type="button"
                  onClick={() => openSubsetClusterModal("filter")}
                  title="保留全库其余旧簇不变，只将当前多维筛选命中的所有图片分组为新的相似簇并在相似簇页聚焦展示"
                  className="flex w-full items-center justify-center gap-1 rounded border border-violet-500/45 bg-violet-600/20 py-1 text-[11px] font-medium text-violet-200 hover:bg-violet-600/35"
                >
                  <Layers className="h-3 w-3" /> 分组为相似簇（当前 {total.toLocaleString()} 张）
                </button>
              )}
            </div>
          )}
        </div>

        {/* Multi-Tag Boolean Picker (Include AND/OR + Exclude NOT) */}
        <div className="mt-3 flex-1">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="font-medium text-zinc-400">文字 Tag 布尔筛选</span>
            <button
              onClick={() => setShowCustomZeroShot((v) => !v)}
              className="flex items-center gap-0.5 text-[11px] text-indigo-400 hover:text-indigo-300"
              title="1秒用新提示词给全库打新标签"
            >
              <Sparkles className="h-3 w-3" /> 热增新Tag
            </button>
          </div>

          {showCustomZeroShot && (
            <div className="mb-2 space-y-1.5 rounded-lg border border-indigo-500/30 bg-indigo-950/20 p-2">
              <input
                value={customTagName}
                onChange={(e) => setCustomTagName(e.target.value)}
                placeholder="新标签名（如：高达手办）"
                className="w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs"
              />
              <input
                value={customTagPrompt}
                onChange={(e) => setCustomTagPrompt(e.target.value)}
                placeholder="中/英文语义描述（如：gundam mecha plastic model）"
                className="w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs"
              />
              <button
                onClick={runCustomZeroShot}
                className="w-full rounded bg-indigo-600 py-1 text-xs font-medium text-white hover:bg-indigo-500"
              >
                1 秒给全库打上此 Tag
              </button>
            </div>
          )}

          {(includeTags.length > 0 || excludeTags.length > 0) && (
            <div className="mb-2 space-y-1">
              <div className="flex flex-wrap gap-1">
                {includeTags.map((t) => (
                  <span key={t} className="inline-flex items-center gap-1 rounded bg-emerald-600/25 px-1.5 py-0.5 text-[11px] text-emerald-200">
                    +{t}
                    <X className="h-3 w-3 cursor-pointer" onClick={() => setIncludeTags((p) => p.filter((x) => x !== t))} />
                  </span>
                ))}
                {excludeTags.map((t) => (
                  <span key={t} className="inline-flex items-center gap-1 rounded bg-rose-600/25 px-1.5 py-0.5 text-[11px] text-rose-200">
                    -{t}
                    <X className="h-3 w-3 cursor-pointer" onClick={() => setExcludeTags((p) => p.filter((x) => x !== t))} />
                  </span>
                ))}
              </div>
              {includeTags.length > 1 && (
                <button
                  onClick={() => setIncludeMode((m) => (m === "AND" ? "OR" : "AND"))}
                  className="text-[10px] text-indigo-400 underline"
                >
                  当前逻辑: {includeMode}（点此切换）
                </button>
              )}
            </div>
          )}

          <div className="flex gap-1">
            <input
              value={tagSearch}
              onChange={(e) => setTagSearch(e.target.value)}
              placeholder="搜中文/英文 Tag..."
              className="flex-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-xs"
            />
            <select
              value={tagNs}
              onChange={(e) => setTagNs(e.target.value)}
              className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-1 text-[11px] text-zinc-300"
            >
              <option value="all">全部</option>
              <option value="wd14">WD14</option>
              <option value="char">角色</option>
              <option value="topic">元素</option>
              <option value="style">画风</option>
              <option value="quality">质量</option>
              <option value="rating">尺度</option>
              <option value="user">自定</option>
            </select>
          </div>
          <div className="mt-1.5 max-h-48 space-y-1 overflow-y-auto">
            {availableTags.map((t) => (
              <div key={t.name} className="flex items-center justify-between rounded bg-zinc-900/60 px-2 py-1 text-[11px]">
                <span className="truncate text-zinc-300" title={t.name}>
                  #{t.zh_name || t.name} <span className="text-zinc-500">({t.count})</span>
                </span>
                <div className="flex shrink-0 gap-1">
                  <button
                    onClick={() => {
                      setIncludeTags((p) => [...new Set([...p, t.name])]);
                      setPage(1);
                    }}
                    className="rounded bg-emerald-600/30 px-1.5 text-emerald-200 hover:bg-emerald-600"
                    title="包含此 Tag"
                  >
                    +
                  </button>
                  <button
                    onClick={() => {
                      setExcludeTags((p) => [...new Set([...p, t.name])]);
                      setPage(1);
                    }}
                    className="rounded bg-rose-600/30 px-1.5 text-rose-200 hover:bg-rose-600"
                    title="排除此 Tag (NOT)"
                  >
                    -
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      </aside>

      {/* Main Virtualized Gallery Area */}
      <div className="flex flex-1 flex-col overflow-hidden bg-zinc-950/50">
        {/* Top Action & Sort Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 bg-zinc-900/80 px-4 py-2 text-xs">
          <div className="flex items-center gap-3">
            {backToClustersLabel && onBackToClusters && (
              <button
                onClick={onBackToClusters}
                className="flex items-center gap-1 rounded-lg border border-indigo-500/50 bg-indigo-600/20 px-2.5 py-1 font-medium text-indigo-200 hover:bg-indigo-600/35"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> {backToClustersLabel}
              </button>
            )}
            <span className="font-medium text-zinc-200">
              命中 <strong className="text-indigo-300">{total.toLocaleString()}</strong> 张 ({formatBytes(totalBytes)})
            </span>
            <button
              onClick={() => setSelected(new Set(items.map((x) => x.id)))}
              className="rounded bg-zinc-800 px-2 py-1 text-zinc-300 hover:bg-zinc-700"
            >
              全选本页
            </button>
            {onSendToCompress && total > 0 && selected.size === 0 && (
              <button
                onClick={sendFilterToCompress}
                title="把当前多维筛选命中的全部图片送往「画质门禁批量瘦身」（先预览，可一键撤销）"
                className="flex items-center gap-1 rounded border border-sky-500/40 bg-sky-600/20 px-2 py-1 font-medium text-sky-200 hover:bg-sky-600/35"
              >
                <Gauge className="h-3.5 w-3.5" /> 瘦身当前筛选 ({total.toLocaleString()})
              </button>
            )}
            {onClusterSubsetCreated && total >= 2 && selected.size === 0 && (
              <button
                onClick={() => openSubsetClusterModal("filter")}
                title="保留其余旧簇不变，将当前多维筛选命中的图片独立分组为新相似簇并聚焦查看"
                className="flex items-center gap-1 rounded border border-violet-500/45 bg-violet-600/20 px-2 py-1 font-medium text-violet-200 hover:bg-violet-600/35"
              >
                <Layers className="h-3.5 w-3.5" /> 筛选分组相似簇 ({total.toLocaleString()})
              </button>
            )}
            {clusterId !== null && (
              <>
                <button
                  onClick={() => {
                    setSortBy("cluster_sim");
                    setSortDir("asc");
                    setPage(1);
                  }}
                  title="按与本簇中心向量的相似度从低到高排序，把最可能分错/混入的异类图排在最前"
                  className={`rounded px-2 py-1 font-medium ${
                    sortBy === "cluster_sim" && sortDir === "asc"
                      ? "bg-amber-600 text-white"
                      : "bg-amber-600/20 text-amber-200 hover:bg-amber-600/35"
                  }`}
                >
                  离群异类优先
                </button>
                <button
                  onClick={() => {
                    setCatTrainerClusterId(clusterId);
                    setCatTrainerOpen(true);
                  }}
                  title="专门排查本簇内大类误判与低相似度异类图，标正后 2 秒训练分类器"
                  className="flex items-center gap-1 rounded border border-indigo-500/40 bg-indigo-600/20 px-2 py-1 text-indigo-200 hover:bg-indigo-600/35"
                >
                  <Brain className="h-3.5 w-3.5" /> 本簇纠偏
                </button>
              </>
            )}
            {dupGroupId !== null && (
              <button
                onClick={async () => {
                  const res = await apiFetch("/api/images/batch-status-filter", {
                    method: "POST",
                    body: JSON.stringify({ dup_group_id: dupGroupId, status: "trash", keep_primary_in_dup: true }),
                  });
                  alert(`已将本重复组除主图外的 ${res.updated} 张副本标记为待删！`);
                  fetchImages();
                }}
                className="flex items-center gap-1 rounded bg-rose-600/85 px-2.5 py-1 font-medium text-white hover:bg-rose-500"
              >
                <Trash2 className="h-3.5 w-3.5" /> 仅留主图，删本组其余副本
              </button>
            )}
            {selected.size > 0 && (
              <>
                <span className="text-indigo-300">已选 {selected.size} 张</span>
                <button
                  onClick={() => batchStatus("keep")}
                  className="flex items-center gap-1 rounded bg-emerald-600 px-2.5 py-1 font-medium text-white hover:bg-emerald-500"
                >
                  <Check className="h-3.5 w-3.5" /> 保留 (K)
                </button>
                <button
                  onClick={() => batchStatus("trash")}
                  className="flex items-center gap-1 rounded bg-rose-600 px-2.5 py-1 font-medium text-white hover:bg-rose-500"
                >
                  <Trash2 className="h-3.5 w-3.5" /> 待删 (D)
                </button>
                <button
                  onClick={() => batchStatus("unreviewed")}
                  className="flex items-center gap-1 rounded bg-zinc-700 px-2 py-1 text-zinc-200 hover:bg-zinc-600"
                >
                  <RotateCcw className="h-3.5 w-3.5" /> 重置
                </button>
                {onSendToCompress && (
                  <button
                    onClick={sendSelectedToCompress}
                    title={`将手动勾选的 ${selected.size} 张图送往「画质门禁批量瘦身」（支持预演、降分辨率与一键撤销）`}
                    className="flex items-center gap-1 rounded bg-sky-600 px-2.5 py-1 font-medium text-white hover:bg-sky-500"
                  >
                    <Gauge className="h-3.5 w-3.5" /> 画质瘦身 ({selected.size})
                  </button>
                )}
                {onClusterSubsetCreated && selected.size >= 2 && (
                  <button
                    onClick={() => openSubsetClusterModal("ids")}
                    title={`保留其余旧簇不变，将手动勾选的 ${selected.size} 张图分组为新相似簇并聚焦查看`}
                    className="flex items-center gap-1 rounded bg-violet-600 px-2.5 py-1 font-medium text-white hover:bg-violet-500"
                  >
                    <Layers className="h-3.5 w-3.5" /> 分组相似簇 ({selected.size})
                  </button>
                )}
                <div className="flex items-center gap-1 rounded-lg border border-indigo-500/30 bg-indigo-950/20 px-1.5 py-0.5">
                  <span className="text-[10px] text-indigo-300">改大类:</span>
                  <select
                    value=""
                    onChange={(e) => {
                      if (e.target.value) batchManualCategory(e.target.value);
                    }}
                    title={`将选中的 ${selected.size} 张图批量修正为指定图像大类并加入大类训练集`}
                    className="rounded bg-zinc-900 px-1 py-0.5 text-[10px] text-zinc-200 focus:outline-none"
                  >
                    <option value="">选择大类...</option>
                    {EDITABLE_CATEGORIES.map((ck) => (
                      <option key={ck} value={ck}>
                        {CATEGORY_LABELS[ck]}
                      </option>
                    ))}
                  </select>
                </div>
                {clusterId !== null && (
                  <button
                    onClick={() => batchRemoveFromCluster(false)}
                    title={`将选中的 ${selected.size} 张误分/离群图移出当前相似簇 #${clusterId}`}
                    className="flex items-center gap-1 rounded bg-amber-600/85 px-2 py-1 text-white hover:bg-amber-500"
                  >
                    <Unlink className="h-3 w-3" /> 移出本簇
                  </button>
                )}
                <div className="flex items-center gap-1 rounded-lg border border-pink-500/30 bg-pink-950/20 px-1.5 py-0.5">
                  <span className="text-[10px] text-pink-300">标尺:</span>
                  {(
                    [
                      ["general", "全年龄", "hover:bg-emerald-600"],
                      ["sensitive", "微擦边", "hover:bg-amber-600"],
                      ["questionable", "R15", "hover:bg-orange-600"],
                      ["explicit", "R18", "hover:bg-rose-600"],
                    ] as const
                  ).map(([rk, rlbl, hcls]) => (
                    <button
                      key={rk}
                      onClick={() => batchManualNsfw(rk)}
                      title={`将选中的 ${selected.size} 张图人工标为「${rlbl}」并加入 NSFW 训练集`}
                      className={`rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-200 hover:text-white ${hcls}`}
                    >
                      {rlbl}
                    </button>
                  ))}
                </div>
                {sampleProjects.length > 0 && (
                  <div className="flex items-center gap-1 rounded-lg border border-emerald-500/30 bg-emerald-950/20 px-1.5 py-0.5">
                    <Crosshair className="h-3 w-3 shrink-0 text-emerald-400" />
                    <select
                      value={selectedFeatureProjId}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setSelectedFeatureProjId(v);
                        try {
                          sessionStorage.setItem("qqvault_active_feature_proj", String(v));
                        } catch {
                          // ignore
                        }
                      }}
                      title="选择要加入训练的自定义特征目标"
                      className="max-w-32 rounded bg-zinc-900 px-1 py-0.5 text-[10px] text-zinc-200 focus:outline-none"
                    >
                      {sampleProjects.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name} (+{p.pos_count}/-{p.neg_count})
                        </option>
                      ))}
                    </select>
                    <button
                      onClick={() => batchLabelFeature(1)}
                      title={`将选中的 ${selected.size} 张图加入该特征「正样本」训练集`}
                      className="flex items-center gap-0.5 rounded bg-emerald-600/85 px-1.5 py-0.5 text-[10px] font-medium text-white hover:bg-emerald-500"
                    >
                      <ThumbsUp className="h-2.5 w-2.5" /> 正
                    </button>
                    <button
                      onClick={() => batchLabelFeature(-1)}
                      title={`将选中的 ${selected.size} 张图加入该特征「负样本」训练集`}
                      className="flex items-center gap-0.5 rounded bg-rose-600/85 px-1.5 py-0.5 text-[10px] font-medium text-white hover:bg-rose-500"
                    >
                      <ThumbsDown className="h-2.5 w-2.5" /> 负
                    </button>
                  </div>
                )}
                {includeTags.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1">
                    {includeTags.map((t) => (
                      <button
                        key={t}
                        onClick={() => batchRemoveTag(t)}
                        title={`从选中的 ${selected.size} 张图中批量移除当前筛选的错误标签 #${t}`}
                        className="flex items-center gap-0.5 rounded border border-rose-500/40 bg-rose-600/20 px-1.5 py-0.5 text-[10px] font-medium text-rose-200 hover:bg-rose-600 hover:text-white"
                      >
                        <X className="h-2.5 w-2.5" /> 移出 #{t}
                      </button>
                    ))}
                  </div>
                )}
                <div className="flex items-center gap-1">
                  <input
                    value={batchTagInput}
                    onChange={(e) => setBatchTagInput(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && batchAddTag()}
                    placeholder="增/删Tag(中/英)..."
                    className="w-32 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs"
                  />
                  <button
                    onClick={batchAddTag}
                    title="为所选图片批量添加该 Tag"
                    className="flex items-center gap-0.5 rounded bg-indigo-600 px-2 py-1 text-[11px] text-white hover:bg-indigo-500"
                  >
                    <Plus className="h-3 w-3" /> 加
                  </button>
                  <button
                    onClick={() => batchRemoveTag()}
                    title="从所选图片中批量移除该错误 Tag（支持中文名或英文名）"
                    className="flex items-center gap-0.5 rounded bg-rose-600/80 px-2 py-1 text-[11px] text-white hover:bg-rose-500"
                  >
                    <X className="h-3 w-3" /> 删
                  </button>
                </div>
              </>
            )}
          </div>

          <div className="flex items-center gap-2">
            <select
              value={sortBy}
              onChange={(e) => {
                setSortBy(e.target.value);
                setPage(1);
              }}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-200"
            >
              {semanticQuery.trim() && <option value="score">语义相关度</option>}
              {clusterId !== null && <option value="cluster_sim">与本簇中心相似度（升序=离群优先）</option>}
              <option value="dup_group">按重复组相邻排列</option>
              <option value="mtime">修改时间（最新/最早）</option>
              <option value="waste_score">空间浪费分（大而水优先）</option>
              <option value="aesthetic_score">美观度（好看优先）</option>
              <option value="info_score">信息量分</option>
              <option value="file_size">文件体积（当前）</option>
              <option value="paired_video_size">配对原视频体积（大视频优先）</option>
              <option value="orig_file_size">压缩前体积（原始大小）</option>
              <option value="saved_bytes">压缩节省体积（省最多优先）</option>
              <option value="real_ext">按真实图片格式分组</option>
              <option value="width">宽度 X (像素)</option>
              <option value="height">高度 Y (像素)</option>
              <option value="aspect_ratio">长宽比 (X/Y)</option>
              <option value="dup_count">重复出现次数</option>
              <option value="nsfw_score">NSFW 指数</option>
              <option value="id">扫描顺序</option>
            </select>
            <button
              onClick={() => setSortDir((d) => (d === "desc" ? "asc" : "desc"))}
              className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-300 hover:bg-zinc-800"
            >
              {sortDir === "desc" ? "降序 ↓" : "升序 ↑"}
            </button>
          </div>
        </div>

        {error && <div className="bg-rose-500/15 px-4 py-2 text-xs text-rose-300">{error}</div>}
        {featureNotice && (
          <div className="flex items-center justify-between bg-emerald-500/15 px-4 py-1.5 text-xs text-emerald-200">
            <span>✓ {featureNotice}</span>
            <button onClick={() => setFeatureNotice("")} className="text-emerald-300 hover:text-white">
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Virtualized Grid Container */}
        <div
          ref={scrollParentRef}
          onScroll={(e) => {
            if (active) savedScrollTopRef.current = e.currentTarget.scrollTop;
          }}
          className="flex-1 overflow-y-auto p-3"
        >
          {loading && items.length === 0 ? (
            <div className="py-20 text-center text-sm text-zinc-500">正在加载图片...</div>
          ) : items.length === 0 ? (
            <div className="py-20 text-center text-sm text-zinc-500">当前筛选条件下没有匹配的图片</div>
          ) : (
            <div style={{ height: `${rowVirtualizer.getTotalSize()}px`, position: "relative", width: "100%" }}>
              {rowVirtualizer.getVirtualItems().map((vRow) => {
                const rowItems = rows[vRow.index] || [];
                return (
                  <div
                    key={vRow.key}
                    style={{
                      position: "absolute",
                      top: 0,
                      left: 0,
                      width: "100%",
                      transform: `translateY(${vRow.start}px)`,
                      display: "grid",
                      gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
                      gap: "12px",
                    }}
                  >
                    {rowItems.map((img, cIdx) => {
                      const flatIdx = vRow.index * cols + cIdx;
                      const isSel = selected.has(img.id);
                      const statusMeta = STATUS_LABELS[img.user_status] || STATUS_LABELS.unreviewed;
                      const ratingMeta = NSFW_RATING_LABELS[img.nsfw_rating];

                      return (
                        <div
                          key={img.id}
                          onClick={(e) => handleCardClick(e, flatIdx, img.id)}
                          onDoubleClick={() => {
                            setLightboxOverrideId(null);
                            setLightboxIdx(flatIdx);
                          }}
                          className={`group relative flex h-60 cursor-pointer flex-col overflow-hidden rounded-xl border bg-zinc-900 transition ${
                            isSel
                              ? "border-indigo-400 ring-2 ring-indigo-500/50"
                              : img.user_status === "keep"
                              ? "border-emerald-500/40"
                              : img.user_status === "trash"
                              ? "border-rose-500/40 opacity-65"
                              : "border-zinc-800 hover:border-zinc-600"
                          }`}
                        >
                          {/* Image Thumb */}
                          <div className="relative flex-1 overflow-hidden bg-zinc-950">
                            <img
                              src={thumbUrl(img.id)}
                              alt={img.filename}
                              loading="lazy"
                              className="h-full w-full object-cover transition duration-200 group-hover:scale-105"
                            />

                            {/* Top Badges */}
                            <div className="absolute left-1.5 top-1.5 flex flex-wrap gap-1">
                              {img.user_status !== "unreviewed" && (
                                <span className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${statusMeta.color}`}>
                                  {statusMeta.label}
                                </span>
                              )}
                              {isNsfwRating(img.nsfw_rating) && (
                                <span className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${ratingMeta?.color}`}>
                                  {ratingMeta?.label}
                                </span>
                              )}
                              {typeof img.cluster_sim === "number" && (
                                <span
                                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                                    img.cluster_sim < 0.7
                                      ? "bg-rose-600/90 text-white"
                                      : "bg-black/75 text-emerald-300"
                                  }`}
                                  title="与当前相似簇中心向量的余弦相似度（越低越可能是混入异类）"
                                >
                                  似 {(img.cluster_sim * 100).toFixed(0)}%
                                </span>
                              )}
                              {img.paired_video_path && (
                                <span
                                  className="rounded bg-cyan-600/90 px-1.5 py-0.5 font-mono text-[10px] font-medium text-white"
                                  title={`已关联原视频：${img.paired_video_path} (${formatBytes(img.paired_video_size || 0)})`}
                                >
                                  🎬 {formatBytes(img.paired_video_size || 0)}
                                </span>
                              )}
                              {img.compressed === 1 && (() => {
                                const origB = Number(img.orig_file_size || 0);
                                const savedB = origB > img.file_size ? origB - img.file_size : 0;
                                const pct = origB > 0 && savedB > 0 ? Math.round((savedB / origB) * 100) : 0;
                                return (
                                  <span
                                    className="rounded bg-sky-600/90 px-1.5 py-0.5 text-[10px] font-medium text-white"
                                    title={
                                      origB > 0
                                        ? `已压缩瘦身：原 ${formatBytes(origB)} → 现 ${formatBytes(img.file_size)}（省 ${formatBytes(savedB)} / -${pct}%）${img.compress_note ? ` · ${img.compress_note}` : ""}`
                                        : `已压缩瘦身${img.compress_note ? ` · ${img.compress_note}` : ""}`
                                    }
                                  >
                                    {pct > 0 ? `已瘦身 -${pct}%` : "已瘦身"}
                                  </span>
                                );
                              })()}
                              {img.dup_count > 1 && (
                                <button
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setDupGroupId(img.dup_group_id);
                                    setSortBy("file_size");
                                    setPage(1);
                                  }}
                                  title="点击查看该重复组的全部图片"
                                  className={`rounded px-1.5 py-0.5 text-[10px] font-medium text-white ${
                                    dupGroupId !== null || dupMode === "only_dup" || dupMode === "extra_dup"
                                      ? img.is_primary_in_dup
                                        ? "bg-emerald-600/90 hover:bg-emerald-500"
                                        : "bg-rose-600/90 hover:bg-rose-500"
                                      : "bg-amber-600/90 hover:bg-amber-500"
                                  }`}
                                >
                                  {dupGroupId !== null || dupMode === "only_dup" || dupMode === "extra_dup"
                                    ? img.is_primary_in_dup
                                      ? `#${img.dup_group_id} ★主图`
                                      : `#${img.dup_group_id} 副本`
                                    : `×${img.dup_count}`}
                                </button>
                              )}
                            </div>

                            {/* Quick Preview Trigger */}
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                setLightboxOverrideId(null);
                                setLightboxIdx(flatIdx);
                              }}
                              className="absolute right-1.5 top-1.5 rounded bg-black/70 px-2 py-0.5 text-[10px] text-zinc-200 opacity-0 transition hover:bg-indigo-600 group-hover:opacity-100"
                            >
                              详情
                            </button>

                            {/* Hover 1-Click NSFW Quick-Label Bar (zero-select instant correction) */}
                            <div
                              onClick={(e) => e.stopPropagation()}
                              className="absolute inset-x-1 bottom-1 flex items-center justify-center gap-1 rounded-md bg-black/75 p-0.5 opacity-0 backdrop-blur-sm transition group-hover:opacity-100"
                            >
                              {(
                                [
                                  ["general", "全", "bg-emerald-600 text-white", "hover:bg-emerald-600"],
                                  ["sensitive", "微", "bg-amber-600 text-white", "hover:bg-amber-600"],
                                  ["questionable", "R15", "bg-orange-600 text-white", "hover:bg-orange-600"],
                                  ["explicit", "R18", "bg-rose-600 text-white", "hover:bg-rose-600"],
                                ] as const
                              ).map(([rk, shortLbl, activeCls, hoverCls]) => {
                                const isCur = img.nsfw_rating === rk && !!img.nsfw_manual;
                                return (
                                  <button
                                    key={rk}
                                    type="button"
                                    title={`一键将该图 NSFW 尺度标为「${NSFW_RATING_LABELS[rk]?.label || rk}」并加入训练集`}
                                    onClick={() => batchManualNsfw(rk, [img.id])}
                                    className={`flex-1 rounded py-0.5 text-[9px] font-medium transition ${
                                      isCur ? activeCls : `bg-zinc-800/90 text-zinc-200 hover:text-white ${hoverCls}`
                                    }`}
                                  >
                                    {shortLbl}
                                  </button>
                                );
                              })}
                            </div>
                          </div>

                          {/* Card Footer Metrics */}
                          <div className="space-y-0.5 border-t border-zinc-800/80 bg-zinc-900/95 px-2 py-1.5 text-[10px]">
                            <div className="flex items-center justify-between gap-1 text-zinc-300">
                              <span className="truncate font-medium">
                                {CATEGORY_LABELS[img.primary_category] || img.primary_category}
                              </span>
                              <div className="flex shrink-0 items-center gap-1">
                                {img.real_ext && (() => {
                                  const extClean = img.real_ext.replace(/^\./, "").toUpperCase();
                                  const extShort = extClean === "JPEG" ? "JPG" : extClean === "TIFF" ? "TIF" : extClean;
                                  const dotI = img.filename.lastIndexOf(".");
                                  const fnExt = dotI >= 0 ? img.filename.slice(dotI + 1).toUpperCase() : "";
                                  const fnNorm = fnExt === "JPEG" ? "JPG" : fnExt === "TIFF" ? "TIF" : fnExt;
                                  const isMis = Boolean(fnNorm && extShort && fnNorm !== extShort);
                                  const fmtCls =
                                    extShort === "PNG" || extShort === "BMP" || extShort === "TIF"
                                      ? "bg-violet-500/20 text-violet-300"
                                      : extShort === "WEBP"
                                      ? "bg-emerald-500/20 text-emerald-300"
                                      : extShort === "GIF"
                                      ? "bg-amber-500/20 text-amber-300"
                                      : "bg-zinc-800 text-zinc-400";
                                  return (
                                    <span
                                      className={`rounded px-1 py-px font-mono text-[8px] font-semibold ${
                                        isMis ? "bg-rose-500/25 text-rose-200" : fmtCls
                                      }`}
                                      title={
                                        isMis
                                          ? `真实格式 ${img.real_ext}（文件名后缀为 .${fnExt.toLowerCase()}）`
                                          : `真实格式 ${img.real_ext}${img.is_animated ? " (动图)" : ""}`
                                      }
                                    >
                                      {extShort}
                                      {isMis ? "*" : ""}
                                    </span>
                                  );
                                })()}
                                <span className="font-mono text-[9px] text-zinc-400">
                                  {img.width}×{img.height}
                                </span>
                              </div>
                            </div>
                            <div className="flex items-center justify-between gap-1 text-[9px] text-zinc-500">
                              <span className="shrink-0 font-mono" title={`修改时间: ${formatMtime(img.mtime)}`}>
                                {formatMtimeShort(img.mtime)}
                              </span>
                              {img.compressed === 1 && (img.orig_file_size || 0) > 0 ? (
                                <span
                                  className="truncate font-mono"
                                  title={`压缩前 ${formatBytes(img.orig_file_size || 0)} → 当前 ${formatBytes(img.file_size)}`}
                                >
                                  <span className="text-zinc-500 line-through">{formatBytes(img.orig_file_size || 0)}</span>
                                  <span className="mx-0.5 text-zinc-600">→</span>
                                  <span className="text-sky-300">{formatBytes(img.file_size)}</span>
                                </span>
                              ) : (
                                <span className="font-mono text-zinc-400">{formatBytes(img.file_size)}</span>
                              )}
                            </div>
                            <div className="flex items-center justify-between text-zinc-400">
                              <span>信息 <b className="text-sky-300">{img.info_score.toFixed(0)}</b></span>
                              <span>美观 <b className="text-violet-300">{img.aesthetic_score.toFixed(0)}</b></span>
                              <span>浪费 <b className={img.waste_score >= 4 ? "text-rose-400" : "text-zinc-400"}>{img.waste_score.toFixed(1)}</b></span>
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Pagination Footer */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 bg-zinc-900/70 px-4 py-2 text-xs text-zinc-400">
          <span>快捷键: 单击多选 · Shift 区间选 · 双击看详情 · K 保留 · D 待删 · 1~4 标尺度 · Ctrl+A 全选</span>
          <div className="flex items-center gap-2">
            <label className="flex items-center gap-1.5 text-zinc-400">
              <span>每页</span>
              <select
                value={pageSize}
                onChange={(e) => handlePageSizeChange(Number(e.target.value))}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
              >
                {GALLERY_PAGE_SIZE_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt} 张
                  </option>
                ))}
              </select>
            </label>
            <button
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="flex items-center gap-1 rounded bg-zinc-800 px-2.5 py-1 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> 上一页
            </button>
            <span className="font-mono text-zinc-200">
              {page} / {totalPages}
            </span>
            <button
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="flex items-center gap-1 rounded bg-zinc-800 px-2.5 py-1 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
            >
              下一页 <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Lightbox Inspector */}
      <LightboxModal
        imageId={lightboxOverrideId ?? (lightboxIdx !== null && items[lightboxIdx] ? items[lightboxIdx].id : null)}
        onClose={() => {
          setLightboxIdx(null);
          setLightboxOverrideId(null);
        }}
        onPrev={
          lightboxOverrideId === null && lightboxIdx !== null && lightboxIdx > 0
            ? () => setLightboxIdx(lightboxIdx - 1)
            : undefined
        }
        onNext={
          lightboxOverrideId === null && lightboxIdx !== null && lightboxIdx < items.length - 1
            ? () => setLightboxIdx(lightboxIdx + 1)
            : undefined
        }
        onSelectImageId={(id) => {
          const foundIdx = items.findIndex((it) => it.id === id);
          if (foundIdx >= 0) {
            setLightboxOverrideId(null);
            setLightboxIdx(foundIdx);
          } else {
            setLightboxOverrideId(id);
          }
        }}
        onStatusChanged={(id, status) =>
          setItems((prev) => prev.map((it) => (it.id === id ? { ...it, user_status: status } : it)))
        }
        onNsfwChanged={(id, rating) =>
          setItems((prev) => prev.map((it) => (it.id === id ? { ...it, nsfw_rating: rating, nsfw_manual: true } : it)))
        }
        onCategoryChanged={(id, cat) =>
          setItems((prev) => prev.map((it) => (it.id === id ? { ...it, primary_category: cat, category_manual: true } : it)))
        }
        onTagsChanged={() => {
          if (includeTags.length > 0 || excludeTags.length > 0) fetchImages();
        }}
        onFeatureProjectsChanged={loadSampleProjects}
      />

      <NsfwTrainerModal
        open={nsfwTrainerOpen}
        onClose={() => setNsfwTrainerOpen(false)}
        onTrained={() => fetchImages()}
        onOpenImage={(id) => setLightboxOverrideId(id)}
      />

      <CategoryTrainerModal
        open={catTrainerOpen}
        initialClusterId={catTrainerClusterId}
        onClose={() => setCatTrainerOpen(false)}
        onTrained={() => fetchImages()}
        onOpenImage={(id) => setLightboxOverrideId(id)}
      />

      {/* Subset Append-Only Clustering Modal (Option B: Preserves all other clusters!) */}
      {subsetClusterModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          onClick={() => !scBusy && setSubsetClusterModal(null)}
        >
          <div
            className="w-full max-w-lg space-y-4 rounded-2xl border border-violet-500/40 bg-zinc-950 p-5 text-xs shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="flex items-center gap-1.5 text-sm font-bold text-white">
                  <Layers className="h-4 w-4 text-violet-400" />
                  筛选子集分组为相似簇（保留其余旧簇）
                </h3>
                <p className="mt-1 text-[11px] text-zinc-400">
                  范围：<span className="text-violet-200">{subsetClusterModal.summary}</span>（共{" "}
                  <b className="text-white">{subsetClusterModal.count.toLocaleString()}</b> 张）
                </p>
              </div>
              <button
                type="button"
                disabled={scBusy}
                onClick={() => setSubsetClusterModal(null)}
                className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="rounded-lg border border-violet-500/25 bg-violet-950/20 px-3 py-2 text-[11px] text-violet-200/90">
              ✓ 不会破坏库里其他图片原本分好的相似簇；仅为这批图片分配全新簇号，并在「相似簇」页自动聚焦展示本次生成的新簇（随时可切回全库视图）。
            </div>

            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="text-zinc-400">目标每簇约几张图（越小分得越细）</span>
                <input
                  type="number"
                  min={2}
                  max={500}
                  value={scTargetSize}
                  onChange={(e) => setScTargetSize(Math.max(2, Number(e.target.value) || 2))}
                  className="w-full rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-100"
                />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-400">相似子簇合并阈值 ({scMergeTh.toFixed(2)})</span>
                <input
                  type="range"
                  min={0.55}
                  max={0.96}
                  step={0.01}
                  value={scMergeTh}
                  onChange={(e) => setScMergeTh(Number(e.target.value))}
                  className="mt-2 w-full accent-violet-500"
                />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-400">DINOv2 外观/画风权重 ({Math.round(scDinoW * 100)}%)</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={scDinoW}
                  onChange={(e) => setScDinoW(Number(e.target.value))}
                  className="w-full accent-indigo-500"
                />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-400">尺寸/比例权重 ({Math.round(scSizeW * 100)}%)</span>
                <input
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.05}
                  value={scSizeW}
                  onChange={(e) => setScSizeW(Number(e.target.value))}
                  className="w-full accent-sky-500"
                />
              </label>
              <label className="space-y-1">
                <span className="text-zinc-400">修改时间权重 ({Math.round(scTimeW * 100)}%)</span>
                <input
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.05}
                  value={scTimeW}
                  onChange={(e) => setScTimeW(Number(e.target.value))}
                  className="w-full accent-amber-500"
                />
              </label>
              <label className="flex cursor-pointer items-center gap-2 self-end pb-1 text-zinc-300">
                <input
                  type="checkbox"
                  checked={scWithinCat}
                  onChange={(e) => setScWithinCat(e.target.checked)}
                  className="accent-violet-500"
                />
                <span>按图像大类内分别聚类</span>
              </label>
            </div>

            {scErr && <div className="rounded bg-rose-500/15 px-3 py-2 text-rose-300">{scErr}</div>}

            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                disabled={scBusy}
                onClick={() => setSubsetClusterModal(null)}
                className="rounded-lg bg-zinc-800 px-3.5 py-2 text-zinc-300 hover:bg-zinc-700 disabled:opacity-40"
              >
                取消
              </button>
              <button
                type="button"
                disabled={scBusy}
                onClick={runSubsetCluster}
                className="flex items-center gap-1.5 rounded-lg bg-violet-600 px-4 py-2 font-semibold text-white hover:bg-violet-500 disabled:opacity-40"
              >
                <Layers className="h-3.5 w-3.5" />
                {scBusy ? "正在分组计算相似簇..." : "立即分组并前往相似簇页"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
