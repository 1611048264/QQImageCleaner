import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  Layers,
  Copy,
  Check,
  Trash2,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  EyeOff,
  ArrowUpDown,
  RefreshCw,
} from "lucide-react";
import { apiFetch, thumbUrl } from "../api";
import { LightboxModal } from "../components/LightboxModal";
import { CATEGORY_LABELS, formatBytes, isNsfwRating } from "../types";

interface Props {
  active: boolean;
  privacyMode: boolean;
  onOpenClusterInGallery: (clusterId: number) => void;
  onOpenDupGroupInGallery: (dupGroupId: number) => void;
}

type ClusterMode = "clusters" | "duplicates";
type SortDir = "desc" | "asc";

const CLUSTERS_PAGE_SIZE_KEY = "qqvault_clusters_page_size";
const CLUSTERS_PREVIEW_LIMIT_KEY = "qqvault_clusters_preview_limit";
const DUPS_PREVIEW_LIMIT_KEY = "qqvault_dups_preview_limit";
const CLUSTERS_PREFS_KEY = "qqvault_clusters_sort_prefs_v1";
const CLUSTERS_VIEW_STATE_KEY = "qqvault_clusters_view_state_v1";

const CLUSTERS_PAGE_SIZE_OPTIONS = [18, 36, 60, 100, 200, 500] as const;
const CLUSTER_PREVIEW_OPTIONS = [6, 9, 12, 18] as const;
const DUP_PREVIEW_OPTIONS = [8, 12, 16, 24] as const;

const CLUSTER_SORT_OPTIONS = [
  { value: "count", label: "图片张数" },
  { value: "total_bytes", label: "占用空间" },
  { value: "unreviewed_count", label: "未审核数" },
  { value: "avg_waste", label: "空间浪费分" },
  { value: "avg_aesthetic", label: "平均美观度" },
  { value: "avg_info", label: "平均信息量" },
  { value: "keep_count", label: "已保留数" },
  { value: "trash_count", label: "待删数" },
  { value: "cluster_id", label: "簇编号" },
] as const;

const DUP_SORT_OPTIONS = [
  { value: "reclaimable_bytes", label: "可释放空间" },
  { value: "count", label: "重复张数" },
  { value: "total_bytes", label: "总占用空间" },
  { value: "unreviewed_count", label: "未审核数" },
  { value: "dup_group_id", label: "重复组编号" },
] as const;

interface SavedViewState {
  mode: ClusterMode;
  clusterPage: number;
  dupPage: number;
  category: string;
  clusterSortBy: string;
  clusterSortDir: SortDir;
  dupSortBy: string;
  dupSortDir: SortDir;
  clusterScrollTop: number;
  dupScrollTop: number;
  lastVisitedClusterId: number | null;
  lastVisitedDupGroupId: number | null;
}

function readNumPref<T extends readonly number[]>(key: string, allowed: T, fallback: T[number]): number {
  try {
    const saved = Number(localStorage.getItem(key));
    if (allowed.includes(saved)) return saved;
  } catch {
    // ignore storage errors
  }
  return fallback;
}

function readInitialViewState(): SavedViewState {
  let sortPrefs: Partial<SavedViewState> = {};
  try {
    const rawPrefs = localStorage.getItem(CLUSTERS_PREFS_KEY);
    if (rawPrefs) sortPrefs = JSON.parse(rawPrefs);
  } catch {
    // ignore
  }

  let sessionState: Partial<SavedViewState> = {};
  try {
    const rawSession = sessionStorage.getItem(CLUSTERS_VIEW_STATE_KEY);
    if (rawSession) sessionState = JSON.parse(rawSession);
  } catch {
    // ignore
  }

  const validClusterSort = (v: any) =>
    CLUSTER_SORT_OPTIONS.some((o) => o.value === v) ? String(v) : "count";
  const validDupSort = (v: any) =>
    DUP_SORT_OPTIONS.some((o) => o.value === v) ? String(v) : "reclaimable_bytes";
  const validDir = (v: any): SortDir => (v === "asc" ? "asc" : "desc");

  return {
    mode: sessionState.mode === "duplicates" ? "duplicates" : "clusters",
    clusterPage: Math.max(1, Number(sessionState.clusterPage) || 1),
    dupPage: Math.max(1, Number(sessionState.dupPage) || 1),
    category: typeof sessionState.category === "string" ? sessionState.category : "all",
    clusterSortBy: validClusterSort(sessionState.clusterSortBy ?? sortPrefs.clusterSortBy),
    clusterSortDir: validDir(sessionState.clusterSortDir ?? sortPrefs.clusterSortDir),
    dupSortBy: validDupSort(sessionState.dupSortBy ?? sortPrefs.dupSortBy),
    dupSortDir: validDir(sessionState.dupSortDir ?? sortPrefs.dupSortDir),
    clusterScrollTop: Math.max(0, Number(sessionState.clusterScrollTop) || 0),
    dupScrollTop: Math.max(0, Number(sessionState.dupScrollTop) || 0),
    lastVisitedClusterId:
      typeof sessionState.lastVisitedClusterId === "number" ? sessionState.lastVisitedClusterId : null,
    lastVisitedDupGroupId:
      typeof sessionState.lastVisitedDupGroupId === "number" ? sessionState.lastVisitedDupGroupId : null,
  };
}

export const ClustersPage: React.FC<Props> = ({
  active,
  privacyMode,
  onOpenClusterInGallery,
  onOpenDupGroupInGallery,
}) => {
  const initialStateRef = useRef<SavedViewState | null>(null);
  if (initialStateRef.current === null) {
    initialStateRef.current = readInitialViewState();
  }
  const init = initialStateRef.current;

  const [mode, setMode] = useState<ClusterMode>(init.mode);
  const [clusterPage, setClusterPage] = useState<number>(init.clusterPage);
  const [dupPage, setDupPage] = useState<number>(init.dupPage);
  const [category, setCategory] = useState<string>(init.category);
  const [clusterSortBy, setClusterSortBy] = useState<string>(init.clusterSortBy);
  const [clusterSortDir, setClusterSortDir] = useState<SortDir>(init.clusterSortDir);
  const [dupSortBy, setDupSortBy] = useState<string>(init.dupSortBy);
  const [dupSortDir, setDupSortDir] = useState<SortDir>(init.dupSortDir);

  const [pageSize, setPageSize] = useState<number>(() =>
    readNumPref(CLUSTERS_PAGE_SIZE_KEY, CLUSTERS_PAGE_SIZE_OPTIONS, 36)
  );
  const [clusterPreviewLimit, setClusterPreviewLimit] = useState<number>(() =>
    readNumPref(CLUSTERS_PREVIEW_LIMIT_KEY, CLUSTER_PREVIEW_OPTIONS, 9)
  );
  const [dupPreviewLimit, setDupPreviewLimit] = useState<number>(() =>
    readNumPref(DUPS_PREVIEW_LIMIT_KEY, DUP_PREVIEW_OPTIONS, 8)
  );

  const [lastVisitedClusterId, setLastVisitedClusterId] = useState<number | null>(init.lastVisitedClusterId);
  const [lastVisitedDupGroupId, setLastVisitedDupGroupId] = useState<number | null>(init.lastVisitedDupGroupId);

  const [data, setData] = useState<{ mode: ClusterMode; total: number; items: any[] }>({
    mode: init.mode,
    total: 0,
    items: [],
  });
  const [loading, setLoading] = useState<boolean>(false);
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [lightboxId, setLightboxId] = useState<number | null>(null);
  const [pageInput, setPageInput] = useState<string>("");

  const scrollRef = useRef<HTMLDivElement>(null);
  const scrollPosRef = useRef<{ clusters: number; duplicates: number }>({
    clusters: init.clusterScrollTop,
    duplicates: init.dupScrollTop,
  });
  const pendingScrollRestoreRef = useRef<number | null>(
    init.mode === "clusters" ? init.clusterScrollTop : init.dupScrollTop
  );
  const isRestoringScrollRef = useRef<boolean>(false);
  const scrollSaveTimerRef = useRef<number | null>(null);
  const prevActiveRef = useRef<boolean>(active);
  const reqIdRef = useRef<number>(0);
  const cardRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const page = mode === "clusters" ? clusterPage : dupPage;
  const setPage = useCallback(
    (updater: number | ((p: number) => number)) => {
      if (mode === "clusters") {
        setClusterPage((prev) => (typeof updater === "function" ? updater(prev) : updater));
      } else {
        setDupPage((prev) => (typeof updater === "function" ? updater(prev) : updater));
      }
    },
    [mode]
  );

  const sortBy = mode === "clusters" ? clusterSortBy : dupSortBy;
  const sortDir = mode === "clusters" ? clusterSortDir : dupSortDir;
  const previewLimit = mode === "clusters" ? clusterPreviewLimit : dupPreviewLimit;

  const persistViewState = useCallback(
    (override?: Partial<SavedViewState>) => {
      const payload: SavedViewState = {
        mode,
        clusterPage,
        dupPage,
        category,
        clusterSortBy,
        clusterSortDir,
        dupSortBy,
        dupSortDir,
        clusterScrollTop: scrollPosRef.current.clusters,
        dupScrollTop: scrollPosRef.current.duplicates,
        lastVisitedClusterId,
        lastVisitedDupGroupId,
        ...override,
      };
      try {
        sessionStorage.setItem(CLUSTERS_VIEW_STATE_KEY, JSON.stringify(payload));
        localStorage.setItem(
          CLUSTERS_PREFS_KEY,
          JSON.stringify({
            clusterSortBy: payload.clusterSortBy,
            clusterSortDir: payload.clusterSortDir,
            dupSortBy: payload.dupSortBy,
            dupSortDir: payload.dupSortDir,
          })
        );
      } catch {
        // ignore storage errors
      }
    },
    [
      mode,
      clusterPage,
      dupPage,
      category,
      clusterSortBy,
      clusterSortDir,
      dupSortBy,
      dupSortDir,
      lastVisitedClusterId,
      lastVisitedDupGroupId,
    ]
  );

  useEffect(() => {
    persistViewState();
  }, [persistViewState]);

  const applyScrollTop = useCallback((targetTop: number) => {
    const el = scrollRef.current;
    if (!el) return;
    isRestoringScrollRef.current = true;
    el.scrollTop = targetTop;
    requestAnimationFrame(() => {
      if (scrollRef.current) scrollRef.current.scrollTop = targetTop;
      requestAnimationFrame(() => {
        if (scrollRef.current) scrollRef.current.scrollTop = targetTop;
        isRestoringScrollRef.current = false;
      });
    });
  }, []);

  const handleScroll = useCallback(() => {
    if (!active || isRestoringScrollRef.current || !scrollRef.current) return;
    scrollPosRef.current[mode] = scrollRef.current.scrollTop;
    if (scrollSaveTimerRef.current !== null) {
      window.clearTimeout(scrollSaveTimerRef.current);
    }
    scrollSaveTimerRef.current = window.setTimeout(() => {
      persistViewState();
      scrollSaveTimerRef.current = null;
    }, 120);
  }, [active, mode, persistViewState]);

  useEffect(() => {
    return () => {
      if (scrollSaveTimerRef.current !== null) {
        window.clearTimeout(scrollSaveTimerRef.current);
      }
    };
  }, []);

  const resetCurrentScroll = useCallback(() => {
    scrollPosRef.current[mode] = 0;
    pendingScrollRestoreRef.current = 0;
    if (scrollRef.current) {
      scrollRef.current.scrollTop = 0;
    }
  }, [mode]);

  const load = useCallback(
    async (silent = false) => {
      const currentReqId = ++reqIdRef.current;
      const reqMode = mode;
      if (silent) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }
      try {
        const params = new URLSearchParams({
          page: String(page),
          page_size: String(pageSize),
          hide_nsfw: String(privacyMode),
          sort_by: sortBy,
          sort_dir: sortDir,
          preview_limit: String(previewLimit),
        });
        if (reqMode === "clusters" && category !== "all") {
          params.set("category", category);
        }
        const endpoint = reqMode === "clusters" ? "/api/clusters" : "/api/duplicates";
        const res = await apiFetch(`${endpoint}?${params.toString()}`);
        if (currentReqId !== reqIdRef.current) return;

        const total = Number(res.total || 0);
        const maxPage = Math.max(1, Math.ceil(total / pageSize));
        if (total > 0 && page > maxPage) {
          setPage(maxPage);
          return;
        }
        setData({ mode: reqMode, total, items: res.items || [] });
      } finally {
        if (currentReqId === reqIdRef.current) {
          setLoading(false);
          setRefreshing(false);
        }
      }
    },
    [mode, page, pageSize, privacyMode, sortBy, sortDir, previewLimit, category, setPage]
  );

  // Fetch when query parameters change (while visible)
  useEffect(() => {
    if (!active) return;
    const isSameModeData = data.mode === mode && data.items.length > 0;
    load(isSameModeData);
  }, [mode, page, pageSize, privacyMode, sortBy, sortDir, previewLimit, category]);

  // Restore exact scroll position & silently refresh counts when switching back to this tab
  useLayoutEffect(() => {
    const wasActive = prevActiveRef.current;
    prevActiveRef.current = active;
    if (wasActive && !active) {
      persistViewState();
    } else if (!wasActive && active) {
      applyScrollTop(scrollPosRef.current[mode]);
      load(true);
    }
  }, [active, mode, applyScrollTop, load, persistViewState]);

  // Restore saved scroll position after initial load / mode switch finishes rendering
  useEffect(() => {
    if (!active || loading || data.mode !== mode) return;
    if (pendingScrollRestoreRef.current !== null) {
      const target = pendingScrollRestoreRef.current;
      pendingScrollRestoreRef.current = null;
      applyScrollTop(target);
    }
  }, [active, loading, data, mode, applyScrollTop]);

  const handleModeSwitch = (nextMode: ClusterMode) => {
    if (nextMode === mode) return;
    if (scrollRef.current) {
      scrollPosRef.current[mode] = scrollRef.current.scrollTop;
    }
    pendingScrollRestoreRef.current = scrollPosRef.current[nextMode];
    setMode(nextMode);
    persistViewState({ mode: nextMode });
  };

  const handlePageSizeChange = (nextSize: number) => {
    setPageSize(nextSize);
    setPage(1);
    resetCurrentScroll();
    try {
      localStorage.setItem(CLUSTERS_PAGE_SIZE_KEY, String(nextSize));
    } catch {
      // ignore
    }
  };

  const handlePreviewLimitChange = (nextLimit: number) => {
    if (mode === "clusters") {
      setClusterPreviewLimit(nextLimit);
      try {
        localStorage.setItem(CLUSTERS_PREVIEW_LIMIT_KEY, String(nextLimit));
      } catch {
        // ignore
      }
    } else {
      setDupPreviewLimit(nextLimit);
      try {
        localStorage.setItem(DUPS_PREVIEW_LIMIT_KEY, String(nextLimit));
      } catch {
        // ignore
      }
    }
  };

  const handleSortByChange = (nextSort: string) => {
    if (mode === "clusters") setClusterSortBy(nextSort);
    else setDupSortBy(nextSort);
    setPage(1);
    resetCurrentScroll();
  };

  const handleToggleSortDir = () => {
    if (mode === "clusters") setClusterSortDir((d) => (d === "desc" ? "asc" : "desc"));
    else setDupSortDir((d) => (d === "desc" ? "asc" : "desc"));
    setPage(1);
    resetCurrentScroll();
  };

  const handleCategoryChange = (nextCategory: string) => {
    setCategory(nextCategory);
    setClusterPage(1);
    resetCurrentScroll();
  };

  const handlePageChange = (nextPage: number) => {
    const clamped = Math.max(1, Math.min(totalPages, nextPage));
    if (clamped === page) return;
    setPage(clamped);
    resetCurrentScroll();
  };

  const openClusterInGallery = (clusterId: number) => {
    if (scrollRef.current) {
      scrollPosRef.current.clusters = scrollRef.current.scrollTop;
    }
    setLastVisitedClusterId(clusterId);
    persistViewState({
      clusterScrollTop: scrollPosRef.current.clusters,
      lastVisitedClusterId: clusterId,
    });
    onOpenClusterInGallery(clusterId);
  };

  const openDupGroupInGallery = (dupGroupId: number) => {
    if (scrollRef.current) {
      scrollPosRef.current.duplicates = scrollRef.current.scrollTop;
    }
    setLastVisitedDupGroupId(dupGroupId);
    persistViewState({
      dupScrollTop: scrollPosRef.current.duplicates,
      lastVisitedDupGroupId: dupGroupId,
    });
    onOpenDupGroupInGallery(dupGroupId);
  };

  const markCluster = async (clusterId: number, status: string) => {
    await apiFetch("/api/images/batch-status-filter", {
      method: "POST",
      body: JSON.stringify({ cluster_id: clusterId, status }),
    });
    load(true);
  };

  const markDupTrash = async (dupGroupId: number) => {
    await apiFetch("/api/images/batch-status-filter", {
      method: "POST",
      body: JSON.stringify({ dup_group_id: dupGroupId, status: "trash", keep_primary_in_dup: true }),
    });
    load(true);
  };

  const totalPages = Math.max(1, Math.ceil((data.total || 0) / pageSize));
  const items = data.mode === mode ? data.items : [];
  const rangeStart = data.total > 0 ? (page - 1) * pageSize + 1 : 0;
  const rangeEnd = Math.min(data.total || 0, page * pageSize);

  const lastVisitedKey =
    mode === "clusters"
      ? lastVisitedClusterId !== null
        ? `cluster:${lastVisitedClusterId}`
        : null
      : lastVisitedDupGroupId !== null
      ? `dup:${lastVisitedDupGroupId}`
      : null;

  const hasLastVisitedOnPage =
    lastVisitedKey !== null &&
    items.some((g: any) =>
      mode === "clusters" ? g.cluster_id === lastVisitedClusterId : g.dup_group_id === lastVisitedDupGroupId
    );

  const jumpToLastVisitedCard = () => {
    if (!lastVisitedKey) return;
    const node = cardRefs.current[lastVisitedKey];
    if (node) {
      node.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  const clusterThumbGridCols = clusterPreviewLimit >= 12 ? "grid-cols-4" : "grid-cols-3";
  const clusterThumbHeight = clusterPreviewLimit >= 12 ? "h-16" : clusterPreviewLimit >= 9 ? "h-20" : "h-24";

  return (
    <div className="flex h-[calc(100vh-56px)] flex-col overflow-hidden">
      {/* Top Pinned Header & Sorting/Display Controls */}
      <div className="shrink-0 space-y-2.5 border-b border-zinc-800 bg-zinc-950/95 px-5 py-3">
        <div className="mx-auto flex w-full max-w-[1800px] flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div>
              <h1 className="text-lg font-bold text-white">相似簇批量清理 & 重复图治理</h1>
              <p className="text-[11px] text-zinc-400">
                相似表情包、连拍照片、同一游戏截图自动抱团——支持多维排序，切出查看明细后自动回到原位置
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {refreshing && (
              <span className="flex items-center gap-1 rounded bg-indigo-500/15 px-2 py-1 text-[11px] text-indigo-300">
                <RefreshCw className="h-3 w-3 animate-spin" /> 同步中
              </span>
            )}
            <div className="flex rounded-lg border border-zinc-800 bg-zinc-900 p-1 text-xs">
              <button
                onClick={() => handleModeSwitch("clusters")}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium ${
                  mode === "clusters" ? "bg-indigo-600 text-white" : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Layers className="h-3.5 w-3.5" /> 视觉相似簇
              </button>
              <button
                onClick={() => handleModeSwitch("duplicates")}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium ${
                  mode === "duplicates" ? "bg-indigo-600 text-white" : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Copy className="h-3.5 w-3.5" /> 精确 / 近似重复组
              </button>
            </div>
          </div>
        </div>

        {/* Sort, Filter & Density Bar */}
        <div className="mx-auto flex w-full max-w-[1800px] flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-zinc-400">
              共 <strong className="text-indigo-300">{(data.total || 0).toLocaleString()}</strong> 组
              {data.total > 0 && (
                <span className="ml-1.5 text-zinc-500">
                  （第 {rangeStart}-{rangeEnd} 组）
                </span>
              )}
            </span>

            {mode === "clusters" && (
              <select
                value={category}
                onChange={(e) => handleCategoryChange(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
                title="按图像大类筛选"
              >
                <option value="all">全部大类</option>
                {Object.entries(CATEGORY_LABELS).map(([k, lbl]) => (
                  <option key={k} value={k}>
                    {lbl}
                  </option>
                ))}
              </select>
            )}

            {hasLastVisitedOnPage && (
              <button
                onClick={jumpToLastVisitedCard}
                className="rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-1 text-[11px] text-indigo-200 hover:bg-indigo-500/25"
              >
                定位到上次查看 ({mode === "clusters" ? `簇 #${lastVisitedClusterId}` : `组 #${lastVisitedDupGroupId}`})
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Sort Selector */}
            <label className="flex items-center gap-1.5 text-zinc-400">
              <ArrowUpDown className="h-3.5 w-3.5 text-indigo-400" />
              <span>排序</span>
              <select
                value={sortBy}
                onChange={(e) => handleSortByChange(e.target.value)}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
              >
                {(mode === "clusters" ? CLUSTER_SORT_OPTIONS : DUP_SORT_OPTIONS).map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <button
              onClick={handleToggleSortDir}
              className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-200 hover:bg-zinc-800"
            >
              {sortDir === "desc" ? "降序 ↓" : "升序 ↑"}
            </button>

            {/* Preview Count Per Card */}
            <label className="flex items-center gap-1.5 text-zinc-400">
              <span>每组预览</span>
              <select
                value={previewLimit}
                onChange={(e) => handlePreviewLimitChange(Number(e.target.value))}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
              >
                {(mode === "clusters" ? CLUSTER_PREVIEW_OPTIONS : DUP_PREVIEW_OPTIONS).map((opt) => (
                  <option key={opt} value={opt}>
                    {opt} 张
                  </option>
                ))}
              </select>
            </label>

            {/* Page Size */}
            <label className="flex items-center gap-1.5 text-zinc-400">
              <span>每页</span>
              <select
                value={pageSize}
                onChange={(e) => handlePageSizeChange(Number(e.target.value))}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
              >
                {CLUSTERS_PAGE_SIZE_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt} 组
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>
      </div>

      {/* Scrollable Grid Body */}
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto px-5 py-4"
      >
        <div className="mx-auto w-full max-w-[1800px]">
          {loading && items.length === 0 ? (
            <div className="py-16 text-center text-sm text-zinc-500">正在加载分组...</div>
          ) : items.length === 0 ? (
            <div className="rounded-xl border border-dashed border-zinc-800 p-12 text-center text-sm text-zinc-500">
              {mode === "clusters"
                ? "暂无聚类结果，请先在「扫描 · AI · 模型」完成特征提取并点击「执行相似聚类」"
                : "当前未发现重复图片组"}
            </div>
          ) : mode === "clusters" ? (
            <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4">
              {items.map((g: any) => {
                const isLastVisited = g.cluster_id === lastVisitedClusterId;
                const key = `cluster:${g.cluster_id}`;
                const previewIds: number[] = g.preview_ids || [];
                return (
                  <div
                    key={g.cluster_id}
                    ref={(el) => {
                      cardRefs.current[key] = el;
                    }}
                    className={`flex flex-col rounded-xl border bg-zinc-900/70 p-3 transition ${
                      isLastVisited
                        ? "border-indigo-500 ring-2 ring-indigo-500/40"
                        : "border-zinc-800 hover:border-zinc-700"
                    }`}
                  >
                    <div className="mb-2 flex items-center justify-between gap-2 text-xs">
                      <div className="flex min-w-0 items-center gap-1.5">
                        <span className="truncate font-semibold text-zinc-100">
                          簇 #{g.cluster_id} · {CATEGORY_LABELS[g.sample_category] || g.sample_category}
                        </span>
                        {isLastVisited && (
                          <span className="shrink-0 rounded bg-indigo-500/25 px-1.5 py-0.5 text-[10px] font-medium text-indigo-200">
                            上次查看
                          </span>
                        )}
                      </div>
                      <span className="shrink-0 text-zinc-400">
                        {g.count} 张 · {formatBytes(g.total_bytes)}
                      </span>
                    </div>

                    <div className={`grid ${clusterThumbGridCols} gap-1.5`}>
                      {previewIds.map((pid: number) => (
                        <button
                          key={pid}
                          type="button"
                          onClick={() => setLightboxId(pid)}
                          title="点击放大查看详情"
                          className={`group relative ${clusterThumbHeight} w-full overflow-hidden rounded-lg border border-zinc-800/80 bg-zinc-950 hover:border-indigo-500`}
                        >
                          <img
                            src={thumbUrl(pid)}
                            className="h-full w-full object-cover transition duration-150 group-hover:scale-105"
                            loading="lazy"
                          />
                        </button>
                      ))}
                    </div>

                    <div className="mt-2 flex flex-wrap items-center justify-between gap-1 text-[11px] text-zinc-400">
                      <span>
                        信息 {g.avg_info} · 美观 {g.avg_aesthetic} · 浪费 {g.avg_waste ?? 0}
                      </span>
                      <span>
                        未审 <b className="text-zinc-200">{g.unreviewed_count ?? 0}</b> · 留{" "}
                        <b className="text-emerald-400">{g.keep_count}</b> / 删{" "}
                        <b className="text-rose-400">{g.trash_count}</b>
                      </span>
                    </div>

                    <div className="mt-2.5 flex gap-1.5 text-xs">
                      <button
                        onClick={() => openClusterInGallery(g.cluster_id)}
                        className="flex flex-1 items-center justify-center gap-1 rounded-lg bg-zinc-800 py-1.5 text-zinc-200 hover:bg-zinc-700"
                      >
                        查看明细{g.count > previewIds.length ? ` (${g.count} 张)` : ""}
                        <ArrowRight className="h-3.5 w-3.5" />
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
                );
              })}
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3.5 xl:grid-cols-2 2xl:grid-cols-3">
              {items.map((g: any) => {
                const isLastVisited = g.dup_group_id === lastVisitedDupGroupId;
                const key = `dup:${g.dup_group_id}`;
                return (
                  <div
                    key={g.dup_group_id}
                    ref={(el) => {
                      cardRefs.current[key] = el;
                    }}
                    className={`rounded-xl border bg-zinc-900/70 p-3 transition ${
                      isLastVisited
                        ? "border-indigo-500 ring-2 ring-indigo-500/40"
                        : "border-zinc-800 hover:border-zinc-700"
                    }`}
                  >
                    <div className="mb-2 flex items-center justify-between gap-2 text-xs">
                      <div className="flex items-center gap-1.5">
                        <span className="font-semibold text-zinc-100">
                          重复组 #{g.dup_group_id}（{g.count} 张）
                        </span>
                        {isLastVisited && (
                          <span className="rounded bg-indigo-500/25 px-1.5 py-0.5 text-[10px] font-medium text-indigo-200">
                            上次查看
                          </span>
                        )}
                      </div>
                      <span className="text-amber-300">
                        可释放 {formatBytes(g.reclaimable_bytes)}
                        {typeof g.unreviewed_count === "number" ? ` · 未审 ${g.unreviewed_count}` : ""}
                      </span>
                    </div>
                    <div className="grid grid-cols-4 gap-1.5">
                      {(g.members || []).map((m: any) => {
                        const blur = privacyMode && isNsfwRating(m.nsfw_rating);
                        return (
                          <div
                            key={m.id}
                            onClick={() => setLightboxId(m.id)}
                            className="cursor-pointer overflow-hidden rounded-lg border border-zinc-800 bg-zinc-950 transition hover:border-indigo-500"
                            title="点击放大查看详情"
                          >
                            <div className="relative h-20 w-full">
                              <img
                                src={thumbUrl(m.id)}
                                className={`h-full w-full object-cover ${blur ? "blur-xl brightness-50" : ""}`}
                                loading="lazy"
                              />
                              {blur && (
                                <EyeOff className="absolute left-1/2 top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 text-rose-300" />
                              )}
                            </div>
                            <div className="p-1 text-[10px]">
                              <div className={m.is_primary_in_dup ? "font-semibold text-emerald-400" : "text-rose-400"}>
                                {m.is_primary_in_dup ? "★ 保留主图" : "重复副本"}
                              </div>
                              <div className="truncate text-zinc-400">
                                {m.width}×{m.height} · {formatBytes(m.file_size)}
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                    <div className="mt-3 flex gap-2">
                      <button
                        onClick={() => openDupGroupInGallery(g.dup_group_id)}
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
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Bottom Pinned Pagination Bar */}
      <div className="shrink-0 border-t border-zinc-800 bg-zinc-900/80 px-5 py-2 text-xs text-zinc-400">
        <div className="mx-auto flex w-full max-w-[1800px] flex-wrap items-center justify-between gap-2">
          <span>
            点击预览图可放大 · 点击「查看明细」切入图库后，返回本页将自动恢复原页码与滚动位置
          </span>

          <div className="flex flex-wrap items-center gap-2">
            <button
              disabled={page <= 1}
              onClick={() => handlePageChange(page - 1)}
              className="flex items-center gap-1 rounded bg-zinc-800 px-2.5 py-1 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> 上一页
            </button>
            <span className="font-mono text-zinc-200">
              第 {page} / {totalPages} 页
            </span>
            <button
              disabled={page >= totalPages}
              onClick={() => handlePageChange(page + 1)}
              className="flex items-center gap-1 rounded bg-zinc-800 px-2.5 py-1 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
            >
              下一页 <ChevronRight className="h-3.5 w-3.5" />
            </button>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                const n = Number(pageInput);
                if (Number.isFinite(n) && n >= 1) {
                  handlePageChange(Math.floor(n));
                  setPageInput("");
                }
              }}
              className="flex items-center gap-1"
            >
              <input
                type="number"
                min={1}
                max={totalPages}
                value={pageInput}
                onChange={(e) => setPageInput(e.target.value)}
                placeholder="跳页"
                className="w-16 rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
              />
              <button
                type="submit"
                className="rounded bg-zinc-800 px-2 py-1 text-zinc-200 hover:bg-zinc-700"
              >
                跳转
              </button>
            </form>
          </div>
        </div>
      </div>

      <LightboxModal
        imageId={lightboxId}
        onClose={() => setLightboxId(null)}
        onSelectImageId={(id) => setLightboxId(id)}
        onStatusChanged={() => load(true)}
      />
    </div>
  );
};
