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
  Brain,
  Tag,
  ArrowRight,
} from "lucide-react";
import { apiFetch, sampleItemImgUrl, thumbUrl } from "../api";
import { LightboxModal } from "../components/LightboxModal";
import { formatBytes, isNsfwRating, SampleItem, SampleProject, STATUS_LABELS } from "../types";

interface Props {
  active?: boolean;
  privacyMode: boolean;
  onJumpGalleryWithTag?: (tagName: string) => void;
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
      x2 - x1 < 0.04 || y2 - y1 < 0.04
        ? [0, 0, 1, 1]
        : [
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
        className="relative h-36 w-full cursor-crosshair select-none overflow-hidden rounded-lg bg-zinc-950"
        title="按住鼠标左键拖拽框选图片里的目标物体（单击重置为全图）"
      >
        <img src={sampleItemImgUrl(item.id)} draggable={false} className="h-full w-full object-contain" />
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
          <Scissors className="h-3 w-3 text-indigo-400" /> 自动抠图
        </label>
        <button onClick={onDelete} className="text-zinc-500 hover:text-rose-400" title="删除样本">
          <Trash2 className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
};

const SAMPLE_PAGE_SIZE_KEY = "qqvault_sample_page_size";
const SAMPLE_PREFS_KEY = "qqvault_sample_prefs_v1";
const SAMPLE_PAGE_SIZE_OPTIONS = [60, 120, 180, 400, 1000] as const;

type QueueMode = "top" | "uncertain" | "labeled";

function readSamplePrefs(): Record<string, any> {
  try {
    const raw = localStorage.getItem(SAMPLE_PREFS_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

export const SampleLabPage: React.FC<Props> = ({ active = true, privacyMode, onJumpGalleryWithTag }) => {
  const initPrefs = useRef<Record<string, any>>(readSamplePrefs()).current;
  const prevActiveRef = useRef<boolean>(active);
  const [projects, setProjects] = useState<SampleProject[]>([]);
  const [activeId, setActiveId] = useState<number | null>(null);
  const [newName, setNewName] = useState("");
  const [textQuery, setTextQuery] = useState("");
  const [regC, setRegC] = useState<number>(() => (typeof initPrefs.regC === "number" ? initPrefs.regC : 0.5));
  const [useGeometry, setUseGeometry] = useState<boolean>(() => Boolean(initPrefs.useGeometry));
  const [geomWeight, setGeomWeight] = useState<number>(() => (typeof initPrefs.geomWeight === "number" ? initPrefs.geomWeight : 0.3));
  const [useMtime, setUseMtime] = useState<boolean>(() => Boolean(initPrefs.useMtime));
  const [timeWeight, setTimeWeight] = useState<number>(() => (typeof initPrefs.timeWeight === "number" ? initPrefs.timeWeight : 0.25));
  const [queueMode, setQueueMode] = useState<QueueMode>(() =>
    initPrefs.queueMode === "uncertain" || initPrefs.queueMode === "labeled" ? initPrefs.queueMode : "top"
  );

  const [results, setResults] = useState<any[]>([]);
  const [searchMeta, setSearchMeta] = useState<any>(null);
  const [searching, setSearching] = useState(false);
  const [applyingAll, setApplyingAll] = useState(false);
  const [lastAppliedTag, setLastAppliedTag] = useState<string>("");
  const [lastApplySummary, setLastApplySummary] = useState<string>("");
  const [error, setError] = useState("");
  const [minScore, setMinScore] = useState<number>(() => (typeof initPrefs.minScore === "number" ? initPrefs.minScore : 0.65));
  const [applyWithTag, setApplyWithTag] = useState<boolean>(() =>
    typeof initPrefs.applyWithTag === "boolean" ? initPrefs.applyWithTag : true
  );
  const [lightboxId, setLightboxId] = useState<number | null>(null);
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
    if (activeId === null && list.length > 0) {
      let preferred: number | null = null;
      try {
        const saved = Number(sessionStorage.getItem("qqvault_active_feature_proj"));
        if (saved && list.some((p) => p.id === saved)) preferred = saved;
      } catch {
        // ignore
      }
      setActiveId(preferred ?? list[0].id);
    }
  };

  useEffect(() => {
    if (activeId !== null) {
      try {
        sessionStorage.setItem("qqvault_active_feature_proj", String(activeId));
      } catch {
        // ignore
      }
    }
  }, [activeId]);

  useEffect(() => {
    try {
      localStorage.setItem(
        SAMPLE_PREFS_KEY,
        JSON.stringify({ regC, useGeometry, geomWeight, useMtime, timeWeight, queueMode, minScore, applyWithTag })
      );
    } catch {
      // ignore
    }
  }, [regC, useGeometry, geomWeight, useMtime, timeWeight, queueMode, minScore, applyWithTag]);

  useEffect(() => {
    loadProjects();
  }, []);

  // Silently sync project label counts when returning from Gallery/Lightbox without clearing search results
  useEffect(() => {
    if (active && !prevActiveRef.current) {
      loadProjects().catch(() => {});
    }
    prevActiveRef.current = active;
  }, [active]);

  const activeProject = projects.find((p) => p.id === activeId) || null;
  const canTrainFull = !!activeProject && activeProject.pos_count >= 2 && activeProject.neg_count >= 2;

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
      setSearchMeta(null);
      setLastAppliedTag("");
      setLastApplySummary("");
    } catch (e: any) {
      alert(e.message);
    }
  };

  const deleteProject = async (id: number) => {
    if (!window.confirm("确定删除该特征识别任务吗？")) return;
    await apiFetch(`/api/samples/projects/${id}`, { method: "DELETE" });
    setActiveId(null);
    setResults([]);
    setSearchMeta(null);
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

  const runSearch = async (opts?: {
    useActiveLearning?: boolean;
    textPrompt?: string;
    queue?: QueueMode;
    fullScan?: boolean;
  }) => {
    if (!activeProject) return;
    const qMode = opts?.queue ?? queueMode;
    setQueueMode(qMode);
    setSearching(true);
    setError("");
    setLastApplySummary("");
    try {
      const res = await apiFetch(`/api/samples/projects/${activeProject.id}/search`, {
        method: "POST",
        body: JSON.stringify({
          top_k: Math.max(600, pageSize),
          use_active_learning: opts?.useActiveLearning ?? true,
          text_query: opts?.textPrompt ?? "",
          queue_mode: qMode,
          reg_c: regC,
          use_geometry: useGeometry,
          geom_weight: geomWeight,
          use_mtime: useMtime,
          time_weight: timeWeight,
          full_library_scan: opts?.fullScan ?? true,
        }),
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

  const setSingleStatus = async (imageId: number, status: "keep" | "trash" | "unreviewed") => {
    await apiFetch("/api/images/batch-status", {
      method: "POST",
      body: JSON.stringify({ image_ids: [imageId], status }),
    });
    setResults((prev) => prev.map((r) => (r.id === imageId ? { ...r, user_status: status } : r)));
  };

  const applyVisibleHits = async (targetStatus: "keep" | "trash" | "none") => {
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
        : "仅打标签";
    const tagHint = applyWithTag || targetStatus === "none" ? `并打上标签 #${activeProject.name}` : "（不打标签）";
    if (
      !window.confirm(
        `将对当前召回列表中分数 ≥ ${(minScore * 100).toFixed(0)}% 的 ${matchedIds.length} 张图执行：${actionLabel}${tagHint}，确认？`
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
    if (res.tag_name) setLastAppliedTag(res.tag_name);
    setLastApplySummary(
      `当前列表操作完成：${res.tagged ? `已打标 ${res.tagged} 张` : "未打标签"}${
        targetStatus === "keep"
          ? `，保留 ${res.kept} 张`
          : targetStatus === "trash"
          ? `，丢弃/待删 ${res.trashed} 张`
          : ""
      }`
    );
  };

  const applyFullLibrary = async (targetStatus: "keep" | "trash" | "none") => {
    if (!activeProject) return;
    const actionLabel =
      targetStatus === "keep"
        ? "全库标记为【保留】"
        : targetStatus === "trash"
        ? "全库标记为【待删/丢弃】"
        : "全库仅打标签（不改审核状态）";
    const tagHint = applyWithTag || targetStatus === "none" ? `并打上标签 #${activeProject.name}` : "（不打标签）";
    if (
      !window.confirm(
        `将用专属特征模型扫描【整个图库】，对预测概率 ≥ ${(minScore * 100).toFixed(0)}% 的所有命中图片执行：${actionLabel}${tagHint}（已标 👎 负样本自动排除）。确认？`
      )
    ) {
      return;
    }
    setApplyingAll(true);
    setError("");
    try {
      const res = await apiFetch(`/api/samples/projects/${activeProject.id}/apply-all`, {
        method: "POST",
        body: JSON.stringify({
          min_score: minScore,
          target_status: targetStatus,
          add_tag: targetStatus === "none" ? true : applyWithTag,
          reg_c: regC,
          use_geometry: useGeometry,
          geom_weight: geomWeight,
          use_mtime: useMtime,
          time_weight: timeWeight,
          include_labeled_pos: true,
          exclude_labeled_neg: true,
        }),
      });
      if (res.tag_name) setLastAppliedTag(res.tag_name);
      setLastApplySummary(
        `全库扫描 ${res.scanned.toLocaleString()} 张完成 (${res.elapsed_sec}s)：共命中 ${res.matched.toLocaleString()} 张${
          res.tagged ? `，已打标 ${res.tagged.toLocaleString()} 张` : ""
        }${
          targetStatus === "keep"
            ? `，标记保留 ${res.kept.toLocaleString()} 张`
            : targetStatus === "trash"
            ? `，标记待删 ${res.trashed.toLocaleString()} 张`
            : ""
        }`
      );
      if (targetStatus === "keep" || targetStatus === "trash") {
        setResults((prev) =>
          prev.map((r) => (r.match_score >= minScore && r.sample_label !== -1 ? { ...r, user_status: targetStatus } : r))
        );
      }
    } catch (e: any) {
      setError(e.message);
    } finally {
      setApplyingAll(false);
    }
  };

  // In "uncertain" or "labeled" queue modes, show all fetched items without hiding them behind minScore
  const filteredResults =
    queueMode === "top" ? results.filter((r) => r.match_score >= minScore) : results;
  const totalPages = Math.max(1, Math.ceil(filteredResults.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pagedResults = filteredResults.slice((safePage - 1) * pageSize, safePage * pageSize);

  const thCounts = searchMeta?.threshold_counts;
  const cvAcc = searchMeta?.classifier_meta?.cv_accuracy;
  const trainAcc = searchMeta?.classifier_meta?.train_accuracy;

  return (
    <div className="mx-auto max-w-7xl space-y-5 p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <Crosshair className="h-5 w-5 text-emerald-400" /> 自定义特征手动打标训练 & 样本精筛实验室
          </h1>
          <p className="mt-1 text-xs text-zinc-400">
            支持 3 种起步方式：①文字描述初筛 ②在「多维图库 / 大图页」直接选图加正负样本 ③上传参考图框选 → 标 ≥2 正/负样本即可 2 秒训练专属特征模型扫描全库
          </p>
        </div>
        <div className="flex gap-2">
          <input
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && createProject()}
            placeholder="新建特征目标（如：猫耳 / 某角色 / 含水印）"
            className="w-64 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
          />
          <button
            onClick={createProject}
            className="flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
          >
            <Plus className="h-4 w-4" /> 新建特征任务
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
              setLastAppliedTag("");
              setLastApplySummary("");
              setPage(1);
            }}
            className={`flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-1.5 text-xs ${
              p.id === activeId
                ? "border-indigo-500 bg-indigo-600/20 text-indigo-200"
                : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
            }`}
          >
            <span className="font-medium">{p.name}</span>
            <span className="text-[10px] text-zinc-400">
              (+{p.pos_count}/-{p.neg_count} 标 · {p.items.length} 样本图)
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
          请在右上角新建一个特征识别目标（例如：特定角色、某件服饰、某款游戏界面、带二维码/水印的图片、某种画风）
        </div>
      ) : (
        <div className="space-y-4">
          {/* Step 1: Three Entry Paths + Full-Library Classifier Trigger */}
          <div className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
            {/* Primary Full-Library Training Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-indigo-500/35 bg-indigo-950/20 p-3">
              <div className="space-y-0.5 text-xs">
                <div className="flex flex-wrap items-center gap-2 font-semibold text-indigo-200">
                  <Brain className="h-4 w-4 text-indigo-400" />
                  <span>专属特征分类器训练集：</span>
                  <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-emerald-300">
                    👍 正样本 {activeProject.pos_count} 张
                  </span>
                  <span className="rounded bg-rose-500/20 px-2 py-0.5 text-rose-300">
                    👎 负样本 {activeProject.neg_count} 张
                  </span>
                </div>
                <p className="text-[11px] text-zinc-400">
                  {canTrainFull
                    ? "已满足训练条件！点击右侧按钮 2 秒训练专属模型并扫描全库（无 4000 张召回上限）；也可在图库/大图页随时追加正负样本。"
                    : "还需至少 2 张 👍 正样本和 2 张 👎 负样本：可用下方「文字初筛」「上传样本图」或直接在「多维筛选图库」选图加入！"}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs">
                <label className="flex items-center gap-1 text-[11px] text-zinc-400">
                  <span>拟合 C</span>
                  <select
                    value={regC}
                    onChange={(e) => setRegC(Number(e.target.value))}
                    className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-1 text-[11px] text-zinc-200"
                  >
                    <option value={0.2}>0.2 (平滑)</option>
                    <option value={0.5}>0.5 (推荐)</option>
                    <option value={1.0}>1.0 (标准)</option>
                    <option value={2.0}>2.0 (紧贴)</option>
                  </select>
                </label>

                <label
                  className="flex cursor-pointer items-center gap-1 text-[11px] text-zinc-300"
                  title="开启后将图片宽 X / 高 Y / 长宽比一并纳入训练，适合专门筛选手机长截图、特定分辨率游戏图或 16:9 横屏壁纸"
                >
                  <input
                    type="checkbox"
                    checked={useGeometry}
                    onChange={(e) => setUseGeometry(e.target.checked)}
                    className="accent-sky-500"
                  />
                  <span>融合尺寸(X/Y)</span>
                </label>
                {useGeometry && (
                  <select
                    value={geomWeight}
                    onChange={(e) => setGeomWeight(Number(e.target.value))}
                    title="尺寸/比例几何特征权重"
                    className="rounded border border-sky-500/40 bg-zinc-950 px-1.5 py-1 text-[11px] text-sky-200"
                  >
                    <option value={0.15}>15% 轻</option>
                    <option value={0.3}>30% 中</option>
                    <option value={0.6}>60% 强</option>
                  </select>
                )}

                <label
                  className="flex cursor-pointer items-center gap-1 text-[11px] text-zinc-300"
                  title="开启后将文件修改时间（mtime）一并纳入训练，适合筛选集中在某一时期的图片批次"
                >
                  <input
                    type="checkbox"
                    checked={useMtime}
                    onChange={(e) => setUseMtime(e.target.checked)}
                    className="accent-amber-500"
                  />
                  <span>融合修改时间</span>
                </label>
                {useMtime && (
                  <select
                    value={timeWeight}
                    onChange={(e) => setTimeWeight(Number(e.target.value))}
                    title="修改时间特征权重"
                    className="rounded border border-amber-500/40 bg-zinc-950 px-1.5 py-1 text-[11px] text-amber-200"
                  >
                    <option value={0.15}>15% 轻</option>
                    <option value={0.25}>25% 中</option>
                    <option value={0.5}>50% 强</option>
                  </select>
                )}

                <button
                  disabled={searching || !canTrainFull}
                  onClick={() => runSearch({ useActiveLearning: true, queue: "top", fullScan: true })}
                  className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-indigo-600 to-emerald-600 px-4 py-1.5 font-semibold text-white hover:from-indigo-500 hover:to-emerald-500 disabled:opacity-40"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  {searching ? "正在训练并扫描全库..." : "训练专属特征模型并扫描全库"}
                </button>

                {activeProject.pos_count + activeProject.neg_count > 0 && (
                  <button
                    disabled={searching}
                    onClick={() => runSearch({ queue: "labeled" })}
                    className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-zinc-200 hover:bg-zinc-800"
                  >
                    查看已标样本
                  </button>
                )}
              </div>
            </div>

            {/* Entry Path A: Text Cold-Start (Zero Upload Needed!) */}
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="shrink-0 font-medium text-zinc-300">方式 A · 文字初筛（免传图）：</span>
              <input
                value={textQuery}
                onChange={(e) => setTextQuery(e.target.value)}
                onKeyDown={(e) =>
                  e.key === "Enter" &&
                  textQuery.trim() &&
                  runSearch({ useActiveLearning: false, textPrompt: textQuery.trim(), queue: "top", fullScan: false })
                }
                placeholder="输入中/英文特征描述（如：anime girl with cat ears / 微信转账截图 / 带水印）..."
                className="min-w-64 flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              />
              <button
                disabled={searching || !textQuery.trim()}
                onClick={() =>
                  runSearch({ useActiveLearning: false, textPrompt: textQuery.trim(), queue: "top", fullScan: false })
                }
                className="flex items-center gap-1 rounded-lg bg-zinc-800 px-3 py-1.5 font-medium text-zinc-100 hover:bg-zinc-700 disabled:opacity-40"
              >
                <Search className="h-3.5 w-3.5" /> 文字初筛找候选
              </button>
            </div>

            {/* Entry Path B: Reference Sample Upload & Crop (Optional) */}
            <div className="border-t border-zinc-800 pt-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs text-zinc-300">
                  <span className="font-medium">方式 B · 上传参考样本并拖拽框选局部物体（可选）：</span>
                  <span className="ml-1 text-[11px] text-zinc-400">
                    适合搜图内特定小物体/特定角色，支持 1+4 局部切片召回
                  </span>
                </div>
                <div className="flex gap-2">
                  <label className="flex cursor-pointer items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700">
                    <Upload className="h-3.5 w-3.5" /> 上传样本图 (可多选)
                    <input type="file" multiple accept="image/*" className="hidden" onChange={(e) => uploadSamples(e.target.files)} />
                  </label>
                  {activeProject.items.length > 0 && (
                    <button
                      disabled={searching}
                      onClick={() => runSearch({ useActiveLearning: false, queue: "top", fullScan: false })}
                      className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
                    >
                      <Search className="h-3.5 w-3.5" /> 仅用样本图 1+4 局部召回
                    </button>
                  )}
                </div>
              </div>

              {activeProject.items.length > 0 && (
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
          </div>

          {error && <div className="rounded-lg bg-rose-500/15 px-4 py-2 text-xs text-rose-300">{error}</div>}

          {lastApplySummary && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/35 bg-emerald-950/30 px-4 py-2.5 text-xs text-emerald-200">
              <span>✓ {lastApplySummary}</span>
              {lastAppliedTag && onJumpGalleryWithTag && (
                <button
                  onClick={() => onJumpGalleryWithTag(lastAppliedTag)}
                  className="flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1 font-medium text-white hover:bg-indigo-500"
                >
                  去多维图库查看全部命中图 <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          )}

          {/* Step 2 & 3: Active Learning Queues, Results & Full-Library Apply */}
          {results.length > 0 && (
            <div className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
              {/* Active-Learning Queue Tabs + Diagnostics */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-2.5 text-xs">
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    disabled={searching || !canTrainFull}
                    onClick={() => runSearch({ useActiveLearning: true, queue: "top", fullScan: true })}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                      queueMode === "top" ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                    } disabled:opacity-40`}
                  >
                    高分命中结果（纠误报）
                  </button>
                  <button
                    disabled={searching || !canTrainFull}
                    onClick={() => runSearch({ useActiveLearning: true, queue: "uncertain", fullScan: true })}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                      queueMode === "uncertain" ? "bg-amber-600 text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                    } disabled:opacity-40`}
                    title="展示模型最拿不准（预测概率在 50% 附近）的未标图片，标 10 张比随机标 100 张更提精度！"
                  >
                    边界疑难图（50% 附近 · 最提精度）
                  </button>
                  <button
                    disabled={searching}
                    onClick={() => runSearch({ queue: "labeled" })}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                      queueMode === "labeled" ? "bg-emerald-600 text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                    }`}
                  >
                    已标注样本 (+{activeProject.pos_count}/-{activeProject.neg_count})
                  </button>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-[11px]">
                  {searchMeta?.full_library_scanned && (
                    <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-emerald-300">
                      全库已扫 {(searchMeta.scanned_total || 0).toLocaleString()} 张 ·{" "}
                      {cvAcc != null
                        ? `交叉验证 ${(cvAcc * 100).toFixed(1)}%`
                        : trainAcc != null
                        ? `训练精度 ${(trainAcc * 100).toFixed(1)}%`
                        : "已启用"}
                    </span>
                  )}
                  {thCounts && (
                    <span className="text-zinc-400">
                      全库命中参考：≥50% <b>{thCounts["50"].toLocaleString()}</b> · ≥65%{" "}
                      <b>{thCounts["65"].toLocaleString()}</b> · ≥80% <b>{thCounts["80"].toLocaleString()}</b> · ≥90%{" "}
                      <b>{thCounts["90"].toLocaleString()}</b>
                    </span>
                  )}
                </div>
              </div>

              {/* Controls & Batch Apply Toolbar */}
              <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
                <div className="flex flex-wrap items-center gap-3">
                  <span className="font-semibold text-zinc-100">
                    当前队列展示：{filteredResults.length} / {results.length} 张
                  </span>
                  {queueMode === "top" && (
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
                  )}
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
                </div>

                {/* Action buttons: Full-library apply when trained, else visible-list apply */}
                <div className="flex flex-wrap items-center gap-2">
                  {canTrainFull ? (
                    <>
                      <button
                        disabled={applyingAll}
                        onClick={() => applyFullLibrary("none")}
                        className="flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
                        title="对全库所有 ≥ 阈值的图片打上此特征标签，然后去图库慢慢看"
                      >
                        <Tag className="h-3.5 w-3.5" /> 全库 ≥{(minScore * 100).toFixed(0)}% 仅打标
                      </button>
                      <button
                        disabled={applyingAll}
                        onClick={() => applyFullLibrary("keep")}
                        className="flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
                      >
                        <Check className="h-3.5 w-3.5" /> 全库保留
                      </button>
                      <button
                        disabled={applyingAll}
                        onClick={() => applyFullLibrary("trash")}
                        className="flex items-center gap-1 rounded-lg bg-rose-600 px-3 py-1.5 font-medium text-white hover:bg-rose-500 disabled:opacity-40"
                      >
                        <Trash2 className="h-3.5 w-3.5" /> 全库丢弃/待删
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        onClick={() => applyVisibleHits("keep")}
                        className="flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-500"
                      >
                        <Check className="h-3.5 w-3.5" /> 阈值以上保留 ({filteredResults.length})
                      </button>
                      <button
                        onClick={() => applyVisibleHits("trash")}
                        className="flex items-center gap-1 rounded-lg bg-rose-600 px-3 py-1.5 font-medium text-white hover:bg-rose-500"
                      >
                        <Trash2 className="h-3.5 w-3.5" /> 阈值以上丢弃/待删 ({filteredResults.length})
                      </button>
                    </>
                  )}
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
                      <div
                        onClick={() => setLightboxId(r.id)}
                        className="relative h-36 cursor-pointer bg-zinc-900"
                        title="点击放大查看详情"
                      >
                        <img
                          src={thumbUrl(r.id)}
                          loading="lazy"
                          className={`h-full w-full object-cover ${blur ? "blur-xl brightness-50" : ""}`}
                        />
                        {blur && (
                          <EyeOff className="absolute left-1/2 top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 text-rose-300" />
                        )}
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
                          <span>
                            {r.width}×{r.height}
                          </span>
                          <span>{formatBytes(r.file_size)}</span>
                        </div>
                        <div className="grid grid-cols-2 gap-1">
                          <button
                            onClick={() => labelHit(r.id, r.sample_label === 1 ? 0 : 1)}
                            className={`flex items-center justify-center gap-1 rounded py-1 ${
                              r.sample_label === 1
                                ? "bg-emerald-600 text-white"
                                : "bg-zinc-800 text-zinc-300 hover:bg-emerald-600/40"
                            }`}
                          >
                            <ThumbsUp className="h-3 w-3" /> 对
                          </button>
                          <button
                            onClick={() => labelHit(r.id, r.sample_label === -1 ? 0 : -1)}
                            className={`flex items-center justify-center gap-1 rounded py-1 ${
                              r.sample_label === -1
                                ? "bg-rose-600 text-white"
                                : "bg-zinc-800 text-zinc-300 hover:bg-rose-600/40"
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

      <LightboxModal
        imageId={lightboxId}
        onClose={() => setLightboxId(null)}
        onSelectImageId={(id) => setLightboxId(id)}
        onStatusChanged={(id, st) =>
          setResults((prev) => prev.map((r) => (r.id === id ? { ...r, user_status: st } : r)))
        }
        onFeatureProjectsChanged={() => loadProjects()}
      />
    </div>
  );
};
