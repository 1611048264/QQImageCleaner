import React, { useEffect, useState } from "react";
import {
  Brain,
  CheckCircle2,
  CheckSquare,
  EyeOff,
  RefreshCw,
  Sparkles,
  Square,
  Unlink,
  X,
} from "lucide-react";
import { apiFetch, thumbUrl } from "../api";
import { CATEGORY_LABELS, EDITABLE_CATEGORIES, isNsfwRating } from "../types";

interface Props {
  open: boolean;
  privacyMode: boolean;
  initialClusterId?: number | null;
  onClose: () => void;
  onTrained?: () => void;
  onOpenImage?: (id: number) => void;
}

type SampleMode =
  | "cluster_mismatch"
  | "cluster_outliers"
  | "uncertain"
  | "ad_promo"
  | "category"
  | "manual";

const SHORT_CAT_LABELS: Record<string, string> = {
  photo: "实拍",
  anime_art: "二次元",
  cg_3d: "3D/CG",
  screenshot_chat: "聊天截图",
  screenshot_doc: "干货文档",
  game: "游戏",
  meme: "表情包",
  ad_promo: "广告/码",
  junk_tiny: "小图碎片",
  uncategorized: "待分类",
};

export const CategoryTrainerModal: React.FC<Props> = ({
  open,
  privacyMode,
  initialClusterId = null,
  onClose,
  onTrained,
  onOpenImage,
}) => {
  const [status, setStatus] = useState<any>(null);
  const [activeClusterId, setActiveClusterId] = useState<number | null>(initialClusterId ?? null);
  const [clusterInfo, setClusterInfo] = useState<any>(null);
  const [modelUsed, setModelUsed] = useState<boolean>(false);
  const [mode, setMode] = useState<SampleMode>(
    initialClusterId != null ? "cluster_mismatch" : "ad_promo"
  );
  const [inspectCategory, setInspectCategory] = useState<string>("photo");
  const [samples, setSamples] = useState<any[]>([]);
  const [selectedIds, setSelectedIds] = useState<Set<number>>(new Set());
  const [loadingSamples, setLoadingSamples] = useState(false);

  // Training hyperparameters
  const [scope, setScope] = useState<"trained_classes_only" | "all">("trained_classes_only");
  const [minConf, setMinConf] = useState(0.5);
  const [regC, setRegC] = useState(1.0);
  const [useGeometry, setUseGeometry] = useState(true);
  const [geomWeight, setGeomWeight] = useState(0.35);
  const [useMtime, setUseMtime] = useState(false);
  const [timeWeight, setTimeWeight] = useState(0.25);
  const [preserveManual, setPreserveManual] = useState(true);
  const [preserveSpecial, setPreserveSpecial] = useState(true);

  const [training, setTraining] = useState(false);
  const [trainResult, setTrainResult] = useState<any>(null);
  const [actionMsg, setActionMsg] = useState<string>("");
  const [error, setError] = useState("");

  const loadStatus = async () => {
    try {
      const st = await apiFetch("/api/category/trainer/status");
      setStatus(st);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const loadSamples = async (
    m: SampleMode,
    cat: string,
    cid: number | null,
    autoFallbackToOutliers = false
  ) => {
    setLoadingSamples(true);
    setError("");
    setSelectedIds(new Set());
    try {
      const qs = new URLSearchParams({ mode: m, limit: "36" });
      if (m === "category") qs.set("category", cat);
      if (cid !== null && cid >= 0) qs.set("cluster_id", String(cid));
      const res = await apiFetch(`/api/category/trainer/samples?${qs.toString()}`);
      const list = res.items || [];
      setClusterInfo(res.cluster_info || null);
      setModelUsed(!!res.model_used);

      // If opened on a pure cluster with 0 category mismatches, jump straight to cluster_outliers so user immediately sees boundary images
      if (autoFallbackToOutliers && m === "cluster_mismatch" && cid !== null && list.length === 0) {
        setMode("cluster_outliers");
        const qs2 = new URLSearchParams({
          mode: "cluster_outliers",
          cluster_id: String(cid),
          limit: "36",
        });
        const res2 = await apiFetch(`/api/category/trainer/samples?${qs2.toString()}`);
        setSamples(res2.items || []);
        setClusterInfo(res2.cluster_info || res.cluster_info || null);
        setModelUsed(!!res2.model_used);
      } else {
        setSamples(list);
      }
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoadingSamples(false);
    }
  };

  useEffect(() => {
    if (!open) return;
    const cid = initialClusterId ?? null;
    const initMode: SampleMode = cid !== null ? "cluster_mismatch" : "ad_promo";
    setActiveClusterId(cid);
    setMode(initMode);
    setTrainResult(null);
    setActionMsg("");
    setError("");
    loadStatus();
    loadSamples(initMode, inspectCategory, cid, cid !== null);
  }, [open, initialClusterId]);

  if (!open) return null;

  const updateManualCountsState = (mc: any) => {
    if (!mc) return;
    setStatus((prev: any) => {
      if (!prev) return prev;
      const valid = EDITABLE_CATEGORIES.filter((k) => (mc[k] || 0) >= 2);
      return {
        ...prev,
        manual_counts: mc,
        valid_classes: valid,
        can_train: valid.length >= 2,
      };
    });
  };

  const labelImages = async (ids: number[], cat: string, note?: string) => {
    if (!ids.length) return;
    setError("");
    try {
      const res = await apiFetch("/api/category/manual-label", {
        method: "POST",
        body: JSON.stringify({ image_ids: ids, category: cat }),
      });
      const idSet = new Set(ids);
      setSamples((prev) =>
        prev.map((it) =>
          idSet.has(it.id)
            ? {
                ...it,
                primary_category: cat === "clear" ? it.primary_category : cat,
                category_manual: cat !== "clear",
              }
            : it
        )
      );
      setSelectedIds(new Set());
      updateManualCountsState(res?.manual_counts);
      if (note) {
        setActionMsg(note);
        window.setTimeout(() => setActionMsg((cur) => (cur === note ? "" : cur)), 3500);
      }
      onTrained?.();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const removeSelectedFromCluster = async (createNewCluster = false) => {
    const ids = Array.from(selectedIds);
    if (!ids.length) return;
    setError("");
    try {
      const res = await apiFetch("/api/clusters/remove-images", {
        method: "POST",
        body: JSON.stringify({ image_ids: ids, create_new_cluster: createNewCluster }),
      });
      const idSet = new Set(ids);
      setSamples((prev) => prev.filter((it) => !idSet.has(it.id)));
      setSelectedIds(new Set());
      const msg = createNewCluster
        ? `已将 ${res.updated} 张异类图拆分到新簇 #${res.new_cluster_id}`
        : `已将 ${res.updated} 张误分图移出当前簇（不再受整簇保留/删除影响）`;
      setActionMsg(msg);
      window.setTimeout(() => setActionMsg((cur) => (cur === msg ? "" : cur)), 4000);
      if (activeClusterId !== null) {
        loadSamples(mode, inspectCategory, activeClusterId, false);
      }
      onTrained?.();
    } catch (e: any) {
      setError(e.message);
    }
  };

  const toggleSelect = (id: number) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const toggleSelectAll = () => {
    if (selectedIds.size === samples.length && samples.length > 0) {
      setSelectedIds(new Set());
    } else {
      setSelectedIds(new Set(samples.map((s) => s.id)));
    }
  };

  const runTrain = async () => {
    setTraining(true);
    setError("");
    setTrainResult(null);
    try {
      const res = await apiFetch("/api/category/trainer/train", {
        method: "POST",
        body: JSON.stringify({
          reg_c: regC,
          scope,
          min_confidence: minConf,
          use_geometry: useGeometry,
          geom_weight: geomWeight,
          use_mtime: useMtime,
          time_weight: timeWeight,
          preserve_manual: preserveManual,
          preserve_junk_tiny: preserveSpecial,
          preserve_animated_meme: preserveSpecial,
          apply_to_library: true,
        }),
      });
      setTrainResult(res);
      await loadStatus();
      await loadSamples(mode, inspectCategory, activeClusterId, false);
      onTrained?.();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setTraining(false);
    }
  };

  const switchMode = (nextMode: SampleMode, nextCat?: string) => {
    const c = nextCat ?? inspectCategory;
    setMode(nextMode);
    if (nextCat) setInspectCategory(nextCat);
    loadSamples(nextMode, c, activeClusterId, false);
  };

  const clearClusterScope = () => {
    setActiveClusterId(null);
    setClusterInfo(null);
    const nextMode: SampleMode =
      mode === "cluster_mismatch" || mode === "cluster_outliers" ? "ad_promo" : mode;
    setMode(nextMode);
    loadSamples(nextMode, inspectCategory, null, false);
  };

  const mc = status?.manual_counts || {};
  const ld = status?.library_distribution || {};
  const validClasses: string[] = status?.valid_classes || [];
  const domCat = clusterInfo?.dominant_category;
  const domCatEditable = domCat && EDITABLE_CATEGORIES.includes(domCat);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
      <div className="flex max-h-[92vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950 shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-zinc-800 bg-zinc-900/80 px-5 py-3.5">
          <div>
            <div className="flex items-center gap-2 text-base font-bold text-white">
              <Brain className="h-5 w-5 text-indigo-400" />
              {activeClusterId !== null
                ? `相似簇 #${activeClusterId} 纠偏 & 专属大类分类器校准`
                : "图像大类手动校准 & 专属分类器训练"}
            </div>
            <p className="mt-0.5 text-xs text-zinc-400">
              快速揪出簇内大类误判、低相似度离群混入图及分类器疑难边界图，标正几张即可 2 秒训练专属分类器重评全库
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-3.5 overflow-y-auto p-5 text-xs">
          {/* Cluster Scope Banner (when opened from a cluster) */}
          {activeClusterId !== null && clusterInfo && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-500/40 bg-indigo-950/25 px-4 py-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-indigo-200">
                  当前排查：相似簇 #{clusterInfo.cluster_id}（共 {clusterInfo.total} 张）
                </span>
                <span className="rounded bg-indigo-600/30 px-2 py-0.5 text-[11px] text-indigo-100">
                  主大类：{CATEGORY_LABELS[domCat] || domCat} ({Math.round((clusterInfo.dominant_ratio || 0) * 100)}%)
                </span>
                {clusterInfo.mismatch_count > 0 && (
                  <span className="rounded bg-amber-500/20 px-2 py-0.5 text-[11px] text-amber-300">
                    异类疑似误判：{clusterInfo.mismatch_count} 张
                  </span>
                )}
                <div className="flex flex-wrap items-center gap-1">
                  {(clusterInfo.breakdown || []).map((b: any) => (
                    <button
                      key={b.category}
                      type="button"
                      onClick={() => switchMode("category", b.category)}
                      title={`点击只看本簇中标为「${CATEGORY_LABELS[b.category] || b.category}」的图片`}
                      className="rounded border border-zinc-700 bg-zinc-900/90 px-1.5 py-0.5 text-[10px] text-zinc-300 hover:border-indigo-400 hover:text-white"
                    >
                      {SHORT_CAT_LABELS[b.category] || b.category} {b.count}
                    </button>
                  ))}
                </div>
              </div>
              <button
                type="button"
                onClick={clearClusterScope}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 hover:text-white"
              >
                切回全库排查
              </button>
            </div>
          )}

          {/* Category Distribution & Manual Counts */}
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-5 lg:grid-cols-9">
            {EDITABLE_CATEGORIES.map((k) => {
              const mCnt = Number(mc[k] || 0);
              const libCnt = Number(ld[k] || 0);
              const ready = mCnt >= 2;
              return (
                <div
                  key={k}
                  className={`rounded-xl border p-2 ${
                    ready
                      ? "border-emerald-500/40 bg-emerald-950/20"
                      : "border-zinc-800 bg-zinc-900/70"
                  }`}
                >
                  <div className="truncate font-semibold text-zinc-100" title={CATEGORY_LABELS[k]}>
                    {SHORT_CAT_LABELS[k] || CATEGORY_LABELS[k]}
                  </div>
                  <div className="mt-1 text-[10px] text-zinc-400">
                    人工:{" "}
                    <b className={ready ? "text-emerald-300" : "text-zinc-200"}>
                      {mCnt.toLocaleString()}
                    </b>
                  </div>
                  <div className="text-[10px] text-zinc-500">全库: {libCnt.toLocaleString()}</div>
                </div>
              );
            })}
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-rose-200">
              {error}
            </div>
          )}

          {actionMsg && (
            <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-emerald-200">
              ✓ {actionMsg}
            </div>
          )}

          {trainResult && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/40 bg-emerald-950/25 px-4 py-2.5 text-emerald-200">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                <span>
                  训练并重评完成 ({trainResult.elapsed_sec}s)：共评估{" "}
                  <b>{trainResult.updated.toLocaleString()}</b> 张，纠正{" "}
                  <b>{trainResult.changed.toLocaleString()}</b> 张大类
                  {trainResult.meta?.cv_accuracy != null && (
                    <>
                      {" "}
                      · 交叉验证精度{" "}
                      <b>{(trainResult.meta.cv_accuracy * 100).toFixed(1)}%</b>
                    </>
                  )}
                  {trainResult.skipped_low_conf > 0 && (
                    <> · 低置信度保留原类 {trainResult.skipped_low_conf.toLocaleString()} 张</>
                  )}
                </span>
              </div>
              <button
                type="button"
                onClick={() => switchMode("uncertain")}
                className="rounded-lg bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500"
              >
                去标「边界疑难图」继续提准 →
              </button>
            </div>
          )}

          {/* Calibration Mode Tabs & Batch Bar */}
          <div className="space-y-2 rounded-xl border border-zinc-800 bg-zinc-900/60 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                {activeClusterId !== null ? (
                  <>
                    <button
                      onClick={() => switchMode("cluster_mismatch")}
                      className={`rounded-lg px-2.5 py-1.5 font-medium ${
                        mode === "cluster_mismatch"
                          ? "bg-amber-600 text-white"
                          : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                      }`}
                    >
                      本簇大类疑似误判
                      {clusterInfo?.mismatch_count > 0 ? ` (${clusterInfo.mismatch_count})` : ""}
                    </button>
                    <button
                      onClick={() => switchMode("cluster_outliers")}
                      className={`rounded-lg px-2.5 py-1.5 font-medium ${
                        mode === "cluster_outliers"
                          ? "bg-rose-600 text-white"
                          : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                      }`}
                    >
                      本簇离群/混入异类（低相似度优先）
                    </button>
                  </>
                ) : (
                  <button
                    onClick={() => switchMode("ad_promo")}
                    className={`rounded-lg px-2.5 py-1.5 font-medium ${
                      mode === "ad_promo"
                        ? "bg-amber-600 text-white"
                        : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                    }`}
                  >
                    排查「广告/二维码」误判
                  </button>
                )}

                <button
                  onClick={() => switchMode("uncertain")}
                  className={`rounded-lg px-2.5 py-1.5 font-medium ${
                    mode === "uncertain"
                      ? "bg-violet-600 text-white"
                      : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                  }`}
                  title="利用已训练的专属分类器，把模型最拿不准（置信度最低）的边界图排在最前供校准"
                >
                  分类器疑难边界图
                </button>

                <button
                  onClick={() => switchMode("category")}
                  className={`rounded-lg px-2.5 py-1.5 font-medium ${
                    mode === "category"
                      ? "bg-indigo-600 text-white"
                      : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                  }`}
                >
                  按大类抽检
                </button>
                {mode === "category" && (
                  <select
                    value={inspectCategory}
                    onChange={(e) => switchMode("category", e.target.value)}
                    className="rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-200"
                  >
                    {EDITABLE_CATEGORIES.map((k) => (
                      <option key={k} value={k}>
                        {CATEGORY_LABELS[k]} ({Number(ld[k] || 0).toLocaleString()})
                      </option>
                    ))}
                  </select>
                )}

                <button
                  onClick={() => switchMode("manual")}
                  className={`rounded-lg px-2.5 py-1.5 font-medium ${
                    mode === "manual"
                      ? "bg-emerald-600 text-white"
                      : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                  }`}
                >
                  已人工标注 ({Number(mc.total || 0).toLocaleString()})
                </button>
              </div>

              <button
                onClick={() => loadSamples(mode, inspectCategory, activeClusterId, false)}
                disabled={loadingSamples}
                className="flex items-center gap-1 rounded-lg bg-zinc-800 px-3 py-1.5 text-zinc-200 hover:bg-zinc-700 disabled:opacity-40"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loadingSamples ? "animate-spin" : ""}`} /> 刷新/换一批
              </button>
            </div>

            {/* Batch Fix Toolbar inside Modal */}
            {samples.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800/80 pt-2">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={toggleSelectAll}
                    className="flex items-center gap-1 rounded bg-zinc-800 px-2 py-1 text-[11px] text-zinc-200 hover:bg-zinc-700"
                  >
                    {selectedIds.size === samples.length ? (
                      <CheckSquare className="h-3.5 w-3.5 text-indigo-400" />
                    ) : (
                      <Square className="h-3.5 w-3.5 text-zinc-400" />
                    )}
                    {selectedIds.size === samples.length ? "取消全选" : `全选本批 (${samples.length})`}
                  </button>

                  {activeClusterId !== null && mode === "cluster_mismatch" && domCatEditable && (
                    <button
                      type="button"
                      onClick={() => {
                        const targetIds =
                          selectedIds.size > 0 ? Array.from(selectedIds) : samples.map((s) => s.id);
                        labelImages(
                          targetIds,
                          domCat,
                          `已将 ${targetIds.length} 张疑似误判图批量改回本簇主大类「${CATEGORY_LABELS[domCat]}」并加入训练集`
                        ).then(() => loadSamples(mode, inspectCategory, activeClusterId, false));
                      }}
                      className="rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-emerald-500"
                    >
                      一键将{selectedIds.size > 0 ? `所选 ${selectedIds.size}` : `本批 ${samples.length}`}张改回「
                      {CATEGORY_LABELS[domCat]}」
                    </button>
                  )}

                  {selectedIds.size > 0 && (
                    <>
                      <select
                        value=""
                        onChange={(e) => {
                          if (!e.target.value) return;
                          const cat = e.target.value;
                          const ids = Array.from(selectedIds);
                          labelImages(
                            ids,
                            cat,
                            `已将所选 ${ids.length} 张图批量修正为「${CATEGORY_LABELS[cat]}」并加入训练集`
                          );
                        }}
                        className="rounded border border-indigo-500/40 bg-zinc-950 px-2 py-1 text-[11px] text-indigo-200"
                      >
                        <option value="">所选 {selectedIds.size} 张改大类为...</option>
                        {EDITABLE_CATEGORIES.map((ck) => (
                          <option key={ck} value={ck}>
                            {CATEGORY_LABELS[ck]}
                          </option>
                        ))}
                      </select>

                      {activeClusterId !== null && (
                        <>
                          <button
                            type="button"
                            onClick={() => removeSelectedFromCluster(false)}
                            className="flex items-center gap-1 rounded bg-rose-600/85 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-rose-500"
                            title="将选中的混入误分图移出本簇（置为未归簇，避免被本簇全留/全删误伤）"
                          >
                            <Unlink className="h-3 w-3" /> 移出本簇 ({selectedIds.size})
                          </button>
                          <button
                            type="button"
                            onClick={() => removeSelectedFromCluster(true)}
                            className="rounded bg-zinc-800 px-2 py-1 text-[11px] text-zinc-200 hover:bg-zinc-700"
                            title="把选中的异类图独立拆分成一个新簇"
                          >
                            拆成新簇
                          </button>
                        </>
                      )}
                    </>
                  )}
                </div>

                {mode === "uncertain" && !modelUsed && (
                  <span className="text-[11px] text-amber-300">
                    提示：先标 ≥2 类并点击下方「训练专属分类器」后，本队列将按模型最低置信度推送最难边界图
                  </span>
                )}
              </div>
            )}
          </div>

          {/* Sample Grid */}
          {loadingSamples ? (
            <div className="py-12 text-center text-zinc-500">正在抽样分析图片...</div>
          ) : samples.length === 0 ? (
            <div className="rounded-xl border border-dashed border-zinc-800 py-10 text-center text-zinc-500">
              {mode === "cluster_mismatch"
                ? "本簇中已无与主大类不一致的未标注图片！你可以切到「本簇离群/混入异类」检查有没有分错簇的图。"
                : "当前筛选下暂无待抽检图片（可切换上方排查模式或切回全库排查）"}
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
              {samples.map((it) => {
                const blur = privacyMode && isNsfwRating(it.nsfw_rating);
                const isSel = selectedIds.has(it.id);
                const lowSim = typeof it.cluster_sim === "number" && it.cluster_sim < 0.7;
                return (
                  <div
                    key={it.id}
                    className={`overflow-hidden rounded-xl border bg-zinc-900 transition ${
                      isSel
                        ? "border-indigo-400 ring-2 ring-indigo-500/50"
                        : it.category_manual
                        ? "border-emerald-500/60"
                        : "border-zinc-800"
                    }`}
                  >
                    <div className="relative h-32 bg-zinc-950">
                      <img
                        src={thumbUrl(it.id)}
                        loading="lazy"
                        onClick={() => toggleSelect(it.id)}
                        title="单击选中用于批量纠偏或移出本簇"
                        className={`h-full w-full cursor-pointer object-cover ${
                          blur ? "blur-xl brightness-50" : ""
                        }`}
                      />
                      {blur && (
                        <EyeOff className="pointer-events-none absolute left-1/2 top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 text-rose-300" />
                      )}
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleSelect(it.id);
                        }}
                        className={`absolute left-1 top-1 rounded px-1 py-0.5 text-[10px] ${
                          isSel ? "bg-indigo-600 text-white" : "bg-black/70 text-zinc-200"
                        }`}
                      >
                        {isSel ? "✓" : "选"}
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenImage?.(it.id);
                        }}
                        className="absolute right-1 top-1 rounded bg-black/70 px-1.5 py-0.5 text-[10px] text-zinc-200 hover:bg-indigo-600"
                      >
                        大图
                      </button>
                      <span className="absolute bottom-1 left-1 rounded bg-black/80 px-1.5 py-0.5 text-[10px] text-indigo-200">
                        {SHORT_CAT_LABELS[it.primary_category] || it.primary_category}
                        {it.category_manual ? " ✓" : ""}
                      </span>
                      {typeof it.cluster_sim === "number" && (
                        <span
                          className={`absolute bottom-1 right-1 rounded px-1.5 py-0.5 font-mono text-[10px] ${
                            lowSim
                              ? "bg-rose-600/90 text-white"
                              : "bg-black/75 text-emerald-300"
                          }`}
                          title="与当前相似簇中心向量的余弦相似度（越低越可能是分错簇的异类图）"
                        >
                          似 {(it.cluster_sim * 100).toFixed(0)}%
                        </span>
                      )}
                      {typeof it.pred_conf === "number" && it.pred_category && (
                        <span
                          className="absolute bottom-1 right-1 rounded bg-violet-700/90 px-1.5 py-0.5 font-mono text-[10px] text-white"
                          title={`分类器预测为 ${CATEGORY_LABELS[it.pred_category] || it.pred_category}，置信度 ${(it.pred_conf * 100).toFixed(1)}%`}
                        >
                          疑 {SHORT_CAT_LABELS[it.pred_category]} {(it.pred_conf * 100).toFixed(0)}%
                        </span>
                      )}
                    </div>
                    <div className="grid grid-cols-3 gap-1 p-1.5 text-[10px]">
                      {EDITABLE_CATEGORIES.map((ck) => {
                        const active = it.primary_category === ck && it.category_manual;
                        return (
                          <button
                            key={ck}
                            type="button"
                            onClick={() => labelImages([it.id], ck)}
                            className={`truncate rounded py-0.5 transition ${
                              active
                                ? "bg-indigo-600 font-semibold text-white"
                                : "bg-zinc-800 text-zinc-300 hover:bg-indigo-600/40 hover:text-white"
                            }`}
                            title={`标为 ${CATEGORY_LABELS[ck]}`}
                          >
                            {SHORT_CAT_LABELS[ck]}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Training Controls Footer Panel */}
          <div className="rounded-xl border border-indigo-500/30 bg-indigo-950/15 p-4">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <div className="font-semibold text-indigo-200">
                专属大类分类器训练（当前已达标大类：{validClasses.length} 个 —{" "}
                {validClasses.length > 0
                  ? validClasses.map((c) => SHORT_CAT_LABELS[c] || c).join(" / ")
                  : "需至少 2 个大类各 ≥ 2 张人工样本"}
                ）
              </div>
              {status?.model_meta?.cv_accuracy != null && (
                <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-[11px] text-emerald-300">
                  上次模型交叉验证精度 {(status.model_meta.cv_accuracy * 100).toFixed(1)}%
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <label className="flex items-center gap-1.5 text-zinc-300">
                <span>重评范围:</span>
                <select
                  value={scope}
                  onChange={(e) => setScope(e.target.value as "trained_classes_only" | "all")}
                  className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-200"
                >
                  <option value="trained_classes_only">仅重评已标注涉及的类别（推荐·安全不误伤其他类）</option>
                  <option value="all">全库全部大类重分（已标全主要类别时选）</option>
                </select>
              </label>

              <label className="flex items-center gap-1.5 text-zinc-300">
                <span>
                  最低置信度: <b>{(minConf * 100).toFixed(0)}%</b>
                </span>
                <input
                  type="range"
                  min={0.35}
                  max={0.85}
                  step={0.05}
                  value={minConf}
                  onChange={(e) => setMinConf(Number(e.target.value))}
                  className="w-24 accent-indigo-500"
                />
              </label>

              <label className="flex items-center gap-1.5 text-zinc-300">
                <span>正则 C:</span>
                <select
                  value={regC}
                  onChange={(e) => setRegC(Number(e.target.value))}
                  className="rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-zinc-200"
                >
                  <option value={0.5}>0.5 (泛化强)</option>
                  <option value={1.0}>1.0 (均衡推荐)</option>
                  <option value={2.0}>2.0 (更贴合标注)</option>
                  <option value={5.0}>5.0 (高拟合)</option>
                </select>
              </label>

              <label className="flex cursor-pointer items-center gap-1.5 text-zinc-300" title="把图片宽 X、高 Y、长宽比与像素规模融入分类器，极度擅长区分手机竖屏截图、16:9 横屏游戏/壁纸、方形表情包与小图">
                <input
                  type="checkbox"
                  checked={useGeometry}
                  onChange={(e) => setUseGeometry(e.target.checked)}
                  className="accent-sky-500"
                />
                <span>融合尺寸/比例 (X/Y)</span>
              </label>

              {useGeometry && (
                <select
                  value={geomWeight}
                  onChange={(e) => setGeomWeight(Number(e.target.value))}
                  title="尺寸/比例几何特征相对于视觉向量的权重"
                  className="rounded border border-sky-500/40 bg-zinc-950 px-1.5 py-1 text-sky-200"
                >
                  <option value={0.15}>尺寸权重 15% (辅助)</option>
                  <option value={0.35}>尺寸权重 35% (均衡推荐)</option>
                  <option value={0.7}>尺寸权重 70% (强按画幅)</option>
                </select>
              )}

              <label
                className="flex cursor-pointer items-center gap-1.5 text-zinc-300"
                title="把文件修改时间（年代趋势、月份、星期、时段）一并融入分类器，适合不同类别集中在特定时期的图库"
              >
                <input
                  type="checkbox"
                  checked={useMtime}
                  onChange={(e) => setUseMtime(e.target.checked)}
                  className="accent-amber-500"
                />
                <span>融合修改时间 (mtime)</span>
              </label>

              {useMtime && (
                <select
                  value={timeWeight}
                  onChange={(e) => setTimeWeight(Number(e.target.value))}
                  title="修改时间特征相对于视觉向量的权重"
                  className="rounded border border-amber-500/40 bg-zinc-950 px-1.5 py-1 text-amber-200"
                >
                  <option value={0.15}>时间权重 15% (辅助)</option>
                  <option value={0.25}>时间权重 25% (均衡)</option>
                  <option value={0.5}>时间权重 50% (强按时期)</option>
                </select>
              )}

              <label className="flex cursor-pointer items-center gap-1.5 text-zinc-300">
                <input
                  type="checkbox"
                  checked={preserveManual}
                  onChange={(e) => setPreserveManual(e.target.checked)}
                  className="accent-indigo-500"
                />
                <span>锁定人工修正</span>
              </label>

              <label className="flex cursor-pointer items-center gap-1.5 text-zinc-300">
                <input
                  type="checkbox"
                  checked={preserveSpecial}
                  onChange={(e) => setPreserveSpecial(e.target.checked)}
                  className="accent-indigo-500"
                />
                <span>保护小图碎片与动图表情</span>
              </label>

              <button
                disabled={training || !status?.can_train}
                onClick={runTrain}
                className="ml-auto flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-indigo-600 to-violet-600 px-4 py-2 font-semibold text-white hover:from-indigo-500 hover:to-violet-500 disabled:opacity-40"
              >
                <Sparkles className="h-4 w-4" />
                {training ? "正在训练并重评全库..." : "训练专属分类器并重评全库"}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
