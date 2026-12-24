import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Brain,
  CheckCircle2,
  Eye,
  EyeOff,
  Maximize2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { apiFetch, thumbUrl } from "../api";
import { LightboxModal } from "./LightboxModal";
import { CATEGORY_LABELS, isNsfwRating, NSFW_RATING_LABELS } from "../types";

interface Props {
  open: boolean;
  privacyMode: boolean;
  onClose: () => void;
  onTrained?: () => void;
  onOpenImage?: (id: number) => void;
}

type SampleQueueMode = "uncertain" | "high_risk" | "low_risk" | "manual";

const RATING_BUTTONS: Array<{
  key: "general" | "sensitive" | "questionable" | "explicit";
  short: string;
  label: string;
  activeCls: string;
}> = [
  { key: "general", short: "全", label: "全年龄", activeCls: "bg-emerald-600 text-white" },
  { key: "sensitive", short: "微", label: "微擦边", activeCls: "bg-amber-600 text-white" },
  { key: "questionable", short: "R15", label: "高擦边 R15", activeCls: "bg-orange-600 text-white" },
  { key: "explicit", short: "R18", label: "NSFW R18", activeCls: "bg-rose-600 text-white" },
];

export const NsfwTrainerModal: React.FC<Props> = ({
  open,
  privacyMode,
  onClose,
  onTrained,
}) => {
  const [status, setStatus] = useState<any>(null);
  const [queueMode, setQueueMode] = useState<SampleQueueMode>("high_risk");
  const [samples, setSamples] = useState<any[]>([]);
  const [totalInQueue, setTotalInQueue] = useState<number>(0);
  const [batchNum, setBatchNum] = useState<number>(1);
  const [queueHint, setQueueHint] = useState<string>("");
  const [loadingSamples, setLoadingSamples] = useState(false);
  const [localUnblur, setLocalUnblur] = useState(!privacyMode);
  const [previewIdx, setPreviewIdx] = useState<number | null>(null);
  const [previewOverrideId, setPreviewOverrideId] = useState<number | null>(null);
  const seenIdsRef = useRef<number[]>([]);
  const manualOffsetRef = useRef<number>(0);

  // Training hyperparameters
  const [regC, setRegC] = useState<number>(0.5);
  const [sensTh, setSensTh] = useState<number>(0.45);
  const [questTh, setQuestTh] = useState<number>(0.55);
  const [expTh, setExpTh] = useState<number>(0.65);
  const [preserveManual, setPreserveManual] = useState<boolean>(true);
  const [onlyUnreviewed, setOnlyUnreviewed] = useState<boolean>(false);
  const [protectDocs, setProtectDocs] = useState<boolean>(true);

  const [training, setTraining] = useState(false);
  const [trainResult, setTrainResult] = useState<any>(null);
  const [trainError, setTrainError] = useState("");

  useEffect(() => {
    setLocalUnblur(!privacyMode);
  }, [privacyMode]);

  const loadStatus = useCallback(async () => {
    try {
      const res = await apiFetch("/api/nsfw/trainer/status");
      setStatus(res);
      if (res?.model_meta) {
        if (typeof res.model_meta.sens_threshold === "number") setSensTh(res.model_meta.sens_threshold);
        if (typeof res.model_meta.quest_threshold === "number") setQuestTh(res.model_meta.quest_threshold);
        if (typeof res.model_meta.exp_threshold === "number") setExpTh(res.model_meta.exp_threshold);
        if (typeof res.model_meta.reg_c === "number") setRegC(res.model_meta.reg_c);
      }
    } catch {
      // ignore
    }
  }, []);

  const loadSamples = useCallback(async (mode: SampleQueueMode, nextBatch = false) => {
    setLoadingSamples(true);
    setQueueHint("");
    if (!nextBatch) {
      seenIdsRef.current = [];
      manualOffsetRef.current = 0;
      setBatchNum(1);
    }
    try {
      const nextOffset = mode === "manual" && nextBatch ? manualOffsetRef.current + 36 : 0;
      const res = await apiFetch("/api/nsfw/trainer/samples", {
        method: "POST",
        body: JSON.stringify({
          mode,
          limit: 36,
          offset: nextOffset,
          shuffle: nextBatch,
          exclude_ids: mode !== "manual" && nextBatch ? seenIdsRef.current : [],
        }),
      });
      const list = res.items || [];
      setSamples(list);
      setTotalInQueue(Number(res.total_in_queue ?? list.length));
      setPreviewIdx(null);
      setPreviewOverrideId(null);

      const gotIds = list.map((it: any) => Number(it.id)).filter((n: number) => n > 0);
      if (mode === "manual") {
        manualOffsetRef.current = Number(res.offset ?? 0);
      } else if (res.wrapped) {
        seenIdsRef.current = gotIds;
      } else {
        seenIdsRef.current = Array.from(new Set([...seenIdsRef.current, ...gotIds])).slice(-4000);
      }

      if (res.wrapped) {
        setBatchNum(1);
        setQueueHint("本队列已全部浏览一遍，已自动开启新一轮随机抽样");
      } else if (nextBatch) {
        setBatchNum((b) => b + 1);
      }
    } finally {
      setLoadingSamples(false);
    }
  }, []);

  useEffect(() => {
    if (!open) {
      setPreviewIdx(null);
      setPreviewOverrideId(null);
      return;
    }
    setTrainError("");
    loadStatus();
    loadSamples(queueMode, false);
  }, [open, queueMode, loadStatus, loadSamples]);

  if (!open) return null;

  const labelOne = async (imageId: number, rating: "general" | "sensitive" | "questionable" | "explicit") => {
    try {
      const res = await apiFetch("/api/nsfw/manual-label", {
        method: "POST",
        body: JSON.stringify({ image_ids: [imageId], rating }),
      });
      setSamples((prev) =>
        prev.map((it) => (it.id === imageId ? { ...it, nsfw_rating: rating, nsfw_manual: 1 } : it))
      );
      if (res.manual_counts) {
        setStatus((prev: any) =>
          prev
            ? {
                ...prev,
                manual_counts: res.manual_counts,
                can_train:
                  ["general", "sensitive", "questionable", "explicit"].filter(
                    (k) => (res.manual_counts[k] || 0) >= 2
                  ).length >= 2,
              }
            : prev
        );
      }
      onTrained?.();
    } catch (e: any) {
      alert(e.message);
    }
  };

  const clearOneManual = async (imageId: number) => {
    try {
      const res = await apiFetch("/api/nsfw/manual-label", {
        method: "POST",
        body: JSON.stringify({ image_ids: [imageId], rating: "clear" }),
      });
      setSamples((prev) => prev.filter((it) => it.id !== imageId));
      if (res.manual_counts) {
        setStatus((prev: any) => (prev ? { ...prev, manual_counts: res.manual_counts } : prev));
      }
    } catch (e: any) {
      alert(e.message);
    }
  };

  const clearAllManual = async () => {
    if (!window.confirm("确定清空所有人工 NSFW 训练标注吗？（不会删除图片，但下次训练需重新标注）")) return;
    await apiFetch("/api/nsfw/manual-labels", { method: "DELETE" });
    loadStatus();
    loadSamples(queueMode, false);
  };

  const runTrainAndRescore = async () => {
    setTraining(true);
    setTrainError("");
    setTrainResult(null);
    try {
      const res = await apiFetch("/api/nsfw/trainer/train", {
        method: "POST",
        body: JSON.stringify({
          reg_c: regC,
          sens_threshold: sensTh,
          quest_threshold: questTh,
          exp_threshold: expTh,
          preserve_manual: preserveManual,
          only_unreviewed: onlyUnreviewed,
          protect_docs_screenshots: protectDocs,
          apply_to_library: true,
        }),
      });
      setTrainResult(res);
      await loadStatus();
      await loadSamples(queueMode, false);
      onTrained?.();
    } catch (e: any) {
      setTrainError(e.message);
    } finally {
      setTraining(false);
    }
  };

  const mc = status?.manual_counts || { general: 0, sensitive: 0, questionable: 0, explicit: 0, total: 0 };
  const libDist = status?.library_distribution || { general: 0, sensitive: 0, questionable: 0, explicit: 0 };
  const canTrain = !!status?.can_train;

  return (
    <>
    <div
      className="fixed inset-0 z-40 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex max-h-[92vh] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-zinc-700 bg-zinc-950 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-5 py-3.5">
          <div>
            <h2 className="flex items-center gap-2 text-base font-bold text-white">
              <Brain className="h-5 w-5 text-pink-400" />
              NSFW 人工校准 & 专属分类器训练（2~5 秒重评全库）
            </h2>
            <p className="mt-0.5 text-[11px] text-zinc-400">
              手动纠正若干张误判/漏判图片（支持在图库多选、大图页按 1~4 键或下方极速标注），基于 SigLIP2 + DINOv2 特征训练贴合您个人尺度的专属分类器
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setLocalUnblur((v) => !v)}
              className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs ${
                localUnblur
                  ? "border-pink-500/50 bg-pink-600/20 text-pink-200"
                  : "border-zinc-700 bg-zinc-900 text-zinc-300"
              }`}
            >
              {localUnblur ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              {localUnblur ? "本窗口无码预览中" : "本窗口遮罩中"}
            </button>
            <button
              onClick={onClose}
              className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Top Summary & Training Controls */}
        <div className="space-y-3 border-b border-zinc-800 bg-zinc-900/60 px-5 py-3.5 text-xs">
          {/* Manual Label Counts + Library Distribution */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-zinc-200">人工训练样本 ({mc.total} 张):</span>
              {RATING_BUTTONS.map((b) => (
                <span
                  key={b.key}
                  className={`rounded border px-2 py-0.5 text-[11px] ${NSFW_RATING_LABELS[b.key].color}`}
                >
                  {b.label}: <b>{mc[b.key] || 0}</b>
                </span>
              ))}
              {mc.total > 0 && (
                <button
                  type="button"
                  onClick={clearAllManual}
                  className="ml-1 flex items-center gap-0.5 text-[11px] text-zinc-500 hover:text-rose-400"
                >
                  <Trash2 className="h-3 w-3" /> 清空
                </button>
              )}
            </div>

            <div className="text-[11px] text-zinc-400">
              全库当前分布：全年龄 {libDist.general.toLocaleString()} · 微擦边 {libDist.sensitive.toLocaleString()} · R15{" "}
              {libDist.questionable.toLocaleString()} · R18 {libDist.explicit.toLocaleString()}
            </div>
          </div>

          {/* Threshold Sliders & Options */}
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-4">
            <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2">
              <div className="flex justify-between text-[11px]">
                <span className="text-amber-300">微擦边阈值</span>
                <span className="font-mono text-zinc-200">{(sensTh * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0.2}
                max={0.85}
                step={0.05}
                value={sensTh}
                onChange={(e) => setSensTh(Number(e.target.value))}
                className="mt-1 w-full accent-amber-500"
              />
            </div>

            <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2">
              <div className="flex justify-between text-[11px]">
                <span className="text-orange-300">高擦边 R15 阈值</span>
                <span className="font-mono text-zinc-200">{(questTh * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0.25}
                max={0.9}
                step={0.05}
                value={questTh}
                onChange={(e) => setQuestTh(Number(e.target.value))}
                className="mt-1 w-full accent-orange-500"
              />
            </div>

            <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2">
              <div className="flex justify-between text-[11px]">
                <span className="text-rose-300">NSFW R18 阈值</span>
                <span className="font-mono text-zinc-200">{(expTh * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0.3}
                max={0.95}
                step={0.05}
                value={expTh}
                onChange={(e) => setExpTh(Number(e.target.value))}
                className="mt-1 w-full accent-rose-500"
              />
            </div>

            <div className="flex flex-col justify-between rounded-lg border border-zinc-800 bg-zinc-950/70 p-2 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="text-zinc-400">拟合强度 (C)</span>
                <select
                  value={regC}
                  onChange={(e) => setRegC(Number(e.target.value))}
                  className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[11px] text-zinc-200"
                >
                  <option value={0.2}>0.2 (平滑防过拟合)</option>
                  <option value={0.5}>0.5 (均衡推荐)</option>
                  <option value={1.0}>1.0 (标准)</option>
                  <option value={2.0}>2.0 (紧贴标注)</option>
                </select>
              </div>
              <div className="mt-1 flex flex-wrap gap-x-2.5 gap-y-0.5 text-[10px] text-zinc-300">
                <label className="flex cursor-pointer items-center gap-1">
                  <input
                    type="checkbox"
                    checked={preserveManual}
                    onChange={(e) => setPreserveManual(e.target.checked)}
                    className="accent-indigo-500"
                  />
                  锁定人工标注
                </label>
                <label className="flex cursor-pointer items-center gap-1">
                  <input
                    type="checkbox"
                    checked={protectDocs}
                    onChange={(e) => setProtectDocs(e.target.checked)}
                    className="accent-indigo-500"
                  />
                  截图文档防误报
                </label>
                <label className="flex cursor-pointer items-center gap-1">
                  <input
                    type="checkbox"
                    checked={onlyUnreviewed}
                    onChange={(e) => setOnlyUnreviewed(e.target.checked)}
                    className="accent-indigo-500"
                  />
                  仅重评未审
                </label>
              </div>
            </div>
          </div>

          {/* Train CTA & Status */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={training || !canTrain}
                onClick={runTrainAndRescore}
                className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-pink-600 to-indigo-600 px-4 py-1.5 font-semibold text-white hover:from-pink-500 hover:to-indigo-500 disabled:opacity-40"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {training ? "正在训练并重评全库..." : "训练专属 NSFW 模型并重评全库"}
              </button>
              {!canTrain && (
                <span className="text-[11px] text-amber-300">
                  需至少 2 个尺度级别且各 ≥ 2 张人工标注（推荐每类标 10~30 张效果极佳）
                </span>
              )}
              {status?.model_meta && !trainResult && (
                <span className="flex items-center gap-1 text-[11px] text-emerald-300">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  上次训练：{status.model_meta.train_samples} 样本 ·{" "}
                  {status.model_meta.cv_accuracy != null
                    ? `交叉验证 ${(status.model_meta.cv_accuracy * 100).toFixed(1)}%`
                    : `训练精度 ${(status.model_meta.train_accuracy * 100).toFixed(1)}%`}
                </span>
              )}
            </div>
          </div>

          {trainError && (
            <div className="rounded-lg bg-rose-500/15 px-3 py-1.5 text-xs text-rose-300">{trainError}</div>
          )}
          {trainResult && (
            <div className="flex items-center gap-2 rounded-lg border border-emerald-500/35 bg-emerald-950/35 px-3 py-2 text-xs text-emerald-200">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              <span>{trainResult.message}</span>
            </div>
          )}
        </div>

        {/* Rapid Manual Calibration Queue */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-5 py-2 text-xs">
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ["high_risk", "当前 R15/R18（快速纠误报）"],
                ["uncertain", "边界疑难图（最提精度）"],
                ["low_risk", "全年龄/微擦边高分（抓漏报）"],
                ["manual", `已人工标注 (${mc.total})`],
              ] as Array<[SampleQueueMode, string]>
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setQueueMode(k)}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                  queueMode === k ? "bg-indigo-600 text-white" : "bg-zinc-900 text-zinc-400 hover:bg-zinc-800"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {totalInQueue > 0 && (
              <span className="text-[11px] text-zinc-400">
                本队列 <b className="text-zinc-200">{totalInQueue.toLocaleString()}</b> 张 · 第 {batchNum} 批
              </span>
            )}
            {queueHint && <span className="text-[11px] text-amber-300">{queueHint}</span>}
            <button
              type="button"
              disabled={loadingSamples}
              onClick={() => loadSamples(queueMode, true)}
              className="flex items-center gap-1 rounded bg-indigo-600/80 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
              title="自动排除当前已看过的图片，换出全新一批不同簇的图片"
            >
              <RefreshCw className={`h-3 w-3 ${loadingSamples ? "animate-spin" : ""}`} /> 换一批新图
            </button>
          </div>
        </div>

        {/* Sample Cards */}
        <div className="flex-1 overflow-y-auto p-4">
          {loadingSamples ? (
            <div className="py-12 text-center text-xs text-zinc-400">正在加载待校准图片...</div>
          ) : samples.length === 0 ? (
            <div className="py-12 text-center text-xs text-zinc-500">当前队列暂无图片，可切换上方标签或先在图库中标注</div>
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
              {samples.map((it, idx) => {
                const blur = !localUnblur && isNsfwRating(it.nsfw_rating);
                const rMeta = NSFW_RATING_LABELS[it.nsfw_rating] || NSFW_RATING_LABELS.general;
                const openDetail = () => {
                  setPreviewOverrideId(null);
                  setPreviewIdx(idx);
                };
                return (
                  <div
                    key={it.id}
                    className={`overflow-hidden rounded-xl border bg-zinc-900 ${
                      it.nsfw_manual ? "border-emerald-500/60" : "border-zinc-800"
                    }`}
                  >
                    <div
                      onClick={openDetail}
                      className="group relative h-36 cursor-pointer bg-zinc-950"
                      title="点击放大查看详情（支持 ← / → 翻图，1~4 键标注尺度）"
                    >
                      <img
                        src={thumbUrl(it.id)}
                        loading="lazy"
                        className={`h-full w-full object-cover transition duration-150 ${
                          blur ? "blur-xl brightness-50" : "group-hover:scale-105"
                        }`}
                      />
                      {blur && (
                        <EyeOff className="pointer-events-none absolute left-1/2 top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 text-rose-300" />
                      )}
                      <span
                        className={`pointer-events-none absolute left-1.5 top-1.5 rounded border px-1.5 py-0.5 text-[9px] font-medium ${rMeta.color}`}
                      >
                        {rMeta.label}
                      </span>
                      <span className="pointer-events-none absolute right-1.5 top-1.5 rounded bg-black/75 px-1 py-0.5 font-mono text-[9px] text-zinc-300">
                        {(Number(it.nsfw_score || 0) * 100).toFixed(0)}%
                      </span>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          openDetail();
                        }}
                        className="absolute bottom-1 right-1 flex items-center gap-0.5 rounded bg-black/75 px-1.5 py-0.5 text-[9px] text-zinc-200 hover:bg-indigo-600 hover:text-white"
                        title="放大查看原图与详细信息"
                      >
                        <Maximize2 className="h-2.5 w-2.5" /> 详情
                      </button>
                      {it.nsfw_manual ? (
                        <span className="pointer-events-none absolute bottom-1 left-1 rounded bg-emerald-600/90 px-1.5 py-0.5 text-[9px] font-medium text-white">
                          ✓ 人工
                        </span>
                      ) : null}
                    </div>

                    <div className="space-y-1 p-1.5">
                      <div className="flex items-center justify-between text-[10px] text-zinc-400">
                        <span className="truncate">{CATEGORY_LABELS[it.primary_category] || it.primary_category}</span>
                        {queueMode === "manual" && (
                          <button
                            type="button"
                            onClick={() => clearOneManual(it.id)}
                            className="text-zinc-500 hover:text-rose-400"
                            title="移除此人工标注"
                          >
                            移出
                          </button>
                        )}
                      </div>
                      <div className="grid grid-cols-4 gap-1 text-[10px]">
                        {RATING_BUTTONS.map((b) => {
                          const active = it.nsfw_rating === b.key && !!it.nsfw_manual;
                          return (
                            <button
                              key={b.key}
                              type="button"
                              title={`标为 ${b.label}`}
                              onClick={() => labelOne(it.id, b.key)}
                              className={`rounded py-1 font-medium transition ${
                                active
                                  ? b.activeCls
                                  : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
                              }`}
                            >
                              {b.short}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>

      {/* Built-in High-Z Lightbox so previewing works everywhere (PipelinePage / GalleryPage / even during training) */}
      <LightboxModal
        imageId={
          previewOverrideId ?? (previewIdx !== null && samples[previewIdx] ? samples[previewIdx].id : null)
        }
        onClose={() => {
          setPreviewIdx(null);
          setPreviewOverrideId(null);
        }}
        onPrev={
          previewOverrideId === null && previewIdx !== null && previewIdx > 0
            ? () => setPreviewIdx(previewIdx - 1)
            : undefined
        }
        onNext={
          previewOverrideId === null && previewIdx !== null && previewIdx < samples.length - 1
            ? () => setPreviewIdx(previewIdx + 1)
            : undefined
        }
        onSelectImageId={(id) => {
          const found = samples.findIndex((s) => s.id === id);
          if (found >= 0) {
            setPreviewOverrideId(null);
            setPreviewIdx(found);
          } else {
            setPreviewOverrideId(id);
          }
        }}
        onStatusChanged={(id, st) => {
          setSamples((prev) => prev.map((it) => (it.id === id ? { ...it, user_status: st } : it)));
          onTrained?.();
        }}
        onNsfwChanged={(id, rating) => {
          setSamples((prev) =>
            prev.map((it) => (it.id === id ? { ...it, nsfw_rating: rating, nsfw_manual: 1 } : it))
          );
          loadStatus();
          onTrained?.();
        }}
        onCategoryChanged={(id, cat) => {
          setSamples((prev) => prev.map((it) => (it.id === id ? { ...it, primary_category: cat } : it)));
          onTrained?.();
        }}
      />
    </>
  );
};
