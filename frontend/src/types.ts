export interface TagItem {
  id?: number;
  name: string;
  zh_name: string;
  namespace: string;
  score?: number;
  source?: string;
  count?: number;
}

export interface DuplicateMember {
  id: number;
  path: string;
  directory: string;
  filename: string;
  rel_month: string;
  source_type: string;
  file_size: number;
  width: number;
  height: number;
  real_ext: string;
  is_primary_in_dup: number;
  user_status: string;
  mtime: number;
  is_current: boolean;
  match_type: "exact" | "visual" | string;
}

export interface ImageItem {
  id: number;
  path: string;
  filename: string;
  rel_month: string;
  source_type: string;
  file_size: number;
  mtime: number;
  real_ext: string;
  width: number;
  height: number;
  aspect_ratio: number;
  is_animated: number;
  frame_count: number;
  has_exif: number;
  has_ai_meta: number;
  dup_group_id: number;
  dup_count: number;
  is_primary_in_dup: number;
  corrupted: number;
  entropy: number;
  sharpness: number;
  edge_density: number;
  bloat_ratio: number;
  info_score: number;
  waste_score: number;
  aesthetic_score: number;
  primary_category: string;
  category_manual?: boolean;
  nsfw_rating: "general" | "sensitive" | "questionable" | "explicit" | string;
  nsfw_score: number;
  nsfw_medium: string;
  nsfw_manual?: boolean;
  cluster_id: number;
  user_status: "unreviewed" | "keep" | "trash" | "ignore" | string;
  ocr_text: string;
  compressed?: number;
  orig_file_size?: number;
  compressed_at?: number;
  compress_note?: string;
  paired_video_path?: string;
  paired_video_size?: number;
  paired_video_exists?: boolean;
  paired_video_name?: string;
  paired_video_ext?: string;
  search_score?: number;
  cluster_sim?: number;
  tags?: TagItem[];
  duplicates?: DuplicateMember[];
}

export const SOURCE_TYPE_LABELS: Record<string, string> = {
  ori: "NTQQ原图",
  thumb: "NTQQ缩略图",
  emoji: "NTQQ表情",
  video_cover: "QQ视频目录",
  legacy_group2: "旧版群图Group2",
  legacy_group: "旧版群图Group",
  legacy_c2c: "旧版私聊C2C",
  legacy_thumb: "旧版缩略图",
  other: "普通目录",
};

export const FORMAT_LABELS: Record<string, string> = {
  jpg: "JPG",
  png: "PNG",
  webp: "WebP",
  gif: "GIF",
  bmp: "BMP",
  tiff: "TIFF",
  avif: "AVIF",
  heic: "HEIC",
  other: "其他",
};

export const FORMAT_FILTER_OPTIONS = ["jpg", "png", "webp", "gif", "bmp", "tiff", "avif", "other"] as const;

export interface LaneState {
  lane?: string;
  job_id: string | null;
  kind: string;
  status: "idle" | "running" | "paused" | "done" | "error" | "cancelled";
  progress: {
    stage?: string;
    message?: string;
    done?: number;
    total?: number;
    speed?: number;
    speed_mb_s?: number;
    replaced?: number;
    skipped?: number;
    orig_bytes?: number;
    new_bytes?: number;
    saved_bytes?: number;
    skipped_reasons?: Record<string, number>;
    skipped_samples?: Array<{
      id: number;
      filename: string;
      path: string;
      real_ext: string;
      width: number;
      height: number;
      orig_bytes: number;
      new_bytes: number;
      saving_ratio: number;
      ssim: number;
      min_block_ssim: number;
      psnr: number;
      reason: string;
    }>;
    auto_tagged_counts?: Record<string, number>;
  };
  result?: any;
  error?: string | null;
}

export interface JobState extends LaneState {
  any_running?: boolean;
  active_count?: number;
  memory?: {
    rss_mb: number;
    private_mb: number;
  };
  lanes?: {
    gpu: LaneState;
    cpu: LaneState;
    download: LaneState;
  };
}

export interface SampleItem {
  id: number;
  project_id: number;
  file_path: string;
  crop_box: [number, number, number, number];
  use_fg_mask: number;
}

export interface SampleProject {
  id: number;
  name: string;
  description: string;
  target_tag: string;
  items: SampleItem[];
  pos_count: number;
  neg_count: number;
}

export const EDITABLE_CATEGORIES = [
  "photo",
  "anime_art",
  "cg_3d",
  "screenshot_chat",
  "screenshot_doc",
  "game",
  "meme",
  "ad_promo",
  "junk_tiny",
] as const;

export const CATEGORY_LABELS: Record<string, string> = {
  photo: "实拍照片",
  anime_art: "二次元/插画",
  cg_3d: "3D/游戏CG",
  screenshot_chat: "聊天/软件截图",
  screenshot_doc: "干货/文档资料",
  game: "游戏画面",
  meme: "表情包/梗图",
  ad_promo: "广告/二维码",
  junk_tiny: "小图碎片",
  uncategorized: "待分类",
};

export const NSFW_RATING_LABELS: Record<string, { label: string; color: string }> = {
  general: { label: "全年龄", color: "bg-emerald-500/20 text-emerald-300 border-emerald-500/30" },
  sensitive: { label: "微擦边", color: "bg-amber-500/20 text-amber-300 border-amber-500/30" },
  questionable: { label: "高擦边 R15", color: "bg-orange-500/20 text-orange-300 border-orange-500/30" },
  explicit: { label: "NSFW R18", color: "bg-rose-500/20 text-rose-300 border-rose-500/30" },
};

export const NSFW_MEDIUM_LABELS: Record<string, string> = {
  "2d_anime": "二次元插画",
  "2.5d_cg": "3D/CG渲染",
  "3d_photo": "三次元实拍",
  none: "无",
};

export const STATUS_LABELS: Record<string, { label: string; color: string }> = {
  unreviewed: { label: "未审", color: "bg-zinc-700/70 text-zinc-200" },
  keep: { label: "保留", color: "bg-emerald-600/85 text-white" },
  trash: { label: "待删", color: "bg-rose-600/85 text-white" },
  ignore: { label: "忽略", color: "bg-zinc-600/80 text-zinc-300" },
};

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(idx === 0 ? 0 : idx === 1 ? 1 : 2)} ${units[idx]}`;
}

export function isNsfwRating(rating?: string): boolean {
  return rating === "questionable" || rating === "explicit";
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : String(n);
}

/** Format Unix timestamp (seconds) as local "YYYY-MM-DD HH:mm:ss". */
export function formatMtime(mtime?: number | null): string {
  if (!mtime || !Number.isFinite(mtime) || mtime <= 86400) return "-";
  const d = new Date(mtime * 1000);
  if (Number.isNaN(d.getTime())) return "-";
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
}

/** Format Unix timestamp (seconds) as local "YYYY-MM-DD". */
export function formatMtimeShort(mtime?: number | null): string {
  if (!mtime || !Number.isFinite(mtime) || mtime <= 86400) return "-";
  const d = new Date(mtime * 1000);
  if (Number.isNaN(d.getTime())) return "-";
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
}

/** Format a modification-time span for cluster / duplicate group cards. */
export interface CompressTarget {
  mode: "ids" | "filter";
  ids?: number[];
  filter?: Record<string, any>;
  count: number;
  totalBytes?: number;
  summary: string;
}

export interface ClusterBatchFocus {
  minClusterId: number;
  maxClusterId: number;
  nClusters: number;
  clustered: number;
  summary: string;
  message?: string;
}

export function formatMtimeRange(minMtime?: number | null, maxMtime?: number | null): string {
  const sMax = formatMtimeShort(maxMtime);
  const sMin = formatMtimeShort(minMtime);
  if (sMax === "-" && sMin === "-") return "-";
  if (sMin === "-" || sMin === sMax) return sMax;
  if (sMax === "-") return sMin;
  return `${sMin} ~ ${sMax}`;
}
