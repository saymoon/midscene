/**
 * Visual template matching for pure-vision devices (iOS, Android).
 *
 * Provides two operations used by AbstractInterface cache methods:
 *   1. cropPatchFromScreenshot – extract a small image "anchor" around a point
 *   2. findPatchInScreenshot   – locate that anchor in a later screenshot
 *
 * The matching algorithm is Normalized Cross-Correlation (NCC) on grayscale
 * raw pixel buffers, implemented in pure JS with no native OpenCV dependency.
 * Image decoding/encoding is handled by `sharp` (already a project dependency).
 */

import { getDebug } from '../logger';
import getSharp from './get-sharp';

const debug = getDebug('visual-match');

// ─── Public types ───────────────────────────────────────────────────────────

export interface VisualMatchRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface CropPatchResult {
  /** Base64-encoded JPEG of the cropped patch (with data URI header) */
  patchBase64: string;
  /** Width of the patch in pixels */
  patchWidth: number;
  /** Height of the patch in pixels */
  patchHeight: number;
  /** The rect that was actually cropped (clamped to image bounds) */
  rect: VisualMatchRect;
}

export interface VisualMatchResult {
  found: boolean;
  /** Center X of the best match (in screenshot pixel coords) */
  x: number;
  /** Center Y of the best match (in screenshot pixel coords) */
  y: number;
  /** NCC confidence score 0.0 – 1.0 */
  confidence: number;
  /** Bounding rect of the matched region */
  rect: VisualMatchRect;
}

// ─── Configuration ──────────────────────────────────────────────────────────

/** Default patch size (half-width/height from center) in pixels */
const DEFAULT_PATCH_HALF_SIZE = 40; // → 80×80 patch

/** Default NCC confidence threshold below which we report "not found" */
const DEFAULT_CONFIDENCE_THRESHOLD = 0.85;

/**
 * Optional search region expansion factor around the cached position.
 * 1.0 means search a region 3× the patch size centered on the old position.
 * Set to a large value (or Infinity) to search the full screenshot.
 */
const SEARCH_REGION_EXPANSION = 2.0;

// ─── Core: Crop ─────────────────────────────────────────────────────────────

/**
 * Crop a square image patch centered at (centerX, centerY) from a screenshot.
 *
 * @param screenshotBase64 Full screenshot as data-URI base64
 * @param centerX          Center X in the screenshot's pixel coordinate space
 * @param centerY          Center Y in the screenshot's pixel coordinate space
 * @param halfSize         Half the patch edge length (default 40 → 80×80)
 * @returns Cropped patch as base64 and its metadata
 */
export async function cropPatchFromScreenshot(
  screenshotBase64: string,
  centerX: number,
  centerY: number,
  halfSize: number = DEFAULT_PATCH_HALF_SIZE,
): Promise<CropPatchResult> {
  const startMs = Date.now();
  const Sharp = await getSharp();

  const imgBuffer = base64ToBuffer(screenshotBase64);
  const meta = await Sharp(imgBuffer).metadata();
  const imgW = meta.width!;
  const imgH = meta.height!;

  // Clamp the crop region to stay within image bounds
  const left = Math.max(0, Math.round(centerX - halfSize));
  const top = Math.max(0, Math.round(centerY - halfSize));
  const right = Math.min(imgW, Math.round(centerX + halfSize));
  const bottom = Math.min(imgH, Math.round(centerY + halfSize));
  const width = right - left;
  const height = bottom - top;

  if (width <= 0 || height <= 0) {
    throw new Error(
      `cropPatchFromScreenshot: zero-area patch at (${centerX}, ${centerY}) in ${imgW}×${imgH} image`,
    );
  }

  const patchBuffer = await Sharp(imgBuffer)
    .extract({ left, top, width, height })
    .jpeg({ quality: 90 })
    .toBuffer();

  const patchBase64 = `data:image/jpeg;base64,${patchBuffer.toString('base64')}`;

  debug(
    'cropPatch: center=(%d,%d) rect=%dx%d cost=%dms',
    centerX,
    centerY,
    width,
    height,
    Date.now() - startMs,
  );

  return {
    patchBase64,
    patchWidth: width,
    patchHeight: height,
    rect: { left, top, width, height },
  };
}

// ─── Core: Match ────────────────────────────────────────────────────────────

/**
 * Find a cached image patch inside a new screenshot using NCC template matching.
 *
 * @param screenshotBase64   New full screenshot as data-URI base64
 * @param patchBase64        The cached patch image as data-URI base64
 * @param threshold          Minimum NCC confidence to consider a hit (default 0.85)
 * @param previousRect       Optional hint from the cache about where the element was last seen.
 *                           When supplied, only a region around this position is searched first.
 * @returns Match result with coordinates and confidence
 */
export async function findPatchInScreenshot(
  screenshotBase64: string,
  patchBase64: string,
  threshold: number = DEFAULT_CONFIDENCE_THRESHOLD,
  previousRect?: VisualMatchRect,
): Promise<VisualMatchResult> {
  const startMs = Date.now();
  const Sharp = await getSharp();

  // Decode both images to single-channel (grayscale) raw pixel buffers
  const screenshotBuf = base64ToBuffer(screenshotBase64);
  const patchBuf = base64ToBuffer(patchBase64);

  const screenshotRaw = await Sharp(screenshotBuf)
    .greyscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const patchRaw = await Sharp(patchBuf)
    .greyscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const sW = screenshotRaw.info.width;
  const sH = screenshotRaw.info.height;
  const tW = patchRaw.info.width;
  const tH = patchRaw.info.height;

  if (tW > sW || tH > sH) {
    debug('patch (%d×%d) larger than screenshot (%d×%d)', tW, tH, sW, sH);
    return notFound();
  }

  // Determine search region (either around previous position or full image)
  let searchLeft = 0;
  let searchTop = 0;
  let searchRight = sW - tW;
  let searchBottom = sH - tH;

  if (previousRect) {
    const expandX = Math.round(tW * SEARCH_REGION_EXPANSION);
    const expandY = Math.round(tH * SEARCH_REGION_EXPANSION);
    searchLeft = Math.max(0, previousRect.left - expandX);
    searchTop = Math.max(0, previousRect.top - expandY);
    searchRight = Math.min(
      sW - tW,
      previousRect.left + previousRect.width + expandX,
    );
    searchBottom = Math.min(
      sH - tH,
      previousRect.top + previousRect.height + expandY,
    );
  }

  // Pre-compute template mean and std deviation for NCC
  const tData = patchRaw.data;
  const tLen = tW * tH;
  let tSum = 0;
  for (let i = 0; i < tLen; i++) tSum += tData[i];
  const tMean = tSum / tLen;

  let tVarSum = 0;
  for (let i = 0; i < tLen; i++) {
    const d = tData[i] - tMean;
    tVarSum += d * d;
  }
  const tStd = Math.sqrt(tVarSum / tLen);

  if (tStd < 1e-6) {
    debug('template has near-zero variance (uniform color), aborting match');
    return notFound();
  }

  // Slide the template across the search region and compute NCC
  const sData = screenshotRaw.data;
  let bestNCC = -1;
  let bestX = 0;
  let bestY = 0;

  // Use step size for speed: skip every N pixels in the first pass
  const step = tW >= 60 ? 2 : 1;

  for (let sy = searchTop; sy <= searchBottom; sy += step) {
    for (let sx = searchLeft; sx <= searchRight; sx += step) {
      const ncc = computeNCC(sData, sW, sx, sy, tData, tW, tH, tMean, tStd);
      if (ncc > bestNCC) {
        bestNCC = ncc;
        bestX = sx;
        bestY = sy;
      }
    }
  }

  // If we used a step > 1, refine around the best match at pixel resolution
  if (step > 1 && bestNCC > threshold * 0.8) {
    const refineRange = step + 1;
    for (
      let sy = Math.max(searchTop, bestY - refineRange);
      sy <= Math.min(searchBottom, bestY + refineRange);
      sy++
    ) {
      for (
        let sx = Math.max(searchLeft, bestX - refineRange);
        sx <= Math.min(searchRight, bestX + refineRange);
        sx++
      ) {
        const ncc = computeNCC(sData, sW, sx, sy, tData, tW, tH, tMean, tStd);
        if (ncc > bestNCC) {
          bestNCC = ncc;
          bestX = sx;
          bestY = sy;
        }
      }
    }
  }

  const costMs = Date.now() - startMs;

  if (bestNCC < threshold) {
    debug(
      'match NOT found: bestNCC=%.4f < threshold=%.2f, cost=%dms',
      bestNCC,
      threshold,
      costMs,
    );
    return notFound(bestNCC);
  }

  const resultRect: VisualMatchRect = {
    left: bestX,
    top: bestY,
    width: tW,
    height: tH,
  };

  debug(
    'match FOUND: ncc=%.4f at (%d,%d) %dx%d, cost=%dms',
    bestNCC,
    bestX,
    bestY,
    tW,
    tH,
    costMs,
  );

  return {
    found: true,
    x: bestX + Math.round(tW / 2),
    y: bestY + Math.round(tH / 2),
    confidence: bestNCC,
    rect: resultRect,
  };
}

// ─── Internals ──────────────────────────────────────────────────────────────

/**
 * Compute Normalized Cross-Correlation between a region in `src` starting
 * at (sx, sy) and the full template `tpl`.
 */
function computeNCC(
  src: Buffer,
  srcWidth: number,
  sx: number,
  sy: number,
  tpl: Buffer,
  tplW: number,
  tplH: number,
  tplMean: number,
  tplStd: number,
): number {
  const len = tplW * tplH;

  // Compute source region mean
  let sSum = 0;
  for (let ty = 0; ty < tplH; ty++) {
    const srcRowOffset = (sy + ty) * srcWidth + sx;
    const tplRowOffset = ty * tplW;
    for (let tx = 0; tx < tplW; tx++) {
      sSum += src[srcRowOffset + tx];
    }
  }
  const sMean = sSum / len;

  // Compute NCC numerator and source std
  let crossSum = 0;
  let sVarSum = 0;
  for (let ty = 0; ty < tplH; ty++) {
    const srcRowOffset = (sy + ty) * srcWidth + sx;
    const tplRowOffset = ty * tplW;
    for (let tx = 0; tx < tplW; tx++) {
      const sd = src[srcRowOffset + tx] - sMean;
      const td = tpl[tplRowOffset + tx] - tplMean;
      crossSum += sd * td;
      sVarSum += sd * sd;
    }
  }

  const sStd = Math.sqrt(sVarSum / len);
  if (sStd < 1e-6) return 0; // uniform region

  return crossSum / (len * sStd * tplStd);
}

/** Strip data-URI header and decode to Buffer */
function base64ToBuffer(dataUri: string): Buffer {
  const marker = ';base64,';
  const idx = dataUri.indexOf(marker);
  const raw = idx >= 0 ? dataUri.slice(idx + marker.length) : dataUri;
  return Buffer.from(raw, 'base64');
}

function notFound(confidence = 0): VisualMatchResult {
  return {
    found: false,
    x: 0,
    y: 0,
    confidence,
    rect: { left: 0, top: 0, width: 0, height: 0 },
  };
}
