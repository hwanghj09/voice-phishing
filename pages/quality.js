const digitNames = '영일이삼사오육칠팔구';
const places = ['', '십', '백', '천'];
const groups = ['', '만', '억', '조', '경'];
const nativeOnes = ['', '한', '두', '세', '네', '다섯', '여섯', '일곱', '여덟', '아홉'];
const nativeTens = ['', '열', '스물', '서른', '마흔', '쉰', '예순', '일흔', '여든', '아흔'];
const sentenceSegmenter = new Intl.Segmenter('ko', { granularity: 'sentence' });

function readDigits(digits) {
  return Array.from(digits, digit => digitNames[Number(digit)]).join('');
}

function readInteger(digits) {
  if (digits === '0') return digitNames[0];
  if (digits.startsWith('0') || digits.length > groups.length * 4) return readDigits(digits);
  const result = [];
  for (let end = digits.length, group = 0; end > 0; end -= 4, group += 1) {
    const block = digits.slice(Math.max(0, end - 4), end);
    const spoken = Array.from(block, (value, index) => {
      const digit = Number(value);
      const place = block.length - index - 1;
      if (!digit) return '';
      return (digit === 1 && place ? '' : digitNames[digit]) + places[place];
    }).join('');
    if (spoken) result.unshift((group === 1 && spoken === '일' && end <= 4 ? '' : spoken) + groups[group]);
  }
  return result.join(' ');
}

function readCount(value) {
  if (value === 20) return '스무';
  return nativeTens[Math.floor(value / 10)] + nativeOnes[value % 10];
}

function readHour(digits) {
  const hour = Number(digits);
  return hour >= 1 && hour <= 12 ? readCount(hour) : readInteger(String(hour));
}

function readMonth(digits) {
  const month = Number(digits);
  if (month === 6) return '유';
  if (month === 10) return '시';
  return readInteger(String(month));
}

// Bound the counter and its ending so 개 in 개월 and 시 in 시즌 stay untouched.
const unitEnding = /^(?:입니다|이에요|예요|이죠|이서|(?:으로|에게|에서|쯤에?|부터|까지|에)[는도만]?|[은는이가을를의엔도씩만로와과])?(?=$|[\s\d\p{P}])/u;

function readUnit(match, digits, unit, index, input) {
  const tail = input.slice(index + match.length);
  const monthPart = unit === '월' && /^[초중말]/.test(tail);
  if (!unitEnding.test(monthPart ? tail.slice(1) : tail)) return match;
  const count = Number(digits);
  let spoken;
  if (unit === '월') {
    if (count < 1 || count > 12) return match;
    spoken = readMonth(digits);
  } else if (unit === '시' || unit === '시반') {
    spoken = readHour(digits);
  } else {
    spoken = count ? readCount(count) : digitNames[0];
  }
  return `${spoken} ${unit === '시반' ? '시 반' : unit}${monthPart || /^\d/.test(tail) ? ' ' : ''}`;
}

export function normalizeKorean(text) {
  return text.normalize('NFC')
    .replace(/[０-９]/g, digit => String(digit.charCodeAt(0) - 0xFF10))
    .replace(/(?<![\dA-Za-z])([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?(?![\d:])/g,
      (_, hour, minute, second) => {
        const clock = `${readHour(hour)} 시`;
        if (minute === '00' && !second) return clock;
        return `${clock} ${readInteger(String(Number(minute)))} 분${second ? ` ${readInteger(String(Number(second)))} 초` : ''}`;
      })
    .replace(/(?<![\dA-Za-z])([1-9]\d{3})[./-][ \t]*(0?[1-9]|1[0-2])[./-][ \t]*(0?[1-9]|[12]\d|3[01])(?![\d/-]|\.\d)/g,
      (_, year, month, day) => `${readInteger(year)} 년 ${readMonth(month)} 월 ${readInteger(String(Number(day)))} 일`)
    .replace(/(?<![\dA-Za-z.+-])(\d{1,2})[ \t]*(시간|시반|시|월|개|명|장|권|대|잔|마리|살|병|그릇|송이|켤레|봉지|가지)/g, readUnit)
    .replace(/(?<![\dA-Za-z.])([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?![\dA-Za-z])/g,
      (_, sign, whole, fraction) => `${sign === '-' ? '마이너스 ' : sign === '+' ? '플러스 ' : ''}${readInteger(whole.replaceAll(',', ''))}${fraction ? ` 점 ${readDigits(fraction)}` : ''}`)
    .replace(/\s*%/g, ' 퍼센트');
}

export function speechGroups(text, limit = 80) {
  const paragraphs = normalizeKorean(text).split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  return paragraphs.flatMap(paragraph => {
    const segments = [...sentenceSegmenter.segment(paragraph)];
    return segments.flatMap(({ segment }, index) => {
      let remaining = segment.trim();
      const chunks = [];
      while (remaining.length > limit) {
        const head = remaining.slice(0, limit + 1);
        const punctuation = [...head.matchAll(/[,;:，、；：]/g)].at(-1)?.index ?? -1;
        const space = head.lastIndexOf(' ');
        const boundary = punctuation >= limit / 2 ? punctuation + 1 : space > 0 ? space : limit;
        chunks.push({ text: remaining.slice(0, boundary).trim(), pause: punctuation + 1 === boundary ? 0.1 : 0.05 });
        remaining = remaining.slice(boundary).trim();
      }
      if (remaining) {
        const emphatic = /[?!？！]["'”’」』)]*$/.test(remaining);
        const pause = index === segments.length - 1 ? 0.31 : emphatic ? 0.21 : 0.17;
        chunks.push({ text: remaining, pause });
      }
      return chunks;
    });
  });
}

function meanPower(samples, start, end) {
  let sum = 0;
  for (let index = start; index < end; index += 1) sum += samples[index] ** 2;
  return sum / (end - start);
}

// RNNoise processes 10 ms frames at 48 kHz. Keep 160 ms around speech
// for consonants, then fade to silence over another 60 ms.
function speechEnvelope(active, minimumFrames, label) {
  const gain = new Float32Array(active.length);
  let speech = 0;
  let run = 0;
  for (let i = 0; i < active.length; i++) {
    run = active[i] ? run + 1 : 0;
    if (run < 3) continue;
    speech += run === 3 ? 3 : 1;
    for (let j = Math.max(0, i - 24); j <= Math.min(i + 22, gain.length - 1); j++) {
      const distance = Math.max(i - 2 - j, j - i);
      gain[j] = Math.max(gain[j], Math.min(1, (22 - distance) / 6));
    }
  }
  if (speech < minimumFrames) {
    throw new Error(label + '에서 말소리를 찾기 어렵습니다. 마이크 가까이에서 다시 녹음해 주세요.');
  }
  return gain;
}

export function applySpeechEnvelope(samples, gain) {
  const output = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const position = i * gain.length / samples.length;
    const frame = Math.floor(position);
    const next = gain[frame + 1] ?? gain[frame];
    output[i] = samples[i] * (gain[frame] + (next - gain[frame]) * (position - frame));
  }
  return output;
}

// Symmetric half-band low-pass filter for 48 -> 24 kHz. Even taps
// except the center are zero. Centering avoids shifting the speech.
const halfBand = Array.from({ length: 10 }, (_, i) => {
  const n = i * 2 + 1;
  const window = 0.54 + 0.46 * Math.cos(Math.PI * n / 20);
  return window * Math.sin(Math.PI * n / 2) / (Math.PI * n);
});

// Check only internal pauses well away from speech. Digital padding before
// or after a noisy recording is not evidence of a quiet room.
function cleanReference(samples, size, active, gain) {
  const quiet = [], speech = [];
  const last = Math.min(active.lastIndexOf(1), Math.floor(samples.length / size) - 1);
  for (let i = active.indexOf(1); i <= last; i++) {
    if (!active[i] && gain[i] !== 0) continue;
    const power = meanPower(samples, i * size, (i + 1) * size);
    (active[i] ? speech : quiet).push(power);
  }
  if (quiet.length < 20 || speech.length < 15) return false;
  const level = values => values.sort((a, b) => a - b)[Math.floor(values.length * 0.75)];
  const noise = level(quiet);
  return noise <= 0.002 ** 2 && level(speech) > noise * 10 ** 3.5;
}

export function cleanSpeech(samples, rnnoise, isReference) {
  const size = rnnoise.frameSize;
  const count = Math.ceil(samples.length / size);
  const active = new Uint8Array(count);
  const audible = new Uint8Array(count);
  const frame = new Float32Array(size);
  const filtered = new Float32Array(count * size + 40);
  const state = rnnoise.createDenoiseState();
  try {
    // Flush the two frames of model latency, including the last partial frame.
    for (let i = 0; i < count + 2; i++) {
      for (let j = 0; j < size; j++) frame[j] = (samples[i * size + j] ?? 0) * 32768;
      const probability = state.processFrame(frame);
      if (i < 2) continue;
      const power = meanPower(frame, 0, size);
      active[i - 2] = probability >= 0.6 && power >= 50 ** 2;
      audible[i - 2] = power >= 16 ** 2;
      filtered.set(frame, 20 + (i - 2) * size);
    }
  } finally {
    state.destroy();
  }
  const gain = speechEnvelope(active, isReference ? 15 : 6, isReference ? '기준 음성' : '변환할 발화');
  if (isReference && cleanReference(samples, size, active, gain)) {
    // Keep detection and pause fades, but avoid filtering clean harmonics.
    filtered.fill(0);
    for (let i = 0; i < samples.length; i++) filtered[20 + i] = samples[i] * 32768;
  }
  const audio = new Float32Array(Math.ceil(samples.length / 2));
  for (let i = 0; i < audio.length; i++) {
    const center = 20 + i * 2;
    let value = 0.5 * filtered[center];
    for (let j = 0; j < halfBand.length; j++) {
      const offset = 2 * j + 1;
      value += halfBand[j] * (filtered[center - offset] + filtered[center + offset]);
    }
    audio[i] = value / 32768;
  }
  const cleaned = applySpeechEnvelope(audio, gain);
  if (!isReference) {
    // The decoder can fill short pauses inside the VAD padding. Fade only
    // its output, keeping 90 ms on each side of even faint consonants.
    let last = -1;
    for (let i = 0; i <= count; i++) {
      if (i < count && !audible[i]) continue;
      for (let j = last + 10; j <= i - 10; j++) {
        const distance = Math.min(j - last, i - j);
        gain[j] = Math.min(gain[j], Math.max(0, (13 - distance) / 4));
      }
      last = i;
    }
  }
  return { audio: cleaned, gain };
}

function selectClips(samples, rate, maxSeconds, selection) {
  const frameSize = Math.round(rate * 0.02);
  const power = [];
  const saturated = [];
  for (let start = 0; start < samples.length; start += frameSize) {
    const end = Math.min(samples.length, start + frameSize);
    power.push(meanPower(samples, start, end));
    let clipped = 0;
    for (let i = start; i < end; i++) if (Math.abs(samples[i]) >= 0.999) clipped++;
    saturated.push(clipped > (end - start) * 0.01);
  }
  const clean = power.filter((_, i) => !saturated[i]);
  const sorted = (clean.length ? clean : power.slice()).sort((left, right) => left - right);
  const quiet = sorted[Math.floor(sorted.length * 0.2)];
  const strong = sorted[Math.floor(sorted.length * 0.9)];
  const floor = Math.max(0.0015 ** 2, strong / 120, Math.min(quiet * 5, strong / 7));
  const activity = power.map(value => value > floor ? 1 : 0);
  if (activity.reduce((total, active) => total + active, 0) * frameSize < rate * 0.35) {
    throw new Error('기준 음성에서 또렷한 소리를 찾기 어렵습니다. 마이크 가까이에서 다시 녹음해 주세요.');
  }

  const window = Math.min(activity.length, Math.floor(maxSeconds * rate / frameSize));
  // Prefer intact speech over saturated peaks when the recording is long.
  const scores = activity.map((active, i) => saturated[i] ? -1 : active);
  let score = scores.slice(0, window).reduce((total, value) => total + value, 0);
  let highest = score;
  let best = 0;
  for (let end = window; end < activity.length; end += 1) {
    score += scores[end] - scores[end - window];
    if (score > highest) {
      highest = score;
      best = end - window + 1;
    }
  }

  // If every spoken frame clipped, never select an empty window instead.
  if (highest <= 0) best = Math.min(activity.length - window, Math.max(0, activity.indexOf(1) - 8));
  function extract(first, last) {
    const selected = activity.slice(first, last);
    const minimum = Math.min(3 * rate, samples.length);
    let start = Math.max(first, first + selected.indexOf(1) - 8) * frameSize;
    const end = Math.min(samples.length, last * frameSize,
      Math.max(start + minimum, (first + selected.lastIndexOf(1) + 9) * frameSize));
    start = Math.min(start, end - minimum);
    const clip = samples.subarray(start, end);
    const peak = clip.reduce((highestSample, value) => Math.max(highestSample, Math.abs(value)), 0);
    return peak < 0.2 ? clip.map(value => value * Math.min(3, 0.4 / peak)) : clip;
  }

  const clips = [extract(best, best + window)];
  if (selection === 'prompts' && highest > 0) {
    // Keep the densest take as a fallback. Try up to two other parts of
    // the recording, excluding quiet, clipped and nearly identical windows.
    const separation = Math.ceil(0.5 * rate / frameSize);
    const starts = [best];
    const last = activity.length - window;
    for (const start of [0, last, Math.round(last / 2)]) {
      if (starts.length >= 3) break;
      if (starts.some(previous => Math.abs(start - previous) < separation)) continue;
      const region = scores.slice(start, start + window);
      if (region.includes(-1) || region.reduce((sum, n) => sum + n, 0) < highest * 0.8) continue;
      clips.push(extract(start, start + window));
      starts.push(start);
    }
  }
  // Use disjoint sections for speaker analysis. A quiet or distorted tail
  // must not dilute a clean prompt, even when the recording is long.
  function addSections(first, last) {
    const count = Math.ceil((last - first) / window);
    for (let i = 0; i < count; i++) {
      const begin = first + Math.round(i * (last - first) / count);
      const end = first + Math.round((i + 1) * (last - first) / count);
      if (Math.min(end * frameSize, samples.length) - begin * frameSize < 3 * rate) continue;
      const section = scores.slice(begin, end);
      if (section.includes(-1) || section.reduce((sum, value) => sum + value, 0) < section.length * 0.5) continue;
      clips.push(extract(begin, end));
    }
  }
  if (selection === 'sections') {
    addSections(0, best);
    addSections(best + window, activity.length);
  }
  return clips;
}

export function referenceClips(samples, rate) {
  return selectClips(samples, rate, 10, 'sections');
}

export function voiceReference(samples, rate, maxSeconds = 10) {
  return selectClips(samples, rate, maxSeconds, 'primary')[0];
}

export function decoderPrompts(samples, rate) {
  return samples.length <= 6 * rate ? [samples] : selectClips(samples, rate, 6, 'prompts');
}

// Each S3 token spans two mel frames (40 ms). Pad only the encoder input
// so the two representations agree even when an utterance ends mid-frame.
export function completeTokenFrames(samples, rate) {
  const size = Math.round(rate / 25);
  if (samples.length % size === 0) return samples;
  const padded = new Float32Array(Math.ceil(samples.length / size) * size);
  padded.set(samples);
  return padded;
}

export async function representativePrompt(candidates, score) {
  let best = candidates[0];
  if (candidates.length === 1) return best;
  let highest = -Infinity;
  for (const clip of candidates) {
    const similarity = await score(clip);
    if (Number.isFinite(similarity) && similarity > highest) {
      best = clip;
      highest = similarity;
    }
  }
  return best;
}

// The second decoder prompt can include more speech without lengthening the
// six-second prompt. Leave the source utterance and its pauses untouched.
export function compactReference(samples, rate) {
  const step = Math.round(rate * 0.02);
  const energy = [];
  for (let start = 0; start + step <= samples.length; start += step) {
    energy.push(meanPower(samples, start, start + step));
  }
  const power = energy.slice().sort((a, b) => a - b);
  const floor = Math.max(0.0015 ** 2, power[Math.floor(power.length * 0.9)] / 500);
  const clips = [];
  let start = 0;
  let last = -1;
  for (let i = 0; i < energy.length; i++) {
    if (energy[i] <= floor) continue;
    if (last >= 0 && i - last > 20) {
      clips.push(samples.slice(start, (last + 6) * step));
      start = (i - 5) * step;
    }
    last = i;
  }
  if (!clips.length) return samples;
  clips.push(samples.slice(start));
  const length = clips.reduce((n, clip) => n + clip.length, 0);
  if (length < 3 * rate) return samples;
  const result = new Float32Array(length);
  let offset = 0;
  for (const [i, clip] of clips.entries()) {
    result.set(fadeEdges(clip, rate, i > 0, i < clips.length - 1), offset);
    offset += clip.length;
  }
  return result;
}

export function speakerSimilarity(reference, candidate) {
  let dot = 0, a = 0, b = 0;
  for (let i = 0; i < reference.length; i++) {
    dot += reference[i] * candidate[i];
    a += reference[i] ** 2;
    b += candidate[i] ** 2;
  }
  return dot / Math.sqrt(a * b);
}

// Score the same portions of every candidate. The speaker encoder accepts
// at most ten seconds, so divide evenly to avoid a tiny final window.
export function comparisonRanges(samples, rate) {
  const count = Math.ceil(samples.length / (10 * rate));
  const step = Math.round(rate * 0.04);
  const ranges = [];
  for (let i = 0; i < count; i++) {
    const start = Math.floor(i * samples.length / count);
    const end = Math.floor((i + 1) * samples.length / count);
    let active = 0;
    for (let j = start; j + step <= end; j += step) {
      if (meanPower(samples, j, j + step) >= 0.002 ** 2) active++;
    }
    if (active >= 6 && end - start >= 0.5 * rate) ranges.push({ start, end, active });
  }
  return ranges;
}

export async function bestTimbre(samples, rate, candidates, render, score) {
  const ranges = comparisonRanges(samples, rate);
  const frames = ranges.reduce((sum, range) => sum + range.active, 0);
  let best;
  for (const name of candidates) {
    const pcm = render(name);
    if (pcm.length !== samples.length || !pcm.every(Number.isFinite)) continue;
    if (!frames) return { pcm, score: -Infinity };
    let total = 0;
    for (const { start, end, active } of ranges) {
      total += active * await score(pcm.subarray(start, end));
    }
    const similarity = Number.isFinite(total) ? total / frames : -Infinity;
    // Put the prior default first so it wins ties and unavailable scores.
    if (!best || similarity > best.score) best = { pcm, score: similarity };
  }
  return best ?? { pcm: samples, score: -Infinity };
}

// Pool directions, keeping the primary embedding's scale. A louder take
// should not outweigh a longer recording of the same speaker.
export function poolSpeakers(primary, sections) {
  const norm = Math.hypot(...primary);
  if (!norm || !Number.isFinite(norm)) return;
  const sum = primary.slice();
  for (const { vector, weight } of sections) {
    const gain = weight * norm / Math.hypot(...vector);
    if (!Number.isFinite(gain)) continue;
    for (let i = 0; i < sum.length; i++) sum[i] += vector[i] * gain;
  }
  const scale = norm / Math.hypot(...sum);
  if (Number.isFinite(scale)) primary.set(sum.map(value => value * scale));
}

// Estimate the typical pitch and its central range in semitones. On each
// 50 ms frame use the first strong autocorrelation peak to avoid octaves.
export function pitchProfile(samples, rate) {
  const stride = Math.max(1, Math.round(rate / 6000));
  const down = new Float32Array(Math.floor(samples.length / stride));
  for (let i = 0; i < down.length; i++) {
    for (let j = 0; j < stride; j++) down[i] += samples[i * stride + j] / stride;
  }
  const hz = rate / stride;
  const size = Math.round(hz * 0.05);
  const minLag = Math.floor(hz / 450);
  const maxLag = Math.ceil(hz / 65);
  const correlation = new Float32Array(maxLag + 2);
  const pitches = [];
  for (let start = 0; start + size <= down.length; start += Math.round(size / 2)) {
    const frame = down.subarray(start, start + size);
    const mean = frame.reduce((sum, x) => sum + x, 0) / size;
    const centered = frame.map(x => x - mean);
    if (meanPower(centered, 0, size) < 0.002 ** 2) continue;
    for (let lag = minLag - 1; lag <= maxLag + 1; lag++) {
      let cross = 0, power = 0;
      for (let i = lag; i < size; i++) {
        const a = centered[i], b = centered[i - lag];
        cross += a * b;
        power += a * a + b * b;
      }
      correlation[lag] = 2 * cross / power;
    }
    const threshold = Math.max(0.7, 0.9 * Math.max(...correlation));
    for (let lag = minLag; lag <= maxLag; lag++) {
      const peak = correlation[lag];
      if (peak >= threshold && peak > correlation[lag - 1] && peak >= correlation[lag + 1]) {
        // Interpolate the peak so one sample of lag cannot trigger a pitch shift.
        const left = peak - correlation[lag - 1], right = peak - correlation[lag + 1];
        const offset = 0.5 * (left - right) / (left + right);
        pitches.push(12 * Math.log2(hz / (lag + offset)));
        break;
      }
    }
  }
  if (pitches.length < 8) return null;
  pitches.sort((a, b) => a - b);
  const quantile = q => pitches[Math.floor(q * pitches.length)];
  return { center: quantile(0.5), range: quantile(0.8) - quantile(0.2) };
}

export function preservesPitch(target, before, after) {
  if (!target || !before) return true;
  if (!after) return false;
  // Allow one semitone of variation between takes of the same utterance.
  return ['center', 'range'].every(key =>
    Math.abs(target[key] - after[key]) <= Math.abs(target[key] - before[key]) + 1);
}

// S3TokenizerV2 packs eight quantized features (0, 1, 2) into each ID.
// Nearby IDs need not sound alike. Compare the eight features separately.
function tokenCost(a, b) {
  let cost = 0;
  for (let i = 0; i < 8; i++) {
    cost += Math.abs(a % 3 - b % 3);
    a = Math.floor(a / 3);
    b = Math.floor(b / 3);
  }
  return cost;
}

// Align two renderings of the same 25 Hz token sequence. A small shift at
// a consonant is normal, but matching a different syllable further away isn't.
export function speechDistance(expected, observed) {
  const n = expected.length;
  const m = observed.length;
  if (!n || !m || Math.abs(n - m) > 2) return Infinity;
  const valid = id => Number.isInteger(Number(id)) && id >= 0 && id < 6561;
  if (!expected.every(valid) || !observed.every(valid)) return Infinity;
  const gap = 5;
  let previous = new Float64Array(m + 1).fill(Infinity);
  let current = new Float64Array(m + 1);
  for (let j = 0; j <= Math.min(m, 2); j++) previous[j] = j * gap;
  for (let i = 1; i <= n; i++) {
    current.fill(Infinity);
    if (i <= 2) current[0] = i * gap;
    for (let j = Math.max(1, i - 2); j <= Math.min(m, i + 2); j++) {
      const cost = tokenCost(Number(expected[i - 1]), Number(observed[j - 1]));
      current[j] = Math.min(previous[j - 1] + cost, previous[j] + gap, current[j - 1] + gap);
    }
    [previous, current] = [current, previous];
  }
  return previous[m] / Math.max(n, m);
}

export function preservesSpeech(expected, before, after) {
  const baseline = speechDistance(expected, before);
  const candidate = speechDistance(expected, after);
  // Allow small re-encoding differences (0.4 of 16 units per frame).
  if (!Number.isFinite(baseline) || !Number.isFinite(candidate) || candidate > baseline + 0.4) return false;
  // A short missing word can disappear in a long average. Also check
  // overlapping one-second windows with more tolerance for local variation.
  const window = 25;
  if (expected.length <= window) return true;
  for (let end = window; ; end = Math.min(end + 12, expected.length)) {
    const start = end - window;
    const target = expected.slice(start, end);
    const original = speechDistance(target, before.slice(start, end));
    if (speechDistance(target, after.slice(start, end)) > original + 1) return false;
    if (end === expected.length) return true;
  }
}

// Move the whole utterance by one interval, preserving its pitch contour.
// A wide spread can indicate octave jumps or multiple voices.
export function pitchShift(target, current, strength) {
  if (strength === 'original' || !target || !current || target.range > 9 || current.range > 9) return 0;
  const gap = target.center - current.center;
  if (!Number.isFinite(gap) || Math.abs(gap) < 0.5) return 0;
  const strong = strength === 'strong';
  const limit = strong ? 2.5 : 1.5;
  return Math.max(-limit, Math.min(limit, gap * (strong ? 0.8 : 0.5)));
}

// Broad bands avoid following individual harmonics or specific vowels.
const toneBands = [180, 400, 900, 2000, 4500];

function bandpass(samples, rate, frequency) {
  const omega = 2 * Math.PI * frequency / rate;
  const alpha = Math.sin(omega) / (2 * 1.2); // Q = 1.2
  const gain = alpha / (1 + alpha);
  const feedback = 2 * Math.cos(omega) / (1 + alpha);
  const decay = (1 - alpha) / (1 + alpha);
  const band = new Float32Array(samples.length);
  let y1 = 0, y2 = 0;
  for (let i = 0; i < samples.length; i++) {
    const y = gain * (samples[i] - (samples[i - 2] ?? 0)) + feedback * y1 - decay * y2;
    band[i] = y;
    y2 = y1;
    y1 = y;
  }
  return band;
}

export function voiceProfile(samples, rate) {
  const size = Math.round(rate * 0.04);
  const frames = [];
  for (let start = 0; start + size <= samples.length; start += size) {
    const power = meanPower(samples, start, start + size);
    frames.push({ start, power });
  }
  const audible = frames.filter(frame => frame.power >= 0.002 ** 2).sort((a, b) => a.power - b.power);
  if (audible.length < 12) return null;
  const strong = audible[Math.floor(audible.length * 0.9)].power;
  const active = audible.filter(frame => frame.power >= strong / 100);
  if (active.length < 12) return null;
  const bands = toneBands.map(frequency => {
    const band = bandpass(samples, rate, frequency);
    const ratios = active.map(({ start, power }) => meanPower(band, start, start + size) / power);
    ratios.sort((a, b) => a - b);
    return 10 * Math.log10(Math.max(1e-6, ratios[Math.floor(ratios.length / 2)]));
  });

  // Time only internal breaks. A single hesitation or a long interruption
  // isn't enough to establish the speaker's usual phrasing.
  const pauses = [];
  let previous = -1;
  for (const [i, frame] of frames.entries()) {
    if (frame.power < Math.max(strong / 500, 0.002 ** 2)) continue;
    const gap = i - previous - 1;
    if (previous >= 0 && gap >= 3 && gap <= 22) pauses.push(gap * 0.04);
    previous = i;
  }
  pauses.sort((a, b) => a - b);
  const mid = Math.floor(pauses.length / 2);
  const pause = pauses.length >= 2 ? (pauses[mid] + pauses[pauses.length - 1 - mid]) / 2 : null;
  const level = q => 10 * Math.log10(active[Math.floor(q * active.length)].power);
  const center = level(0.5);
  const contrast = level(0.8) - level(0.2);
  const levels = frames.map(({ power }) =>
    power >= Math.max(strong / 100, 0.002 ** 2) ? 10 * Math.log10(power) - center : 0);
  return { bands, pause, contrast, levels };
}

export function pauseLength(base, typical) {
  if (!typical || base <= 0.05) return base;
  const sentence = Math.min(0.45, 0.17 + (typical - 0.17) * 0.65);
  return base < 0.17 ? sentence * base / 0.17 : sentence + base - 0.17;
}

// Count only very quiet edges, so generated silence doesn't double a pause.
export function edgeSilence(samples, rate, leading) {
  const step = Math.round(rate * 0.01);
  let quiet = 0;
  while (quiet + step <= samples.length && quiet < rate * 0.5) {
    const start = leading ? quiet : samples.length - quiet - step;
    if (meanPower(samples, start, start + step) >= 0.001 ** 2) break;
    quiet += step;
  }
  return quiet;
}

export function matchTone(samples, rate, target, strength = 'original') {
  if (!target) return samples;
  const current = voiceProfile(samples, rate);
  if (!current) return samples;
  const result = samples.slice();
  const limit = { emphasis: 0, original: 2, balanced: 3, strong: 4 }[strength];
  for (const [i, frequency] of toneBands.entries()) {
    const difference = target.bands[i] - current.bands[i];
    if (!limit || Math.abs(difference) < 0.5) continue;
    const db = Math.max(-limit, Math.min(limit, difference * limit / 4));
    const gain = 10 ** (db / 20) - 1;
    const band = bandpass(samples, rate, frequency);
    for (let j = 0; j < result.length; j++) result[j] += gain * band[j];
  }
  // Adjust stresses already present in this utterance. Interpolate gains
  // between frame centers, leaving very quiet frames at unity.
  const difference = target.contrast - current.contrast;
  if (current.contrast >= 2 && Math.abs(difference) >= 1) {
    const slope = Math.max(-0.3, Math.min(0.3, 0.5 * difference / current.contrast));
    const gains = current.levels.map(db => 10 ** (Math.max(-2, Math.min(2, slope * db)) / 20));
    const size = Math.round(rate * 0.04);
    for (let i = 0; i < result.length; i++) {
      const pos = Math.min(gains.length - 1, Math.max(0, i / size - 0.5));
      const left = Math.floor(pos);
      result[i] *= gains[left] + (pos - left) * (gains[Math.ceil(pos)] - gains[left]);
    }
  }
  const scale = Math.sqrt(meanPower(samples, 0, samples.length) / meanPower(result, 0, result.length));
  if (!Number.isFinite(scale)) return samples;
  for (let i = 0; i < result.length; i++) result[i] *= scale;
  return result;
}

export function peakScale(samples) {
  let peak = 0;
  for (const value of samples) peak = Math.max(peak, Math.abs(value));
  return peak > 0.96 ? 0.96 / peak : 1;
}

export function quietCuts(samples, rate) {
  const count = Math.ceil(samples.length / (rate * 8));
  const radius = Math.round(rate * 0.4);
  const step = Math.round(rate * 0.01);
  const cuts = [0];
  for (let index = 1; index < count; index += 1) {
    const midpoint = Math.round(index * samples.length / count);
    let best = midpoint;
    let smallest = Infinity;
    for (let offset = -radius; offset <= radius; offset += step) {
      const point = midpoint + offset;
      const power = meanPower(samples, point - step, point + step);
      const score = power + (Math.abs(offset) / radius) * 0.000005;
      if (score < smallest) {
        smallest = score;
        best = point;
      }
    }
    cuts.push(best);
  }
  cuts.push(samples.length);
  return cuts;
}

export function fadeEdges(samples, rate, fadeIn, fadeOut) {
  const width = Math.min(Math.floor(samples.length / 2), Math.round(rate * 0.008));
  for (let index = 0; index < width; index += 1) {
    const gain = index / width;
    if (fadeIn) samples[index] *= gain;
    if (fadeOut) samples[samples.length - 1 - index] *= gain;
  }
  return samples;
}
