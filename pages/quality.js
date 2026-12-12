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

export function normalizeKorean(text) {
  return text.normalize('NFC')
    .replace(/[０-９]/g, digit => String(digit.charCodeAt(0) - 0xFF10))
    .replace(/(?<![\dA-Za-z])([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?(?![\d:])/g,
      (_, hour, minute, second) => `${readHour(hour)} 시 ${readInteger(String(Number(minute)))} 분${second ? ` ${readInteger(String(Number(second)))} 초` : ''}`)
    .replace(/(?<![\dA-Za-z])([1-9]\d{3})[./-](0?[1-9]|1[0-2])[./-](0?[1-9]|[12]\d|3[01])(?![\d./-])/g,
      (_, year, month, day) => `${readInteger(year)} 년 ${({ 6: '유', 10: '시' })[Number(month)] || readInteger(String(Number(month)))} 월 ${readInteger(String(Number(day)))} 일`)
    .replace(/(?<![\dA-Za-z.])(0?6|10)[ \t]*월(?=$|[\s\d.,!?…]|(?:부터|까지|[은는이가을를에의엔])(?![가-힣]))/g,
      (match, month, index, input) => `${Number(month) === 6 ? '유' : '시'} 월${/\d/.test(input[index + match.length] ?? '') ? ' ' : ''}`)
    .replace(/(?<![\dA-Za-z.+-])(\d{1,2})[ \t]*(시간|시|개|명|장|권|대|잔|마리|살)(?=$|[\s\d.,!?…]|(?:에게|에서|부터|까지|[은는이가을를에도씩])(?=$|[\s.,!?…]))/g,
      (_, value, unit) => {
        const count = Number(value);
        const spoken = unit === '시' ? readHour(value) : count ? readCount(count) : digitNames[0];
        return `${spoken} ${unit}`;
      })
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

export function voiceReference(samples, rate) {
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

  const window = Math.min(activity.length, Math.floor(10 * rate / frameSize));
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
  const selected = activity.slice(best, best + window);
  const padding = Math.round(rate * 0.16);
  const minimum = Math.min(3 * rate, samples.length);
  let start = Math.max(best * frameSize, (best + selected.indexOf(1)) * frameSize - padding);
  const end = Math.min(samples.length, (best + window) * frameSize,
    Math.max(start + minimum, (best + selected.lastIndexOf(1) + 1) * frameSize + padding));
  start = Math.min(start, end - minimum);

  const clip = samples.subarray(start, end);
  const peak = clip.reduce((highestSample, value) => Math.max(highestSample, Math.abs(value)), 0);
  return peak < 0.2 ? clip.map(value => value * Math.min(3, 0.4 / peak)) : clip;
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
