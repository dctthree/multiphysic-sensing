"use client";

import { useEffect, useMemo, useState } from "react";

type Pair = [number, number];
type QueryMode = "fusion" | "image" | "wave" | "cloud";

type ModalityPack = {
  image: Pair;
  wave: Pair;
  cloud: Pair;
  event: Pair;
};

type Availability = {
  image: boolean;
  wave: boolean;
  cloud: boolean;
};

type MemoryItem = {
  id: number;
  step: number;
  task: number;
  phase: number;
  vectors: ModalityPack;
  availability: Availability;
  score: number;
  novelty: number;
  uncertainty: number;
  disagreement: number;
  risk: number;
  quality: number;
  retrievals: number;
  count: number;
  prototype: boolean;
};

type StreamEvent = {
  id: number;
  task: number;
  phase: number;
  vectors: ModalityPack;
  availability: Availability;
  score: number;
  novelty: number;
  uncertainty: number;
  disagreement: number;
  risk: number;
  quality: number;
  written: boolean;
  noisy: boolean;
};

type RetrievedItem = MemoryItem & {
  similarity: number;
  imageSimilarity: number;
  waveSimilarity: number;
  cloudSimilarity: number;
};

type HistoryPoint = {
  step: number;
  image: number;
  wave: number;
  cloud: number;
  fusion: number;
  baselineRetention: number;
  memoryRetention: number;
};

type SimulationState = {
  step: number;
  baselineSkills: number[];
  memorySkills: number[];
  baselineMax: number[];
  memoryMax: number[];
  memory: MemoryItem[];
  events: StreamEvent[];
  retrieved: RetrievedItem[];
  history: HistoryPoint[];
  writes: number;
  queries: number;
  hits: number;
  consolidations: number;
  crossModalHits: number;
  lastMessage: string;
};

const TASKS = [
  {
    key: "A",
    name: "工况 A",
    detail: "表面裂纹",
    context: "钢板 · 视觉占优",
    color: "#2457d6",
    pale: "#eaf0fb",
    image: [0.22, 0.29] as Pair,
    wave: [0.34, 0.25] as Pair,
    cloud: [0.24, 0.38] as Pair,
  },
  {
    key: "B",
    name: "工况 B",
    detail: "近表面裂纹",
    context: "壁厚变化 · 波形占优",
    color: "#e5645c",
    pale: "#fbe9e5",
    image: [0.7, 0.3] as Pair,
    wave: [0.79, 0.26] as Pair,
    cloud: [0.67, 0.41] as Pair,
  },
  {
    key: "C",
    name: "工况 C",
    detail: "腐蚀与变形",
    context: "复杂曲面 · 点云占优",
    color: "#2b8c82",
    pale: "#e7f3f0",
    image: [0.48, 0.73] as Pair,
    wave: [0.57, 0.69] as Pair,
    cloud: [0.51, 0.82] as Pair,
  },
];

const MODALITIES = [
  { key: "image" as const, label: "图像", short: "IMG", color: "#2457d6" },
  { key: "wave" as const, label: "波形", short: "SIG", color: "#e5645c" },
  { key: "cloud" as const, label: "点云", short: "3D", color: "#2b8c82" },
];

const QUERY_MODES: { key: QueryMode; label: string; note: string }[] = [
  { key: "fusion", label: "融合查询", note: "三模态＋工况" },
  { key: "image", label: "仅图像", note: "由纹理联想全部事件" },
  { key: "wave", label: "仅波形", note: "由回波联想全部事件" },
  { key: "cloud", label: "仅点云", note: "由几何联想全部事件" },
];

const PHASE_LENGTH = 90;
const TOTAL_STEPS = PHASE_LENGTH * 4;
const PHASES = [
  { label: "A · 初始域", task: 0, note: "建立首批多模态事件" },
  { label: "B · 新工况", task: 1, note: "壁厚变化引发分布漂移" },
  { label: "C · 新缺陷", task: 2, note: "加入腐蚀与几何变化" },
  { label: "A′ · 再遇见", task: 0, note: "单模态线索唤醒旧事件" },
];

const clamp = (value: number, min = 0, max = 1) =>
  Math.min(max, Math.max(min, value));

const seeded = (step: number, salt = 0) => {
  const value = Math.sin(step * 12.9898 + salt * 78.233) * 43758.5453;
  return value - Math.floor(value);
};

const distance = (a: Pair, b: Pair) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const vectorSimilarity = (a: Pair, b: Pair) =>
  clamp(1 - distance(a, b) / 1.08);
const round1 = (value: number) => Math.round(value * 10) / 10;

function phaseAt(step: number) {
  return Math.min(3, Math.floor(step / PHASE_LENGTH));
}

function taskAt(step: number) {
  return PHASES[phaseAt(step)].task;
}

function mean(values: number[]) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function averageForgetting(current: number[], maxima: number[]) {
  const learned = maxima
    .map((value, index) => ({ value, index }))
    .filter(({ value }) => value >= 45);
  if (!learned.length) return 0;
  return mean(
    learned.map((item) => Math.max(0, item.value - current[item.index])),
  );
}

function addJitter(center: Pair, step: number, salt: number, amount = 0.13): Pair {
  return [
    clamp(center[0] + (seeded(step, salt) - 0.5) * amount),
    clamp(center[1] + (seeded(step, salt + 1) - 0.5) * amount),
  ];
}

function fusedEventVector(
  vectors: Omit<ModalityPack, "event">,
  availability: Availability,
): Pair {
  const active = MODALITIES.filter((item) => availability[item.key]).map(
    (item) => vectors[item.key],
  );
  if (!active.length) return [0.5, 0.5];
  return [
    mean(active.map((item) => item[0])),
    mean(active.map((item) => item[1])),
  ];
}

function buildEvent(
  step: number,
  task: number,
  phase: number,
  previous: SimulationState,
): StreamEvent {
  const source = TASKS[task];
  const revisitShift: Pair = phase === 3 ? [0.04, 0.075] : [0, 0];
  const noisy = seeded(step, 90) > 0.93;
  const missingIndex = seeded(step, 91) > 0.88 ? Math.floor(seeded(step, 92) * 3) : -1;
  const availability: Availability = {
    image: missingIndex !== 0,
    wave: missingIndex !== 1,
    cloud: missingIndex !== 2,
  };
  const rawVectors = {
    image: addJitter(
      [source.image[0] + revisitShift[0], source.image[1] + revisitShift[1]],
      step,
      11,
      noisy ? 0.2 : 0.13,
    ),
    wave: addJitter(
      [source.wave[0] + revisitShift[0], source.wave[1] + revisitShift[1]],
      step,
      21,
      noisy ? 0.21 : 0.14,
    ),
    cloud: addJitter(
      [source.cloud[0] + revisitShift[0], source.cloud[1] + revisitShift[1]],
      step,
      31,
      noisy ? 0.19 : 0.12,
    ),
  };
  const vectors: ModalityPack = {
    ...rawVectors,
    event: fusedEventVector(rawVectors, availability),
  };

  const nearest = previous.memory.length
    ? Math.min(
        ...previous.memory.map((item) => distance(vectors.event, item.vectors.event)),
      )
    : 0.82;
  const novelty = clamp(
    nearest * 1.38 +
      Math.max(0, 0.2 - (step % PHASE_LENGTH) * 0.011) +
      seeded(step, 41) * 0.06,
  );
  const missingPenalty = Object.values(availability).filter(Boolean).length < 3 ? 0.08 : 0;
  const uncertainty = clamp(
    (100 - previous.memorySkills[task]) / 108 +
      seeded(step, 42) * 0.1 +
      missingPenalty +
      (phase === 3 ? 0.04 : 0),
  );
  const pairwise = [
    distance(vectors.image, vectors.wave),
    distance(vectors.image, vectors.cloud),
    distance(vectors.wave, vectors.cloud),
  ];
  const disagreement = clamp(mean(pairwise) * 1.22 + seeded(step, 43) * 0.09);
  const highRisk = seeded(step, 44) > 0.74;
  const risk = clamp(
    highRisk ? 0.76 + seeded(step, 45) * 0.22 : 0.25 + seeded(step, 46) * 0.34,
  );
  const quality = clamp(0.9 - missingPenalty - (noisy ? 0.27 : 0) + seeded(step, 47) * 0.08);
  const diversity = clamp(nearest * 1.25);
  const score = clamp(
    novelty * 0.3 +
      uncertainty * 0.22 +
      disagreement * 0.18 +
      risk * 0.22 +
      diversity * 0.08 -
      (noisy ? 0.1 : 0),
  );

  return {
    id: step + 1,
    task,
    phase,
    vectors,
    availability,
    score,
    novelty,
    uncertainty,
    disagreement,
    risk,
    quality,
    written: false,
    noisy,
  };
}

function similarity(
  event: StreamEvent,
  item: MemoryItem,
  mode: QueryMode,
): RetrievedItem {
  const imageSimilarity = vectorSimilarity(event.vectors.image, item.vectors.image);
  const waveSimilarity = vectorSimilarity(event.vectors.wave, item.vectors.wave);
  const cloudSimilarity = vectorSimilarity(event.vectors.cloud, item.vectors.cloud);
  const eventSimilarity = vectorSimilarity(event.vectors.event, item.vectors.event);
  const availableScores = [
    event.availability.image && item.availability.image ? imageSimilarity : null,
    event.availability.wave && item.availability.wave ? waveSimilarity : null,
    event.availability.cloud && item.availability.cloud ? cloudSimilarity : null,
  ].filter((value): value is number => value !== null);
  const modalityMean = availableScores.length ? mean(availableScores) : eventSimilarity;

  let score =
    mode === "fusion"
      ? 0.54 * modalityMean + 0.34 * eventSimilarity
      : 0.68 * (mode === "image"
          ? imageSimilarity
          : mode === "wave"
            ? waveSimilarity
            : cloudSimilarity) +
        0.24 * eventSimilarity;
  score += event.task === item.task ? 0.08 : 0;
  score += event.phase === 3 && item.task === 0 ? 0.05 : 0;
  score += item.prototype ? 0.02 : 0;

  return {
    ...item,
    similarity: clamp(score),
    imageSimilarity,
    waveSimilarity,
    cloudSimilarity,
  };
}

function modalityPerformance(skills: number[]) {
  return {
    image: clamp((skills[0] * 0.62 + skills[1] * 0.23 + skills[2] * 0.15) / 100) * 100,
    wave: clamp((skills[0] * 0.2 + skills[1] * 0.64 + skills[2] * 0.16) / 100) * 100,
    cloud: clamp((skills[0] * 0.16 + skills[1] * 0.22 + skills[2] * 0.62) / 100) * 100,
    fusion: clamp((mean(skills) + 6) / 100) * 100,
  };
}

function createInitialState(): SimulationState {
  return {
    step: 0,
    baselineSkills: [18, 18, 18],
    memorySkills: [18, 18, 18],
    baselineMax: [18, 18, 18],
    memoryMax: [18, 18, 18],
    memory: [],
    events: [],
    retrieved: [],
    history: [
      {
        step: 0,
        image: 18,
        wave: 18,
        cloud: 18,
        fusion: 24,
        baselineRetention: 100,
        memoryRetention: 100,
      },
    ],
    writes: 0,
    queries: 0,
    hits: 0,
    consolidations: 0,
    crossModalHits: 0,
    lastMessage: "等待多模态检测流开始",
  };
}

function consolidate(memory: MemoryItem[]) {
  if (memory.length < 5) return { memory, merged: false };
  let bestPair: [number, number] | null = null;
  let bestDistance = Number.POSITIVE_INFINITY;

  for (let i = 0; i < memory.length; i += 1) {
    for (let j = i + 1; j < memory.length; j += 1) {
      if (memory[i].task !== memory[j].task) continue;
      const currentDistance = distance(
        memory[i].vectors.event,
        memory[j].vectors.event,
      );
      if (currentDistance < bestDistance) {
        bestDistance = currentDistance;
        bestPair = [i, j];
      }
    }
  }
  if (!bestPair) return { memory, merged: false };

  const [firstIndex, secondIndex] = bestPair;
  const first = memory[firstIndex];
  const second = memory[secondIndex];
  const totalCount = first.count + second.count;
  const mergePair = (a: Pair, b: Pair): Pair => [
    (a[0] * first.count + b[0] * second.count) / totalCount,
    (a[1] * first.count + b[1] * second.count) / totalCount,
  ];
  const merged: MemoryItem = {
    ...first,
    vectors: {
      image: mergePair(first.vectors.image, second.vectors.image),
      wave: mergePair(first.vectors.wave, second.vectors.wave),
      cloud: mergePair(first.vectors.cloud, second.vectors.cloud),
      event: mergePair(first.vectors.event, second.vectors.event),
    },
    availability: {
      image: first.availability.image || second.availability.image,
      wave: first.availability.wave || second.availability.wave,
      cloud: first.availability.cloud || second.availability.cloud,
    },
    score: Math.max(first.score, second.score),
    quality: Math.max(first.quality, second.quality),
    risk: Math.max(first.risk, second.risk),
    retrievals: first.retrievals + second.retrievals,
    count: totalCount,
    prototype: true,
  };

  return {
    memory: memory
      .filter((_, index) => index !== firstIndex && index !== secondIndex)
      .concat(merged),
    merged: true,
  };
}

function advance(
  previous: SimulationState,
  threshold: number,
  capacity: number,
  topK: number,
  queryMode: QueryMode,
): SimulationState {
  if (previous.step >= TOTAL_STEPS) return previous;
  const step = previous.step;
  const phase = phaseAt(step);
  const task = taskAt(step);
  const event = buildEvent(step, task, phase, previous);

  const retrieved = previous.memory
    .map((item) => similarity(event, item, queryMode))
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, topK);
  const retrievalHit =
    retrieved.length > 0 &&
    retrieved[0].task === task &&
    retrieved[0].similarity >= 0.58;
  const crossModalHit = retrievalHit && queryMode !== "fusion";
  const averageSimilarity = retrieved.length
    ? mean(retrieved.map((item) => item.similarity))
    : 0;

  let memory = previous.memory
    .map((item) =>
      retrieved.some((result) => result.id === item.id)
        ? { ...item, retrievals: item.retrievals + 1 }
        : item,
    )
    .slice(0, capacity);

  let written = false;
  if (event.score >= threshold || event.risk >= 0.92) {
    const candidate: MemoryItem = {
      ...event,
      step,
      retrievals: 0,
      count: 1,
      prototype: false,
    };
    memory.push(candidate);
    if (memory.length > capacity) {
      memory = memory
        .map((item) => ({
          item,
          retention:
            item.score * 0.38 +
            item.risk * 0.22 +
            item.quality * 0.14 +
            Math.min(0.16, item.retrievals * 0.014) +
            (item.prototype ? 0.08 : 0) +
            (item.id / (step + 1)) * 0.02,
        }))
        .sort((a, b) => b.retention - a.retention)
        .slice(0, capacity)
        .map(({ item }) => item);
    }
    written = memory.some((item) => item.id === candidate.id);
  }

  let consolidations = previous.consolidations;
  let consolidated = false;
  if ((step + 1) % 60 === 0) {
    const result = consolidate(memory);
    memory = result.memory;
    consolidated = result.merged;
    if (consolidated) consolidations += 1;
  }

  const coverage = [0, 1, 2].map((taskIndex) =>
    Math.min(1, memory.filter((item) => item.task === taskIndex).length / 4),
  );
  const baselineSkills = previous.baselineSkills.map((skill, index) => {
    if (index === task) {
      const rate = phase === 3 ? 0.025 : 0.034;
      return clamp(skill + rate * (97 - skill), 0, 99);
    }
    const wasLearned = previous.baselineMax[index] >= 45;
    return clamp(skill - (wasLearned ? 0.15 : 0.015), 8, 99);
  });
  const memorySkills = previous.memorySkills.map((skill, index) => {
    if (index === task) {
      const recallBoost = retrievalHit ? 0.017 * averageSimilarity : 0;
      const rate = (phase === 3 ? 0.034 : 0.03) + recallBoost;
      return clamp(skill + rate * (97 - skill), 0, 99);
    }
    const wasLearned = previous.memoryMax[index] >= 45;
    const protectedDecay = 0.055 * (1 - coverage[index] * 0.72);
    const rehearsal = coverage[index] > 0 && step % 5 === index ? 0.025 : 0;
    return clamp(
      skill - (wasLearned ? protectedDecay : 0.01) + rehearsal,
      8,
      99,
    );
  });
  const baselineMax = previous.baselineMax.map((value, index) =>
    Math.max(value, baselineSkills[index]),
  );
  const memoryMax = previous.memoryMax.map((value, index) =>
    Math.max(value, memorySkills[index]),
  );
  const baselineRetention =
    100 - averageForgetting(baselineSkills, baselineMax);
  const memoryRetention =
    100 - averageForgetting(memorySkills, memoryMax);
  const modality = modalityPerformance(memorySkills);
  const nextStep = step + 1;
  const shouldRecord = nextStep % 3 === 0 || nextStep === TOTAL_STEPS;
  const history = shouldRecord
    ? previous.history.concat({
        step: nextStep,
        ...modality,
        baselineRetention,
        memoryRetention,
      })
    : previous.history;

  let lastMessage = written
    ? `事件 #${event.id} 越过门控，图像、波形和点云作为一个事件写入`
    : `事件 #${event.id} 未达门控，仅完成当前推理`;
  if (retrievalHit) {
    lastMessage =
      queryMode === "fusion"
        ? `事件 #${event.id} 唤醒 ${retrieved.length} 条相似多模态记忆`
        : `${QUERY_MODES.find((item) => item.key === queryMode)?.label}线索唤醒 ${retrieved.length} 条完整历史事件`;
  }
  if (consolidated) {
    lastMessage = "离线巩固：同类事件合并为跨模态原型";
  }
  if (nextStep === TOTAL_STEPS) {
    lastMessage = "完整周期结束：切换查询模态或参数后可重置复验";
  }

  return {
    step: nextStep,
    baselineSkills,
    memorySkills,
    baselineMax,
    memoryMax,
    memory,
    events: previous.events.concat({ ...event, written }).slice(-42),
    retrieved,
    history,
    writes: previous.writes + (written ? 1 : 0),
    queries: previous.queries + (retrieved.length ? 1 : 0),
    hits: previous.hits + (retrievalHit ? 1 : 0),
    consolidations,
    crossModalHits: previous.crossModalHits + (crossModalHit ? 1 : 0),
    lastMessage,
  };
}

function MiniLine({ values, color }: { values: number[]; color: string }) {
  const points = values
    .slice(-22)
    .map((value, index, source) => {
      const x = source.length <= 1 ? 0 : (index / (source.length - 1)) * 66;
      return `${x},${clamp(24 - value * 0.22, 2, 24)}`;
    })
    .join(" ");
  return (
    <svg className="mini-line" viewBox="0 0 66 26" aria-hidden="true">
      <polyline points={points || "0,22 66,22"} stroke={color} />
    </svg>
  );
}

function LineChart({
  history,
  series,
  ariaLabel,
}: {
  history: HistoryPoint[];
  series: {
    key: keyof HistoryPoint;
    label: string;
    color: string;
    dash?: boolean;
  }[];
  ariaLabel: string;
}) {
  const width = 520;
  const height = 190;
  const left = 38;
  const right = 10;
  const top = 12;
  const bottom = 28;
  const chartWidth = width - left - right;
  const chartHeight = height - top - bottom;
  const pointsFor = (key: keyof HistoryPoint) =>
    history
      .map((point) => {
        const x = left + (Number(point.step) / TOTAL_STEPS) * chartWidth;
        const y = top + (1 - clamp(Number(point[key]) / 100)) * chartHeight;
        return `${x},${y}`;
      })
      .join(" ");

  return (
    <svg
      className="line-chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={ariaLabel}
    >
      {[0, 25, 50, 75, 100].map((tick) => {
        const y = top + (1 - tick / 100) * chartHeight;
        return (
          <g key={tick}>
            <line x1={left} x2={width - right} y1={y} y2={y} />
            <text x={left - 8} y={y + 4}>
              {tick}
            </text>
          </g>
        );
      })}
      {[0, 90, 180, 270, 360].map((tick) => {
        const x = left + (tick / TOTAL_STEPS) * chartWidth;
        return (
          <g key={tick}>
            <line
              className="phase-line"
              x1={x}
              x2={x}
              y1={top}
              y2={height - bottom}
            />
            <text x={x} y={height - 8} textAnchor="middle">
              {tick}
            </text>
          </g>
        );
      })}
      {series.map((item) => (
        <polyline
          key={String(item.key)}
          className={item.dash ? "series-line dashed" : "series-line"}
          points={pointsFor(item.key)}
          stroke={item.color}
        />
      ))}
    </svg>
  );
}

function Waveform({ event, memory = false }: { event?: StreamEvent | MemoryItem; memory?: boolean }) {
  const id = event?.id ?? 0;
  const amplitude = event?.vectors.wave[1] ?? 0.28;
  const points = Array.from({ length: memory ? 28 : 64 }).map((_, index, source) => {
    const x = (index / (source.length - 1)) * 220;
    const envelope = Math.exp(-Math.pow((index - source.length * 0.58) / 10, 2));
    const carrier = Math.sin(index * (0.55 + (event?.vectors.wave[0] ?? 0.3)));
    const noise = (seeded(id + index, 201) - 0.5) * 4;
    const y = 42 - carrier * envelope * (12 + amplitude * 24) + noise;
    return `${x},${y}`;
  });
  return (
    <svg className="waveform" viewBox="0 0 220 84" role="img" aria-label="模拟检测波形">
      {[18, 42, 66].map((y) => (
        <line key={y} x1="0" x2="220" y1={y} y2={y} />
      ))}
      <polyline points={points.join(" ")} />
      <line className="gate-line" x1="126" x2="126" y1="5" y2="79" />
    </svg>
  );
}

function ImagePatch({ event }: { event?: StreamEvent | MemoryItem }) {
  const id = event?.id ?? 0;
  const risk = event?.risk ?? 0.42;
  return (
    <div className="image-patch" role="img" aria-label="模拟工业表面图像">
      {Array.from({ length: 7 }).map((_, index) => (
        <i
          key={index}
          style={{
            left: `${7 + seeded(id + index, 301) * 84}%`,
            top: `${8 + seeded(id + index, 302) * 82}%`,
            opacity: 0.18 + seeded(id, index) * 0.36,
          }}
        />
      ))}
      <span
        className="crack-trace"
        style={{
          transform: `rotate(${-18 + risk * 45}deg) scaleY(${0.7 + risk * 0.5})`,
        }}
      />
      <b>ROI {event ? `#${String(event.id).padStart(3, "0")}` : "—"}</b>
    </div>
  );
}

function PointCloud({ event, compact = false }: { event?: StreamEvent | MemoryItem; compact?: boolean }) {
  const id = event?.id ?? 0;
  const depth = event?.vectors.cloud[1] ?? 0.4;
  return (
    <div
      className={`point-cloud ${compact ? "compact" : ""}`}
      role="img"
      aria-label="模拟局部点云"
    >
      {Array.from({ length: compact ? 22 : 54 }).map((_, index) => {
        const x = 5 + seeded(id + index, 401) * 90;
        const baseY = 24 + seeded(id + index, 402) * 54;
        const dent = Math.exp(-Math.pow((x - 56) / 18, 2)) * depth * 20;
        return (
          <i
            key={index}
            style={{
              left: `${x}%`,
              top: `${baseY + dent}%`,
              opacity: 0.35 + seeded(index, id + 403) * 0.6,
            }}
          />
        );
      })}
      {!compact && <b>局部几何 · {event ? "已配准" : "等待事件"}</b>}
    </div>
  );
}

function MetricRow({
  label,
  value,
  color,
  values,
}: {
  label: string;
  value: number;
  color: string;
  values: number[];
}) {
  return (
    <div className="metric-row">
      <div>
        <span>{label}</span>
        <strong style={{ color }}>{round1(value)}%</strong>
      </div>
      <MiniLine values={values} color={color} />
    </div>
  );
}

function SourceLink({
  href,
  title,
  note,
}: {
  href: string;
  title: string;
  note: string;
}) {
  return (
    <a className="source-link" href={href} target="_blank" rel="noreferrer">
      <span>{title}</span>
      <small>{note}</small>
      <b aria-hidden="true">↗</b>
    </a>
  );
}

export default function Home() {
  const [simulation, setSimulation] = useState<SimulationState>(createInitialState);
  const [running, setRunning] = useState(false);
  const [threshold, setThreshold] = useState(0.5);
  const [capacity, setCapacity] = useState(48);
  const [topK, setTopK] = useState(3);
  const [speed, setSpeed] = useState(180);
  const [queryMode, setQueryMode] = useState<QueryMode>("fusion");
  const [showSources, setShowSources] = useState(false);

  useEffect(() => {
    if (!running || simulation.step >= TOTAL_STEPS) return;
    const timer = window.setTimeout(() => {
      setSimulation((current) =>
        advance(current, threshold, capacity, topK, queryMode),
      );
      if (simulation.step + 1 >= TOTAL_STEPS) setRunning(false);
    }, speed);
    return () => window.clearTimeout(timer);
  }, [
    running,
    simulation.step,
    threshold,
    capacity,
    topK,
    speed,
    queryMode,
  ]);

  const phase = phaseAt(Math.min(simulation.step, TOTAL_STEPS - 1));
  const activeTask = taskAt(Math.min(simulation.step, TOTAL_STEPS - 1));
  const currentEvent = simulation.events.at(-1);
  const baselineForgetting = averageForgetting(
    simulation.baselineSkills,
    simulation.baselineMax,
  );
  const memoryForgetting = averageForgetting(
    simulation.memorySkills,
    simulation.memoryMax,
  );
  const hitRate = simulation.queries
    ? (simulation.hits / simulation.queries) * 100
    : 0;
  const writeRate = simulation.step
    ? (simulation.writes / simulation.step) * 100
    : 0;
  const sleeping = simulation.memory.filter(
    (item) => !simulation.retrieved.some((retrieved) => retrieved.id === item.id),
  );
  const phaseProgress =
    ((simulation.step % PHASE_LENGTH) / PHASE_LENGTH) * 100;
  const currentPerformance = modalityPerformance(simulation.memorySkills);
  const hotMemories = simulation.memory.length;
  const warmMemories = simulation.memory.filter(
    (item) => item.risk > 0.64 || item.quality > 0.9,
  ).length;
  const coldReferences = simulation.writes;
  const histories = useMemo(
    () => ({
      image: simulation.history.map((point) => point.image),
      wave: simulation.history.map((point) => point.wave),
      cloud: simulation.history.map((point) => point.cloud),
      fusion: simulation.history.map((point) => point.fusion),
    }),
    [simulation.history],
  );

  const reset = () => {
    setRunning(false);
    setSimulation(createInitialState());
  };
  const runSingleStep = () => {
    setRunning(false);
    setSimulation((current) =>
      advance(current, threshold, capacity, topK, queryMode),
    );
  };

  return (
    <main className="lab-shell multimodal-lab">
      <div className="lab-page">
        <header className="lab-header">
          <div className="brand">
            <div className="multimodal-mark" aria-hidden="true">
              <span>▧</span>
              <span>〰</span>
              <span>⠿</span>
            </div>
            <div>
              <p className="eyebrow">MM-ECL · MULTIMODAL EPISODIC CONTINUAL LEARNING</p>
              <h1>多模态持续学习记忆实验室</h1>
              <p>图像、波形与点云组成一个事件；只记关键经历，在需要时跨模态唤醒</p>
            </div>
          </div>
          <div className="header-actions" aria-label="实验控制">
            <button
              className="button primary"
              onClick={() => setRunning(true)}
              disabled={running || simulation.step >= TOTAL_STEPS}
            >
              <span aria-hidden="true">▶</span>
              {simulation.step === 0 ? "开始实验" : "继续"}
            </button>
            <button
              className="button secondary"
              onClick={() => setRunning(false)}
              disabled={!running}
            >
              <span aria-hidden="true">Ⅱ</span>暂停
            </button>
            <button
              className="button secondary"
              onClick={runSingleStep}
              disabled={simulation.step >= TOTAL_STEPS}
            >
              <span aria-hidden="true">＋</span>单步
            </button>
            <button className="button danger" onClick={reset}>
              <span aria-hidden="true">↻</span>重置
            </button>
          </div>
        </header>

        <div className="model-boundary">
          <b>演示边界</b>
          <span>当前使用可复现合成特征解释机制，不代表真实检测精度；接入实际数据时替换三个编码器即可。</span>
          <i>事件 #{String(simulation.step).padStart(3, "0")} / {TOTAL_STEPS}</i>
        </div>

        <div className="progress-ribbon">
          <div className="phase-tabs">
            {PHASES.map((item, index) => (
              <div
                className={`phase-tab ${index === phase ? "active" : ""} ${
                  index < phase ? "done" : ""
                }`}
                key={item.label}
              >
                <b>{item.label}</b>
                <span>{item.note}</span>
              </div>
            ))}
          </div>
          <div className="phase-meter" aria-label="当前阶段进度">
            <span style={{ width: `${phaseProgress}%` }} />
          </div>
        </div>

        <section className="multimodal-top" aria-label="多模态持续学习实时实验">
          <article className="paper-card sensor-card">
            <div className="card-heading">
              <div>
                <span className="section-number">01</span>
                <h2>同步检测事件</h2>
              </div>
              <span className={`status-chip ${running ? "live" : ""}`}>
                <i />
                {running ? "流式采集中" : "已暂停"}
              </span>
            </div>

            <div className="event-meta-row">
              <div>
                <small>对象 / 工况</small>
                <b>{phase === 3 ? "A′ · 相似新情境" : TASKS[activeTask].context}</b>
              </div>
              <div>
                <small>缺陷语义</small>
                <b style={{ color: TASKS[activeTask].color }}>
                  {TASKS[activeTask].detail}
                </b>
              </div>
              <div>
                <small>位置</small>
                <b>s={((simulation.step * 7.3) % 120).toFixed(1)} m</b>
              </div>
            </div>

            <div className="sensor-grid">
              <div className={`sensor-view ${currentEvent && !currentEvent.availability.image ? "missing" : ""}`}>
                <header><span>IMG</span><b>表面图像 ROI</b><i>{currentEvent?.availability.image === false ? "缺失" : "已对齐"}</i></header>
                <ImagePatch event={currentEvent} />
              </div>
              <div className={`sensor-view ${currentEvent && !currentEvent.availability.wave ? "missing" : ""}`}>
                <header><span>SIG</span><b>检测信号窗口</b><i>{currentEvent?.availability.wave === false ? "缺失" : "已对齐"}</i></header>
                <Waveform event={currentEvent} />
              </div>
              <div className={`sensor-view ${currentEvent && !currentEvent.availability.cloud ? "missing" : ""}`}>
                <header><span>3D</span><b>局部点云块</b><i>{currentEvent?.availability.cloud === false ? "缺失" : "已配准"}</i></header>
                <PointCloud event={currentEvent} />
              </div>
            </div>

            <div className="alignment-strip">
              <span>时间戳</span><b>{(simulation.step * 0.04).toFixed(2)} s</b>
              <i>＋</i>
              <span>机器人位姿</span><b>T<sub>sensor→asset</sub></b>
              <i>＋</i>
              <span>工况元数据</span><b>壁厚 / 增益 / 速度</b>
            </div>
          </article>

          <article className="paper-card memory-engine-card">
            <div className="card-heading">
              <div>
                <span className="section-number">02</span>
                <h2>事件编码与稀疏写入</h2>
              </div>
              <span className="formula">
                S = .30N + .22U + .18D + .22R + .08V
              </span>
            </div>

            <div className="encoder-flow" aria-label="多模态事件编码流程">
              {MODALITIES.map((modality) => (
                <div key={modality.key}>
                  <span style={{ borderColor: modality.color, color: modality.color }}>
                    {modality.short}
                  </span>
                  <small>{modality.label}编码器</small>
                </div>
              ))}
              <i>→</i>
              <div className="event-vector">
                <span>z<sub>event</sub></span>
                <small>共享事件向量</small>
              </div>
            </div>

            <div className="write-dashboard">
              <div className="score-gauge">
                <div>
                  <span>当前写入分数</span>
                  <strong>{currentEvent?.score.toFixed(2) ?? "—"}</strong>
                  <small>
                    {currentEvent
                      ? currentEvent.score >= threshold
                        ? "超过门槛，形成长期事件"
                        : "低于门槛，仅短时经过"
                      : "等待第一个同步事件"}
                  </small>
                </div>
                <div className="gauge-track">
                  <i style={{ width: `${(currentEvent?.score ?? 0) * 100}%` }} />
                  <b style={{ left: `${threshold * 100}%` }} title="写入门槛" />
                </div>
              </div>
              <div className="write-factors">
                {[
                  ["新颖 N", currentEvent?.novelty ?? 0, "#2b8c82"],
                  ["不确定 U", currentEvent?.uncertainty ?? 0, "#7153b8"],
                  ["模态分歧 D", currentEvent?.disagreement ?? 0, "#d08a2e"],
                  ["缺陷风险 R", currentEvent?.risk ?? 0, "#e5645c"],
                ].map(([label, rawValue, color]) => {
                  const value = Number(rawValue);
                  return (
                    <div key={String(label)}>
                      <span>{label}</span>
                      <b>{value.toFixed(2)}</b>
                      <i><em style={{ width: `${value * 100}%`, backgroundColor: String(color) }} /></i>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="memory-tiers">
              <div>
                <span className="tier-icon hot">H</span>
                <p><b>热记忆</b><small>向量＋元数据</small></p>
                <strong>{hotMemories}</strong>
              </div>
              <div>
                <span className="tier-icon warm">W</span>
                <p><b>温记忆</b><small>代表性原始片段</small></p>
                <strong>{warmMemories}</strong>
              </div>
              <div>
                <span className="tier-icon cold">C</span>
                <p><b>冷存档</b><small>完整文件引用</small></p>
                <strong>{coldReferences}</strong>
              </div>
            </div>

            <div className="controls-grid multimodal-controls">
              <label>
                <span>写入阈值 <b>{threshold.toFixed(2)}</b></span>
                <input
                  type="range"
                  min="0.42"
                  max="0.82"
                  step="0.01"
                  value={threshold}
                  onChange={(event) => setThreshold(Number(event.target.value))}
                  aria-label="写入阈值"
                />
                <small><i>更敏感</i><i>更稀疏</i></small>
              </label>
              <label>
                <span>热记忆容量 <b>{capacity}</b></span>
                <input
                  type="range"
                  min="16"
                  max="128"
                  step="16"
                  value={capacity}
                  onChange={(event) => setCapacity(Number(event.target.value))}
                  aria-label="热记忆容量"
                />
                <small><i>16</i><i>128</i></small>
              </label>
              <label>
                <span>类比召回 <b>Top-{topK}</b></span>
                <input
                  type="range"
                  min="1"
                  max="5"
                  step="1"
                  value={topK}
                  onChange={(event) => setTopK(Number(event.target.value))}
                  aria-label="类比召回数量"
                />
                <small><i>精确</i><i>更多线索</i></small>
              </label>
            </div>
            <div className="process-message" role="status">
              <span aria-hidden="true">✦</span>{simulation.lastMessage}
            </div>
          </article>
        </section>

        <section className="recall-workbench paper-card" aria-label="跨模态类比召回">
          <div className="recall-workbench-head">
            <div className="card-heading compact">
              <div>
                <span className="section-number">03</span>
                <h2>跨模态 Top-K 类比召回</h2>
              </div>
            </div>
            <div className="query-mode-tabs" role="group" aria-label="查询模态">
              {QUERY_MODES.map((mode) => (
                <button
                  key={mode.key}
                  className={queryMode === mode.key ? "active" : ""}
                  onClick={() => setQueryMode(mode.key)}
                  title={mode.note}
                >
                  {mode.label}
                </button>
              ))}
            </div>
            <p>
              {QUERY_MODES.find((item) => item.key === queryMode)?.note}；
              返回完整事件包，而不只是同类型文件。
            </p>
          </div>

          <div className="recall-workbench-grid">
            <div className="query-event">
              <span className="query-kicker">当前查询线索</span>
              <div className="query-visual">
                {queryMode === "image" && <ImagePatch event={currentEvent} />}
                {queryMode === "wave" && <Waveform event={currentEvent} memory />}
                {queryMode === "cloud" && <PointCloud event={currentEvent} />}
                {queryMode === "fusion" && (
                  <div className="fusion-orbit">
                    <i>IMG</i><i>SIG</i><i>3D</i><b>z<sub>event</sub></b>
                  </div>
                )}
              </div>
              <div className="query-summary">
                <b>{phase === 3 ? "A′ 相似情境" : TASKS[activeTask].detail}</b>
                <span>
                  最高相似度 {simulation.retrieved[0]?.similarity.toFixed(2) ?? "—"}
                </span>
              </div>
            </div>

            <div className="recall-arrow" aria-hidden="true">
              <span>ANN<br />召回</span>→
            </div>

            <div className="multimodal-recall-list">
              {simulation.retrieved.map((item, index) => (
                <article className="multimodal-recall-item" key={item.id}>
                  <header>
                    <span
                      className="rank"
                      style={{
                        color: TASKS[item.task].color,
                        borderColor: TASKS[item.task].color,
                      }}
                    >
                      {index + 1}
                    </span>
                    <div>
                      <b>历史事件 #{String(item.id).padStart(3, "0")}</b>
                      <small>
                        {TASKS[item.task].detail} · {item.prototype ? `原型×${item.count}` : "情景记忆"}
                      </small>
                    </div>
                    <strong>{item.similarity.toFixed(2)}</strong>
                  </header>
                  <div className="recalled-modalities">
                    <div className={!item.availability.image ? "unavailable" : ""}>
                      <ImagePatch event={item} />
                      <span>图像 {item.imageSimilarity.toFixed(2)}</span>
                    </div>
                    <div className={!item.availability.wave ? "unavailable" : ""}>
                      <Waveform event={item} memory />
                      <span>波形 {item.waveSimilarity.toFixed(2)}</span>
                    </div>
                    <div className={!item.availability.cloud ? "unavailable" : ""}>
                      <PointCloud event={item} compact />
                      <span>点云 {item.cloudSimilarity.toFixed(2)}</span>
                    </div>
                  </div>
                </article>
              ))}
              {!simulation.retrieved.length && (
                <div className="empty-recall multimodal-empty">
                  记忆库仍为空。开始实验后，关键图像、波形和点云会以同步事件形式进入这里。
                </div>
              )}
            </div>
          </div>

          <div className="sleeping-memory sleeping-multimodal">
            <span>休眠事件</span>
            <div>
              {sleeping.slice(-12).map((item) => (
                <i
                  key={item.id}
                  title={`休眠事件 #${item.id}`}
                  style={{ borderColor: TASKS[item.task].color }}
                />
              ))}
              {sleeping.length > 12 && <small>+{sleeping.length - 12}</small>}
            </div>
            <p>未匹配的历史数据保持休眠，不参与本步计算。</p>
          </div>
        </section>

        <section className="bottom-grid multimodal-bottom" aria-label="持续学习评价指标">
          <article className="paper-card chart-card">
            <div className="card-heading compact">
              <div>
                <span className="section-number">04</span>
                <h2>分模态与融合能力</h2>
              </div>
              <div className="legend">
                {MODALITIES.map((item) => (
                  <span key={item.key}><i style={{ backgroundColor: item.color }} />{item.label}</span>
                ))}
                <span><i style={{ backgroundColor: "#7153b8" }} />融合</span>
              </div>
            </div>
            <LineChart
              history={simulation.history}
              ariaLabel="图像、波形、点云与融合能力随数据流变化"
              series={[
                { key: "image", label: "图像", color: "#2457d6" },
                { key: "wave", label: "波形", color: "#e5645c" },
                { key: "cloud", label: "点云", color: "#2b8c82" },
                { key: "fusion", label: "融合", color: "#7153b8", dash: true },
              ]}
            />
            <div className="phase-caption">
              {PHASES.map((item, index) => (
                <span key={item.label} className={index === phase ? "active" : ""}>
                  {item.label.split(" · ")[0]}
                </span>
              ))}
            </div>
            <p>不同模态在不同缺陷阶段贡献不同；融合曲线综合三类表征与历史召回。</p>
          </article>

          <article className="paper-card chart-card">
            <div className="card-heading compact">
              <div>
                <span className="section-number">05</span>
                <h2>有无事件记忆的保留率</h2>
              </div>
              <div className="legend">
                <span><i style={{ backgroundColor: "#2457d6" }} />无记忆基线</span>
                <span><i className="dashed-key" />事件记忆</span>
              </div>
            </div>
            <LineChart
              history={simulation.history}
              ariaLabel="无记忆基线与多模态事件记忆的平均能力保留率"
              series={[
                { key: "baselineRetention", label: "无记忆基线", color: "#2457d6" },
                { key: "memoryRetention", label: "事件记忆", color: "#e5645c", dash: true },
              ]}
            />
            <div className="chart-callout">
              <span>↗</span>A′ 到来时，相似线索重新激活 A 的完整事件
            </div>
            <p>保留率 = 100 − 已学工况相对历史峰值的平均下降量；数值越高越好。</p>
          </article>

          <aside className="paper-card status-card">
            <div className="card-heading compact">
              <div><span className="section-number">06</span><h2>本轮状态</h2></div>
              <span aria-hidden="true">▤</span>
            </div>
            <div className="status-stat coral">
              <span>稀疏写入</span><strong>{simulation.writes}<small> / {simulation.step}</small></strong>
              <i>{writeRate.toFixed(1)}%</i>
            </div>
            <div className="status-stat teal">
              <span>召回命中</span><strong>{hitRate.toFixed(0)}%</strong>
              <i>跨模态 {simulation.crossModalHits} 次</i>
            </div>
            <div className="status-stat violet">
              <span>平均遗忘量</span><strong>{memoryForgetting.toFixed(1)}%</strong>
              <i>基线 {baselineForgetting.toFixed(1)}%</i>
            </div>
            <div className="status-stat blue">
              <span>原型巩固</span><strong>{simulation.consolidations}</strong>
              <i>每 60 步检查</i>
            </div>
            <label className="speed-control">
              <span>运行速度</span>
              <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
                <option value="360">0.5×</option>
                <option value="180">1×</option>
                <option value="75">2×</option>
              </select>
            </label>
          </aside>
        </section>

        <section className="task-comparison">
          <div className="comparison-heading">
            <div><span className="section-number">07</span><h2>同一检测流下的双轨模型</h2></div>
            <p>数据顺序完全相同，差异只来自是否保存、召回并回放历史事件。</p>
          </div>
          <div className="comparison-grid">
            <article>
              <header>
                <span className="baseline-dot" />
                <div><b>普通流式微调</b><small>只学习当前批次</small></div>
                <strong>{(100 - baselineForgetting).toFixed(1)}%</strong>
              </header>
              {TASKS.map((task, index) => (
                <MetricRow
                  key={task.key}
                  label={`${task.name} · ${task.detail}`}
                  value={simulation.baselineSkills[index]}
                  color={task.color}
                  values={simulation.history.map((point) => point.baselineRetention)}
                />
              ))}
            </article>
            <article className="proposed">
              <header>
                <span className="memory-dot" />
                <div><b>多模态事件记忆</b><small>稀疏写入＋跨模态召回＋巩固</small></div>
                <strong>{(100 - memoryForgetting).toFixed(1)}%</strong>
              </header>
              {[
                ["图像表征", currentPerformance.image, "#2457d6", histories.image],
                ["波形表征", currentPerformance.wave, "#e5645c", histories.wave],
                ["点云表征", currentPerformance.cloud, "#2b8c82", histories.cloud],
              ].map(([label, value, color, values]) => (
                <MetricRow
                  key={String(label)}
                  label={String(label)}
                  value={Number(value)}
                  color={String(color)}
                  values={values as number[]}
                />
              ))}
            </article>
          </div>
        </section>

        <section className="method-section multimodal-method">
          <div className="method-copy">
            <p className="eyebrow">WHAT CHANGED IN THIS UPGRADE</p>
            <h2>记忆的最小单位从“数据点”变成“检测事件”</h2>
            <p>
              一个事件绑定同一时间、位置和工况下的图像、波形与点云。单模态查询先找到相似历史事件，
              再带回其他模态、旧模型输出和原始文件引用。
            </p>
          </div>
          <div className="method-steps">
            {[
              ["1", "同步分段", "时间戳、位姿与工件坐标共同对齐"],
              ["2", "双层表征", "保留模态专用向量与共享事件向量"],
              ["3", "风险写入", "新颖、不确定、分歧和缺陷风险联合门控"],
              ["4", "跨模态唤醒", "仅波形也能召回对应图像与点云"],
              ["5", "分层记忆", "热向量、温片段、冷原始文件分开管理"],
              ["6", "回放巩固", "旧事件与新数据混合，保护历史能力"],
            ].map(([number, title, note]) => (
              <article key={number}>
                <span>{number}</span>
                <div><b>{title}</b><small>{note}</small></div>
              </article>
            ))}
          </div>
        </section>

        <section className="evidence-section">
          <button
            className="evidence-toggle"
            onClick={() => setShowSources((value) => !value)}
            aria-expanded={showSources}
          >
            <span>
              <b>研究依据与工程映射</b>
              <small>查看事件记忆、跨模态表征、波形编码和点云编码的公开依据</small>
            </span>
            <i aria-hidden="true">{showSources ? "−" : "+"}</i>
          </button>
          {showSources && (
            <div className="evidence-content">
              <div>
                <h3>持续学习与记忆</h3>
                <SourceLink
                  href="https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123530460.pdf"
                  title="REMIND"
                  note="压缩中间表征的在线回放"
                />
                <SourceLink
                  href="https://proceedings.neurips.cc/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html"
                  title="Dark Experience Replay"
                  note="样本回放与历史输出保持"
                />
                <SourceLink
                  href="https://proceedings.neurips.cc/paper/2019/file/15825aee15eb335cc13f9b559f166ee8-Paper.pdf"
                  title="Maximally Interfered Retrieval"
                  note="优先召回容易受干扰的历史样本"
                />
              </div>
              <div>
                <h3>多模态与时序表征</h3>
                <SourceLink
                  href="https://arxiv.org/abs/2305.05665"
                  title="ImageBind"
                  note="不同模态映射到共享表征空间"
                />
                <SourceLink
                  href="https://ojs.aaai.org/index.php/AAAI/article/view/20881"
                  title="TS2Vec"
                  note="多尺度时间序列自监督表征"
                />
                <SourceLink
                  href="https://openreview.net/forum?id=juROy8NYRD"
                  title="Continual Multimodal Contrastive Learning"
                  note="连续数据流中的跨模态对齐"
                />
              </div>
              <div>
                <h3>点云与实施边界</h3>
                <SourceLink
                  href="https://openaccess.thecvf.com/content/WACV2023W/Pretrain/papers/Hess_Masked_Autoencoder_for_Self-Supervised_Pre-Training_on_Lidar_Point_Clouds_WACVW_2023_paper.pdf"
                  title="LiDAR Masked Autoencoder"
                  note="稀疏点云的掩码自监督预训练"
                />
                <SourceLink
                  href="https://openaccess.thecvf.com/content/ACCV2024/papers/Ren_Bringing_Masked_Autoencoders_Explicit_Contrastive_Properties_for_Point_Cloud_Self-Supervised_ACCV_2024_paper.pdf"
                  title="Point-CMAE"
                  note="点云重建与对比表征结合"
                />
                <p className="patent-note">
                  本页面是确定性解释仿真。真实项目需用实际传感数据训练编码器，并单独验证检测灵敏度、误报率与跨工况泛化。
                </p>
              </div>
            </div>
          )}
        </section>

        <footer>
          <span>多模态持续学习记忆实验室 · 解释型合成实验</span>
          <span>固定随机序列 · 图像＋波形＋点云 · 当前查询：{QUERY_MODES.find((item) => item.key === queryMode)?.label}</span>
        </footer>
      </div>
    </main>
  );
}
