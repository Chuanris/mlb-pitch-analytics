import React, { useMemo, useState } from "react";
import PlayerAvatar, { TeamBadge, mlbHeadshotUrl, playerInitials, teamAccentColor } from "./PlayerAvatar.jsx";

const hasNum = (v) => v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v));

function lerpColor(t) {
  // Editorial Statcast scale: newsprint (#f5f4f0) -> slate blue (#93c5fd) -> warm amber (#d97706) -> crimson (#b31b2c)
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped < 0.25) {
    const u = clamped / 0.25;
    const r = Math.round(245 + (214 - 245) * u);
    const g = Math.round(244 + (226 - 244) * u);
    const b = Math.round(240 + (242 - 240) * u);
    return `rgb(${r} ${g} ${b})`;
  }
  if (clamped < 0.6) {
    const u = (clamped - 0.25) / 0.35;
    const r = Math.round(214 + (229 - 214) * u);
    const g = Math.round(226 + (165 - 226) * u);
    const b = Math.round(242 + (98 - 242) * u);
    return `rgb(${r} ${g} ${b})`;
  }
  const u = (clamped - 0.6) / 0.4;
  const r = Math.round(229 + (179 - 229) * u);
  const g = Math.round(165 + (35 - 165) * u);
  const b = Math.round(98 + (42 - 98) * u);
  return `rgb(${r} ${g} ${b})`;
}

/**
 * Subtle editorial copperplate pitch-flight trajectories inside the masthead.
 * Purely decorative (aria-hidden), static by default under reduced motion.
 */
export function HeaderPitchFlowSvg() {
  return (
    <svg
      className="mlb-header-flow"
      viewBox="0 0 1200 110"
      preserveAspectRatio="none"
      aria-hidden="true"
      focusable="false"
    >
      <g fill="none" strokeLinecap="round">
        <path
          className="mlb-flow-arc mlb-flow-arc--fastball"
          d="M 40 76 Q 360 22 690 48 T 1180 34"
        />
        <path
          className="mlb-flow-arc mlb-flow-arc--slider"
          d="M 10 88 Q 390 48 720 68 T 1190 78"
        />
        <path
          className="mlb-flow-arc mlb-flow-arc--curve"
          d="M 90 22 Q 420 6 750 56 T 1160 98"
        />
      </g>
    </svg>
  );
}

/**
 * Interactive catcher's-view MLB Strike Zone heatmap + animated pitch-tunneling flow.
 * Uses real location_density quarter-foot bins and velocityWhiffRows from Pitch Lab.
 */
export function StrikeZoneVisual({
  locationRows = [],
  velocityRows = [],
  batterStand = "All",
  language = "en",
}) {
  const zh = language === "zh-TW";
  const t = (en, cn) => (zh ? cn : en);
  const [flowPaused, setFlowPaused] = useState(false);
  const [hoveredBin, setHoveredBin] = useState(null);
  const [activeFamily, setActiveFamily] = useState("all");

  const parsed = useMemo(() => {
    const bins = [];
    let maxCount = 0;
    let totalCount = 0;
    for (const row of locationRows) {
      const x = Number(row.plate_x_bin);
      const z = Number(row.plate_z_bin);
      const count = Number(row.pitch_count || 0);
      if (!Number.isFinite(x) || !Number.isFinite(z) || count <= 0) continue;
      if (x < -1.75 || x > 1.75 || z < 0.75 || z > 4.25) continue;
      maxCount = Math.max(maxCount, count);
      totalCount += count;
      bins.push({ x, z, count });
    }
    return { bins, maxCount, totalCount };
  }, [locationRows]);

  const pitchCurves = useMemo(() => {
    const families = [
      {
        key: "Fastball",
        label: t("Fastball", "速球"),
        color: "#b31b2c",
        path: "M 192 26 Q 190 92 186 146",
        endX: 186,
        endY: 146,
      },
      {
        key: "Breaking",
        label: t("Breaking", "變化球"),
        color: "#1d4ed8",
        path: "M 192 26 Q 198 118 242 222",
        endX: 242,
        endY: 222,
      },
      {
        key: "Offspeed",
        label: t("Offspeed", "變速/指叉"),
        color: "#b45309",
        path: "M 192 26 Q 178 122 146 218",
        endX: 146,
        endY: 218,
      },
    ];
    return families.map((fam) => {
      const match = velocityRows.filter((r) => String(r.pitch_family || "").toLowerCase().includes(fam.key.toLowerCase()));
      const totalPitches = match.reduce((sum, r) => sum + Number(r.pitch_count || 0), 0);
      const avgVelo = totalPitches > 0
        ? match.reduce((sum, r) => sum + Number(r.avg_velocity || 0) * Number(r.pitch_count || 0), 0) / totalPitches
        : null;
      const avgWhiff = totalPitches > 0
        ? match.reduce((sum, r) => sum + Number(r.whiff_rate || 0) * Number(r.pitch_count || 0), 0) / totalPitches
        : null;
      return { ...fam, totalPitches, avgVelo, avgWhiff };
    });
  }, [velocityRows, zh]);

  // Catcher's perspective coordinate transform
  // plate_x in [-1.75, 1.75] -> svgX in [56, 324]
  // plate_z in [0.75, 4.25] -> svgY in [284, 36] (inverted so high pitch is near top)
  const mapX = (px) => 56 + ((px + 1.75) / 3.5) * 268;
  const mapY = (pz) => 284 - ((pz - 0.75) / 3.5) * 248;
  const binW = (0.25 / 3.5) * 268;
  const binH = (0.25 / 3.5) * 248;

  const zoneLeft = mapX(-0.83);
  const zoneRight = mapX(0.83);
  const zoneTop = mapY(3.5);
  const zoneBottom = mapY(1.5);
  const zoneW = zoneRight - zoneLeft;
  const zoneH = zoneBottom - zoneTop;

  const showLhb = batterStand === "All" || batterStand === "L";
  const showRhb = batterStand === "All" || batterStand === "R";

  return (
    <div className="mlb-strikezone" data-flow-paused={flowPaused ? "true" : "false"}>
      <div className="mlb-strikezone__toolbar">
        <div className="mlb-strikezone__legend" aria-label={t("Pitch tunnel trajectory filters", "球路隧道軌跡篩選")}>
          <button
            type="button"
            className={`mlb-flow-pill ${activeFamily === "all" ? "is-active" : ""}`}
            onClick={() => setActiveFamily("all")}
          >
            {t("All paths", "全部軌跡")}
          </button>
          {pitchCurves.map((curve) => (
            <button
              key={curve.key}
              type="button"
              className={`mlb-flow-pill ${activeFamily === curve.key ? "is-active" : ""}`}
              style={{ "--pill-color": curve.color }}
              onClick={() => setActiveFamily((cur) => (cur === curve.key ? "all" : curve.key))}
            >
              <i className="mlb-flow-pill__dot" aria-hidden="true" />
              <span>{curve.label}</span>
              {hasNum(curve.avgVelo) && <small>{Number(curve.avgVelo).toFixed(1)}</small>}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="mlb-motion-toggle"
          onClick={() => setFlowPaused((p) => !p)}
        >
          {flowPaused ? t("Play flow", "播放軌跡") : t("Pause flow", "暫停軌跡")}
        </button>
      </div>

      <div className="mlb-strikezone__stage">
        <svg
          className="mlb-strikezone__svg"
          viewBox="0 0 380 330"
          role="img"
          aria-label={t(
            `Catcher's view MLB strike zone heatmap showing ${parsed.totalCount.toLocaleString("en-US")} pitches`,
            `捕手視角 MLB 好球帶熱區圖，共 ${parsed.totalCount.toLocaleString("en-US")} 顆投球`
          )}
        >
          {/* Subtle newsprint frame & catcher perspective ticks */}
          <rect x="52" y="32" width="276" height="256" fill="#faf9f6" stroke="#d4d2cc" strokeWidth="1" />

          {/* Left-handed & Right-handed batter subtle architectural silhouettes */}
          <g className={`mlb-batter-box ${showRhb ? "is-highlighted" : ""}`} aria-hidden="true">
            <rect x="8" y="88" width="34" height="176" fill="none" stroke="#c8c6c0" strokeDasharray="3 3" />
            <circle cx="25" cy="126" r="7" fill="none" stroke="#8a8882" strokeWidth="1.2" />
            <path d="M 25 135 L 25 178 M 25 148 L 36 138 M 25 178 L 19 214 M 25 178 L 31 214" stroke="#8a8882" strokeWidth="1.2" fill="none" />
            <text x="25" y="256" textAnchor="middle" className="mlb-svg-micro">RHB</text>
          </g>
          <g className={`mlb-batter-box ${showLhb ? "is-highlighted" : ""}`} aria-hidden="true">
            <rect x="338" y="88" width="34" height="176" fill="none" stroke="#c8c6c0" strokeDasharray="3 3" />
            <circle cx="355" cy="126" r="7" fill="none" stroke="#8a8882" strokeWidth="1.2" />
            <path d="M 355 135 L 355 178 M 355 148 L 344 138 M 355 178 L 349 214 M 355 178 L 361 214" stroke="#8a8882" strokeWidth="1.2" fill="none" />
            <text x="355" y="256" textAnchor="middle" className="mlb-svg-micro">LHB</text>
          </g>

          {/* Quarter-foot density heatmap cells */}
          <g>
            {parsed.bins.map((bin) => {
              const ratio = parsed.maxCount > 0 ? bin.count / parsed.maxCount : 0;
              const cx = mapX(bin.x) - binW / 2;
              const cy = mapY(bin.z) - binH / 2;
              const isHovered = hoveredBin && hoveredBin.x === bin.x && hoveredBin.z === bin.z;
              return (
                <rect
                  key={`${bin.x}:${bin.z}`}
                  x={cx}
                  y={cy}
                  width={binW + 0.4}
                  height={binH + 0.4}
                  fill={lerpColor(ratio)}
                  fillOpacity={0.22 + ratio * 0.74}
                  stroke={isHovered ? "#101010" : "none"}
                  strokeWidth={isHovered ? 1.5 : 0}
                  className="mlb-zone-cell"
                  onMouseEnter={() => setHoveredBin(bin)}
                  onMouseLeave={() => setHoveredBin(null)}
                />
              );
            })}
          </g>

          {/* Official MLB 3x3 Strike Zone Grid ([-0.83, +0.83] x [1.5, 3.5] ft) */}
          <g className="mlb-zone-frame" pointerEvents="none">
            <rect
              x={zoneLeft}
              y={zoneTop}
              width={zoneW}
              height={zoneH}
              fill="none"
              stroke="#101010"
              strokeWidth="2"
            />
            {/* 3x3 inner rule lines */}
            <line x1={zoneLeft + zoneW / 3} y1={zoneTop} x2={zoneLeft + zoneW / 3} y2={zoneBottom} stroke="#101010" strokeOpacity="0.35" strokeDasharray="3 3" />
            <line x1={zoneLeft + (2 * zoneW) / 3} y1={zoneTop} x2={zoneLeft + (2 * zoneW) / 3} y2={zoneBottom} stroke="#101010" strokeOpacity="0.35" strokeDasharray="3 3" />
            <line x1={zoneLeft} y1={zoneTop + zoneH / 3} x2={zoneRight} y2={zoneTop + zoneH / 3} stroke="#101010" strokeOpacity="0.35" strokeDasharray="3 3" />
            <line x1={zoneLeft} y1={zoneTop + (2 * zoneH) / 3} x2={zoneRight} y2={zoneTop + (2 * zoneH) / 3} stroke="#101010" strokeOpacity="0.35" strokeDasharray="3 3" />
            {/* Shadow zone border (+/- 1 baseball radius) */}
            <rect
              x={zoneLeft - 10}
              y={zoneTop - 10}
              width={zoneW + 20}
              height={zoneH + 20}
              fill="none"
              stroke="#101010"
              strokeOpacity="0.22"
              strokeDasharray="2 4"
            />
          </g>

          {/* Release tunnel point & animated pitch-flight arcs */}
          <g className="mlb-pitch-tunnels" pointerEvents="none">
            <circle cx="192" cy="26" r="4" fill="#101010" />
            <text x="192" y="17" textAnchor="middle" className="mlb-svg-micro">
              {t("RELEASE TUNNEL", "出手隧道")}
            </text>
            {pitchCurves.map((curve) => {
              const dimmed = activeFamily !== "all" && activeFamily !== curve.key;
              return (
                <g key={curve.key} opacity={dimmed ? 0.16 : 0.92}>
                  <path
                    d={curve.path}
                    fill="none"
                    stroke={curve.color}
                    strokeWidth="2.1"
                    strokeOpacity="0.22"
                  />
                  <path
                    d={curve.path}
                    fill="none"
                    stroke={curve.color}
                    strokeWidth="2.2"
                    className={`mlb-tunnel-stream mlb-tunnel-stream--${curve.key.toLowerCase()}`}
                  />
                  <circle cx={curve.endX} cy={curve.endY} r="4.2" fill={curve.color} stroke="#f7f7f5" strokeWidth="1.2" />
                </g>
              );
            })}
          </g>

          {/* Regulation Home Plate Pentagon (17 inches = 1.417 ft wide) */}
          <polygon
            points={`${zoneLeft + 6},296 ${zoneRight - 6},296 ${zoneRight - 6},306 190,318 ${zoneLeft + 6},306`}
            fill="#ffffff"
            stroke="#101010"
            strokeWidth="1.8"
          />
          <text x="190" y="328" textAnchor="middle" className="mlb-svg-micro">
            {t("CATCHER'S VIEW · HOME PLATE (17 IN)", "捕手視角 · 本壘板（17 吋）")}
          </text>
        </svg>

        <div className="mlb-strikezone__footer">
          <div className="mlb-strikezone__scale" aria-hidden="true">
            <span>{t("Low", "低")}</span>
            <i className="mlb-strikezone__gradient" />
            <span>{t("Peak density", "高密度")}</span>
          </div>
          <p className="mlb-strikezone__readout" aria-live="polite">
            {hoveredBin
              ? t(
                  `Bin (${hoveredBin.x.toFixed(2)} ft, ${hoveredBin.z.toFixed(2)} ft): ${hoveredBin.count.toLocaleString("en-US")} pitches (${((hoveredBin.count / Math.max(1, parsed.totalCount)) * 100).toFixed(2)}%)`,
                  `座標 (${hoveredBin.x.toFixed(2)}, ${hoveredBin.z.toFixed(2)} ft)：${hoveredBin.count.toLocaleString("en-US")} 球（${((hoveredBin.count / Math.max(1, parsed.totalCount)) * 100).toFixed(2)}%）`
                )
              : t(
                  `Hover any zone cell to inspect exact pitch density (${parsed.totalCount.toLocaleString("en-US")} pitches in view).`,
                  `滑鼠移至好球帶格子查看精確落球密度（目前範圍 ${parsed.totalCount.toLocaleString("en-US")} 球）。`
                )}
          </p>
        </div>
      </div>
    </div>
  );
}

/**
 * Models workspace: Interactive Stuff+ vs Location+ Quadrant Scatter Plot
 * with MLB headshot medallions for top-5 Pitching+ aces and a live Spotlight Card.
 */
export function StuffLocationQuadrant({ rows = [], language = "en" }) {
  const zh = language === "zh-TW";
  const t = (en, cn) => (zh ? cn : en);
  const validRows = useMemo(
    () => rows.filter((r) => hasNum(r.stuff_plus) && hasNum(r.location_plus)),
    [rows]
  );
  const [selectedId, setSelectedId] = useState("");
  const activeRow =
    validRows.find((r) => String(r.pitcher_id) === selectedId) || validRows[0] || null;

  const bounds = useMemo(() => {
    if (!validRows.length) return { minX: 85, maxX: 120, minY: 85, maxY: 120 };
    const xs = validRows.map((r) => Number(r.stuff_plus));
    const ys = validRows.map((r) => Number(r.location_plus));
    return {
      minX: Math.min(92, Math.floor(Math.min(...xs) - 3)),
      maxX: Math.max(115, Math.ceil(Math.max(...xs) + 3)),
      minY: Math.min(92, Math.floor(Math.min(...ys) - 3)),
      maxY: Math.max(115, Math.ceil(Math.max(...ys) + 3)),
    };
  }, [validRows]);

  if (!validRows.length) return null;

  const W = 540;
  const H = 320;
  const pad = { top: 24, right: 24, bottom: 42, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const mapX = (v) => pad.left + ((v - bounds.minX) / Math.max(1, bounds.maxX - bounds.minX)) * plotW;
  const mapY = (v) => pad.top + plotH - ((v - bounds.minY) / Math.max(1, bounds.maxY - bounds.minY)) * plotH;
  const avgX = mapX(100);
  const avgY = mapY(100);
  const top5Ids = new Set(validRows.slice(0, 5).map((r) => String(r.pitcher_id)));

  return (
    <div className="mlb-quadrant">
      <div className="mlb-quadrant__aces" role="list" aria-label={t("Top 5 Pitching+ leaders", "前 5 名 Pitching+ 王牌")}>
        {validRows.slice(0, 5).map((row, idx) => {
          const isSelected = activeRow && String(activeRow.pitcher_id) === String(row.pitcher_id);
          return (
            <button
              key={row.pitcher_id}
              type="button"
              role="listitem"
              className={`mlb-ace-pill ${isSelected ? "is-selected" : ""}`}
              onClick={() => setSelectedId(String(row.pitcher_id))}
            >
              <span className="mlb-ace-pill__rank">#{idx + 1}</span>
              <PlayerAvatar
                playerId={row.pitcher_id}
                name={row.pitcher_name}
                team={row.team}
                size="sm"
                priority={idx < 2}
              />
              <span className="mlb-ace-pill__meta">
                <strong>{row.pitcher_name}</strong>
                <small>
                  P+ {Number(row.pitching_plus).toFixed(1)} · S+ {Number(row.stuff_plus).toFixed(0)} · L+ {Number(row.location_plus).toFixed(0)}
                </small>
              </span>
            </button>
          );
        })}
      </div>

      <div className="mlb-quadrant__body">
        <div className="mlb-quadrant__chart">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="mlb-quadrant__svg"
            role="img"
            aria-label={t(
              `Stuff+ versus Location+ scatter plot for ${validRows.length} qualified pitchers`,
              `${validRows.length} 名達標投手之 Stuff+ 對 Location+ 四象限散佈圖`
            )}
          >
            <defs>
              {validRows.slice(0, 5).map((row) => {
                const cx = mapX(Number(row.stuff_plus));
                const cy = mapY(Number(row.location_plus));
                return (
                  <clipPath key={`clip-${row.pitcher_id}`} id={`quad-clip-${row.pitcher_id}`}>
                    <circle cx={cx} cy={cy} r="13" />
                  </clipPath>
                );
              })}
            </defs>

            {/* Quadrant shaded elite zone (Stuff+ >= 100 & Location+ >= 100) */}
            <rect
              x={avgX}
              y={pad.top}
              width={Math.max(0, W - pad.right - avgX)}
              height={Math.max(0, avgY - pad.top)}
              fill="#1f7a4d"
              fillOpacity="0.06"
            />
            <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="none" stroke="#1b1b1a" strokeWidth="1" />

            {/* 100 / 100 League Average Crosshairs */}
            <line x1={avgX} y1={pad.top} x2={avgX} y2={H - pad.bottom} stroke="#1b1b1a" strokeOpacity="0.35" strokeDasharray="4 4" />
            <line x1={pad.left} y1={avgY} x2={W - pad.right} y2={avgY} stroke="#1b1b1a" strokeOpacity="0.35" strokeDasharray="4 4" />

            {/* Quadrant Editorial Labels */}
            <text x={W - pad.right - 6} y={pad.top + 14} textAnchor="end" className="mlb-svg-quad-label mlb-svg-quad-label--elite">
              {t("ELITE STUFF + COMMAND", "頂級球威＋控球")}
            </text>
            <text x={pad.left + 6} y={pad.top + 14} textAnchor="start" className="mlb-svg-quad-label">
              {t("COMMAND ARTIST", "控球型")}
            </text>
            <text x={W - pad.right - 6} y={H - pad.bottom - 8} textAnchor="end" className="mlb-svg-quad-label">
              {t("PURE STUFF", "純球威型")}
            </text>
            <text x={avgX + 4} y={H - pad.bottom - 6} className="mlb-svg-micro">100 AVG</text>

            {/* Non-top-5 dots */}
            {validRows
              .filter((row) => !top5Ids.has(String(row.pitcher_id)))
              .map((row) => {
                const cx = mapX(Number(row.stuff_plus));
                const cy = mapY(Number(row.location_plus));
                const isSelected = activeRow && String(activeRow.pitcher_id) === String(row.pitcher_id);
                return (
                  <circle
                    key={row.pitcher_id}
                    cx={cx}
                    cy={cy}
                    r={isSelected ? 7.5 : 4.8}
                    fill={isSelected ? "#b31b2c" : teamAccentColor(row.team)}
                    fillOpacity={isSelected ? 1 : 0.72}
                    stroke="#f7f7f5"
                    strokeWidth={isSelected ? 2 : 1}
                    className="mlb-quad-dot"
                    onMouseEnter={() => setSelectedId(String(row.pitcher_id))}
                    onClick={() => setSelectedId(String(row.pitcher_id))}
                  />
                );
              })}

            {/* Top-5 MLB Headshot Medallions directly on the scatter plot */}
            {validRows.slice(0, 5).map((row) => {
              const cx = mapX(Number(row.stuff_plus));
              const cy = mapY(Number(row.location_plus));
              const isSelected = activeRow && String(activeRow.pitcher_id) === String(row.pitcher_id);
              const imgUrl = mlbHeadshotUrl(row.pitcher_id, 120);
              return (
                <g
                  key={`medallion-${row.pitcher_id}`}
                  className={`mlb-quad-medallion ${isSelected ? "is-selected" : ""}`}
                  onMouseEnter={() => setSelectedId(String(row.pitcher_id))}
                  onClick={() => setSelectedId(String(row.pitcher_id))}
                >
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isSelected ? 15.5 : 13.5}
                    fill="#f7f7f5"
                    stroke={isSelected ? "#b31b2c" : teamAccentColor(row.team)}
                    strokeWidth={isSelected ? 2.6 : 1.8}
                  />
                  {imgUrl ? (
                    <image
                      href={imgUrl}
                      x={cx - 14}
                      y={cy - 13}
                      width="28"
                      height="26"
                      preserveAspectRatio="xMidYMin slice"
                      clipPath={`url(#quad-clip-${row.pitcher_id})`}
                    />
                  ) : (
                    <text x={cx} y={cy + 3.5} textAnchor="middle" className="mlb-svg-micro" fill={teamAccentColor(row.team)}>
                      {playerInitials(row.pitcher_name)}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Axis Titles */}
            <text x={pad.left + plotW / 2} y={H - 8} textAnchor="middle" className="mlb-svg-axis-label">
              {t("Stuff+ (release physics · 100 = league avg)", "Stuff+（球威物理 · 100 = 聯盟平均）")}
            </text>
            <text
              x={14}
              y={pad.top + plotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
              className="mlb-svg-axis-label"
            >
              {t("Location+ (command)", "Location+（進壘控球）")}
            </text>
          </svg>
        </div>

        {activeRow && (
          <aside className="mlb-quadrant__spotlight" aria-live="polite">
            <div className="mlb-quadrant__spotlight-head">
              <PlayerAvatar
                playerId={activeRow.pitcher_id}
                name={activeRow.pitcher_name}
                team={activeRow.team}
                size="lg"
              />
              <div>
                <p className="mlb-quadrant__kicker">
                  {t(`Rank #${activeRow.rank} Pitching+`, `Pitching+ 第 ${activeRow.rank} 名`)}
                </p>
                <h4>{activeRow.pitcher_name}</h4>
                <div className="mlb-quadrant__sub">
                  <TeamBadge team={activeRow.team} size={16} />
                  <span>{activeRow.pitcher_throws}HP · {Number(activeRow.pitches).toLocaleString("en-US")} {t("pitches", "球")}</span>
                </div>
              </div>
            </div>
            <dl className="mlb-quadrant__stats">
              <div>
                <dt>Pitching+</dt>
                <dd className="is-highlight">{Number(activeRow.pitching_plus).toFixed(1)}</dd>
              </div>
              <div>
                <dt>Stuff+</dt>
                <dd>{Number(activeRow.stuff_plus).toFixed(1)}</dd>
              </div>
              <div>
                <dt>Location+</dt>
                <dd>{Number(activeRow.location_plus).toFixed(1)}</dd>
              </div>
              <div>
                <dt>xRV / 100</dt>
                <dd>{Number(activeRow.expected_run_value_per_100).toFixed(2)}</dd>
              </div>
            </dl>
            <p className="mlb-quadrant__hint">
              {t(
                "Click or hover any dot or portrait to inspect how release stuff and plate command separate run prevention.",
                "點擊或滑過任一圓點／頭像，檢視球威與控球如何拆分投手失分價值。"
              )}
            </p>
          </aside>
        )}
      </div>
    </div>
  );
}

/**
 * Models workspace: Editorial Causal Inference Forest Plot + Covariate Balance Love Plot.
 */
export function CausalForestDiagram({ causalRows = [], language = "en" }) {
  const zh = language === "zh-TW";
  const t = (en, cn) => (zh ? cn : en);

  const estimators = useMemo(
    () => causalRows.filter((r) => r.record_type === "estimator" && hasNum(r.att)),
    [causalRows]
  );
  const refutations = useMemo(
    () => causalRows.filter((r) => r.record_type === "refutation"),
    [causalRows]
  );

  if (!estimators.length) return null;

  const smdBefore = Number(estimators[0]?.max_abs_smd_before ?? 0.436);
  const smdAfter = Number(estimators[0]?.max_abs_smd_after ?? 0.057);
  const matchedPairs = Number(estimators[0]?.matched_pairs ?? 79);

  const whiffRows = estimators.filter((r) => r.outcome === "whiff_rate");
  const rvRows = estimators.filter((r) => r.outcome === "run_value_per_100");
  const failedRef = refutations.find((r) => String(r.verdict || "").toLowerCase() !== "pass");

  const renderPanel = (title, subtitle, items, unit, scaleMin, scaleMax, lowerIsBetter) => {
    const W = 368;
    const rowH = 38;
    const topPad = 28;
    const H = topPad + items.length * rowH + 22;
    const left = 96;
    const right = 296;
    const mapX = (v) => left + ((v - scaleMin) / (scaleMax - scaleMin)) * (right - left);
    const zeroX = mapX(0);

    return (
      <div className="mlb-forest-panel">
        <div className="mlb-forest-panel__head">
          <h5>{title}</h5>
          <span>{subtitle}</span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} className="mlb-forest-svg" role="img" aria-label={title}>
          {/* Zero effect vertical rule with top label so bottom axis ticks never collide */}
          <text x={zeroX} y={11} textAnchor="middle" className="mlb-svg-micro">0 ({t("null", "無效果")})</text>
          <line x1={zeroX} y1={16} x2={zeroX} y2={H - 18} stroke="#101010" strokeWidth="1.2" strokeDasharray="3 3" />
          <line x1={left} y1={H - 18} x2={right} y2={H - 18} stroke="#c8c6c0" strokeWidth="1" />
          <text x={left} y={H - 4} textAnchor="start" className="mlb-svg-micro">{scaleMin}{unit}</text>
          <text x={right} y={H - 4} textAnchor="end" className="mlb-svg-micro">{scaleMax > 0 ? `+${scaleMax}` : scaleMax}{unit}</text>

          {items.map((item, idx) => {
            const y = topPad + idx * rowH + 14;
            const mult = item.outcome === "whiff_rate" ? 100 : 1;
            const pt = Number(item.att) * mult;
            const lo = Number(item.ci_low) * mult;
            const hi = Number(item.ci_high) * mult;
            const sig = Number(item.p_value) < 0.05;
            const good = lowerIsBetter ? pt < 0 : pt > 0;
            const color = sig ? (good ? "#1d4ed8" : "#b31b2c") : "#6b6b66";
            const shortEst = item.estimator === "did"
              ? "TWFE DiD"
              : item.estimator === "did_velocity_controlled"
                ? t("DiD + Velo", "控速 DiD")
                : "DR AIPW";

            return (
              <g key={`${item.outcome}:${item.estimator}`} className="mlb-forest-row">
                <text x={left - 8} y={y + 3} textAnchor="end" className="mlb-svg-row-label">{shortEst}</text>
                <line
                  x1={mapX(Math.max(scaleMin, lo))}
                  y1={y}
                  x2={mapX(Math.min(scaleMax, hi))}
                  y2={y}
                  stroke={color}
                  strokeWidth="2.4"
                  strokeLinecap="round"
                  className="mlb-forest-ci"
                />
                <circle cx={mapX(pt)} cy={y} r="4.6" fill={color} stroke="#f7f7f5" strokeWidth="1.2" />
                <text x={right + 8} y={y + 3} textAnchor="start" className="mlb-svg-micro" fill={color}>
                  {pt > 0 ? "+" : ""}{pt.toFixed(2)}{unit}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    );
  };

  const smdScale = Math.max(0.5, smdBefore * 1.15);

  return (
    <div className="mlb-causal-visual">
      <div className="mlb-love-plot">
        <div className="mlb-love-plot__header">
          <div>
            <strong>{t("Covariate balance (Love Plot)", "共變數平衡檢定（Love Plot）")}</strong>
            <span>{t(`${matchedPairs} optimal 1:1 matched pairs · threshold |SMD| < 0.10`, `${matchedPairs} 組最佳 1:1 配對 · 門檻 |SMD| < 0.10`)}</span>
          </div>
          {failedRef && (
            <span className="mlb-caution-tag">
              {t("Neg-control caution: fb_release_pos_z (p = 0.033)", "負向控制警訊：出手點高度變化 (p = 0.033)")}
            </span>
          )}
        </div>
        <div className="mlb-love-bars">
          <div className="mlb-love-bar-row">
            <span>{t("Before matching", "配對前")}</span>
            <div className="mlb-love-track">
              <i className="mlb-love-threshold" style={{ left: `${(0.1 / smdScale) * 100}%` }} title="0.10 SMD threshold" />
              <div className="mlb-love-fill mlb-love-fill--before" style={{ width: `${(smdBefore / smdScale) * 100}%` }} />
            </div>
            <strong>{smdBefore.toFixed(3)}</strong>
          </div>
          <div className="mlb-love-bar-row">
            <span>{t("After 1:1 matching", "配對後")}</span>
            <div className="mlb-love-track">
              <i className="mlb-love-threshold" style={{ left: `${(0.1 / smdScale) * 100}%` }} title="0.10 SMD threshold" />
              <div className="mlb-love-fill mlb-love-fill--after" style={{ width: `${(smdAfter / smdScale) * 100}%` }} />
            </div>
            <strong className="is-good">{smdAfter.toFixed(3)}</strong>
          </div>
        </div>
      </div>

      <div className="mlb-forest-grid">
        {renderPanel(
          t("Whiff Rate ATT (pp)", "揮空率因果效果（百分點）"),
          t("Null effect (velocity confounder drives whiff)", "與零無顯著差異（球速為主要驅動）"),
          whiffRows,
          "pp",
          -1.5,
          2.0,
          false
        )}
        {renderPanel(
          t("Run Value / 100 ATT", "每百球失分價值因果效果"),
          t("Significant improvement (negative = better)", "顯著改善（負值代表失分更少）"),
          rvRows,
          "",
          -1.2,
          0.3,
          true
        )}
      </div>
    </div>
  );
}

/**
 * Compare workspace: 80% Conformal Strikeout Forecast Range Bullet Bars
 * with pitcher headshots and opponent team SVG badges.
 */
export function StarterForecastRangePlot({ forecasts = [], language = "en" }) {
  const zh = language === "zh-TW";
  const t = (en, cn) => (zh ? cn : en);
  const top = useMemo(
    () => forecasts.filter((r) => hasNum(r.predicted_k) && hasNum(r.lower_k) && hasNum(r.upper_k)).slice(0, 8),
    [forecasts]
  );
  if (!top.length) return null;

  const maxScale = Math.max(12, Math.ceil(Math.max(...top.map((r) => Number(r.upper_k))) + 1));

  return (
    <div className="mlb-k-range-list" role="list" aria-label={t("Upcoming starter strikeout 80% prediction intervals", "先發投手三振 80% 預測區間")}>
      <div className="mlb-k-range-axis" aria-hidden="true">
        <span>0 K</span>
        <span>{Math.round(maxScale / 2)} K</span>
        <span>{maxScale} K</span>
      </div>
      {top.map((row, idx) => {
        const lo = Math.max(0, Number(row.lower_k));
        const mid = Number(row.predicted_k);
        const hi = Math.min(maxScale, Number(row.upper_k));
        const leftPct = (lo / maxScale) * 100;
        const widthPct = Math.max(2, ((hi - lo) / maxScale) * 100);
        const midPct = (mid / maxScale) * 100;

        return (
          <div className="mlb-k-range-row" role="listitem" key={`${row.game_pk || idx}:${row.pitcher_id}`}>
            <div className="mlb-k-range-who">
              <PlayerAvatar playerId={row.pitcher_id} name={row.pitcher_name} team={row.pitcher_team} size="sm" />
              <div>
                <strong>{row.pitcher_name}</strong>
                <span>
                  {row.game_date} · {zh ? "對" : "vs"}{" "}
                  <TeamBadge team={row.opponent_team} size={14} />
                </span>
              </div>
            </div>
            <div className="mlb-k-range-bar" aria-label={`${row.pitcher_name}: ${mid.toFixed(1)} K (80% range ${lo} to ${hi})`}>
              <div className="mlb-k-range-track">
                <div className="mlb-k-range-band" style={{ left: `${leftPct}%`, width: `${widthPct}%` }} />
                <span className="mlb-k-range-point" style={{ left: `${midPct}%` }} />
              </div>
            </div>
            <div className="mlb-k-range-nums">
              <strong>{mid.toFixed(1)} K</strong>
              <small>{lo}–{hi} K</small>
            </div>
          </div>
        );
      })}
    </div>
  );
}

/**
 * Hitters workspace: Clean editorial AVG vs xBA Contact Meter bar.
 */
export function ContactQualityMeter({ avg, xba, hardHit, barrel, language = "en" }) {
  const zh = language === "zh-TW";
  const t = (en, cn) => (zh ? cn : en);
  if (!hasNum(avg) && !hasNum(xba)) return null;

  const maxAvg = 0.42;
  const avgPct = hasNum(avg) ? Math.min(100, (Number(avg) / maxAvg) * 100) : null;
  const xbaPct = hasNum(xba) ? Math.min(100, (Number(xba) / maxAvg) * 100) : null;
  const gap = hasNum(avg) && hasNum(xba) ? Number(avg) - Number(xba) : null;

  return (
    <div className="mlb-contact-meter">
      <div className="mlb-contact-meter__row">
        <span className="mlb-contact-meter__label">{t("30d AVG vs xBA", "30 日 AVG vs xBA")}</span>
        <div className="mlb-contact-meter__track" aria-hidden="true">
          <i className="mlb-contact-meter__league" style={{ left: `${(0.245 / maxAvg) * 100}%` }} title=".245" />
          {xbaPct !== null && (
            <span className="mlb-contact-meter__marker mlb-contact-meter__marker--xba" style={{ left: `${xbaPct}%` }} />
          )}
          {avgPct !== null && (
            <span className="mlb-contact-meter__marker mlb-contact-meter__marker--avg" style={{ left: `${avgPct}%` }} />
          )}
        </div>
        <span className="mlb-contact-meter__vals">
          <strong>{hasNum(avg) ? Number(avg).toFixed(3) : "—"}</strong>
          <small>xBA {hasNum(xba) ? Number(xba).toFixed(3) : "—"}</small>
          {gap !== null && (
            <em className={gap < -0.02 ? "is-under" : gap > 0.02 ? "is-over" : ""}>
              {gap > 0 ? "+" : ""}{gap.toFixed(3)}
            </em>
          )}
        </span>
      </div>
      {(hasNum(hardHit) || hasNum(barrel)) && (
        <div className="mlb-contact-meter__pills">
          {hasNum(hardHit) && (
            <span>{t("Hard-hit 30d", "30日強擊球")} <strong>{(Number(hardHit) * 100).toFixed(1)}%</strong></span>
          )}
          {hasNum(barrel) && (
            <span>{t("Barrel 30d", "30日 Barrel")} <strong>{(Number(barrel) * 100).toFixed(1)}%</strong></span>
          )}
        </div>
      )}
    </div>
  );
}

/**
 * Hitters workspace: Interactive Bat Speed (mph) vs SEAGER Decision+ Quadrant Scatter Plot
 * with ESPN headshot medallions for top-5 Process+ hitters and a live Spotlight Card.
 */
export function HitterProcessQuadrant({ rows = [], language = "en", onSelectBatter }) {
  const zh = language === "zh-TW";
  const t = (en, cn) => (zh ? cn : en);

  const validRows = useMemo(
    () =>
      rows
        .filter(
          (r) =>
            Boolean(r.qualified_leaderboard) &&
            hasNum(r.avg_bat_speed) &&
            hasNum(r.decision_plus) &&
            hasNum(r.process_plus)
        )
        .sort((a, b) => Number(b.process_plus) - Number(a.process_plus))
        .slice(0, 50)
        .map((row, idx) => ({ ...row, _rank: idx + 1 })),
    [rows]
  );

  const [selectedId, setSelectedId] = useState("");
  const activeRow =
    validRows.find((r) => String(r.batter_id) === selectedId) || validRows[0] || null;

  const bounds = useMemo(() => {
    if (!validRows.length) return { minX: 67.5, maxX: 77.5, minY: 78, maxY: 122 };
    const xs = validRows.map((r) => Number(r.avg_bat_speed));
    const ys = validRows.map((r) => Number(r.decision_plus));
    return {
      minX: Math.min(68.0, Math.floor((Math.min(...xs) - 0.8) * 2) / 2),
      maxX: Math.max(76.5, Math.ceil((Math.max(...xs) + 0.8) * 2) / 2),
      minY: Math.min(82, Math.floor(Math.min(...ys) - 4)),
      maxY: Math.max(118, Math.ceil(Math.max(...ys) + 4)),
    };
  }, [validRows]);

  if (!validRows.length) return null;

  const W = 540;
  const H = 320;
  const pad = { top: 24, right: 24, bottom: 42, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const mapX = (v) => pad.left + ((v - bounds.minX) / Math.max(1, bounds.maxX - bounds.minX)) * plotW;
  const mapY = (v) => pad.top + plotH - ((v - bounds.minY) / Math.max(1, bounds.maxY - bounds.minY)) * plotH;
  const avgX = mapX(71.5);
  const avgY = mapY(100);
  const top5 = validRows.slice(0, 5);
  const top5Ids = new Set(top5.map((r) => String(r.batter_id)));
  const windowLabel = activeRow?.window_label || "2026 Season (through 2026-09-22)";

  const handleSelect = (row, notifyParent = false) => {
    setSelectedId(String(row.batter_id));
    if (notifyParent && typeof onSelectBatter === "function") {
      onSelectBatter(row.batter_id);
    }
  };

  const fmtPct = (v) => (hasNum(v) ? `${(Number(v) * 100).toFixed(1)}%` : "—");
  const fmtDeg = (v) => (hasNum(v) ? `${Number(v).toFixed(1)}°` : "—");
  const fmtMph = (v) => (hasNum(v) ? `${Number(v).toFixed(1)} mph` : "—");

  return (
    <div className="mlb-quadrant mlb-quadrant--hitters">
      <div className="mlb-quadrant__aces" role="list" aria-label={t("Top 5 Process+ hitters", "前 5 名 Process+ 打者")}>
        {top5.map((row, idx) => {
          const isSelected = activeRow && String(activeRow.batter_id) === String(row.batter_id);
          return (
            <button
              key={row.batter_id}
              type="button"
              role="listitem"
              className={`mlb-ace-pill ${isSelected ? "is-selected" : ""}`}
              onClick={() => handleSelect(row, true)}
            >
              <span className="mlb-ace-pill__rank">#{idx + 1}</span>
              <PlayerAvatar
                playerId={row.batter_id}
                name={row.batter_name}
                team={row.team}
                size="sm"
                priority={idx < 2}
              />
              <span className="mlb-ace-pill__meta">
                <strong>{row.batter_name}</strong>
                <small>
                  P+ {Number(row.process_plus).toFixed(1)} · D+ {Number(row.decision_plus).toFixed(0)} · PW+ {Number(row.power_plus).toFixed(0)}
                </small>
              </span>
            </button>
          );
        })}
      </div>

      <div className="mlb-quadrant__body">
        <div className="mlb-quadrant__chart">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="mlb-quadrant__svg"
            role="img"
            aria-label={t(
              `Bat speed versus SEAGER Decision+ scatter plot for top ${validRows.length} qualified hitters (${windowLabel})`,
              `前 ${validRows.length} 名達標打者之揮棒速度對 SEAGER Decision+ 四象限散佈圖（${windowLabel}）`
            )}
          >
            <defs>
              {top5.map((row) => {
                const cx = mapX(Number(row.avg_bat_speed));
                const cy = mapY(Number(row.decision_plus));
                return (
                  <clipPath key={`hitter-clip-${row.batter_id}`} id={`hitter-quad-clip-${row.batter_id}`}>
                    <circle cx={cx} cy={cy} r="13" />
                  </clipPath>
                );
              })}
            </defs>

            {/* Quadrant shaded elite zone (Bat Speed >= 71.5 mph & Decision+ >= 100) */}
            <rect
              x={avgX}
              y={pad.top}
              width={Math.max(0, W - pad.right - avgX)}
              height={Math.max(0, avgY - pad.top)}
              fill="#1f7a4d"
              fillOpacity="0.06"
            />
            <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="none" stroke="#1b1b1a" strokeWidth="1" />

            {/* 71.5 mph / 100 Decision+ Crosshairs */}
            <line x1={avgX} y1={pad.top} x2={avgX} y2={H - pad.bottom} stroke="#1b1b1a" strokeOpacity="0.35" strokeDasharray="4 4" />
            <line x1={pad.left} y1={avgY} x2={W - pad.right} y2={avgY} stroke="#1b1b1a" strokeOpacity="0.35" strokeDasharray="4 4" />

            {/* 4 Editorial Quadrant Labels */}
            <text x={W - pad.right - 6} y={pad.top + 14} textAnchor="end" className="mlb-svg-quad-label mlb-svg-quad-label--elite">
              {t("ELITE SPEED + DISCIPLINE", "頂級揮速＋選球")}
            </text>
            <text x={pad.left + 6} y={pad.top + 14} textAnchor="start" className="mlb-svg-quad-label">
              {t("DISCIPLINED CONTACT", "選球控棒型")}
            </text>
            <text x={W - pad.right - 6} y={H - pad.bottom - 8} textAnchor="end" className="mlb-svg-quad-label">
              {t("AGGRESSIVE POWER", "侵略長打型")}
            </text>
            <text x={pad.left + 6} y={H - pad.bottom - 8} textAnchor="start" className="mlb-svg-quad-label">
              {t("CONTACT-LEAN", "保守接觸型")}
            </text>
            <text x={avgX} y={pad.top - 6} textAnchor="middle" className="mlb-svg-micro">71.5 MPH</text>
            <text x={pad.left + 4} y={avgY - 4} className="mlb-svg-micro">100</text>

            {/* Non-top-5 dots */}
            {validRows
              .filter((row) => !top5Ids.has(String(row.batter_id)))
              .map((row) => {
                const cx = mapX(Number(row.avg_bat_speed));
                const cy = mapY(Number(row.decision_plus));
                const isSelected = activeRow && String(activeRow.batter_id) === String(row.batter_id);
                return (
                  <circle
                    key={row.batter_id}
                    cx={cx}
                    cy={cy}
                    r={isSelected ? 7.5 : 4.8}
                    fill={isSelected ? "#b31b2c" : teamAccentColor(row.team)}
                    fillOpacity={isSelected ? 1 : 0.72}
                    stroke="#f7f7f5"
                    strokeWidth={isSelected ? 2 : 1}
                    className="mlb-quad-dot"
                    onMouseEnter={() => handleSelect(row, false)}
                    onClick={() => handleSelect(row, true)}
                  />
                );
              })}

            {/* Top-5 ESPN Headshot Medallions */}
            {top5.map((row) => {
              const cx = mapX(Number(row.avg_bat_speed));
              const cy = mapY(Number(row.decision_plus));
              const isSelected = activeRow && String(activeRow.batter_id) === String(row.batter_id);
              const imgUrl = mlbHeadshotUrl(row.batter_id, 120);
              return (
                <g
                  key={`hitter-medallion-${row.batter_id}`}
                  className={`mlb-quad-medallion ${isSelected ? "is-selected" : ""}`}
                  onMouseEnter={() => handleSelect(row, false)}
                  onClick={() => handleSelect(row, true)}
                >
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isSelected ? 15.5 : 13.5}
                    fill="#f7f7f5"
                    stroke={isSelected ? "#b31b2c" : teamAccentColor(row.team)}
                    strokeWidth={isSelected ? 2.6 : 1.8}
                  />
                  <text x={cx} y={cy + 3.5} textAnchor="middle" className="mlb-svg-micro" fill={teamAccentColor(row.team)}>
                    {playerInitials(row.batter_name)}
                  </text>
                  {imgUrl && (
                    <image
                      href={imgUrl}
                      x={cx - 14}
                      y={cy - 13}
                      width="28"
                      height="26"
                      preserveAspectRatio="xMidYMin slice"
                      clipPath={`url(#hitter-quad-clip-${row.batter_id})`}
                    />
                  )}
                </g>
              );
            })}

            {/* Axis Titles */}
            <text x={pad.left + plotW / 2} y={H - 8} textAnchor="middle" className="mlb-svg-axis-label">
              {t("Avg Bat Speed (mph · 71.5 = MLB avg)", "平均揮棒速度（mph · 71.5 = MLB 平均）")}
            </text>
            <text
              x={14}
              y={pad.top + plotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
              className="mlb-svg-axis-label"
            >
              {t("SEAGER Decision+ (100 = avg)", "SEAGER Decision+（100 = 平均）")}
            </text>
          </svg>
          <p className="mlb-quadrant__window">{windowLabel}</p>
        </div>

        {activeRow && (
          <aside className="mlb-quadrant__spotlight" aria-live="polite">
            <div className="mlb-quadrant__spotlight-head">
              <PlayerAvatar
                playerId={activeRow.batter_id}
                name={activeRow.batter_name}
                team={activeRow.team}
                size="lg"
              />
              <div>
                <p className="mlb-quadrant__kicker">
                  {t(`Rank #${activeRow._rank} Process+`, `Process+ 第 ${activeRow._rank} 名`)}
                </p>
                <h4>{activeRow.batter_name}</h4>
                <div className="mlb-quadrant__sub">
                  <TeamBadge team={activeRow.team} size={16} />
                  <span>
                    {t(`Bats ${activeRow.bats || "—"}`, `${activeRow.bats || "—"}打`)} · {Number(activeRow.pitches).toLocaleString("en-US")} {t("pitches", "球")}
                  </span>
                </div>
              </div>
            </div>
            <dl className="mlb-quadrant__stats">
              <div>
                <dt>Process+</dt>
                <dd className="is-highlight">{Number(activeRow.process_plus).toFixed(1)}</dd>
              </div>
              <div>
                <dt>Decision+</dt>
                <dd>{Number(activeRow.decision_plus).toFixed(1)}</dd>
              </div>
              <div>
                <dt>Contact+</dt>
                <dd>{hasNum(activeRow.contact_plus) ? Number(activeRow.contact_plus).toFixed(1) : "—"}</dd>
              </div>
              <div>
                <dt>Power+</dt>
                <dd>{hasNum(activeRow.power_plus) ? Number(activeRow.power_plus).toFixed(1) : "—"}</dd>
              </div>
            </dl>
            <dl className="mlb-quadrant__substats">
              <div>
                <dt>{t("Bat Speed", "揮棒速度")}</dt>
                <dd>{fmtMph(activeRow.avg_bat_speed)}</dd>
              </div>
              <div>
                <dt>{t("Attack Angle", "揮棒仰角")}</dt>
                <dd>{fmtDeg(activeRow.avg_attack_angle)}</dd>
              </div>
              <div>
                <dt>{t("Pull-Air%", "拉打飛球率")}</dt>
                <dd>{fmtPct(activeRow.pull_air_rate)}</dd>
              </div>
              <div>
                <dt>{t("Sel. Aggr.", "精準出棒")}</dt>
                <dd>{fmtPct(activeRow.selective_aggression)}</dd>
              </div>
              <div>
                <dt>{t("Bad Chase", "壞球追打")}</dt>
                <dd>{fmtPct(activeRow.bad_chase_rate)}</dd>
              </div>
            </dl>
            <p className="mlb-quadrant__hint">
              {windowLabel} · {t(
                "Click any hitter to inspect their full 5x5 evidence card below.",
                "點擊任一打者可同步檢視下方完整 5×5 證據卡。"
              )}
            </p>
          </aside>
        )}
      </div>
    </div>
  );
}
