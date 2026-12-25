import React, { useState } from "react";
import { mlbTeamLogos } from "../assets/team-logos.js";
import espnHeadshotMap from "../assets/espn-headshot-map.json";

const SIZE_PX = {
  xs: 28,
  sm: 36,
  md: 48,
  lg: 68,
  xl: 84,
};

const TEAM_COLORS = {
  ATH: "#005a3c",
  ATL: "#a6192e",
  AZ: "#8f1d2c",
  BAL: "#c44d15",
  BOS: "#a6192e",
  CHC: "#0e3386",
  CIN: "#b3202a",
  CLE: "#1a2e4c",
  COL: "#4a3369",
  CWS: "#27251f",
  DET: "#14284b",
  HOU: "#cc551f",
  KC: "#0d47a1",
  LAA: "#b31b2c",
  LAD: "#005a9c",
  MIA: "#00738a",
  MIL: "#182b49",
  MIN: "#122a4e",
  NYM: "#003f7f",
  NYY: "#16243b",
  PHI: "#b31932",
  PIT: "#8c6d00",
  SD: "#4b382a",
  SEA: "#005c5c",
  SF: "#c44d1f",
  STL: "#b31b2c",
  TB: "#183661",
  TEX: "#003c7d",
  TOR: "#134a8e",
  WSH: "#a6192e",
};

export function normalizeTeamCode(team) {
  if (!team) return "";
  const code = String(team).trim().toUpperCase();
  if (code === "OAK") return "ATH";
  if (code === "ARI") return "AZ";
  if (code === "WSN") return "WSH";
  if (code === "CHW") return "CWS";
  if (code === "KCR") return "KC";
  if (code === "SDP") return "SD";
  if (code === "SFG") return "SF";
  if (code === "TBR") return "TB";
  return code;
}

export function teamAccentColor(team) {
  const code = normalizeTeamCode(team);
  return TEAM_COLORS[code] || "#1b1b1a";
}

export function mlbHeadshotUrl(playerId, width = 200) {
  const id = String(playerId ?? "").trim();
  if (!/^\d+$/.test(id)) return "";
  const espnId = espnHeadshotMap[id];
  if (!espnId) return "";
  const w = Math.max(120, Math.round(width));
  const h = Math.round(w * 0.73);
  return `https://a.espncdn.com/combiner/i?img=/i/headshots/mlb/players/full/${espnId}.png&w=${w}&h=${h}&scale=crop`;
}

export function playerInitials(name) {
  if (!name) return "?";
  const raw = String(name).trim();
  if (raw.includes(",")) {
    const [last, first] = raw.split(",").map((part) => part.trim());
    return `${(first || "")[0] || ""}${(last || "")[0] || ""}`.toUpperCase() || "?";
  }
  const parts = raw.split(/\s+/).filter(Boolean);
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0] || ""}${parts[parts.length - 1][0] || ""}`.toUpperCase();
}

export function TeamBadge({ team, size = 18, showCode = true, className = "" }) {
  const code = normalizeTeamCode(team);
  const logoSrc = code ? mlbTeamLogos[code] : "";
  if (!code) return null;
  return (
    <span className={`mlb-team-badge ${className}`.trim()}>
      {logoSrc && (
        <img
          src={logoSrc}
          alt=""
          aria-hidden="true"
          width={size}
          height={size}
          loading="lazy"
          decoding="async"
          className="mlb-team-badge__logo"
        />
      )}
      {showCode && <span className="mlb-team-badge__code">{code}</span>}
    </span>
  );
}

export default function PlayerAvatar({
  playerId,
  name,
  team,
  size = "sm",
  priority = false,
  showTeamLogo = true,
  className = "",
}) {
  const [failed, setFailed] = useState(false);
  const px = SIZE_PX[size] || SIZE_PX.sm;
  const code = normalizeTeamCode(team);
  const accent = teamAccentColor(code);
  const logoSrc = showTeamLogo && code ? mlbTeamLogos[code] : "";
  const requestWidth = px >= 60 ? 220 : 140;
  const src = mlbHeadshotUrl(playerId, requestWidth);
  const showImage = Boolean(src) && !failed;
  const badgePx = Math.max(14, Math.round(px * 0.36));

  return (
    <span
      className={`mlb-avatar mlb-avatar--${size} ${className}`.trim()}
      style={{ "--avatar-size": `${px}px`, "--avatar-accent": accent }}
    >
      <span className="mlb-avatar__frame">
        {showImage ? (
          <img
            src={src}
            alt={name ? `${name}` : ""}
            width={px}
            height={px}
            loading={priority ? undefined : "lazy"}
            fetchPriority={priority ? "high" : undefined}
            decoding="async"
            referrerPolicy="no-referrer"
            className="mlb-avatar__img"
            onError={() => setFailed(true)}
          />
        ) : (
          <span className="mlb-avatar__initials" aria-hidden="true">
            {playerInitials(name)}
          </span>
        )}
      </span>
      {logoSrc && (
        <span className="mlb-avatar__team" aria-hidden="true">
          <img
            src={logoSrc}
            alt=""
            width={badgePx}
            height={badgePx}
            loading={priority ? undefined : "lazy"}
            decoding="async"
          />
        </span>
      )}
    </span>
  );
}
