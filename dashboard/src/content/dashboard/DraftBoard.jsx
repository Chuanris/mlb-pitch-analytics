import React, { useMemo, useState } from "react";
import { DataComponent, useDataApp } from "../../data-app-public.jsx";
import { buildDraftBoard, draftListCsv, DRAFT_RULES } from "./draft-board.js";
import PlayerAvatar, { TeamBadge, teamAccentColor } from "./PlayerAvatar.jsx";
import "./draft.css";

const LIST_KEY = "mlb-draft-list-v1";
const PAGE = 25;
const finite = (value) => value !== null && value !== undefined && Number.isFinite(Number(value));
const pct = (value) => (finite(value) ? `${(value * 100).toFixed(1)}%` : "—");
const signed = (value, digits = 1) => (finite(value) ? `${value > 0 ? "+" : ""}${Number(value).toFixed(digits)}` : "—");

function savedList() {
  try {
    const value = JSON.parse(localStorage.getItem(LIST_KEY) || "[]");
    return new Set(Array.isArray(value) ? value.filter((id) => /^\d+$/.test(String(id))).map(String) : []);
  } catch { return new Set(); }
}

function download(filename, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv;charset=utf-8" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

const SORTS = {
  skill: (left, right) => right.skill_score - left.skill_score,
  whiff: (left, right) => (right.whiff_change_pp ?? -Infinity) - (left.whiff_change_pp ?? -Infinity),
  velocity: (left, right) => (right.velocity_change_mph ?? -Infinity) - (left.velocity_change_mph ?? -Infinity),
  stuff: (left, right) => (left.whiff_gap_pp ?? Infinity) - (right.whiff_gap_pp ?? Infinity),
};

export default function DraftBoard({ language }) {
  const { reviewedRows } = useDataApp();
  const pitchRows = useMemo(() => reviewedRows("pitch_summary"), [reviewedRows]);
  const leaderboardRows = useMemo(() => reviewedRows("model_leaderboard"), [reviewedRows]);
  const board = useMemo(() => buildDraftBoard({ pitchRows, leaderboardRows }), [pitchRows, leaderboardRows]);
  const zh = language === "zh-TW";
  const t = (en, cn) => (zh ? cn : en);

  const [role, setRole] = useState("starter");
  const [lean, setLean] = useState("all");
  const [sort, setSort] = useState("skill");
  const [search, setSearch] = useState("");
  const [shown, setShown] = useState(PAGE);
  const [myList, setMyList] = useState(savedList);
  const [storageError, setStorageError] = useState(false);

  const draftYear = board.season ? board.season + 1 : null;
  const roleRows = board.rows.filter((row) => row.role === role);
  const query = search.trim().toLowerCase();
  const filtered = roleRows
    .filter((row) => (lean === "all" ? true : lean === "mine" ? myList.has(String(row.pitcher_id)) : row.lean === lean))
    .filter((row) => !query || row.pitcher_name.toLowerCase().includes(query) || String(row.pitcher_team).toLowerCase() === query)
    .sort((left, right) => SORTS[sort](left, right) || left.rank - right.rank);
  const visible = filtered.slice(0, shown);
  const mineRows = board.rows.filter((row) => myList.has(String(row.pitcher_id)));

  const toggle = (id) => {
    const next = new Set(myList);
    const key = String(id);
    if (next.has(key)) next.delete(key); else next.add(key);
    setMyList(next);
    try { localStorage.setItem(LIST_KEY, JSON.stringify([...next])); setStorageError(false); } catch { setStorageError(true); }
  };

  const roleLabel = (value) => (value === "starter" ? t("Starters", "先發") : t("Relievers", "後援"));
  const leanLabel = (value) => ({
    breakout: t("Breakout candidate", "突破候選"),
    regression: t("Regression risk", "退步風險"),
    mixed: t("Mixed signals", "訊號分歧"),
    steady: t("Steady", "持平"),
  }[value]);
  const signalLabel = (signal, row) => ({
    velo_up: t(`Velo ${signed(row.velocity_change_mph)} mph`, `球速 ${signed(row.velocity_change_mph)} mph`),
    velo_down: t(`Velo ${signed(row.velocity_change_mph)} mph`, `球速 ${signed(row.velocity_change_mph)} mph`),
    whiff_up: t(`Whiff ${signed(row.whiff_change_pp)} pp`, `揮空 ${signed(row.whiff_change_pp)} pp`),
    whiff_down: t(`Whiff ${signed(row.whiff_change_pp)} pp`, `揮空 ${signed(row.whiff_change_pp)} pp`),
    stuff_ahead: t("Stuff ahead of results", "球質優於結果"),
    results_ahead: t("Results ahead of stuff", "結果優於球質"),
    new_pitch: t(`New: ${row.new_pitches.join(", ")}`, `新球種：${row.new_pitches.join("、")}`),
  }[signal.key]);
  const roleCounts = {
    breakout: roleRows.filter((row) => row.lean === "breakout").length,
    regression: roleRows.filter((row) => row.lean === "regression").length,
    velocity: roleRows.filter((row) => row.signals.some((signal) => signal.key === "velo_up")).length,
  };
  const displayRows = visible.map((row) => ({
    rank: row.rank, pitcher: row.pitcher_name, team: row.pitcher_team, skill_score: row.skill_score,
    whiff_rate: pct(row.whiff_rate), whiff_change_pp: signed(row.whiff_change_pp), chase_rate: pct(row.chase_rate),
    hard_hit_rate: pct(row.hard_hit_rate), fastball_mph: finite(row.fastball_velocity) ? row.fastball_velocity.toFixed(1) : "—",
    velocity_change_mph: signed(row.velocity_change_mph), stuff_gap_pp: signed(row.whiff_gap_pp),
    lean: leanLabel(row.lean), signals: row.signals.map((signal) => signalLabel(signal, row)).join("; "),
  }));

  const spotlightCards = useMemo(() => {
    const picked = [];
    const seen = new Set();
    const add = (row, kicker, statText, accent) => {
      if (!row || seen.has(String(row.pitcher_id))) return;
      seen.add(String(row.pitcher_id));
      picked.push({ row, kicker, statText, accent });
    };
    const topSkill = [...roleRows].sort(SORTS.skill)[0];
    const topBreakout = [...roleRows].filter((r) => r.lean === "breakout").sort(SORTS.skill)[0]
      || [...roleRows].sort(SORTS.whiff)[0];
    const topVelo = [...roleRows].filter((r) => finite(r.velocity_change_mph)).sort(SORTS.velocity)[0];
    add(
      topSkill,
      t(`#1 ${roleLabel(role)} skill`, `${roleLabel(role)}球質第 1`),
      topSkill ? `${t("Score", "分數")} ${topSkill.skill_score.toFixed(1)} · ${pct(topSkill.whiff_rate)} ${t("whiff", "揮空")}` : "",
      teamAccentColor(topSkill?.pitcher_team)
    );
    add(
      topBreakout,
      t("Top breakout target", "焦點突破候選"),
      topBreakout ? `${t("Whiff", "揮空")} ${signed(topBreakout.whiff_change_pp)} pp · ${t("Score", "分數")} ${topBreakout.skill_score.toFixed(1)}` : "",
      "#1f7a4d"
    );
    add(
      topVelo,
      t("Biggest velocity surge", "最大球速躍升"),
      topVelo ? `${signed(topVelo.velocity_change_mph)} mph · ${finite(topVelo.fastball_velocity) ? `${topVelo.fastball_velocity.toFixed(1)} mph` : "—"}` : "",
      "#b45309"
    );
    return picked;
  }, [roleRows, role, zh]);

  if (!board.rows.length) {
    return <section className="mlb-draft"><p className="draft-note">
      {t("The draft board needs full-mode season data. Sample mode does not include enough pitches.", "選秀排行需要完整模式的整季資料；Sample 模式的投球數不足。")}
    </p></section>;
  }

  return <section className="mlb-draft" aria-label={t("Draft prep board", "選秀準備排行")}>
    <header className="draft-intro">
      <p className="draft-kicker">{t(`${draftYear} draft prep`, `${draftYear} 選秀準備`)}</p>
      <h3>{t(`Who to target from the ${board.season} season`, `從 ${board.season} 球季找值得選的投手`)}</h3>
      <p className="draft-note">{t(
        `Built from ${board.priorSeason}–${board.season} regular-season pitch data. Pitchers are scored against their own role, and flags mark what changed since ${board.priorSeason}.`,
        `以 ${board.priorSeason}–${board.season} 例行賽逐球資料計算。先發與後援各自比較，並標出和 ${board.priorSeason} 年相比的變化。`)}</p>
    </header>

    {spotlightCards.length > 0 && (
      <div className="mlb-spotlight-strip" aria-label={t("Featured draft targets", "選秀焦點投手")}>
        {spotlightCards.map(({ row, kicker, statText, accent }, idx) => (
          <article
            key={row.pitcher_id}
            className="mlb-spotlight-card"
            style={{ "--card-accent": accent }}
          >
            <PlayerAvatar
              playerId={row.pitcher_id}
              name={row.pitcher_name}
              team={row.pitcher_team}
              size="md"
              priority={idx < 2}
            />
            <div className="mlb-spotlight-card__body">
              <p className="mlb-spotlight-card__kicker">{kicker}</p>
              <h4 className="mlb-spotlight-card__name">{row.pitcher_name}</h4>
              <div className="mlb-spotlight-card__meta">
                <TeamBadge team={row.pitcher_team} size={15} />
                <span className="mlb-spotlight-card__stat">{statText}</span>
              </div>
            </div>
          </article>
        ))}
      </div>
    )}

    <dl className="draft-summary">
      <div><dt>{t(`Ranked ${roleLabel(role).toLowerCase()}`, `排名中的${roleLabel(role)}`)}</dt><dd>{roleRows.length}</dd></div>
      <div className="draft-summary__up"><dt>{leanLabel("breakout")}</dt><dd>{roleCounts.breakout}</dd></div>
      <div className="draft-summary__down"><dt>{leanLabel("regression")}</dt><dd>{roleCounts.regression}</dd></div>
      <div><dt>{t("Velocity gainers (1+ mph)", "球速提升（1 mph 以上）")}</dt><dd>{roleCounts.velocity}</dd></div>
      <div><dt>{t("My draft list", "我的選秀名單")}</dt><dd>{mineRows.length}</dd></div>
    </dl>

    <div className="draft-controls">
      <label><span>{t("Role", "角色")}</span>
        <select value={role} onChange={(event) => { setRole(event.target.value); setShown(PAGE); }}>
          <option value="starter">{roleLabel("starter")}</option>
          <option value="reliever">{roleLabel("reliever")}</option>
        </select></label>
      <label><span>{t("Show", "顯示")}</span>
        <select value={lean} onChange={(event) => { setLean(event.target.value); setShown(PAGE); }}>
          <option value="all">{t("All pitchers", "全部投手")}</option>
          <option value="breakout">{leanLabel("breakout")}</option>
          <option value="regression">{leanLabel("regression")}</option>
          <option value="mixed">{leanLabel("mixed")}</option>
          <option value="mine">{t("My draft list", "我的選秀名單")}</option>
        </select></label>
      <label><span>{t("Sort by", "排序")}</span>
        <select value={sort} onChange={(event) => setSort(event.target.value)}>
          <option value="skill">{t("Skill score", "球質分數")}</option>
          <option value="whiff">{t(`Whiff change since ${board.priorSeason}`, `揮空率變化（對 ${board.priorSeason}）`)}</option>
          <option value="velocity">{t("Fastball velocity change", "速球球速變化")}</option>
          <option value="stuff">{t("Stuff ahead of results", "球質優於結果")}</option>
        </select></label>
      <label><span>{t("Find pitcher or team", "搜尋投手或球隊")}</span>
        <input type="search" value={search} placeholder={t("e.g. Skubal or NYY", "例如 Skubal 或 NYY")}
          onChange={(event) => { setSearch(event.target.value); setShown(PAGE); }} /></label>
    </div>

    <DataComponent variant="card" id="draft-board" queryId="pitch_summary" kind="table"
      title={t(`${roleLabel(role)}: ${draftYear} draft board`, `${roleLabel(role)}：${draftYear} 選秀排行`)}
      sourceRows={pitchRows} displayRows={displayRows}
      description={t("Star a pitcher to add them to your draft list; it stays in this browser only.", "點星號加入選秀名單；名單只存在這個瀏覽器。")}>
      <div className="draft-table-wrap" data-reviewed-rows>
        <table className="draft-table">
          <thead><tr>
            <th scope="col"><span className="draft-visually-hidden">{t("My list", "我的名單")}</span></th>
            <th scope="col">#</th>
            <th scope="col">{t("Pitcher", "投手")}</th>
            <th scope="col" className="num">{t("Score", "分數")}</th>
            <th scope="col" className="num">{t("Whiff / swing", "揮空率")}</th>
            <th scope="col" className="num">{t("Chase", "追打率")}</th>
            <th scope="col" className="num">{t("Hard-hit", "強擊球率")}</th>
            <th scope="col" className="num">{t("Fastball mph", "速球 mph")}</th>
            <th scope="col" className="num">{t("Stuff vs results", "結果－球質")}</th>
            <th scope="col">{t("What changed", "變化")}</th>
          </tr></thead>
          <tbody>
            {visible.length === 0 && <tr><td colSpan={10} className="draft-empty">
              {lean === "mine" ? t("Your draft list is empty. Star pitchers to add them.", "選秀名單是空的；點星號加入投手。")
                : t("No pitchers match this view.", "沒有符合條件的投手。")}</td></tr>}
            {visible.map((row) => {
              const starred = myList.has(String(row.pitcher_id));
              return <tr key={row.pitcher_id} className={`draft-row draft-row--${row.lean}`}>
                <td><button type="button" className="draft-star" aria-pressed={starred} onClick={() => toggle(row.pitcher_id)}
                  aria-label={starred ? t(`Remove ${row.pitcher_name} from my list`, `從名單移除 ${row.pitcher_name}`)
                    : t(`Add ${row.pitcher_name} to my list`, `把 ${row.pitcher_name} 加入名單`)}>{starred ? "★" : "☆"}</button></td>
                <td className="draft-rank">{row.rank}</td>
                <th scope="row" className="draft-pitcher">
                  <div className="draft-pitcher-cell">
                    <PlayerAvatar
                      playerId={row.pitcher_id}
                      name={row.pitcher_name}
                      team={row.pitcher_team}
                      size="sm"
                    />
                    <div>
                      <strong>{row.pitcher_name}</strong>
                      <span>{[row.pitcher_team, row.pitcher_throws && `${row.pitcher_throws}HP`, t(`~${row.batters_faced} BF`, `約 ${row.batters_faced} 打席`)].filter(Boolean).join(" · ")}</span>
                    </div>
                  </div>
                </th>
                <td className="num draft-score">{row.skill_score.toFixed(1)}</td>
                <td className="num">{pct(row.whiff_rate)}<small>{signed(row.whiff_change_pp)} pp</small></td>
                <td className="num">{pct(row.chase_rate)}</td>
                <td className="num">{pct(row.hard_hit_rate)}</td>
                <td className="num">{finite(row.fastball_velocity) ? row.fastball_velocity.toFixed(1) : "—"}<small>{signed(row.velocity_change_mph)}</small></td>
                <td className="num">{finite(row.whiff_gap_pp) ? `${signed(row.whiff_gap_pp)} pp` : "—"}</td>
                <td className="draft-signals">
                  <span className={`draft-lean draft-lean--${row.lean}`}>{leanLabel(row.lean)}</span>
                  {row.signals.map((signal) => <span key={signal.key} className={`draft-chip draft-chip--${signal.direction}`}>
                    {signalLabel(signal, row)}</span>)}
                </td>
              </tr>;
            })}
          </tbody>
        </table>
      </div>
      <div className="draft-actions">
        <p>{t(`Showing ${visible.length} of ${filtered.length}`, `顯示 ${filtered.length} 位中的 ${visible.length} 位`)}</p>
        {visible.length < filtered.length && <button type="button" onClick={() => setShown(shown + PAGE)}>
          {t(`Show ${Math.min(PAGE, filtered.length - visible.length)} more`, `再顯示 ${Math.min(PAGE, filtered.length - visible.length)} 位`)}</button>}
        <button type="button" onClick={() => download(`draft-board-${draftYear}-${role}.csv`, draftListCsv(filtered))}>
          {t("Download this view (CSV)", "下載目前列表（CSV）")}</button>
        <button type="button" disabled={!mineRows.length} onClick={() => download(`my-draft-list-${draftYear}.csv`, draftListCsv(mineRows))}>
          {t("Download my list (CSV)", "下載我的名單（CSV）")}</button>
      </div>
      {storageError && <p className="draft-note" role="status">{t("This browser blocked saving your list; it will reset when the page closes.", "瀏覽器不允許儲存名單；關閉頁面後會清空。")}</p>}
    </DataComponent>

    <details className="draft-method">
      <summary>{t("How the board is built, and what it cannot tell you", "排行怎麼算，以及它無法告訴你的事")}</summary>
      <ul>
        <li>{t(`Skill score: 0–100, weighted percentiles within the same role — ${DRAFT_RULES.weights.whiff * 100}% whiff per swing, ${DRAFT_RULES.weights.hardHit * 100}% hard-hit suppression, ${DRAFT_RULES.weights.chase * 100}% chase rate, ${DRAFT_RULES.weights.zone * 100}% zone rate. Pitchers need ${DRAFT_RULES.minimumPitches}+ pitches in ${board.season}.`,
          `球質分數：0–100，在同角色中取百分位後加權——揮空率 ${DRAFT_RULES.weights.whiff * 100}%、壓制強擊球 ${DRAFT_RULES.weights.hardHit * 100}%、追打率 ${DRAFT_RULES.weights.chase * 100}%、進壘率 ${DRAFT_RULES.weights.zone * 100}%。${board.season} 年需投滿 ${DRAFT_RULES.minimumPitches} 球。`)}</li>
        <li>{t(`Role is inferred: about ${DRAFT_RULES.starterBattersFaced}+ batters faced (counted from first pitches) is treated as starter volume. It is not an official designation.`,
          `角色是推估的：面對約 ${DRAFT_RULES.starterBattersFaced} 位以上打者（以每打席第一球計）視為先發工作量，並非官方登錄。`)}</li>
        <li>{t(`Change flags compare with ${board.priorSeason}: fastball velocity ±${DRAFT_RULES.velocityChangeMph} mph on the same primary fastball, whiff rate ±${DRAFT_RULES.whiffChangePp} pp, and a new pitch thrown ${DRAFT_RULES.newPitchUsage * 100}%+ of the time after under ${DRAFT_RULES.newPitchPriorUsage * 100}% before. Thin prior samples are not compared.`,
          `變化標記與 ${board.priorSeason} 年相比：同一主要速球球速 ±${DRAFT_RULES.velocityChangeMph} mph、揮空率 ±${DRAFT_RULES.whiffChangePp} pp，以及新球種（使用率由不到 ${DRAFT_RULES.newPitchPriorUsage * 100}% 升到 ${DRAFT_RULES.newPitchUsage * 100}% 以上）。前一年樣本太少就不比較。`)}</li>
        <li>{t(`Stuff vs results is observed minus model-expected whiff per swing on the model's fixed test window (June 13 – September 3). Negative means the pitches earned more whiffs than they got. It is a reason to look closer, not a promise of a rebound.`,
          `「結果－球質」是固定測試期（6/13–9/3）實際揮空率減去模型預期。負值表示球質應有更多揮空；這是值得細看的理由，不保證會反彈。`)}</li>
        <li>{t(`Breakout candidate: two or more positive flags and no negative ones. Regression risk: the reverse.`, `突破候選：兩個以上正面訊號且沒有負面訊號；退步風險則相反。`)}</li>
        <li>{t(`Not included: strikeouts, walks, innings, ERA, wins, saves, injuries, or ${draftYear} roles. This board is skill evidence for research, not projected fantasy points.`,
          `未包含：三振、保送、局數、ERA、勝投、救援、傷病與 ${draftYear} 年角色。這是研究用的球質證據，不是預測的夢幻分數。`)}</li>
      </ul>
    </details>
  </section>;
}
